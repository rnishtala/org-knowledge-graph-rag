"""Graph + vector retrieval.

Two-step, per the rag-stack-design worked example:
  1. Vector search over :Chunk embeddings -> seed chunks (and their entities).
  2. Graph traversal (<= MAX_HOPS) from those entities, capped at MAX_NEIGHBORS,
     to pull in related relationship facts and neighboring chunks.

Returns unstructured context (chunk text), structured facts (relationship
triples for the LLM), AND the raw subgraph (nodes + edges) for visualization.
Relationships are what plain vector RAG misses for "who owns / what depends on /
who decided" questions.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config import settings
from src.graph import VECTOR_INDEX, session
from src.llm import get_embeddings
from src.profile import active

# All retrieval tuning comes from the active profile (with corpus-derived
# defaults), so the same retriever works unchanged across projects.
_R = active().retrieval()

# Relationship types we traverse during expansion (entity edges, not the
# Chunk/Document plumbing edges MENTIONS / PART_OF).
_RELS = _R["traversal_rels"]
TRAVERSAL_RELS = "|".join(_RELS)
REL_LIST = "[" + ",".join(f"'{r}'" for r in _RELS) + "]"

# Low-fan-out, "structural" relationships — safe to traverse on the second hop
# even *through* a hub node (a repo, signal or person), because a hub has only a
# handful of these (one owning SIG, a few sponsors). The explosive ones a hub
# fans out on (IN_REPO, SUPPORTS, MAINTAINS, DEFINES) are excluded so hop-2 stays
# bounded. This is what lets a query about a spec reach the SIG that owns its repo.
_STRUCT_RELS = _R["struct_rels"]
STRUCT_REL_LIST = "[" + ",".join(f"'{r}'" for r in _STRUCT_RELS) + "]"

# When the fact list is capped, surface the most informative relations first
# (the profile's fact_priority order); anything unlisted sorts last.
_FACT_PRIORITY = {r: i for i, r in enumerate(_R["fact_priority"])}


@dataclass
class Retrieved:
    chunks: list[dict] = field(default_factory=list)   # {text, title, source}
    facts: list[str] = field(default_factory=list)     # human-readable triples
    entities: list[str] = field(default_factory=list)  # seed entity names
    nodes: list[dict] = field(default_factory=list)    # {id, label, type, seed}
    edges: list[dict] = field(default_factory=list)    # {source, target, type}

    def context_block(self) -> str:
        facts = "\n".join(f"- {f}" for f in self.facts) or "- (none)"
        docs = "\n\n".join(
            f"[{c['source']}] {c['title']}\n{c['text']}" for c in self.chunks
        ) or "(no documents retrieved)"
        return (
            "## Known relationships (from the knowledge graph)\n"
            f"{facts}\n\n"
            "## Relevant documents\n"
            f"{docs}"
        )


# Lexical anchoring: entities whose *name* appears verbatim in the question are
# strong seeds that vector search over chunk text often misses on long, multi-
# clause queries ("…the Tracer and Span and which repos implement the API
# specification and who owns it"). We pull the small set of named entities
# (specs, concepts, signals, repos, components, SIGs, …; people/docs excluded —
# their names over-match) and word-boundary match them against the question.
_ANCHOR_LABELS = _R["anchor_labels"]
_ANCHOR_QUERY = f"""
MATCH (n)
WHERE any(l IN labels(n) WHERE l IN {_ANCHOR_LABELS!r})
  AND coalesce(n.name, '') <> ''
RETURN n.id AS id, n.name AS name
"""


def _lexical_seed_ids(question: str, sess) -> list[str]:
    q = question.lower()
    hits: list[tuple[int, str]] = []
    for r in sess.run(_ANCHOR_QUERY).data():
        name = (r["name"] or "").strip()
        if len(name) < 3:               # too short → noisy substring matches
            continue
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", q):
            hits.append((len(name), r["id"]))      # longer = more specific
    hits.sort(reverse=True)
    return [i for _, i in hits]


_SEED_QUERY = f"""
CALL db.index.vector.queryNodes('{VECTOR_INDEX}', $seed_k, $embedding)
YIELD node, score
OPTIONAL MATCH (node)-[:MENTIONS]->(e)
WITH node, score, collect(e) AS ents
OPTIONAL MATCH (node)-[:PART_OF]->(d:Document)
RETURN node.id AS id, node.text AS text, score,
       coalesce(d.title, 'document') AS title,
       coalesce(d.source, '') AS source,
       [x IN ents | x.id] AS entity_ids
ORDER BY score DESC
"""

# Expand from seed entities, supernode-aware. Rather than a flat variable-length
# traversal (which floods through hubs like the contrib repo or a shared signal),
# we gather neighbors per seed *capped per relationship type*, then take a second
# hop only through non-hub intermediates. This keeps a seed's own facts
# (SUPPORTS / MAINTAINS / OWNS …) from being crowded out by hub siblings.
# Labels too high-degree to expand *through* on the second hop (from the profile).
_HUB_LABELS_X = " OR ".join(f"x:{l}" for l in _R["hub_labels"]) or "false"
_HUB_LABELS_M = " OR ".join(f"m:{l}" for l in _R["hub_labels"]) or "false"
_EXPAND_QUERY = f"""
MATCH (e) WHERE e.id IN $entity_ids
WITH collect(DISTINCT e) AS seeds

CALL (seeds) {{
    UNWIND seeds AS s
    MATCH (s)-[r]-(nb) WHERE type(r) IN {REL_LIST}
    WITH s, type(r) AS rt, collect(DISTINCT nb)[0..$per_rel] AS nbs
    UNWIND nbs AS nb1
    RETURN collect(DISTINCT nb1) AS hop1
}}

CALL (hop1) {{
    UNWIND hop1 AS m
    MATCH (m)-[r2]-(nb) WHERE type(r2) IN {REL_LIST}
      // Non-hub intermediates expand through any relationship; hubs expand only
      // through the low-fan-out structural rels (so we can reach the SIG that
      // OWNS a repo without dragging in its hundreds of IN_REPO components).
      AND (NOT ({_HUB_LABELS_M}) OR type(r2) IN {STRUCT_REL_LIST})
    WITH m, type(r2) AS rt, collect(DISTINCT nb)[0..$per_rel] AS nbs
    UNWIND nbs AS nb2
    RETURN collect(DISTINCT nb2) AS hop2
}}

// Ownership/sponsorship of any entity already in scope — who OWNS or SPONSORS a
// repo answers the "who reviews this change?" question. It's tiny (a repo has
// ~one owning SIG) and high-value, so we always pull it in and place it right
// after the seeds, where the max_neighbors cap can't drop it.
CALL (seeds, hop1) {{
    UNWIND (seeds + hop1) AS m
    MATCH (m)-[rg]-(g) WHERE type(rg) IN ['OWNS', 'SPONSORS']
      AND (g:SIG OR g:GovernanceBody)
    RETURN collect(DISTINCT g) AS gov
}}

// Order matters: seeds first, then ownership, then direct (hop-1) neighbors,
// then hop-2. apoc.coll.toSet de-dups while PRESERVING that order, so the cap
// never drops a seed, its owner, or its immediate facts for distant nodes.
WITH apoc.coll.toSet(seeds + gov + hop1 + hop2)[0..$max_neighbors] AS allnodes
CALL (allnodes) {{
    UNWIND allnodes AS a
    MATCH (a)-[r]->(b)
    WHERE b IN allnodes AND type(r) IN {REL_LIST}
    RETURN collect(DISTINCT {{
        source: a.id, target: b.id, type: type(r),
        s_name: coalesce(a.name, a.title, a.id),
        t_name: coalesce(b.name, b.title, b.id)
    }}) AS rels
}}
CALL (allnodes) {{
    UNWIND allnodes AS node
    MATCH (c:Chunk)-[:MENTIONS]->(node)
    OPTIONAL MATCH (c)-[:PART_OF]->(d:Document)
    RETURN collect(DISTINCT {{
        id: c.id, text: c.text,
        title: coalesce(d.title, 'document'),
        source: coalesce(d.source, '')
    }}) AS neighbor_chunks
}}
RETURN
    [x IN allnodes | {{id: x.id, label: coalesce(x.name, x.title, x.id),
                       type: labels(x)[0], stability: x.stability}}] AS nodes,
    rels,
    neighbor_chunks
"""


def retrieve(question: str) -> Retrieved:
    embeddings = get_embeddings()
    qvec = embeddings.embed_query(question)

    with session() as sess:
        seeds = sess.run(
            _SEED_QUERY, embedding=qvec, seed_k=settings.seed_k
        ).data()

        seed_chunks = [
            {"id": s["id"], "text": s["text"], "title": s["title"],
             "source": s["source"]}
            for s in seeds
        ]
        entity_ids: list[str] = []
        for s in seeds:
            entity_ids.extend(s.get("entity_ids") or [])
        # Hybrid: entities named verbatim in the question are the strongest seeds,
        # so they go first, ahead of the vector-mentioned ones.
        lexical_ids = _lexical_seed_ids(question, sess)
        entity_ids = list(dict.fromkeys(lexical_ids + entity_ids))[:16]
        seed_set = set(entity_ids)

        facts: list[str] = []
        neighbor_chunks: list[dict] = []
        nodes: list[dict] = []
        edges: list[dict] = []

        if entity_ids:
            expand = sess.run(
                _EXPAND_QUERY,
                entity_ids=entity_ids,
                max_neighbors=settings.max_neighbors,
                per_rel=settings.per_rel,
            ).single()
            if expand:
                nodes = [
                    {**n, "seed": n["id"] in seed_set}
                    for n in (expand["nodes"] or []) if n and n.get("id")
                ]
                rels = [r for r in (expand["rels"] or []) if r and r.get("source")]
                # Order by *focality*: facts about the entities most central to
                # the question come first. entity_ids is ranked (lexically-named
                # entities, then vector-mentioned), so a fact inherits the best
                # (lowest) rank of either endpoint; relation-type priority only
                # breaks ties. This keeps the focal entity's IN_REPO / DEPENDS_ON
                # from being crowded out by peripheral components' SUPPORTS facts.
                _rank = {eid: i for i, eid in enumerate(entity_ids)}
                _big = len(_rank) + 1

                def _focality(r):
                    base = min(_rank.get(r["source"], _big),
                               _rank.get(r["target"], _big))
                    # Ownership/sponsorship answers "who reviews this?" and is
                    # low-volume — keep it near the top even when neither
                    # endpoint is a seed (e.g. the SIG that owns a repo we only
                    # reached by traversal), so the fact cap can't drop it.
                    if r["type"] in ("OWNS", "SPONSORS"):
                        base = min(base, 1)
                    return (base, _FACT_PRIORITY.get(r["type"], 99))

                rels.sort(key=_focality)
                # Stability is a node property, not an edge — surface it as a fact
                # for seed components (central to PR-review / breaking-change
                # reasoning). Prepended so the cap never drops it.
                stab_facts = [
                    f"{n['label']} stability={n['stability']}"
                    for n in nodes
                    if n["seed"] and n.get("stability")
                    and n["stability"] not in ("unknown", "")
                ]
                facts = list(dict.fromkeys(stab_facts + [
                    f"{r['s_name']} {r['type']} {r['t_name']}" for r in rels
                ]))
                edges = [
                    {"source": r["source"], "target": r["target"], "type": r["type"]}
                    for r in rels
                ]
                neighbor_chunks = [
                    c for c in (expand["neighbor_chunks"] or []) if c and c.get("id")
                ]

        # Merge seed + neighbor chunks, de-dup by id, cap at top_k.
        merged: dict[str, dict] = {}
        for c in seed_chunks + neighbor_chunks:
            merged.setdefault(c["id"], c)
        chunks = list(merged.values())[: settings.top_k]

        ent_names = [n["label"] for n in nodes if n["seed"]]

    return Retrieved(
        chunks=chunks,
        facts=facts[: settings.max_facts],
        entities=ent_names,
        nodes=nodes,
        edges=edges,
    )
