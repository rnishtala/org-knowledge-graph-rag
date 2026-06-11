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

from dataclasses import dataclass, field

from config import settings
from src.graph import VECTOR_INDEX, session
from src.llm import get_embeddings

# Relationship types we traverse during expansion.
TRAVERSAL_RELS = "OWNS|MEMBER_OF|DEPENDS_ON|ABOUT|DECIDED"
REL_LIST = "['OWNS','MEMBER_OF','DEPENDS_ON','ABOUT','DECIDED']"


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

# Expand from seed entities: gather the subgraph (nodes + edges), relationship
# facts, and neighbor chunks. {hops} is substituted in Python.
_EXPAND_QUERY = f"""
MATCH (e) WHERE e.id IN $entity_ids
CALL {{
    WITH e
    MATCH (e)-[:{TRAVERSAL_RELS}*1..{{hops}}]-(n)
    RETURN n LIMIT $max_neighbors
}}
WITH collect(DISTINCT e) + collect(DISTINCT n) AS nodes0
UNWIND nodes0 AS node
WITH collect(DISTINCT node) AS allnodes
CALL {{
    WITH allnodes
    UNWIND allnodes AS a
    MATCH (a)-[r]->(b)
    WHERE b IN allnodes AND type(r) IN {REL_LIST}
    RETURN collect(DISTINCT {{
        source: a.id, target: b.id, type: type(r),
        s_name: coalesce(a.name, a.title, a.id),
        t_name: coalesce(b.name, b.title, b.id)
    }}) AS rels
}}
CALL {{
    WITH allnodes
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
                       type: labels(x)[0]}}] AS nodes,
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
        entity_ids = list(dict.fromkeys(entity_ids))  # de-dup, keep order
        seed_set = set(entity_ids)

        facts: list[str] = []
        neighbor_chunks: list[dict] = []
        nodes: list[dict] = []
        edges: list[dict] = []

        if entity_ids:
            expand = sess.run(
                _EXPAND_QUERY.replace("{hops}", str(settings.max_hops)),
                entity_ids=entity_ids,
                max_neighbors=settings.max_neighbors,
            ).single()
            if expand:
                rels = [r for r in (expand["rels"] or []) if r and r.get("source")]
                facts = list(dict.fromkeys(
                    f"{r['s_name']} {r['type']} {r['t_name']}" for r in rels
                ))
                edges = [
                    {"source": r["source"], "target": r["target"], "type": r["type"]}
                    for r in rels
                ]
                nodes = [
                    {**n, "seed": n["id"] in seed_set}
                    for n in (expand["nodes"] or []) if n and n.get("id")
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
        facts=facts[: settings.max_neighbors],
        entities=ent_names,
        nodes=nodes,
        edges=edges,
    )
