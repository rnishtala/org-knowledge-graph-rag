# Implementation

How this application is built: a **profile-driven Graph + Vector RAG** system
over a project knowledge graph, with OpenTelemetry as the reference profile and a
golden-dataset evaluation harness. This document explains the architecture, the
data flow, and the design decisions behind each layer.

---

## 1. Goals

1. **Answer relationship questions** about a software project — *who maintains X,
   what depends on Y, which SIG owns Z, what signals does a component support* —
   which plain vector RAG cannot do because the answers live in **edges**, not text.
2. **Ground a PR-review agent**: the same graph is a golden dataset of expected
   findings / reviewers / affected dependents for code-change scenarios.
3. **Run fully offline** after a one-time fetch (local LLM + embeddings + graph).
4. **Be reusable across projects**: rebuild the entire corpus and the app around
   it for a different set of repositories from one declarative profile + one command.

---

## 2. High-level architecture

```
                         profiles/<name>.yaml  (+ optional <name>_hook.py)
                                      │
                 ┌────────────────────┼───────────────────────┐
                 ▼                    ▼                         ▼
          src/builder.py        src/profile.py            branding / retrieval /
       (generic fetchers)   (loads config, fills          viz / golden config
        + hook.enrich()      corpus-derived defaults)            │
                 │                                                │
                 ▼                                                ▼
        data/<profile>/corpus.json  ──▶  src/ingest.py  ──▶  Neo4j (graph + vector index)
        {meta, nodes, edges, documents}   (chunk+embed)            ▲
                                                                   │
   question ─▶ src/retriever.py ─(vector seed + graph expansion)───┘
                     │
                     ▼
            src/rag_graph.py (LangGraph: retrieve → generate) ─▶ answer + provenance + subgraph
                     │
                     ▼
                  app.py (Streamlit UI)   /   src/evaluate.py (golden eval)
```

**Runtime split:** Neo4j and the Streamlit app run in Docker Compose; **Ollama
runs natively on the host** (so it keeps Metal/GPU acceleration — in a Linux
container it would be CPU-only). The app reaches Ollama via
`host.docker.internal`.

**Stack:** Neo4j 5.23 (graph store + native vector index) · LangChain · LangGraph
· Ollama (`llama3.2:3b` LLM + `nomic-embed-text` 768-dim embeddings) · pyvis
(offline subgraph rendering) · Streamlit.

---

## 3. The corpus: one schema-agnostic shape

Everything downstream consumes a single generic JSON document, so ingestion,
retrieval, and visualization never hard-code a project's vocabulary:

```jsonc
{
  "meta":  { "profile", "org", "node_count", "edge_count",
             "node_types": [...], "edge_types": [...] },
  "nodes": [ { "id", "type", "name", ...arbitrary props } ],
  "edges": [ { "source", "target", "type" } ],
  "documents": [ { "id", "title", "source", "type", "text", "mentions": [node_id] } ]
}
```

- `type` on a node becomes its Neo4j **label**; everything else becomes properties.
- `type` on an edge becomes the **relationship type**.
- `documents` carry `mentions` (entity ids) so a vector hit on a chunk can
  **expand into the graph neighborhood** of the entities that chunk talks about.
- `meta.node_types` / `meta.edge_types` let retrieval and visualization derive
  sensible defaults for a brand-new project with no tuning.

A typical OpenTelemetry build is ~815 nodes / ~1,570 edges / ~620 documents.

---

## 4. The profile system (extensibility core)

A **profile** is the single declarative description of a project. The hybrid
design = **declarative YAML for the common case + an optional Python hook for
project-specific richness**.

### 4.1 `profiles/<name>.yaml`

```yaml
name: opentelemetry
github_org: open-telemetry
hook: profiles.opentelemetry_hook        # optional; convention also auto-detects <name>_hook.py

repos: { exclude_forks: true, codeowners: false, match: "<regex>", include: [...] }
prose_docs: [ { repo, path, ref, title, type } ]   # ingested verbatim, auto-linked
curated:                                            # hand-authored knowledge
  nodes: [ { id, type, name, ...props } ]
  edges: [ { source, target, type } ]
  repo_edges: [ { source_repo, target_repo, type } ]   # resolved against fetched repos
branding: { title, icon, domain, tagline, chat_placeholder, examples, system_prompt }
retrieval: { traversal_rels, struct_rels, hub_labels, anchor_labels, fact_priority }
viz_colors: { <NodeType>: "#hex" }
```

### 4.2 `src/profile.py` — loader with corpus-derived fallbacks

`Profile` is a thin accessor over the YAML. The important behavior is that
**anything omitted is filled in automatically**:

- `branding` → generic defaults (title, icon, a domain system prompt).
- `retrieval` → derived from `corpus.meta`: `traversal_rels` = the corpus's edge
  types (minus plumbing `MENTIONS`/`PART_OF`); `anchor_labels` = its node types
  (minus `Person`); `hub_labels` = whichever of `Repository`/`Person`/`Document`
  exist; `fact_priority` = configured order then any remaining rels.
- `viz_colors` → explicit overrides + a hashed palette fallback for any type.

So a minimal YAML (just `name`, `github_org`, `repos`) still produces working
retrieval and a colored graph. The loader is `lru_cache`d; the active profile is
selected by the `PROFILE` env var (default `opentelemetry`).

### 4.3 The optional Python hook

A hook module implements:

```python
def enrich(ctx: BuildContext) -> None: ...        # add project-specific nodes/edges
def build_documents(ctx: BuildContext) -> None: ... # (optional) override doc synthesis
```

`BuildContext` carries `client`, `corpus`, `profile`, `org`, `repos`. The hook
reuses the builder's exported helpers (`person`, `_raw`, `_tree`, `_gh`,
`_mention_index`, `_link`). OpenTelemetry's hook
(`profiles/opentelemetry_hook.py`) is the worked reference — it adds Collector
component manifests, SIGs/workstreams, governance bodies, semantic conventions,
OTEPs, and the curated signals/specs/concepts layer, and overrides
`build_documents` for richer per-entity prose (governance bodies list members,
components state stability + supported signals).

---

## 5. Build pipeline (`src/builder.py`)

`build_corpus()` orchestrates, all scoped to the active profile:

1. **`fetch_repos`** — org repositories via the GitHub API, filtered by the
   profile's `repos` block (`include` / `exclude_forks` / `exclude_archived` /
   `match` regex). Emits `Repository` nodes.
2. **`fetch_codeowners`** *(generic, on by default)* — for each repo, parse a
   GitHub **CODEOWNERS** file or a Kubernetes-style **OWNERS** file (with
   **`OWNERS_ALIASES`** expansion to resolve prow alias groups to real handles).
   Emits `Person` nodes + `MAINTAINS` edges. Works on most orgs with zero config.
3. **`add_curated`** — nodes / edges / `repo_edges` declared inline in the YAML.
4. **`hook.enrich(ctx)`** — project-specific fetchers, if a hook exists.
5. **Documents** — `hook.build_documents(ctx)` if defined, else the generic
   `build_documents`: one concise doc per entity (its description + a summary of
   its outgoing **and incoming** relationships) plus the configured prose docs,
   each auto-linked to the entities it names via a word-boundary mention index
   (which also matches a node's `aliases`).

**Network notes:** raw files come from `raw.githubusercontent.com` (not subject
to the 60/hr API limit); a `GITHUB_TOKEN` raises the API limit to 5000/hr.
`main` and `master` refs are both tried.

---

## 6. Ingest pipeline (`src/ingest.py`)

Schema-agnostic. Key steps and the reasons behind them:

- **Embed before opening Neo4j.** Embedding hundreds of chunks through Ollama can
  take minutes; an idle Bolt connection would go defunct, so embedding happens
  first, then a short write session loads the graph.
- **Incremental, content-hashed embedding cache** (`data/<profile>/embeddings.json`,
  written atomically after every batch of 32, with retries). A crash never loses
  progress; a re-run reuses cached vectors and skips Ollama entirely. Cache key is
  a SHA-1 of the chunk text, so corpus edits are picked up automatically.
- **Labels derived from the corpus.** `setup_schema(node_labels)` creates a
  uniqueness constraint per label present (plus `Document`/`Chunk`). Labels and
  relationship types are validated against a Cypher-safe regex before being
  interpolated — the injection guard for arbitrary corpus input.
- **Chunking**: ~400-token pieces split on headings (`RecursiveCharacterTextSplitter`).
  Each `Chunk` is `PART_OF` its `Document` and `MENTIONS` the same entities, so a
  vector hit lands next to the graph.

---

## 7. Retrieval (`src/retriever.py`) — the hard part

Two-step graph + vector retrieval, made robust against **supernodes** (hubs like
the contrib repo with 264 components, or a shared `Signal`). All tuning comes
from the profile (`_R = active().retrieval()`).

1. **Seed** — two sources, merged:
   - **Vector**: embed the question, query the Neo4j vector index over `:Chunk`
     embeddings, collect the entities those chunks mention.
   - **Lexical**: entities whose *name* appears verbatim in the question
     (word-boundary match over `anchor_labels`). This anchors long multi-clause
     queries that vector search alone fumbles. Lexical seeds rank first.

2. **Expand** — a single Cypher query, supernode-aware:
   - **Hop 1**: neighbors per `(seed, relationship-type)`, capped at `PER_REL`,
     so one hub can't flood the result.
   - **Hop 2**: through non-hub intermediates freely; **through hubs only via
     low-fan-out structural rels** (`struct_rels`: `OWNS`/`SPONSORS`/`IMPLEMENTS`/…).
     This is what lets "a change to a spec" reach the SIG that *owns its repo*
     without dragging in the repo's hundreds of `IN_REPO` children.
   - **Ownership pull**: the SIG/body that `OWNS`/`SPONSORS` any in-scope repo is
     always pulled in and placed right after the seeds, so the node cap can't drop
     the "who reviews this?" answer.
   - Node set is `apoc.coll.toSet(seeds + gov + hop1 + hop2)[0..MAX_NEIGHBORS]` —
     dedup that **preserves order**, so the cap never drops a seed or its owner.

3. **Rank facts by focality** — relationship triples are ordered by the *most
   focal* entity they touch (lexical seeds = rank 0), with relationship-type
   priority only as a tiebreaker, then capped at `MAX_FACTS`. This keeps a focal
   entity's `IN_REPO`/`DEPENDS_ON` from being crowded out by peripheral
   components' `SUPPORTS` facts. Ownership facts get a small boost so they survive
   the cap. Node properties like `stability` are emitted as synthetic facts
   (`OTLP Receiver stability=stable`) for seed entities.

The retriever returns chunks, human-readable facts, seed entity names, and the
**raw subgraph** (nodes + edges) for visualization.

---

## 8. Generation, UI, visualization

- **`src/rag_graph.py`** — a LangGraph `StateGraph` (`retrieve → generate`). The
  system prompt comes from the profile's branding. The LLM (Ollama, temp 0) is
  instructed to answer *only* from the provided relationship facts + documents.
- **`app.py`** — Streamlit chat; title/icon/examples/placeholder from the profile.
  Each answer shows a **provenance** panel (seed entities, graph facts, sources)
  and an **interactive subgraph** with seed nodes ringed in red.
- **`src/visualize.py`** — pyvis with `cdn_resources="in_line"` (vis-network JS
  inlined → renders offline). Node colors from `profile.viz_colors()`.

---

## 9. Golden dataset & evaluation (`src/evaluate.py`)

Two golden sets per profile, two uses:

- **`golden_qa.json`** — questions with `expected_entities` + `expected_facts`.
  `evaluate_qa()` → **entity recall**, **fact coverage**.
- **`golden_pr_scenarios.json`** — code-change scenarios with `expected_findings`
  (each keyed, with `grounded_in` facts), `expected_reviewers`,
  `affected_dependents`. `evaluate_pr()` → **reviewer recall**, **dependent
  recall**, **grounding coverage**.

`score_review(agent_findings, scenario)` scores an **external** PR-review agent's
findings (tagged with `key`) → precision / recall / F1. `evaluate_qa` /
`evaluate_pr` also accept a custom `retrieve_fn` / `answer_fn`, so the harness can
be pointed at a different agent and compared against this graph-grounded baseline.
Matching is deliberately lenient (substring over labels/facts/answer) — it scores
**grounding and coverage, not phrasing**.

`src/scaffold.py` writes starter `golden_qa`/`golden_pr` templates for a new
profile (never overwriting existing ones), so the structure + eval wiring exist
from day one.

---

## 10. The one rebuild command (`rebuild.py`)

```
python rebuild.py --profile <name> [--refresh] [--no-ingest] [--no-scaffold]
```

1. **Build** the corpus from GitHub (skipped if cached and not `--refresh`).
2. **Scaffold** golden datasets if absent.
3. **Ingest** into Neo4j (skipped with `--no-ingest`).

It sets `PROFILE` *before* importing anything that reads settings, so every module
resolves to the right profile. `setup_db.py` is a backwards-compatible alias. The
Docker entrypoint calls `rebuild.py --profile "$PROFILE"` when the graph is empty.

---

## 11. Per-profile data layout

```
data/<profile>/
├── corpus.json        # cached knowledge graph        (gitignored, regenerable)
├── embeddings.json    # content-hashed vector cache    (gitignored, regenerable)
├── golden_qa.json     # golden Q&A                      (committed)
└── golden_pr_scenarios.json
```

`config.py` exposes these as properties keyed on `settings.profile`, so multiple
projects coexist on disk without clobbering.

> **One live graph at a time.** Per-profile dirs isolate corpora on disk, but a
> single Neo4j database holds one project's graph — re-ingesting a profile
> replaces it. Use separate Neo4j instances/databases for simultaneous projects.

---

## 12. Key design decisions

| Decision | Why |
|---|---|
| **Generic `{nodes, edges, documents}` corpus** | Ingest/retrieve/visualize stay schema-agnostic; a new project needs no changes to the core. |
| **YAML + optional Python hook** (not pure-YAML or pure-code) | YAML covers any org with zero code; the hook preserves convention-specific richness (OTel components/SIGs) without forcing everyone to write code. |
| **Defaults derived from the built corpus** | A minimal profile still gets working retrieval + colors — the framework degrades gracefully. |
| **Per-`(seed, rel-type)` hop-1 cap + structural-only hop-2 through hubs** | Stops supernodes from flooding retrieval while still reaching governance/ownership two hops away. |
| **Focality-ranked facts (not type-priority alone)** | The question's focal entity's facts survive the cap; fixed the regressions where `SUPPORTS` crowded out `IN_REPO`/`DEPENDS_ON`. |
| **Embed-before-write + atomic incremental cache** | The slow step is crash-resilient; re-ingests are instant. |
| **Ollama native, Neo4j+app in Docker** | Keeps Metal/GPU for the LLM; containerizes the stateful/served parts. |
| **Bounded Neo4j heap/pagecache (512m/256m)** | Hard guarantee against OOM/thrash on an 8 GiB laptop; the graph is tiny. |

---

## 13. Adding a new project (recap)

```bash
cp profiles/example.yaml profiles/myproject.yaml      # edit org, repos, branding…
python rebuild.py --profile myproject --refresh        # build → scaffold → ingest
PROFILE=myproject streamlit run app.py                 # or: PROFILE=myproject docker compose up -d --build
# then fill in data/myproject/golden_*.json and: python -m src.evaluate
```

With **no hook**, any GitHub org yields: repositories, `MAINTAINS` from
CODEOWNERS/OWNERS, curated nodes/edges, and prose docs — enough for a working
assistant. Add a `profiles/myproject_hook.py` only when you need project-specific
structure the APIs don't expose as data.

---

## 14. Verification status

- **OpenTelemetry** (rich profile, with hook): app serves; golden eval = **1.00**
  on entity recall, fact coverage, reviewer recall, dependent recall, and
  grounding coverage.
- **example** (`kubernetes-sigs`, generic path, *no code*): built 3 repos, 17
  `MAINTAINS` edges (real handles via `OWNERS_ALIASES` expansion), curated
  `DEPENDS_ON`/`RECONCILES`, 21 documents, and auto-scaffolded golden sets —
  proving the zero-code path on a different org.
