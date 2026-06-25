# OpenTelemetry Knowledge Assistant — Graph RAG (offline) + golden eval set

A **Graph + Vector RAG** application built over a real knowledge graph of the
**OpenTelemetry project** — repositories, Collector components, telemetry signals,
specifications, semantic conventions, OTEPs, SIGs, governance bodies, and the
people who maintain them. It answers questions like *who maintains the Kafka
exporter*, *what depends on opentelemetry-proto*, *which SIG owns the spec*, and
*what signals does this component support* — with an interactive graph
visualization of exactly what was retrieved.

The same corpus doubles as a **golden dataset** for evaluating other agents that
**review and raise PRs** on OpenTelemetry code: it ships curated Q&A pairs and
PR-review scenarios plus a scoring harness (`src/evaluate.py`).

> **Reusable across projects.** OpenTelemetry is the *reference profile*. The
> whole pipeline is driven by a declarative `profiles/<name>.yaml` (+ an optional
> Python hook), so you can rebuild the entire corpus and app for a different set
> of repositories with one command — see [Use it for another project](#use-it-for-another-project).

It's a concrete build of the **"Graph RAG for Org Knowledge"** worked example from
the `rag-stack-design` skill:

| Layer | This app |
|---|---|
| **Use case** | "Who maintains / what depends on / which SIG owns / what signals does X support" for the OpenTelemetry project, via a chat UI — plus grounding for PR-review agents. |
| **Corpus** | Live from GitHub: org repos, `people.yml`, `workstreams.yml`, 260+ Collector component manifests, semantic-convention groups, OTEPs, governance charters — merged with a curated conceptual layer (signals, specs, concepts, cross-repo deps). |
| **Ingestion + cleaning** | Structured entities/edges emitted directly from manifests + curated facts; prose docs auto-linked to entities they name. |
| **Ingestion + freshness** | `python rebuild.py --refresh` re-fetches from GitHub; otherwise the cached `corpus.json` is reused (fully offline). |
| **Chunking + embedding** | ~400-token semantic chunks (split on headings), embedded offline via Ollama. |
| **Retrieve** | Neo4j **graph + vector**: vector seed → ≤2-hop traversal (capped) → top-k 8. |

**Stack:** Neo4j (graph + native vector index) · LangChain · LangGraph · Ollama (local LLM + embeddings) · pyvis (graph visualization). After the one-time fetch, nothing calls a hosted API — retrieval, generation and the UI run entirely on your machine.

```
rag-app/
├── config.py            # env-driven settings; per-profile data paths
├── rebuild.py           # ONE command: build corpus + scaffold golden + ingest
├── setup_db.py          # backwards-compatible alias for rebuild.py
├── app.py               # Streamlit chat UI (branding from the active profile)
├── docker-compose.yml   # local Neo4j + app
├── profiles/
│   ├── opentelemetry.yaml       # reference profile (branding, retrieval, prose…)
│   ├── opentelemetry_hook.py    # optional Python hook: OTel-specific fetchers
│   └── example.yaml             # zero-code template for a new project
├── data/<profile>/              # per-profile, so projects never clobber each other
│   ├── corpus.json              # cached knowledge graph (generated; gitignored)
│   ├── embeddings.json          # cached chunk embeddings (gitignored)
│   ├── golden_qa.json           # golden Q&A for retrieval/answer eval
│   └── golden_pr_scenarios.json # golden PR-review scenarios
└── src/
    ├── profile.py      # load the active profile (+ corpus-derived defaults)
    ├── builder.py      # GENERIC corpus builder (repos, CODEOWNERS/OWNERS, prose…)
    ├── curated.py      # OTel conceptual layer (used by the OTel hook)
    ├── scaffold.py     # generate starter golden datasets for a new project
    ├── llm.py          # Ollama LLM + embeddings (offline)
    ├── graph.py        # Neo4j connection, constraints (labels from corpus), index
    ├── ingest.py       # build graph + chunk + embed + link (schema-agnostic)
    ├── retriever.py    # vector seed + graph expansion (tuning from profile)
    ├── visualize.py    # offline pyvis rendering (colors from profile)
    ├── rag_graph.py    # LangGraph workflow: retrieve -> expand -> generate
    └── evaluate.py     # score retrieval/answers + external agents vs the golden sets
```

## The knowledge graph

Node types: **Repository, Component, Signal, Spec, SIG, GovernanceBody, Person,
OTEP, SemanticConvention, Concept** (plus `Document`/`Chunk` for vector search).

Relationship types traversed during retrieval:
`OWNS` (SIG→Repo), `MEMBER_OF` (Person→GovernanceBody/SIG), `MAINTAINS`
(Person→Component/Repo, from real `metadata.yaml` code owners), `SPONSORS`
(Person→SIG), `DEPENDS_ON` (Repo→Repo), `IMPLEMENTS` (Repo→Spec), `DEFINES`
(Spec→Concept/Signal), `SUPPORTS` (Component→Signal, from per-signal stability),
`IN_REPO` (Component/SemConv→Repo), `SUBGROUP_OF` (SIG→SIG), `ABOUT`.

A typical build is ~800 nodes and ~1,600 edges.

## Architecture: what runs where

```
docker compose ──┬── neo4j   (graph + vector store)
                 └── app     (Streamlit UI; auto-fetches + ingests on first run)
                          │
                          └── reaches ──▶  Ollama  (native on host, for Metal/GPU speed)
```

**Neo4j and the app run in Docker Compose; Ollama runs natively on the host.**
Keeping Ollama off-container preserves Metal/GPU acceleration on macOS — in a
Linux container it would be CPU-only.

## Prerequisites

1. **Docker Desktop** (Compose v2).
2. **Ollama** (https://ollama.com) installed and running, with models pulled once:
   ```bash
   # on macOS, prefer the official app/cask — the Homebrew *formula* ships
   # without the llama-server runner:  brew install --cask ollama
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
   > `EMBED_DIM` must match the embedding model (768 for `nomic-embed-text`).
3. **Network** for the first corpus fetch (GitHub). A `GITHUB_TOKEN` is optional
   but raises the api.github.com rate limit from 60/hr to 5000/hr; component
   manifests come from the raw CDN, which isn't rate-limited either way.

## Quick start (Docker Compose)

```bash
cd rag-app
cp .env.example .env        # set NEO4J_PASSWORD; optionally GITHUB_TOKEN

docker compose up -d --build
```

On first start the app waits for Neo4j, **fetches the OpenTelemetry corpus from
GitHub, then chunks, embeds and ingests it** (skipped if the graph already has
data), and serves the chat at **http://localhost:8501**.
Neo4j browser: http://localhost:7474 (user `neo4j`, password from `.env`).

> **First ingest is the slow step:** embedding ~600 chunks through a local
> embedding model takes roughly 10–15 minutes on a laptop. It's a one-time cost —
> the graph (and its vectors) persist in the `neo4j_data` volume. Set
> `COMPONENT_LIMIT` to a small number for a quick trial build.

Start / stop:

```bash
docker compose up -d        # start Neo4j + app   (then make sure Ollama is running)
docker compose down         # stop  Neo4j + app   (add -v to also wipe the graph)
```

Refresh the corpus from GitHub: `docker compose down -v && docker compose up -d`
(or `python rebuild.py --refresh` in local dev).

## Local dev (without containerizing the app)

```bash
docker compose up -d neo4j      # just the database
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python rebuild.py               # build corpus (first time) + scaffold + ingest
streamlit run app.py
```

`rebuild.py` is the single entry point; useful flags:

```bash
python rebuild.py --refresh         # force re-fetch from GitHub
python rebuild.py --no-ingest       # build/cache the corpus only (skip Neo4j)
python rebuild.py --profile NAME    # operate on a different project (see below)
```

Run a stage on its own if you prefer:

```bash
python -m src.builder           # writes data/<profile>/corpus.json
python -m src.ingest            # embeds + loads it into Neo4j
```

## Using the chat

Open **http://localhost:8501**. Each answer includes:
- a **Retrieval provenance** panel — seed entities, graph facts used, document sources;
- a **Retrieved subgraph** visualization — an interactive graph of the entities and
  relationships pulled in for that answer. Nodes are colored by type (Repository,
  Component, Signal, Spec, SIG, Person, …) and **seed entities** (the vector hits)
  are ringed in red, so you can see the graph expansion fan out from the vector matches.

The visualization is rendered fully offline (vis-network JS is inlined into the page).

CLI:

```bash
python -m src.rag_graph "What signals does the kafka exporter support?"
```

### Example questions

- *Who sits on the OpenTelemetry Governance Committee?*
- *Which repositories does the Collector SIG own?*
- *What signals does the kafka exporter support, and who maintains it?*
- *What does opentelemetry-collector-contrib depend on?*
- *Which specification defines the Tracer and Span concepts?*
- *Where are the HTTP semantic conventions defined?*

## How retrieval works (graph + vector)

1. **Vector seed** — the question is embedded (Ollama) and matched against
   `:Chunk` embeddings via Neo4j's native vector index → top seed chunks and the
   entities they mention.
2. **Graph expansion** — from those entities we traverse the relationship edges
   above (≤2 hops, capped at `MAX_NEIGHBORS`) to gather **relationship facts** and
   neighboring chunks.
3. **Generate** — a LangGraph workflow feeds both the relationship facts *and* the
   document text to the local LLM, which answers grounded in that context.

Relationship facts are what plain vector RAG misses — they're what make
"who maintains / what depends on / which SIG owns / what signals X supports"
answerable.

## Use it for another project

Everything is driven by a profile, so repeating this whole build for a different
set of repositories is one file plus one command. The OpenTelemetry profile is
the reference; `profiles/example.yaml` is a minimal template.

**1. Create the profile.**

```bash
cp profiles/example.yaml profiles/myproject.yaml
# edit: github_org, repos filter, prose_docs, curated nodes/edges, branding
```

**2. Build everything.**

```bash
python rebuild.py --profile myproject --refresh
# or in Docker:  PROFILE=myproject docker compose up -d --build
```

That fetches the corpus, scaffolds starter golden datasets at
`data/myproject/`, and ingests the graph + vectors — same pipeline the OTel
profile uses.

**What you get with no code (the generic builder).** For any GitHub org:
Repository nodes (description, language, stars); Person nodes + `MAINTAINS`
edges parsed from each repo's **CODEOWNERS** *or* Kubernetes-style **OWNERS**
(with `OWNERS_ALIASES` expansion); any curated nodes/edges you declare in YAML;
and prose docs you list, chunked + embedded + auto-linked to entities.

**What the YAML controls** (all four "surrounding" pieces are config-driven):
- `branding` → app title, icon, examples, chat placeholder, and the LLM system prompt;
- `retrieval` → traversal relationships, hub labels, lexical-seed anchors, fact priority;
- `viz_colors` → node colors in the graph view;
- golden datasets → scaffolded per profile, then you fill them in.

Leave `retrieval` and `viz_colors` out and they're **auto-derived from the built
corpus** (its node/edge types) — a minimal profile still gets working retrieval
and a colored graph.

**The optional Python hook** (`profiles/<name>_hook.py`) is for project-specific
data the generic builder can't know about. It implements `enrich(ctx)` to add
nodes/edges and may override `build_documents(ctx)`. OpenTelemetry's hook adds
Collector component manifests, SIGs/workstreams, governance, semantic
conventions, OTEPs, and the curated signals/specs/concepts layer — a worked
example to copy.

> **One live graph at a time.** Per-profile data dirs let multiple corpora
> coexist *on disk*, but a single Neo4j database holds one project's graph at a
> time — re-ingesting a profile replaces it. Run different profiles against
> separate Neo4j instances/databases if you need them simultaneously.

## Golden dataset & evaluation

The corpus is also a **golden dataset for evaluating agents** — both retrieval
quality and PR-review agents.

- **`data/<profile>/golden_qa.json`** — knowledge questions, each with the
  `expected_entities` and `expected_facts` a grounded answer must surface.
- **`data/<profile>/golden_pr_scenarios.json`** — code-change scenarios (a PR
  description + changed files), each with `expected_findings` (with the graph
  facts that ground them), `expected_reviewers` and `affected_dependents`.

(For OpenTelemetry these live in `data/opentelemetry/`.)

Run the harness:

```bash
python -m src.evaluate            # retrieval grounding for both suites (fast, no LLM)
python -m src.evaluate --answers  # also generate QA answers and keyword-check them
python -m src.evaluate --qa       # QA suite only
python -m src.evaluate --pr       # PR suite only
```

It reports, per item: **entity recall** and **fact coverage** for Q&A;
**reviewer recall**, **dependent recall** and **grounding coverage** for PR
scenarios — plus suite averages.

**Scoring an external PR-review agent.** Have the agent emit findings tagged with
a `key`, then score them against a scenario's `expected_findings`:

```python
from src.evaluate import score_review
import json

scenarios = json.load(open("data/opentelemetry/golden_pr_scenarios.json"))["scenarios"]
agent_findings = [{"key": "stability-guarantee"}, {"key": "changelog"}]
print(score_review(agent_findings, scenarios[0]))
# -> {"precision": ..., "recall": ..., "f1": ..., "matched": [...], "missed": [...]}
```

`evaluate_qa()` / `evaluate_pr()` also accept a custom `retrieve_fn` / `answer_fn`,
so you can point the harness at a *different* agent's retrieval or answering and
compare it against this graph-grounded baseline.

## Tuning

**Infrastructure knobs** live in `.env` (see `config.py`): `PROFILE` (which
project), `LLM_MODEL`, `EMBED_MODEL`, `EMBED_DIM` (must match your embedding
model — 768 for `nomic-embed-text`), `TOP_K`, `SEED_K`, `MAX_NEIGHBORS`,
`MAX_HOPS`, `PER_REL`, `MAX_FACTS`, plus the fetch knobs `GITHUB_TOKEN`,
`COMPONENT_LIMIT`, `FETCH_CONCURRENCY`.

**Per-project knobs** (relationship vocabulary, hub/anchor labels, fact
priority, branding, colors) live in `profiles/<name>.yaml` — see
[Use it for another project](#use-it-for-another-project).

> Changing `EMBED_MODEL` changes the vector dimension — update `EMBED_DIM`, then
> drop the index/data and re-run `python rebuild.py`.
