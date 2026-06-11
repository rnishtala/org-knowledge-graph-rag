# Org Knowledge Assistant — Graph RAG (offline)

A fully offline **Graph + Vector RAG** application that answers questions about a
software company's **Product & Engineering** domain knowledge — *who owns what,
what depends on what, who's on which team, and who decided what*.

It's a concrete build of the **"Graph RAG for Org Knowledge"** worked example from
the `rag-stack-design` skill:

| Layer | This app |
|---|---|
| **Use case** | "Who owns / what depends on / who decided X" for staff, via a chat UI. |
| **Corpus** | Synthetic Confluence pages, Jira tickets, ADRs, team pages, org chart. |
| **Ingestion + cleaning** | Structured entities/edges emitted directly; prose mentions linked. |
| **Ingestion + freshness** | One-shot local generation; re-run `setup_db.py` to refresh. |
| **Chunking + embedding** | ~400-token semantic chunks (split on headings), embedded offline. |
| **Retrieve** | Neo4j **graph + vector**: vector seed → ≤2-hop traversal (capped) → top-k 8. |

**Stack:** Neo4j (graph + native vector index) · LangChain · LangGraph · Ollama (local LLM + embeddings) · pyvis (graph visualization).
Nothing calls a hosted API — it runs entirely on your machine.

```
rag-app/
├── config.py            # env-driven settings
├── setup_db.py          # generate + ingest in one shot
├── app.py               # Streamlit chat UI
├── docker-compose.yml   # local Neo4j
└── src/
    ├── generate_data.py # synthetic Product/Eng corpus -> data/corpus.json
    ├── llm.py           # Ollama LLM + embeddings (offline)
    ├── graph.py         # Neo4j connection, constraints, vector index
    ├── ingest.py        # build graph + chunk + embed + link
    ├── retriever.py     # vector seed + graph expansion (returns subgraph too)
    ├── visualize.py     # offline pyvis rendering of the retrieved subgraph
    └── rag_graph.py     # LangGraph workflow: retrieve -> expand -> generate
```

## Architecture: what runs where

```
docker compose ──┬── neo4j   (graph + vector store)
                 └── app     (Streamlit UI; auto-ingests on first run)
                          │
                          └── reaches ──▶  Ollama  (native on host, for Metal/GPU speed)
```

**Neo4j and the app run in Docker Compose; Ollama runs natively on the host.**
Keeping Ollama off-container preserves Metal/GPU acceleration on macOS — in a
Linux container it would be CPU-only.

## Prerequisites

1. **Docker Desktop** (Compose v2).
2. **Ollama** (https://ollama.com) installed and running, with the models pulled
   once (the only step that needs the internet):
   ```bash
   # on macOS, prefer the official app/cask — the Homebrew *formula* ships
   # without the llama-server runner:  brew install --cask ollama
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
   > `EMBED_DIM` must match the embedding model (768 for `nomic-embed-text`).

## Quick start (Docker Compose)

```bash
cd rag-app
cp .env.example .env        # set NEO4J_PASSWORD; LLM_MODEL defaults to llama3.2:3b

docker compose up -d --build
```

That's it. On first start the app waits for Neo4j, **generates the synthetic
corpus and ingests it automatically** (it skips this if the graph already has
data), then serves the chat at **http://localhost:8501**.
Neo4j browser: http://localhost:7474 (user `neo4j`, password from `.env`).

Start / stop:

```bash
docker compose up -d        # start Neo4j + app   (then make sure Ollama is running)
docker compose down         # stop  Neo4j + app   (add -v to also wipe the graph)
# Ollama is managed separately (it's native): start the Ollama app / `ollama serve`.
```

Re-ingest from scratch: `docker compose down -v && docker compose up -d`.

## Local dev (without containerizing the app)

Run the app from a venv against the Dockerized Neo4j — handy for editing code:

```bash
docker compose up -d neo4j      # just the database
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python setup_db.py              # generate + ingest
streamlit run app.py
```

## Using the chat

Open **http://localhost:8501**. Each answer includes:
- a **Retrieval provenance** panel — seed entities, graph facts used, document sources;
- a **Retrieved subgraph** visualization — an interactive graph of the entities and
  relationships pulled in for that answer. Nodes are colored by type (Person, Team,
  Service, Decision) and **seed entities** (the vector hits) are ringed in red, so
  you can literally see the graph expansion fan out from the vector matches.

The visualization is rendered fully offline (vis-network JS is inlined into the page).

You can also query from the CLI:

```bash
python -m src.rag_graph "What services depend on event-bus?"
```

## Example questions

- *Who owns the billing-api and what does it depend on?*
- *What services depend on event-bus?*
- *If payments-gateway is down, which services are affected?*
- *Who is on the Identity team and who leads it?*
- *Who decided to adopt OAuth2, and which service was it about?*

## How retrieval works (graph + vector)

1. **Vector seed** — the question is embedded (Ollama) and matched against
   `:Chunk` embeddings via Neo4j's native vector index → top seed chunks and the
   entities they mention.
2. **Graph expansion** — from those entities we traverse `OWNS`, `DEPENDS_ON`,
   `MEMBER_OF`, `DECIDED`, `ABOUT` edges (≤2 hops, capped at `MAX_NEIGHBORS`) to
   gather **relationship facts** and neighboring chunks.
3. **Generate** — a LangGraph workflow feeds both the relationship facts *and* the
   document text to the local LLM, which answers grounded in that context.

Relationship facts are what plain vector RAG misses — they're what make
"who owns / what depends on / who decided" answerable.

## Tuning

All knobs live in `.env` (see `config.py`): `LLM_MODEL`, `EMBED_MODEL`,
`EMBED_DIM` (must match your embedding model — 768 for `nomic-embed-text`),
`TOP_K`, `SEED_K`, `MAX_NEIGHBORS`, `MAX_HOPS`.

> Changing `EMBED_MODEL` changes the vector dimension — update `EMBED_DIM`, then
> drop the index/data and re-run `python setup_db.py`.
