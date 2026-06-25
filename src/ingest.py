"""Ingest the OpenTelemetry corpus into Neo4j: build the graph, chunk + embed docs.

The corpus (`data/corpus.json`, written by `src/fetch_data.py`) is generic:
a flat list of typed nodes, a flat list of edges, and documents. Ingestion is
therefore schema-agnostic — it writes whatever labels and relationship types the
fetcher produced, then chunks + embeds the documents and links each chunk to the
entities its parent document mentions, so a vector hit can expand into the graph.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from src.graph import LABEL_RE, session, setup_schema, wipe
from src.llm import get_embeddings

_REL_RE = re.compile(r"^[A-Z_]+$")
_EMBED_BATCH = 32       # embed in small batches so a transient Ollama blip is recoverable
_EMBED_RETRIES = 4


def _load_corpus() -> dict:
    with open(settings.corpus_path, encoding="utf-8") as f:
        return json.load(f)


def _text_key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _write_nodes(sess, nodes: list[dict]) -> None:
    """One batched MERGE per label. `type` selects the label; the rest become
    properties (list/scalar values only — Neo4j rejects nested maps)."""
    by_label: dict[str, list[dict]] = {}
    for n in nodes:
        label = n.get("type")
        if not label or not LABEL_RE.match(label):   # Cypher-injection guard
            continue
        props = {k: v for k, v in n.items() if k != "type"}
        by_label.setdefault(label, []).append(props)

    for label, rows in by_label.items():
        sess.run(
            f"""
            UNWIND $rows AS row
            MERGE (n:{label} {{id: row.id}})
            SET n += row
            """,
            rows=rows,
        )


def _write_edges(sess, edges: list[dict]) -> None:
    """Group edges by relationship type; match endpoints by id regardless of label."""
    by_type: dict[str, list[dict]] = {}
    for e in edges:
        rtype = e.get("type", "")
        if not _REL_RE.match(rtype):     # guard against Cypher injection via type
            continue
        by_type.setdefault(rtype, []).append(
            {"source": e["source"], "target": e["target"]})

    for rtype, rows in by_type.items():
        sess.run(
            f"""
            UNWIND $rows AS row
            MATCH (a {{id: row.source}})
            MATCH (b {{id: row.target}})
            MERGE (a)-[:{rtype}]->(b)
            """,
            rows=rows,
        )


def _build_chunk_rows(documents: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,        # ~400 tokens
        chunk_overlap=200,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " "],
    )
    chunk_rows: list[dict] = []
    for doc in documents:
        for i, piece in enumerate(splitter.split_text(doc["text"])):
            chunk_rows.append({
                "id": f"{doc['id']}::chunk-{i}",
                "doc_id": doc["id"],
                "text": piece,
            })
    return chunk_rows


def _load_embed_cache() -> dict:
    path = settings.embed_cache_path
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_embed_cache(cache: dict) -> None:
    os.makedirs(settings.data_dir, exist_ok=True)
    tmp = settings.embed_cache_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cache, f)
    os.replace(tmp, settings.embed_cache_path)   # atomic; a crash can't corrupt it


def _embed_chunks(embeddings, chunk_rows: list[dict]) -> None:
    """Embed in small batches with retry, persisting a disk cache after every
    batch. Re-runs (e.g. after a Neo4j crash) reuse cached vectors and skip the
    slow Ollama step entirely; a mid-run crash only loses the in-flight batch.
    Cache is keyed by content hash, so corpus edits are picked up automatically.
    """
    cache = _load_embed_cache()
    # Assign anything already cached; collect the rest to embed.
    pending = []
    for row in chunk_rows:
        key = _text_key(row["text"])
        if key in cache:
            row["embedding"] = cache[key]
        else:
            pending.append((key, row))

    if not pending:
        print(f"    all {len(chunk_rows)} chunk embeddings served from cache")
        return
    print(f"    {len(chunk_rows) - len(pending)} cached, embedding "
          f"{len(pending)} new chunks")

    done = 0
    for start in range(0, len(pending), _EMBED_BATCH):
        batch = pending[start:start + _EMBED_BATCH]
        texts = [row["text"] for _, row in batch]
        for attempt in range(1, _EMBED_RETRIES + 1):
            try:
                vectors = embeddings.embed_documents(texts)
                break
            except Exception as exc:                       # noqa: BLE001
                if attempt == _EMBED_RETRIES:
                    raise
                wait = 2 * attempt
                print(f"    embed batch @{start} failed ({exc}); "
                      f"retry {attempt}/{_EMBED_RETRIES - 1} in {wait}s")
                time.sleep(wait)
        for (key, row), vec in zip(batch, vectors):
            row["embedding"] = vec
            cache[key] = vec
        _save_embed_cache(cache)         # persist progress after each batch
        done += len(batch)
        print(f"    embedded {done}/{len(pending)} new", flush=True)


def _write_documents(sess, documents: list[dict]) -> None:
    sess.run(
        """
        UNWIND $rows AS doc
        MERGE (d:Document {id: doc.id})
        SET d.title = doc.title, d.source = doc.source,
            d.type = doc.type, d.text = doc.text
        WITH d, doc
        UNWIND doc.mentions AS mid
        MATCH (e {id: mid})
        MERGE (d)-[:MENTIONS]->(e)
        """,
        rows=[{**d, "mentions": d.get("mentions", [])} for d in documents],
    )


def _write_chunks(sess, chunk_rows: list[dict]) -> None:
    # Chunk nodes: PART_OF their document, and MENTIONS the same entities as
    # their document (so a vector hit can expand into the graph neighborhood).
    sess.run(
        """
        UNWIND $rows AS row
        MATCH (d:Document {id: row.doc_id})
        MERGE (c:Chunk {id: row.id})
        SET c.text = row.text, c.embedding = row.embedding
        MERGE (c)-[:PART_OF]->(d)
        WITH c, d
        MATCH (d)-[:MENTIONS]->(e)
        MERGE (c)-[:MENTIONS]->(e)
        """,
        rows=chunk_rows,
    )


def ingest(reset: bool = True) -> None:
    corpus = _load_corpus()
    embeddings = get_embeddings()

    # Embed BEFORE opening a Neo4j session: embedding hundreds of chunks via
    # Ollama can take minutes, and an idle Bolt connection would go defunct.
    chunk_rows = _build_chunk_rows(corpus["documents"])
    if chunk_rows:
        print(f"Embedding {len(chunk_rows)} chunks via Ollama "
              f"({embeddings.model})… this is the slow, one-time step.")
        _embed_chunks(embeddings, chunk_rows)

    node_labels = sorted({n["type"] for n in corpus["nodes"] if n.get("type")})
    setup_schema(node_labels)

    with session() as sess:
        if reset:
            wipe()
        _write_nodes(sess, corpus["nodes"])
        _write_edges(sess, corpus["edges"])
        _write_documents(sess, corpus["documents"])
        _write_chunks(sess, chunk_rows)
    n_chunks = len(chunk_rows)

    by_type: dict[str, int] = {}
    for n in corpus["nodes"]:
        by_type[n["type"]] = by_type.get(n["type"], 0) + 1
    summary = ", ".join(f"{v} {k}" for k, v in sorted(by_type.items()))
    print(f"Ingested {len(corpus['nodes'])} nodes ({summary}), "
          f"{len(corpus['edges'])} edges, {len(corpus['documents'])} documents, "
          f"{n_chunks} chunks.")


if __name__ == "__main__":
    ingest()
