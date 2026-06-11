"""Ingest the synthetic corpus into Neo4j: build the graph, chunk + embed docs.

Pipeline per the rag-stack-design worked example:
  clean text -> write entities + edges -> chunk documents (~400 tokens,
  semantic by heading) -> embed chunks (offline) -> store vectors + link
  chunks to the entities their parent document mentions.
"""
from __future__ import annotations

import json

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from src.graph import session, setup_schema, wipe
from src.llm import get_embeddings

# Map each entity collection to its node label.
ENTITY_LABELS = {
    "teams": "Team",
    "people": "Person",
    "services": "Service",
    "decisions": "Decision",
}


def _load_corpus() -> dict:
    with open(settings.corpus_path, encoding="utf-8") as f:
        return json.load(f)


def _write_entities(sess, corpus: dict) -> None:
    # Teams
    sess.run(
        """
        UNWIND $rows AS row
        MERGE (t:Team {id: row.id})
        SET t.name = row.name, t.domain = row.domain
        """,
        rows=corpus["teams"],
    )
    # People + MEMBER_OF
    sess.run(
        """
        UNWIND $rows AS row
        MERGE (p:Person {id: row.id})
        SET p.name = row.name, p.role = row.role, p.email = row.email
        WITH p, row
        MATCH (t:Team {id: row.team})
        MERGE (p)-[:MEMBER_OF]->(t)
        """,
        rows=corpus["people"],
    )
    # Services + OWNS + DEPENDS_ON
    sess.run(
        """
        UNWIND $rows AS row
        MERGE (s:Service {id: row.id})
        SET s.name = row.name, s.status = row.status, s.purpose = row.purpose
        WITH s, row
        MATCH (t:Team {id: row.owner})
        MERGE (t)-[:OWNS]->(s)
        WITH s, row
        UNWIND row.depends_on AS dep
        MATCH (d:Service {id: dep})
        MERGE (s)-[:DEPENDS_ON]->(d)
        """,
        rows=corpus["services"],
    )
    # Decisions + DECIDED + ABOUT
    sess.run(
        """
        UNWIND $rows AS row
        MERGE (dec:Decision {id: row.id})
        SET dec.title = row.title, dec.status = row.status, dec.date = row.date
        WITH dec, row
        MATCH (p:Person {id: row.decided_by})
        MERGE (p)-[:DECIDED]->(dec)
        WITH dec, row
        MATCH (s:Service {id: row.service})
        MERGE (dec)-[:ABOUT]->(s)
        """,
        rows=corpus["decisions"],
    )


def _write_documents_and_chunks(sess, corpus: dict, embeddings) -> int:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,        # ~400 tokens
        chunk_overlap=200,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " "],
    )

    chunk_rows: list[dict] = []
    for doc in corpus["documents"]:
        # Document node + MENTIONS edges to whatever entities it references.
        sess.run(
            """
            MERGE (d:Document {id: $id})
            SET d.title = $title, d.source = $source, d.type = $type, d.text = $text
            WITH d
            UNWIND $mentions AS mid
            MATCH (e {id: mid})
            MERGE (d)-[:MENTIONS]->(e)
            """,
            id=doc["id"], title=doc["title"], source=doc["source"],
            type=doc["type"], text=doc["text"], mentions=doc["mentions"],
        )
        for i, piece in enumerate(splitter.split_text(doc["text"])):
            chunk_rows.append({
                "id": f"{doc['id']}::chunk-{i}",
                "doc_id": doc["id"],
                "text": piece,
            })

    # Embed all chunks in one offline batch.
    vectors = embeddings.embed_documents([c["text"] for c in chunk_rows])
    for row, vec in zip(chunk_rows, vectors):
        row["embedding"] = vec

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
    return len(chunk_rows)


def ingest(reset: bool = True) -> None:
    corpus = _load_corpus()
    embeddings = get_embeddings()

    setup_schema()
    if reset:
        wipe()

    with session() as sess:
        _write_entities(sess, corpus)
        n_chunks = _write_documents_and_chunks(sess, corpus, embeddings)

    print(
        f"Ingested: {len(corpus['teams'])} teams, {len(corpus['people'])} people, "
        f"{len(corpus['services'])} services, {len(corpus['decisions'])} decisions, "
        f"{len(corpus['documents'])} documents, {n_chunks} chunks."
    )


if __name__ == "__main__":
    ingest()
