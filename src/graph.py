"""Neo4j connection and schema management.

Neo4j is used as BOTH the graph store (entities + relationships) and the vector
store (a native vector index over :Chunk embeddings) — the "graph + vector"
retrieval mode from the rag-stack-design skill.
"""
from __future__ import annotations

import re
from contextlib import contextmanager

from neo4j import GraphDatabase

from config import settings

VECTOR_INDEX = "chunk_embeddings"

# Labels that always exist regardless of project (document/text infrastructure).
INFRA_LABELS = ["Document", "Chunk"]
# Cypher-safe label guard (also used by ingest to validate node types).
LABEL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def _constraints(labels: list[str]) -> list[str]:
    """One uniqueness constraint on `id` per label, so MERGE is idempotent."""
    return [
        f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
        f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
        for label in labels if LABEL_RE.match(label)
    ]


def get_driver():
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )


@contextmanager
def session():
    driver = get_driver()
    try:
        with driver.session(database=settings.neo4j_database) as sess:
            yield sess
    finally:
        driver.close()


def setup_schema(node_labels: list[str] | None = None) -> None:
    """Create uniqueness constraints (one per node label present in the corpus,
    plus the infra labels) and the vector index."""
    labels = list(dict.fromkeys((node_labels or []) + INFRA_LABELS))
    with session() as sess:
        for stmt in _constraints(labels):
            sess.run(stmt)
        sess.run(
            f"""
            CREATE VECTOR INDEX {VECTOR_INDEX} IF NOT EXISTS
            FOR (c:Chunk) ON (c.embedding)
            OPTIONS {{ indexConfig: {{
                `vector.dimensions`: $dim,
                `vector.similarity_function`: 'cosine'
            }} }}
            """,
            dim=settings.embed_dim,
        )


def wipe() -> None:
    """Delete all data (not the index/constraints). Useful for clean re-ingest."""
    with session() as sess:
        sess.run("MATCH (n) DETACH DELETE n")
