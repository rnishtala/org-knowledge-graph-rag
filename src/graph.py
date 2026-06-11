"""Neo4j connection and schema management.

Neo4j is used as BOTH the graph store (entities + relationships) and the vector
store (a native vector index over :Chunk embeddings) — the "graph + vector"
retrieval mode from the rag-stack-design skill.
"""
from __future__ import annotations

from contextlib import contextmanager

from neo4j import GraphDatabase

from config import settings

VECTOR_INDEX = "chunk_embeddings"

# Constraints keep entity ids unique so MERGE is idempotent across re-ingests.
CONSTRAINTS = [
    "CREATE CONSTRAINT person_id IF NOT EXISTS FOR (n:Person) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT team_id IF NOT EXISTS FOR (n:Team) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT service_id IF NOT EXISTS FOR (n:Service) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT decision_id IF NOT EXISTS FOR (n:Decision) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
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


def setup_schema() -> None:
    """Create uniqueness constraints and the vector index."""
    with session() as sess:
        for stmt in CONSTRAINTS:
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
