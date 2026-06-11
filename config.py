"""Central configuration, loaded from environment (.env)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # Neo4j
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_username: str = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "please_change_me")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Ollama (offline)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    llm_model: str = os.getenv("LLM_MODEL", "llama3.1:8b")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    embed_dim: int = field(default_factory=lambda: _int("EMBED_DIM", 768))

    # Retrieval
    top_k: int = field(default_factory=lambda: _int("TOP_K", 8))
    seed_k: int = field(default_factory=lambda: _int("SEED_K", 6))
    max_neighbors: int = field(default_factory=lambda: _int("MAX_NEIGHBORS", 20))
    max_hops: int = field(default_factory=lambda: _int("MAX_HOPS", 2))

    # Paths
    data_dir: str = os.path.join(os.path.dirname(__file__), "data")
    corpus_path: str = os.path.join(os.path.dirname(__file__), "data", "corpus.json")


settings = Settings()
