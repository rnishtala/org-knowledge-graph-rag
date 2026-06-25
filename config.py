"""Central configuration, loaded from environment (.env)."""
import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

# Keep the app fully offline: disable LangChain/LangSmith tracing so nothing
# tries to POST runs to api.smith.langchain.com (which otherwise errors and
# leaks data off-machine if the ambient shell has tracing enabled).
for _trace_var in ("LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING", "LANGSMITH_TRACING"):
    os.environ[_trace_var] = "false"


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
    seed_k: int = field(default_factory=lambda: _int("SEED_K", 10))
    max_neighbors: int = field(default_factory=lambda: _int("MAX_NEIGHBORS", 110))
    max_hops: int = field(default_factory=lambda: _int("MAX_HOPS", 2))
    # Per-seed, per-relationship-type neighbor cap during expansion. Bounds the
    # fan-out through supernodes (e.g. the contrib repo, shared signals).
    per_rel: int = field(default_factory=lambda: _int("PER_REL", 10))
    max_facts: int = field(default_factory=lambda: _int("MAX_FACTS", 80))

    # Corpus fetch (from GitHub). Token is optional but raises the API rate limit
    # from 60/hr to 5000/hr; raw files come from the CDN, which is not rate-limited.
    # github_org is a fallback — the active profile's `github_org` takes precedence.
    github_org: str = os.getenv("GITHUB_ORG", "open-telemetry")
    github_token: str = os.getenv("GITHUB_TOKEN", "")
    # 0 = fetch every collector component manifest; set a small number for quick builds.
    component_limit: int = field(default_factory=lambda: _int("COMPONENT_LIMIT", 0))
    fetch_concurrency: int = field(default_factory=lambda: _int("FETCH_CONCURRENCY", 12))

    # Active project profile. Selects profiles/<profile>.yaml and the per-profile
    # data directory, so several projects (opentelemetry, kubernetes, …) can
    # coexist without clobbering each other's corpus/embeddings/golden sets.
    profile: str = os.getenv("PROFILE", "opentelemetry")
    project_root: str = os.path.dirname(__file__)
    profiles_dir: str = os.path.join(os.path.dirname(__file__), "profiles")

    @property
    def data_dir(self) -> str:
        return os.path.join(self.project_root, "data", self.profile)

    @property
    def corpus_path(self) -> str:
        return os.path.join(self.data_dir, "corpus.json")

    @property
    def embed_cache_path(self) -> str:
        return os.path.join(self.data_dir, "embeddings.json")

    @property
    def golden_qa_path(self) -> str:
        return os.path.join(self.data_dir, "golden_qa.json")

    @property
    def golden_pr_path(self) -> str:
        return os.path.join(self.data_dir, "golden_pr_scenarios.json")

    @property
    def profile_path(self) -> str:
        return os.path.join(self.profiles_dir, f"{self.profile}.yaml")


settings = Settings()
