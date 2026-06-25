"""Load the active project profile (profiles/<name>.yaml).

A profile is the single declarative description of a project's corpus and the
app around it: which GitHub org/repos to pull, which prose docs to ingest, a
curated knowledge layer, branding (title / examples / system prompt), retrieval
tuning, and visualization colors. An optional Python hook (profiles/<name>_hook.py
or any importable module named in the profile) adds project-specific fetchers.

Anything a profile omits falls back to a sensible generic default — for retrieval
tuning and viz colors the defaults are derived from the *built corpus* (the node
and relationship types it actually contains), so a brand-new project with a
minimal YAML still gets working retrieval and a colored graph for free.
"""
from __future__ import annotations

import importlib
import json
import os
from functools import lru_cache
from types import ModuleType
from typing import Any

import yaml

from config import settings

# Relationship types that are plumbing, never traversed as "facts".
_PLUMBING_RELS = {"MENTIONS", "PART_OF"}
# Labels that are document/text infrastructure, not domain entities.
_INFRA_LABELS = {"Document", "Chunk"}

# A pleasant, high-contrast palette; types beyond it get a hashed fallback color.
_PALETTE = [
    "#FF8B00", "#00B8D9", "#36B37E", "#6554C0", "#FF5630", "#4C9AFF",
    "#FFAB00", "#8777D9", "#57D9A3", "#998DD9", "#FF7452", "#79E2F2",
    "#C1C7D0", "#FFC400", "#00C7E6", "#6B778C",
]


class Profile:
    """Thin accessor over a profile's YAML with corpus-derived fallbacks."""

    def __init__(self, name: str, data: dict[str, Any]):
        self.name = name
        self._d = data

    # -- basics --------------------------------------------------------------
    @property
    def github_org(self) -> str:
        return self._d.get("github_org") or settings.github_org

    @property
    def repos(self) -> dict:
        return self._d.get("repos") or {}

    @property
    def prose_docs(self) -> list[dict]:
        return self._d.get("prose_docs") or []

    @property
    def curated(self) -> dict:
        return self._d.get("curated") or {}

    # -- branding ------------------------------------------------------------
    @property
    def branding(self) -> dict:
        b = dict(self._d.get("branding") or {})
        b.setdefault("title", f"{self.name} Knowledge Assistant")
        b.setdefault("icon", "📚")
        b.setdefault("domain", self.name)
        b.setdefault("tagline",
                     "Graph + vector RAG over the project knowledge graph.")
        b.setdefault("examples", [])
        b.setdefault("chat_placeholder",
                     "Ask about repositories, people, dependencies…")
        b.setdefault("system_prompt", _DEFAULT_SYSTEM_PROMPT.format(
            domain=b["domain"]))
        return b

    # -- the optional Python hook -------------------------------------------
    @property
    def hook(self) -> ModuleType | None:
        mod = self._d.get("hook")
        if not mod:
            # Convention: profiles/<name>_hook.py, imported if it exists.
            candidate = os.path.join(settings.profiles_dir, f"{self.name}_hook.py")
            if not os.path.exists(candidate):
                return None
            mod = f"profiles.{self.name}_hook"
        return importlib.import_module(mod)

    # -- retrieval tuning (corpus-derived defaults) -------------------------
    def retrieval(self) -> dict:
        r = dict(self._d.get("retrieval") or {})
        meta = _corpus_meta()
        edge_types = [t for t in meta.get("edge_types", [])
                      if t not in _PLUMBING_RELS]
        node_types = [t for t in meta.get("node_types", [])
                      if t not in _INFRA_LABELS]

        r.setdefault("traversal_rels", edge_types or _GENERIC_RELS)
        # Hubs: explicitly configured, else the universally high-degree labels.
        r.setdefault("hub_labels",
                     [l for l in ("Repository", "Person", "Document")
                      if l in node_types] or ["Document"])
        # Anchors for lexical seeding: every domain entity type by default.
        r.setdefault("anchor_labels",
                     [l for l in node_types if l != "Person"] or node_types)
        # Structural (low-fan-out) rels safe to cross a hub on hop 2.
        r.setdefault("struct_rels",
                     [t for t in ("OWNS", "SPONSORS", "SUBGROUP_OF", "IMPLEMENTS",
                                  "DEPENDS_ON", "MEMBER_OF", "PARENT_OF", "PART_OF")
                      if t in (r["traversal_rels"])])
        # Fact priority: configured order first, then any remaining rels.
        pr = list(r.get("fact_priority") or [])
        for t in r["traversal_rels"]:
            if t not in pr:
                pr.append(t)
        r["fact_priority"] = pr
        return r

    # -- visualization colors (palette fallback) ----------------------------
    def viz_colors(self) -> dict:
        colors = dict(self._d.get("viz_colors") or {})
        types = _corpus_meta().get("node_types", []) + ["Document"]
        for i, t in enumerate(sorted(set(types))):
            if t not in colors:
                colors[t] = _PALETTE[i % len(_PALETTE)]
        return colors


_DEFAULT_SYSTEM_PROMPT = """You are a knowledge assistant for the {domain} \
project. You answer questions about its repositories, the people who maintain \
them, and the relationships between them, grounded in a knowledge graph.

Rules:
- Answer ONLY from the provided context (relationships + documents).
- Relationship facts from the knowledge graph are authoritative for ownership, \
maintainership, dependencies and membership. Prefer them.
- If the context does not contain the answer, say you don't have that \
information rather than guessing.
- Be concise and precise; name the specific repository, person or entity involved.
"""

# Last-resort relationship vocabulary if no corpus exists yet and the profile
# declares none (keeps Cypher valid on a cold start).
_GENERIC_RELS = ["MAINTAINS", "OWNS", "DEPENDS_ON", "MEMBER_OF", "PART_OF"]


@lru_cache(maxsize=1)
def _corpus_meta() -> dict:
    """node_types / edge_types from the built corpus, for deriving defaults."""
    try:
        with open(settings.corpus_path, encoding="utf-8") as f:
            return (json.load(f) or {}).get("meta", {})
    except (OSError, json.JSONDecodeError):
        return {}


@lru_cache(maxsize=8)
def load_profile(name: str | None = None) -> Profile:
    name = name or settings.profile
    path = os.path.join(settings.profiles_dir, f"{name}.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Profile '{name}' not found at {path}. "
            f"Create it (see profiles/example.yaml) or set PROFILE.")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Profile(name, data)


def active() -> Profile:
    return load_profile(settings.profile)
