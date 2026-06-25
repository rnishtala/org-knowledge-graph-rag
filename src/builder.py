"""Generic, project-agnostic corpus builder.

Given an active profile, this fetches everything that is universally available
for *any* GitHub org — repositories, CODEOWNERS (→ who maintains what), primary
languages, and a configured set of prose docs — merges the profile's curated
knowledge layer, then (optionally) hands off to a project-specific Python hook
for richer, convention-dependent data (e.g. OpenTelemetry's component manifests
and SIG workstreams). The result is written to data/<profile>/corpus.json in the
schema-agnostic shape the rest of the app already understands:

    { "meta": {...}, "nodes": [...], "edges": [...], "documents": [...] }

Reusable helpers (Corpus, person(), _raw/_tree/_gh, _mention_index/_link) are
exported for hooks to use, so a hook only writes the project-specific bits.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field

import httpx
import yaml

from config import settings
from src import profile as profile_mod

API = "https://api.github.com"
RAW = "https://raw.githubusercontent.com"

# Where a repo might keep a GitHub-style CODEOWNERS file.
_CODEOWNERS_PATHS = ["CODEOWNERS", ".github/CODEOWNERS", "docs/CODEOWNERS"]


# --------------------------------------------------------------------------- #
# HTTP helpers (org passed explicitly so several profiles can build in one run)
# --------------------------------------------------------------------------- #
def _client() -> httpx.Client:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "corpus-knowledge-graph-builder",
    }
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    return httpx.Client(headers=headers, timeout=30.0, follow_redirects=True)


def _gh(client: httpx.Client, path: str) -> object:
    r = client.get(f"{API}{path}")
    r.raise_for_status()
    return r.json()


def _raw(client: httpx.Client, org: str, repo: str, path: str,
         ref: str = "main") -> str | None:
    """Fetch a raw file (not rate-limited). Returns None on 404."""
    for candidate in (ref, "master"):
        r = client.get(f"{RAW}/{org}/{repo}/{candidate}/{path}")
        if r.status_code == 200:
            return r.text
        if r.status_code == 404 and candidate == ref:
            continue
    return None


def _tree(client: httpx.Client, org: str, repo: str) -> list[str]:
    """All file paths in a repo via one recursive git-tree call."""
    for ref in ("main", "master"):
        r = client.get(
            f"{API}/repos/{org}/{repo}/git/trees/{ref}?recursive=1")
        if r.status_code == 200:
            return [t["path"] for t in r.json().get("tree", [])
                    if t["type"] == "blob"]
    return []


# --------------------------------------------------------------------------- #
# Corpus accumulator
# --------------------------------------------------------------------------- #
class Corpus:
    def __init__(self) -> None:
        self._nodes: dict[str, dict] = {}
        self._edges: set[tuple[str, str, str]] = set()
        self.documents: list[dict] = []

    def node(self, id: str, type: str, name: str, **props) -> str:
        if id not in self._nodes:
            self._nodes[id] = {"id": id, "type": type, "name": name, **props}
        else:  # enrich existing (e.g. a person first seen as a codeowner)
            for k, v in props.items():
                self._nodes[id].setdefault(k, v)
        return id

    def edge(self, source: str, target: str, type: str) -> None:
        if source and target and source != target:
            self._edges.add((source, target, type))

    def has(self, id: str) -> bool:
        return id in self._nodes

    @property
    def nodes(self) -> list[dict]:
        return list(self._nodes.values())

    @property
    def edges(self) -> list[dict]:
        return [{"source": s, "target": t, "type": r}
                for s, t, r in sorted(self._edges)]


def person(c: Corpus, login: str) -> str:
    login = login.strip().lstrip("@")
    return c.node(f"person-{login.lower()}", "Person", login,
                  login=login, url=f"https://github.com/{login}")


@dataclass
class BuildContext:
    client: httpx.Client
    corpus: Corpus
    profile: profile_mod.Profile
    org: str
    repos: dict[str, str] = field(default_factory=dict)   # repo_name -> node_id


# --------------------------------------------------------------------------- #
# Generic fetchers (work on any org)
# --------------------------------------------------------------------------- #
def fetch_repos(ctx: BuildContext) -> None:
    """Org repositories, filtered by the profile's `repos` block."""
    cfg = ctx.profile.repos
    include = set(cfg.get("include") or [])
    exclude_forks = cfg.get("exclude_forks", True)
    exclude_archived = cfg.get("exclude_archived", False)
    match = re.compile(cfg["match"]) if cfg.get("match") else None

    page = 1
    while True:
        batch = _gh(ctx.client, f"/orgs/{ctx.org}/repos"
                                f"?per_page=100&page={page}&type=public")
        if not isinstance(batch, list) or not batch:
            break
        for r in batch:
            name = r["name"]
            if include and name not in include:
                continue
            if exclude_forks and r.get("fork"):
                continue
            if exclude_archived and r.get("archived"):
                continue
            if match and not match.search(name):
                continue
            nid = ctx.corpus.node(
                f"repo-{name}", "Repository", name,
                description=(r.get("description") or "").strip(),
                language=r.get("language") or "",
                stars=r.get("stargazers_count", 0),
                archived=bool(r.get("archived")),
                url=r.get("html_url", ""),
            )
            ctx.repos[name] = nid
        if len(batch) < 100:
            break
        page += 1
    print(f"  repositories: {len(ctx.repos)}")


_OWNER_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)(?:/([A-Za-z0-9._-]+))?")


def _parse_codeowners(text: str) -> set[str]:
    """GitHub CODEOWNERS → individual handles (teams @org/team are skipped)."""
    owners: set[str] = set()
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for user, team in _OWNER_RE.findall(line):
            if not team:
                owners.add(user)
    return owners


def _parse_owners_yaml(text: str) -> set[str]:
    """Kubernetes-style OWNERS (prow) → approvers + reviewers, incl. filters."""
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return set()
    if not isinstance(data, dict):
        return set()
    owners: set[str] = set()

    def collect(d: dict) -> None:
        for key in ("approvers", "reviewers"):
            for u in d.get(key) or []:
                if isinstance(u, str):
                    owners.add(u.lstrip("@"))
    collect(data)
    for spec in (data.get("filters") or {}).values():
        if isinstance(spec, dict):
            collect(spec)
    return owners


def _parse_owners_aliases(text: str) -> dict[str, list[str]]:
    """prow OWNERS_ALIASES → {alias_name: [member handles]}."""
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return {}
    return {k: [u.lstrip("@") for u in (v or []) if isinstance(u, str)]
            for k, v in (data.get("aliases") or {}).items()}


def fetch_codeowners(ctx: BuildContext) -> None:
    """Parse each repo's ownership file into Person -MAINTAINS-> Repository edges.
    Supports both GitHub CODEOWNERS and Kubernetes-style OWNERS (with
    OWNERS_ALIASES expansion), so it works on the vast majority of repos with
    zero per-project configuration."""
    n = 0
    for name, rid in ctx.repos.items():
        owners: set[str] = set()
        for path in _CODEOWNERS_PATHS:
            text = _raw(ctx.client, ctx.org, name, path)
            if text:
                owners |= _parse_codeowners(text)
                break
        if not owners:                       # fall back to a prow OWNERS file
            text = _raw(ctx.client, ctx.org, name, "OWNERS")
            if text:
                raw = _parse_owners_yaml(text)
                aliases_text = _raw(ctx.client, ctx.org, name, "OWNERS_ALIASES")
                amap = _parse_owners_aliases(aliases_text) if aliases_text else {}
                for o in raw:                # expand aliases to real handles
                    owners.update(amap.get(o, [o]))
        for login in owners:
            ctx.corpus.edge(person(ctx.corpus, login), rid, "MAINTAINS")
            n += 1
    print(f"  codeowner edges: {n}")


def add_curated(ctx: BuildContext) -> None:
    """Curated nodes/edges declared inline in the profile YAML."""
    cur = ctx.profile.curated
    for nd in cur.get("nodes") or []:
        props = {k: v for k, v in nd.items()
                 if k not in ("id", "type", "name")}
        ctx.corpus.node(nd["id"], nd["type"], nd.get("name", nd["id"]), **props)
    for e in cur.get("edges") or []:
        ctx.corpus.edge(e["source"], e["target"], e["type"])
    # Repo-name-keyed edges, resolved against the fetched repositories.
    for e in cur.get("repo_edges") or []:
        s = ctx.repos.get(e["source_repo"])
        t = ctx.repos.get(e["target_repo"])
        if s and t:
            ctx.corpus.edge(s, t, e["type"])


# --------------------------------------------------------------------------- #
# Documents (generic per-entity prose + configured real prose docs)
# --------------------------------------------------------------------------- #
def _mention_index(c: Corpus) -> list[tuple[re.Pattern, str]]:
    """Word-boundary matchers linking prose to entities it names. Reads any
    `aliases` list on a node so synonyms match too."""
    pats: list[tuple[re.Pattern, str]] = []
    for n in c.nodes:
        terms = {n["name"], *(n.get("aliases") or [])}
        for term in terms:
            if not term or len(term) < 4:     # skip tiny/ambiguous tokens
                continue
            pats.append((re.compile(rf"\b{re.escape(term)}\b", re.I), n["id"]))
    return pats


def _link(text: str, index: list[tuple[re.Pattern, str]], cap: int = 25) -> list[str]:
    found: list[str] = []
    for pat, nid in index:
        if pat.search(text):
            found.append(nid)
            if len(found) >= cap:
                break
    return sorted(set(found))


def build_documents(ctx: BuildContext) -> None:
    """Generic doc synthesis: one concise doc per entity describing it and its
    relationships (both directions), plus the configured prose docs. Each doc
    carries MENTIONS so a vector hit can expand into the graph."""
    c = ctx.corpus
    by_id = {n["id"]: n for n in c.nodes}
    out_edges: dict[str, list[tuple[str, str]]] = {}
    in_edges: dict[str, list[tuple[str, str]]] = {}
    for e in c.edges:
        out_edges.setdefault(e["source"], []).append((e["type"], e["target"]))
        in_edges.setdefault(e["target"], []).append((e["type"], e["source"]))

    def rels_summary(nid: str, limit: int = 12) -> str:
        parts: list[str] = []
        for rt, tgt in out_edges.get(nid, [])[:limit]:
            t = by_id.get(tgt)
            if t:
                parts.append(f"{rt.lower().replace('_', ' ')} {t['name']}")
        for rt, src in in_edges.get(nid, [])[:limit]:
            s = by_id.get(src)
            if s:
                parts.append(f"{s['name']} {rt.lower().replace('_', ' ')} this")
        return "; ".join(parts)

    docs: list[dict] = []
    for n in c.nodes:
        desc = n.get("desc") or n.get("description") or ""
        rels = rels_summary(n["id"])
        text = (f"# {n['name']} ({n['type']})\n\n{desc}\n\n"
                + (f"Relationships: {rels}." if rels else ""))
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": n["type"], "type": n["type"].lower(),
                     "text": text.strip(), "mentions": [n["id"]]})

    index = _mention_index(c)
    for pd in ctx.profile.prose_docs:
        body = _raw(ctx.client, ctx.org, pd["repo"], pd["path"], pd.get("ref", "main"))
        if not body:
            continue
        body = body[:12000]
        docs.append({
            "id": f"doc-prose-{pd['repo']}-{pd['path'].replace('/', '-')}",
            "title": pd.get("title", pd["path"]), "source": pd["repo"],
            "type": pd.get("type", "doc"), "text": body,
            "mentions": _link(body, index)})

    c.documents = docs
    print(f"  documents: {len(docs)}")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_corpus() -> dict:
    prof = profile_mod.active()
    org = prof.github_org
    with _client() as client:
        ctx = BuildContext(client=client, corpus=Corpus(), profile=prof, org=org)
        print(f"Building '{prof.name}' corpus from GitHub org '{org}' …")
        fetch_repos(ctx)
        if not ctx.repos:
            raise RuntimeError(
                "Could not fetch org repositories — check network / GITHUB_TOKEN.")

        # Generic fetchers (apply to any org).
        if prof.repos.get("codeowners", True):
            fetch_codeowners(ctx)
        add_curated(ctx)

        # Project-specific enrichment, if the profile provides a hook.
        hook = prof.hook
        if hook and hasattr(hook, "enrich"):
            hook.enrich(ctx)

        # Documents: a hook may override synthesis for richer prose.
        if hook and hasattr(hook, "build_documents"):
            hook.build_documents(ctx)
        else:
            build_documents(ctx)

    node_types = sorted({n["type"] for n in ctx.corpus.nodes})
    edge_types = sorted({e["type"] for e in ctx.corpus.edges})
    return {
        "meta": {
            "profile": prof.name,
            "org": org,
            "source": "github (live) + curated knowledge layer",
            "node_count": len(ctx.corpus.nodes),
            "edge_count": len(ctx.corpus.edges),
            "node_types": node_types,
            "edge_types": edge_types,
        },
        "nodes": ctx.corpus.nodes,
        "edges": ctx.corpus.edges,
        "documents": ctx.corpus.documents,
    }


def main() -> None:
    corpus = build_corpus()
    os.makedirs(settings.data_dir, exist_ok=True)
    with open(settings.corpus_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    by_type: dict[str, int] = {}
    for n in corpus["nodes"]:
        by_type[n["type"]] = by_type.get(n["type"], 0) + 1
    print(f"\nWrote {settings.corpus_path}")
    print(f"Nodes: {corpus['meta']['node_count']}  "
          f"Edges: {corpus['meta']['edge_count']}  "
          f"Documents: {len(corpus['documents'])}")
    print("By type:", json.dumps(by_type, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:                          # noqa: BLE001
        print(f"\nBuild failed: {exc}", file=sys.stderr)
        sys.exit(1)
