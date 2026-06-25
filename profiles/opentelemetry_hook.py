"""OpenTelemetry-specific corpus enrichment (the reference Python hook).

The generic builder (src/builder.py) handles repositories and the universal
bits. This hook adds everything that depends on OpenTelemetry's particular
conventions and is not cleanly generalizable:

  * the curated conceptual layer (signals / specs / concepts) from src.curated,
  * governance bodies + memberships          (community/people.yml),
  * SIGs, repo ownership, TC sponsors         (community/workstreams.yml),
  * Collector + contrib component manifests   (per-component metadata.yaml),
  * semantic-convention groups, OTEP index,
  * and richer per-entity document prose (overrides the generic synthesis).

A hook implements `enrich(ctx)` (add nodes/edges) and may implement
`build_documents(ctx)` to override document synthesis. Both receive the
builder's BuildContext and reuse its helpers.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor

import yaml

from config import settings
from src import curated
from src.builder import BuildContext, _gh, _link, _mention_index, _raw, _tree, person

COMMUNITY = "community"
COMPONENT_CLASSES = {"receiver", "processor", "exporter", "connector", "extension"}
MAX_OTEPS = int(os.getenv("MAX_OTEPS", "160"))


# --------------------------------------------------------------------------- #
# Curated conceptual layer (signals / specs / concepts + cross-repo edges)
# --------------------------------------------------------------------------- #
def add_curated(ctx: BuildContext) -> dict[str, str]:
    c, repos = ctx.corpus, ctx.repos
    signal_ids: dict[str, str] = {}
    for s in curated.SIGNALS:
        signal_ids[s["name"]] = c.node(s["id"], "Signal", s["name"],
                                       desc=s["desc"], aliases=s.get("aliases") or [])
    for sp in curated.SPECS:
        c.node(sp["id"], "Spec", sp["name"], area=sp["area"], desc=sp["desc"])
    for co in curated.CONCEPTS:
        c.node(co["id"], "Concept", co["name"], desc=co["desc"])

    for spec_id, sigs in curated.SPEC_COVERS_SIGNAL.items():
        for sig in sigs:
            c.edge(spec_id, sig, "DEFINES")
    for spec_id, concepts in curated.SPEC_DEFINES_CONCEPT.items():
        for con in concepts:
            c.edge(spec_id, con, "DEFINES")
    for con, sig in curated.CONCEPT_RELATES_SIGNAL.items():
        c.edge(con, sig, "ABOUT")

    for repo, deps in curated.REPO_DEPENDS_ON.items():
        if repo in repos:
            for dep in deps:
                if dep in repos:
                    c.edge(repos[repo], repos[dep], "DEPENDS_ON")
    for repo, specs in curated.REPO_IMPLEMENTS_SPEC.items():
        if repo in repos:
            for spec_id in specs:
                c.edge(repos[repo], spec_id, "IMPLEMENTS")
    return signal_ids


# --------------------------------------------------------------------------- #
# Live fetchers
# --------------------------------------------------------------------------- #
def fetch_people_and_governance(ctx: BuildContext) -> None:
    text = _raw(ctx.client, ctx.org, COMMUNITY, "people.yml")
    if not text:
        print("  people.yml: unavailable, skipping")
        return
    data = yaml.safe_load(text) or {}
    teams = data.get("teams", {})
    bodies = {
        "governance-committee": ("gov-gc", "Governance Committee"),
        "technical-committee": ("gov-tc", "Technical Committee"),
        "spec-sponsors": ("gov-spec-sponsors", "Specification Sponsors"),
    }
    n_people = 0
    for team_key, (body_id, body_name) in bodies.items():
        members = teams.get(team_key) or []
        if not members:
            continue
        ctx.corpus.node(body_id, "GovernanceBody", body_name)
        for login in members:
            ctx.corpus.edge(person(ctx.corpus, login), body_id, "MEMBER_OF")
            n_people += 1
    print(f"  governance bodies + memberships: {n_people}")


def fetch_sigs(ctx: BuildContext) -> None:
    text = _raw(ctx.client, ctx.org, COMMUNITY, "workstreams.yml")
    if not text:
        print("  workstreams.yml: unavailable, skipping SIGs")
        return
    items = yaml.safe_load(text) or []
    c, repos = ctx.corpus, ctx.repos
    sig_ids: dict[str, str] = {}
    parents: list[tuple[str, str]] = []
    n_owns = 0
    for it in items:
        if it.get("kind") != "sig":
            continue
        sid = f"sig-{it['id']}"
        slack = ""
        repo_links: list[str] = []
        for res in it.get("resources") or []:
            if "slack" in res:
                slack = (res["slack"] or {}).get("name", "")
            if "repository" in res:
                repo_links.append(res["repository"])
        c.node(sid, "SIG", it.get("name", it["id"]),
               category=it.get("sigCategory", ""), slack=slack)
        sig_ids[it["id"]] = sid
        if it.get("parent") and it["parent"] != "none":
            parents.append((it["id"], it["parent"]))
        for p in it.get("people") or []:
            sponsor = p.get("tcSponsor") if isinstance(p, dict) else None
            if isinstance(sponsor, dict) and sponsor.get("username"):
                c.edge(person(c, sponsor["username"]), sid, "SPONSORS")
        for link in repo_links:
            repo_name = link.split("/")[-1]
            if repo_name in repos:
                c.edge(sid, repos[repo_name], "OWNS")
                n_owns += 1
    for child, parent in parents:
        if child in sig_ids and parent in sig_ids:
            c.edge(sig_ids[child], sig_ids[parent], "SUBGROUP_OF")
    print(f"  SIGs: {len(sig_ids)} ({n_owns} repo-ownership edges)")


def fetch_components(ctx: BuildContext, signal_ids: dict[str, str]) -> None:
    c, repos = ctx.corpus, ctx.repos
    targets = [r for r in ("opentelemetry-collector",
                           "opentelemetry-collector-contrib") if r in repos]
    manifests: list[tuple[str, str]] = []
    for repo in targets:
        for path in _tree(ctx.client, ctx.org, repo):
            parts = path.split("/")
            if (path.endswith("/metadata.yaml") and len(parts) == 3
                    and parts[0] in COMPONENT_CLASSES):
                manifests.append((repo, path))
    if settings.component_limit:
        manifests = manifests[: settings.component_limit]

    def load(item: tuple[str, str]) -> tuple[str, str, dict | None]:
        repo, path = item
        raw = _raw(ctx.client, ctx.org, repo, path)
        try:
            return repo, path, (yaml.safe_load(raw) if raw else None)
        except yaml.YAMLError:
            return repo, path, None

    n_comp = 0
    with ThreadPoolExecutor(max_workers=settings.fetch_concurrency) as pool:
        for repo, path, meta in pool.map(load, manifests):
            cls, name = path.split("/")[0], path.split("/")[1]
            meta = meta or {}
            status = meta.get("status") or {}
            stability = status.get("stability") or {}
            order = ["stable", "beta", "alpha", "development", "deprecated",
                     "unmaintained"]
            level = next((lv for lv in order if lv in stability), "unknown")
            sigs = sorted({s for sl in stability.values() for s in (sl or [])})
            cid = c.node(
                f"comp-{repo}-{cls}-{name}", "Component",
                meta.get("display_name") or name,
                component=name, klass=cls, stability=level,
                distributions=status.get("distributions") or [],
                repo=repo,
            )
            c.edge(cid, repos[repo], "IN_REPO")
            for s in sigs:
                if s in signal_ids:
                    c.edge(cid, signal_ids[s], "SUPPORTS")
            for owner in (status.get("codeowners") or {}).get("active") or []:
                c.edge(person(c, owner), cid, "MAINTAINS")
            n_comp += 1
    print(f"  collector components: {n_comp} (from {len(targets)} repos)")


def fetch_semconv(ctx: BuildContext) -> None:
    repo = "semantic-conventions"
    listing = _gh(ctx.client, f"/repos/{ctx.org}/{repo}/contents/model")
    if not isinstance(listing, list):
        print("  semantic conventions: unavailable")
        return
    n = 0
    for entry in listing:
        if entry.get("type") != "dir":
            continue
        group = entry["name"]
        sid = ctx.corpus.node(f"semconv-{group}", "SemanticConvention", group,
                              area=group)
        if repo in ctx.repos:
            ctx.corpus.edge(sid, ctx.repos[repo], "IN_REPO")
        n += 1
    print(f"  semantic-convention groups: {n}")


def fetch_oteps(ctx: BuildContext) -> None:
    paths = _tree(ctx.client, ctx.org, "oteps")
    texts = [p for p in paths if p.startswith("text/") and p.endswith(".md")
             and "README" not in p and "template" not in p.lower()]
    n = 0
    for path in sorted(texts)[:MAX_OTEPS]:
        fname = path.split("/")[-1][:-3]
        m = re.match(r"(\d+)-(.*)", fname)
        if m:
            num, slug = m.group(1), m.group(2)
            ctx.corpus.node(f"otep-{num}", "OTEP",
                            f"OTEP {num}: {slug.replace('-', ' ')}",
                            number=num, slug=slug)
        else:
            ctx.corpus.node(f"otep-{fname}", "OTEP",
                            f"OTEP: {fname.replace('-', ' ')}", slug=fname)
        n += 1
    print(f"  OTEPs: {n}")


# --------------------------------------------------------------------------- #
# Hook entry points
# --------------------------------------------------------------------------- #
def enrich(ctx: BuildContext) -> None:
    signal_ids = add_curated(ctx)
    fetch_people_and_governance(ctx)
    fetch_sigs(ctx)
    fetch_components(ctx, signal_ids)
    fetch_semconv(ctx)
    fetch_oteps(ctx)


def build_documents(ctx: BuildContext) -> None:
    """Richer, OpenTelemetry-aware document synthesis (overrides the generic
    builder version). Each entity gets concise prose plus its relationships;
    governance bodies list their members; components state stability + signals.
    """
    c = ctx.corpus
    docs: list[dict] = []
    by_id = {n["id"]: n for n in c.nodes}
    out_edges: dict[str, list[tuple[str, str]]] = {}
    for e in c.edges:
        out_edges.setdefault(e["source"], []).append((e["type"], e["target"]))

    def rel_phrases(nid: str, limit: int = 8) -> str:
        phrases = []
        for rtype, tgt in out_edges.get(nid, [])[:limit]:
            t = by_id.get(tgt)
            if t:
                phrases.append(f"{rtype.lower().replace('_', ' ')} {t['name']}")
        return ("; ".join(phrases)) if phrases else ""

    for n in c.nodes:
        if n["type"] != "Repository":
            continue
        rels = rel_phrases(n["id"])
        text = (f"# {n['name']} (repository)\n\n{n.get('description','')}\n\n"
                f"Primary language: {n.get('language') or 'n/a'}. "
                + (f"This repository {rels}." if rels else ""))
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": "GitHub", "type": "repository",
                     "text": text.strip(), "mentions": [n["id"]]})

    for n in c.nodes:
        if n["type"] != "Component":
            continue
        sup = [by_id[t]["name"] for rt, t in out_edges.get(n["id"], [])
               if rt == "SUPPORTS"]
        cls = n.get("klass", "")
        text = (f"# {n['name']} ({cls})\n\n"
                f"{n['name']} is a {n.get('stability','')} {cls} that "
                f"{curated.CLASS_DESC.get(cls, 'is a Collector component')}. "
                + (f"Supported signals: {', '.join(sup)}. " if sup else "")
                + (f"Distributions: {', '.join(n.get('distributions') or [])}. "
                   if n.get("distributions") else "")
                + f"It lives in the {n.get('repo','')} repository.")
        docs.append({"id": f"doc-{n['id']}", "title": f"{n['name']} ({cls})",
                     "source": "Collector", "type": "component",
                     "text": text.strip(), "mentions": [n["id"]]})

    members_of: dict[str, list[str]] = {}
    for e in c.edges:
        if e["type"] == "MEMBER_OF" and by_id.get(e["target"], {}).get("type") \
                == "GovernanceBody":
            members_of.setdefault(e["target"], []).append(e["source"])
    for n in c.nodes:
        if n["type"] != "GovernanceBody":
            continue
        member_ids = members_of.get(n["id"], [])
        logins = [by_id[m]["name"] for m in member_ids if m in by_id]
        text = (f"# OpenTelemetry {n['name']}\n\n"
                f"The OpenTelemetry {n['name']} has {len(logins)} members: "
                f"{', '.join(logins)}.")
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": "community", "type": "governance",
                     "text": text, "mentions": [n["id"], *member_ids]})

    for n in c.nodes:
        if n["type"] != "SIG":
            continue
        rels = rel_phrases(n["id"])
        text = (f"# {n['name']} (Special Interest Group)\n\n"
                f"The {n['name']} SIG works in the {n.get('category','')} area"
                + (f", coordinating in Slack {n.get('slack')}" if n.get("slack") else "")
                + ". " + (f"It {rels}." if rels else ""))
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": "community", "type": "sig",
                     "text": text.strip(), "mentions": [n["id"]]})

    for n in c.nodes:
        if n["type"] not in {"Signal", "Spec", "Concept"}:
            continue
        rels = rel_phrases(n["id"])
        text = (f"# {n['name']} ({n['type']})\n\n{n.get('desc','')}\n\n"
                + (f"In the OpenTelemetry graph it {rels}." if rels else ""))
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": "OpenTelemetry", "type": n["type"].lower(),
                     "text": text.strip(), "mentions": [n["id"]]})

    for n in c.nodes:
        if n["type"] != "SemanticConvention":
            continue
        text = (f"# {n['name']} semantic conventions\n\n"
                f"Standardized OpenTelemetry attribute definitions for the "
                f"'{n['name']}' domain, defined in the semantic-conventions "
                f"repository.")
        docs.append({"id": f"doc-{n['id']}", "title": f"{n['name']} conventions",
                     "source": "semantic-conventions", "type": "semconv",
                     "text": text, "mentions": [n["id"]]})

    for n in c.nodes:
        if n["type"] != "OTEP":
            continue
        text = (f"# {n['name']}\n\nAn OpenTelemetry Enhancement Proposal (OTEP) "
                f"describing a design change to OpenTelemetry.")
        docs.append({"id": f"doc-{n['id']}", "title": n["name"],
                     "source": "oteps", "type": "otep",
                     "text": text, "mentions": [n["id"]]})

    # Real prose docs (paths declared in the profile YAML), auto-linked.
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
