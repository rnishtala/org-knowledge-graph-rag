"""Generate a synthetic Product + Engineering org-knowledge corpus, offline.

Produces `data/corpus.json` with explicit entities and relationships plus
natural-language documents (Confluence-style pages, Jira tickets, ADRs) that
mention those entities. Ingestion turns this into a Neo4j graph + vector index.

The data is structured on purpose: rather than relying on a flaky LLM extraction
step, the generator emits entities/edges directly (and embeds the same names in
prose so vector search has real text to match). Deterministic via a fixed seed.
"""
from __future__ import annotations

import json
import os
import random

from faker import Faker

from config import settings

SEED = 42

# ---- Static org skeleton ---------------------------------------------------

TEAMS = [
    # Engineering
    {"id": "team-payments-eng", "name": "Payments Platform", "domain": "Engineering"},
    {"id": "team-identity", "name": "Identity", "domain": "Engineering"},
    {"id": "team-search", "name": "Search Infrastructure", "domain": "Engineering"},
    {"id": "team-data", "name": "Data Platform", "domain": "Engineering"},
    {"id": "team-mobile", "name": "Mobile", "domain": "Engineering"},
    # Product
    {"id": "team-payments-prod", "name": "Payments Product", "domain": "Product"},
    {"id": "team-growth", "name": "Growth", "domain": "Product"},
    {"id": "team-core-prod", "name": "Core Product", "domain": "Product"},
]

SERVICES = [
    {"id": "svc-billing-api", "name": "billing-api", "owner": "team-payments-eng",
     "status": "production",
     "purpose": "issues invoices and processes recurring subscription charges"},
    {"id": "svc-payments-gateway", "name": "payments-gateway", "owner": "team-payments-eng",
     "status": "production",
     "purpose": "talks to external payment processors and settles transactions"},
    {"id": "svc-auth-service", "name": "auth-service", "owner": "team-identity",
     "status": "production",
     "purpose": "handles authentication, sessions, and token issuance"},
    {"id": "svc-user-profile", "name": "user-profile", "owner": "team-identity",
     "status": "production",
     "purpose": "stores user account details and preferences"},
    {"id": "svc-search-indexer", "name": "search-indexer", "owner": "team-search",
     "status": "production",
     "purpose": "builds and maintains the search index from upstream events"},
    {"id": "svc-search-query", "name": "search-query", "owner": "team-search",
     "status": "production",
     "purpose": "serves low-latency search queries to clients"},
    {"id": "svc-event-bus", "name": "event-bus", "owner": "team-data",
     "status": "production",
     "purpose": "the org-wide Kafka event backbone all services publish to"},
    {"id": "svc-data-warehouse", "name": "data-warehouse", "owner": "team-data",
     "status": "production",
     "purpose": "central analytics warehouse used for reporting and metrics"},
    {"id": "svc-notification-service", "name": "notification-service", "owner": "team-data",
     "status": "production",
     "purpose": "sends email and push notifications triggered by domain events"},
    {"id": "svc-mobile-bff", "name": "mobile-bff", "owner": "team-mobile",
     "status": "production",
     "purpose": "backend-for-frontend that aggregates APIs for the mobile app"},
    {"id": "svc-feature-flags", "name": "feature-flags", "owner": "team-core-prod",
     "status": "production",
     "purpose": "runtime feature flagging and gradual rollout control"},
    {"id": "svc-analytics-pipeline", "name": "analytics-pipeline", "owner": "team-data",
     "status": "beta",
     "purpose": "streaming pipeline computing product engagement metrics"},
]

# service_id -> list of service_ids it depends on
DEPENDS_ON = {
    "svc-billing-api": ["svc-payments-gateway", "svc-auth-service", "svc-event-bus"],
    "svc-payments-gateway": ["svc-event-bus"],
    "svc-search-indexer": ["svc-event-bus"],
    "svc-search-query": ["svc-search-indexer", "svc-auth-service"],
    "svc-notification-service": ["svc-event-bus", "svc-user-profile"],
    "svc-data-warehouse": ["svc-event-bus"],
    "svc-analytics-pipeline": ["svc-event-bus", "svc-data-warehouse"],
    "svc-mobile-bff": ["svc-auth-service", "svc-user-profile", "svc-billing-api",
                       "svc-search-query", "svc-feature-flags"],
    "svc-user-profile": ["svc-auth-service"],
}

ROLES_ENG = ["Software Engineer", "Senior Engineer", "Staff Engineer",
             "Engineering Manager"]
ROLES_PROD = ["Product Manager", "Senior PM", "Product Designer",
              "Director of Product"]

DECISION_TEMPLATES = [
    ("Adopt event sourcing in {svc}",
     "We will move {svc} to an event-sourced model, publishing all state changes "
     "to event-bus. This decouples {svc} from downstream consumers and gives us a "
     "replayable audit log. Trade-off: higher operational complexity."),
    ("Split read and write paths for {svc}",
     "{svc} will adopt CQRS, separating the write model from read-optimized "
     "projections. This lets the read path scale independently under load."),
    ("Standardize on OAuth2 for {svc}",
     "All inbound traffic to {svc} must authenticate via auth-service using OAuth2 "
     "bearer tokens. Legacy API keys are deprecated and will be removed next quarter."),
    ("Migrate {svc} to the shared data-warehouse",
     "Analytics for {svc} will be consolidated into data-warehouse rather than "
     "per-service stores, so reporting is consistent across the org."),
    ("Introduce a circuit breaker around {svc}",
     "Callers of {svc} must wrap requests in a circuit breaker to contain cascading "
     "failures observed during the last incident."),
    ("Deprecate direct DB access to {svc}",
     "External teams may no longer query {svc}'s database directly; all access goes "
     "through its public API. This restores a clean ownership boundary."),
]

DECISION_STATUS = ["Accepted", "Accepted", "Accepted", "Proposed", "Superseded"]


def build_corpus() -> dict:
    rnd = random.Random(SEED)
    fake = Faker()
    Faker.seed(SEED)

    svc_by_id = {s["id"]: s for s in SERVICES}
    team_by_id = {t["id"]: t for t in TEAMS}

    # ---- People -----------------------------------------------------------
    people: list[dict] = []
    team_members: dict[str, list[str]] = {t["id"]: [] for t in TEAMS}
    pid = 0
    for team in TEAMS:
        roles = ROLES_ENG if team["domain"] == "Engineering" else ROLES_PROD
        n = rnd.randint(3, 5)
        for i in range(n):
            pid += 1
            name = fake.name()
            # First member of each team is its lead (manager/director role).
            role = roles[-1] if i == 0 else rnd.choice(roles[:-1])
            person_id = f"person-{pid}"
            email = (name.lower().replace(" ", ".").replace("'", "") + "@example.com")
            people.append({
                "id": person_id, "name": name, "role": role,
                "email": email, "team": team["id"],
            })
            team_members[team["id"]].append(person_id)

    person_by_id = {p["id"]: p for p in people}

    # ---- Decisions (ADRs) -------------------------------------------------
    decisions: list[dict] = []
    used = set()
    for i in range(12):
        svc = rnd.choice(SERVICES)
        tmpl = rnd.choice(DECISION_TEMPLATES)
        key = (svc["id"], tmpl[0])
        if key in used:
            continue
        used.add(key)
        # Decided by a senior person on the owning team if possible.
        owners = team_members.get(svc["owner"], [])
        decider = rnd.choice(owners) if owners else rnd.choice(people)["id"]
        title = tmpl[0].format(svc=svc["name"])
        body = tmpl[1].format(svc=svc["name"])
        year = 2024 + (i % 2)
        date = f"{year}-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}"
        decisions.append({
            "id": f"adr-{i + 1}", "title": title, "status": rnd.choice(DECISION_STATUS),
            "date": date, "service": svc["id"], "decided_by": decider, "body": body,
        })

    # ---- Documents --------------------------------------------------------
    documents: list[dict] = []

    def add_doc(doc_id, title, source, dtype, text, mentions):
        documents.append({
            "id": doc_id, "title": title, "source": source, "type": dtype,
            "text": text.strip(), "mentions": sorted(set(mentions)),
        })

    # Service architecture / runbook pages (Confluence).
    for svc in SERVICES:
        team = team_by_id[svc["owner"]]
        lead = person_by_id[team_members[svc["owner"]][0]]
        deps = DEPENDS_ON.get(svc["id"], [])
        dep_names = [svc_by_id[d]["name"] for d in deps]
        dep_sentence = (
            f"It depends on {', '.join(dep_names)}." if dep_names
            else "It has no upstream service dependencies."
        )
        text = (
            f"# {svc['name']} — Architecture & Runbook\n\n"
            f"{svc['name']} is a {svc['status']} service owned by the {team['name']} "
            f"team. {svc['purpose'].capitalize()}. {dep_sentence}\n\n"
            f"The {team['name']} team owns {svc['name']} end to end, including "
            f"on-call. {lead['name']} ({lead['role']}) is the team lead and the "
            f"primary point of contact for escalations. For routine questions, reach "
            f"out in the team's channel.\n\n"
            f"## Operations\n"
            f"{svc['name']} publishes and consumes events over event-bus. During "
            f"incidents, check upstream dependencies first ({', '.join(dep_names) or 'none'}) "
            f"before paging the owning team."
        )
        mentions = [svc["id"], svc["owner"], lead["id"], *deps]
        add_doc(f"doc-svc-{svc['id']}", f"{svc['name']} Architecture & Runbook",
                "Confluence", "page", text, mentions)

    # Team pages (Confluence).
    for team in TEAMS:
        members = [person_by_id[m] for m in team_members[team["id"]]]
        lead = members[0]
        owned = [s for s in SERVICES if s["owner"] == team["id"]]
        owned_names = [s["name"] for s in owned]
        member_lines = "\n".join(
            f"- {m['name']} — {m['role']}" for m in members
        )
        owns_sentence = (
            f"The team owns the following services: {', '.join(owned_names)}."
            if owned_names else "The team does not directly own a backend service."
        )
        text = (
            f"# {team['name']} Team ({team['domain']})\n\n"
            f"The {team['name']} team sits in the {team['domain']} organization and "
            f"is led by {lead['name']} ({lead['role']}). {owns_sentence}\n\n"
            f"## Members\n{member_lines}\n"
        )
        mentions = [team["id"], *[m["id"] for m in members], *[s["id"] for s in owned]]
        add_doc(f"doc-team-{team['id']}", f"{team['name']} Team Page",
                "Confluence", "page", text, mentions)

    # ADR documents.
    for adr in decisions:
        svc = svc_by_id[adr["service"]]
        decider = person_by_id[adr["decided_by"]]
        text = (
            f"# {adr['id'].upper()}: {adr['title']}\n\n"
            f"Status: {adr['status']} | Date: {adr['date']} | "
            f"Decided by: {decider['name']} ({decider['role']})\n\n"
            f"## Context & Decision\n{adr['body']}\n\n"
            f"This decision concerns the {svc['name']} service."
        )
        mentions = [adr["service"], adr["decided_by"]]
        add_doc(f"doc-{adr['id']}", f"{adr['id'].upper()}: {adr['title']}",
                "ADR", "adr", text, mentions)

    # Jira tickets (incidents / tasks).
    ticket_templates = [
        ("Incident: elevated latency on {svc}",
         "Users reported slow responses from {svc}. On investigation the root cause "
         "was a saturated dependency. {person} from {team} led the mitigation and "
         "added a dashboard alert. Follow-up: revisit the circuit breaker around {svc}."),
        ("Task: add metrics for {svc}",
         "{person} ({team}) will instrument {svc} and ship engagement metrics into "
         "the data-warehouse so Product can track adoption."),
        ("Bug: {svc} drops events under load",
         "Under peak load {svc} occasionally fails to publish to event-bus. {person} "
         "from {team} is implementing a retry with backoff."),
    ]
    for i in range(14):
        svc = rnd.choice(SERVICES)
        owners = team_members.get(svc["owner"], [])
        person = person_by_id[rnd.choice(owners)] if owners else rnd.choice(people)
        team = team_by_id[svc["owner"]]
        tmpl = rnd.choice(ticket_templates)
        title = tmpl[0].format(svc=svc["name"])
        text = tmpl[1].format(svc=svc["name"], person=person["name"], team=team["name"])
        mentions = [svc["id"], person["id"], svc["owner"]]
        add_doc(f"doc-jira-{i + 1}", f"JIRA-{1000 + i}: {title}",
                "Jira", "ticket", f"# {title}\n\n{text}", mentions)

    return {
        "teams": TEAMS,
        "people": people,
        "services": [
            {**s, "depends_on": DEPENDS_ON.get(s["id"], [])} for s in SERVICES
        ],
        "decisions": decisions,
        "documents": documents,
    }


def main() -> None:
    corpus = build_corpus()
    os.makedirs(settings.data_dir, exist_ok=True)
    with open(settings.corpus_path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, indent=2)
    counts = {k: len(v) for k, v in corpus.items()}
    print(f"Wrote {settings.corpus_path}")
    print("Entity/doc counts:", counts)


if __name__ == "__main__":
    main()
