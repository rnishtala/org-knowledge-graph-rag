"""Evaluate retrieval + answering (and external review agents) against the golden
datasets in `data/`.

Two golden sets, two uses:

  * golden_qa.json          — knowledge questions with the entities and graph
                              facts a grounded answer must surface. Scored with
                              `evaluate_qa()` → entity recall + fact coverage
                              (and, optionally, generated-answer keyword overlap).

  * golden_pr_scenarios.json — code-change scenarios with the reviewers, affected
                              dependents and grounding facts a correct review
                              needs. `evaluate_pr()` scores whether retrieval
                              surfaces them; `score_review()` scores an *external*
                              PR-review agent's findings against the expected ones.

This is the harness that makes the corpus a reusable golden dataset: any agent
that exposes a `retrieve(question) -> Retrieved`-like object, or emits review
findings tagged with a `key`, can be scored here.

CLI:
    python -m src.evaluate           # run both suites (retrieval grounding only)
    python -m src.evaluate --answers # also generate + keyword-check QA answers
    python -m src.evaluate --qa      # QA suite only
    python -m src.evaluate --pr      # PR suite only
"""
from __future__ import annotations

import json
import sys

from config import settings
from src.retriever import retrieve


# --------------------------------------------------------------------------- #
# Matching helpers (deliberately lenient — this scores grounding, not phrasing)
# --------------------------------------------------------------------------- #
def _labels(retrieved) -> list[str]:
    return [n["label"] for n in retrieved.nodes]


def _entity_found(expected: str, retrieved, answer: str = "") -> bool:
    exp = expected.lower()
    for lab in _labels(retrieved):
        low = lab.lower()
        if exp == low or exp in low or low in exp:
            return True
    haystack = " ".join(retrieved.facts).lower() + " " + answer.lower()
    return exp in haystack


def _fact_found(expected: str, retrieved) -> bool:
    exp = expected.lower()
    return any(exp in f.lower() for f in retrieved.facts)


def _recall(expected: list[str], hit) -> tuple[float, list[str]]:
    if not expected:
        return 1.0, []
    missing = [e for e in expected if not hit(e)]
    return (len(expected) - len(missing)) / len(expected), missing


# --------------------------------------------------------------------------- #
# QA evaluation
# --------------------------------------------------------------------------- #
def evaluate_qa(retrieve_fn=retrieve, answer_fn=None) -> dict:
    data = json.load(open(settings.golden_qa_path, encoding="utf-8"))
    items = data["items"]
    rows = []
    for it in items:
        r = retrieve_fn(it["question"])
        gen = ""
        if answer_fn is not None:
            try:
                gen = answer_fn(it["question"]).get("answer", "")
            except Exception as exc:                       # noqa: BLE001
                gen = f"<answer error: {exc}>"
        ent_recall, ent_missing = _recall(
            it.get("expected_entities", []),
            lambda e: _entity_found(e, r, gen))
        fact_cov, fact_missing = _recall(
            it.get("expected_facts", []),
            lambda f: _fact_found(f, r))
        rows.append({
            "id": it["id"], "category": it["category"],
            "entity_recall": ent_recall, "fact_coverage": fact_cov,
            "missing_entities": ent_missing, "missing_facts": fact_missing,
            "n_nodes": len(r.nodes),
        })
    avg_ent = sum(x["entity_recall"] for x in rows) / len(rows)
    avg_fact = sum(x["fact_coverage"] for x in rows) / len(rows)
    return {"rows": rows, "avg_entity_recall": avg_ent, "avg_fact_coverage": avg_fact}


# --------------------------------------------------------------------------- #
# PR-scenario evaluation
# --------------------------------------------------------------------------- #
def evaluate_pr(retrieve_fn=retrieve) -> dict:
    data = json.load(open(settings.golden_pr_path, encoding="utf-8"))
    scenarios = data["scenarios"]
    rows = []
    for sc in scenarios:
        r = retrieve_fn(sc["retrieval_query"])
        rev_recall, rev_missing = _recall(
            sc.get("expected_reviewers", []),
            lambda e: _entity_found(e, r))
        dep_recall, dep_missing = _recall(
            sc.get("affected_dependents", []),
            lambda e: _entity_found(e, r))
        grounding = [g for f in sc.get("expected_findings", [])
                     for g in f.get("grounded_in", [])]
        ground_cov, ground_missing = _recall(grounding,
                                             lambda f: _fact_found(f, r))
        rows.append({
            "id": sc["id"],
            "reviewer_recall": rev_recall, "missing_reviewers": rev_missing,
            "dependent_recall": dep_recall, "missing_dependents": dep_missing,
            "grounding_coverage": ground_cov, "missing_grounding": ground_missing,
            "n_nodes": len(r.nodes),
        })

    def avg(key):
        return sum(x[key] for x in rows) / len(rows)
    return {"rows": rows, "avg_reviewer_recall": avg("reviewer_recall"),
            "avg_dependent_recall": avg("dependent_recall"),
            "avg_grounding_coverage": avg("grounding_coverage")}


def score_review(agent_findings: list[dict], scenario: dict) -> dict:
    """Score an external PR-review agent's findings against a scenario.

    `agent_findings`: list of dicts each with a `key` matching the scenario's
    expected_findings keys (extra/unknown keys count against precision).
    Returns precision, recall and F1 over finding keys.
    """
    expected = {f["key"] for f in scenario.get("expected_findings", [])}
    produced = {f.get("key") for f in agent_findings if f.get("key")}
    tp = len(expected & produced)
    precision = tp / len(produced) if produced else 0.0
    recall = tp / len(expected) if expected else 1.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "matched": sorted(expected & produced),
            "missed": sorted(expected - produced),
            "extra": sorted(produced - expected)}


# --------------------------------------------------------------------------- #
# Pretty printing / CLI
# --------------------------------------------------------------------------- #
def _print_qa(res: dict) -> None:
    print("\n=== QA grounding ===")
    print(f"{'id':<18}{'cat':<22}{'ent_recall':>11}{'fact_cov':>10}{'nodes':>7}")
    for x in res["rows"]:
        print(f"{x['id']:<18}{x['category']:<22}"
              f"{x['entity_recall']:>11.2f}{x['fact_coverage']:>10.2f}{x['n_nodes']:>7}")
        if x["missing_entities"]:
            print(f"    missing entities: {x['missing_entities']}")
        if x["missing_facts"]:
            print(f"    missing facts:    {x['missing_facts']}")
    print(f"\n  avg entity recall: {res['avg_entity_recall']:.2f}"
          f"   avg fact coverage: {res['avg_fact_coverage']:.2f}")


def _print_pr(res: dict) -> None:
    print("\n=== PR-scenario grounding ===")
    print(f"{'id':<34}{'reviewers':>10}{'dependents':>11}{'grounding':>10}{'nodes':>7}")
    for x in res["rows"]:
        print(f"{x['id']:<34}{x['reviewer_recall']:>10.2f}"
              f"{x['dependent_recall']:>11.2f}{x['grounding_coverage']:>10.2f}"
              f"{x['n_nodes']:>7}")
        for label, key in (("reviewers", "missing_reviewers"),
                           ("dependents", "missing_dependents"),
                           ("grounding", "missing_grounding")):
            if x[key]:
                print(f"    missing {label}: {x[key]}")
    print(f"\n  avg reviewer recall:   {res['avg_reviewer_recall']:.2f}")
    print(f"  avg dependent recall:  {res['avg_dependent_recall']:.2f}")
    print(f"  avg grounding coverage:{res['avg_grounding_coverage']:.2f}")


def main(argv: list[str]) -> None:
    run_qa = "--pr" not in argv
    run_pr = "--qa" not in argv
    answer_fn = None
    if "--answers" in argv:
        from src.rag_graph import answer
        answer_fn = answer

    if run_qa:
        _print_qa(evaluate_qa(answer_fn=answer_fn))
    if run_pr:
        _print_pr(evaluate_pr())


if __name__ == "__main__":
    main(sys.argv[1:])
