"""Scaffold starter golden datasets for a project.

Golden Q&A and PR-review scenarios are inherently project-specific and can't be
generated meaningfully from the corpus alone — but the *structure* can, wired to
the right per-profile paths and seeded with one worked example each so a human
just fills in more. Existing golden files are never overwritten.
"""
from __future__ import annotations

import json
import os

from config import settings
from src.profile import active


def _qa_template(domain: str) -> dict:
    return {
        "meta": {
            "purpose": f"Golden question/answer set for evaluating retrieval + "
                       f"answering over the {domain} knowledge graph. Each item "
                       f"lists the entities and relationship facts a correct, "
                       f"well-grounded answer must surface.",
            "scoring": "entity_recall = expected_entities found in retrieved "
                       "subgraph; fact_coverage = expected_facts present in "
                       "retrieved graph facts. See src/evaluate.py.",
            "version": "scaffold",
        },
        "items": [
            {
                "id": "qa-example-001",
                "category": "maintainership",
                "question": "Who maintains <REPO>?",
                "expected_answer": "<REPO> is maintained by <people>.",
                "expected_entities": ["<REPO>"],
                "expected_facts": ["MAINTAINS <REPO>"],
                "tags": ["example", "edit-me"],
            }
        ],
    }


def _pr_template(domain: str) -> dict:
    return {
        "meta": {
            "purpose": f"Golden PR-review scenarios for evaluating agents that "
                       f"review and raise pull requests on {domain} code. Each "
                       f"scenario lists the findings/reviewers/affected components "
                       f"a correct, knowledge-grounded review must surface.",
            "how_to_use": "evaluate_pr() scores retrieval grounding; "
                          "evaluate.score_review(agent_findings, scenario) scores "
                          "an external review agent's findings (precision/recall/F1 "
                          "over finding keys).",
            "version": "scaffold",
        },
        "scenarios": [
            {
                "id": "pr-example-001",
                "title": "<short description of the change>",
                "repo": "<REPO>",
                "files_changed": ["<path/to/file>"],
                "pr_description": "<what the PR does>",
                "retrieval_query": "who maintains <REPO> and what depends on it",
                "expected_findings": [
                    {"key": "codeowner-review", "severity": "medium",
                     "finding": "The change must be approved by <REPO>'s maintainers.",
                     "grounded_in": ["MAINTAINS <REPO>"]}
                ],
                "expected_reviewers": ["<maintainer>"],
                "affected_dependents": [],
                "tags": ["example", "edit-me"],
            }
        ],
    }


def scaffold_golden(force: bool = False) -> list[str]:
    """Write golden_qa.json / golden_pr_scenarios.json for the active profile if
    they don't already exist. Returns the paths written."""
    domain = active().branding["domain"]
    os.makedirs(settings.data_dir, exist_ok=True)
    written: list[str] = []
    for path, payload in (
        (settings.golden_qa_path, _qa_template(domain)),
        (settings.golden_pr_path, _pr_template(domain)),
    ):
        if os.path.exists(path) and not force:
            continue
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        written.append(path)
    return written


if __name__ == "__main__":
    paths = scaffold_golden()
    if paths:
        print("Scaffolded:", *paths, sep="\n  ")
    else:
        print("Golden datasets already exist — nothing to scaffold.")
