"""Rebuild a project's entire corpus and everything around it — one command.

    python rebuild.py --profile opentelemetry            # build (if needed) + ingest
    python rebuild.py --profile opentelemetry --refresh  # force re-fetch from GitHub
    python rebuild.py --profile myproject --refresh       # a different repo set

Steps, all scoped to the chosen profile (profiles/<name>.yaml):
  1. Build  — fetch the corpus from GitHub (generic builder + optional hook),
              cache it to data/<profile>/corpus.json. Skipped if a cache exists
              and --refresh was not passed.
  2. Scaffold — create starter golden datasets if none exist for the profile.
  3. Ingest — chunk + embed documents (Ollama) and load the graph + vector index
              into Neo4j. Skipped with --no-ingest.

To add a new project: copy profiles/example.yaml to profiles/<name>.yaml, edit
it (and optionally add a profiles/<name>_hook.py), then run with --profile <name>.
"""
from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild a project corpus + graph.")
    parser.add_argument("--profile", default=os.getenv("PROFILE", "opentelemetry"),
                        help="profile name (profiles/<name>.yaml)")
    parser.add_argument("--refresh", action="store_true",
                        help="force re-fetch from GitHub even if a cache exists")
    parser.add_argument("--no-ingest", action="store_true",
                        help="build/cache the corpus but skip Neo4j ingestion")
    parser.add_argument("--no-scaffold", action="store_true",
                        help="do not scaffold starter golden datasets")
    args = parser.parse_args()

    # Select the profile BEFORE importing anything that reads settings.profile.
    os.environ["PROFILE"] = args.profile

    from config import settings                       # noqa: E402
    from src.builder import main as build             # noqa: E402
    from src.ingest import ingest                     # noqa: E402
    from src.scaffold import scaffold_golden          # noqa: E402

    if not os.path.exists(settings.profile_path):
        sys.exit(f"No profile at {settings.profile_path}. "
                 f"Copy profiles/example.yaml to profiles/{args.profile}.yaml.")

    have_cache = os.path.exists(settings.corpus_path)
    print(f"=== Rebuild profile '{args.profile}' ===")

    if args.refresh or not have_cache:
        print("\n1/3 Building corpus from GitHub…")
        build()
    else:
        print(f"\n1/3 Reusing cached corpus at {settings.corpus_path} "
              "(pass --refresh to re-fetch).")

    if not args.no_scaffold:
        print("\n2/3 Scaffolding golden datasets (if absent)…")
        written = scaffold_golden()
        print("  created: " + ", ".join(written) if written
              else "  golden datasets already present — left untouched.")

    if args.no_ingest:
        print("\n3/3 Skipping ingest (--no-ingest).")
    else:
        print("\n3/3 Ingesting into Neo4j (graph + vector index)…")
        ingest(reset=True)

    print(f"\nDone. Launch the chat with:  PROFILE={args.profile} streamlit run app.py")


if __name__ == "__main__":
    main()
