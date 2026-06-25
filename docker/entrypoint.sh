#!/usr/bin/env bash
# Container entrypoint for the Streamlit app.
#   1. wait for Neo4j to accept connections
#   2. if the graph is empty, build the corpus for $PROFILE + ingest (needs Ollama)
#   3. launch Streamlit
set -euo pipefail

echo "Waiting for Neo4j at ${NEO4J_URI} ..."
python - <<'PY'
import os, sys, time
from neo4j import GraphDatabase

uri = os.environ["NEO4J_URI"]
auth = (os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"])
for _ in range(60):
    try:
        d = GraphDatabase.driver(uri, auth=auth)
        d.verify_connectivity()
        d.close()
        print("Neo4j is up.")
        break
    except Exception:
        time.sleep(2)
else:
    print("ERROR: Neo4j not reachable.", file=sys.stderr)
    sys.exit(1)
PY

NODE_COUNT=$(python - <<'PY'
import os
from neo4j import GraphDatabase
d = GraphDatabase.driver(os.environ["NEO4J_URI"],
    auth=(os.environ.get("NEO4J_USERNAME", "neo4j"), os.environ["NEO4J_PASSWORD"]))
with d.session(database=os.environ.get("NEO4J_DATABASE", "neo4j")) as s:
    print(s.run("MATCH (n) RETURN count(n) AS c").single()["c"])
d.close()
PY
)

if [ "${NODE_COUNT}" -eq 0 ]; then
    echo "Graph is empty — building corpus for profile '${PROFILE:-opentelemetry}' and ingesting (via Ollama at ${OLLAMA_BASE_URL}) ..."
    python rebuild.py --profile "${PROFILE:-opentelemetry}"
else
    echo "Graph already has ${NODE_COUNT} nodes — skipping ingest."
fi

echo "Starting Streamlit ..."
exec streamlit run app.py \
    --server.headless true \
    --server.address 0.0.0.0 \
    --server.port 8501
