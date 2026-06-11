"""One-shot: generate synthetic data, then ingest it into Neo4j.

Usage:  python setup_db.py
"""
from src.generate_data import main as generate
from src.ingest import ingest

if __name__ == "__main__":
    print("1/2 Generating synthetic corpus…")
    generate()
    print("\n2/2 Ingesting into Neo4j (graph + vector index)…")
    ingest(reset=True)
    print("\nDone. Launch the chat with:  streamlit run app.py")
