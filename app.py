"""Streamlit chat interface for the org-knowledge Graph RAG assistant.

Run with:  streamlit run app.py
Requires Neo4j running + corpus ingested (see README).
"""
from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from config import settings
from src.rag_graph import answer
from src.visualize import legend_markdown, render_subgraph_html

st.set_page_config(page_title="Org Knowledge Assistant", page_icon="🧭", layout="wide")

EXAMPLES = [
    "Who owns the billing-api and what does it depend on?",
    "What services depend on event-bus?",
    "Who decided to adopt OAuth2, and which service was it about?",
    "Who is on the Identity team and who leads it?",
    "If payments-gateway is down, which services are affected?",
]


def show_provenance(msg: dict) -> None:
    """Render retrieval provenance + the retrieved subgraph for one message."""
    nodes, edges = msg.get("nodes") or [], msg.get("edges") or []

    with st.expander("Retrieval provenance"):
        if msg.get("entities"):
            st.markdown("**Seed entities:** " + ", ".join(msg["entities"]))
        if msg.get("facts"):
            st.markdown("**Graph facts used:**")
            st.markdown("\n".join(f"- {f}" for f in msg["facts"]))
        if msg.get("sources"):
            st.markdown("**Document sources:**")
            st.markdown(
                "\n".join(f"- [{s['source']}] {s['title']}" for s in msg["sources"])
            )

    if nodes:
        with st.expander(f"🕸️ Retrieved subgraph ({len(nodes)} nodes, "
                         f"{len(edges)} edges)", expanded=True):
            st.markdown(legend_markdown(), unsafe_allow_html=True)
            html = render_subgraph_html(nodes, edges)
            if html:
                components.html(html, height=560, scrolling=False)


with st.sidebar:
    st.header("🧭 Org Knowledge Assistant")
    st.caption("Graph + vector RAG over a synthetic Product & Engineering org.")
    st.markdown("**Stack:** Neo4j (graph + vector) · LangChain · LangGraph · Ollama")
    st.divider()
    st.subheader("Try asking")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state.pending = ex
    st.divider()
    st.caption(
        f"Model: `{settings.llm_model}`  ·  Embeddings: `{settings.embed_model}`\n\n"
        f"top_k={settings.top_k} · seed_k={settings.seed_k} · "
        f"hops={settings.max_hops}"
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Replay history.
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant" and (m.get("facts") or m.get("nodes")):
            show_provenance(m)

prompt = st.chat_input("Ask about teams, services, ownership, dependencies, decisions…")
if "pending" in st.session_state and st.session_state.pending:
    prompt = st.session_state.pop("pending")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving from graph + vectors…"):
            try:
                result = answer(prompt)
            except Exception as exc:  # surface connection/model issues clearly
                err = (
                    f"⚠️ Could not answer: `{exc}`\n\n"
                    "Check that Neo4j is running, the corpus is ingested, and "
                    "`ollama serve` is up with the configured models pulled."
                )
                st.markdown(err)
                st.session_state.messages.append(
                    {"role": "assistant", "content": err}
                )
                st.stop()

        st.markdown(result["answer"])
        msg = {"role": "assistant", "content": result["answer"], **{
            k: result[k] for k in ("facts", "sources", "entities", "nodes", "edges")
        }}
        show_provenance(msg)

    st.session_state.messages.append(msg)
