"""LangGraph RAG workflow: retrieve (vector seed) -> expand (graph) -> generate.

The retrieve/expand steps are handled inside `retriever.retrieve` (one Neo4j
round-trip pair); LangGraph wires retrieval to generation as an explicit,
inspectable state machine so the flow is easy to extend (add rerank, guardrails,
follow-up routing, etc.).
"""
from __future__ import annotations

from functools import lru_cache
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph

from src.llm import get_llm
from src.retriever import Retrieved, retrieve

SYSTEM_PROMPT = """You are an organizational knowledge assistant for a software \
company's Product and Engineering org. Answer questions about who owns what, \
service dependencies, team membership, and engineering decisions.

Rules:
- Answer ONLY from the provided context (relationships + documents).
- Relationship facts are authoritative for ownership, dependencies, membership, \
and decisions. Prefer them for "who owns / what depends on / who decided" questions.
- If the context does not contain the answer, say you don't have that information.
- Be concise. When relevant, name the specific team, service, person, or ADR.
"""

USER_PROMPT = """Question: {question}

{context}

Answer the question using only the context above."""


class RagState(TypedDict, total=False):
    question: str
    retrieved: Retrieved
    answer: str


def _retrieve_node(state: RagState) -> RagState:
    return {"retrieved": retrieve(state["question"])}


def _generate_node(state: RagState) -> RagState:
    retrieved: Retrieved = state["retrieved"]
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", USER_PROMPT)]
    )
    chain = prompt | get_llm()
    msg = chain.invoke({
        "question": state["question"],
        "context": retrieved.context_block(),
    })
    return {"answer": msg.content}


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(RagState)
    g.add_node("retrieve", _retrieve_node)
    g.add_node("generate", _generate_node)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()


def answer(question: str) -> dict:
    """Run the workflow and return the answer plus retrieval provenance."""
    result = build_graph().invoke({"question": question})
    retrieved: Retrieved = result["retrieved"]
    return {
        "answer": result["answer"],
        "facts": retrieved.facts,
        "entities": retrieved.entities,
        "sources": [
            {"title": c["title"], "source": c["source"]} for c in retrieved.chunks
        ],
        "nodes": retrieved.nodes,
        "edges": retrieved.edges,
    }


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "Who owns the billing-api and what does it depend on?"
    out = answer(q)
    print("Q:", q)
    print("\nA:", out["answer"])
    print("\nFacts used:")
    for f in out["facts"]:
        print("  -", f)
    print("\nSources:")
    for s in out["sources"]:
        print(f"  - [{s['source']}] {s['title']}")
