"""Offline LLM + embedding factories, backed by a local Ollama server.

Nothing here calls a hosted API — everything runs against `ollama serve`
on localhost, so the application works fully offline once models are pulled.
"""
from functools import lru_cache

from langchain_ollama import ChatOllama, OllamaEmbeddings

from config import settings


@lru_cache(maxsize=1)
def get_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=0.0,
    )


@lru_cache(maxsize=1)
def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=settings.embed_model,
        base_url=settings.ollama_base_url,
    )
