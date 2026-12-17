"""LLM and embedding clients (OpenAI-compatible gateway) with timeouts and retries."""
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .config import require_llm_key, settings


def chat_model() -> ChatOpenAI:
    return ChatOpenAI(model=settings.llm_model, base_url=settings.llm_base_url, api_key=require_llm_key(),
                      temperature=0, timeout=60, max_retries=3)


def embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=settings.embedding_model, base_url=settings.llm_base_url,
                            api_key=require_llm_key(), max_retries=3)
