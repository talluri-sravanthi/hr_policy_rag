"""Retrieval: MMR search over the FAISS index (diverse top-k), then a simple keyword re-rank."""
from functools import lru_cache

from langchain_community.vectorstores import FAISS

from .config import settings
from .llm import embeddings


@lru_cache(maxsize=1)
def _store() -> FAISS:
    return FAISS.load_local(settings.vector_dir, embeddings(), allow_dangerous_deserialization=True)


def reset_store() -> None:
    """Forget the cached index so the next question loads the rebuilt one."""
    _store.cache_clear()


def rerank(question: str, docs: list) -> list:
    """Re-rank retrieved chunks: chunks sharing more words with the question come first."""
    words = {w for w in question.lower().split() if len(w) > 3}
    return sorted(docs, key=lambda d: -len(words & set(d.page_content.lower().split())))


def retrieve(question: str) -> list:
    retriever = _store().as_retriever(search_type="mmr", search_kwargs={"k": settings.top_k, "fetch_k": 20})
    return rerank(question, retriever.invoke(question))
