"""Central configuration. Every secret and setting comes from the environment (.env), never from code."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = os.getenv("LLM_BASE_URL", "")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4.1")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-large")
    vector_dir: str = os.getenv("VECTOR_DIR", "data/faiss_index")
    docs_dir: str = os.getenv("DOCS_DIR", "data/policies")
    phoenix_endpoint: str = os.getenv("PHOENIX_ENDPOINT", "http://localhost:6006/v1/traces")
    allowed_origins: tuple[str, ...] = tuple(o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o)
    session_minutes: int = int(os.getenv("SESSION_MINUTES", "30"))
    max_question_chars: int = 1000
    top_k: int = 4


settings = Settings()


def require_llm_key() -> str:
    if not settings.llm_api_key:
        raise RuntimeError("LLM_API_KEY is not set. Copy .env.example to .env and fill it in.")
    return settings.llm_api_key
