"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings. Values come from the environment or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Application
    app_name: str = "Document RAG Backend"
    app_version: str = "1.0.0"
    debug: bool = False

    # PostgreSQL
    database_url: str

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    conversation_ttl_seconds: int = 3600
    chat_history_max_messages: int = 20
    service_timeout_seconds: int = 5

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dimension: int = 384
    embedding_batch_size: int = 32
    # Chunking defaults (used by the ingestion endpoint in Phase 6)
    default_chunk_size: int = 800
    default_chunk_overlap: int = 100
    # Uploads
    max_upload_bytes: int = 10 * 1024 * 1024

    # LLM
    llm_provider: str = "gemini"
    gemini_api_key: SecretStr = SecretStr("")
    gemini_model: str = "gemini-3.5-flash-lite"
    llm_timeout_seconds: float = 30.0
    llm_temperature: float = 0.2
    llm_max_output_tokens: int = 2048

    # Retrieval
    rag_top_k: int = 5
    rag_score_threshold: float = 0.2


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance (loaded once per process)."""
    return Settings()
