"""Application configuration loaded from environment variables and root .env."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BASE_DIR / ".env"


class Settings(BaseSettings):
    """Typed runtime configuration for the Akshat AI RAG backend."""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Gemini LLM configuration (free tier)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-3.1-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )

    # Local embeddings and ChromaDB storage
    embedding_model: str = Field(default="all-MiniLM-L6-v2", alias="EMBEDDING_MODEL")
    knowledge_dir: Path = Field(default=BASE_DIR / "knowledge", alias="KNOWLEDGE_DIR")
    chroma_dir: Path = Field(default=BASE_DIR / "chroma_db", alias="CHROMA_DIR")
    chroma_collection_name: str = Field(
        default="akshat_portfolio", alias="CHROMA_COLLECTION_NAME"
    )

    # Chunking and retrieval tuning
    chunk_target_tokens: int = Field(default=260, ge=150, le=600)
    chunk_max_tokens: int = Field(default=360, ge=200, le=800)
    chunk_overlap_tokens: int = Field(default=50, ge=0, le=200)
    top_k_results: int = Field(default=6, ge=1, le=12, alias="TOP_K_RESULTS")
    min_relevance_score: float = Field(
        default=0.22, ge=0.0, le=1.0, alias="MIN_RELEVANCE_SCORE"
    )
    max_context_tokens: int = Field(
        default=2600, ge=600, le=8000, alias="MAX_CONTEXT_TOKENS"
    )
    auto_sync_on_query: bool = Field(default=True, alias="AUTO_SYNC_ON_QUERY")
    enable_debug_mode: bool = Field(default=False, alias="ENABLE_DEBUG_MODE")

    # Conversation & API settings
    max_history_messages: int = Field(default=12, ge=0, le=40)
    max_message_chars: int = Field(default=2000, ge=100, le=8000)
    frontend_origin: str = Field(
        default="http://localhost:3000", alias="FRONTEND_ORIGIN"
    )

    @field_validator("knowledge_dir", "chroma_dir", mode="before")
    @classmethod
    def resolve_project_relative_path(cls, value: str | Path) -> Path:
        """Resolve relative paths against the project root."""
        path = Path(value)
        if not path.is_absolute():
            return (BASE_DIR / path).resolve()
        return path.resolve()

    @field_validator("gemini_model", mode="before")
    @classmethod
    def strip_model_name(cls, value: str) -> str:
        """Trim accidental whitespace around model name."""
        return str(value).strip() or "gemini-3.5-flash-lite"

    @property
    def cors_origins(self) -> List[str]:
        """Return allowed CORS origins parsed from FRONTEND_ORIGIN."""
        origins = [
            origin.strip().rstrip("/")
            for origin in self.frontend_origin.split(",")
            if origin.strip()
        ]
        for fallback in ("http://localhost:3000", "http://127.0.0.1:3000"):
            if fallback not in origins:
                origins.append(fallback)
        return origins

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether a non-placeholder GEMINI_API_KEY is present."""
        key = self.gemini_api_key.strip()
        return bool(key) and not key.startswith("your_")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
