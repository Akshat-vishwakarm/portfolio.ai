"""Application configuration loaded from environment variables and root .env."""

from functools import lru_cache
from pathlib import Path
from typing import List, Literal

from pydantic import AliasChoices, Field, field_validator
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

    # Deployment environment ("development" or "production")
    environment: Literal["development", "production"] = Field(
        default="development", alias="ENVIRONMENT"
    )

    # Gemini LLM configuration (free tier)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    gemini_fallback_model: str = Field(
        default="gemini-3.1-flash-lite", alias="GEMINI_FALLBACK_MODEL"
    )
    gemini_timeout_ms: int = Field(
        default=35_000, ge=5_000, le=120_000, alias="GEMINI_TIMEOUT_MS"
    )
    gemini_max_retries: int = Field(
        default=3, ge=0, le=5, alias="GEMINI_MAX_RETRIES"
    )

    # Embeddings (Gemini Embedding API — zero local PyTorch/transformers footprint) and ChromaDB storage
    embedding_model: str = Field(
        default="gemini-embedding-001", alias="EMBEDDING_MODEL"
    )
    embedding_dimensionality: int = Field(
        default=768, ge=128, le=3072, alias="EMBEDDING_DIMENSIONALITY"
    )
    embedding_batch_size: int = Field(
        default=32, ge=1, le=100, alias="EMBEDDING_BATCH_SIZE"
    )
    knowledge_dir: Path = Field(default=BASE_DIR / "knowledge", alias="KNOWLEDGE_DIR")
    chroma_dir: Path = Field(
        default=BASE_DIR / "chroma_db",
        validation_alias=AliasChoices("CHROMA_PERSIST_DIRECTORY", "CHROMA_DIR"),
    )
    chroma_collection_name: str = Field(
        default="akshat_portfolio", alias="CHROMA_COLLECTION_NAME"
    )

    # Chunking and retrieval tuning
    chunk_target_tokens: int = Field(
        default=420, ge=150, le=800, alias="CHUNK_TARGET_TOKENS"
    )
    chunk_max_tokens: int = Field(
        default=600, ge=200, le=1000, alias="CHUNK_MAX_TOKENS"
    )
    chunk_overlap_tokens: int = Field(
        default=90, ge=0, le=200, alias="CHUNK_OVERLAP_TOKENS"
    )
    top_k_results: int = Field(default=5, ge=1, le=12, alias="TOP_K_RESULTS")
    min_relevance_score: float = Field(
        default=0.26, ge=0.0, le=1.0, alias="MIN_RELEVANCE_SCORE"
    )
    max_context_tokens: int = Field(
        default=2800, ge=600, le=8000, alias="MAX_CONTEXT_TOKENS"
    )
    bootstrap_kb_on_startup: bool = Field(
        default=True, alias="BOOTSTRAP_KB_ON_STARTUP"
    )
    auto_sync_on_query: bool = Field(default=False, alias="AUTO_SYNC_ON_QUERY")
    enable_debug_mode: bool = Field(default=False, alias="ENABLE_DEBUG_MODE")

    # Gemini generation & conversation settings
    gemini_temperature: float = Field(
        default=0.35, ge=0.0, le=1.0, alias="GEMINI_TEMPERATURE"
    )
    gemini_max_output_tokens: int = Field(
        default=2048, ge=256, le=8192, alias="GEMINI_MAX_OUTPUT_TOKENS"
    )
    max_history_messages: int = Field(default=8, ge=0, le=40)
    max_history_turn_chars: int = Field(default=480, ge=120, le=2000)
    max_message_chars: int = Field(default=2000, ge=100, le=8000)

    # Production & local CORS configuration
    frontend_url: str = Field(default="", alias="FRONTEND_URL")
    frontend_origin: str = Field(default="", alias="FRONTEND_ORIGIN")
    allowed_origins: str = Field(default="", alias="ALLOWED_ORIGINS")
    allowed_origin_regex: str = Field(default="", alias="ALLOWED_ORIGIN_REGEX")

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: str) -> str:
        """Normalize environment label cleanly."""
        lowered = str(value).strip().lower()
        return "production" if lowered in ("prod", "production") else "development"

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

    @field_validator("embedding_model", mode="before")
    @classmethod
    def normalize_embedding_model(cls, value: str) -> str:
        """Trim whitespace and cleanly upgrade legacy local MiniLM env settings to Gemini."""
        cleaned = str(value).strip()
        if not cleaned or cleaned.lower() in (
            "all-minilm-l6-v2",
            "sentence-transformers/all-minilm-l6-v2",
        ):
            return "gemini-embedding-001"
        return cleaned

    @property
    def is_production(self) -> bool:
        """Return True when deployed in production mode."""
        return self.environment == "production"

    @property
    def cors_origins(self) -> List[str]:
        """Return strict, deduplicated CORS origins without wildcards in production."""
        origins: List[str] = []
        raw_sources = (self.frontend_url, self.frontend_origin, self.allowed_origins)
        for source in raw_sources:
            for entry in source.split(","):
                cleaned = entry.strip().rstrip("/")
                if not cleaned or cleaned == "*":
                    continue
                if self.is_production and (
                    "://localhost" in cleaned or "://127.0.0.1" in cleaned
                ):
                    continue
                if cleaned not in origins:
                    origins.append(cleaned)

        if not self.is_production:
            for local_origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
                if local_origin not in origins:
                    origins.append(local_origin)
        return origins

    @property
    def cors_origin_regex(self) -> str | None:
        """Optional validated regex for Vercel preview URLs when explicitly configured."""
        pattern = self.allowed_origin_regex.strip()
        if not pattern or pattern == ".*":
            return None
        return pattern

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether a non-placeholder GEMINI_API_KEY is present."""
        key = self.gemini_api_key.strip()
        return bool(key) and not key.startswith("your_")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
