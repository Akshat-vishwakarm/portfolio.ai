"""Pydantic request and response schemas for the Akshat AI API."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatMessage(BaseModel):
    """Single message turn in conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)

    @field_validator("content")
    @classmethod
    def validate_non_empty_content(cls, value: str) -> str:
        """Strip surrounding whitespace and reject blank history messages."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message content must not be empty.")
        return cleaned


class ChatRequest(BaseModel):
    """Incoming payload for POST /chat and POST /chat/stream."""

    question: str = Field(..., min_length=1, max_length=2000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)
    debug: bool = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        """Trim whitespace and ensure question is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class SourceReference(BaseModel):
    """Knowledge document attribution returned alongside generated answers."""

    document_name: str
    source_path: str
    heading: str
    score: float = Field(..., ge=0.0, le=1.0)
    chunk_id: str | None = None


class RetrievalInfo(BaseModel):
    """Telemetry metadata describing the semantic retrieval pass."""

    chunks_retrieved: int = Field(..., ge=0)
    min_relevance_score: float = Field(..., ge=0.0, le=1.0)
    model: str
    fallback_triggered: bool = False
    index_empty: bool = False


class DebugChunkScore(BaseModel):
    """Per-chunk retrieval score breakdown exposed only in development debug mode."""

    source_path: str
    heading: str
    vector_score: float = Field(..., ge=0.0, le=1.0)
    lexical_score: float = Field(..., ge=0.0, le=1.0)
    combined_score: float = Field(..., ge=0.0, le=1.0)


class RetrievalDebugInfo(BaseModel):
    """Development/debug trace for diagnosing ingestion, retrieval, and context issues."""

    user_query: str
    rewritten_query: str | None = None
    retrieved_documents: list[str]
    retrieved_headings: list[str]
    similarity_scores: list[DebugChunkScore]
    chunks_retrieved: int = Field(..., ge=0)
    final_context: str
    no_relevant_information: bool
    context_truncated: bool


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    answer: str
    sources: list[SourceReference]
    retrieval_info: RetrievalInfo
    debug: RetrievalDebugInfo | None = None


class IngestRequest(BaseModel):
    """Optional payload for POST /ingest."""

    rebuild: bool = False


class IngestResponse(BaseModel):
    """Summary returned after synchronizing or rebuilding the vector store."""

    status: Literal["ok"] = "ok"
    files_discovered: int
    files_added: int
    files_updated: int
    files_unchanged: int
    files_deleted: int
    total_chunks_indexed: int
    duration_ms: float


class DocumentStat(BaseModel):
    """Indexed chunk summary for a single knowledge document."""

    source_path: str
    document_name: str
    category: str
    chunks: int


class StatsResponse(BaseModel):
    """Knowledge base and model statistics returned by GET /stats."""

    total_files: int
    total_chunks: int
    categories: dict[str, int]
    documents: list[DocumentStat]
    embedding_model: str
    llm_model: str
    gemini_configured: bool


class HealthResponse(BaseModel):
    """Service and vector DB health status returned by GET /health."""

    status: Literal["ok", "degraded"]
    service: str = "Akshat AI API"
    vector_db_ready: bool
    total_chunks: int
    knowledge_files: int
    gemini_configured: bool
    gemini_model: str
