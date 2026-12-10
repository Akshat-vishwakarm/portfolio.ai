"""Tests for FastAPI endpoints, input validation, error handling, and streaming."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import uuid

import chromadb
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from backend.config import Settings
from backend.generator import GeminiGenerator
from backend.ingest import KnowledgeIndexer
from backend.main import create_app
from backend.retriever import KnowledgeRetriever
from tests.test_rag_pipeline import KeywordTestEmbedder


class _MockModelsAPI:
    def __init__(self, reply: str = "Grounded test answer.", error: Exception | None = None) -> None:
        self.reply = reply
        self.error = error
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.reply)

    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        for word in self.reply.split(" "):
            yield SimpleNamespace(text=word + " ")


class _MockGenAIClient:
    def __init__(self, reply: str = "Grounded test answer.", error: Exception | None = None) -> None:
        self.models = _MockModelsAPI(reply=reply, error=error)


def _build_test_client(
    tmp_path: Path,
    *,
    populate_kb: bool = True,
    gemini_key: str = "AIzaTestPlaceholderForMockedClient123",
    mock_client: _MockGenAIClient | None = None,
    min_score: float = 0.65,
) -> tuple[TestClient, Path]:
    kdir = tmp_path / "knowledge"
    cdir = tmp_path / "chroma_db"
    kdir.mkdir(parents=True, exist_ok=True)
    cdir.mkdir(parents=True, exist_ok=True)

    if populate_kb:
        (kdir / "projects").mkdir(exist_ok=True)
        (kdir / "projects" / "GENE_GUARD.MD").write_text(
            "# GeneGuard 2.0\n\n## Architecture\n\n"
            "GeneGuard uses Random Forest cardiovascular prediction and a Medical RAG chatbot with Pinecone.\n",
            encoding="utf-8",
        )
        (kdir / "personal").mkdir(exist_ok=True)
        (kdir / "personal" / "education.md").write_text(
            "# Education\n\nAkshat is pursuing a B.Tech in AIML at Sanjivani University, Kopargaon.\n",
            encoding="utf-8",
        )

    settings = Settings(
        GEMINI_API_KEY=gemini_key,
        GEMINI_MODEL="gemini-4-hydrogen",
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"api_test_{uuid.uuid4().hex[:8]}",
        MIN_RELEVANCE_SCORE=min_score,
    )
    chroma_client = chromadb.EphemeralClient()
    embedder = KeywordTestEmbedder()
    indexer = KnowledgeIndexer(settings=settings, embedder=embedder, chroma_client=chroma_client)
    retriever = KnowledgeRetriever(settings=settings, indexer=indexer)
    generator = GeminiGenerator(settings=settings, client=mock_client, max_retries=0)

    app = create_app(
        settings=settings,
        indexer=indexer,
        retriever=retriever,
        generator=generator,
        auto_sync_on_startup=True,
        rate_limit_enabled=False,
    )
    return TestClient(app), kdir


def test_health_stats_and_root_endpoints(tmp_path: Path) -> None:
    """Verify /, /health, and /stats report accurate counts without leaking secrets."""
    client, _ = _build_test_client(tmp_path, mock_client=_MockGenAIClient())
    with client:
        root_res = client.get("/")
        assert root_res.status_code == 200
        assert root_res.json()["name"] == "Akshat AI API"

        health_res = client.get("/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["status"] == "ok"
        assert health["vector_db_ready"] is True
        assert health["total_chunks"] == 2
        assert health["knowledge_files"] == 2
        assert health["gemini_configured"] is True

        stats_res = client.get("/stats")
        assert stats_res.status_code == 200
        stats = stats_res.json()
        assert stats["total_files"] == 2
        assert stats["total_chunks"] == 2
        assert "AIza" not in stats_res.text


def test_empty_knowledge_database_behavior(tmp_path: Path) -> None:
    """Verify empty KB reports degraded health and safe fallback on POST /chat."""
    client, _ = _build_test_client(tmp_path, populate_kb=False, mock_client=_MockGenAIClient())
    with client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["total_chunks"] == 0

        res = client.post("/chat", json={"question": "Tell me about GeneGuard", "history": []})
        assert res.status_code == 200
        body = res.json()
        assert body["retrieval_info"]["index_empty"] is True
        assert body["retrieval_info"]["chunks_retrieved"] == 0
        assert body["sources"] == []


def test_missing_api_key_returns_503_safely(tmp_path: Path) -> None:
    """Verify missing or placeholder GEMINI_API_KEY returns 503 with local setup guidance."""
    client, _ = _build_test_client(
        tmp_path,
        gemini_key="your_gemini_api_key_here",
        mock_client=None,
    )
    with client:
        health = client.get("/health").json()
        assert health["gemini_configured"] is False
        assert health["status"] == "degraded"

        res = client.post("/chat", json={"question": "Explain GeneGuard architecture", "history": []})
        assert res.status_code == 503
        assert "GEMINI_API_KEY" in res.json()["detail"]


def test_invalid_requests_rejected(tmp_path: Path) -> None:
    """Verify blank questions, bad history roles, and oversized payloads are rejected."""
    client, _ = _build_test_client(tmp_path, mock_client=_MockGenAIClient())
    with client:
        assert client.post("/chat", json={"question": "   ", "history": []}).status_code == 422
        assert (
            client.post(
                "/chat",
                json={"question": "Tell me about Akshat", "history": [{"role": "system", "content": "hack"}]},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/chat",
                json={"question": "x" * 2500, "history": []},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/chat",
                json={"question": "Tell me about Akshat", "history": [{"role": "user", "content": "a" * 3500}] * 25},
            ).status_code
            == 413
        )


def test_unknown_question_triggers_grounded_fallback(tmp_path: Path) -> None:
    """Unrelated questions below similarity threshold trigger polite redirection without LLM call."""
    mock_client = _MockGenAIClient(reply="Should not be called")
    client, _ = _build_test_client(tmp_path, mock_client=mock_client, min_score=0.90)
    with client:
        res = client.post(
            "/chat",
            json={"question": "What is the weather in Tokyo tomorrow?", "history": []},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["retrieval_info"]["fallback_triggered"] is True
        assert data["sources"] == []
        assert len(mock_client.models.calls) == 0


def test_grounded_chat_and_streaming_with_mock_gemini(tmp_path: Path) -> None:
    """Verify /chat and /chat/stream pass retrieved chunks, preserve history, and cite sources."""
    mock_client = _MockGenAIClient(
        reply="GeneGuard 2.0 uses Random Forest for cardiovascular prediction and Pinecone for Medical RAG."
    )
    client, _ = _build_test_client(tmp_path, mock_client=mock_client, min_score=0.60)
    with client:
        chat_res = client.post(
            "/chat",
            json={
                "question": "Explain GeneGuard architecture",
                "history": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            },
        )
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert "GeneGuard" in body["answer"]
        assert body["retrieval_info"]["chunks_retrieved"] >= 1
        assert body["sources"][0]["document_name"] == "GENE_GUARD.MD"
        assert len(mock_client.models.calls) == 1

        stream_res = client.post(
            "/chat/stream",
            json={"question": "Explain GeneGuard architecture", "history": []},
        )
        assert stream_res.status_code == 200
        assert "event: metadata" in stream_res.text
        assert "event: token" in stream_res.text
        assert "event: done" in stream_res.text


def test_quota_exhausted_returns_429_gracefully(tmp_path: Path) -> None:
    """Verify Gemini 429 RESOURCE_EXHAUSTED returns user-friendly 429 with Retry-After."""
    quota_exc = genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded. Please retry in 22s.", "status": "RESOURCE_EXHAUSTED"}},
    )
    mock_client = _MockGenAIClient(error=quota_exc)
    client, _ = _build_test_client(tmp_path, mock_client=mock_client, min_score=0.60)
    with client:
        res = client.post("/chat", json={"question": "Explain GeneGuard architecture", "history": []})
        assert res.status_code == 429
        assert "rate limit" in res.json()["detail"].lower() or "quota" in res.json()["detail"].lower()
        assert "Retry-After" in res.headers


def test_ingest_endpoint_detects_new_document(tmp_path: Path) -> None:
    """Verify POST /ingest indexes newly added files dynamically."""
    client, kdir = _build_test_client(tmp_path, mock_client=_MockGenAIClient())
    with client:
        (kdir / "skills").mkdir(exist_ok=True)
        (kdir / "skills" / "programming.md").write_text(
            "# Programming Skills\n\nPython, TypeScript, C++, Java.\n",
            encoding="utf-8",
        )
        res = client.post("/ingest", json={"rebuild": False})
        assert res.status_code == 200
        body = res.json()
        assert body["files_discovered"] == 3
        assert body["files_added"] == 1
        assert body["total_chunks_indexed"] == 3


def test_debug_mode_hidden_by_default_and_exposed_when_enabled(tmp_path: Path) -> None:
    """Ensure debug telemetry is hidden from normal users unless ENABLE_DEBUG_MODE=true."""
    mock_client = _MockGenAIClient(reply="I built GeneGuard 2.0.")
    hidden_client, _ = _build_test_client(tmp_path / "hidden", mock_client=mock_client, min_score=0.45)
    with hidden_client:
        res_hidden = hidden_client.post(
            "/chat",
            json={"question": "Explain GeneGuard architecture", "history": [], "debug": True},
        )
        assert res_hidden.status_code == 200
        assert "debug" not in res_hidden.json()

    kdir = tmp_path / "enabled" / "knowledge"
    cdir = tmp_path / "enabled" / "chroma_db"
    kdir.mkdir(parents=True)
    cdir.mkdir(parents=True)
    (kdir / "projects").mkdir()
    (kdir / "projects" / "GENE_GUARD.MD").write_text(
        "# GeneGuard 2.0\n\n## Architecture\n\nRandom Forest and Medical RAG with Pinecone.\n",
        encoding="utf-8",
    )
    debug_settings = Settings(
        GEMINI_API_KEY="AIzaTestDebugKey1234567890",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"dbg_{uuid.uuid4().hex[:8]}",
        MIN_RELEVANCE_SCORE=0.35,
        ENABLE_DEBUG_MODE=True,
    )
    chroma_client = chromadb.EphemeralClient()
    indexer = KnowledgeIndexer(settings=debug_settings, embedder=KeywordTestEmbedder(), chroma_client=chroma_client)
    retriever = KnowledgeRetriever(settings=debug_settings, indexer=indexer)
    generator = GeminiGenerator(settings=debug_settings, client=mock_client, max_retries=0)
    app = create_app(
        settings=debug_settings,
        indexer=indexer,
        retriever=retriever,
        generator=generator,
        auto_sync_on_startup=True,
        rate_limit_enabled=False,
    )
    with TestClient(app) as debug_client:
        res_dbg = debug_client.post(
            "/chat",
            json={"question": "Explain GeneGuard architecture", "history": [], "debug": True},
        )
        assert res_dbg.status_code == 200
        debug = res_dbg.json()["debug"]
        assert debug["user_query"] == "Explain GeneGuard architecture"
        assert debug["chunks_retrieved"] >= 1
        assert "projects/GENE_GUARD.MD" in debug["retrieved_documents"]
        assert len(debug["similarity_scores"]) >= 1
        assert "<retrieved_context>" in debug["final_context"]
        assert debug["no_relevant_information"] is False
        assert debug["context_truncated"] is False
