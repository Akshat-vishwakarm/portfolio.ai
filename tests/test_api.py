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
        assert body["sources"][0]["category"] == "projects"
        assert body["sources"][0]["project"] == "GeneGuard"
        assert "chunk_id" not in body["sources"][0]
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

        # Verify greeting streaming works cleanly even when ENABLE_DEBUG_MODE=true.
        greet_stream = debug_client.post("/chat/stream", json={"question": "Hi", "history": []})
        assert greet_stream.status_code == 200
        assert "event: done" in greet_stream.text


def test_history_trimming_and_centralized_generation_config(tmp_path: Path) -> None:
    """Verify long history entries are bounded and generation uses centralized Settings config."""
    settings = Settings(
        GEMINI_API_KEY="AIzaTestConfigKey1234567890",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_TEMPERATURE=0.35,
        GEMINI_MAX_OUTPUT_TOKENS=1536,
        max_history_messages=6,
        max_history_turn_chars=120,
        KNOWLEDGE_DIR=tmp_path / "k",
        CHROMA_DIR=tmp_path / "c",
    )
    mock_client = _MockGenAIClient(reply="I built it using Python.")
    gen = GeminiGenerator(settings=settings, client=mock_client, max_retries=0)
    from backend.prompts import PromptChunk

    long_history = [
        {"role": "user", "content": "Explain GeneGuard."},
        {"role": "assistant", "content": "Long essay " * 60},
    ]
    from backend.schemas import ChatMessage

    history_objs = [ChatMessage(**item) for item in long_history]
    chunks = [
        PromptChunk(
            source_path="projects/gene_guard.md",
            document_name="gene_guard.md",
            project="GeneGuard",
            category="projects",
            heading="Models",
            content="Random Forest model.",
            score=0.9,
        )
    ]
    out = gen.generate("Which models did you use?", history_objs, chunks, followup_resolved=True)
    assert "Python" in out
    call = mock_client.models.calls[0]
    assert call["config"].temperature == 0.35
    assert call["config"].max_output_tokens == 1536
    assert len(call["contents"][1].parts[0].text) <= 125


def test_production_api_ready_chat_summary_and_strict_cors(tmp_path: Path) -> None:
    """Verify /api/ready, /api/chat session continuity, /api/summary, and strict prod CORS."""
    kdir = tmp_path / "knowledge"
    cdir = tmp_path / "var_data_chroma"
    kdir.mkdir(parents=True, exist_ok=True)
    (kdir / "projects").mkdir(parents=True, exist_ok=True)
    (kdir / "projects" / "gene_guard.md").write_text(
        "# GeneGuard 2.0\n\n## Overview\n\nGeneGuard predicts cardiovascular disease using Random Forest.\n",
        encoding="utf-8",
    )

    prod_settings = Settings(
        ENVIRONMENT="production",
        GEMINI_API_KEY="AIzaTestProdKey1234567890",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        KNOWLEDGE_DIR=kdir,
        CHROMA_PERSIST_DIRECTORY=str(cdir),
        CHROMA_COLLECTION_NAME=f"prod_{uuid.uuid4().hex[:8]}",
        FRONTEND_URL="https://portfolio-ai.vercel.app",
        MIN_RELEVANCE_SCORE=0.35,
    )
    chroma_client = chromadb.EphemeralClient()
    indexer = KnowledgeIndexer(settings=prod_settings, embedder=KeywordTestEmbedder(), chroma_client=chroma_client)
    retriever = KnowledgeRetriever(settings=prod_settings, indexer=indexer)

    class _SeqModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(text="I built GeneGuard using Random Forest.")
            return SimpleNamespace(text="- We discussed GeneGuard 2.0 and its Random Forest model.")

    mock_client = SimpleNamespace(models=_SeqModels())
    generator = GeminiGenerator(settings=prod_settings, client=mock_client, max_retries=0)
    app = create_app(
        settings=prod_settings,
        indexer=indexer,
        retriever=retriever,
        generator=generator,
        auto_sync_on_startup=True,
        rate_limit_enabled=False,
    )

    with TestClient(app) as client:
        # 1. Production /api/ready is healthy after startup bootstrap.
        ready_res = client.get("/api/ready")
        assert ready_res.status_code == 200
        assert ready_res.json()["ready"] is True
        assert ready_res.json()["checks"] == {
            "vector_db": True,
            "collection_populated": True,
            "gemini_configured": True,
        }

        # 2. bootstrap_if_empty preserves existing chunks across restarts without duplicating.
        assert indexer.bootstrap_if_empty() is None

        # 3. Strict CORS allows configured Vercel domain and denies untrusted origin.
        ok_cors = client.options(
            "/api/chat",
            headers={"Origin": "https://portfolio-ai.vercel.app", "Access-Control-Request-Method": "POST"},
        )
        assert ok_cors.headers.get("access-control-allow-origin") == "https://portfolio-ai.vercel.app"

        bad_cors = client.options(
            "/api/chat",
            headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in bad_cors.headers

        # 4. /api/chat persists conversation_id context and /api/summary summarizes it cleanly.
        chat_res = client.post(
            "/api/chat",
            json={"message": "Explain my GeneGuard project", "conversation_id": "sess_1"},
        )
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert body["conversation_id"] == "sess_1"
        assert body["sources"][0]["filename"] == "gene_guard.md"

        empty_sum = client.post("/api/summary", json={"conversation_id": "nonexistent"})
        assert empty_sum.status_code == 400

        sum_res = client.post("/api/summary", json={"conversation_id": "sess_1"})
        assert sum_res.status_code == 200
        assert "GeneGuard" in sum_res.json()["summary"]
        assert sum_res.json()["turns_summarized"] == 2

        # 5. A fresh conversation_id never inherits prior session history across reloads.
        fresh_res = client.post(
            "/api/chat",
            json={"message": "Explain it.", "conversation_id": "sess_fresh_reload"},
        )
        assert fresh_res.status_code == 200
        assert fresh_res.json()["conversation_id"] == "sess_fresh_reload"
        assert fresh_res.json()["retrieval_info"]["fallback_triggered"] is True
        assert fresh_res.json()["sources"] == []

        omitted_res = client.post(
            "/api/chat",
            json={"message": "Explain it."},
        )
        assert omitted_res.status_code == 200
        assert omitted_res.json()["conversation_id"] not in ("sess_1", "sess_fresh_reload")
        assert omitted_res.json()["retrieval_info"]["fallback_triggered"] is True


def test_readiness_503_when_db_empty_and_gemini_exponential_backoff(tmp_path: Path) -> None:
    """Verify /api/ready returns 503 when empty, retries 503 transients, and fails fast on 401."""
    client, _ = _build_test_client(tmp_path, populate_kb=False, mock_client=_MockGenAIClient())
    with client:
        ready = client.get("/api/ready")
        assert ready.status_code == 503
        assert ready.json()["ready"] is False
        assert ready.json()["checks"]["collection_populated"] is False

    # Backoff retry on 503 succeeds on attempt 2; auth error 401 fails immediately without retries.
    settings = Settings(
        GEMINI_API_KEY="AIzaTestRetryKey123456789",
        GEMINI_MODEL="gemini-3.5-flash-lite",
        GEMINI_MAX_RETRIES=2,
        KNOWLEDGE_DIR=tmp_path / "k2",
        CHROMA_DIR=tmp_path / "c2",
    )

    class _TransientThenOkModels:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_content(self, **kwargs):
            self.attempts += 1
            if self.attempts == 1:
                raise genai_errors.APIError(503, {"error": {"code": 503, "message": "Overloaded", "status": "UNAVAILABLE"}})
            return SimpleNamespace(text="Recovered after transient 503.")

    retry_models = _TransientThenOkModels()
    gen_ok = GeminiGenerator(settings=settings, client=SimpleNamespace(models=retry_models), max_retries=2)
    from backend.prompts import PromptChunk

    sample_chunk = [
        PromptChunk(
            source_path="projects/gene_guard.md",
            document_name="gene_guard.md",
            project="GeneGuard",
            category="projects",
            heading="Overview",
            content="GeneGuard 2.0",
            score=0.9,
        )
    ]
    assert gen_ok.generate("Explain GeneGuard", [], sample_chunk) == "Recovered after transient 503."
    assert retry_models.attempts == 2

    class _AuthErrorModels:
        def __init__(self) -> None:
            self.attempts = 0

        def generate_content(self, **kwargs):
            self.attempts += 1
            raise genai_errors.APIError(401, {"error": {"code": 401, "message": "API_KEY_INVALID", "status": "UNAUTHENTICATED"}})

    auth_models = _AuthErrorModels()
    gen_auth = GeminiGenerator(settings=settings, client=SimpleNamespace(models=auth_models), max_retries=2)
    import pytest
    from backend.generator import GeminiConfigError

    with pytest.raises(GeminiConfigError):
        gen_auth.generate("Explain GeneGuard", [], sample_chunk)
    assert auth_models.attempts == 1
