"""FastAPI REST & streaming production application for Akshat AI (Portfolio.AI)."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
import json
import logging
import threading
import time
from typing import AsyncIterator
import uuid

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from backend.config import Settings, get_settings
from backend.generator import (
    GeminiConfigError,
    GeminiGenerator,
    GeminiQuotaError,
    GeminiServiceError,
    build_greeting_answer,
    is_simple_greeting,
)
from backend.ingest import KnowledgeIndexer, discover_markdown_files
from backend.prompts import EMPTY_KB_MESSAGE, NO_CONTEXT_FALLBACK_MESSAGE
from backend.retriever import KnowledgeRetriever, RetrievalResult
from backend.schemas import (
    ApiChatRequest,
    ApiChatResponse,
    ChatMessage,
    ChatRequest,
    ChatResponse,
    DocumentStat,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    ReadinessChecks,
    ReadinessResponse,
    RetrievalDebugInfo,
    RetrievalInfo,
    StatsResponse,
    SummaryRequest,
    SummaryResponse,
)
from backend.utils import sanitize_error_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("akshat_ai.api")

MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB hard request body limit


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets[key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0


class BoundedConversationStore:
    """Thread-safe LRU session store for optional conversation_id continuity."""

    def __init__(self, max_sessions: int = 200, max_turns_per_session: int = 16) -> None:
        self.max_sessions = max_sessions
        self.max_turns_per_session = max_turns_per_session
        self._sessions: OrderedDict[str, list[ChatMessage]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, conversation_id: str) -> list[ChatMessage]:
        with self._lock:
            if conversation_id not in self._sessions:
                return []
            self._sessions.move_to_end(conversation_id)
            return list(self._sessions[conversation_id])

    def append_turn(self, conversation_id: str, question: str, answer: str) -> None:
        with self._lock:
            history = self._sessions.get(conversation_id, [])
            history.extend(
                [
                    ChatMessage(role="user", content=question[:2000]),
                    ChatMessage(role="assistant", content=answer[:3800]),
                ]
            )
            self._sessions[conversation_id] = history[-self.max_turns_per_session :]
            self._sessions.move_to_end(conversation_id)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "local"


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    indexer: KnowledgeIndexer | None = None,
    retriever: KnowledgeRetriever | None = None,
    generator: GeminiGenerator | None = None,
    auto_sync_on_startup: bool = True,
    rate_limit_enabled: bool = True,
) -> FastAPI:
    """Construct and configure the production-ready FastAPI application."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.settings = active_settings
        app_instance.state.ingest_lock = asyncio.Lock()
        app_instance.state.chat_limiter = SlidingWindowRateLimiter(30, 60)
        app_instance.state.ingest_limiter = SlidingWindowRateLimiter(6, 60)
        app_instance.state.rate_limit_enabled = rate_limit_enabled
        app_instance.state.conversations = BoundedConversationStore(
            max_sessions=200,
            max_turns_per_session=max(8, active_settings.max_history_messages * 2),
        )

        active_indexer = indexer or KnowledgeIndexer(settings=active_settings)
        app_instance.state.indexer = active_indexer
        app_instance.state.retriever = retriever or KnowledgeRetriever(
            settings=active_settings,
            indexer=active_indexer,
        )
        app_instance.state.generator = generator or GeminiGenerator(
            settings=active_settings
        )

        if active_settings.is_production and not active_settings.cors_origins and not active_settings.cors_origin_regex:
            logger.warning(
                "Production CORS origins list is empty. Set FRONTEND_URL or ALLOWED_ORIGINS cleanly."
            )

        if auto_sync_on_startup:
            try:
                if active_settings.is_production:
                    if active_settings.bootstrap_kb_on_startup:
                        stats = await run_in_threadpool(active_indexer.bootstrap_if_empty)
                        if stats is not None:
                            logger.info(
                                "Initial persistent DB bootstrap: discovered=%d chunks=%d",
                                stats.files_discovered,
                                stats.total_chunks_indexed,
                            )
                else:
                    stats = await run_in_threadpool(active_indexer.sync, False)
                    logger.info(
                        "Startup knowledge sync complete: discovered=%d added=%d updated=%d deleted=%d total_chunks=%d",
                        stats.files_discovered,
                        stats.files_added,
                        stats.files_updated,
                        stats.files_deleted,
                        stats.total_chunks_indexed,
                    )
            except Exception as exc:
                logger.warning(
                    "Startup knowledge initialization warning: %s",
                    sanitize_error_message(str(exc)),
                )
        yield

    app = FastAPI(
        title="Akshat AI API",
        description="RAG-powered personal portfolio chatbot backend for Akshat Vishwakarma.",
        version="1.1.0",
        lifespan=lifespan,
    )

    cors_kwargs: dict = {
        "allow_origins": active_settings.cors_origins,
        "allow_credentials": False,
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Accept", "Authorization"],
    }
    if active_settings.cors_origin_regex:
        cors_kwargs["allow_origin_regex"] = active_settings.cors_origin_regex

    app.add_middleware(CORSMiddleware, **cors_kwargs)

    @app.exception_handler(Exception)
    async def safe_global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Prevent leaking internal stack traces, paths, or credentials on unhandled errors."""
        logger.error(
            "Unhandled error on %s %s: %s",
            request.method,
            request.url.path,
            sanitize_error_message(str(exc)),
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred. Please retry shortly."},
        )

    @app.middleware("http")
    async def enforce_request_size_limit(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_REQUEST_BODY_BYTES:
                    return JSONResponse(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        content={"detail": "Request payload exceeds maximum allowed size (64 KB)."},
                    )
            except ValueError:
                return JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"detail": "Invalid Content-Length header."},
                )
        body = await request.body()
        if len(body) > MAX_REQUEST_BODY_BYTES:
            return JSONResponse(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                content={"detail": "Request payload exceeds maximum allowed size (64 KB)."},
            )
        return await call_next(request)

    def _enforce_rate_limit(request: Request, limiter: SlidingWindowRateLimiter) -> None:
        if not getattr(app.state, "rate_limit_enabled", True):
            return
        allowed, retry_after = limiter.check(_client_key(request))
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Too many requests. Please retry in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )

    async def _probe_dependencies() -> tuple[bool, int, int, bool]:
        """Inspect ChromaDB connectivity, chunk count, markdown count, and Gemini key."""
        current_settings: Settings = app.state.settings
        active_indexer: KnowledgeIndexer = app.state.indexer
        vector_db_ready = False
        total_chunks = 0
        try:
            def _read_count() -> int:
                with active_indexer.lock:
                    collection = active_indexer.get_collection()
                    return collection.count()

            total_chunks = await run_in_threadpool(_read_count)
            vector_db_ready = True
        except Exception as exc:
            logger.error("Vector DB probe failed: %s", sanitize_error_message(str(exc)))

        knowledge_files = len(discover_markdown_files(current_settings.knowledge_dir))
        gemini_ready = current_settings.is_gemini_configured
        return vector_db_ready, total_chunks, knowledge_files, gemini_ready

    @app.get("/", summary="API Root")
    async def root() -> dict:
        return {
            "name": "Akshat AI API",
            "status": "running",
            "version": "1.1.0",
            "endpoints": {
                "health": "/health",
                "ready": "/api/ready",
                "stats": "/stats",
                "chat": "/chat",
                "api_chat": "/api/chat",
                "chat_stream": "/chat/stream",
                "summary": "/api/summary",
                "ingest": "/ingest",
            },
        }

    @app.get("/health", response_model=HealthResponse, summary="Health Check")
    async def health() -> HealthResponse:
        current_settings: Settings = app.state.settings
        vector_db_ready, total_chunks, knowledge_files, gemini_ready = await _probe_dependencies()
        overall_ok = vector_db_ready and total_chunks > 0 and gemini_ready

        return HealthResponse(
            status="ok" if overall_ok else "degraded",
            vector_db_ready=vector_db_ready,
            total_chunks=total_chunks,
            knowledge_files=knowledge_files,
            gemini_configured=gemini_ready,
            gemini_model=current_settings.gemini_model,
        )

    @app.get("/api/ready", response_model=ReadinessResponse, summary="Dependency Readiness Check")
    async def readiness_check(response: Response) -> ReadinessResponse:
        current_settings: Settings = app.state.settings
        vector_db_ready, total_chunks, knowledge_files, gemini_ready = await _probe_dependencies()
        populated = vector_db_ready and total_chunks > 0
        ready = vector_db_ready and populated and gemini_ready
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

        return ReadinessResponse(
            ready=ready,
            checks=ReadinessChecks(
                vector_db=vector_db_ready,
                collection_populated=populated,
                gemini_configured=gemini_ready,
            ),
            total_chunks=total_chunks,
            knowledge_files=knowledge_files,
            gemini_model=current_settings.gemini_model,
        )

    @app.get("/stats", response_model=StatsResponse, summary="Knowledge Base Statistics")
    async def stats() -> StatsResponse:
        current_settings: Settings = app.state.settings
        active_indexer: KnowledgeIndexer = app.state.indexer
        raw_stats = await run_in_threadpool(active_indexer.get_index_stats)
        documents = [DocumentStat(**doc) for doc in raw_stats["documents"]]

        return StatsResponse(
            total_files=raw_stats["total_files"],
            total_chunks=raw_stats["total_chunks"],
            categories=raw_stats["categories"],
            documents=documents,
            embedding_model=current_settings.embedding_model,
            llm_model=current_settings.gemini_model,
            gemini_configured=current_settings.is_gemini_configured,
        )

    @app.post("/ingest", response_model=IngestResponse, summary="Sync or Rebuild Knowledge Base")
    async def ingest_knowledge(
        request: Request,
        payload: IngestRequest | None = None,
    ) -> IngestResponse:
        _enforce_rate_limit(request, app.state.ingest_limiter)
        rebuild = payload.rebuild if payload else False
        active_indexer: KnowledgeIndexer = app.state.indexer

        async with app.state.ingest_lock:
            try:
                result = await run_in_threadpool(active_indexer.sync, rebuild)
            except GeminiConfigError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc
            except GeminiQuotaError as exc:
                headers = (
                    {"Retry-After": str(exc.retry_after_seconds)}
                    if exc.retry_after_seconds
                    else None
                )
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=str(exc),
                    headers=headers,
                ) from exc
            except GeminiServiceError as exc:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=str(exc),
                ) from exc

        return IngestResponse(
            files_discovered=result.files_discovered,
            files_added=result.files_added,
            files_updated=result.files_updated,
            files_unchanged=result.files_unchanged,
            files_deleted=result.files_deleted,
            total_chunks_indexed=result.total_chunks_indexed,
            duration_ms=result.duration_ms,
        )

    def _build_debug_info(
        question: str,
        retrieval: RetrievalResult | None,
        current_settings: Settings,
    ) -> RetrievalDebugInfo | None:
        if not current_settings.enable_debug_mode:
            return None
        if retrieval is None:
            return RetrievalDebugInfo(
                user_query=question,
                rewritten_query=None,
                retrieved_documents=[],
                retrieved_headings=[],
                similarity_scores=[],
                chunks_retrieved=0,
                final_context="",
                no_relevant_information=False,
                context_truncated=False,
            )
        return RetrievalDebugInfo(
            user_query=question,
            rewritten_query=retrieval.rewritten_query,
            retrieved_documents=[c.source_path for c in retrieval.chunks],
            retrieved_headings=[c.heading for c in retrieval.chunks],
            similarity_scores=[c.to_debug_score() for c in retrieval.chunks],
            chunks_retrieved=len(retrieval.chunks),
            final_context=retrieval.final_context,
            no_relevant_information=len(retrieval.chunks) == 0,
            context_truncated=retrieval.context_truncated,
        )

    def _build_no_llm_response(
        question: str,
        answer: str,
        retrieval: RetrievalResult | None,
        current_settings: Settings,
        fallback_triggered: bool,
    ) -> ChatResponse:
        return ChatResponse(
            answer=answer,
            sources=[],
            retrieval_info=RetrievalInfo(
                chunks_retrieved=0,
                min_relevance_score=current_settings.min_relevance_score,
                model=current_settings.gemini_model,
                fallback_triggered=fallback_triggered,
                index_empty=retrieval.index_empty if retrieval else False,
            ),
            debug=_build_debug_info(question, retrieval, current_settings),
        )

    async def _execute_rag_chat(
        question: str,
        history: list[ChatMessage],
        response: Response,
    ) -> ChatResponse:
        current_settings: Settings = app.state.settings
        active_retriever: KnowledgeRetriever = app.state.retriever
        active_generator: GeminiGenerator = app.state.generator

        if is_simple_greeting(question):
            return _build_no_llm_response(
                question=question,
                answer=build_greeting_answer(),
                retrieval=None,
                current_settings=current_settings,
                fallback_triggered=False,
            )

        try:
            retrieval = await run_in_threadpool(
                active_retriever.retrieve,
                question,
                history,
            )
        except GeminiConfigError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiQuotaError as exc:
            if exc.retry_after_seconds:
                response.headers["Retry-After"] = str(exc.retry_after_seconds)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
                headers=(
                    {"Retry-After": str(exc.retry_after_seconds)}
                    if exc.retry_after_seconds
                    else None
                ),
            ) from exc
        except GeminiServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        debug_info = _build_debug_info(question, retrieval, current_settings)
        if debug_info is not None:
            logger.info(
                "RAG DEBUG | query=%r | rewritten=%r | chunks=%d | docs=%s | truncated=%s | empty=%s",
                debug_info.user_query,
                debug_info.rewritten_query,
                debug_info.chunks_retrieved,
                debug_info.retrieved_documents,
                debug_info.context_truncated,
                debug_info.no_relevant_information,
            )

        if retrieval.index_empty:
            return _build_no_llm_response(
                question=question,
                answer=EMPTY_KB_MESSAGE,
                retrieval=retrieval,
                current_settings=current_settings,
                fallback_triggered=True,
            )

        if not retrieval.chunks:
            return _build_no_llm_response(
                question=question,
                answer=NO_CONTEXT_FALLBACK_MESSAGE,
                retrieval=retrieval,
                current_settings=current_settings,
                fallback_triggered=True,
            )

        prompt_chunks = [chunk.to_prompt_chunk() for chunk in retrieval.chunks]
        followup_flag = bool(retrieval.query_plan and retrieval.query_plan.followup_resolved)
        try:
            answer = await run_in_threadpool(
                active_generator.generate,
                question,
                history,
                prompt_chunks,
                followup_flag,
            )
        except GeminiConfigError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiQuotaError as exc:
            if exc.retry_after_seconds:
                response.headers["Retry-After"] = str(exc.retry_after_seconds)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
                headers=(
                    {"Retry-After": str(exc.retry_after_seconds)}
                    if exc.retry_after_seconds
                    else None
                ),
            ) from exc
        except GeminiServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        sources = [chunk.to_source_reference() for chunk in retrieval.chunks]
        return ChatResponse(
            answer=answer,
            sources=sources,
            retrieval_info=RetrievalInfo(
                chunks_retrieved=len(sources),
                min_relevance_score=current_settings.min_relevance_score,
                model=current_settings.gemini_model,
                fallback_triggered=False,
                index_empty=False,
            ),
            debug=debug_info,
        )

    @app.post(
        "/chat",
        response_model=ChatResponse,
        response_model_exclude_none=True,
        summary="Ask Akshat AI",
    )
    async def chat(
        request: Request,
        payload: ChatRequest,
        response: Response,
    ) -> ChatResponse:
        _enforce_rate_limit(request, app.state.chat_limiter)
        return await _execute_rag_chat(payload.question, payload.history, response)

    @app.post(
        "/api/chat",
        response_model=ApiChatResponse,
        response_model_exclude_none=True,
        summary="Session-Aware Chat Endpoint",
    )
    async def api_chat(
        request: Request,
        payload: ApiChatRequest,
        response: Response,
    ) -> ApiChatResponse:
        _enforce_rate_limit(request, app.state.chat_limiter)
        conv_store: BoundedConversationStore = app.state.conversations
        session_id = (payload.conversation_id or "").strip() or f"conv_{uuid.uuid4().hex[:12]}"
        effective_history = payload.history if payload.history else conv_store.get(session_id)

        result = await _execute_rag_chat(payload.message, effective_history, response)
        conv_store.append_turn(session_id, payload.message, result.answer)

        return ApiChatResponse(
            answer=result.answer,
            conversation_id=session_id,
            sources=result.sources,
            retrieval_info=result.retrieval_info,
            debug=result.debug,
        )

    @app.post(
        "/api/summary",
        response_model=SummaryResponse,
        summary="Summarize Conversation Context",
    )
    async def api_summary(
        request: Request,
        payload: SummaryRequest,
        response: Response,
    ) -> SummaryResponse:
        _enforce_rate_limit(request, app.state.chat_limiter)
        conv_store: BoundedConversationStore = app.state.conversations
        active_generator: GeminiGenerator = app.state.generator

        session_id = (payload.conversation_id or "").strip() or "inline"
        history_to_summarize = payload.history if payload.history else conv_store.get(session_id)
        if not history_to_summarize:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No conversation history found to summarize. Provide history turns or an active conversation_id.",
            )

        try:
            summary_text = await run_in_threadpool(
                active_generator.summarize_conversation,
                history_to_summarize,
            )
        except GeminiConfigError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except GeminiQuotaError as exc:
            if exc.retry_after_seconds:
                response.headers["Retry-After"] = str(exc.retry_after_seconds)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(exc),
                headers=(
                    {"Retry-After": str(exc.retry_after_seconds)}
                    if exc.retry_after_seconds
                    else None
                ),
            ) from exc
        except GeminiServiceError as exc:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=str(exc),
            ) from exc

        return SummaryResponse(
            summary=summary_text,
            conversation_id=session_id,
            turns_summarized=len(history_to_summarize),
        )

    @app.post("/chat/stream", summary="Stream Akshat AI Response (SSE)")
    async def chat_stream(request: Request, payload: ChatRequest) -> StreamingResponse:
        _enforce_rate_limit(request, app.state.chat_limiter)
        current_settings: Settings = app.state.settings
        active_retriever: KnowledgeRetriever = app.state.retriever
        active_generator: GeminiGenerator = app.state.generator

        async def event_stream() -> AsyncIterator[str]:
            if is_simple_greeting(payload.question):
                greeting = build_greeting_answer()
                info = RetrievalInfo(
                    chunks_retrieved=0,
                    min_relevance_score=current_settings.min_relevance_score,
                    model=current_settings.gemini_model,
                    fallback_triggered=False,
                    index_empty=False,
                )
                meta_empty: dict = {"sources": [], "retrieval_info": info.model_dump()}
                empty_debug = _build_debug_info(payload.question, None, current_settings)
                if empty_debug is not None:
                    meta_empty["debug"] = empty_debug.model_dump()
                yield _sse_event("metadata", meta_empty)
                yield _sse_event("token", {"text": greeting})
                yield _sse_event(
                    "done",
                    {"answer": greeting, "sources": [], "retrieval_info": info.model_dump()},
                )
                return

            try:
                retrieval = await run_in_threadpool(
                    active_retriever.retrieve,
                    payload.question,
                    payload.history,
                )
            except GeminiConfigError as exc:
                yield _sse_event("error", {"detail": str(exc), "code": 503})
                return
            except GeminiQuotaError as exc:
                yield _sse_event(
                    "error",
                    {
                        "detail": str(exc),
                        "code": 429,
                        "retry_after": exc.retry_after_seconds,
                    },
                )
                return
            except GeminiServiceError as exc:
                yield _sse_event("error", {"detail": str(exc), "code": 502})
                return
            except Exception as exc:
                logger.error("Retrieval failure: %s", sanitize_error_message(str(exc)))
                yield _sse_event(
                    "error",
                    {"detail": "Unexpected retrieval error.", "code": 500},
                )
                return

            if retrieval.index_empty or not retrieval.chunks:
                fallback_text = (
                    EMPTY_KB_MESSAGE if retrieval.index_empty else NO_CONTEXT_FALLBACK_MESSAGE
                )
                info = RetrievalInfo(
                    chunks_retrieved=0,
                    min_relevance_score=current_settings.min_relevance_score,
                    model=current_settings.gemini_model,
                    fallback_triggered=True,
                    index_empty=retrieval.index_empty,
                )
                meta_empty: dict = {"sources": [], "retrieval_info": info.model_dump()}
                empty_debug = _build_debug_info(payload.question, retrieval, current_settings)
                if empty_debug is not None:
                    meta_empty["debug"] = empty_debug.model_dump()
                yield _sse_event("metadata", meta_empty)
                yield _sse_event("token", {"text": fallback_text})
                yield _sse_event(
                    "done",
                    {
                        "answer": fallback_text,
                        "sources": [],
                        "retrieval_info": info.model_dump(),
                    },
                )
                return

            sources = [chunk.to_source_reference().model_dump() for chunk in retrieval.chunks]
            info = RetrievalInfo(
                chunks_retrieved=len(sources),
                min_relevance_score=current_settings.min_relevance_score,
                model=current_settings.gemini_model,
                fallback_triggered=False,
                index_empty=False,
            )
            metadata_payload: dict = {"sources": sources, "retrieval_info": info.model_dump()}
            stream_debug = _build_debug_info(payload.question, retrieval, current_settings)
            if stream_debug is not None:
                metadata_payload["debug"] = stream_debug.model_dump()
            yield _sse_event("metadata", metadata_payload)

            prompt_chunks = [chunk.to_prompt_chunk() for chunk in retrieval.chunks]
            followup_flag = bool(retrieval.query_plan and retrieval.query_plan.followup_resolved)
            accumulated: list[str] = []

            def _next_chunk(iterator):
                return next(iterator, None)

            try:
                iterator = await run_in_threadpool(
                    active_generator.generate_stream,
                    payload.question,
                    payload.history,
                    prompt_chunks,
                    followup_flag,
                )
                while True:
                    delta = await run_in_threadpool(_next_chunk, iterator)
                    if delta is None:
                        break
                    accumulated.append(delta)
                    yield _sse_event("token", {"text": delta})
            except GeminiConfigError as exc:
                yield _sse_event("error", {"detail": str(exc), "code": 503})
                return
            except GeminiQuotaError as exc:
                yield _sse_event(
                    "error",
                    {
                        "detail": str(exc),
                        "code": 429,
                        "retry_after": exc.retry_after_seconds,
                    },
                )
                return
            except GeminiServiceError as exc:
                yield _sse_event("error", {"detail": str(exc), "code": 502})
                return
            except Exception as exc:
                logger.error("Streaming failure: %s", sanitize_error_message(str(exc)))
                yield _sse_event(
                    "error",
                    {"detail": "Unexpected error while streaming response.", "code": 500},
                )
                return

            yield _sse_event(
                "done",
                {
                    "answer": "".join(accumulated).strip(),
                    "sources": sources,
                    "retrieval_info": info.model_dump(),
                },
            )

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app


app = create_app()
