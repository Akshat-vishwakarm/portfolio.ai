"""FastAPI REST & streaming application for Akshat AI portfolio chatbot."""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import logging
import time
from typing import AsyncIterator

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
    ChatRequest,
    ChatResponse,
    DocumentStat,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RetrievalDebugInfo,
    RetrievalInfo,
    StatsResponse,
)
from backend.utils import sanitize_error_message

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("akshat_ai.api")

MAX_REQUEST_BODY_BYTES = 64 * 1024  # 64 KB hard request body limit


class SlidingWindowRateLimiter:
    """Simple in-memory per-client sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._buckets[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0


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
    """Construct and configure the FastAPI application (supports test DI)."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        app_instance.state.settings = active_settings
        app_instance.state.ingest_lock = asyncio.Lock()
        app_instance.state.chat_limiter = SlidingWindowRateLimiter(30, 60)
        app_instance.state.ingest_limiter = SlidingWindowRateLimiter(6, 60)
        app_instance.state.rate_limit_enabled = rate_limit_enabled

        active_indexer = indexer or KnowledgeIndexer(settings=active_settings)
        app_instance.state.indexer = active_indexer
        app_instance.state.retriever = retriever or KnowledgeRetriever(
            settings=active_settings,
            indexer=active_indexer,
        )
        app_instance.state.generator = generator or GeminiGenerator(
            settings=active_settings
        )

        if auto_sync_on_startup:
            try:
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
                    "Startup sync skipped due to error: %s",
                    sanitize_error_message(str(exc)),
                )
        yield

    app = FastAPI(
        title="Akshat AI API",
        description="RAG-powered personal portfolio chatbot backend for Akshat Vishwakarma.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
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

    @app.get("/", summary="API Root")
    async def root() -> dict:
        return {
            "name": "Akshat AI API",
            "status": "running",
            "version": "1.0.0",
            "endpoints": {
                "health": "/health",
                "stats": "/stats",
                "chat": "/chat",
                "chat_stream": "/chat/stream",
                "ingest": "/ingest",
            },
        }

    @app.get("/health", response_model=HealthResponse, summary="Health Check")
    async def health() -> HealthResponse:
        current_settings: Settings = app.state.settings
        active_indexer: KnowledgeIndexer = app.state.indexer
        vector_db_ready = False
        total_chunks = 0
        try:
            collection = await run_in_threadpool(active_indexer.get_collection)
            total_chunks = await run_in_threadpool(collection.count)
            vector_db_ready = True
        except Exception as exc:
            logger.error("Vector DB health check failed: %s", sanitize_error_message(str(exc)))

        knowledge_files = len(discover_markdown_files(current_settings.knowledge_dir))
        gemini_ready = current_settings.is_gemini_configured
        overall_ok = vector_db_ready and total_chunks > 0 and gemini_ready

        return HealthResponse(
            status="ok" if overall_ok else "degraded",
            vector_db_ready=vector_db_ready,
            total_chunks=total_chunks,
            knowledge_files=knowledge_files,
            gemini_configured=gemini_ready,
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
            result = await run_in_threadpool(active_indexer.sync, rebuild)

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
        current_settings: Settings = app.state.settings
        active_retriever: KnowledgeRetriever = app.state.retriever
        active_generator: GeminiGenerator = app.state.generator

        if is_simple_greeting(payload.question):
            return _build_no_llm_response(
                question=payload.question,
                answer=build_greeting_answer(),
                retrieval=None,
                current_settings=current_settings,
                fallback_triggered=False,
            )

        retrieval = await run_in_threadpool(
            active_retriever.retrieve,
            payload.question,
            payload.history,
        )

        debug_info = _build_debug_info(payload.question, retrieval, current_settings)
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
                question=payload.question,
                answer=EMPTY_KB_MESSAGE,
                retrieval=retrieval,
                current_settings=current_settings,
                fallback_triggered=True,
            )

        if not retrieval.chunks:
            return _build_no_llm_response(
                question=payload.question,
                answer=NO_CONTEXT_FALLBACK_MESSAGE,
                retrieval=retrieval,
                current_settings=current_settings,
                fallback_triggered=True,
            )

        prompt_chunks = [chunk.to_prompt_chunk() for chunk in retrieval.chunks]
        try:
            answer = await run_in_threadpool(
                active_generator.generate,
                payload.question,
                payload.history,
                prompt_chunks,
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
                empty_debug = _build_debug_info(payload.question, retrieval, current_settings)
                if empty_debug is not None:
                    meta_empty["debug"] = empty_debug.model_dump()
                yield _sse_event("metadata", meta_empty)
                yield _sse_event("token", {"text": greeting})
                yield _sse_event(
                    "done",
                    {"answer": greeting, "sources": [], "retrieval_info": info.model_dump()},
                )
                return

            retrieval = await run_in_threadpool(
                active_retriever.retrieve,
                payload.question,
                payload.history,
            )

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
            accumulated: list[str] = []

            def _next_chunk(iterator):
                return next(iterator, None)

            try:
                iterator = await run_in_threadpool(
                    active_generator.generate_stream,
                    payload.question,
                    payload.history,
                    prompt_chunks,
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
