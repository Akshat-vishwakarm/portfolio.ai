"""Lightweight Google Gemini embedding client and ChromaDB EmbeddingFunction."""

from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import logging
import math
import threading
import time
from typing import Any, Dict, List, Protocol, cast

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from google import genai
from google.genai import types

from backend.config import Settings, get_settings
from backend.errors import (
    GeminiConfigError,
    GeminiServiceError,
    classify_and_raise_gemini_error,
    retry_delay_seconds,
)

logger = logging.getLogger("akshat_ai.embeddings")


class TextEmbedder(Protocol):
    """Protocol for text embedding providers (enables deterministic offline tests)."""

    @property
    def model_name(self) -> str:
        """Identifier of the active embedding model."""
        ...

    @property
    def dimensionality(self) -> int:
        """Fixed output vector length produced for both documents and queries."""
        ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks into normalized vector representations."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query into a normalized vector representation."""
        ...


def _l2_normalize(vector: list[float]) -> list[float]:
    """Normalize vector to unit L2 norm for consistent cosine similarity."""
    norm = math.sqrt(sum(val * val for val in vector))
    if norm <= 0.0:
        return [float(val) for val in vector]
    return [float(val / norm) for val in vector]


class GeminiEmbedder:
    """Remote batched Gemini embedding client using zero local PyTorch memory."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        dimensionality: int = 768,
        batch_size: int = 32,
        settings: Settings | None = None,
        client: genai.Client | None = None,
        request_timeout_ms: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._model_name = model_name
        self._dimensionality = dimensionality
        self.batch_size = max(1, min(batch_size, 100))
        self._client = client
        self.request_timeout_ms = (
            request_timeout_ms
            if request_timeout_ms is not None
            else self.settings.gemini_timeout_ms
        )
        self.max_retries = (
            max_retries
            if max_retries is not None
            else self.settings.gemini_max_retries
        )
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensionality(self) -> int:
        return self._dimensionality

    def _get_client(self) -> genai.Client:
        """Lazily initialize the GenAI client only when an embedding API call is needed."""
        if self._client is not None:
            return self._client

        if not self.settings.is_gemini_configured:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Add your free Google AI Studio key "
                "on Render / root .env (GEMINI_API_KEY=...) to generate embeddings."
            )

        self._client = genai.Client(
            api_key=self.settings.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=self.request_timeout_ms),
        )
        return self._client

    def _call_embed_api(
        self,
        contents: list[str] | str,
        task_type: str,
    ) -> list[list[float]]:
        """Execute embed_content with retry/backoff, dimension validation, and L2 normalization."""
        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensionality,
        )

        expected_count = 1 if isinstance(contents, str) else len(contents)
        last_exc: Exception | None = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=contents,
                    config=config,
                )
                raw_embeddings = getattr(response, "embeddings", None) or []
                if len(raw_embeddings) != expected_count:
                    raise GeminiServiceError(
                        f"Gemini Embedding API returned {len(raw_embeddings)} vectors, "
                        f"expected {expected_count}."
                    )

                normalized: list[list[float]] = []
                for item in raw_embeddings:
                    vals = list(getattr(item, "values", None) or [])
                    if len(vals) != self._dimensionality:
                        raise GeminiServiceError(
                            f"Embedding dimension mismatch: expected {self._dimensionality}, "
                            f"got {len(vals)} from {self._model_name}."
                        )
                    normalized.append(_l2_normalize(vals))
                return normalized
            except GeminiServiceError:
                raise
            except Exception as exc:
                last_exc = exc
                wait_secs = retry_delay_seconds(exc, attempt, self.max_retries)
                if wait_secs is not None:
                    logger.warning(
                        "Transient Gemini embedding error model=%s attempt=%d/%d; retrying in %.2fs",
                        self._model_name,
                        attempt + 1,
                        self.max_retries + 1,
                        wait_secs,
                    )
                    time.sleep(wait_secs)
                    continue
                classify_and_raise_gemini_error(exc, context_label="Gemini Embedding")

        if last_exc is not None:
            classify_and_raise_gemini_error(last_exc, context_label="Gemini Embedding")
        raise GeminiServiceError("Unexpected embedding failure.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in bounded batches using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        all_vectors: list[list[float]] = []
        for start_idx in range(0, len(texts), self.batch_size):
            batch = texts[start_idx : start_idx + self.batch_size]
            all_vectors.extend(self._call_embed_api(batch, task_type="RETRIEVAL_DOCUMENT"))
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query with LRU caching to minimize API calls & latency."""
        cleaned = " ".join(query.strip().split()) or "portfolio overview"
        cache_key = f"{self._model_name}:{self._dimensionality}:{cleaned.lower()}"
        with self._cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                self._query_cache.move_to_end(cache_key)
                return cached

        vector = self._call_embed_api(cleaned, task_type="RETRIEVAL_QUERY")[0]
        with self._cache_lock:
            self._query_cache[cache_key] = vector
            self._query_cache.move_to_end(cache_key)
            while len(self._query_cache) > 256:
                self._query_cache.popitem(last=False)
        return vector


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Lightweight ChromaDB 1.5+ compatible embedding function powered by GeminiEmbedder."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = 32,
        embedder: TextEmbedder | None = None,
    ) -> None:
        self.model_name = model_name
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self._embedder = embedder

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = get_embedder(
                model_name=self.model_name,
                dimensionality=self.output_dimensionality,
                batch_size=self.batch_size,
            )
        return self._embedder

    def __call__(self, input: Documents) -> Embeddings:
        vectors = self.embedder.embed_documents(list(input))
        return cast(Embeddings, vectors)

    def embed_query(self, input: Documents) -> Embeddings:
        vectors = [self.embedder.embed_query(str(text)) for text in input]
        return cast(Embeddings, vectors)

    @staticmethod
    def name() -> str:
        return "gemini_embedding"

    def default_space(self) -> Space:
        return "cosine"

    def supported_spaces(self) -> List[Space]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> Dict[str, Any]:
        """Serialize non-secret embedding configuration (never includes GEMINI_API_KEY)."""
        return {
            "model_name": self.model_name,
            "output_dimensionality": self.output_dimensionality,
            "batch_size": self.batch_size,
        }

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "GeminiEmbeddingFunction":
        return GeminiEmbeddingFunction(
            model_name=str(config.get("model_name", "gemini-embedding-001")),
            output_dimensionality=int(config.get("output_dimensionality", 768)),
            batch_size=int(config.get("batch_size", 32)),
        )


@lru_cache(maxsize=4)
def get_embedder(
    model_name: str = "gemini-embedding-001",
    dimensionality: int = 768,
    batch_size: int = 32,
) -> GeminiEmbedder:
    """Return a shared, lazily initialized GeminiEmbedder singleton per configuration."""
    return GeminiEmbedder(
        model_name=model_name,
        dimensionality=dimensionality,
        batch_size=batch_size,
    )
