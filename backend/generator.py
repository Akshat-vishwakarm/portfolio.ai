"""Google Gemini generation engine with exponential backoff, jitter, and streaming."""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Iterator

from google import genai
from google.genai import errors, types

from backend.config import Settings, get_settings
from backend.prompts import (
    GREETING_RESPONSE,
    SYSTEM_PROMPT,
    PromptChunk,
    build_grounded_prompt,
)
from backend.schemas import ChatMessage
from backend.utils import sanitize_error_message

logger = logging.getLogger("akshat_ai.generator")

_GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|yo|hii+|heyy+|"
    r"what'?s\s+up|sup|how\s+are\s+you|how'?s\s+it\s+going)"
    r"(\s+(akshat|akshat\s+ai|there|bot|bro|man|dude))?[\s!.,?]*$",
    re.IGNORECASE,
)
_RETRY_DELAY_PATTERN = re.compile(r"retry\s*(?:in|after)?\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_MAX_INLINE_QUOTA_WAIT_SECS = 8.0


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing, placeholder, or rejected."""


class GeminiQuotaError(RuntimeError):
    """Raised when Gemini API free-tier quota or rate limits are exceeded."""

    def __init__(self, message: str, retry_after_seconds: int | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class GeminiServiceError(RuntimeError):
    """Raised when Gemini API fails due to timeout, model config, or upstream errors."""


def is_simple_greeting(question: str) -> bool:
    """Return True only when the message is a standalone greeting with no portfolio query."""
    return bool(_GREETING_PATTERN.match(question.strip()))


def build_greeting_answer() -> str:
    """Return the standardized grounded Akshat AI welcome message."""
    return GREETING_RESPONSE


class GeminiGenerator:
    """Generates grounded, context-aware answers via Google Gemini API."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: genai.Client | None = None,
        request_timeout_ms: int | None = None,
        max_retries: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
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

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client

        if not self.settings.is_gemini_configured:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Add your free Google AI Studio key "
                "on Render / root .env (GEMINI_API_KEY=...) and restart the backend."
            )

        self._client = genai.Client(
            api_key=self.settings.gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=self.request_timeout_ms),
        )
        return self._client

    def _build_contents(
        self,
        question: str,
        history: list[ChatMessage],
        chunks: list[PromptChunk],
        followup_resolved: bool = False,
    ) -> list[types.Content]:
        """Format bounded, concise conversation memory plus the grounded current turn."""
        history_cap = (
            self.settings.max_history_messages
            if followup_resolved
            else min(4, self.settings.max_history_messages)
        )
        trimmed_history = history[-history_cap:] if history_cap > 0 else []
        max_turn_chars = getattr(self.settings, "max_history_turn_chars", 480)

        contents: list[types.Content] = []
        for msg in trimmed_history:
            gemini_role = "model" if msg.role == "assistant" else "user"
            content_text = msg.content.strip()
            if len(content_text) > max_turn_chars:
                content_text = content_text[:max_turn_chars].rstrip() + "..."
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=content_text)],
                )
            )

        grounded_user_prompt = build_grounded_prompt(question=question, chunks=chunks)
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=grounded_user_prompt)],
            )
        )
        return contents

    def _generation_config(self, model_name: str) -> types.GenerateContentConfig:
        """Build centralized Gemini generation parameters from Settings."""
        thinking_cfg = None
        lowered = model_name.lower()
        if "gemini-3" in lowered or "gemini-4" in lowered:
            thinking_cfg = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )

        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=self.settings.gemini_temperature,
            max_output_tokens=self.settings.gemini_max_output_tokens,
            thinking_config=thinking_cfg,
        )

    @staticmethod
    def _extract_retry_after(exc: Exception) -> int | None:
        """Extract Retry-After delay seconds from API error messages if present."""
        detail = sanitize_error_message(str(getattr(exc, "message", "") or str(exc)))
        delay_match = _RETRY_DELAY_PATTERN.search(detail)
        if delay_match:
            return max(1, int(float(delay_match.group(1))) + 1)
        return None

    @staticmethod
    def _classify_and_raise(exc: Exception) -> None:
        """Map SDK/network errors into safe, user-actionable domain exceptions."""
        raw_msg = sanitize_error_message(str(exc))

        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()
            detail = sanitize_error_message(str(getattr(exc, "message", "") or raw_msg))

            if code == 429 or "RESOURCE_EXHAUSTED" in status or "quota" in detail.lower():
                retry_secs = GeminiGenerator._extract_retry_after(exc) or 30
                raise GeminiQuotaError(
                    "Google Gemini free-tier rate limit or quota was reached. "
                    f"Please wait about {retry_secs} seconds and retry your question.",
                    retry_after_seconds=retry_secs,
                ) from exc

            if code in (401, 403) or "API_KEY_INVALID" in detail.upper() or "API key" in detail:
                raise GeminiConfigError(
                    "The configured GEMINI_API_KEY is invalid or lacks permission. "
                    "Generate a fresh key in Google AI Studio and update backend configuration."
                ) from exc

            if code == 400 or "INVALID_ARGUMENT" in status:
                raise GeminiServiceError(
                    "Request format was rejected by Gemini. Please rephrase your question cleanly."
                ) from exc

            if code == 404 or "NOT_FOUND" in status:
                raise GeminiServiceError(
                    "Configured Gemini model was not found or is unsupported. "
                    "Verify GEMINI_MODEL in backend environment settings."
                ) from exc

            if code in (408, 504):
                raise GeminiServiceError(
                    "Gemini request timed out while generating an answer. Please try again."
                ) from exc

            raise GeminiServiceError(
                f"Gemini service returned an error (status {code or 'unknown'}). Please retry shortly."
            ) from exc

        if isinstance(exc, TimeoutError) or "timed out" in raw_msg.lower():
            raise GeminiServiceError(
                "Gemini request timed out. Please retry in a moment."
            ) from exc

        raise GeminiServiceError(
            "Unable to reach Google Gemini API right now. Please check connectivity and try again."
        ) from exc

    def _retry_delay_seconds(self, exc: Exception, attempt: int) -> float | None:
        """Return backoff delay with jitter for retryable errors, else None to fail fast."""
        if attempt >= self.max_retries:
            return None

        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()
            # Never retry authentication (401/403), malformed (400), or missing-model (404) errors.
            if code in (400, 401, 403, 404):
                return None

            if code == 429 or "RESOURCE_EXHAUSTED" in status:
                hint = self._extract_retry_after(exc)
                if hint is not None and hint <= _MAX_INLINE_QUOTA_WAIT_SECS:
                    return float(hint) + random.uniform(0.1, 0.45)
                if hint is None:
                    return min(4.0, 1.0 * (2**attempt)) + random.uniform(0.1, 0.45)
                # Avoid stalling web handlers on long 20s-60s quota windows.
                return None

            if code in (408, 500, 502, 503, 504):
                return min(8.0, 0.75 * (2**attempt)) + random.uniform(0.05, 0.45)
            return None

        if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
            return min(6.0, 0.75 * (2**attempt)) + random.uniform(0.05, 0.45)
        return None

    @staticmethod
    def _is_model_unavailable(exc: Exception) -> bool:
        """Detect temporary high-demand 503 or 504 errors on a specific model."""
        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            return code in (503, 504)
        return False

    def _model_candidates(self) -> list[str]:
        """Return primary model plus optional fallback model when retries are enabled."""
        candidates = [self.settings.gemini_model]
        fallback = getattr(self.settings, "gemini_fallback_model", "").strip()
        if self.max_retries > 0 and fallback and fallback not in candidates:
            candidates.append(fallback)
        return candidates

    def generate(
        self,
        question: str,
        history: list[ChatMessage],
        chunks: list[PromptChunk],
        followup_resolved: bool = False,
    ) -> str:
        """Generate a complete grounded response via Gemini with exponential backoff & jitter."""
        client = self._get_client()
        contents = self._build_contents(
            question=question,
            history=history,
            chunks=chunks,
            followup_resolved=followup_resolved,
        )

        last_exc: Exception | None = None
        candidates = self._model_candidates()
        for model_idx, model_name in enumerate(candidates):
            config = self._generation_config(model_name)
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if not text:
                        raise GeminiServiceError(
                            "Gemini returned an empty response. Please try rephrasing your question."
                        )
                    return text
                except GeminiServiceError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    wait_secs = self._retry_delay_seconds(exc, attempt)
                    if wait_secs is not None:
                        logger.warning(
                            "Transient Gemini error on model=%s attempt=%d/%d; backing off %.2fs",
                            model_name,
                            attempt + 1,
                            self.max_retries + 1,
                            wait_secs,
                        )
                        time.sleep(wait_secs)
                        continue
                    if (
                        model_idx < len(candidates) - 1
                        and self._is_model_unavailable(exc)
                    ):
                        break
                    self._classify_and_raise(exc)

        if last_exc is not None:
            self._classify_and_raise(last_exc)
        raise GeminiServiceError("Unexpected generation failure.")

    def generate_stream(
        self,
        question: str,
        history: list[ChatMessage],
        chunks: list[PromptChunk],
        followup_resolved: bool = False,
    ) -> Iterator[str]:
        """Yield streamed text chunks from Gemini with pre-token exponential backoff."""
        client = self._get_client()
        contents = self._build_contents(
            question=question,
            history=history,
            chunks=chunks,
            followup_resolved=followup_resolved,
        )
        candidates = self._model_candidates()

        last_exc: Exception | None = None
        for model_idx, model_name in enumerate(candidates):
            config = self._generation_config(model_name)
            for attempt in range(self.max_retries + 1):
                emitted_any = False
                try:
                    stream = client.models.generate_content_stream(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    for part in stream:
                        delta = getattr(part, "text", None)
                        if delta:
                            emitted_any = True
                            yield delta
                    if not emitted_any:
                        raise GeminiServiceError(
                            "Gemini returned an empty streamed response. Please try again."
                        )
                    return
                except GeminiServiceError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    # Only retry before any token has reached the client to prevent duplicates.
                    wait_secs = None if emitted_any else self._retry_delay_seconds(exc, attempt)
                    if wait_secs is not None:
                        logger.warning(
                            "Transient stream error on model=%s attempt=%d/%d; retrying in %.2fs",
                            model_name,
                            attempt + 1,
                            self.max_retries + 1,
                            wait_secs,
                        )
                        time.sleep(wait_secs)
                        continue
                    if (
                        not emitted_any
                        and model_idx < len(candidates) - 1
                        and self._is_model_unavailable(exc)
                    ):
                        break
                    self._classify_and_raise(exc)

        if last_exc is not None:
            self._classify_and_raise(last_exc)

    def summarize_conversation(self, history: list[ChatMessage]) -> str:
        """Generate a concise first-person summary of an existing portfolio conversation."""
        client = self._get_client()
        max_turn_chars = getattr(self.settings, "max_history_turn_chars", 480)
        bounded = history[-self.settings.max_history_messages :]

        transcript_lines: list[str] = []
        for msg in bounded:
            speaker = "Visitor" if msg.role == "user" else "Akshat"
            snippet = msg.content.strip()
            if len(snippet) > max_turn_chars:
                snippet = snippet[:max_turn_chars].rstrip() + "..."
            transcript_lines.append(f"{speaker}: {snippet}")

        summary_prompt = (
            "<conversation_transcript>\n"
            + "\n".join(transcript_lines)
            + "\n</conversation_transcript>\n\n"
            "Summarize this portfolio conversation concisely in first person AS Akshat using "
            "clean bullet points: (1) topics & projects we discussed, (2) key documented details covered, "
            "and (3) suggested next topics if relevant. Use ONLY details stated in the transcript above."
        )
        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=summary_prompt)],
            )
        ]

        last_exc: Exception | None = None
        candidates = self._model_candidates()
        for model_idx, model_name in enumerate(candidates):
            config = self._generation_config(model_name)
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    text = (getattr(response, "text", None) or "").strip()
                    if not text:
                        raise GeminiServiceError("Gemini returned an empty conversation summary.")
                    return text
                except GeminiServiceError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    wait_secs = self._retry_delay_seconds(exc, attempt)
                    if wait_secs is not None:
                        time.sleep(wait_secs)
                        continue
                    if model_idx < len(candidates) - 1 and self._is_model_unavailable(exc):
                        break
                    self._classify_and_raise(exc)

        if last_exc is not None:
            self._classify_and_raise(last_exc)
        raise GeminiServiceError("Unexpected summary generation failure.")
