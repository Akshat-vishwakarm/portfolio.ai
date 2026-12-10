"""Google Gemini generation engine using the official google-genai SDK."""

from __future__ import annotations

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

_GREETING_PATTERN = re.compile(
    r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|yo|hii+|heyy+|"
    r"what'?s\s+up|sup|how\s+are\s+you|how'?s\s+it\s+going)"
    r"(\s+(akshat|akshat\s+ai|there|bot|bro|man|dude))?[\s!.,?]*$",
    re.IGNORECASE,
)
_RETRY_DELAY_PATTERN = re.compile(r"retry\s*(?:in|after)?\s*(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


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
        request_timeout_ms: int = 30_000,
        max_retries: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self.request_timeout_ms = request_timeout_ms
        self.max_retries = max_retries

    def _get_client(self) -> genai.Client:
        if self._client is not None:
            return self._client

        if not self.settings.is_gemini_configured:
            raise GeminiConfigError(
                "GEMINI_API_KEY is not configured. Add your free Google AI Studio key "
                "to the root .env file (GEMINI_API_KEY=...) and restart the backend."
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
    ) -> list[types.Content]:
        """Format bounded conversation history plus the grounded current turn."""
        trimmed_history = (
            history[-self.settings.max_history_messages :]
            if self.settings.max_history_messages > 0
            else []
        )
        contents: list[types.Content] = []
        for msg in trimmed_history:
            gemini_role = "model" if msg.role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=msg.content)],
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
        """Build standardized Gemini generation parameters with safe thinking limits."""
        thinking_cfg = None
        lowered = model_name.lower()
        if "gemini-3" in lowered or "gemini-4" in lowered:
            thinking_cfg = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MINIMAL
            )

        return types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.55,
            max_output_tokens=2400,
            thinking_config=thinking_cfg,
        )

    @staticmethod
    def _classify_and_raise(exc: Exception) -> None:
        """Map SDK/network errors into safe, user-actionable domain exceptions."""
        raw_msg = sanitize_error_message(str(exc))

        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "") or "").upper()
            detail = sanitize_error_message(str(getattr(exc, "message", "") or raw_msg))

            if code == 429 or "RESOURCE_EXHAUSTED" in status or "quota" in detail.lower():
                delay_match = _RETRY_DELAY_PATTERN.search(detail)
                retry_secs = int(float(delay_match.group(1))) + 1 if delay_match else 30
                raise GeminiQuotaError(
                    "Google Gemini free-tier rate limit or quota was reached. "
                    f"Please wait about {retry_secs} seconds and retry your question.",
                    retry_after_seconds=retry_secs,
                ) from exc

            if code in (401, 403) or "API_KEY_INVALID" in detail.upper() or "API key" in detail:
                raise GeminiConfigError(
                    "The configured GEMINI_API_KEY is invalid or lacks permission. "
                    "Generate a fresh key in Google AI Studio and update root .env."
                ) from exc

            if code == 404 or "NOT_FOUND" in status:
                raise GeminiServiceError(
                    "Configured Gemini model was not found or is unsupported. "
                    "Verify GEMINI_MODEL in root .env (e.g., gemini-4-hydrogen or gemini-3.8-flash)."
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

    @staticmethod
    def _is_transient(exc: Exception) -> bool:
        """Determine whether an error is safe to retry briefly."""
        if isinstance(exc, errors.APIError):
            code = getattr(exc, "code", None)
            return code in (408, 500, 502, 503, 504)
        return isinstance(exc, (TimeoutError, ConnectionError, OSError))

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
    ) -> str:
        """Generate a complete grounded response via Gemini with transient retries."""
        client = self._get_client()
        contents = self._build_contents(question=question, history=history, chunks=chunks)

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
                    if (
                        model_idx < len(candidates) - 1
                        and self._is_model_unavailable(exc)
                    ):
                        break
                    if attempt < self.max_retries and self._is_transient(exc):
                        time.sleep(0.8 * (attempt + 1))
                        continue
                    self._classify_and_raise(exc)

        if last_exc is not None:
            self._classify_and_raise(last_exc)
        raise GeminiServiceError("Unexpected generation failure.")

    def generate_stream(
        self,
        question: str,
        history: list[ChatMessage],
        chunks: list[PromptChunk],
    ) -> Iterator[str]:
        """Yield streamed text chunks from Gemini for progressive UI rendering."""
        client = self._get_client()
        contents = self._build_contents(question=question, history=history, chunks=chunks)
        candidates = self._model_candidates()

        last_exc: Exception | None = None
        for model_idx, model_name in enumerate(candidates):
            config = self._generation_config(model_name)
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
                if (
                    not emitted_any
                    and model_idx < len(candidates) - 1
                    and self._is_model_unavailable(exc)
                ):
                    continue
                self._classify_and_raise(exc)

        if last_exc is not None:
            self._classify_and_raise(last_exc)
