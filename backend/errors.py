"""Shared domain exceptions and retry classification for Google Gemini API services."""

from __future__ import annotations

import random
import re

from google.genai import errors

from backend.utils import sanitize_error_message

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


def extract_retry_after(exc: Exception) -> int | None:
    """Extract Retry-After delay seconds from API error messages if present."""
    detail = sanitize_error_message(str(getattr(exc, "message", "") or str(exc)))
    delay_match = _RETRY_DELAY_PATTERN.search(detail)
    if delay_match:
        return max(1, int(float(delay_match.group(1))) + 1)
    return None


def retry_delay_seconds(exc: Exception, attempt: int, max_retries: int) -> float | None:
    """Return exponential backoff + jitter for retryable errors, else None to fail fast."""
    if attempt >= max_retries:
        return None

    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        if code in (400, 401, 403, 404):
            return None

        if code == 429 or "RESOURCE_EXHAUSTED" in status:
            hint = extract_retry_after(exc)
            if hint is not None and hint <= _MAX_INLINE_QUOTA_WAIT_SECS:
                return float(hint) + random.uniform(0.1, 0.45)
            if hint is None:
                return min(4.0, 1.0 * (2**attempt)) + random.uniform(0.1, 0.45)
            return None

        if code in (408, 500, 502, 503, 504):
            return min(8.0, 0.75 * (2**attempt)) + random.uniform(0.05, 0.45)
        return None

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return min(6.0, 0.75 * (2**attempt)) + random.uniform(0.05, 0.45)
    return None


def classify_and_raise_gemini_error(exc: Exception, context_label: str = "Gemini") -> None:
    """Map Google GenAI SDK or network exceptions into safe domain errors."""
    raw_msg = sanitize_error_message(str(exc))

    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        detail = sanitize_error_message(str(getattr(exc, "message", "") or raw_msg))

        if code == 429 or "RESOURCE_EXHAUSTED" in status or "quota" in detail.lower():
            retry_secs = extract_retry_after(exc) or 30
            raise GeminiQuotaError(
                f"Google {context_label} free-tier rate limit or quota was reached. "
                f"Please wait about {retry_secs} seconds and retry your request.",
                retry_after_seconds=retry_secs,
            ) from exc

        if code in (401, 403) or "API_KEY_INVALID" in detail.upper() or "API key" in detail:
            raise GeminiConfigError(
                "The configured GEMINI_API_KEY is invalid or lacks permission. "
                "Generate a fresh key in Google AI Studio and update backend configuration."
            ) from exc

        if code == 400 or "INVALID_ARGUMENT" in status:
            raise GeminiServiceError(
                f"Request format was rejected by {context_label}. Please rephrase or check configuration."
            ) from exc

        if code == 404 or "NOT_FOUND" in status:
            raise GeminiServiceError(
                f"Configured {context_label} model was not found or is unsupported. "
                "Verify model environment variables in backend configuration."
            ) from exc

        if code in (408, 504):
            raise GeminiServiceError(
                f"{context_label} request timed out. Please try again in a moment."
            ) from exc

        raise GeminiServiceError(
            f"{context_label} service returned an error (status {code or 'unknown'}). Please retry shortly."
        ) from exc

    if isinstance(exc, TimeoutError) or "timed out" in raw_msg.lower():
        raise GeminiServiceError(
            f"{context_label} request timed out. Please retry in a moment."
        ) from exc

    raise GeminiServiceError(
        f"Unable to reach Google {context_label} API right now. Please check connectivity and try again."
    ) from exc
