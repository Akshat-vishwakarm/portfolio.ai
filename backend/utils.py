"""Shared utility helpers for text cleaning, hashing, tokens, and safe logging."""

import hashlib
import re
from pathlib import Path

_API_KEY_PATTERN = re.compile(r"(?:AIza|AQ\.)[0-9A-Za-z\-_]{20,}")
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.=]+", re.IGNORECASE)
_QUERY_KEY_PATTERN = re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE)
_MULTI_BLANK_LINES = re.compile(r"\n{3,}")


def compute_sha256(content: str) -> str:
    """Compute a deterministic SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Estimate token count for Markdown prose/code (~1.33 tokens per whitespace word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.33)))


def clean_markdown(raw_text: str) -> str:
    """Normalize line endings and excessive whitespace while preserving Markdown structure."""
    text = raw_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    cleaned_lines = [line.rstrip() for line in text.split("\n")]
    normalized = "\n".join(cleaned_lines).strip()
    return _MULTI_BLANK_LINES.sub("\n\n", normalized)


def to_posix_relative_path(file_path: Path, root_dir: Path) -> str:
    """Return a clean forward-slash relative path without exposing host directories."""
    return file_path.resolve().relative_to(root_dir.resolve()).as_posix()


def extract_document_title(markdown_text: str, fallback_name: str) -> str:
    """Extract the first top-level Markdown heading, falling back to filename stem."""
    for line in markdown_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if title:
                return title
    return fallback_name


def sanitize_error_message(message: str) -> str:
    """Redact potential API keys or credential fragments from error messages."""
    redacted = _API_KEY_PATTERN.sub("[REDACTED_API_KEY]", message)
    redacted = _BEARER_PATTERN.sub(r"\1[REDACTED]", redacted)
    redacted = _QUERY_KEY_PATTERN.sub(r"\1[REDACTED]", redacted)
    return redacted
