"""Recursive Markdown discovery, heading-aware chunking, and incremental ChromaDB indexing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
import re
import threading
import time
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from backend.config import Settings, get_settings
from backend.utils import (
    clean_markdown,
    compute_sha256,
    estimate_tokens,
    extract_document_title,
    to_posix_relative_path,
)

_HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})")


class TextEmbedder(Protocol):
    """Protocol for text embedding providers (enables clean testing)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks into normalized vector representations."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user query into a normalized vector representation."""
        ...


class SentenceTransformerEmbedder:
    """Local SentenceTransformer embedder using all-MiniLM-L6-v2."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        vector = self._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


@lru_cache(maxsize=4)
def get_embedder(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformerEmbedder:
    """Load and cache the local SentenceTransformer model once per process."""
    return SentenceTransformerEmbedder(model_name)


@dataclass(frozen=True)
class MarkdownSection:
    """Logical Markdown section extracted alongside its heading hierarchy."""

    doc_title: str
    heading: str
    content: str
    tokens: int


@dataclass(frozen=True)
class DocumentChunk:
    """Chunk ready for embedding and storage in ChromaDB."""

    chunk_id: str
    text: str
    source_path: str
    document_name: str
    doc_title: str
    category: str
    heading: str
    chunk_index: int
    file_hash: str
    token_estimate: int

    def to_metadata(self) -> dict[str, str | int]:
        """Serialize chunk metadata to ChromaDB-compatible primitive values."""
        return {
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "document_name": self.document_name,
            "doc_title": self.doc_title,
            "category": self.category,
            "heading": self.heading,
            "chunk_index": self.chunk_index,
            "file_hash": self.file_hash,
            "token_estimate": self.token_estimate,
        }


@dataclass(frozen=True)
class IngestStats:
    """Summary metrics from an ingestion/synchronization run."""

    files_discovered: int
    files_added: int
    files_updated: int
    files_unchanged: int
    files_deleted: int
    total_chunks_indexed: int
    duration_ms: float


def discover_markdown_files(knowledge_dir: Path) -> list[Path]:
    """Recursively discover all Markdown files (.md/.MD/etc.) under knowledge_dir."""
    if not knowledge_dir.exists() or not knowledge_dir.is_dir():
        return []
    files = [
        path
        for path in knowledge_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".md"
    ]
    return sorted(files, key=lambda p: to_posix_relative_path(p, knowledge_dir).lower())


def parse_markdown_sections(markdown_text: str, doc_title: str) -> list[MarkdownSection]:
    """Split cleaned Markdown into heading-scoped sections without breaking fenced code."""
    lines = markdown_text.splitlines()
    heading_stack: dict[int, str] = {}
    current_lines: list[str] = []
    sections: list[MarkdownSection] = []
    in_code_fence = False
    fence_marker = ""

    def active_doc_title() -> str:
        return heading_stack.get(1, doc_title)

    def active_heading() -> str:
        # Include H1 context alongside subheadings when a file has multiple H1 chapters.
        subheadings = [heading_stack[lvl] for lvl in sorted(heading_stack) if lvl > 1]
        if subheadings:
            return " > ".join(subheadings)
        if 1 in heading_stack:
            return heading_stack[1]
        return doc_title

    def flush_section() -> None:
        body = "\n".join(current_lines).strip()
        if not body:
            return
        heading = active_heading()
        sections.append(
            MarkdownSection(
                doc_title=active_doc_title(),
                heading=heading,
                content=body,
                tokens=estimate_tokens(body),
            )
        )

    for line in lines:
        stripped = line.strip()
        fence_match = _FENCE_PATTERN.match(stripped)
        if fence_match:
            marker_char = fence_match.group(1)[0]
            if not in_code_fence:
                in_code_fence = True
                fence_marker = marker_char
            elif marker_char == fence_marker:
                in_code_fence = False
                fence_marker = ""
            current_lines.append(line)
            continue

        if not in_code_fence:
            heading_match = _HEADING_PATTERN.match(stripped)
            if heading_match:
                flush_section()
                current_lines = []
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                # Clear deeper heading levels when entering a higher/sibling heading.
                for key in [k for k in heading_stack if k >= level]:
                    del heading_stack[key]
                heading_stack[level] = title
                current_lines.append(line)
                continue

        current_lines.append(line)

    flush_section()

    if not sections and markdown_text.strip():
        sections.append(
            MarkdownSection(
                doc_title=doc_title,
                heading=doc_title,
                content=markdown_text.strip(),
                tokens=estimate_tokens(markdown_text),
            )
        )
    return sections


def _split_large_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split an oversized section along paragraph/line boundaries with token overlap."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if estimate_tokens(para) <= max_tokens:
            units.append(para)
        else:
            # Break long bullet lists or prose blocks line-by-line before word fallback.
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            for ln in lines:
                if estimate_tokens(ln) <= max_tokens:
                    units.append(ln)
                else:
                    words = ln.split()
                    step_words = max(40, int(max_tokens / 1.33) - 20)
                    overlap_words = max(10, int(overlap_tokens / 1.33))
                    idx = 0
                    while idx < len(words):
                        units.append(" ".join(words[idx : idx + step_words]))
                        if idx + step_words >= len(words):
                            break
                        idx += max(1, step_words - overlap_words)

    chunks: list[str] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in units:
        unit_tokens = estimate_tokens(unit)
        if current_units and current_tokens + unit_tokens > max_tokens:
            chunks.append("\n\n".join(current_units))
            # Build trailing overlap buffer up to overlap_tokens.
            overlap_buf: list[str] = []
            overlap_count = 0
            for prev in reversed(current_units):
                prev_tokens = estimate_tokens(prev)
                if overlap_buf and overlap_count + prev_tokens > overlap_tokens:
                    break
                overlap_buf.insert(0, prev)
                overlap_count += prev_tokens
                if overlap_count >= overlap_tokens:
                    break
            current_units = overlap_buf + [unit]
            current_tokens = sum(estimate_tokens(u) for u in current_units)
        else:
            current_units.append(unit)
            current_tokens += unit_tokens

    if current_units:
        chunks.append("\n\n".join(current_units))
    return chunks


def chunk_markdown_document(
    *,
    raw_text: str,
    source_path: str,
    document_name: str,
    category: str,
    target_tokens: int = 380,
    max_tokens: int = 480,
    overlap_tokens: int = 60,
) -> list[DocumentChunk]:
    """Clean and split a Markdown file into heading-preserving overlapping chunks."""
    cleaned = clean_markdown(raw_text)
    if not cleaned:
        return []

    file_hash = compute_sha256(cleaned)
    doc_title = extract_document_title(cleaned, Path(document_name).stem)
    sections = parse_markdown_sections(cleaned, doc_title)

    # Group consecutive small sections within the same H1 chapter up to target_tokens/max_tokens.
    grouped_blocks: list[tuple[str, str, str]] = []
    pending_sections: list[MarkdownSection] = []
    pending_tokens = 0

    def flush_pending() -> None:
        nonlocal pending_sections, pending_tokens
        if not pending_sections:
            return
        block_title = pending_sections[0].doc_title
        headings: list[str] = []
        for sec in pending_sections:
            if sec.heading not in headings:
                headings.append(sec.heading)
        combined_heading = " | ".join(headings[:3])
        if len(headings) > 3:
            combined_heading += " | ..."
        combined_body = "\n\n".join(sec.content for sec in pending_sections)
        grouped_blocks.append((block_title, combined_heading, combined_body))
        pending_sections = []
        pending_tokens = 0

    for sec in sections:
        if pending_sections and sec.doc_title != pending_sections[0].doc_title:
            # Never merge sections across top-level # H1 chapter boundaries.
            flush_pending()

        if sec.tokens > max_tokens:
            flush_pending()
            for part in _split_large_text(sec.content, max_tokens=max_tokens, overlap_tokens=overlap_tokens):
                grouped_blocks.append((sec.doc_title, sec.heading, part))
            continue

        if pending_sections and (pending_tokens + sec.tokens > target_tokens or pending_tokens + sec.tokens > max_tokens):
            flush_pending()

        pending_sections.append(sec)
        pending_tokens += sec.tokens

    flush_pending()

    # Add light cross-chunk boundary overlap across adjacent blocks within the same H1 chapter.
    document_chunks: list[DocumentChunk] = []
    prev_tail_text = ""
    prev_block_title = ""
    for idx, (block_title, heading, body) in enumerate(grouped_blocks):
        chunk_body = body
        if idx > 0 and prev_tail_text and overlap_tokens > 0 and block_title == prev_block_title:
            candidate = f"{prev_tail_text}\n\n{body}"
            if estimate_tokens(candidate) <= max_tokens:
                chunk_body = candidate

        formatted_text = (
            f"Document: {block_title} | Category: {category} ({source_path})\n"
            f"Section: {heading}\n\n"
            f"{chunk_body}"
        )
        document_chunks.append(
            DocumentChunk(
                chunk_id=f"{source_path}::chunk_{idx}",
                text=formatted_text,
                source_path=source_path,
                document_name=document_name,
                doc_title=block_title,
                category=category,
                heading=heading,
                chunk_index=idx,
                file_hash=file_hash,
                token_estimate=estimate_tokens(formatted_text),
            )
        )

        # Save trailing ~overlap_tokens words from the current block body for the next chunk.
        prev_block_title = block_title
        if overlap_tokens > 0:
            words = body.split()
            overlap_word_count = min(len(words), max(15, int(overlap_tokens / 1.33)))
            if len(words) > overlap_word_count:
                prev_tail_text = "... " + " ".join(words[-overlap_word_count:])
            else:
                prev_tail_text = ""

    return document_chunks


class KnowledgeIndexer:
    """Manages incremental Markdown ingestion and persistent ChromaDB storage."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: TextEmbedder | None = None,
        chroma_client: chromadb.ClientAPI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedder = embedder
        self._sync_lock = threading.Lock()
        self._last_snapshot: tuple[tuple[str, int, int], ...] | None = None
        if chroma_client is not None:
            self.client = chroma_client
        else:
            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))

    def _snapshot_knowledge_dir(self) -> tuple[tuple[str, int, int], ...]:
        """Capture lightweight file path, size, and mtime_ns signature for stale checks."""
        entries: list[tuple[str, int, int]] = []
        for path in discover_markdown_files(self.settings.knowledge_dir):
            stat = path.stat()
            entries.append(
                (
                    to_posix_relative_path(path, self.settings.knowledge_dir),
                    stat.st_size,
                    stat.st_mtime_ns,
                )
            )
        return tuple(entries)

    def sync_if_stale(self) -> IngestStats | None:
        """Incrementally re-sync only when knowledge/ files changed since last check."""
        current_snapshot = self._snapshot_knowledge_dir()
        if self._last_snapshot is not None and current_snapshot == self._last_snapshot:
            return None
        with self._sync_lock:
            current_snapshot = self._snapshot_knowledge_dir()
            if self._last_snapshot is not None and current_snapshot == self._last_snapshot:
                return None
            stats = self.sync(force_rebuild=False)
            self._last_snapshot = self._snapshot_knowledge_dir()
            return stats

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.settings.embedding_model)
        return self._embedder

    def get_collection(self) -> Collection:
        """Return or create the cosine-similarity ChromaDB collection."""
        return self.client.get_or_create_collection(
            name=self.settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def sync(self, force_rebuild: bool = False) -> IngestStats:
        """Synchronize ChromaDB with current Markdown files (add, update, delete)."""
        start = time.perf_counter()

        if force_rebuild:
            try:
                self.client.delete_collection(name=self.settings.chroma_collection_name)
            except Exception:
                pass

        collection = self.get_collection()
        existing_records = collection.get(include=["metadatas"])
        existing_ids: list[str] = existing_records.get("ids") or []
        existing_metas: list[dict] = existing_records.get("metadatas") or []

        # Map each source_path -> (stored_hashes_set, list_of_chunk_ids)
        indexed_by_path: dict[str, tuple[set[str], list[str]]] = {}
        for chunk_id, meta in zip(existing_ids, existing_metas):
            src = str((meta or {}).get("source_path", ""))
            file_hash = str((meta or {}).get("file_hash", ""))
            if src not in indexed_by_path:
                indexed_by_path[src] = (set(), [])
            hashes, ids = indexed_by_path[src]
            if file_hash:
                hashes.add(file_hash)
            ids.append(chunk_id)

        discovered_files = discover_markdown_files(self.settings.knowledge_dir)
        current_paths: dict[str, Path] = {
            to_posix_relative_path(path, self.settings.knowledge_dir): path
            for path in discovered_files
        }

        files_deleted = 0
        files_added = 0
        files_updated = 0
        files_unchanged = 0

        # 1. Remove chunks for deleted files.
        for indexed_path, (_, ids_to_delete) in list(indexed_by_path.items()):
            if indexed_path not in current_paths:
                if ids_to_delete:
                    collection.delete(ids=ids_to_delete)
                if indexed_path:
                    files_deleted += 1

        # 2. Add new files and update modified files.
        chunks_to_upsert: list[DocumentChunk] = []
        for source_path, file_path in current_paths.items():
            raw_text = file_path.read_text(encoding="utf-8-sig", errors="replace")
            cleaned = clean_markdown(raw_text)
            if not cleaned:
                # If a previously indexed file became empty, remove its stale chunks.
                if source_path in indexed_by_path:
                    _, old_ids = indexed_by_path[source_path]
                    if old_ids:
                        collection.delete(ids=old_ids)
                    files_deleted += 1
                continue

            current_hash = compute_sha256(cleaned)
            existing_entry = indexed_by_path.get(source_path)

            if existing_entry is not None:
                stored_hashes, old_ids = existing_entry
                if stored_hashes == {current_hash}:
                    files_unchanged += 1
                    continue
                # File changed (or legacy inconsistent hash): purge stale chunks before re-adding.
                if old_ids:
                    collection.delete(ids=old_ids)
                files_updated += 1
            else:
                files_added += 1

            parts = source_path.split("/")
            category = parts[0] if len(parts) > 1 else "general"
            doc_chunks = chunk_markdown_document(
                raw_text=raw_text,
                source_path=source_path,
                document_name=file_path.name,
                category=category,
                target_tokens=self.settings.chunk_target_tokens,
                max_tokens=self.settings.chunk_max_tokens,
                overlap_tokens=self.settings.chunk_overlap_tokens,
            )
            chunks_to_upsert.extend(doc_chunks)

        if chunks_to_upsert:
            embeddings = self.embedder.embed_documents([c.text for c in chunks_to_upsert])
            collection.upsert(
                ids=[c.chunk_id for c in chunks_to_upsert],
                documents=[c.text for c in chunks_to_upsert],
                embeddings=embeddings,
                metadatas=[c.to_metadata() for c in chunks_to_upsert],
            )

        self._last_snapshot = self._snapshot_knowledge_dir()
        duration_ms = round((time.perf_counter() - start) * 1000, 2)
        return IngestStats(
            files_discovered=len(discovered_files),
            files_added=files_added,
            files_updated=files_updated,
            files_unchanged=files_unchanged,
            files_deleted=files_deleted,
            total_chunks_indexed=collection.count(),
            duration_ms=duration_ms,
        )

    def get_index_stats(self) -> dict:
        """Return per-document and category chunk counts from ChromaDB."""
        collection = self.get_collection()
        records = collection.get(include=["metadatas"])
        metas = records.get("metadatas") or []

        doc_map: dict[str, dict] = {}
        categories: dict[str, int] = {}

        for meta in metas:
            if not meta:
                continue
            src = str(meta.get("source_path", "unknown"))
            name = str(meta.get("document_name", src))
            cat = str(meta.get("category", "general"))
            if src not in doc_map:
                doc_map[src] = {
                    "source_path": src,
                    "document_name": name,
                    "category": cat,
                    "chunks": 0,
                }
            doc_map[src]["chunks"] += 1
            categories[cat] = categories.get(cat, 0) + 1

        documents = sorted(doc_map.values(), key=lambda d: d["source_path"].lower())
        return {
            "total_files": len(documents),
            "total_chunks": len(metas),
            "categories": categories,
            "documents": documents,
        }


def main() -> None:
    """CLI entrypoint for indexing or rebuilding the Akshat AI knowledge base."""
    parser = argparse.ArgumentParser(description="Ingest Markdown knowledge into ChromaDB.")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Drop and rebuild the entire ChromaDB collection from scratch.",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Display current ChromaDB collection statistics after sync.",
    )
    args = parser.parse_args()

    indexer = KnowledgeIndexer()
    result = indexer.sync(force_rebuild=args.rebuild)
    print(
        json.dumps(
            {
                "files_discovered": result.files_discovered,
                "files_added": result.files_added,
                "files_updated": result.files_updated,
                "files_unchanged": result.files_unchanged,
                "files_deleted": result.files_deleted,
                "total_chunks_indexed": result.total_chunks_indexed,
                "duration_ms": result.duration_ms,
            },
            indent=2,
        )
    )
    if args.stats:
        print(json.dumps(indexer.get_index_stats(), indent=2))


if __name__ == "__main__":
    main()
