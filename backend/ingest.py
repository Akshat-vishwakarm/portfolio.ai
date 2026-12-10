"""Recursive Markdown discovery, heading-aware chunking, and incremental ChromaDB indexing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import re
import threading
import time
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection

from backend.config import Settings, get_settings
from backend.embeddings import GeminiEmbedder, TextEmbedder
from backend.utils import (
    clean_markdown,
    compute_sha256,
    estimate_tokens,
    extract_document_title,
    to_posix_relative_path,
)

logger = logging.getLogger("akshat_ai.ingest")

_HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_FENCE_PATTERN = re.compile(r"^(`{3,}|~{3,})")
_FRONTMATTER_PATTERN = re.compile(r"^\s*---\s*\n[\s\S]*?\n---\s*(?:\n|$)")

_CANONICAL_PROJECTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:gene_?guard)", re.IGNORECASE), "GeneGuard"),
    (re.compile(r"(?:radioactive|fit_?track)", re.IGNORECASE), "Radioactive"),
    (re.compile(r"(?:supply_?guard)", re.IGNORECASE), "SupplyGuard"),
    (re.compile(r"(?:rag_?portfolio|portfolio\.?ai|akshat_?ai)", re.IGNORECASE), "RAG Portfolio AI"),
)


def infer_project_and_category(source_path: str, doc_title: str) -> tuple[str, str]:
    """Derive clean canonical category and project metadata from relative path and title."""
    parts = [p for p in source_path.replace("\\", "/").split("/") if p]
    category = parts[0].lower() if len(parts) > 1 else "general"

    if category == "projects":
        probe = f"{Path(source_path).stem} {doc_title}"
        for pattern, canonical_name in _CANONICAL_PROJECTS:
            if pattern.search(probe):
                return canonical_name, category
        stem_label = Path(source_path).stem.replace("_", " ").replace("-", " ").strip().title()
        return stem_label or "general", category

    return "general", category


def _strip_empty_frontmatter(text: str) -> str:
    """Remove optional YAML frontmatter before checking whether content is empty."""
    stripped = _FRONTMATTER_PATTERN.sub("", text, count=1).strip()
    return stripped


@dataclass(frozen=True)
class MarkdownSection:
    """Logical Markdown section extracted alongside its heading hierarchy."""

    doc_title: str
    parent_section: str
    heading: str
    content: str
    tokens: int


@dataclass(frozen=True)
class DocumentChunk:
    """Chunk ready for embedding and persistent storage in ChromaDB."""

    chunk_id: str
    text: str
    embedding_text: str
    source_path: str
    document_name: str
    doc_title: str
    project: str
    category: str
    heading: str
    chunk_index: int
    file_hash: str
    document_version: str
    token_estimate: int

    def to_metadata(self) -> dict[str, str | int]:
        """Serialize standardized chunk metadata to ChromaDB-compatible primitive values."""
        return {
            "chunk_id": self.chunk_id,
            "source_path": self.source_path,
            "source": self.source_path,
            "document_name": self.document_name,
            "filename": self.document_name,
            "doc_title": self.doc_title,
            "project": self.project,
            "category": self.category,
            "heading": self.heading,
            "chunk_index": self.chunk_index,
            "file_hash": self.file_hash,
            "document_version": self.document_version,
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

    def active_parent_section() -> str:
        return heading_stack.get(2, active_doc_title())

    def active_heading() -> str:
        subheadings = [heading_stack[lvl] for lvl in sorted(heading_stack) if lvl > 1]
        if subheadings:
            return " > ".join(subheadings)
        if 1 in heading_stack:
            return heading_stack[1]
        return doc_title

    def flush_section() -> bool:
        body = "\n".join(current_lines).strip()
        if not body:
            return False
        # Do not emit standalone heading-only blocks with zero prose content beneath them.
        non_heading_lines = [
            ln for ln in body.splitlines() if ln.strip() and not _HEADING_PATTERN.match(ln.strip())
        ]
        if not non_heading_lines:
            return False
        sections.append(
            MarkdownSection(
                doc_title=active_doc_title(),
                parent_section=active_parent_section(),
                heading=active_heading(),
                content=body,
                tokens=estimate_tokens(body),
            )
        )
        return True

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
                if flush_section():
                    current_lines = []
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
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
                parent_section=doc_title,
                heading=doc_title,
                content=markdown_text.strip(),
                tokens=estimate_tokens(markdown_text),
            )
        )
    return sections


def _group_atomic_blocks(text: str) -> list[str]:
    """Group paragraphs while keeping fenced code blocks and Markdown tables intact."""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False
    fence_char = ""
    in_table = False

    def flush() -> None:
        nonlocal buf
        joined = "\n".join(buf).strip()
        if joined:
            blocks.append(joined)
        buf = []

    for line in text.splitlines():
        stripped = line.strip()
        fence_match = _FENCE_PATTERN.match(stripped)
        if fence_match:
            marker = fence_match.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_char = marker
            elif marker == fence_char:
                in_fence = False
                fence_char = ""
            buf.append(line)
            continue

        if in_fence:
            buf.append(line)
            continue

        is_table_row = stripped.startswith("|") and "|" in stripped[1:]
        if is_table_row:
            if not in_table and buf:
                flush()
            in_table = True
            buf.append(line)
            continue
        elif in_table:
            in_table = False
            flush()

        if not stripped:
            flush()
        else:
            buf.append(line)

    flush()
    return blocks


def _split_large_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split an oversized section along paragraph/table/code boundaries with overlap."""
    paragraphs = _group_atomic_blocks(text)
    units: list[str] = []
    for para in paragraphs:
        if estimate_tokens(para) <= max_tokens:
            units.append(para)
        else:
            lines = [ln.rstrip() for ln in para.splitlines() if ln.strip()]
            for ln in lines:
                if estimate_tokens(ln) <= max_tokens:
                    units.append(ln)
                else:
                    words = ln.split()
                    step_words = max(40, int(max_tokens / 1.33) - 20)
                    overlap_words = max(12, int(overlap_tokens / 1.33))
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


def _build_embedding_text(
    *,
    project: str,
    category: str,
    doc_title: str,
    heading: str,
    body: str,
) -> str:
    """Create full semantic embedding text preserving project, category, and section cues."""
    prefix = (
        f"Project: {project} | "
        if project != "general"
        else ""
    ) + f"Title: {doc_title} | Category: {category} | Section: {heading}"
    return f"{prefix}\n\n{body}"


def chunk_markdown_document(
    *,
    raw_text: str,
    source_path: str,
    document_name: str,
    category: str | None = None,
    project: str | None = None,
    target_tokens: int = 320,
    max_tokens: int = 480,
    overlap_tokens: int = 85,
) -> list[DocumentChunk]:
    """Clean and split a Markdown file into heading-preserving overlapping chunks."""
    if "\x00" in raw_text:
        logger.warning("Skipping binary/malformed file with null bytes: %s", source_path)
        return []

    cleaned = clean_markdown(_strip_empty_frontmatter(raw_text))
    if not cleaned:
        return []

    file_hash = compute_sha256(cleaned)
    doc_version = file_hash[:12]
    doc_title = extract_document_title(cleaned, Path(document_name).stem)
    inferred_project, inferred_category = infer_project_and_category(source_path, doc_title)
    resolved_project = project or inferred_project
    resolved_category = category or inferred_category

    sections = parse_markdown_sections(cleaned, doc_title)

    # Keep distinct ## major sections separate unless small subsections share the same ## parent.
    grouped_blocks: list[tuple[str, str, str, str]] = []
    pending_sections: list[MarkdownSection] = []
    pending_tokens = 0

    def flush_pending() -> None:
        nonlocal pending_sections, pending_tokens
        if not pending_sections:
            return
        block_title = pending_sections[0].doc_title
        parent_sec = pending_sections[0].parent_section
        headings: list[str] = []
        for sec in pending_sections:
            if sec.heading not in headings:
                headings.append(sec.heading)
        combined_heading = " | ".join(headings[:2])
        if len(headings) > 2:
            combined_heading += " | ..."
        combined_body = "\n\n".join(sec.content for sec in pending_sections)
        grouped_blocks.append((block_title, parent_sec, combined_heading, combined_body))
        pending_sections = []
        pending_tokens = 0

    for sec in sections:
        if pending_sections and (
            sec.doc_title != pending_sections[0].doc_title
            or sec.parent_section != pending_sections[0].parent_section
        ):
            flush_pending()

        if sec.tokens > max_tokens:
            flush_pending()
            for part in _split_large_text(
                sec.content,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            ):
                grouped_blocks.append((sec.doc_title, sec.parent_section, sec.heading, part))
            continue

        if pending_sections and (
            pending_tokens + sec.tokens > target_tokens
            or pending_tokens + sec.tokens > max_tokens
        ):
            flush_pending()

        pending_sections.append(sec)
        pending_tokens += sec.tokens

    flush_pending()

    document_chunks: list[DocumentChunk] = []
    prev_tail_text = ""
    prev_parent_section = ""

    for idx, (block_title, parent_sec, heading, body) in enumerate(grouped_blocks):
        chunk_body = body
        if (
            idx > 0
            and prev_tail_text
            and overlap_tokens > 0
            and parent_sec == prev_parent_section
        ):
            candidate = f"{prev_tail_text}\n\n{body}"
            if estimate_tokens(candidate) <= max_tokens:
                chunk_body = candidate

        project_header = f" | Project: {resolved_project}" if resolved_project != "general" else ""
        formatted_text = (
            f"Document: {block_title}{project_header} | Category: {resolved_category} ({source_path})\n"
            f"Section: {heading}\n\n"
            f"{chunk_body}"
        )
        embedding_text = _build_embedding_text(
            project=resolved_project,
            category=resolved_category,
            doc_title=block_title,
            heading=heading,
            body=chunk_body,
        )

        document_chunks.append(
            DocumentChunk(
                chunk_id=f"{source_path}::chunk_{idx}",
                text=formatted_text,
                embedding_text=embedding_text,
                source_path=source_path,
                document_name=document_name,
                doc_title=block_title,
                project=resolved_project,
                category=resolved_category,
                heading=heading,
                chunk_index=idx,
                file_hash=file_hash,
                document_version=doc_version,
                token_estimate=estimate_tokens(formatted_text),
            )
        )

        prev_parent_section = parent_sec
        if overlap_tokens > 0:
            words = body.split()
            overlap_word_count = min(len(words), max(18, int(overlap_tokens / 1.33)))
            if len(words) > overlap_word_count:
                prev_tail_text = "... " + " ".join(words[-overlap_word_count:])
            else:
                prev_tail_text = ""

    return document_chunks


class KnowledgeIndexer:
    """Manages incremental Markdown ingestion and thread-safe persistent ChromaDB storage."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: TextEmbedder | None = None,
        chroma_client: chromadb.ClientAPI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._embedder = embedder
        self._chroma_lock = threading.RLock()
        self._last_snapshot: tuple[tuple[str, int, int], ...] | None = None
        if chroma_client is not None:
            self.client = chroma_client
        else:
            self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.settings.chroma_dir))

    @property
    def lock(self) -> threading.RLock:
        """Reentrant lock serializing ChromaDB reads/writes against concurrent corruption."""
        return self._chroma_lock

    def _snapshot_knowledge_dir(self) -> tuple[tuple[str, int, int], ...]:
        """Capture lightweight file path, size, and mtime_ns signature for stale checks."""
        entries: list[tuple[str, int, int]] = []
        for path in discover_markdown_files(self.settings.knowledge_dir):
            try:
                stat = path.stat()
            except OSError:
                continue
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
        with self._chroma_lock:
            current_snapshot = self._snapshot_knowledge_dir()
            if self._last_snapshot is not None and current_snapshot == self._last_snapshot:
                return None
            stats = self.sync(force_rebuild=False)
            self._last_snapshot = self._snapshot_knowledge_dir()
            return stats

    def _active_embedding_meta(self) -> tuple[str, int]:
        """Return active embedding model identifier and vector dimensionality."""
        model = getattr(self._embedder, "model_name", None) or self.settings.embedding_model
        dim = getattr(self._embedder, "dimensionality", None) or self.settings.embedding_dimensionality
        return str(model), int(dim)

    def _collection_matches_active_embedder(self, collection: Collection) -> bool:
        """Return True iff collection vectors match active embedding model & dimension."""
        count = collection.count()
        if count == 0:
            return True

        active_model, active_dim = self._active_embedding_meta()
        meta = collection.metadata or {}
        stored_model = meta.get("embedding_model")
        stored_dim = meta.get("embedding_dimensionality")

        if stored_model != active_model or (stored_dim is not None and int(stored_dim) != active_dim):
            logger.warning(
                "Collection embedding metadata mismatch (stored=%s/%s vs active=%s/%s); re-indexing required.",
                stored_model,
                stored_dim,
                active_model,
                active_dim,
            )
            return False

        peek = collection.peek(limit=1)
        peek_vecs = peek.get("embeddings")
        if peek_vecs is not None and len(peek_vecs) > 0 and len(peek_vecs[0]) != active_dim:
            logger.warning(
                "Stored vector dimension %d mismatches expected %d; re-indexing required.",
                len(peek_vecs[0]),
                active_dim,
            )
            return False

        return True

    def bootstrap_if_empty(self) -> IngestStats | None:
        """Seed ChromaDB from repository Markdown when empty or embedding model changed."""
        with self._chroma_lock:
            collection = self.get_collection()
            existing_count = collection.count()
            if existing_count > 0 and self._collection_matches_active_embedder(collection):
                logger.info(
                    "Existing ChromaDB collection '%s' already has %d chunks; preserving data.",
                    self.settings.chroma_collection_name,
                    existing_count,
                )
                self._last_snapshot = self._snapshot_knowledge_dir()
                return None

            needs_rebuild = existing_count > 0
            logger.info(
                "Bootstrapping ChromaDB collection '%s' at '%s' (rebuild=%s).",
                self.settings.chroma_collection_name,
                self.settings.chroma_dir,
                needs_rebuild,
            )
            return self.sync(force_rebuild=needs_rebuild)

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = GeminiEmbedder(
                model_name=self.settings.embedding_model,
                dimensionality=self.settings.embedding_dimensionality,
                batch_size=self.settings.embedding_batch_size,
                settings=self.settings,
            )
        return self._embedder

    def get_collection(self) -> Collection:
        """Return or create the cosine-similarity ChromaDB collection without default ONNX."""
        active_model, active_dim = self._active_embedding_meta()
        with self._chroma_lock:
            return self.client.get_or_create_collection(
                name=self.settings.chroma_collection_name,
                metadata={
                    "hnsw:space": "cosine",
                    "embedding_model": active_model,
                    "embedding_dimensionality": active_dim,
                },
                embedding_function=None,
            )

    def sync(self, force_rebuild: bool = False) -> IngestStats:
        """Synchronize ChromaDB with current Markdown files (add, update, delete)."""
        start = time.perf_counter()

        with self._chroma_lock:
            if not force_rebuild:
                existing_col = self.get_collection()
                if not self._collection_matches_active_embedder(existing_col):
                    force_rebuild = True

            if force_rebuild:
                logger.info("Rebuilding ChromaDB collection '%s'", self.settings.chroma_collection_name)
                try:
                    self.client.delete_collection(name=self.settings.chroma_collection_name)
                except Exception:
                    pass

            collection = self.get_collection()
            existing_records = collection.get(include=["metadatas"])
            existing_ids: list[str] = existing_records.get("ids") or []
            existing_metas: list[dict] = existing_records.get("metadatas") or []

            # Map each source_path -> (stored_hashes_set, has_required_fields, list_of_chunk_ids)
            indexed_by_path: dict[str, tuple[set[str], bool, list[str]]] = {}
            for chunk_id, meta in zip(existing_ids, existing_metas):
                meta_dict = meta or {}
                src = str(meta_dict.get("source_path", ""))
                file_hash = str(meta_dict.get("file_hash", ""))
                has_schema = (
                    "project" in meta_dict
                    and "filename" in meta_dict
                    and "document_version" in meta_dict
                )
                if src not in indexed_by_path:
                    indexed_by_path[src] = (set(), True, [])
                hashes, schema_ok, ids = indexed_by_path[src]
                if file_hash:
                    hashes.add(file_hash)
                indexed_by_path[src] = (hashes, schema_ok and has_schema, ids)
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

            # 1. Remove chunks belonging to deleted or moved source files.
            for indexed_path, (_, _, ids_to_delete) in list(indexed_by_path.items()):
                if indexed_path not in current_paths:
                    if ids_to_delete:
                        collection.delete(ids=ids_to_delete)
                        logger.info("Removed %d stale chunks for deleted file '%s'", len(ids_to_delete), indexed_path)
                    if indexed_path:
                        files_deleted += 1

            # 2. Add new files and re-index modified/legacy-schema files.
            chunks_to_upsert: list[DocumentChunk] = []
            for source_path, file_path in current_paths.items():
                try:
                    raw_text = file_path.read_text(encoding="utf-8-sig", errors="replace")
                except OSError as exc:
                    logger.warning("Unable to read knowledge file '%s': %s", source_path, exc)
                    continue

                if "\x00" in raw_text:
                    logger.warning("Skipping binary/corrupt knowledge file '%s'", source_path)
                    continue

                cleaned = clean_markdown(_strip_empty_frontmatter(raw_text))
                if not cleaned:
                    logger.info("Skipping empty knowledge file '%s'", source_path)
                    if source_path in indexed_by_path:
                        _, _, old_ids = indexed_by_path[source_path]
                        if old_ids:
                            collection.delete(ids=old_ids)
                        files_deleted += 1
                    continue

                current_hash = compute_sha256(cleaned)
                existing_entry = indexed_by_path.get(source_path)

                if existing_entry is not None:
                    stored_hashes, schema_ok, old_ids = existing_entry
                    if stored_hashes == {current_hash} and schema_ok:
                        files_unchanged += 1
                        continue
                    if old_ids:
                        collection.delete(ids=old_ids)
                    files_updated += 1
                else:
                    files_added += 1

                doc_chunks = chunk_markdown_document(
                    raw_text=raw_text,
                    source_path=source_path,
                    document_name=file_path.name,
                    target_tokens=self.settings.chunk_target_tokens,
                    max_tokens=self.settings.chunk_max_tokens,
                    overlap_tokens=self.settings.chunk_overlap_tokens,
                )
                chunks_to_upsert.extend(doc_chunks)

            if chunks_to_upsert:
                embeddings = self.embedder.embed_documents([c.embedding_text for c in chunks_to_upsert])
                collection.upsert(
                    ids=[c.chunk_id for c in chunks_to_upsert],
                    documents=[c.text for c in chunks_to_upsert],
                    embeddings=embeddings,
                    metadatas=[c.to_metadata() for c in chunks_to_upsert],
                )
                logger.info("Upserted %d chunks across added/updated documents", len(chunks_to_upsert))

            self._last_snapshot = self._snapshot_knowledge_dir()
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            stats = IngestStats(
                files_discovered=len(discovered_files),
                files_added=files_added,
                files_updated=files_updated,
                files_unchanged=files_unchanged,
                files_deleted=files_deleted,
                total_chunks_indexed=collection.count(),
                duration_ms=duration_ms,
            )
            logger.info(
                "Knowledge sync finished: discovered=%d added=%d updated=%d unchanged=%d deleted=%d chunks=%d ms=%.1f",
                stats.files_discovered,
                stats.files_added,
                stats.files_updated,
                stats.files_unchanged,
                stats.files_deleted,
                stats.total_chunks_indexed,
                stats.duration_ms,
            )
            return stats

    def get_index_stats(self) -> dict:
        """Return per-document and category chunk counts from ChromaDB."""
        with self._chroma_lock:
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
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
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
