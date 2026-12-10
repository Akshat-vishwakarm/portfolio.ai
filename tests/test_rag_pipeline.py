"""Tests for Markdown discovery, chunking, incremental ChromaDB sync, and retrieval."""

from __future__ import annotations

from pathlib import Path
import shutil
import uuid

import chromadb

from backend.config import Settings
from backend.ingest import (
    KnowledgeIndexer,
    chunk_markdown_document,
    discover_markdown_files,
)
from backend.retriever import KnowledgeRetriever
from backend.schemas import ChatMessage


class KeywordTestEmbedder:
    """Deterministic lightweight vector embedder for fast unit tests without HF downloads."""

    _TOPICS = (
        ("geneguard", "gene", "genetic", "cardiovascular", "thyroid", "pinecone", "gale", "medical"),
        ("radioactive", "fitness", "workout", "mcp", "ft_live", "dexie", "firestore", "nutrition"),
        ("supply", "shipping", "corridor", "lightgbm", "freight", "ripple", "route", "congestion"),
        ("education", "sanjivani", "b.tech", "aiml", "kopargaon", "2028", "coursework", "university"),
        ("experience", "hackathon", "freelance", "internship", "independent", "projects"),
        ("python", "javascript", "typescript", "c++", "java", "programming", "sql", "r"),
        ("career", "goal", "japan", "startup", "intern", "ambitions"),
    )

    def _encode(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [0.05] * len(self._TOPICS)
        for idx, keywords in enumerate(self._TOPICS):
            hits = sum(lowered.count(kw) for kw in keywords)
            vec[idx] += float(hits)
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec] if norm > 0 else vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode(query)


def _make_temp_dirs(tmp_path: Path) -> tuple[Path, Path]:
    knowledge_dir = tmp_path / "knowledge"
    chroma_dir = tmp_path / "chroma_db"
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return knowledge_dir, chroma_dir


def test_recursive_case_insensitive_markdown_discovery(tmp_path: Path) -> None:
    """Discover .md and .MD files recursively including nested future subfolders."""
    kdir, _ = _make_temp_dirs(tmp_path)
    (kdir / "root.md").write_text("# Root", encoding="utf-8")
    (kdir / "nested" / "sub").mkdir(parents=True)
    (kdir / "nested" / "NOTES.MD").write_text("# Notes", encoding="utf-8")
    (kdir / "nested" / "sub" / "DeepFile.Md").write_text("# Deep", encoding="utf-8")
    (kdir / "nested" / "ignore.txt").write_text("not markdown", encoding="utf-8")

    found = [p.relative_to(kdir).as_posix() for p in discover_markdown_files(kdir)]
    assert found == ["nested/NOTES.MD", "nested/sub/DeepFile.Md", "root.md"]


def test_markdown_chunking_preserves_headings_and_code_blocks() -> None:
    """Ensure chunks preserve metadata, stay bounded, and ignore # inside fenced code."""
    sample = (
        "# Sample Project\n\n"
        "## Architecture\n\n"
        + (" ".join(["pipeline"] * 120))
        + "\n\n```python\n# This comment is NOT a heading\nx = 1\n```\n\n"
        "## Deployment\n\n"
        + (" ".join(["vercel"] * 220))
    )
    chunks = chunk_markdown_document(
        raw_text=sample,
        source_path="projects/sample.md",
        document_name="sample.md",
        category="projects",
        target_tokens=360,
        max_tokens=460,
        overlap_tokens=60,
    )

    assert len(chunks) >= 2
    assert all(chunk.source_path == "projects/sample.md" for chunk in chunks)
    assert all(chunk.document_name == "sample.md" for chunk in chunks)
    assert all("This comment is NOT a heading" not in chunk.heading for chunk in chunks)
    assert all(chunk.token_estimate <= 560 for chunk in chunks)


def test_incremental_sync_dedup_update_and_delete(tmp_path: Path) -> None:
    """Verify duplicate prevention, file editing cleanup, and deleted file pruning."""
    kdir, cdir = _make_temp_dirs(tmp_path)
    (kdir / "projects").mkdir()
    proj_file = kdir / "projects" / "geneguard.MD"
    proj_file.write_text(
        "# GeneGuard\n\n## Overview\n\nGeneGuard predicts cardiovascular risk using Random Forest.\n",
        encoding="utf-8",
    )
    extra_file = kdir / "about.md"
    extra_file.write_text("# About\n\nAkshat studies B.Tech AIML at Sanjivani University.\n", encoding="utf-8")

    settings = Settings(
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"test_{uuid.uuid4().hex[:8]}",
    )
    client = chromadb.EphemeralClient()
    indexer = KnowledgeIndexer(
        settings=settings,
        embedder=KeywordTestEmbedder(),
        chroma_client=client,
    )

    # First sync adds both files.
    first = indexer.sync()
    assert first.files_discovered == 2
    assert first.files_added == 2
    assert first.files_updated == 0
    assert first.total_chunks_indexed >= 2
    initial_chunks = first.total_chunks_indexed

    # Second sync with no file changes must NOT duplicate chunks.
    second = indexer.sync()
    assert second.files_added == 0
    assert second.files_updated == 0
    assert second.files_unchanged == 2
    assert second.files_deleted == 0
    assert second.total_chunks_indexed == initial_chunks

    # Edit file with much shorter content and verify stale chunks are replaced cleanly.
    proj_file.write_text(
        "# GeneGuard Updated\n\n## Summary\n\nUpdated thyroid and cardiovascular analysis.\n",
        encoding="utf-8",
    )
    third = indexer.sync()
    assert third.files_updated == 1
    assert third.files_unchanged == 1

    # Delete extra_file and verify its chunks are pruned from ChromaDB.
    extra_file.unlink()
    fourth = indexer.sync()
    assert fourth.files_deleted == 1
    stats = indexer.get_index_stats()
    assert stats["total_files"] == 1
    assert [d["source_path"] for d in stats["documents"]] == ["projects/geneguard.MD"]


def test_empty_kb_and_followup_retrieval(tmp_path: Path) -> None:
    """Verify empty DB returns index_empty=True and follow-up expansion preserves topic."""
    kdir, cdir = _make_temp_dirs(tmp_path)
    settings = Settings(
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"test_{uuid.uuid4().hex[:8]}",
        MIN_RELEVANCE_SCORE=0.65,
    )
    client = chromadb.EphemeralClient()
    embedder = KeywordTestEmbedder()
    indexer = KnowledgeIndexer(settings=settings, embedder=embedder, chroma_client=client)
    retriever = KnowledgeRetriever(settings=settings, indexer=indexer)

    empty_res = retriever.retrieve("Tell me about Akshat")
    assert empty_res.index_empty is True
    assert empty_res.chunks == []

    # Populate two distinct topics.
    (kdir / "projects").mkdir()
    (kdir / "projects" / "RADIOACTIVE.MD").write_text(
        "# Radioactive\n\n## Stack\n\nRadioactive fitness OS uses MCP server, Firestore, Dexie, ft_live tokens.\n",
        encoding="utf-8",
    )
    (kdir / "projects" / "SUPPLY_GUARD.md").write_text(
        "# Supply Guard\n\n## ML\n\nSupply Guard forecasts shipping corridor congestion and freight using LightGBM.\n",
        encoding="utf-8",
    )
    indexer.sync()

    # Follow-up question with pronoun "it" should resolve to Radioactive via history.
    history = [
        ChatMessage(role="user", content="Tell me about Radioactive"),
        ChatMessage(role="assistant", content="Radioactive is a fitness OS."),
    ]
    followup_res = retriever.retrieve("What stack does it use?", history=history)
    assert followup_res.index_empty is False
    assert len(followup_res.chunks) >= 1
    assert followup_res.chunks[0].document_name == "RADIOACTIVE.MD"
    assert followup_res.query_plan is not None
    assert followup_res.query_plan.followup_resolved is True
    assert followup_res.query_plan.target_projects == ("Radioactive",)


def test_metadata_table_preservation_and_malformed_file_handling(tmp_path: Path) -> None:
    """Verify required chunk metadata, intact tables, and safe skipping of empty/binary files."""
    kdir, cdir = _make_temp_dirs(tmp_path)
    (kdir / "projects").mkdir()
    (kdir / "projects" / "supply_guard.md").write_text(
        "# Supply Guard 2.0\n\n## Models\n\n"
        "| Model | Target | Metric |\n|---|---|---|\n"
        "| LGBMClassifier | Delay >= 12 | ROC-AUC 0.843 |\n"
        "| LGBMRegressor | Delay days | MAE 1.84 |\n",
        encoding="utf-8",
    )
    (kdir / "projects" / "empty.md").write_text("---\ntitle: blank\n---\n\n   ", encoding="utf-8")
    (kdir / "projects" / "corrupt.md").write_bytes(b"bad\x00binary\x00content")

    settings = Settings(
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"meta_{uuid.uuid4().hex[:8]}",
    )
    indexer = KnowledgeIndexer(
        settings=settings,
        embedder=KeywordTestEmbedder(),
        chroma_client=chromadb.EphemeralClient(),
    )
    stats = indexer.sync()
    assert stats.files_discovered == 3
    assert stats.files_added == 1
    assert stats.total_chunks_indexed == 1

    records = indexer.get_collection().get(include=["metadatas", "documents"])
    meta = records["metadatas"][0]
    assert meta["project"] == "SupplyGuard"
    assert meta["category"] == "projects"
    assert meta["filename"] == "supply_guard.md"
    assert meta["source"] == "projects/supply_guard.md"
    assert meta["chunk_index"] == 0
    assert len(str(meta["document_version"])) >= 8
    assert "| LGBMRegressor | Delay days | MAE 1.84 |" in records["documents"][0]


def test_topic_switch_resets_followup_project_scope(tmp_path: Path) -> None:
    """Switching to an explicit topic like education must not inherit an earlier project filter."""
    kdir, cdir = _make_temp_dirs(tmp_path)
    (kdir / "projects").mkdir()
    (kdir / "projects" / "gene_guard.md").write_text(
        "# GeneGuard 2.0\n\n## Overview\n\nGeneGuard predicts cardiovascular risk using Random Forest.\n",
        encoding="utf-8",
    )
    (kdir / "personal").mkdir()
    (kdir / "personal" / "education.md").write_text(
        "# Education\n\nI study B.Tech AIML at Sanjivani University, Kopargaon.\n",
        encoding="utf-8",
    )

    settings = Settings(
        KNOWLEDGE_DIR=kdir,
        CHROMA_DIR=cdir,
        CHROMA_COLLECTION_NAME=f"switch_{uuid.uuid4().hex[:8]}",
        MIN_RELEVANCE_SCORE=0.35,
    )
    indexer = KnowledgeIndexer(
        settings=settings,
        embedder=KeywordTestEmbedder(),
        chroma_client=chromadb.EphemeralClient(),
    )
    indexer.sync()
    retriever = KnowledgeRetriever(settings=settings, indexer=indexer)

    history = [
        ChatMessage(role="user", content="Explain GeneGuard."),
        ChatMessage(role="assistant", content="I built GeneGuard 2.0 using Random Forest."),
    ]
    switched = retriever.retrieve("Explain my education.", history=history)
    assert switched.query_plan is not None
    assert switched.query_plan.intent == "education"
    assert switched.query_plan.followup_resolved is False
    assert all(c.document_name == "education.md" for c in switched.chunks)
