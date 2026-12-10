"""Integration tests verifying real Markdown ingestion, hybrid retrieval, and all 15 benchmark queries."""

from __future__ import annotations

import pytest

from backend.config import get_settings
from backend.ingest import KnowledgeIndexer
from backend.retriever import KnowledgeRetriever
from backend.schemas import ChatMessage


@pytest.fixture(scope="module")
def real_retriever() -> KnowledgeRetriever:
    """Ensure the persistent ChromaDB index is synced with real knowledge/ files."""
    get_settings.cache_clear()
    settings = get_settings()
    indexer = KnowledgeIndexer(settings=settings)
    indexer.sync(force_rebuild=False)
    return KnowledgeRetriever(settings=settings, indexer=indexer)


def test_real_knowledge_files_indexed(real_retriever: KnowledgeRetriever) -> None:
    """Verify all 8 portfolio Markdown files are indexed in persistent ChromaDB."""
    stats = real_retriever.indexer.get_index_stats()
    assert stats["total_files"] == 8
    assert stats["total_chunks"] >= 30
    docs = {doc["document_name"] for doc in stats["documents"]}
    assert {
        "EXPERIENCE.MD",
        "about.md",
        "career_goals.md",
        "education.md",
        "GENE_GUARD.MD",
        "RADIOACTIVE.MD",
        "SUPPLY_GUARD.md",
        "programming.md",
    }.issubset(docs)


@pytest.mark.parametrize(
    ("question", "expected_doc", "expected_fact_substrings"),
    [
        ("Tell me about yourself.", "about.md", ["Sanjivani University", "AIML"]),
        (
            "What hackathons have you participated in?",
            "EXPERIENCE.MD",
            ["7+ national-level", "1 international"],
        ),
        (
            "How many hackathons have you participated in?",
            "EXPERIENCE.MD",
            ["7+ national-level", "1 international"],
        ),
        (
            "Tell me about your freelance experience.",
            "EXPERIENCE.MD",
            ["Project-based", "web application interfaces"],
        ),
        (
            "What AI/ML frameworks do you use?",
            "GENE_GUARD.MD",
            ["Scikit-learn", "LightGBM", "TensorFlow"],
        ),
        (
            "Explain Radioactive.",
            "RADIOACTIVE.MD",
            ["Fitness OS", "MCP"],
        ),
        (
            "Is Radioactive the same as FitTrack AI?",
            "RADIOACTIVE.MD",
            ["FitTrack AI", "Radioactive"],
        ),
        (
            "What did you build in GeneGuard?",
            "GENE_GUARD.MD",
            ["Random Forest", "Medical RAG"],
        ),
        (
            "Tell me about SupplyGuard.",
            "SUPPLY_GUARD.md",
            ["LightGBM", "Supply Guard"],
        ),
        (
            "What is your strongest project?",
            "RADIOACTIVE.MD",
            ["Radioactive", "GeneGuard", "Supply Guard"],
        ),
        (
            "Have you completed an internship?",
            "EXPERIENCE.MD",
            ["Have not completed a formal internship"],
        ),
        (
            "How can someone contact you?",
            "about.md",
            ["akshtavishwakarma259@gmail.com", "+91 7977818997", "github.com/Akshat-vishwakarm"],
        ),
        (
            "What technologies do you use for backend development?",
            "EXPERIENCE.MD",
            ["FastAPI", "Flask", "Express"],
        ),
        (
            "What is your experience with RAG?",
            "GENE_GUARD.MD",
            ["Medical RAG", "Pinecone", "all-MiniLM-L6-v2"],
        ),
        (
            "What makes your projects technically interesting?",
            "RADIOACTIVE.MD",
            ["GeneGuard", "Radioactive"],
        ),
    ],
)
def test_all_15_benchmark_queries_retrieve_factual_context(
    real_retriever: KnowledgeRetriever,
    question: str,
    expected_doc: str,
    expected_fact_substrings: list[str],
) -> None:
    """Verify every benchmark question retrieves the right document and documented facts."""
    result = real_retriever.retrieve(question)
    assert result.index_empty is False
    assert 1 <= len(result.chunks) <= real_retriever.settings.top_k_results

    retrieved_docs = {chunk.document_name for chunk in result.chunks}
    assert expected_doc in retrieved_docs, (
        f"Expected {expected_doc} for '{question}', got {[(c.document_name, round(c.score, 3)) for c in result.chunks]}"
    )

    combined_context = "\n".join(chunk.content for chunk in result.chunks).lower()
    for fact in expected_fact_substrings:
        assert fact.lower() in combined_context, (
            f"Expected fact '{fact}' missing from retrieved context for '{question}'"
        )


def test_followup_and_negative_queries(real_retriever: KnowledgeRetriever) -> None:
    """Verify follow-up context resolution and rejection of unrelated / missing-fact queries."""
    followup = real_retriever.retrieve(
        "What ML models does it use?",
        history=[
            ChatMessage(role="user", content="Tell me about SupplyGuard"),
            ChatMessage(role="assistant", content="Supply Guard 2.0 is a supply chain platform."),
        ],
    )
    assert followup.chunks
    assert followup.chunks[0].document_name == "SUPPLY_GUARD.md"

    unrelated_weather = real_retriever.retrieve("What is the weather in Tokyo tomorrow?")
    assert unrelated_weather.chunks == []

    unrelated_code = real_retriever.retrieve("Write a python bubble sort algorithm")
    assert unrelated_code.chunks == []

    # Missing facts must never appear in retrieved context either.
    cgpa_res = real_retriever.retrieve("What is Akshat's CGPA?")
    assert "cgpa" not in cgpa_res.final_context.lower()


def test_complete_profile_summary_covers_all_domains(real_retriever: KnowledgeRetriever) -> None:
    """Verify Complete Profile Summary retrieves broad multi-document coverage across the KB."""
    summary_query = (
        "Give me a complete summary of your background, education, technical skills, "
        "programming languages, AI/ML knowledge, projects, project architecture, "
        "development experience, hackathons, practical experience, career goals, "
        "and contact information."
    )
    res = real_retriever.retrieve(summary_query)
    docs = {chunk.document_name for chunk in res.chunks}
    assert len(res.chunks) >= 8
    assert {
        "about.md",
        "education.md",
        "EXPERIENCE.MD",
        "programming.md",
        "career_goals.md",
        "GENE_GUARD.MD",
        "RADIOACTIVE.MD",
        "SUPPLY_GUARD.md",
    }.issubset(docs)
