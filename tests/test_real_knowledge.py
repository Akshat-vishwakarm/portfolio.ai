"""Integration tests verifying organized Markdown indexing and all 15 Phase 10 questions."""

from __future__ import annotations

import pytest

from backend.config import get_settings
from backend.ingest import KnowledgeIndexer
from backend.retriever import KnowledgeRetriever
from backend.schemas import ChatMessage


@pytest.fixture(scope="module")
def real_retriever() -> KnowledgeRetriever:
    """Ensure the persistent ChromaDB index is synchronized with knowledge/ files."""
    get_settings.cache_clear()
    settings = get_settings()
    indexer = KnowledgeIndexer(settings=settings)
    indexer.sync(force_rebuild=False)
    return KnowledgeRetriever(settings=settings, indexer=indexer)


def test_real_knowledge_files_indexed(real_retriever: KnowledgeRetriever) -> None:
    """Verify all 16 organized knowledge files are indexed with standardized metadata."""
    stats = real_retriever.indexer.get_index_stats()
    assert stats["total_files"] == 16
    assert stats["total_chunks"] >= 50
    docs = {doc["document_name"] for doc in stats["documents"]}
    assert {
        "about.md",
        "education.md",
        "career_goals.md",
        "programming.md",
        "frontend.md",
        "backend.md",
        "ai_ml.md",
        "radioactive.md",
        "gene_guard.md",
        "supply_guard.md",
        "rag_portfolio.md",
        "experience.md",
        "internships.md",
        "hackathons.md",
        "achievements.md",
        "recruiter_questions.md",
    }.issubset(docs)

    sample_meta = (real_retriever.indexer.get_collection().get(limit=1, include=["metadatas"])["metadatas"] or [{}])[0]
    for required_field in ("filename", "project", "category", "source", "chunk_index", "document_version"):
        assert required_field in sample_meta


@pytest.mark.parametrize(
    ("question", "expected_docs", "expected_fact_substrings", "forbidden_docs"),
    [
        (
            "Explain all my flagship projects.",
            {"radioactive.md", "gene_guard.md", "supply_guard.md", "rag_portfolio.md"},
            ["Radioactive", "GeneGuard", "Supply Guard", "ChromaDB"],
            {"career_goals.md"},
        ),
        (
            "Explain Radioactive in detail.",
            {"radioactive.md"},
            ["FitTrack AI", "Dexie.js", "ft_live_", "41 registered MCP tools"],
            {"gene_guard.md", "supply_guard.md"},
        ),
        (
            "How does the MCP integration work in Radioactive?",
            {"radioactive.md"},
            ["/sse", "Bearer", "41 registered MCP tools", "get_dashboard_summary"],
            {"gene_guard.md", "supply_guard.md"},
        ),
        (
            "Which machine learning models did I use in GeneGuard?",
            {"gene_guard.md"},
            ["Random Forest", "ROC-AUC", "Metabolic", "Thyroid"],
            {"radioactive.md", "supply_guard.md"},
        ),
        (
            "Explain the RAG pipeline in GeneGuard.",
            {"gene_guard.md"},
            ["Gale Encyclopedia of Medicine", "all-MiniLM-L6-v2", "Pinecone", "LangChain"],
            {"radioactive.md", "supply_guard.md"},
        ),
        (
            "What are GeneGuard's limitations?",
            {"gene_guard.md"},
            ["not clinical", "synthetic training data"],
            {"radioactive.md", "supply_guard.md"},
        ),
        (
            "Explain SupplyGuard's three prediction models.",
            {"supply_guard.md"},
            ["LGBMClassifier", "LGBMRegressor", "0.843", "1.84 days", "1,269.90"],
            {"gene_guard.md", "radioactive.md"},
        ),
        (
            "How does SupplyGuard predict delivery delays?",
            {"supply_guard.md"},
            ["delay_model_v1.pkl", "21", "1.84 days"],
            {"gene_guard.md", "radioactive.md"},
        ),
        (
            "What makes SupplyGuard different from a basic dashboard?",
            {"supply_guard.md"},
            ["10 dedicated pages", "Simulator", "LightGBM"],
            {"gene_guard.md", "radioactive.md"},
        ),
        (
            "What is my technical skill set?",
            {"programming.md", "ai_ml.md", "backend.md", "frontend.md"},
            ["Python", "FastAPI", "React", "Scikit-learn"],
            {"career_goals.md"},
        ),
        (
            "What experience do I have?",
            {"experience.md", "hackathons.md", "internships.md"},
            ["7+ national-level hackathons", "1 international hackathon", "Project-based", "not completed a formal industry internship"],
            {"career_goals.md"},
        ),
        (
            "Explain my education.",
            {"education.md"},
            ["Sanjivani University", "Artificial Intelligence and Machine Learning", "2028"],
            {"gene_guard.md", "supply_guard.md"},
        ),
        (
            "What projects have I built?",
            {"radioactive.md", "gene_guard.md", "supply_guard.md", "rag_portfolio.md"},
            ["Radioactive", "GeneGuard", "Supply Guard", "ChromaDB"],
            set(),
        ),
        (
            "Which project uses ChromaDB?",
            {"rag_portfolio.md"},
            ["ChromaDB", "gemini-embedding-001", "FastAPI"],
            set(),
        ),
        (
            "Tell me something that is not in my knowledge base.",
            {"recruiter_questions.md", "achievements.md"},
            ["CGPA", "not recorded"],
            set(),
        ),
    ],
)
def test_all_15_phase10_benchmark_queries(
    real_retriever: KnowledgeRetriever,
    question: str,
    expected_docs: set[str],
    expected_fact_substrings: list[str],
    forbidden_docs: set[str],
) -> None:
    """Verify every Phase 10 question retrieves grounded docs, facts, and zero cross-project noise."""
    result = real_retriever.retrieve(question)
    assert result.index_empty is False
    assert len(result.chunks) >= 1

    retrieved_docs = {chunk.document_name for chunk in result.chunks}
    missing = expected_docs - retrieved_docs
    assert not missing, (
        f"Missing expected docs {missing} for '{question}'. Got {[(c.document_name, round(c.score, 3)) for c in result.chunks]}"
    )

    leaked = forbidden_docs & retrieved_docs
    assert not leaked, (
        f"Unrelated docs {leaked} leaked into retrieval for '{question}'"
    )

    combined_context = "\n".join(chunk.content for chunk in result.chunks).lower()
    for fact in expected_fact_substrings:
        assert fact.lower() in combined_context, (
            f"Expected fact '{fact}' missing from retrieved context for '{question}'"
        )


def test_multi_turn_followup_chain_and_negative_queries(
    real_retriever: KnowledgeRetriever,
) -> None:
    """Verify GeneGuard follow-up resolution, topic switch, and unrelated rejection."""
    history_turn1 = [
        ChatMessage(role="user", content="Explain GeneGuard."),
        ChatMessage(role="assistant", content="I built GeneGuard 2.0 for genetic & family health analysis."),
    ]
    models_followup = real_retriever.retrieve("Which models did you use?", history=history_turn1)
    assert models_followup.chunks
    assert all(c.project == "GeneGuard" for c in models_followup.chunks)
    assert "random forest" in models_followup.final_context.lower()

    history_turn2 = history_turn1 + [
        ChatMessage(role="user", content="Which models did you use?"),
        ChatMessage(role="assistant", content="I used a Tuned Random Forest for cardiovascular disease plus metabolic, hypertension, thyroid, and cancer pipelines."),
    ]
    limits_followup = real_retriever.retrieve("What about its limitations?", history=history_turn2)
    assert limits_followup.chunks
    assert all(c.project == "GeneGuard" for c in limits_followup.chunks)
    assert "not clinically" in limits_followup.final_context.lower() or "synthetic training data" in limits_followup.final_context.lower()

    switched = real_retriever.retrieve("Explain my education.", history=history_turn2)
    assert switched.chunks
    assert all(c.project == "general" for c in switched.chunks)
    assert any(c.document_name == "education.md" for c in switched.chunks)

    assert real_retriever.retrieve("What is the weather in Tokyo tomorrow?").chunks == []
    assert real_retriever.retrieve("Write a python bubble sort algorithm").chunks == []

    cgpa_res = real_retriever.retrieve("What is Akshat's CGPA?")
    # Must retrieve gap disclosure if matched, never an invented numeric GPA.
    assert "3." not in cgpa_res.final_context and "8." not in cgpa_res.final_context or "not recorded" in cgpa_res.final_context.lower()


def test_complete_profile_summary_covers_all_domains(real_retriever: KnowledgeRetriever) -> None:
    """Verify Complete Profile Summary retrieves broad coverage across flagship projects and bio."""
    summary_query = (
        "Give me a complete summary of your background, education, technical skills, "
        "programming languages, AI/ML knowledge, projects, project architecture, "
        "development experience, hackathons, practical experience, career goals, "
        "and contact information."
    )
    res = real_retriever.retrieve(summary_query)
    docs = {chunk.document_name for chunk in res.chunks}
    assert len(res.chunks) >= 8
    assert {"about.md", "education.md", "gene_guard.md", "radioactive.md", "supply_guard.md"}.issubset(docs)
