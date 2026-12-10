"""Stage 2 verification tests for configuration, dependencies, and knowledge layout."""

from pathlib import Path

from backend.config import BASE_DIR, Settings, get_settings


def test_core_dependencies_importable() -> None:
    """Verify all lightweight backend dependencies import cleanly without PyTorch/HF."""
    import importlib.metadata

    import chromadb  # noqa: F401
    import dotenv  # noqa: F401
    import fastapi  # noqa: F401
    from google import genai  # noqa: F401
    import pydantic  # noqa: F401
    import pydantic_settings  # noqa: F401
    import uvicorn  # noqa: F401

    for removed_dist in ("sentence-transformers", "torch", "transformers"):
        try:
            importlib.metadata.version(removed_dist)
        except importlib.metadata.PackageNotFoundError:
            continue
        raise AssertionError(f"Heavy local ML package should be removed: {removed_dist}")


def test_knowledge_files_preserved() -> None:
    """Verify all organized Markdown knowledge files exist under knowledge/."""
    expected_relative_paths = {
        Path("achievements/achievements.md"),
        Path("experience/experience.md"),
        Path("experience/hackathons.md"),
        Path("experience/internships.md"),
        Path("faq/recruiter_questions.md"),
        Path("personal/about.md"),
        Path("personal/career_goals.md"),
        Path("personal/education.md"),
        Path("projects/gene_guard.md"),
        Path("projects/radioactive.md"),
        Path("projects/rag_portfolio.md"),
        Path("projects/supply_guard.md"),
        Path("skills/ai_ml.md"),
        Path("skills/backend.md"),
        Path("skills/frontend.md"),
        Path("skills/programming.md"),
    }
    knowledge_dir = BASE_DIR / "knowledge"
    assert knowledge_dir.is_dir()

    discovered = {
        path.relative_to(knowledge_dir)
        for path in knowledge_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".md"
    }
    assert expected_relative_paths.issubset(discovered)


def test_settings_defaults_and_paths() -> None:
    """Verify Settings resolves project paths and validates placeholder API keys."""
    get_settings.cache_clear()
    settings = get_settings()

    assert settings.knowledge_dir == (BASE_DIR / "knowledge").resolve()
    assert settings.chroma_dir == (BASE_DIR / "chroma_db").resolve()
    assert settings.embedding_model == "gemini-embedding-001"
    assert settings.embedding_dimensionality == 768
    assert settings.gemini_model == "gemini-3.5-flash-lite"


def test_legacy_minilm_embedding_model_normalizes_to_gemini(monkeypatch) -> None:
    """Legacy all-MiniLM-L6-v2 env value maps cleanly to Gemini embeddings."""
    from backend.config import Settings

    monkeypatch.setenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "gemini-embedding-001"
    assert 3 <= settings.top_k_results <= 8
    assert 0.0 <= settings.gemini_temperature <= 0.6
    assert settings.chunk_max_tokens >= settings.chunk_target_tokens
    assert "http://localhost:3000" in settings.cors_origins
    assert "http://127.0.0.1:3000" in settings.cors_origins

    custom_cors = Settings(FRONTEND_ORIGIN="https://akshat.dev, http://localhost:3001")
    assert "https://akshat.dev" in custom_cors.cors_origins
    assert "http://localhost:3001" in custom_cors.cors_origins

    placeholder_settings = Settings(GEMINI_API_KEY="your_gemini_api_key_here")
    assert placeholder_settings.is_gemini_configured is False

    real_key_settings = Settings(GEMINI_API_KEY="AIzaSyTestExampleKey12345")
    assert real_key_settings.is_gemini_configured is True


def test_production_cors_and_render_chroma_persist_directory(tmp_path: Path) -> None:
    """Verify production CORS avoids wildcards/localhost and honors CHROMA_PERSIST_DIRECTORY."""
    prod = Settings(
        ENVIRONMENT="production",
        GEMINI_API_KEY="AIzaProdKey1234567890",
        CHROMA_PERSIST_DIRECTORY=str(tmp_path / "var" / "data" / "chroma"),
        FRONTEND_URL="https://portfolio-ai.vercel.app/",
        ALLOWED_ORIGINS="*, https://custom.akshat.dev ",
        ALLOWED_ORIGIN_REGEX=r"^https://portfolio-ai-[a-z0-9-]+\.vercel\.app$",
    )
    assert prod.is_production is True
    assert prod.chroma_dir == (tmp_path / "var" / "data" / "chroma").resolve()
    assert "*" not in prod.cors_origins
    assert "http://localhost:3000" not in prod.cors_origins
    assert "https://portfolio-ai.vercel.app" in prod.cors_origins
    assert "https://custom.akshat.dev" in prod.cors_origins
    assert prod.cors_origin_regex is not None
