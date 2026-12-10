"""Stage 2 verification tests for configuration, dependencies, and knowledge layout."""

from pathlib import Path

from backend.config import BASE_DIR, Settings, get_settings


def test_core_dependencies_importable() -> None:
    """Verify all Stage 2 backend dependencies import cleanly in the .venv."""
    import chromadb  # noqa: F401
    import dotenv  # noqa: F401
    import fastapi  # noqa: F401
    from google import genai  # noqa: F401
    import pydantic  # noqa: F401
    import pydantic_settings  # noqa: F401
    import sentence_transformers  # noqa: F401
    import uvicorn  # noqa: F401


def test_knowledge_files_preserved() -> None:
    """Verify all 8 original Markdown files exist under knowledge/ untouched."""
    expected_relative_paths = {
        Path("EXPERIENCE/EXPERIENCE.MD"),
        Path("personal/about.md"),
        Path("personal/career_goals.md"),
        Path("personal/education.md"),
        Path("projects/GENE_GUARD.MD"),
        Path("projects/RADIOACTIVE.MD"),
        Path("projects/SUPPLY_GUARD.md"),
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
    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert 3 <= settings.top_k_results <= 8
    assert "http://localhost:3000" in settings.cors_origins
    assert "http://127.0.0.1:3000" in settings.cors_origins

    custom_cors = Settings(FRONTEND_ORIGIN="https://akshat.dev, http://localhost:3001")
    assert "https://akshat.dev" in custom_cors.cors_origins
    assert "http://localhost:3001" in custom_cors.cors_origins

    placeholder_settings = Settings(GEMINI_API_KEY="your_gemini_api_key_here")
    assert placeholder_settings.is_gemini_configured is False

    real_key_settings = Settings(GEMINI_API_KEY="AIzaSyTestExampleKey12345")
    assert real_key_settings.is_gemini_configured is True
