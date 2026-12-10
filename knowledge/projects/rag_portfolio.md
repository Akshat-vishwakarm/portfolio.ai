# RAG Portfolio AI (Akshat AI / Portfolio.AI) — Grounded Personal Portfolio Assistant

**Also known as:** Akshat AI, Portfolio.AI
**Role:** Solo Creator & Full-Stack AI Engineer
**GitHub Repository:** https://github.com/Akshat-vishwakarm/portfolio.ai

## 1. Project Overview & Problem Being Solved

Static portfolio websites force recruiters and engineers to skim fixed bullet lists instead of asking direct questions about technical decisions, trade-offs, ML metrics, or project depth. Standard ungrounded LLM chatbots risk hallucinating fake internships, inflated metrics, or non-existent skills.

**RAG Portfolio AI (Portfolio.AI)** solves this by turning my structured Markdown portfolio knowledge base into an interactive, first-person AI twin backed by local vector embeddings, persistent **ChromaDB** retrieval, hybrid lexical/semantic search, query-intent routing, and grounded **Google Gemini API** generation with transparent source citations.

## 2. Core Implemented Architecture

### End-to-End RAG Pipeline (`backend/`)

1. **Recursive Markdown Ingestion (`backend/ingest.py`):**
   - Recursively discovers `.md`/`.MD` files across nested folders (`personal/`, `skills/`, `projects/`, `experience/`, `achievements/`, `faq/`).
   - Performs heading-aware Markdown chunking (preserving fenced code blocks and Markdown tables) with configurable token targets and overlap.
   - Enriches every chunk with structured metadata (`filename`, `project`, `category`, `source`, `heading`, `chunk_index`, `document_version`, `file_hash`).
2. **Gemini Embeddings & ChromaDB (`chroma_db/`):**
   - Generates **768-dimensional** L2-normalized semantic embeddings via Google Gemini Embeddings (**`gemini-embedding-001`** with `RETRIEVAL_DOCUMENT` and `RETRIEVAL_QUERY` task types) using the `google-genai` SDK — avoiding heavy local PyTorch/CUDA weights to stay comfortably within Render Free's 512 MB RAM limit.
   - Stores vectors in **ChromaDB** (`hnsw:space: cosine`) with embedding model & dimensionality tracked in collection metadata so incompatible vector spaces never mix.
   - Supports **SHA-256 incremental synchronization**: detects added, edited, and deleted files, purges stale chunks cleanly before re-indexing, and skips unchanged documents on startup.
3. **Query Understanding & Hybrid Retrieval (`backend/retriever.py`):**
   - Analyzes user intent before vector lookup (`project_specific`, `all_projects`, `skills`, `experience`, `education`, `contact`, `general`), expanding known aliases (e.g., `FitTrack AI` <-> `Radioactive`) and propagating active conversation topics for follow-up questions (`it`, `its limitations`, `those models`).
   - Applies ChromaDB **metadata filtering** (`where={"project": ...}`) when a query clearly targets a specific project to eliminate cross-project contamination, while using calibrated unfiltered hybrid retrieval for cross-cutting questions (like *"Which project uses ChromaDB?"*).
   - Combines **dense cosine similarity** + **BM25 lexical scoring** with score calibration, margin pruning, and token-budget packing.
4. **Grounded Generation & API (`backend/generator.py`, `backend/main.py`):**
   - Streams and generates first-person responses via the official **`google-genai`** SDK with configurable free-tier Gemini models (`GEMINI_MODEL`), retry handling, and quota/rate-limit error mapping (`HTTP 429` + `Retry-After`).
   - Exposes REST & SSE endpoints: `GET /`, `GET /health`, `GET /stats`, `POST /chat`, `POST /chat/stream`, and `POST /ingest`.
   - Enforces Pydantic validation, bounded conversation history, 64 KB payload limit, per-IP sliding-window rate limiting, and API key redaction.

### Frontend Experience (`frontend/`)

- Built with **Next.js 16, React 19, TypeScript, Tailwind CSS v4, Framer Motion**, and **React Markdown (`remark-gfm`)**.
- **Cinematic Landing Page (`/`):** Loading transition -> plays `vid1.mp4` once -> seamlessly loops `vid2.mp4` full-screen with left-aligned actions (`Start`, `About Project` modal, `GitHub`).
- **Interactive Chat Interface (`/chat`):** Features a randomized monochrome manga mascot (`19` discovered assets changing per prompt without consecutive repeats), progressive SSE token streaming, quick suggested prompts, Complete Profile Summary button, copy/retry controls, and expandable source attribution chips showing document filenames and categories.

## 3. Technology Stack

- **AI & RAG:** Python, Google Gemini Embeddings (`gemini-embedding-001`), **ChromaDB**, hybrid cosine + BM25 retrieval, Google Gemini API (`google-genai`)
- **Backend:** FastAPI, Pydantic v2, Uvicorn, pytest test suite
- **Frontend:** Next.js 16, React 19, TypeScript, Tailwind CSS v4, Framer Motion

## 4. Technical Challenges & Engineering Decisions

- Fitting cleanly inside Render Free's 512 MB RAM budget by replacing heavy local PyTorch/`sentence-transformers` model weights with batched `gemini-embedding-001` API calls and preventing ChromaDB from initializing its default ONNX model.
- Avoiding cross-project retrieval contamination (e.g., leaking SupplyGuard/GeneGuard/career-goal learning lists into unrelated project or skill questions).
- Tracking modified and deleted Markdown files incrementally via SHA-256 content hashes without rebuilding unchanged vectors on every restart.
- Resolving multi-turn follow-up pronouns (`"it"`, `"those models"`, `"its limitations"`) while resetting context cleanly when the visitor switches topics.

## 5. Limitations & Planned Improvements

- **API Quota & Scope Constraints:** Answer generation relies on free-tier Google Gemini API quotas (`HTTP 429` when exhausted), and factual knowledge depends strictly on the completeness of the local Markdown knowledge directory.
- **Standalone Chatbot Scope:** Conversation history currently persists in browser `localStorage` without user accounts or server-side session storage.
