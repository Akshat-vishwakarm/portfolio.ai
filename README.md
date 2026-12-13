# Akshat AI — RAG-Powered Personal Portfolio Chatbot https://portfolio-ai-bice-sigma.vercel.app/

**Akshat AI** is a full-stack Retrieval-Augmented Generation (RAG) portfolio assistant built for **Akshat Vishwakarma**. It allows recruiters, hiring managers, engineers, and visitors to ask natural-language questions about Akshat's background, education, programming skills, AI/ML & full-stack projects, experience, hackathons, and career goals—grounded strictly in his Markdown knowledge base.

---

## 1. Architecture Overview

```text
Visitor (Next.js UI @ :3000 — Landing / -> Chat /chat)
   │
   ▼  POST /chat/stream  (or POST /chat)
FastAPI Backend (@ :8000)
   ├── Input validation, size guard (64 KB), sliding-window rate limiter
   ├── Query Analyzer & Intent Router
   │    ├── Entity/Project Detection (Radioactive, GeneGuard, SupplyGuard, RAG Portfolio AI)
   │    ├── Follow-Up Context Resolution ("it", "those models", "its limitations")
   │    └── Topic-Switch Guard & Alias Expansion
   ├── Scoped Hybrid Retriever ──► Google Gemini Embeddings (gemini-embedding-001, 768D)
   │                            └── Metadata-filtered ChromaDB cosine search (chroma_db/)
   │                            └── BM25 lexical scoring + heading weighting + score-gap pruning
   ├── First-Person Digital-Twin System Prompt (factual rules + anti-hallucination)
   └── Google Gemini API (google-genai SDK, bounded memory, centralized generation config)
```

---

## 2. Technology Stack

- **Frontend:** Next.js 16, React 19, TypeScript, Tailwind CSS v4, Lucide React, Framer Motion, React Markdown (`remark-gfm`)
- **Backend:** Python 3.12+ / 3.14, FastAPI, Pydantic v2, Uvicorn
- **Vector Store & Embeddings:** ChromaDB (local/ephemeral storage) + Google Gemini Embeddings (`gemini-embedding-001` via `google-genai`, zero PyTorch RAM overhead)
- **LLM Generation:** Google Gemini API via the official `google-genai` Python SDK

---

## 3. Folder Structure

```text
damn/
├── knowledge/                  # Structured 16-file Markdown knowledge base
│   ├── personal/
│   │   ├── about.md
│   │   ├── career_goals.md
│   │   └── education.md
│   ├── skills/
│   │   ├── ai_ml.md
│   │   ├── backend.md
│   │   ├── frontend.md
│   │   └── programming.md
│   ├── projects/
│   │   ├── gene_guard.md
│   │   ├── radioactive.md
│   │   ├── rag_portfolio.md
│   │   └── supply_guard.md
│   ├── experience/
│   │   ├── experience.md
│   │   ├── hackathons.md
│   │   └── internships.md
│   ├── achievements/
│   │   └── achievements.md
│   └── faq/
│       └── recruiter_questions.md
├── backend/
│   ├── __init__.py
│   ├── config.py               # Pydantic settings & centralized chunking/LLM parameters
│   ├── errors.py               # Shared Gemini retry/backoff and error classification
│   ├── embeddings.py           # Batched Gemini embedding client & ChromaDB EmbeddingFunction
│   ├── schemas.py              # Request/response models, validation & source categories
│   ├── utils.py                # Hashing, token estimation, sanitization
│   ├── prompts.py              # First-person Akshat system prompt & context formatter
│   ├── ingest.py               # Heading/table-aware chunking, metadata & incremental ChromaDB sync
│   ├── retriever.py            # Query intent routing, metadata filtering & hybrid cosine+BM25 search
│   ├── generator.py            # Google Gemini API client, bounded memory & streaming
│   └── main.py                 # FastAPI REST & SSE server
├── frontend/
│   ├── app/
│   │   ├── api/health/route.ts
│   │   ├── api/mascots/route.ts
│   │   ├── chat/page.tsx
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   ├── AboutProjectModal.tsx
│   │   ├── ChatInput.tsx
│   │   ├── ChatInterface.tsx
│   │   ├── LandingPage.tsx
│   │   ├── LoadingIndicator.tsx
│   │   ├── MascotDisplay.tsx
│   │   ├── MessageBubble.tsx
│   │   └── SourceReferences.tsx
│   ├── hooks/
│   │   └── useChatWorkspace.ts
│   ├── lib/
│   │   ├── api.ts
│   │   ├── constants.ts
│   │   ├── mascotRandom.ts
│   │   └── mascots.ts
│   ├── types/
│   │   └── chat.ts
│   └── .env.local
├── chroma_db/                  # Local persistent ChromaDB vector storage (gitignored)
├── mascot/ & video/            # Portfolio mascot & landing video assets
├── tests/                      # 37 pytest unit, retrieval, and API integration tests
├── .env                        # Local secrets & configuration (gitignored)
├── .env.example                # Safe environment variable template
├── .gitignore
├── requirements.txt
├── start.bat                   # One-click Windows launcher
└── README.md
```

---

## 4. Installation & Environment Setup (Windows)

### Backend Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Frontend Setup

```powershell
cd frontend
npm install
cd ..
```

---

## 5. Gemini API Configuration

1. Create a free API key at [Google AI Studio](https://aistudio.google.com/).
2. Open the root `.env` file (or copy `.env.example` to `.env`):

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Available free-tier Gemini models you can configure in `GEMINI_MODEL` include `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.1-flash-lite`, and `gemini-4-hydrogen`.

Frontend `frontend/.env.local`:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## 6. Knowledge Ingestion & Synchronization

Markdown files inside `knowledge/` (including nested subfolders and uppercase `.MD` extensions) are discovered recursively.

- **Automatic sync:** FastAPI syncs changes on startup and checks file timestamps before queries (`AUTO_SYNC_ON_QUERY=true`), automatically indexing newly added or edited `.md` files and removing chunks for deleted files without restarting.
- **UI sync:** Click **Knowledge Base → Sync Changes** (or **Full Rebuild**) in the sidebar.
- **CLI re-indexing:** Run directly from PowerShell whenever you add, modify, or reorganize Markdown files:

```powershell
# Incremental sync (adds new files, updates edited files, removes deleted files)
.\.venv\Scripts\python.exe -m backend.ingest --stats

# Full clean rebuild from scratch (drops and recreates chroma_db/ collection)
.\.venv\Scripts\python.exe -m backend.ingest --rebuild --stats

# Inspect retrieval debug telemetry for a single query
.\.venv\Scripts\python.exe -m backend.retriever --query "Tell me about your freelance experience."
```

---

## 6.5 Retrieval Debug Mode

Set `ENABLE_DEBUG_MODE=true` in `.env` during local development to inspect `user_query`, `rewritten_query`, `retrieved_documents`, `retrieved_headings`, `similarity_scores` (`vector_score`, `lexical_score`, `combined_score`), `chunks_retrieved`, `final_context`, `no_relevant_information`, and `context_truncated` in `POST /chat` responses and server logs. Leave `ENABLE_DEBUG_MODE=false` in production so debug data is never exposed to visitors.

---

## 7. Running the Application

### Option A: One-Click Windows Launcher

```powershell
.\start.bat
```

### Option B: Run Backend and Frontend Separately

Terminal 1 (FastAPI Backend):

```powershell
.\.venv\Scripts\activate.bat
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 (Next.js Frontend):

```powershell
cd frontend
npm run dev -- --port 3000
```

Open **[http://localhost:3000](http://localhost:3000)** in your browser. Interactive API docs are available at **[http://localhost:8000/docs](http://localhost:8000/docs)**.

---

## 8. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Service metadata and available routes |
| `GET` | `/health` | Vector DB readiness, chunk count, and Gemini key status |
| `GET` | `/api/ready` | Production dependency readiness probe (`200` ready / `503` degraded) |
| `GET` | `/stats` | Indexed document list, categories, and model settings |
| `POST` | `/chat` | Standard JSON RAG response (`answer`, `sources`, `retrieval_info`) |
| `POST` | `/api/chat` | Session-aware JSON chat (`message`, `conversation_id`, `sources`) |
| `POST` | `/chat/stream` | Server-Sent Events (SSE) streamed RAG response |
| `POST` | `/api/summary` | Grounded conversation summary (`conversation_id` or inline `history`) |
| `POST` | `/ingest` | Trigger incremental sync or `{ "rebuild": true }` |

---

## 8.5 Production Deployment (Vercel + Render)

Portfolio.AI is pre-configured for **Vercel** (Next.js frontend via [`frontend/vercel.json`](frontend/vercel.json)) and **Render** (FastAPI + ChromaDB persistent disk `/var/data/chroma` via [`render.yaml`](render.yaml)). See **[DEPLOYMENT.md](DEPLOYMENT.md)** for the full step-by-step cloud deployment and verification guide.

---

## 9. Testing

Run the full backend unit and real-knowledge integration suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run frontend production build & TypeScript checks:

```powershell
cd frontend
npx tsc --noEmit
npm run build
```

---

## 10. Security Notes

- `GEMINI_API_KEY` is read strictly on the Python backend from root `.env` and never sent to the browser or exposed in `NEXT_PUBLIC_*` variables.
- `.env`, `.env.local`, `.venv/`, `chroma_db/`, and `node_modules/` are excluded in `.gitignore`.
- Retrieved Markdown context is isolated inside `<retrieved_context>` data tags to guard against prompt injection.
- Input validation enforces message length limits (2,000 chars), bounded conversation history, 64 KB max HTTP body size, and per-IP sliding-window rate limiting.
- Error messages redact key-like substrings and omit internal host paths.

---

## 11. Troubleshooting

- **`Gemini API key not configured yet` (HTTP 503):** Add your Google AI Studio key to `GEMINI_API_KEY` in `.env` and restart the FastAPI backend.
- **Free-tier quota / rate limit (HTTP 429):** Wait for the suggested retry window shown in the UI (`Retry-After`) or switch `GEMINI_MODEL` to `gemini-3.5-flash-lite` in `.env`.
- **Embedding model migration / dimension change:** Changing `EMBEDDING_MODEL` or `EMBEDDING_DIMENSIONALITY` triggers automatic re-indexing in `KnowledgeIndexer.sync()`, or run `.\.venv\Scripts\python.exe -m backend.ingest --rebuild --stats`.
- **Knowledge edits not appearing:** Run `.\.venv\Scripts\python.exe -m backend.ingest` or call `POST /ingest`.

---

## 12. Implemented RAG Features

- **Query Intent Routing & Metadata Filtering:** Automatically identifies single-project questions (`GeneGuard`, `Radioactive`, `SupplyGuard`, `RAG Portfolio AI`), broad flagship overviews, skills, experience, education, or contact queries and scopes ChromaDB filters accordingly to prevent cross-project contamination.
- **Hybrid Cosine + BM25 Ranking & Margin Pruning:** Blends dense semantic similarity (`gemini-embedding-001` 768D L2-normalized vectors via `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types) and heading-weighted BM25 scores, pruning low-confidence unrelated matches and deduplicating near-identical chunks.
- **Conversation Memory & Follow-Up Resolution:** Propagates active project context across multi-turn follow-ups (`"Which models did you use?"`, `"What about its limitations?"`) while resetting cleanly on topic switches (`"Explain my education."`).
- **Source Transparency:** Surfaces source filenames and categories cleanly in the UI without exposing internal ChromaDB IDs.
