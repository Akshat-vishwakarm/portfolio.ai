# Akshat AI — RAG-Powered Personal Portfolio Chatbot

**Akshat AI** is a full-stack Retrieval-Augmented Generation (RAG) portfolio assistant built for **Akshat Vishwakarma**. It allows recruiters, hiring managers, engineers, and visitors to ask natural-language questions about Akshat's background, education, programming skills, AI/ML & full-stack projects, experience, hackathons, and career goals—grounded strictly in his Markdown knowledge base.

---

## 1. Architecture Overview

```text
Visitor (Next.js UI @ :3000)
   │
   ▼  POST /chat/stream  (or POST /chat)
FastAPI Backend (@ :8000)
   ├── Input validation, size guard (64 KB), sliding-window rate limiter
   ├── Semantic Retriever ──► SentenceTransformer (all-MiniLM-L6-v2)
   │                            └── Cosine search in ChromaDB (chroma_db/)
   │                            └── Follow-up pronoun/history query expansion
   │                            └── Relevance threshold filtering (MIN_RELEVANCE_SCORE)
   ├── Grounded System Prompt (factual rules + prompt-injection isolation)
   └── Google Gemini API (google-genai SDK, free-tier configurable model)
```

---

## 2. Technology Stack

- **Frontend:** Next.js 16, React 19, TypeScript, Tailwind CSS v4, Lucide React, Framer Motion, React Markdown (`remark-gfm`)
- **Backend:** Python 3.14, FastAPI, Pydantic v2, Uvicorn
- **Vector Store & Embeddings:** ChromaDB (local persistent storage) + Sentence Transformers (`all-MiniLM-L6-v2`)
- **LLM Generation:** Google Gemini API via the official `google-genai` Python SDK

---

## 3. Folder Structure

```text
damn/
├── knowledge/                  # Preserved Markdown knowledge source files
│   ├── EXPERIENCE/
│   │   └── EXPERIENCE.MD
│   ├── personal/
│   │   ├── about.md
│   │   ├── career_goals.md
│   │   └── education.md
│   ├── projects/
│   │   ├── GENE_GUARD.MD
│   │   ├── RADIOACTIVE.MD
│   │   └── SUPPLY_GUARD.md
│   └── skills/
│       └── programming.md
├── backend/
│   ├── __init__.py
│   ├── config.py               # Pydantic settings & .env loader
│   ├── schemas.py              # Request/response models & validation
│   ├── utils.py                # Hashing, token estimation, sanitization
│   ├── prompts.py              # Akshat AI system prompt & context formatter
│   ├── ingest.py               # Recursive Markdown chunking & incremental ChromaDB sync
│   ├── retriever.py            # Cosine similarity retrieval & follow-up resolution
│   ├── generator.py            # Google Gemini API client, streaming & error handling
│   └── main.py                 # FastAPI REST & SSE server
├── frontend/
│   ├── app/
│   │   ├── api/health/route.ts
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── components/
│   │   ├── ChatInput.tsx
│   │   ├── ChatInterface.tsx
│   │   ├── LoadingIndicator.tsx
│   │   ├── MessageBubble.tsx
│   │   ├── Sidebar.tsx
│   │   ├── SourceReferences.tsx
│   │   └── WelcomeScreen.tsx
│   ├── hooks/
│   │   └── useChatWorkspace.ts
│   ├── lib/
│   │   ├── api.ts
│   │   └── constants.ts
│   ├── types/
│   │   └── chat.ts
│   └── .env.local
├── chroma_db/                  # Local persistent ChromaDB vector storage (gitignored)
├── tests/                      # Pytest unit & integration test suite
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
| `GET` | `/stats` | Indexed document list, categories, and model settings |
| `POST` | `/chat` | Standard JSON RAG response (`answer`, `sources`, `retrieval_info`) |
| `POST` | `/chat/stream` | Server-Sent Events (SSE) streamed RAG response |
| `POST` | `/ingest` | Trigger incremental sync or `{ "rebuild": true }` |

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
- **First startup delay:** `all-MiniLM-L6-v2` (~90 MB) downloads into `%USERPROFILE%\.cache\huggingface` on the first run and then runs locally offline.
- **Knowledge edits not appearing:** Click **Knowledge Base -> Sync Changes** in the UI sidebar or run `.\.venv\Scripts\python.exe -m backend.ingest`.

---

## 12. Future Improvements

- Hybrid lexical (BM25) + vector retrieval reranking for exact keyword matches.
- Interactive project architecture diagrams rendered alongside project answers.
- Optional feedback thumbs-up/down telemetry for portfolio analytics.
