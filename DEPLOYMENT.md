# Deploying Portfolio.AI on Render Free (Backend) + Vercel (Frontend)

Portfolio.AI runs as two cleanly separated services connected over HTTPS, engineered to run inside **Render Free's 512 MB RAM budget** (using Google Gemini Embeddings `gemini-embedding-001` instead of local PyTorch/`sentence-transformers` weights):

```text
Visitor Browser
   │
   ▼
Vercel Frontend (Next.js App Router, /, /chat, Mascots, Landing Videos)
   │  HTTPS (NEXT_PUBLIC_API_BASE_URL)
   ▼
Render Free Web Service (FastAPI + ChromaDB @ /tmp/chroma_db)
   │  Google Gemini Embeddings (gemini-embedding-001) + Gemini LLM API (GEMINI_API_KEY on Render)
   ▼
Google Gemini API
```

> **Note on Render Free Cold Starts & Ephemeral Storage:**
> - **Render Free Plan (`plan: free`):** Render Free containers have **512 MB RAM** and use ephemeral local storage (`/tmp/chroma_db`). Because all local PyTorch, `transformers`, and `sentence-transformers` dependencies have been replaced by lightweight Google Gemini Embedding API calls, backend RAM stays well below 512 MB.
> - **Automatic Re-Indexing After Idle Sleep / Restart:** Whenever Render Free restarts and `/tmp/chroma_db` is empty, `BOOTSTRAP_KB_ON_STARTUP=true` safely re-indexes the 16 Markdown files from `knowledge/` into ChromaDB automatically (requiring zero paid persistent disk).
> - **Latency / Cold Starts:** After 15 minutes of inactivity, Render Free spins down the web service; the next request wakes it up (~15–40 seconds including ChromaDB re-indexing if ephemeral storage reset). The frontend shows clear waking-up states and generous timeouts without crashing.

---

## Step 1: Push Changes to GitHub

Verify `.env` and `frontend/.env.local` are excluded, then push to `https://github.com/Akshat-vishwakarm/portfolio.ai`:

```powershell
git add -A
git status
git commit -m "fix: replace local embeddings with Gemini embeddings for Render Free"
git push origin main
```

---

## Step 2: Create & Configure the Backend Service on Render Free

1. Log in to **Render** -> **New +** -> **Blueprint** (to use [`render.yaml`](render.yaml)) or **Web Service** linked to `Akshat-vishwakarm/portfolio.ai`.
2. If configuring manually without Blueprint:
   - **Instance Type:** `Free` (`plan: free`)
   - **Runtime:** Python 3 (`PYTHON_VERSION=3.12.8`)
   - **Build Command:**
     ```bash
     pip install --upgrade pip && pip install -r requirements.txt
     ```
   - **Start Command:**
     ```bash
     uvicorn backend.main:app --host 0.0.0.0 --port $PORT
     ```
   - **Health Check Path:** `/health`
3. **Set Environment Variables on Render:**
   - `ENVIRONMENT=production`
   - `GEMINI_API_KEY=<your Google AI Studio key>`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
   - `GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite`
   - `GEMINI_TIMEOUT_MS=35000`
   - `GEMINI_MAX_RETRIES=3`
   - `EMBEDDING_MODEL=gemini-embedding-001`
   - `EMBEDDING_DIMENSIONALITY=768`
   - `EMBEDDING_BATCH_SIZE=32`
   - `CHROMA_PERSIST_DIRECTORY=/tmp/chroma_db`
   - `CHROMA_COLLECTION_NAME=akshat_portfolio`
   - `BOOTSTRAP_KB_ON_STARTUP=true`
   - `AUTO_SYNC_ON_QUERY=false`
   - `ENABLE_DEBUG_MODE=false`
   - `TOP_K_RESULTS=5`
   - `MIN_RELEVANCE_SCORE=0.28`
   - `MAX_CONTEXT_TOKENS=2800`
   - `FRONTEND_URL=https://YOUR-VERCEL-DOMAIN.vercel.app`
   - `ALLOWED_ORIGINS=https://YOUR-VERCEL-DOMAIN.vercel.app`
   - Optional preview domains regex: `ALLOWED_ORIGIN_REGEX=^https://YOUR-PROJECT-[a-z0-9-]+\.vercel\.app$`

---

## Step 3: Import & Deploy Frontend on Vercel

1. Log in to **Vercel** -> **Add New Project** -> Import `Akshat-vishwakarm/portfolio.ai`.
2. **Root Directory:** `frontend`
3. **Framework Preset:** `Next.js` (reads `frontend/vercel.json`)
4. **Environment Variable:**
   - `NEXT_PUBLIC_API_BASE_URL=https://YOUR-RENDER-SERVICE.onrender.com` *(never add `GEMINI_API_KEY` on Vercel)*.
5. Deploy.

---

## Step 4: Wire Production CORS & Verify End-to-End

1. Copy your live Vercel URL (e.g., `https://portfolio-ai.vercel.app`) into Render's `FRONTEND_URL` and `ALLOWED_ORIGINS` variables and redeploy Render.
2. Verify production endpoints:

```bash
curl -i https://YOUR-RENDER-SERVICE.onrender.com/health
curl -i https://YOUR-RENDER-SERVICE.onrender.com/api/ready
curl -X POST https://YOUR-RENDER-SERVICE.onrender.com/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain SupplyGuard three prediction models"}'
```
