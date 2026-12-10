# Deploying Portfolio.AI on Render (Backend) + Vercel (Frontend)

Portfolio.AI runs as two cleanly separated services connected over HTTPS:

```text
Visitor Browser
   │
   ▼
Vercel Frontend (Next.js App Router, /, /chat, Mascots, Landing Videos)
   │  HTTPS (NEXT_PUBLIC_API_BASE_URL)
   ▼
Render Web Service (FastAPI + ChromaDB @ /var/data/chroma + SentenceTransformers)
   │  Gemini API (GEMINI_API_KEY kept strictly on Render)
   ▼
Google Gemini API
```

> **Note on Render Cold Starts & Persistence:**
> - **Persistent Disk:** Storing ChromaDB reliably across restarts and redeployments requires a Render persistent disk mounted at `/var/data` (`render.yaml` sets `plan: starter` and mounts `/var/data` with `CHROMA_PERSIST_DIRECTORY=/var/data/chroma`). On Render's ephemeral free instance filesystem, container restarts wipe local disk files and force re-ingestion.
> - **Latency / Cold Starts:** When a Render instance scales down or restarts, the first request may experience cold-start delay (20–50 seconds while the container boots and loads `all-MiniLM-L6-v2`). The frontend includes generous request timeouts, non-crashing waking-up UI banners, and one-click retry/reconnect controls.

---

## Step 1: Push Changes to GitHub

Commit and push all repository updates (`render.yaml`, `frontend/vercel.json`, updated `backend/`, `frontend/`, `knowledge/`, `tests/`, `.env.example`, `frontend/.env.example`) to `https://github.com/Akshat-vishwakarm/portfolio.ai`:

```powershell
git add -A
git status   # Confirm .env and frontend/.env.local are NOT listed
git commit -m "chore: configure Vercel + Render production architecture"
git push origin main
```

---

## Step 2: Create & Configure the Backend Service on Render

1. Log in to **Render** -> **New +** -> **Blueprint** (to use [`render.yaml`](render.yaml)) or **Web Service** linked to `Akshat-vishwakarm/portfolio.ai`.
2. If configuring manually without Blueprint:
   - **Runtime:** Python 3 (`PYTHON_VERSION=3.12.8`)
   - **Build Command:**
     ```bash
     pip install --upgrade pip && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt && python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
     ```
   - **Start Command:**
     ```bash
     uvicorn backend.main:app --host 0.0.0.0 --port $PORT
     ```
   - **Health Check Path:** `/health`
3. **Add Persistent Disk:**
   - **Name:** `chroma-data`
   - **Mount Path:** `/var/data`
   - **Size:** `1 GB`
4. **Set Environment Variables on Render:**
   - `ENVIRONMENT=production`
   - `GEMINI_API_KEY=<your Google AI Studio key>`
   - `GEMINI_MODEL=gemini-3.5-flash-lite`
   - `GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite`
   - `GEMINI_TIMEOUT_MS=35000`
   - `GEMINI_MAX_RETRIES=3`
   - `CHROMA_PERSIST_DIRECTORY=/var/data/chroma`
   - `CHROMA_COLLECTION_NAME=akshat_portfolio`
   - `BOOTSTRAP_KB_ON_STARTUP=true`
   - `AUTO_SYNC_ON_QUERY=false`
   - `ENABLE_DEBUG_MODE=false`
   - `FRONTEND_URL=https://YOUR-VERCEL-DOMAIN.vercel.app` (temporarily leave blank until Vercel domain exists, then update and redeploy)
   - `ALLOWED_ORIGINS=https://YOUR-VERCEL-DOMAIN.vercel.app`
   - Optional preview domains regex (only if desired): `ALLOWED_ORIGIN_REGEX=^https://YOUR-PROJECT-[a-z0-9-]+\.vercel\.app$`

---

## Step 3: Initial ChromaDB Ingestion & Updates on Render

- On first startup against an empty `/var/data/chroma`, `BOOTSTRAP_KB_ON_STARTUP=true` automatically ingests all 16 files under `knowledge/` once cleanly.
- On subsequent Render restarts/redeploys, existing `/var/data/chroma` chunks, document IDs, and metadata are **preserved intact** (not deleted or duplicated).
- Whenever you add/edit Markdown files in `knowledge/` and redeploy, trigger an incremental sync or clean rebuild from the Render Shell or authenticated admin workflow:

```bash
# Inside Render Shell (incremental diff: adds/updates/deletes only changed docs)
python -m backend.ingest --stats

# Or clean rebuild
python -m backend.ingest --rebuild --stats
```

---

## Step 4: Import & Deploy Frontend on Vercel

1. Log in to **Vercel** -> **Add New Project** -> Import `Akshat-vishwakarm/portfolio.ai`.
2. **Critical Setting — Root Directory:** Set **Root Directory** to `frontend`.
3. **Framework Preset:** `Next.js` (auto-detected from `frontend/vercel.json`).
4. **Environment Variables (Vercel Project Settings -> Environment Variables):**
   - `NEXT_PUBLIC_API_BASE_URL=https://YOUR-RENDER-SERVICE.onrender.com` *(no trailing slash; never expose `GEMINI_API_KEY` here)*.
5. Click **Deploy**. Notice all 19 mascots (`frontend/public/mascot/`) and both landing videos (`frontend/public/video/vid1.mp4`, `vid2.mp4`) are served directly by Vercel with long-lived cache headers.

---

## Step 5: Wire Production CORS & Verify End-to-End

1. Copy your deployed Vercel URL (e.g., `https://portfolio-ai.vercel.app`).
2. Update Render environment variables:
   - `FRONTEND_URL=https://portfolio-ai.vercel.app`
   - `ALLOWED_ORIGINS=https://portfolio-ai.vercel.app`
3. Trigger a quick Render deploy / restart so `CORSMiddleware` loads the exact origin.
4. Run live verification commands against your production URLs:

```bash
# Backend health & dependency readiness
curl -i https://YOUR-RENDER-SERVICE.onrender.com/health
curl -i https://YOUR-RENDER-SERVICE.onrender.com/api/ready

# Verify strict CORS preflight accepts ONLY your Vercel origin
curl -i -X OPTIONS https://YOUR-RENDER-SERVICE.onrender.com/api/chat \
  -H "Origin: https://YOUR-VERCEL-DOMAIN.vercel.app" \
  -H "Access-Control-Request-Method: POST"

# End-to-end grounded RAG check
curl -X POST https://YOUR-RENDER-SERVICE.onrender.com/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"Explain SupplyGuard three prediction models"}'
```

5. Open `https://YOUR-VERCEL-DOMAIN.vercel.app` in desktop and mobile viewports:
   - Verify loading screen -> `vid1.mp4` once -> `vid2.mp4` loop.
   - Open **About Project** and **GitHub** links.
   - Click **Start** -> ask flagship questions, test follow-ups (`"What about its limitations?"`), test suggested prompts & **Complete Profile Summary**, and verify sources appear cleanly.
