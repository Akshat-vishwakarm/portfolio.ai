# Radioactive (FitTrack AI) — AI-Powered Personal Fitness OS

**Also known as:** FitTrack AI
**Role:** Independent Project Developer
**GitHub Repository:** https://github.com/Akshat-vishwakarm/Radioactive_ai_fitness_tracker
**Live Demo:** https://fit-track-ai-lilac.vercel.app/

## 1. Project Overview & Problem Being Solved

Fitness information is usually fragmented across separate apps for gym logs, calorie counters, habit trackers, hydration, body measurements, and journaling. Moreover, traditional trackers trap personal fitness data inside a closed UI rather than making it accessible to external AI assistants.

**Radioactive** (formerly named **FitTrack AI**) solves both problems by unifying tracking into one **Personal Fitness OS** while exposing authenticated **REST API v1** endpoints, a **Personal API Token** system, and a **41-tool ChatGPT MCP (Model Context Protocol) Server** so assistants like ChatGPT, Claude, and automation agents can read and update fitness data securely.

## 2. Core Implemented Features

### A. Centralized Fitness Dashboard

- Displays daily habit completion, weekly workout split, calorie & macronutrient budget, latest body weight, target countdown, and daily routine/schedule.

### B. Habit Tracker

- 7-day habit tracking matrix, monthly navigation, weekly filters, consistency density charts, and streak/completion tracking.

### C. Gym & Progressive Overload Tracking

- Monday-to-Sunday weekly split, muscle-group planning, exercise management, set/rep logging, weight tracking (`kg` or `lbs`), and training volume monitoring.

### D. Nutrition & Macro Intelligence

- Daily calorie budget, protein/carbs/fat tracking, **Gemini API AI-assisted meal estimation**, manual nutrition edits, meal history, and CSV export.

### E. Calendar, Daily Journal & Body Progress

- Interactive monthly calendar with workout/habit status and date-specific journal entries.
- Weight trajectory charts, **30-day moving averages**, body measurements (waist, chest, arm), body fat percentage tracking, and fitness goal progress.

### F. Multi-Device Local-First & Cloud Sync

- **Local-First Persistence:** **Dexie.js** (IndexedDB) provides offline local storage and instant UI responsiveness.
- **Cloud Synchronization:** **Firebase Authentication** (with Google OAuth and Guest Sandbox) + **Firebase Firestore** using real-time `onSnapshot` listeners reconcile updates automatically when connectivity returns.

## 3. Personal API Token System & REST API v1

Each registered user can generate a personal Bearer API token to connect external apps and AI agents safely:

- **Token Security Architecture:**
  - Cryptographically generated **256-bit entropy** tokens prefixed with `ft_live_`.
  - Stored strictly as **SHA-256 hashes** in the database (never plaintext); the full token is shown **only once** at creation time.
  - Supports revocation, regeneration, configurable expiration, and server-side Firebase UID derivation from the verified token.
  - Protected by **sliding-window rate limiting** returning **HTTP 429** on excess traffic.
- **Implemented REST API v1 Endpoints (Bearer Auth):**
  - `GET /api/v1/me` — Authenticated account details
  - `GET /api/v1/dashboard` — Complete fitness dashboard summary
  - `GET /api/v1/water/today` & `GET /api/v1/water/history` — Daily & historical hydration
  - `GET /api/v1/nutrition/today` & `GET /api/v1/nutrition/history` — Daily nutrition & meal history
  - `GET /api/v1/workouts` — Workout sessions
  - `GET /api/v1/habits` — Habits and streaks
  - `GET /api/v1/weight` — Weight and measurements
  - `GET /api/v1/goals` — Fitness goals and progress

## 4. ChatGPT MCP Server Integration

Radioactive includes an **Express 5 MCP server** that exposes personal fitness data and supported write actions as structured MCP tools:

- **Transport & Discovery:** Server-Sent Events at `/sse`, **OpenAPI 3.0** schema at `/openapi.json`, protected via **Bearer token authentication** (`ft_live_...` -> verified UID).
- **Scale:** **41 registered MCP tools** spanning read queries and write actions.
- **Query Tool Examples:** `get_dashboard_summary`, `get_todays_workout`, `get_daily_nutrition_totals`, `get_habit_streaks`, `get_weight_history`.
- **Action Tool Examples:** `mark_task_complete`, `log_food_entry`, `record_workout`, `log_weight_entry`.
- **Execution Flow:** AI Client (ChatGPT / Claude / Agent) -> Bearer Token Auth & UID Verification -> MCP Tool Execution over `/sse` -> Firestore / Fitness State Update -> Structured Response.

## 5. Technology Stack & Testing

- **Frontend:** React 19, TypeScript, Tailwind CSS v4, Vite, Material Symbols, Canvas Confetti
- **Backend:** Node.js, Express 5, REST APIs, Zod validation, CORS, `dotenv`
- **Database & Offline Storage:** Firebase Firestore, Dexie.js, IndexedDB
- **Authentication:** Firebase Authentication, Google OAuth, Guest Sandbox
- **AI & Protocol Integration:** Gemini API (meal estimation), Model Context Protocol (MCP), OpenAPI 3.0
- **Automated Test Coverage:** **110 documented automated integration tests** written with custom zero-dependency test runners (**57** Personal API security & endpoint tests + **53** MCP server & agent integration tests).

## 6. Technical Challenges & Engineering Decisions

- Reconciling local-first IndexedDB state (`Dexie.js`) with multi-device cloud sync (`Firestore onSnapshot`) cleanly.
- Designing zero-plaintext token security (`ft_live_` + SHA-256) with single-reveal UX, expiration, revocation, and HTTP 429 rate limiting.
- Safely exposing both read analytics and mutating fitness actions over MCP without bypassing user identity checks.

## 7. Planned Future Vision & Limitations

- **Planned Enhancements (Not Yet Implemented):** Wearable-device integrations, deeper recovery/activity analytics, and expanded fitness automation capabilities.
- **Scope Limitations:** Radioactive is strictly a personal fitness tracking platform, not a medical diagnosis tool; cloud API and MCP availability depend on deployed backend hosting configuration.
