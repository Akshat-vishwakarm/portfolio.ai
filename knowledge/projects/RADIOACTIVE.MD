# Radioactive — AI-Powered Personal Fitness OS 💪

## 1. Project Overview

Radioactive is an intelligent personal fitness management platform designed to bring workout tracking, nutrition, habits, body measurements and fitness progress into one place.

The project originally focused on creating a centralized fitness dashboard. It evolved into a more comprehensive Fitness OS with cloud synchronization, a Personal API Token system, REST APIs and a Model Context Protocol (MCP) server.

The bigger idea is to make personal fitness data accessible not only through the application but also through external AI assistants such as ChatGPT, Claude and custom automation agents.

## 2. The Problem

Fitness information is usually spread across multiple applications and tracking tools.

Users may need separate platforms for:
- Workout tracking.
- Nutrition and calories.
- Daily habits.
- Body measurements.
- Fitness goals.
- Progress monitoring.

Radioactive brings these activities together while also providing APIs that allow external applications and AI agents to interact with the user's fitness data.

## 3. Core Features

### A. Centralized Fitness Dashboard

A unified dashboard that provides an overview of daily fitness activities.

Includes:
- Daily habit completion.
- Weekly workout split.
- Calorie and macronutrient budget.
- Latest body weight.
- Target countdown.
- Daily routine and schedule.

### B. Habit Tracker

A dedicated habit management system.

Features:
- Seven-day habit tracking matrix.
- Monthly navigation.
- Weekly filters.
- Consistency density charts.
- Streak and completion tracking.

### C. Gym and Progressive Overload Tracking

A workout tracking system designed to organize training routines and monitor performance.

Features:
- Weekly workout split from Monday to Sunday.
- Muscle-group planning.
- Exercise management.
- Set and repetition logging.
- Weight tracking in kg or lbs.
- Training volume monitoring.

### D. Nutrition and Macro Intelligence

A nutrition tracking module that helps users monitor their food intake.

Features:
- Daily calorie budget.
- Protein tracking.
- Carbohydrate tracking.
- Fat tracking.
- AI-assisted meal estimation using Gemini.
- Manual nutrition adjustments.
- Meal history.
- CSV export.

### E. Calendar and Daily Journal

A calendar-based fitness activity management system.

Features:
- Interactive monthly calendar.
- Daily workout and habit status.
- Date-specific journal entries.
- Personal fitness reflections.

### F. Body Progress and Fitness Goals

A visual progress monitoring system.

Features:
- Weight trajectory chart.
- 30-day moving averages.
- Body measurement tracking.
- Waist, chest and arm measurements.
- Body fat percentage tracking.
- Fitness goal progress.

### G. Multi-Device Cloud Synchronization

Radioactive supports real-time synchronization between devices.

Architecture:
- Firebase Authentication provides user identity.
- Firestore stores cloud fitness data.
- Real-time onSnapshot listeners propagate updates.
- Dexie.js provides local IndexedDB persistence.
- Offline caching supports local-first usage.
- Cloud synchronization reconciles changes when connectivity returns.

## 4. Personal API Token System

One of the project's most technically interesting features is its Personal API Token system.

Every registered user can generate a personal API token to connect fitness data to external applications and AI agents.

### Security Architecture

- Cryptographically generated tokens with 256-bit entropy.
- Tokens use the `ft_live_` prefix.
- SHA-256 hashes are stored instead of plaintext tokens.
- The complete token is revealed only once upon generation.
- Backend derives the Firebase UID from the verified token.
- Token revocation and regeneration.
- Configurable token expiration.
- Sliding-window rate limiting.
- HTTP 429 responses for rate-limited requests.

### REST API v1

The platform provides endpoints for accessing personal fitness information.

| Endpoint | Purpose |
|---|---|
| GET /api/v1/me | Authenticated account details |
| GET /api/v1/dashboard | Complete fitness dashboard summary |
| GET /api/v1/water/today | Daily hydration |
| GET /api/v1/water/history | Historical hydration |
| GET /api/v1/nutrition/today | Daily nutrition |
| GET /api/v1/nutrition/history | Meal history |
| GET /api/v1/workouts | Workout sessions |
| GET /api/v1/habits | Habits and streaks |
| GET /api/v1/weight | Weight and measurements |
| GET /api/v1/goals | Fitness goals and progress |

Authentication uses Bearer tokens.

## 5. ChatGPT MCP Server

Another major feature is the integration of a Model Context Protocol server.

The MCP server allows compatible AI clients to interact with fitness data through structured tools.

### Architecture

Personal Fitness Data
↓
REST API and MCP Server
↓
Authentication and User Identity
↓
Structured Fitness Tools
↓
AI Assistant
↓
Personalized Interaction

### MCP Capabilities

The documented implementation includes 41 registered tools.

Examples of query tools:
- `get_dashboard_summary`
- `get_todays_workout`
- `get_daily_nutrition_totals`
- `get_habit_streaks`
- `get_weight_history`

Examples of action tools:
- `mark_task_complete`
- `log_food_entry`
- `record_workout`
- `log_weight_entry`

These allow compatible AI clients to retrieve fitness information and perform supported actions through the MCP server.

### MCP Protocol and Integration

The repository documents:
- Server-Sent Events (SSE) endpoint.
- OpenAPI 3.0 specification.
- Bearer token authentication.
- Integration with ChatGPT and other compatible AI clients.

The documented local endpoints are:
- MCP SSE: `/sse`
- OpenAPI Specification: `/openapi.json`

## 6. Technology Stack

### Frontend
- React 19
- TypeScript
- Tailwind CSS v4
- Vite
- Material Symbols
- Canvas Confetti

### Backend
- Node.js
- Express 5
- REST APIs
- Zod
- CORS
- dotenv

### Database and Storage
- Firebase Firestore
- Dexie.js
- IndexedDB

### Authentication
- Firebase Authentication
- Google OAuth
- Guest Sandbox

### AI Integration
- Gemini API
- Model Context Protocol
- OpenAPI 3.0
- AI assistant integrations

### Testing
- Custom zero-dependency test runners.
- 57 Personal API security and endpoint tests.
- 53 MCP server and agent integration tests.
- 110 documented automated integration tests.

## 7. Architecture Highlights

Radioactive combines multiple software layers:

1. React frontend handles user interaction and visualization.
2. Dexie.js supports local-first persistence.
3. Firebase Firestore handles cloud data synchronization.
4. Express backend exposes REST APIs.
5. Personal API Tokens provide authenticated external access.
6. MCP server exposes fitness functionality to AI agents.

This architecture makes the platform more extensible than a standalone fitness tracking application.

## 8. My Work

I developed Radioactive as a personal fitness software platform with a focus on integrating application development, data management and AI connectivity.

My work includes:
- Building the fitness dashboard.
- Developing habit and workout tracking.
- Implementing nutrition and body-progress features.
- Integrating Firebase authentication and Firestore.
- Working with offline-first data persistence.
- Developing authenticated REST APIs.
- Implementing Personal API Token functionality.
- Building MCP server integrations.
- Developing structured tools for AI agents.
- Testing API and MCP functionality.

## 9. Technical Challenges

Some of the engineering challenges explored include:

- Synchronizing local and cloud fitness data.
- Maintaining consistent user identity across devices.
- Designing secure API token authentication.
- Avoiding plaintext token storage.
- Protecting API endpoints through rate limiting.
- Exposing structured application functionality through MCP.
- Connecting external AI clients to personal user data.
- Supporting both data retrieval and controlled write operations.

## 10. What I Learned

This project helped me explore:

- Full-stack application architecture.
- REST API development.
- Firebase authentication and Firestore.
- Local-first persistence.
- API authentication and security.
- Hash-based token storage.
- Rate limiting.
- Model Context Protocol.
- AI agent integration.
- API and integration testing.
- Building applications that can be extended by external AI systems.

## 11. Project Links

GitHub Repository:
https://github.com/Akshat-vishwakarm/Radioactive_ai_fitness_tracker

Live Demo:
https://fit-track-ai-lilac.vercel.app/

## 12. Future Vision

The broader vision is to evolve Radioactive into an intelligent personal fitness platform where users can interact with their own fitness information through applications, APIs and AI agents.

Potential future directions include:
- More advanced AI-powered fitness insights.
- Recovery and activity analytics.
- Wearable-device integrations.
- Personalized progress recommendations.
- More MCP integrations.
- Expanded fitness automation capabilities.

## 13. Important Project Notes

The repository documents the MCP tools, REST APIs and local development endpoints. The availability of cloud endpoints depends on the deployed backend configuration.

The project is a fitness tracking and informational platform, not a medical diagnosis system.
# Radioactive — AI-Powered Personal Fitness OS

**Also known as:** FitTrack AI  
**Role:** Independent Project Developer  
**GitHub:** https://github.com/Akshat-vishwakarm/Radioactive_ai_fitness_tracker  
**Live Demo:** https://fit-track-ai-lilac.vercel.app/

## What is Radioactive?

Radioactive is an AI-powered personal fitness platform designed to bring workout tracking, nutrition management, habit tracking, and personal health insights into one application.

I built it to work like a personal Fitness OS rather than just another workout tracker.

## Key Features

- **Dashboard:** Centralized view of fitness activity and progress.
- **Workout Tracking:** Record workouts and monitor training progress.
- **Nutrition Tracking:** Track food intake and macronutrients, with Gemini-powered meal estimation.
- **Habit Tracker:** Create habits and monitor consistency.
- **Weight & Body Tracking:** Maintain body measurements and track changes over time.
- **Calendar & Journal:** Review activity and maintain a fitness log.
- **Cloud Sync:** Synchronize user data across devices using Firebase Firestore.
- **Offline Support:** Use local IndexedDB storage through Dexie.js.

## AI & Developer Integrations

- REST API with authenticated personal API tokens.
- MCP server integration exposing fitness data and actions to AI assistants.
- Documented MCP tools for retrieving dashboard summaries, workouts, nutrition, habit streaks, and weight history.
- Action tools for logging food, recording workouts, updating weight, and completing tasks.
- OpenAPI documentation for API integration.

## Technology Stack

React 19, TypeScript, Tailwind CSS, Vite, Node.js, Express, Firebase Authentication, Firestore, Dexie.js, Gemini API, MCP, Zod.

## How I Explain This Project

I built Radioactive as a personal fitness platform that doesn't just track user data. It also exposes that data and useful actions to AI assistants through authenticated APIs and an MCP server.

It's one of my projects where I explored the connection between full-stack development, AI integrations, and real-world application design.