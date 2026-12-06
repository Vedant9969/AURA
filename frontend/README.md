# AURA Frontend

Web interface and research workspace for **AURA (Adaptive User-aware Reasoning Assistant)** built with React, TypeScript, and Vite.

## Overview

The AURA frontend connects to the C8 FastAPI backend (`backend/aura/api/`) when available and automatically provides a self-contained local **Preview / Demo Mode** backed by `localStorage` when running standalone without the backend.

Key views:
- **AURA Agent (`/`):** Adaptive chat workspace with welcome screen, interactive prompt cards, multiline composer, `.txt`/`.md`/`.csv` attachment preview (demo mode), and the two-tab **Agent Inspector** (`User state` and `Agent plan`).
- **Baselines (`S1`–`S4`):** Independent conversations for `S1` (Current question), `S2` (Chat history), `S3` (RAG memory), and `S4` (Static profile), clearly labeled as Demo Adapter runs (since C8 FastAPI exposes AURA only).
- **Evaluation (`/evaluation`):** Interactive benchmark comparison view for `S1`–`S5` with `SIMULATED` demo run controls, profile-match chart, latency chart, and per-case inspection without modifying real `eval/results/` CSVs.

## Technology Stack

- React `^19.0.0` & React DOM `^19.0.0`
- React Router (`react-router-dom` `^7.1.1`)
- Lucide React icons (`lucide-react` `^0.469.0`)
- TypeScript `^5.7.2`
- Vite `^6.0.7`
- Custom dark charcoal CSS design system (`DM Sans` + `Instrument Serif`)

## Project Structure

```text
frontend/
  public/
    aura-mark.svg
  src/
    api/
      adapter.ts        # Unified Live API / Demo Adapter layer
      client.ts         # Fetch client for C8 FastAPI endpoints + timeouts
      demoAdapter.ts    # Local state adaptation, S1-S4 baselines, simulated evals
      types.ts          # TypeScript types matching backend/aura/api/schemas.py
    components/
      AgentInspector.tsx
      AgentPlan.tsx
      Charts.tsx
      ChatView.tsx
      EvaluationDashboard.tsx
      MessageBubble.tsx
      MessageComposer.tsx
      Sidebar.tsx
      Topbar.tsx
      UserState.tsx
    hooks/
      useAuraWorkspace.ts
    pages/
      Evaluation.tsx
      Workspace.tsx
    styles/
      theme.css
    utils/
      attachments.ts
      calculator.ts
      storage.ts
    App.tsx
    main.tsx
    vite-env.d.ts
  .env.example
  index.html
  package.json
  README.md
  tsconfig.json
  vite.config.ts
```

## Prerequisites

- Node.js `v20+` (verified on `v24.21.0`) and npm (`11.6.2`)
- *(Optional for Live API Mode)* Python `3.11+`, PostgreSQL, and Ollama running the C8 FastAPI server

## Installation

```powershell
cd frontend
npm install
```

## Environment Configuration

Copy `.env.example` to `.env` in `frontend/` if you need a custom backend URL:

```ini
VITE_API_BASE_URL=http://127.0.0.1:8000
```

When omitted, `http://127.0.0.1:8000` is used by default. Do not store secrets in frontend environment variables (`VITE_*` values are bundled into client JavaScript).

## Running the Frontend

```powershell
cd frontend
npm run dev
```

Vite serves the development app at `http://127.0.0.1:5173/`.

## Running the C8 Backend (Optional — Real API Mode)

From the repository root (`D:\MAIN_AURA`):

```powershell
$env:PYTHONPATH = "backend"
uvicorn aura.api.app:app --host 127.0.0.1 --port 8000
```

Once `/health` returns `status: "ok"`, click the refresh icon in the Top Bar status pill (or reload) to switch the **AURA Agent** workspace from **Preview Mode · Demo** to **Live API · Connected**.

Endpoints used:
- `GET /health`
- `POST /chat`
- `GET /state/{user_id}`
- `GET /state/{user_id}/history`
- `DELETE /state/{user_id}/{field}`

## Demo Mode vs. Real API Mode

- **Demo Mode (`Preview Mode · Demo`):** Active automatically whenever `GET /health` is unavailable. Conversations (`aura`, `s1`–`s4`), user preferences, preference change history, temporary session context, and simulated evaluation runs persist locally in `localStorage`.
- **Real API Mode (`Live API · Connected`):** Uses `POST /chat`, `GET /state/{user_id}`, `GET /state/{user_id}/history`, and `DELETE /state/{user_id}/{field}` against the C8 FastAPI backend.
- **Baselines (`S1`–`S4`) & Simulated Evaluation:** Because C8 does not expose separate baseline or evaluation endpoints, baseline chats and simulated evaluation runs stay explicitly labeled as **Demo Adapter** / **SIMULATED** and never fabricate backend responses.

## Production Build

```powershell
cd frontend
npm run build
```

Outputs static assets to `frontend/dist/`. You can preview the production bundle locally with `npm run preview`.

## Known Limitations

- Intended for local development and research demonstration (no user login or public API authentication).
- `S1`–`S4` baseline chats and `/evaluation` demo runs simulate behavior locally rather than invoking backend baseline scripts (`eval/eval_baselines.py`).
- `.txt`, `.md`, and `.csv` attachments are read client-side in Demo Mode (`<= 256 KB`); in Live API Mode, text previews are appended inline to the prompt rather than uploaded as binary files.
- Browser automated upload checks on `http://127.0.0.1:5173` require granting local file upload permission in Playwright/browser sandboxes; attachment validation was verified via module execution tests.
