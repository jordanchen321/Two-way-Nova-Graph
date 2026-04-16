# Two-way ANOVA Graph (Prism-style)

Generate GraphPad Prism–style grouped plots (treatment/group × time) from CSVs, including:
- Grouped mean ± SEM bar charts with optional individual points and significance brackets
- Prism-style **matched / repeated-measures two-way ANOVA** table (subjects = wells)
- Batch generation for multiple measurement columns (bands/features)
- Download per-plot PNG or **Download all graphs** as a zip (`prism graph/` folder)

This repo contains:
- **Backend**: Python + FastAPI + pandas/numpy/matplotlib/scipy
- **Frontend**: Next.js (TypeScript) UI

---

## Prerequisites

- **Python** 3.10+ (3.11/3.12 recommended)
- **Node.js** 18+ (or newer)
- **npm**

Optional:
- Git + GitHub CLI (`gh`) if you want to push to GitHub

---

## Installation

From the project root:

### 1) Create and activate a Python virtual environment

Windows PowerShell:

```powershell
cd "C:\Users\jorda\Desktop\Prism graph generation"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 3) Install JS dependencies

Root (runs both backend and frontend together):

```powershell
npm install
```

Frontend:

```powershell
npm --prefix web install
```

---

## Run (one command)

From the project root:

```powershell
npm run dev
```

This starts:
- FastAPI on `http://127.0.0.1:8030`
- Next.js on `http://localhost:3000`

The frontend reads the API base URL from:
- `web/.env.local` (`NEXT_PUBLIC_API_URL=http://127.0.0.1:8030`)

---

## Usage

1. Import **multiple CSV files** (one CSV per timepoint).
2. Type each **timepoint label**.
3. Define **groups** (e.g., Vehicle/PTX) and assign wells (supports ranges like `A1-A8`).
4. Choose bands / statistic / features and click **Generate Prism graphs**.
5. Use the **Delta/Theta/Alpha** tabs to switch plots.
6. Use **Download PNG** per plot or **Download all graphs** to get `prism graph.zip`.

---

## Notes on the statistics

- The two-way ANOVA table is a **matched / repeated-measures** two-way ANOVA where:
  - between-subject factor = group/treatment
  - within-subject factor = timepoint
  - subject = well (`well_col`)
  - **assume sphericity** (no GG/HF correction)
  - interaction term included; full model
- Significance brackets are computed to closely match Prism’s RM two-way workflow.

---

## Troubleshooting

### Port already in use / Windows socket errors

If Windows blocks a port or it gets “stuck”, change the API port in both places:
- `package.json` (root): `--port XXXX`
- `web/.env.local`: `NEXT_PUBLIC_API_URL=http://127.0.0.1:XXXX`

Then restart `npm run dev`.

### “Failed to fetch”

Usually means the backend isn’t running or the frontend is pointing at the wrong API URL.
Confirm backend health:

```powershell
Invoke-RestMethod http://127.0.0.1:8030/health
```

---

## Project structure

- `backend/main.py`: FastAPI API (`/prism-analyze-multi`, etc.)
- `analysis.py`: plotting + ANOVA + significance logic
- `web/app/page.tsx`: Next.js UI

