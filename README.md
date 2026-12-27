<img src="docs/banner.svg" alt="F1 Probability and Statistics" width="100%">

Pick a season, a race, two drivers and two teams. This app downloads the real lap data, runs the statistics and shows the results in an interactive dashboard.

**[What it analyses](#what-it-analyses)** · **[How it works](#how-it-works)** · **[Run it locally](#run-it-locally)** · **[API](#api)**

## What it analyses

| Analysis | Method |
|---|---|
| **Lap times** | Mean, variance, standard deviation, skewness and kurtosis |
| **Driver pace** | Outlier removal, moving average, then linear and piecewise polynomial regression |
| **Teams** | Mean lap times and pit-stop times |
| **Season** | Total points, average finish and points per race |

It also fits four probability distributions:

| Distribution | Applied to |
|---|---|
| Normal | Lap times |
| Binomial | Podium finishes |
| Poisson | Pit stops |
| Exponential | Gaps between mechanical failures |

Key formulas appear next to the results, so each number can be traced back to its method.

## How it works

```mermaid
flowchart LR
    U[React dashboard] -->|season, race, drivers, teams| A[FastAPI]
    A --> L[Data loader]
    L -->|lap data| F[FastF1]
    L --> C[(Local cache)]
    A --> E[Analysis engine]
    E --> S[SciPy and scikit-learn]
    A -->|results| U
```

## Tech stack

| Part | Tools |
|---|---|
| Backend | Python, FastAPI, pandas, NumPy, SciPy, scikit-learn |
| Frontend | React, Tailwind CSS, Plotly.js, Vite |
| Data | [FastF1](https://github.com/theOehrly/Fast-F1), seasons 2018 to 2025 |

## Run it locally

**1. Start the backend**

```bash
cd f1-stat-analysis/backend
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

**2. Start the frontend** in a second terminal

```bash
cd f1-stat-analysis/frontend
npm install
npm run dev
```

The first analysis of a race takes longer because the lap data has to download. Later runs use the cache.

## API

| Method | Route | Purpose |
|---|---|---|
| GET | `/seasons` | Available seasons |
| GET | `/races/{year}` | Races in a season |
| GET | `/session/{year}/{race}` | Drivers and teams in a race |
| POST | `/analyze` | Run an analysis and return a job ID |
| GET | `/results/{job_id}` | Fetch the results |

## Limitations

- If there is no failure data for a driver, the exponential distribution uses gaps between lap times instead, so it is only illustrative.
- Each analysis runs inside its API request, not in a background queue.

## Authors

Built by [Shashwat Karn](https://github.com/SHASHWATKARN26) and [Aryan Anand](https://github.com/AryanAnand1978) as an academic project.

See also: [F1 Statistics Analyzer](https://github.com/SHASHWATKARN26/F1VITE), which compares drivers and teams across a season.
