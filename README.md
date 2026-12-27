# F1 Probability and Statistics Platform

A full-stack web app that applies probability and statistics to real Formula 1 lap data. Pick a season, race, two drivers and two teams, and it builds an interactive results dashboard.

Built by [Shashwat Karn](https://github.com/SHASHWATKARN26) and [Aryan Anand](https://github.com/AryanAnand1978) as an academic project, with a Python (FastAPI) backend and a React frontend.

## What it analyses

- **Descriptive statistics:** mean, variance, standard deviation, skewness and kurtosis of lap times
- **Driver comparison:** lap-time trends for two drivers, with outlier removal, a moving average, and linear and polynomial regression fitted to separate segments of the race
- **Team comparison:** mean lap times and pit-stop times
- **Season comparison:** total points, average finish and points per race
- **Probability distributions:** normal (lap times), binomial (podiums), Poisson (pit stops) and exponential (failure intervals)

The dashboard shows key formulas next to the results, so each number can be traced back to its method.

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

The first analysis of a race takes longer because FastF1 downloads the session data. Later runs use the local cache.

## API routes

| Method | Route | Purpose |
|---|---|---|
| GET | `/seasons` | Available seasons |
| GET | `/races/{year}` | Races in a season |
| GET | `/session/{year}/{race}` | Drivers and teams in a race |
| POST | `/analyze` | Run an analysis and return a job ID |
| GET | `/results/{job_id}` | Fetch the results |

## Limitations

- If no mechanical-failure intervals are available, the exponential distribution uses gaps between lap times instead, so it is illustrative in that case.
- Analyses run one request at a time inside the API call, not in a background queue.

## Related project

[F1 Statistics Analyzer](https://github.com/SHASHWATKARN26/F1VITE): season standings and driver and team comparisons, built with React and Node.js.
