# Pre-Race Energy Briefing (F1 2026)

A Streamlit dashboard for **race engineers**: where will each driver's battery run
low (superclip) at a track, and what else should the energy plan consider?

## Run it on your computer

1. Copy this `dashboard` folder into `F1Superclip_ML`.
2. In a terminal:

   ```bash
   cd F1Superclip_ML
   uv add streamlit plotly pandas requests
   cd dashboard
   uv run streamlit run app.py
   ```

   Run it from inside `dashboard` so Streamlit finds the dark theme in `.streamlit/`.

3. A browser tab opens. With no data yet, it shows **demo data** (yellow banner).

## Add your real data

1. Pull OpenF1 data for each Grand Prix:

   ```bash
   cd dashboard
   uv run python fetch_openf1.py --year 2026 --country "United Arab Emirates" --track "Yas Marina"
   ```

2. Export your model's predictions to `data/predictions.csv` and your Abu Dhabi
   test to `data/model_check.csv`. Columns and a copy-paste export snippet are in
   `data/README.md`.
3. Refresh the browser. The banner disappears when every file is real.

## Put it online (free link for your professor)

1. Push the project to GitHub (include `dashboard/data/*.csv`).
2. Go to share.streamlit.io → **Create app** → pick the repo →
   main file `dashboard/app.py`.
3. It installs from `dashboard/requirements.txt` and gives you a public link.
4. For the dark theme online, copy `dashboard/.streamlit/` to the top of the repo.

## Files

| File | What it does |
|---|---|
| `app.py` | Page layout: filters, KPIs, tabs |
| `charts.py` | Every chart (one function each) |
| `theme.py` | Colors and chart style in one place |
| `ui.py` | Page styling, header and KPI cards |
| `analysis.py` | Driver and team summaries (same superclip rule as the model) |
| `forecast.py` | Runs the saved Bayesian model live for the whole grid at any track |
| `update_model.py` | Pulls new races + this weekend's sessions, re-fits the model, saves a "Latest update" |
| `build_from_model.py` | Turns the model's saved output into the dashboard's CSVs |
| `loaders.py` | Loads the CSVs; makes demo data if a file is missing |
| `fetch_openf1.py` | Pulls OpenF1 data into the CSVs |
| `.streamlit/config.toml` | Dark theme |

## Race-weekend workflow

1. After qualifying, from the `dashboard` folder:

   ```bash
   uv run python update_model.py --weekend "Yas Marina"
   ```

   (add `--quick` for a faster fit, or `--years 2026 2027` to learn from two seasons)
2. Refresh the dashboard. Pick **Latest update** under *Model version*.
3. The forecast for the whole grid runs live from that fit.
