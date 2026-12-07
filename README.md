# LineupEdge

EPL match outcome prediction (H/D/A) using a two-tier machine learning pipeline.

**Research question:** Does confirmed pre-match lineup data meaningfully improve win/draw/loss probability estimates over team-level features alone?

**Result:** Tier 2 (lineup features) improves log loss by 0.0052 over Tier 1 — consistent but not statistically significant at n=380 test matches (p=0.283). Best model: LASSO LogReg, LL=0.9964, AUC=0.654. Bookmaker B365 benchmark: LL=0.9708.

---

## Setup

```bash
# Create Python 3.10 venv
uv venv --python 3.10
source .venv/bin/activate
uv pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Add API_FOOTBALL_KEY, FOOTBALL_DATA_KEY, DB_USER to .env

# Initialise database
python db/init_db.py
```

---

## Data Ingestion

```bash
# Fixtures (run once)
python pipeline/ingest.py --step fixtures

# Odds (run once, from Football-Data.co.uk CSV)
python pipeline/load_odds.py

# Lineups (~19 days at 95 req/day)
python pipeline/ingest.py --step lineups

# Player stats (~12 days at 95 req/day) — now COMPLETE: 1140/1140 matches
python pipeline/ingest.py --step player_stats
```

---

## Reproducing Results

```bash
# Tier 1 features
python features/export_tier1.py          # data/processed/tier1_features.csv

# Tier 1 models + tournament
python models/train_tier1.py
python models/tournament.py              # 10-classifier tournament

# Tier 2 features (requires full player stats ingestion)
python features/export_tier2.py          # data/processed/tier2_features.csv

# Tier 2 models + comparison
python models/train_tier2.py
python models/compare_tiers.py           # bootstrap significance test

# Feature analysis
python models/analyse_features.py        # reports/feature_analysis.txt

# Figures
python reports/plot_final_figures.py     # reports/final_*.png

# Evaluation report
python reports/generate_report.py        # reports/evaluation_report.md
```

---

## Live Prediction Pipeline

Automatically fetches upcoming EPL fixtures, runs the LASSO model, and verifies results after matches finish.

```bash
# Fetch upcoming fixtures and generate predictions
python pipeline/live_predict.py --next 10

# Poll results for past predictions
python pipeline/poll_results.py
```

Requires `FOOTBALL_DATA_KEY` in `.env` (free at football-data.org).

---

## Dashboard

```bash
source .venv/bin/activate
streamlit run dashboard/Home.py
```

Open at http://localhost:8501. Pages:

- **Home** — project overview, Tier 1 and Tier 2 results vs bookmaker
- **Predictions** — historical predictions browser with filters and CSV export
- **Calibration** — reliability diagrams per outcome class
- **Feature Importance** — univariate feature ranking (ANOVA F + mutual information)
- **Model Tournament** — all 10 classifiers ranked vs Bookmaker B365
- **Explainability** — SHAP analysis and K-Means team clustering
- **Live Predictions** — upcoming fixtures, model probabilities, result verification

---

## Project Structure

```
LineupEdge/
├── config.py                   Central config (loaded from .env)
├── db/
│   ├── schema.sql              PostgreSQL DDL
│   └── init_db.py              DB initialisation
├── pipeline/
│   ├── ingest.py               Ingestion orchestrator (fixtures, lineups, stats)
│   ├── live_predict.py         Live prediction pipeline (football-data.org)
│   ├── poll_results.py         Result verification after matches
│   ├── football_data_client.py football-data.org API client
│   ├── team_name_map.py        Team name normalisation + fuzzy matching
│   └── save_lasso.py           Train and save live LASSO model artifact
├── features/
│   ├── tier1.py                Tier 1 feature engineering (ELO, form, xG, H2H)
│   └── tier2.py                Tier 2 features (lineup strength, formation, fatigue)
├── models/
│   ├── train_tier1.py          Train Tier 1 models
│   ├── train_tier2.py          Train Tier 2 models
│   ├── tournament.py           10-classifier tournament (Phase 7a)
│   ├── compare_tiers.py        Bootstrap T1 vs T2 significance test
│   └── artifacts/              Saved model files (.joblib)
├── dashboard/
│   ├── Home.py                 Streamlit home page
│   └── pages/                  Dashboard sub-pages
├── reports/                    Figures, JSON results, evaluation report
└── data/
    ├── raw/                    API responses
    └── processed/              Feature matrices (tier1_features.csv, tier2_features.csv)
```

---

## Key Results

| Model | Log Loss | Brier | AUC |
|-------|----------|-------|-----|
| LASSO LogReg (Tier 1, best) | 0.9964 | 0.1991 | 0.654 |
| Elastic Net (Tier 1) | 0.9978 | 0.1994 | 0.652 |
| XGBoost Tier 1 | 1.0201 | 0.2034 | - |
| XGBoost Tier 2 | 1.0149 | 0.2023 | - |
| Bookmaker B365 | 0.9708 | 0.1929 | 0.669 |

- Train: 2022 season (380 matches) | Val: 2023 | Test: 2024
- Tier 2 vs Tier 1 XGBoost: p=0.283, 95% CI [-0.011, +0.020] — not significant
- Betting simulation: -8.7% ROI (T2 XGB), -9.0% (T1 XGB)
