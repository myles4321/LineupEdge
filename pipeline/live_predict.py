"""
Fetch upcoming EPL fixtures from football-data.org and generate model predictions.

Workflow:
    1. Fetch next N scheduled PL fixtures from football-data.org (1 request)
    2. Resolve each team name to a team_id in our DB
    3. Compute Tier 1 features using the full historical match state
    4. Apply the saved LASSO model to produce H/D/A probabilities
    5. Write predictions to the live_predictions table

Requires FOOTBALL_DATA_KEY in .env.
Register free at https://www.football-data.org/client/register

Usage:
    python pipeline/live_predict.py           # next 10 fixtures
    python pipeline/live_predict.py --next 20
"""

import argparse
import json
import logging
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import DATABASE_URL
from features.tier1 import build_live_context, compute_features_for_fixture
from pipeline.football_data_client import FDAuthError, FDClient
from pipeline.team_name_map import resolve_fd_team

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = pathlib.Path(__file__).parent.parent / "models" / "artifacts"
MODEL_PATH    = ARTIFACTS_DIR / "lasso_live.joblib"
META_PATH     = ARTIFACTS_DIR / "lasso_live_meta.json"

MODEL_VERSION = "tier7_lasso_live_v1"
LIVE_SEASON   = 2026   # 2026-27 EPL season


def _ensure_live_predictions_table(engine) -> None:
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS live_predictions (
                id               SERIAL PRIMARY KEY,
                fixture_id       INTEGER UNIQUE NOT NULL,
                match_date       TIMESTAMPTZ NOT NULL,
                season           INTEGER NOT NULL,
                home_team_id     INTEGER REFERENCES teams(team_id),
                away_team_id     INTEGER REFERENCES teams(team_id),
                model_version    TEXT NOT NULL,
                prob_home        NUMERIC NOT NULL,
                prob_draw        NUMERIC NOT NULL,
                prob_away        NUMERIC NOT NULL,
                predicted_result CHAR(1) NOT NULL,
                actual_result    CHAR(1),
                home_goals       INTEGER,
                away_goals       INTEGER,
                status           TEXT NOT NULL DEFAULT 'NS',
                created_at       TIMESTAMPTZ DEFAULT NOW(),
                resolved_at      TIMESTAMPTZ
            )
        """))
        conn.commit()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch upcoming EPL fixtures and generate LASSO predictions"
    )
    parser.add_argument(
        "--next", type=int, default=10,
        help="Number of upcoming fixtures to fetch (default: 10)",
    )
    args = parser.parse_args()

    # ── Validate model artifact ────────────────────────────────────────────────
    if not MODEL_PATH.exists():
        logger.error("Model not found: %s  →  Run: python pipeline/save_lasso.py", MODEL_PATH)
        sys.exit(1)

    lasso_pipeline = joblib.load(MODEL_PATH)
    meta           = json.loads(META_PATH.read_text())
    active_features: list[str] = meta["active_features"]
    label_order: list[str]     = meta["label_order"]   # ["H", "D", "A"]
    label_to_col = {label: i for i, label in enumerate(label_order)}
    logger.info("Model loaded — %d active features.", len(active_features))

    # ── Fetch upcoming fixtures ────────────────────────────────────────────────
    try:
        client = FDClient()
    except FDAuthError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    fixtures = client.get_upcoming_fixtures(n=args.next)
    if not fixtures:
        logger.warning("football-data.org returned 0 upcoming PL fixtures.")
        sys.exit(0)

    logger.info("Fetched %d upcoming fixtures.", len(fixtures))

    # ── Set up DB and build historical feature context ─────────────────────────
    engine = create_engine(DATABASE_URL)
    _ensure_live_predictions_table(engine)

    logger.info("Building feature context from historical matches (ELO + histories)...")
    current_elo, team_histories = build_live_context(engine)
    logger.info("Context ready — %d teams in ELO state.", len(current_elo))

    # ── Process each fixture ───────────────────────────────────────────────────
    skipped  = 0
    inserted = 0

    with engine.connect() as conn:
        for fix in fixtures:
            fd_match_id = fix["id"]
            kick_off    = pd.Timestamp(fix["utcDate"])
            matchday    = fix.get("matchday")

            home_fd  = fix["homeTeam"]
            away_fd  = fix["awayTeam"]

            # Resolve team names → our DB team_ids
            home_resolved = resolve_fd_team(
                home_fd["name"], engine,
                fd_short_name=home_fd.get("shortName"),
            )
            away_resolved = resolve_fd_team(
                away_fd["name"], engine,
                fd_short_name=away_fd.get("shortName"),
            )

            if home_resolved is None or away_resolved is None:
                logger.warning(
                    "Skipping %s vs %s — one or both teams not in our DB.",
                    home_fd["name"], away_fd["name"],
                )
                skipped += 1
                continue

            home_team_id, home_name = home_resolved
            away_team_id, away_name = away_resolved

            # Compute Tier 1 features using current historical state
            features = compute_features_for_fixture(
                home_team_id   = home_team_id,
                away_team_id   = away_team_id,
                match_date     = kick_off,
                season         = LIVE_SEASON,
                current_elo    = current_elo,
                team_histories = team_histories,
            )

            X     = pd.DataFrame([features])[active_features]
            proba = lasso_pipeline.predict_proba(X)[0]

            prob_h    = float(proba[label_to_col["H"]])
            prob_d    = float(proba[label_to_col["D"]])
            prob_a    = float(proba[label_to_col["A"]])
            predicted = label_order[int(np.argmax(proba))]

            outcome_label = {"H": "Home win", "D": "Draw", "A": "Away win"}[predicted]
            logger.info(
                "  GW%s  %s vs %s  →  H:%.1f%%  D:%.1f%%  A:%.1f%%  pick: %s",
                matchday or "?", home_name, away_name,
                prob_h * 100, prob_d * 100, prob_a * 100, outcome_label,
            )

            conn.execute(
                text("""
                    INSERT INTO live_predictions
                        (fixture_id, match_date, season,
                         home_team_id, away_team_id, model_version,
                         prob_home, prob_draw, prob_away, predicted_result, status)
                    VALUES
                        (:fixture_id, :match_date, :season,
                         :home_team_id, :away_team_id, :model_version,
                         :prob_home, :prob_draw, :prob_away, :predicted_result, 'NS')
                    ON CONFLICT (fixture_id) DO UPDATE SET
                        prob_home        = EXCLUDED.prob_home,
                        prob_draw        = EXCLUDED.prob_draw,
                        prob_away        = EXCLUDED.prob_away,
                        predicted_result = EXCLUDED.predicted_result,
                        model_version    = EXCLUDED.model_version,
                        match_date       = EXCLUDED.match_date
                """),
                {
                    "fixture_id":       fd_match_id,
                    "match_date":       kick_off,
                    "season":           LIVE_SEASON,
                    "home_team_id":     home_team_id,
                    "away_team_id":     away_team_id,
                    "model_version":    MODEL_VERSION,
                    "prob_home":        prob_h,
                    "prob_draw":        prob_d,
                    "prob_away":        prob_a,
                    "predicted_result": predicted,
                },
            )
            inserted += 1

        conn.commit()

    logger.info(
        "Done — %d predictions written, %d fixtures skipped (teams not in DB).",
        inserted, skipped,
    )


if __name__ == "__main__":
    main()
