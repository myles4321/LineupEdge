"""
Fetch real results from football-data.org for resolved live_predictions fixtures.

For every live prediction whose match_date has passed but result hasn't been
recorded, fetches the current match status from football-data.org. When a
match is FINISHED, writes the score and result back to the DB.

Requires FOOTBALL_DATA_KEY in .env (same key as live_predict.py).

Usage:
    python pipeline/poll_results.py
"""

import logging
import pathlib
import sys

import pandas as pd
from sqlalchemy import create_engine, text

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from config import DATABASE_URL
from pipeline.football_data_client import FDAuthError, FDClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _load_unresolved(engine) -> pd.DataFrame:
    """Return live predictions whose result hasn't been recorded yet and whose
    kick-off time has already passed (with a 2-hour buffer for match length)."""
    with engine.connect() as conn:
        return pd.read_sql(
            text("""
                SELECT lp.id, lp.fixture_id, lp.match_date,
                       lp.predicted_result,
                       ht.name AS home_team,
                       at.name AS away_team
                FROM live_predictions lp
                JOIN teams ht ON ht.team_id = lp.home_team_id
                JOIN teams at ON at.team_id = lp.away_team_id
                WHERE lp.actual_result IS NULL
                  AND lp.match_date < NOW() - INTERVAL '2 hours'
                ORDER BY lp.match_date
            """),
            conn,
        )


def _determine_result(home_goals: int, away_goals: int) -> str:
    if home_goals > away_goals:
        return "H"
    if away_goals > home_goals:
        return "A"
    return "D"


def main() -> None:
    engine = create_engine(DATABASE_URL)

    unresolved = _load_unresolved(engine)
    if unresolved.empty:
        logger.info("No unresolved live predictions to poll.")
        return

    logger.info("Found %d unresolved predictions to check.", len(unresolved))

    try:
        client = FDClient()
    except FDAuthError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    resolved_count = 0
    pending_count  = 0

    for _, row in unresolved.iterrows():
        fixture_id = int(row["fixture_id"])
        logger.info(
            "Polling %s vs %s (id=%d)...",
            row["home_team"], row["away_team"], fixture_id,
        )

        # Synthetic fixture IDs (>= 9_000_000) were created locally and
        # do not exist in the football-data.org API — skip them gracefully.
        if fixture_id >= 9_000_000:
            logger.info("  → Synthetic fixture ID — cannot poll, skipping.")
            pending_count += 1
            continue

        try:
            match = client.get_match_result(fixture_id)
        except Exception as exc:
            logger.warning("  → API error for fixture %d: %s — skipping.", fixture_id, exc)
            pending_count += 1
            continue

        if match is None:
            logger.info("  → Not finished yet, skipping.")
            pending_count += 1
            continue

        score      = match.get("score", {})
        full_time  = score.get("fullTime", {})
        home_goals = full_time.get("home")
        away_goals = full_time.get("away")

        if home_goals is None or away_goals is None:
            logger.warning("  → FINISHED but score missing — skipping fixture %d.", fixture_id)
            continue

        actual_result = _determine_result(home_goals, away_goals)
        correct       = actual_result == row["predicted_result"]
        outcome_names = {"H": "Home win", "D": "Draw", "A": "Away win"}

        logger.info(
            "  → %s  %d–%d  %s  (predicted: %s)  %s",
            row["home_team"], home_goals, away_goals, row["away_team"],
            outcome_names[row["predicted_result"]],
            "✓ CORRECT" if correct else "✗ WRONG",
        )

        with engine.connect() as conn:
            conn.execute(
                text("""
                    UPDATE live_predictions
                    SET actual_result = :actual_result,
                        home_goals    = :home_goals,
                        away_goals    = :away_goals,
                        status        = 'FT',
                        resolved_at   = NOW()
                    WHERE fixture_id  = :fixture_id
                """),
                {
                    "actual_result": actual_result,
                    "home_goals":    home_goals,
                    "away_goals":    away_goals,
                    "fixture_id":    fixture_id,
                },
            )
            conn.commit()

        resolved_count += 1

    logger.info(
        "Poll complete — resolved: %d, still pending: %d.",
        resolved_count, pending_count,
    )


if __name__ == "__main__":
    main()
