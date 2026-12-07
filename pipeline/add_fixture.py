"""
Manually add an upcoming fixture and generate a model prediction.

Because the API-Football free plan doesn't serve current-season upcoming fixtures,
this script lets you enter any EPL match and get an instant LASSO prediction.
After the match is played, run pipeline/poll_results.py to record the result,
or enter it manually with --result.

Usage:
    # Add a new upcoming fixture:
    python pipeline/add_fixture.py --home "Arsenal" --away "Chelsea" --date "2026-11-08 15:00"

    # Record the result manually after the match:
    python pipeline/add_fixture.py --fixture-id 9001 --result H --home-goals 2 --away-goals 1

    # List all live predictions:
    python pipeline/add_fixture.py --list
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = pathlib.Path(__file__).parent.parent / "models" / "artifacts"
MODEL_PATH    = ARTIFACTS_DIR / "lasso_live.joblib"
META_PATH     = ARTIFACTS_DIR / "lasso_live_meta.json"

LIVE_SEASON   = 2026
MODEL_VERSION = "tier7_lasso_live_v1"

# Synthetic fixture IDs start here (above any real API-Football IDs)
_MANUAL_FIXTURE_ID_BASE = 9_000_000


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


def _next_manual_fixture_id(engine) -> int:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT COALESCE(MAX(fixture_id), :base) FROM live_predictions WHERE fixture_id >= :base"),
            {"base": _MANUAL_FIXTURE_ID_BASE},
        ).fetchone()
    return int(row[0]) + 1


def _resolve_team(engine, name: str) -> tuple[int, str]:
    """Look up a team by name (case-insensitive, partial match). Returns (team_id, full_name)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT team_id, name FROM teams WHERE LOWER(name) LIKE :pattern ORDER BY name"),
            {"pattern": f"%{name.lower()}%"},
        ).fetchall()

    if not rows:
        raise ValueError(
            f"No team found matching '{name}'. "
            f"Run: SELECT name FROM teams ORDER BY name; to see all teams."
        )
    if len(rows) > 1:
        matches = ", ".join(f"'{r[1]}' (id={r[0]})" for r in rows)
        raise ValueError(
            f"Multiple teams match '{name}': {matches}. "
            f"Be more specific (e.g. use full name)."
        )
    return int(rows[0][0]), rows[0][1]


def cmd_add(args, engine) -> None:
    """Add an upcoming fixture and generate a prediction."""
    if not MODEL_PATH.exists():
        logger.error("Model not found. Run: python pipeline/save_lasso.py")
        sys.exit(1)

    pipeline      = joblib.load(MODEL_PATH)
    meta          = json.loads(META_PATH.read_text())
    active_feats  = meta["active_features"]
    label_order   = meta["label_order"]

    home_id, home_name = _resolve_team(engine, args.home)
    away_id, away_name = _resolve_team(engine, args.away)

    match_date = pd.Timestamp(args.date, tz="UTC")
    logger.info("Match: %s vs %s on %s", home_name, away_name, match_date.date())

    # Build feature context from all historical data
    logger.info("Computing features from historical data...")
    current_elo, team_histories = build_live_context(engine)

    features = compute_features_for_fixture(
        home_team_id   = home_id,
        away_team_id   = away_id,
        match_date     = match_date,
        season         = LIVE_SEASON,
        current_elo    = current_elo,
        team_histories = team_histories,
    )

    X = pd.DataFrame([features])[active_feats]
    proba = pipeline.predict_proba(X)[0]

    label_to_col = {label: i for i, label in enumerate(label_order)}
    prob_h = float(proba[label_to_col["H"]])
    prob_d = float(proba[label_to_col["D"]])
    prob_a = float(proba[label_to_col["A"]])
    predicted = label_order[int(np.argmax(proba))]

    outcome_names = {"H": "Home win", "D": "Draw", "A": "Away win"}

    print(f"\n{'='*55}")
    print(f"  {home_name} vs {away_name}")
    print(f"  {match_date.strftime('%a %d %b %Y  %H:%M UTC')}")
    print(f"{'='*55}")
    print(f"  🏠 Home win : {prob_h:6.1%}")
    print(f"  🤝 Draw     : {prob_d:6.1%}")
    print(f"  ✈️  Away win : {prob_a:6.1%}")
    print(f"  🔮 Model pick: {outcome_names[predicted]}")
    print(f"  ELO: {home_name} {features['home_elo']:.0f}  vs  {away_name} {features['away_elo']:.0f}  (diff: {features['elo_diff']:+.0f})")
    print(f"{'='*55}\n")

    # Write to DB
    _ensure_live_predictions_table(engine)
    fixture_id = _next_manual_fixture_id(engine)

    with engine.connect() as conn:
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
                ON CONFLICT (fixture_id) DO NOTHING
            """),
            {
                "fixture_id":     fixture_id,
                "match_date":     match_date,
                "season":         LIVE_SEASON,
                "home_team_id":   home_id,
                "away_team_id":   away_id,
                "model_version":  MODEL_VERSION,
                "prob_home":      prob_h,
                "prob_draw":      prob_d,
                "prob_away":      prob_a,
                "predicted_result": predicted,
            },
        )
        conn.commit()

    logger.info("Prediction saved (fixture_id=%d). Use this ID to record the result later.", fixture_id)
    logger.info("To record result: python pipeline/add_fixture.py --fixture-id %d --result H --home-goals 2 --away-goals 0", fixture_id)


def cmd_result(args, engine) -> None:
    """Record the actual result for a previously predicted fixture."""
    result = args.result.upper()
    if result not in ("H", "D", "A"):
        logger.error("--result must be H, D, or A")
        sys.exit(1)

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT id, predicted_result FROM live_predictions WHERE fixture_id = :fid"),
            {"fid": args.fixture_id},
        ).fetchone()

        if not row:
            logger.error("No prediction found for fixture_id=%d", args.fixture_id)
            sys.exit(1)

        correct = result == row[1]
        conn.execute(
            text("""
                UPDATE live_predictions
                SET actual_result = :result,
                    home_goals    = :hg,
                    away_goals    = :ag,
                    status        = 'FT',
                    resolved_at   = NOW()
                WHERE fixture_id  = :fid
            """),
            {"result": result, "hg": args.home_goals, "ag": args.away_goals, "fid": args.fixture_id},
        )
        conn.commit()

    outcome_names = {"H": "Home win", "D": "Draw", "A": "Away win"}
    icon = "✓ CORRECT" if correct else "✗ WRONG"
    logger.info(
        "Result recorded: %s  |  Predicted: %s  |  %s",
        outcome_names[result], outcome_names[row[1]], icon,
    )


def cmd_list(engine) -> None:
    """Print all live predictions."""
    with engine.connect() as conn:
        rows = pd.read_sql(
            text("""
                SELECT lp.fixture_id, lp.match_date, ht.name AS home, at.name AS away,
                       lp.predicted_result, lp.prob_home, lp.prob_draw, lp.prob_away,
                       lp.actual_result, lp.home_goals, lp.away_goals, lp.status
                FROM live_predictions lp
                JOIN teams ht ON ht.team_id = lp.home_team_id
                JOIN teams at ON at.team_id = lp.away_team_id
                ORDER BY lp.match_date
            """),
            conn,
        )

    if rows.empty:
        print("No live predictions yet.")
        return

    for _, r in rows.iterrows():
        status  = "⏳" if r["status"] == "NS" else "✅"
        correct = ""
        if r["actual_result"]:
            correct = "  ✓" if r["predicted_result"] == r["actual_result"] else "  ✗"
            score   = f"  {int(r['home_goals'])}–{int(r['away_goals'])}"
        else:
            score = ""
        print(
            f"{status}  [{r['fixture_id']}]  "
            f"{pd.Timestamp(r['match_date']).strftime('%d %b %Y')}  "
            f"{r['home']} vs {r['away']}  →  "
            f"H:{r['prob_home']:.0%} D:{r['prob_draw']:.0%} A:{r['prob_away']:.0%}  "
            f"pick:{r['predicted_result']}"
            f"{score}{correct}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add upcoming fixtures and record results for live prediction tracking"
    )
    sub = parser.add_subparsers(dest="cmd")

    # add fixture
    p_add = sub.add_parser("add", help="Add a fixture and predict")
    p_add.add_argument("--home",  required=True, help="Home team name (partial match OK)")
    p_add.add_argument("--away",  required=True, help="Away team name (partial match OK)")
    p_add.add_argument("--date",  required=True, help="Kick-off datetime e.g. '2026-11-08 15:00'")

    # record result
    p_res = sub.add_parser("result", help="Record the actual result")
    p_res.add_argument("--fixture-id", type=int, required=True)
    p_res.add_argument("--result",     required=True, help="H, D, or A")
    p_res.add_argument("--home-goals", type=int, required=True)
    p_res.add_argument("--away-goals", type=int, required=True)

    # list
    sub.add_parser("list", help="List all live predictions")

    # Also support flat --home/--away/--date for convenience (no subcommand needed)
    parser.add_argument("--home",       help="Home team (shorthand for 'add')")
    parser.add_argument("--away",       help="Away team (shorthand for 'add')")
    parser.add_argument("--date",       help="Kick-off datetime (shorthand for 'add')")
    parser.add_argument("--fixture-id", type=int)
    parser.add_argument("--result")
    parser.add_argument("--home-goals", type=int)
    parser.add_argument("--away-goals", type=int)
    parser.add_argument("--list",       action="store_true")

    args = parser.parse_args()
    engine = create_engine(DATABASE_URL)

    if args.cmd == "add" or (not args.cmd and args.home):
        cmd_add(args, engine)
    elif args.cmd == "result" or (not args.cmd and args.fixture_id and args.result):
        cmd_result(args, engine)
    elif args.cmd == "list" or (not args.cmd and args.list):
        cmd_list(engine)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
