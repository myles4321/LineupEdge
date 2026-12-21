"""Live Predictions — upcoming & resolved EPL match predictions."""

import pathlib
import subprocess
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from dashboard.db import query

st.set_page_config(
    page_title="Live Predictions · LineupEdge",
    page_icon="🔮",
    layout="wide",
)

_ROOT = pathlib.Path(__file__).parent.parent.parent
_VENV_PYTHON = _ROOT / ".venv" / "bin" / "python3"
PYTHON = str(_VENV_PYTHON) if _VENV_PYTHON.exists() else sys.executable

OUTCOME_EMOJI = {"H": "🏠 Home win", "D": "🤝 Draw", "A": "✈️ Away win"}

# ---------------------------------------------------------------------------
# Sidebar — action buttons
# ---------------------------------------------------------------------------

st.sidebar.title("Live pipeline")
st.sidebar.caption(
    "Requires `FOOTBALL_DATA_KEY` in `.env`.  \n"
    "Get a free key at [football-data.org](https://www.football-data.org/client/register)"
)
st.sidebar.divider()

fetch_clicked = st.sidebar.button(
    "🔄 Fetch upcoming matches",
    help="Pull next 10 scheduled EPL fixtures from football-data.org and generate predictions",
    use_container_width=True,
)
poll_clicked = st.sidebar.button(
    "📥 Poll results",
    help="Check football-data.org for results on past predictions",
    use_container_width=True,
)

if fetch_clicked:
    with st.sidebar:
        with st.spinner("Fetching fixtures & predicting…"):
            proc = subprocess.run(
                [PYTHON, str(_ROOT / "pipeline" / "live_predict.py"), "--next", "10"],
                capture_output=True,
                text=True,
                cwd=str(_ROOT),
            )
    if proc.returncode == 0:
        st.sidebar.success("Predictions updated!")
    else:
        st.sidebar.error("Script failed — see output below.")
    combined = (proc.stdout + proc.stderr).strip()
    if combined:
        with st.sidebar.expander("Script output", expanded=(proc.returncode != 0)):
            st.code(combined, language="text")
    st.cache_data.clear()
    st.rerun()

if poll_clicked:
    with st.sidebar:
        with st.spinner("Polling results…"):
            proc = subprocess.run(
                [PYTHON, str(_ROOT / "pipeline" / "poll_results.py")],
                capture_output=True,
                text=True,
                cwd=str(_ROOT),
            )
    if proc.returncode == 0:
        st.sidebar.success("Results updated!")
    else:
        st.sidebar.error("Script failed — see output below.")
    combined = (proc.stdout + proc.stderr).strip()
    if combined:
        with st.sidebar.expander("Script output", expanded=(proc.returncode != 0)):
            st.code(combined, language="text")
    st.cache_data.clear()
    st.rerun()

# ---------------------------------------------------------------------------
# Main title
# ---------------------------------------------------------------------------

st.title("🔮 Live Predictions")
st.caption(
    "LASSO model predictions for upcoming Premier League matches. "
    "Click **Fetch upcoming matches** in the sidebar to generate new predictions, "
    "then **Poll results** after matches finish."
)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------

@st.cache_data(ttl=60)
def load_live_predictions() -> pd.DataFrame:
    return query(
        """
        SELECT
            lp.fixture_id,
            lp.match_date,
            lp.season,
            ht.name   AS home_team,
            at.name   AS away_team,
            ROUND(lp.prob_home::numeric, 3) AS prob_home,
            ROUND(lp.prob_draw::numeric, 3) AS prob_draw,
            ROUND(lp.prob_away::numeric, 3) AS prob_away,
            lp.predicted_result,
            lp.actual_result,
            lp.home_goals,
            lp.away_goals,
            lp.status
        FROM live_predictions lp
        JOIN teams ht ON ht.team_id = lp.home_team_id
        JOIN teams at ON at.team_id = lp.away_team_id
        ORDER BY lp.match_date ASC
        """
    )


try:
    df = load_live_predictions()
except Exception:
    st.info(
        "**No live predictions yet.**\n\n"
        "Add your `FOOTBALL_DATA_KEY` to `.env`, then click **Fetch upcoming matches** "
        "in the sidebar.",
        icon="ℹ️",
    )
    st.stop()

if df.empty:
    st.info(
        "**No predictions yet.** Click **Fetch upcoming matches** in the sidebar.",
        icon="ℹ️",
    )
    st.stop()

df["match_date"] = pd.to_datetime(df["match_date"], utc=True)
upcoming = df[df["actual_result"].isna()].copy()
resolved = df[df["actual_result"].notna()].copy()

# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

n_upcoming = len(upcoming)
n_resolved = len(resolved)
n_correct  = 0
live_acc   = None

if n_resolved:
    resolved["correct"] = resolved["predicted_result"] == resolved["actual_result"]
    n_correct = int(resolved["correct"].sum())
    live_acc  = n_correct / n_resolved

c1, c2, c3, c4 = st.columns(4)
c1.metric("Upcoming fixtures",   n_upcoming)
c2.metric("Results resolved",    n_resolved)
c3.metric("Correct predictions", n_correct)
c4.metric(
    "Live accuracy",
    f"{live_acc:.1%}" if live_acc is not None else "—",
    help="Accuracy on the subset of predictions where results are known",
)

st.divider()

# ---------------------------------------------------------------------------
# Upcoming matches
# ---------------------------------------------------------------------------

if not upcoming.empty:
    st.subheader(f"⏳ Upcoming — {n_upcoming} fixture(s)")

    for _, row in upcoming.sort_values("match_date").iterrows():
        kick_off = row["match_date"].strftime("%a %d %b %Y  %H:%M UTC")
        predicted_label = OUTCOME_EMOJI.get(row["predicted_result"], row["predicted_result"])

        with st.container(border=True):
            col_match, col_bars, col_pick = st.columns([2, 3, 1])

            with col_match:
                st.markdown(f"**{row['home_team']}** vs **{row['away_team']}**")
                st.caption(kick_off)

            with col_bars:
                ph  = float(row["prob_home"])
                pd_ = float(row["prob_draw"])
                pa  = float(row["prob_away"])
                b1, b2, b3 = st.columns(3)
                b1.markdown("🏠 Home")
                b1.progress(ph,  text=f"{ph:.1%}")
                b2.markdown("🤝 Draw")
                b2.progress(pd_, text=f"{pd_:.1%}")
                b3.markdown("✈️ Away")
                b3.progress(pa,  text=f"{pa:.1%}")

            with col_pick:
                st.markdown("**Model pick**")
                st.markdown(f"### {predicted_label}")

    st.divider()

# ---------------------------------------------------------------------------
# Resolved predictions with results
# ---------------------------------------------------------------------------

if not resolved.empty:
    st.subheader(f"✅ Results — {n_resolved} resolved")

    for _, row in resolved.sort_values("match_date", ascending=False).iterrows():
        correct = row["predicted_result"] == row["actual_result"]
        icon    = "✓" if correct else "✗"
        score   = f"{int(row['home_goals'])}–{int(row['away_goals'])}"
        date_str = row["match_date"].strftime("%d %b %Y")
        actual_label    = OUTCOME_EMOJI.get(row["actual_result"],    row["actual_result"])
        predicted_label = OUTCOME_EMOJI.get(row["predicted_result"], row["predicted_result"])

        with st.container(border=True):
            col_match, col_probs, col_verdict = st.columns([2, 3, 2])

            with col_match:
                st.markdown(f"**{row['home_team']}** {score} **{row['away_team']}**")
                st.caption(date_str)

            with col_probs:
                ph  = float(row["prob_home"])
                pd_ = float(row["prob_draw"])
                pa  = float(row["prob_away"])
                b1, b2, b3 = st.columns(3)
                b1.progress(ph,  text=f"H {ph:.1%}")
                b2.progress(pd_, text=f"D {pd_:.1%}")
                b3.progress(pa,  text=f"A {pa:.1%}")

            with col_verdict:
                verdict_color = "green" if correct else "red"
                st.markdown(
                    f"**Predicted:** {predicted_label}  \n"
                    f"**Actual:** {actual_label}  \n"
                    f":{verdict_color}[**{icon} {'Correct' if correct else 'Wrong'}**]"
                )
else:
    st.info(
        "Results will appear here once matches finish. "
        "Click **Poll results** in the sidebar after a match has been played.",
        icon="⏰",
    )

# ---------------------------------------------------------------------------
# Manual refresh
# ---------------------------------------------------------------------------

st.divider()
if st.button("🔄 Refresh data"):
    st.cache_data.clear()
    st.rerun()
