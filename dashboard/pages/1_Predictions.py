"""Predictions browser — filter and explore match-level model predictions."""

import pathlib
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent))
from dashboard.db import query

st.set_page_config(page_title="Predictions · LineupEdge", page_icon="📊", layout="wide")
st.title("📊 Predictions Browser")
st.caption("Compare model predictions vs actual results for every 2024 EPL match.")

# ---------------------------------------------------------------------------
# Human-readable model labels
# ---------------------------------------------------------------------------

MODEL_LABELS: dict[str, str] = {
    "tier7_lasso_v1":  "LASSO LogReg (best)",
    "tier7_enet_v1":   "Elastic Net",
    "tier7_ridge_v1":  "Ridge LogReg",
    "tier7_knn_v1":    "K-Nearest Neighbours",
    "tier7_svm_v1":    "SVM (RBF)",
    "tier7_rf_v1":     "Random Forest",
    "tier7_mlp_v1":    "Neural Network (MLP)",
    "tier7_lda_v1":    "LDA",
    "tier7_qda_v1":    "QDA",
    "tier7_gnb_v1":    "Gaussian Naive Bayes",
    "tier7_stack_v1":  "Stacking Ensemble",
    "tier1_logreg_v1": "Logistic Regression (T1)",
    "tier1_xgb_v1":    "XGBoost (T1)",
    "tier2_logreg_v1": "Logistic Regression (T2)",
    "tier2_xgb_v1":    "XGBoost (T2)",
}

OUTCOME_LABELS = {"H": "Home win", "D": "Draw", "A": "Away win"}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data(ttl=300)
def load_predictions() -> pd.DataFrame:
    return query(
        """
        SELECT
            m.match_id,
            m.date,
            m.season,
            m.matchday,
            ht.name  AS home_team,
            at.name  AS away_team,
            m.home_goals,
            m.away_goals,
            m.result AS actual,
            p.model_version,
            p.tier,
            ROUND(p.prob_home::numeric, 3) AS prob_home,
            ROUND(p.prob_draw::numeric, 3) AS prob_draw,
            ROUND(p.prob_away::numeric, 3) AS prob_away
        FROM predictions p
        JOIN matches m  ON m.match_id  = p.match_id
        JOIN teams   ht ON ht.team_id  = m.home_team_id
        JOIN teams   at ON at.team_id  = m.away_team_id
        WHERE m.status = 'FT'
        ORDER BY m.date, m.match_id
        """
    )


@st.cache_data(ttl=300)
def load_bookmaker() -> pd.DataFrame:
    return query(
        """
        SELECT
            o.match_id,
            ROUND(o.implied_home::numeric, 3) AS bm_home,
            ROUND(o.implied_draw::numeric, 3) AS bm_draw,
            ROUND(o.implied_away::numeric, 3) AS bm_away
        FROM odds o
        WHERE o.bookmaker = 'B365'
        """
    )


try:
    df_all   = load_predictions()
    df_bm    = load_bookmaker()
except Exception as exc:
    st.error(f"Database error: {exc}")
    st.stop()

if df_all.empty:
    st.warning("No predictions found. Run `python models/train_tier1.py` first.")
    st.stop()

# Merge bookmaker implied probabilities on match_id
df_all = df_all.merge(df_bm, on="match_id", how="left")

# Derive predicted outcomes for both model and bookmaker
df_all["predicted"] = (
    df_all[["prob_home", "prob_draw", "prob_away"]]
    .idxmax(axis=1)
    .map({"prob_home": "H", "prob_draw": "D", "prob_away": "A"})
)
df_all["correct"] = df_all["predicted"] == df_all["actual"]

# Bookmaker predicted outcome (argmax of implied probs, where available)
bm_cols_present = {"bm_home", "bm_draw", "bm_away"}.issubset(df_all.columns)
if bm_cols_present:
    df_all["bm_predicted"] = (
        df_all[["bm_home", "bm_draw", "bm_away"]]
        .idxmax(axis=1)
        .map({"bm_home": "H", "bm_draw": "D", "bm_away": "A"})
    )
    df_all["bm_correct"] = df_all["bm_predicted"] == df_all["actual"]

df_all["confidence"] = df_all[["prob_home", "prob_draw", "prob_away"]].max(axis=1)

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------

st.sidebar.header("Filters")

seasons = sorted(df_all["season"].unique())
sel_season = st.sidebar.selectbox("Season", seasons, index=len(seasons) - 1)

available_models = sorted(df_all["model_version"].unique())
label_to_key = {MODEL_LABELS.get(m, m): m for m in available_models}
# Default to LASSO if present, otherwise first
default_label = MODEL_LABELS.get("tier7_lasso_v1", available_models[0])
if default_label not in label_to_key:
    default_label = list(label_to_key.keys())[0]
sel_label = st.sidebar.selectbox(
    "Model",
    list(label_to_key.keys()),
    index=list(label_to_key.keys()).index(default_label),
)
sel_model = label_to_key[sel_label]

all_teams = sorted(
    set(df_all["home_team"].unique()) | set(df_all["away_team"].unique())
)
sel_team = st.sidebar.selectbox("Team (optional)", ["All teams"] + all_teams)

sel_outcome = st.sidebar.radio(
    "Show predictions",
    ["All", "Correct only", "Incorrect only"],
    horizontal=True,
)

# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------

view = df_all[
    (df_all["season"] == sel_season) &
    (df_all["model_version"] == sel_model)
].copy()

if sel_team != "All teams":
    view = view[
        (view["home_team"] == sel_team) | (view["away_team"] == sel_team)
    ]

if sel_outcome == "Correct only":
    view = view[view["correct"]]
elif sel_outcome == "Incorrect only":
    view = view[~view["correct"]]

# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------

n_total      = len(view)
n_correct    = int(view["correct"].sum())
model_acc    = n_correct / n_total if n_total else 0.0

# Bookmaker accuracy on the same filtered matches
bm_acc_str = "—"
if bm_cols_present and "bm_correct" in view.columns:
    bm_n_correct = int(view["bm_correct"].sum())
    bm_acc       = bm_n_correct / n_total if n_total else 0.0
    bm_acc_str   = f"{bm_acc:.1%}"

delta_vs_bm = None
if bm_cols_present and "bm_correct" in view.columns and n_total:
    delta_vs_bm = f"{model_acc - bm_acc:+.1%} vs bookmaker"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Matches shown",    n_total)
c2.metric("Model correct",    n_correct)
c3.metric(
    "Model accuracy",
    f"{model_acc:.1%}",
    delta=delta_vs_bm,
    delta_color="normal",
)
c4.metric("Bookmaker accuracy", bm_acc_str)
c5.metric(
    "Avg confidence",
    f"{view['confidence'].mean():.1%}" if n_total else "—",
)

st.divider()

# ---------------------------------------------------------------------------
# Charts — accuracy by class and confidence histogram
# ---------------------------------------------------------------------------

if n_total:
    col_chart, col_conf = st.columns(2)

    with col_chart:
        class_acc = (
            view.groupby("actual")["correct"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "correct", "count": "total"})
            .assign(accuracy=lambda d: d["correct"] / d["total"])
            .reset_index()
        )
        class_acc["outcome"] = class_acc["actual"].map(OUTCOME_LABELS)
        fig = px.bar(
            class_acc,
            x="outcome",
            y="accuracy",
            color="outcome",
            color_discrete_map={
                "Home win": "#2563eb",
                "Draw":     "#64748b",
                "Away win": "#dc2626",
            },
            text=class_acc["accuracy"].map("{:.1%}".format),
            title=f"Accuracy by outcome — {sel_label}",
            labels={"outcome": "", "accuracy": "Accuracy"},
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, yaxis_tickformat=".0%", yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    with col_conf:
        fig2 = px.histogram(
            view,
            x="confidence",
            color="correct",
            color_discrete_map={True: "#16a34a", False: "#dc2626"},
            nbins=20,
            title="Confidence distribution (green = correct)",
            labels={"confidence": "Max predicted probability", "correct": "Correct?"},
            barmode="overlay",
            opacity=0.75,
        )
        fig2.update_layout(legend_title_text="Correct")
        st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
# Match-by-match predictions table
# ---------------------------------------------------------------------------

st.subheader(f"Match predictions — {sel_label} — {sel_season} season")

if view.empty:
    st.info("No matches match the current filters.")
else:
    display = view[[
        "date", "matchday", "home_team", "away_team",
        "home_goals", "away_goals",
        "actual", "predicted", "correct",
        "prob_home", "prob_draw", "prob_away",
        "confidence",
        *(["bm_predicted", "bm_home", "bm_draw", "bm_away"] if bm_cols_present else []),
    ]].copy()

    display["date"]  = pd.to_datetime(display["date"]).dt.strftime("%d %b %Y")
    display["score"] = (
        display["home_goals"].astype(int).astype(str)
        + "–"
        + display["away_goals"].astype(int).astype(str)
    )
    display = display.drop(columns=["home_goals", "away_goals"])

    # Friendly column names
    rename_map = {
        "date":         "Date",
        "matchday":     "GW",
        "home_team":    "Home",
        "away_team":    "Away",
        "score":        "Score",
        "actual":       "Result",
        "predicted":    "Model",
        "correct":      "✓",
        "prob_home":    "P(H)",
        "prob_draw":    "P(D)",
        "prob_away":    "P(A)",
        "confidence":   "Confidence",
    }
    if bm_cols_present:
        rename_map.update({
            "bm_predicted": "BM pred",
            "bm_home":      "BM P(H)",
            "bm_draw":      "BM P(D)",
            "bm_away":      "BM P(A)",
        })
    display = display.rename(columns=rename_map)

    # Row colouring: green = correct, red = incorrect
    def _row_style(row):
        bg = "#dcfce7" if row["✓"] else "#fee2e2"
        return [f"background-color: {bg}"] * len(row)

    format_map: dict[str, str] = {
        "P(H)": "{:.3f}", "P(D)": "{:.3f}", "P(A)": "{:.3f}",
        "Confidence": "{:.1%}",
    }
    if bm_cols_present:
        format_map.update({"BM P(H)": "{:.3f}", "BM P(D)": "{:.3f}", "BM P(A)": "{:.3f}"})

    st.dataframe(
        display.style.apply(_row_style, axis=1).format(format_map),
        use_container_width=True,
        height=520,
    )

    # Quick download
    csv = view.to_csv(index=False).encode()
    st.download_button(
        "⬇ Download CSV",
        data=csv,
        file_name=f"predictions_{sel_model}_{sel_season}.csv",
        mime="text/csv",
    )
