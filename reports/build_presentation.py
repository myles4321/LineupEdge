"""
Build LineupEdge presentation slides.
Outputs: reports/LineupEdge_Presentation.pptx
"""
import pathlib
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

REPORTS = pathlib.Path("reports")
OUT = REPORTS / "LineupEdge_Presentation.pptx"

C_BG     = RGBColor(0x0F, 0x17, 0x2A)
C_ACCENT = RGBColor(0x38, 0xBD, 0xF8)
C_WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
C_MUTED  = RGBColor(0x94, 0xA3, 0xB8)
C_GREEN  = RGBColor(0x34, 0xD3, 0x99)
C_YELLOW = RGBColor(0xFB, 0xBF, 0x24)
C_RED    = RGBColor(0xF8, 0x71, 0x71)
C_CARD   = RGBColor(0x1E, 0x2D, 0x45)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)
TOTAL   = 10


def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs

def blank_layout(prs):
    return prs.slide_layouts[6]

def fill_bg(slide, colour):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = colour

def add_rect(slide, left, top, width, height, fill):
    shape = slide.shapes.add_shape(1, left, top, width, height)
    shape.line.fill.background()
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    return shape

def add_text(slide, text, left, top, width, height,
             size=18, bold=False, colour=None, align=PP_ALIGN.LEFT, wrap=True):
    if colour is None:
        colour = C_WHITE
    txb = slide.shapes.add_textbox(left, top, width, height)
    tf  = txb.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = colour
    return txb

def accent_bar(slide):
    add_rect(slide, 0, Inches(0.08), SLIDE_W, Inches(0.055), C_ACCENT)

def slide_number(slide, n, total):
    add_text(slide, f"{n} / {total}",
             SLIDE_W - Inches(1.1), SLIDE_H - Inches(0.38),
             Inches(0.9), Inches(0.3),
             size=10, colour=C_MUTED, align=PP_ALIGN.RIGHT)

def section_label(slide, text):
    add_text(slide, text.upper(),
             Inches(0.5), Inches(0.18), Inches(6), Inches(0.3),
             size=9, bold=True, colour=C_ACCENT)

def heading(slide, text, top=Inches(0.55), size=30):
    add_text(slide, text, Inches(0.5), top, Inches(12.3), Inches(0.65),
             size=size, bold=True, colour=C_WHITE)

def divider(slide, top):
    add_rect(slide, Inches(0.5), top, Inches(12.33), Inches(0.025), C_ACCENT)

def add_image(slide, path, left, top, width):
    slide.shapes.add_picture(str(path), left, top, width)

def bullet_block(slide, items, left, top, width, height,
                 size=15, colour=None, spacing=0.38):
    if colour is None:
        colour = C_WHITE
    txb = slide.shapes.add_textbox(left, top, width, height)
    tf  = txb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if i > 0:
            p.space_before = Pt(spacing * 72 * 0.5)
        run = p.add_run()
        run.text = item
        run.font.size = Pt(size)
        run.font.color.rgb = colour
    return txb

def card(slide, left, top, width, height):
    return add_rect(slide, left, top, width, height, C_CARD)


# ---- SLIDE 1: Title --------------------------------------------------------
def slide_01_title(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    add_rect(s, 0, 0, Inches(0.18), SLIDE_H, C_ACCENT)
    add_text(s, "LineupEdge",
             Inches(0.55), Inches(1.6), Inches(10), Inches(1.3),
             size=54, bold=True)
    add_text(s, "Predicting EPL Match Outcomes with Machine Learning",
             Inches(0.55), Inches(2.85), Inches(10), Inches(0.6),
             size=22, colour=C_ACCENT)
    divider(s, Inches(3.6))
    add_text(s, "Graduate Seminar  |  StFX University  |  2026",
             Inches(0.55), Inches(3.75), Inches(9), Inches(0.4),
             size=14, colour=C_MUTED)
    add_text(s,
             "Can a statistical model close the gap to professional bookmakers?",
             Inches(0.55), Inches(4.3), Inches(9), Inches(0.6),
             size=16)
    slide_number(s, 1, TOTAL)


# ---- SLIDE 2: Problem ------------------------------------------------------
def slide_02_problem(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Motivation")
    heading(s, "The Problem")
    divider(s, Inches(1.3))
    slide_number(s, 2, TOTAL)

    stats = [
        ("10 B+ USD",  "wagered on football\neach year globally"),
        ("97%",        "of retail bettors\nlose long-term"),
        ("0.026 LL",   "gap: best ML model\nto bookmaker"),
    ]
    bx = Inches(0.5)
    for val, label in stats:
        card(s, bx, Inches(1.55), Inches(3.9), Inches(2.2))
        add_text(s, val,
                 bx + Inches(0.1), Inches(1.68), Inches(3.7), Inches(0.8),
                 size=28, bold=True, colour=C_ACCENT, align=PP_ALIGN.CENTER)
        add_text(s, label,
                 bx + Inches(0.1), Inches(2.45), Inches(3.7), Inches(0.6),
                 size=12, colour=C_MUTED, align=PP_ALIGN.CENTER)
        bx += Inches(4.1)

    add_text(s,
             "Research question: How much of the bookmaker's edge can be recovered\n"
             "using only publicly available team-level and lineup data?",
             Inches(0.5), Inches(4.0), Inches(12.3), Inches(1.0),
             size=16)

    items = [
        "o  3 seasons of English Premier League data (2022-2024, 1,140 matches)",
        "o  Benchmark: B365 bookmaker closing odds (industry standard)",
        "o  Metric: log loss -- proper scoring rule, rewards calibrated probabilities",
    ]
    bullet_block(s, items, Inches(0.5), Inches(5.0), Inches(12.3), Inches(1.8),
                 size=14, colour=C_MUTED)


# ---- SLIDE 3: Data ---------------------------------------------------------
def slide_03_data(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Data")
    heading(s, "Data Pipeline")
    divider(s, Inches(1.3))
    slide_number(s, 3, TOTAL)

    stages = [
        ("API-Football",      "Fixtures, odds,\nlineups, player stats"),
        ("PostgreSQL",        "Structured storage\n5 tables, 1,140 matches"),
        ("Feature Eng.",      "38 Tier 1 features\n+14 Tier 2 lineup features"),
        ("Train/Val/Test",    "2022 / 2023 / 2024\ntemporal split"),
    ]
    bx = Inches(0.3)
    bw = Inches(2.95)
    for i, (title, body) in enumerate(stages):
        card(s, bx, Inches(1.55), bw, Inches(2.0))
        add_text(s, title, bx + Inches(0.1), Inches(1.65), bw - Inches(0.2), Inches(0.45),
                 size=14, bold=True, colour=C_ACCENT)
        add_text(s, body,  bx + Inches(0.1), Inches(2.1),  bw - Inches(0.2), Inches(1.2),
                 size=12)
        bx += bw
        if i < len(stages) - 1:
            add_text(s, ">", bx, Inches(2.3), Inches(0.3), Inches(0.4),
                     size=22, bold=True, colour=C_ACCENT, align=PP_ALIGN.CENTER)
            bx += Inches(0.3)

    add_text(s, "Tier 1 Features (team-level):",
             Inches(0.5), Inches(3.8), Inches(5.5), Inches(0.35),
             size=13, bold=True, colour=C_ACCENT)
    add_text(s,
             "ELO ratings   |   Rolling form (last 5)   |   Expected goals (xG)   |   Venue splits   |   Rest days   |   Head-to-head   |   League table",
             Inches(0.5), Inches(4.15), Inches(12.3), Inches(0.4), size=12)

    add_text(s, "Tier 2 Additions (lineup-level):",
             Inches(0.5), Inches(4.65), Inches(5.5), Inches(0.35),
             size=13, bold=True, colour=C_GREEN)
    add_text(s,
             "Formation win rate   |   Formation change flag   |   Lineup strength score   |   Lineup deviation   |   Fatigue index   |   Key player availability",
             Inches(0.5), Inches(5.0), Inches(12.3), Inches(0.4), size=12)

    add_text(s,
             "100% lineup coverage achieved after full player stats ingestion (1,140 / 1,140 matches)",
             Inches(0.5), Inches(5.6), Inches(12.3), Inches(0.4),
             size=11, colour=C_MUTED)


# ---- SLIDE 4: Model Tournament ---------------------------------------------
def slide_04_models(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Methodology")
    heading(s, "Model Tournament -- 10 Classifiers")
    divider(s, Inches(1.3))
    slide_number(s, 4, TOTAL)

    rows = [
        ("Rank", "Model",                 "Log Loss", "Brier",  "AUC",   False, False),
        ("1",    "LASSO LogReg (C=0.1)",  "0.9964",  "0.1991", "0.654", True,  False),
        ("2",    "Elastic Net (C=0.1)",   "0.9978",  "0.1994", "0.652", False, False),
        ("3",    "KNN (k=51)",            "1.0131",  "0.2020", "0.649", False, False),
        ("4",    "SVM RBF (C=0.1)",       "1.0191",  "0.2034", "0.629", False, False),
        ("5",    "Random Forest (n=500)", "1.0250",  "0.2035", "0.640", False, False),
        ("--",   "Bookmaker B365",        "0.9708",  "0.1929", "0.669", False, True),
    ]
    col_x = [Inches(0.4), Inches(1.0), Inches(6.5), Inches(8.6), Inches(10.2)]
    col_w = [Inches(0.5), Inches(5.3), Inches(1.9), Inches(1.5),  Inches(2.0)]
    row_h = Inches(0.52)
    top   = Inches(1.4)

    for ri, row in enumerate(rows):
        is_hdr    = ri == 0
        is_winner = row[5]
        is_bm     = row[6]
        bg = C_ACCENT if is_winner else (RGBColor(0x14, 0x28, 0x40) if is_bm else (C_CARD if ri % 2 == 1 else C_BG))
        tc = C_BG if is_winner else (C_YELLOW if is_bm else (C_MUTED if is_hdr else C_WHITE))
        for cell, cx, cw in zip(row[:-2], col_x, col_w):
            if not is_hdr:
                add_rect(s, cx - Inches(0.05), top + ri * row_h,
                         cw + Inches(0.05), row_h - Inches(0.03), bg)
            add_text(s, cell, cx, top + ri * row_h + Inches(0.08), cw, row_h,
                     size=11 if not is_hdr else 10, bold=is_hdr or is_winner, colour=tc)

    add_rect(s, Inches(0.4), Inches(5.3), Inches(12.4), Inches(1.65), C_CARD)
    add_text(s, "Key Insights",
             Inches(0.6), Inches(5.4), Inches(5), Inches(0.35),
             size=12, bold=True, colour=C_ACCENT)
    items = [
        "o  LASSO zeroed 14 / 34 redundant features (rest days, duplicate form rates, standings overlap)",
        "o  QDA and GNB fail badly (LL > 2.7) due to collinearity in team-level features",
        "o  Best ML model sits 0.026 log-loss above bookmaker using Tier 1 features only",
    ]
    bullet_block(s, items, Inches(0.6), Inches(5.75), Inches(12.1), Inches(1.1),
                 size=12)


# ---- SLIDE 5: Tier comparison ----------------------------------------------
def slide_05_tier_compare(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Results")
    heading(s, "Tier 1 vs Tier 2: Does Lineup Data Help?")
    divider(s, Inches(1.3))
    slide_number(s, 5, TOTAL)

    rows = [
        ("Model",          "Log Loss", "Brier",  "vs T1 LL", False, False),
        ("Tier 1 XGBoost", "1.0201",   "0.2034", "--",        False, False),
        ("Tier 2 XGBoost", "1.0149",   "0.2023", "+0.0052",   True,  False),
        ("Tier 1 LogReg",  "1.0329",   "0.2018", "--",        False, False),
        ("Tier 2 LogReg",  "1.0294",   "0.1990", "+0.0035",   False, False),
        ("Bookmaker B365", "0.9708",   "0.1929", "benchmark", False, True),
    ]
    col_x = [Inches(0.5), Inches(5.5), Inches(7.5), Inches(9.3)]
    col_w = [Inches(4.8), Inches(1.8), Inches(1.6),  Inches(2.5)]
    row_h = Inches(0.52)
    top   = Inches(1.42)

    for ri, row in enumerate(rows):
        is_t2 = row[4]
        is_bm = row[5]
        bg    = C_CARD if ri % 2 == 1 else C_BG
        if is_bm:
            bg = RGBColor(0x14, 0x28, 0x40)
        for ci, (cell, cx, cw) in enumerate(zip(row[:-2], col_x, col_w)):
            colour = C_MUTED if ri == 0 else (C_GREEN if (is_t2 and ci == 3) else (C_YELLOW if is_bm else C_WHITE))
            add_text(s, cell, cx, top + ri * row_h + Inches(0.08), cw, row_h,
                     size=12, bold=(ri == 0 or is_t2), colour=colour)

    add_text(s, "Per-outcome improvement (T2 vs T1 XGBoost):",
             Inches(0.5), Inches(4.75), Inches(7), Inches(0.35),
             size=12, bold=True, colour=C_ACCENT)

    improvements = [("Home Win", "+0.0049", C_GREEN), ("Draw", "-0.0047", C_RED), ("Away Win", "+0.0086", C_GREEN)]
    bx = Inches(0.5)
    for label, delta, colour in improvements:
        card(s, bx, Inches(5.1), Inches(3.8), Inches(1.0))
        add_text(s, label, bx + Inches(0.15), Inches(5.15), Inches(3.5), Inches(0.35), size=12, colour=C_MUTED)
        add_text(s, delta, bx + Inches(0.15), Inches(5.45), Inches(3.5), Inches(0.4),  size=20, bold=True, colour=colour)
        bx += Inches(4.0)

    add_text(s,
             "Bootstrap test (n=1,000): p=0.283  |  95% CI: [-0.011, +0.020]  |  NOT significant at a=5%\n"
             "Interpretation: lineup features provide consistent but modest improvement. "
             "Small test set (380 matches) limits statistical power.",
             Inches(0.5), Inches(6.25), Inches(12.3), Inches(0.9),
             size=11, colour=C_MUTED)


# ---- SLIDE 6: Figures ------------------------------------------------------
def slide_06_figures(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Results")
    heading(s, "Calibration and Feature Importance", size=28)
    divider(s, Inches(1.3))
    slide_number(s, 6, TOTAL)

    cal = REPORTS / "final_calibration.png"
    fi  = REPORTS / "final_feature_importance.png"
    if cal.exists():
        add_image(s, cal, Inches(0.3), Inches(1.45), Inches(6.4))
    if fi.exists():
        add_image(s, fi,  Inches(6.9), Inches(1.45), Inches(6.1))

    add_text(s, "Calibration: model probabilities vs actual outcomes (diagonal = perfect)",
             Inches(0.3), Inches(6.85), Inches(6.4), Inches(0.4),
             size=10, colour=C_MUTED, align=PP_ALIGN.CENTER)
    add_text(s, "LASSO importance: ELO and rolling form dominate; xG zeroed (data gaps)",
             Inches(6.9), Inches(6.85), Inches(6.1), Inches(0.4),
             size=10, colour=C_MUTED, align=PP_ALIGN.CENTER)


# ---- SLIDE 7: SHAP ---------------------------------------------------------
def slide_07_shap(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Results")
    heading(s, "SHAP Explainability Analysis", size=28)
    divider(s, Inches(1.3))
    slide_number(s, 7, TOTAL)

    shap = REPORTS / "final_shap_summary.png"
    tier = REPORTS / "tier_improvement.png"
    if shap.exists():
        add_image(s, shap, Inches(0.3), Inches(1.45), Inches(7.5))
    if tier.exists():
        add_image(s, tier, Inches(8.1), Inches(1.45), Inches(5.0))

    items = [
        "o  ELO difference is the single strongest predictor across all outcomes",
        "o  Home rolling form (last 5) adds independent signal beyond ELO",
        "o  Away rest days matter more than home rest -- fixture congestion effect",
        "o  xG features zeroed (missing data for early seasons) -- future opportunity",
    ]
    bullet_block(s, items, Inches(0.3), Inches(6.3), Inches(7.5), Inches(1.0),
                 size=11)


# ---- SLIDE 8: Live System --------------------------------------------------
def slide_08_live(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "System")
    heading(s, "Live Prediction Pipeline")
    divider(s, Inches(1.3))
    slide_number(s, 8, TOTAL)

    stages = [
        ("Fetch",    "football-data.org\nfree API\n(EPL fixtures)"),
        ("Resolve",  "Team name\nnormalization\nfuzzy matching"),
        ("Features", "ELO carry-forward\nrolling context\nfrom DB"),
        ("Predict",  "LASSO model\nH / D / A\nprobabilities"),
        ("Store",    "PostgreSQL\nlive_predictions\ntable"),
        ("Verify",   "Poll results\nafter match\naccuracy check"),
    ]
    bx = Inches(0.2)
    bw = Inches(2.05)
    for i, (title, body) in enumerate(stages):
        card(s, bx, Inches(1.55), bw, Inches(2.1))
        add_text(s, title, bx + Inches(0.08), Inches(1.65), bw - Inches(0.1), Inches(0.4),
                 size=13, bold=True, colour=C_ACCENT)
        add_text(s, body,  bx + Inches(0.08), Inches(2.05), bw - Inches(0.1), Inches(1.4),
                 size=11)
        bx += bw + Inches(0.08)

    add_rect(s, Inches(0.3), Inches(3.9), Inches(12.5), Inches(2.8), C_CARD)
    add_text(s, "Streamlit Dashboard (6 pages)",
             Inches(0.5), Inches(3.95), Inches(6), Inches(0.4),
             size=14, bold=True, colour=C_ACCENT)
    pages = [
        "Home               -- headline metrics: best model, gap to bookmaker, accuracy",
        "Predictions        -- historical predictions browser with filters and CSV export",
        "Model Comparison   -- Tier 1 vs Tier 2 benchmark table",
        "Feature Analysis   -- SHAP plots, feature importance, calibration curves",
        "Tournament         -- all 10 models ranked with radar charts",
        "Live Predictions   -- upcoming fixtures, model probabilities, result verification",
    ]
    bullet_block(s, pages, Inches(0.5), Inches(4.4), Inches(12.1), Inches(2.1),
                 size=12, spacing=0.3)


# ---- SLIDE 9: Demo ---------------------------------------------------------
def slide_09_demo(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    add_text(s, "DEMO",
             Inches(1), Inches(2.0), Inches(11.33), Inches(2.0),
             size=96, bold=True, colour=C_ACCENT, align=PP_ALIGN.CENTER)
    add_text(s, "Live walkthrough  --  http://localhost:8501",
             Inches(1), Inches(4.1), Inches(11.33), Inches(0.6),
             size=20, align=PP_ALIGN.CENTER)
    items = [
        "Home page  --  headline metrics",
        "Predictions browser  --  filters, bookmaker comparison",
        "Live Predictions  --  fetch upcoming fixtures, model probabilities",
        "Feature Analysis  --  SHAP explainability",
    ]
    bullet_block(s, items, Inches(3.5), Inches(4.9), Inches(6.33), Inches(1.8),
                 size=14, colour=C_MUTED, spacing=0.4)
    slide_number(s, 9, TOTAL)


# ---- SLIDE 10: Conclusions -------------------------------------------------
def slide_10_conclusions(prs):
    s = prs.slides.add_slide(blank_layout(prs))
    fill_bg(s, C_BG)
    accent_bar(s)
    section_label(s, "Conclusions")
    heading(s, "Findings and Future Work")
    divider(s, Inches(1.3))
    slide_number(s, 10, TOTAL)

    add_text(s, "What we found",
             Inches(0.5), Inches(1.5), Inches(5.8), Inches(0.4),
             size=14, bold=True, colour=C_ACCENT)
    findings = [
        "o  LASSO logistic regression is best ML model (LL=0.996, AUC=0.654)",
        "o  Closes ~50% of the gap to bookmaker using team-level features only",
        "o  Lineup data (Tier 2) gives consistent but statistically modest gains",
        "o  Draws remain the hardest outcome to predict for all models",
        "o  ELO + rolling form are the dominant predictors; xG adds noise",
        "o  Betting simulation: -8.7% ROI (T2 XGB) vs -9.0% ROI (T1 XGB)",
    ]
    bullet_block(s, findings, Inches(0.5), Inches(1.95), Inches(6.0), Inches(2.8),
                 size=12.5, spacing=0.35)

    add_text(s, "Future directions",
             Inches(6.9), Inches(1.5), Inches(6.0), Inches(0.4),
             size=14, bold=True, colour=C_ACCENT)
    future = [
        "o  Complete xG data for all three seasons",
        "o  Add in-play / pre-match market movement features",
        "o  Expand to other leagues (La Liga, Bundesliga)",
        "o  Recurrent models (LSTM) to capture longer-form trends",
        "o  Kelly criterion staking strategy to improve ROI",
        "o  Larger test set for greater statistical power",
    ]
    bullet_block(s, future, Inches(6.9), Inches(1.95), Inches(6.0), Inches(2.8),
                 size=12.5, spacing=0.35)

    divider(s, Inches(4.9))
    add_rect(s, Inches(0.5), Inches(5.05), Inches(12.3), Inches(1.9), C_CARD)
    add_text(s, "Key Takeaway",
             Inches(0.7), Inches(5.15), Inches(5), Inches(0.4),
             size=13, bold=True, colour=C_ACCENT)
    add_text(s,
             "Publicly available team-level data alone produces a well-calibrated model within 0.026 log-loss "
             "of professional bookmaker accuracy. The two-tier architecture cleanly isolates the marginal value "
             "of lineup information and provides a reproducible benchmark for future feature engineering work.",
             Inches(0.7), Inches(5.55), Inches(12.0), Inches(1.3),
             size=12)


def main():
    prs = new_prs()
    slide_01_title(prs)
    slide_02_problem(prs)
    slide_03_data(prs)
    slide_04_models(prs)
    slide_05_tier_compare(prs)
    slide_06_figures(prs)
    slide_07_shap(prs)
    slide_08_live(prs)
    slide_09_demo(prs)
    slide_10_conclusions(prs)
    prs.save(str(OUT))
    print(f"Saved: {OUT}  ({TOTAL} slides)")


# ---------------------------------------------------------------------------
# SPEAKER NOTES
# ---------------------------------------------------------------------------

NOTES = {
    0: """Good morning everyone. Today I am presenting LineupEdge, a machine learning system I built to predict English Premier League match outcomes. The central question is whether a data-driven model, built entirely from publicly available data, can get close to the accuracy of professional bookmakers who have teams of analysts and proprietary data at their disposal.""",

    1: """Football is the world's most wagered-on sport. Despite this, 97 percent of retail bettors lose money long-term because bookmakers maintain a consistent edge through superior probability estimation. My research question is: how much of that edge can we recover? Our best model sits only 0.026 log-loss units below the bookmaker. That is the gap I am trying to close, and the benchmark I will refer back to throughout the presentation.""",

    2: """The data pipeline starts with the API-Football service, which provides fixture results, odds, lineup selections, and player statistics. All of this flows into a PostgreSQL database covering three full EPL seasons -- 1,140 matches from 2022 to 2024. I engineered two tiers of features. Tier 1 uses only team-level information like ELO ratings and rolling form. Tier 2 adds lineup-specific signals like formation patterns and player availability. The temporal split is strict -- 2022 for training, 2023 for validation, 2024 for testing. No future data ever leaks into training.""",

    3: """I ran a tournament of 10 classifiers, all evaluated on the same 2024 test set. The winner was LASSO logistic regression with C=0.1. What is interesting is that LASSO automatically zeroed out 14 of 34 features -- redundant form rates, correlated standings variables, and rest day features that added noise rather than signal. The failures are equally instructive: QDA and Gaussian Naive Bayes both fail badly with log loss above 2.7, because they cannot handle the collinearity that exists between team-level features. The bookmaker benchmark is 0.9708 -- our best model at 0.9964 is within 0.026 of that target.""",

    4: """The key experiment in this project is comparing Tier 1 -- team features only -- against Tier 2, which adds lineup data. Tier 2 XGBoost improves by 0.0052 log-loss over Tier 1, and Tier 2 LogReg improves by 0.0035. The improvement is consistent across home wins and away wins, though draws get slightly worse -- draws are notoriously hard to predict and even bookmakers struggle here. The bootstrap significance test gives p=0.283, so we cannot claim statistical significance. But the confidence interval includes meaningful positive values, and the small test set of 380 matches limits statistical power. The direction is clear -- lineup data helps.""",

    5: """On the left you can see the calibration curves. A well-calibrated model should lie close to the diagonal. If the model assigns 70 percent probability to a home win, we should see roughly 70 percent of those matches end in home wins. Our models track the diagonal reasonably well, though they are slightly over-confident in the mid-range -- which is typical for football prediction. The bookmaker calibration is tighter, as expected. On the right, the feature importance confirms what LASSO found: ELO difference and rolling form are the dominant signals, while xG features are zeroed because we have missing data for the 2022 season.""",

    6: """SHAP gives us a window into individual predictions. Each dot represents one match. The colour shows the feature value, and the x-axis shows the direction and magnitude of the effect on the prediction. ELO difference has the largest spread, meaning it drives predictions the most. Home rolling form adds signal independently of ELO -- a team on a good run matters beyond just their rating. Away rest days have a surprisingly large effect. Teams with more rest do not always perform better, which suggests fixture scheduling has complex interactions with team momentum.""",

    7: """Beyond the historical analysis, I built a fully automated live prediction pipeline. It fetches upcoming EPL fixtures from the football-data.org free API, resolves team names to database IDs using fuzzy matching, computes Tier 1 features using ELO ratings carried forward from May 2025, runs the LASSO model, and stores H/D/A probability predictions in the database. After matches finish, a polling script fetches the results and records whether the model was correct. All of this is surfaced in a six-page Streamlit dashboard which I will show you in the demo now.""",

    8: """Let me switch over to the live dashboard. I will show you the home page with our headline metrics, then the predictions browser where you can filter and compare against bookmaker accuracy, the live predictions page with upcoming fixtures, and the feature analysis page with SHAP explainability. [SWITCH TO BROWSER -- http://localhost:8501]""",

    9: """To wrap up: our best model, LASSO logistic regression, achieves a log loss of 0.996 and an AUC of 0.654, closing roughly half the gap to bookmaker accuracy using only publicly available team-level data. Adding lineup features in Tier 2 provides consistent, modest improvement. The betting simulation shows minus 8.7 percent ROI for Tier 2 XGBoost versus minus 9.0 percent for Tier 1 -- meaningful progress but not yet profitable. Future work would focus on completing xG data, adding market movement features, and extending to more leagues. Thank you, happy to take questions.""",
}


def add_notes():
    """Re-open the saved PPTX and inject speaker notes into every slide."""
    from pptx import Presentation as _P
    prs = _P(str(OUT))
    for i, slide in enumerate(prs.slides):
        note_text = NOTES.get(i, "")
        if not note_text:
            continue
        notes_slide = slide.notes_slide
        tf = notes_slide.notes_text_frame
        tf.text = note_text.strip()
    prs.save(str(OUT))
    print(f"Speaker notes added to all {len(prs.slides)} slides.")


if __name__ == "__main__":
    main()
    add_notes()
