# LineupEdge - Demo Script

> Speed through each page. One or two sentences per point max.
> Sidebar pages in order: Home, Predictions, Calibration, Feature Importance, Model Tournament, Explainability, Live Predictions

---

## Page 1 - Home

> *Navigate to http://localhost:8501*

"This is the home page - project overview and key results."

- Point to season splits at the top - "trained on 2022, validated on 2023, tested on 2024 - strict temporal split, no data leakage"
- Scroll to **Tier 1** section - "this is our team-level model on 380 test matches. The bookmaker benchmark is **0.9708** log loss"
- Point to Tier 1 numbers - "our XGBoost sits at **1.0201** - about 0.05 behind the bookmaker with team features only"
- Scroll to **Tier 2** - "adding lineup data brings us to **1.0149** - a 0.0052 improvement"
- Point to Significant improvement: **No** - "not statistically significant yet due to small test set, but the direction is consistent"

---

## Page 2 - Predictions

> *Click Predictions in the sidebar*

"This is the predictions browser - every model prediction vs the actual result."

- Leave filter on **All** - point to metrics: "380 matches, **52.6% model accuracy** vs **53.9% bookmaker** - we're 1.3 percentage points behind"
- Point to the table - "each row shows the model probabilities, the bookmaker implied probabilities, and the actual result side by side"
- "You can filter by team, outcome type, or just show incorrect predictions"
- Click the CSV download button - "everything is exportable"

---

## Page 3 - Calibration

> *Click Calibration in the sidebar*

"This checks whether our probabilities are honest."

- "A perfectly calibrated model sits on the diagonal - when it says 70% chance of a home win, 70% of those matches should actually be home wins"
- Point to the curves - "our models track the diagonal reasonably well, slight over-confidence in the mid-range which is typical for football"
- Point to the per-class log loss table - "draws are hardest to predict for every model, including the bookmaker"

---

## Page 4 - Feature Importance

> *Click Feature Importance in the sidebar*

"This shows what the model is actually using to make decisions."

- "XGBoost feature importances from the Tier 1 model, ranked by gain"
- Point to the top features - "ELO ratings and rolling form dominate - teams with better ratings and recent form win more"
- Point to any xG features near the bottom - "expected goals features score low because we have missing data for the 2022 season - that is a future improvement"
- Point to the ranking table below the chart for the full list

---

## Page 5 - Model Tournament

> *Click Model Tournament in the sidebar*

"We ran 10 different classifiers and ranked them all on the same test set."

- Point to the Rankings tab - "LASSO logistic regression wins, log loss 0.9964"
- Point to the red bookmaker line in the Charts tab - "everything to the right is worse than the bookmaker - this is the target"
- "LASSO wins because regularisation automatically zeros out 14 redundant features"
- "QDA and Gaussian Naive Bayes both fail badly - log loss above 2.7 - they cannot handle the collinearity between features"

---

## Page 6 - Explainability

> *Click Explainability in the sidebar*

"This is the SHAP analysis - explaining individual predictions."

- Point to SHAP feature importance - "ELO difference has the widest spread, meaning it drives predictions the most across all matches"
- "Home rolling form adds its own independent signal on top of ELO - momentum matters"
- Scroll to illustrative match predictions - "these are real matches with a breakdown of exactly why the model predicted what it did"
- Scroll to Team Clustering - "K-Means clusters teams by playing style and strength"

---

## Page 7 - Live Predictions

> *Click Live Predictions in the sidebar*

"This is the live pipeline - fully automated end to end."

- Click **Fetch upcoming matches** - "this hits the football-data.org API, pulls the next EPL fixtures, computes features, and runs the LASSO model"
- Show the upcoming fixtures that load - "each gets H/D/A probabilities"
- Scroll to Results section - "after matches finish, Poll results fetches the actual scores and marks each prediction correct or incorrect"
- Point to the accuracy metric at the top - "this updates in real time as results come in"

---

> *Close demo, return to slides*
