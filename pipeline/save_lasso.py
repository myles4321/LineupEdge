"""
Save the LASSO logistic-regression model to disk for live inference.

Trains on ALL three seasons (2022+2023+2024) — the full labeled dataset —
then saves the fitted sklearn Pipeline and the active feature list.

Outputs:
    models/artifacts/lasso_live.joblib   — fitted sklearn Pipeline
    models/artifacts/lasso_live_meta.json — active features + training info

Usage:
    python pipeline/save_lasso.py
"""

import json
import logging
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from models.split import FEATURE_COLS, LABEL_ORDER, load_splits

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ARTIFACTS_DIR = pathlib.Path(__file__).parent.parent / "models" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "lasso_live.joblib"
META_PATH  = ARTIFACTS_DIR / "lasso_live_meta.json"

# LASSO hyper-parameter tuned during the tournament (C=0.1 was best on 2023 val)
LASSO_C = 0.1


def _build_pipeline(n_features: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale",  StandardScaler()),
        ("clf",    LogisticRegression(
            penalty="l1",
            C=LASSO_C,
            solver="saga",
            multi_class="ovr",
            max_iter=1000,
            random_state=42,
        )),
    ])


def main() -> None:
    logger.info("Loading tier-1 feature splits...")
    train, val, test = load_splits()

    # Combine all three seasons — maximum labeled data for live inference
    full = pd.concat([train, val, test], ignore_index=True)
    X_full = full[FEATURE_COLS].copy()
    y_full = full["result"].values  # 'H', 'D', 'A' strings

    # Drop any feature that is 100% null across the full dataset (e.g. xG)
    null_rate    = X_full.isnull().mean()
    active_cols  = [c for c in X_full.columns if null_rate[c] < 1.0]
    dropped_cols = [c for c in X_full.columns if null_rate[c] >= 1.0]
    if dropped_cols:
        logger.info("Dropping 100%%-null features: %s", dropped_cols)

    X_active = X_full[active_cols]
    n_active = len(active_cols)
    logger.info("Training LASSO on %d samples × %d features (C=%.2f)...",
                len(X_active), n_active, LASSO_C)

    pipeline = _build_pipeline(n_active)
    pipeline.fit(X_active, y_full)

    # Identify which features the LASSO drove to zero (all OVR classifiers)
    coef       = pipeline["clf"].coef_  # shape: (n_classes, n_features)
    zero_mask  = np.all(np.abs(coef) < 1e-10, axis=0)
    zero_feats = [active_cols[i] for i, z in enumerate(zero_mask) if z]
    logger.info("LASSO zeroed %d/%d features.", len(zero_feats), n_active)

    # Persist model
    joblib.dump(pipeline, MODEL_PATH)
    logger.info("Model saved → %s", MODEL_PATH)

    # Persist metadata
    meta = {
        "active_features": active_cols,
        "dropped_features": dropped_cols,
        "zeroed_features": zero_feats,
        "label_order": LABEL_ORDER,
        "n_train_samples": len(X_active),
        "lasso_c": LASSO_C,
        "trained_on_seasons": [2022, 2023, 2024],
    }
    META_PATH.write_text(json.dumps(meta, indent=2))
    logger.info("Metadata saved → %s", META_PATH)
    logger.info("Done.")


if __name__ == "__main__":
    main()
