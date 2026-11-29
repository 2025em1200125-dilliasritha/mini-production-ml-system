"""Single scoring code path shared by the REST API and the batch CLI (no training-serving skew)."""
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.heuristic import HEURISTIC_NAME, HEURISTIC_THRESHOLD, heuristic_score
from src.preprocessing import CONTINUOUS, FEATURES

log = logging.getLogger("churn.inference")
ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "churn_pipeline.joblib"


def load_bundle(path=ARTIFACT):
    """Return the model bundle, or None if the artifact is missing/corrupt (-> fallback mode)."""
    try:
        b = joblib.load(path)
        assert {"pipeline", "threshold", "model_name"} <= set(b)
        return b
    except Exception as exc:  # noqa: BLE001 - any failure must degrade, not crash
        log.error("model artifact failed integrity check: %s", exc)
        return None


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CONTINUOUS:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def risk_tier(p, thr):
    return np.where(p >= thr, "high", np.where(p >= thr / 2, "medium", "low"))


def score_frame(bundle, df: pd.DataFrame, force_fallback: bool = False) -> dict:
    """Vectorised scoring. Returns dict with proba, predicted, tier, model_used, used_fallback, reason."""
    reason = None
    if force_fallback:
        reason = "forced_degraded_mode"
    elif bundle is None:
        reason = "model_artifact_unavailable"
    else:
        try:
            p = bundle["pipeline"].predict_proba(prepare(df))[:, 1]
            if not np.isfinite(p).all():
                raise ValueError("non-finite model output")
            thr = float(bundle["threshold"])
            return {"proba": p, "predicted": p >= thr, "tier": risk_tier(p, thr),
                    "model_used": bundle["model_name"], "used_fallback": False, "reason": None}
        except Exception as exc:  # noqa: BLE001
            reason = f"scoring_error:{type(exc).__name__}"
            log.exception("model scoring failed; using heuristic fallback")
    p = heuristic_score(df)
    return {"proba": p, "predicted": p >= HEURISTIC_THRESHOLD, "tier": risk_tier(p, HEURISTIC_THRESHOLD),
            "model_used": HEURISTIC_NAME, "used_fallback": True, "reason": reason}
