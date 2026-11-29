"""Interpretable rule-based score: used as (a) the baseline model and (b) the runtime fallback."""
import numpy as np
import pandas as pd

HEURISTIC_THRESHOLD = 0.45
HEURISTIC_NAME = "heuristic-fallback-v1"


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    """score = clip(0.08 + 0.14*MtM + 0.16*min(fail,3) + 0.07*min(tickets,4)
                    + 0.12*[days_since_login>=14] + 0.08*[tenure<=4], 0.01, 0.95)
    Missing / non-numeric values contribute 0 (never raises)."""
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    fail = num("payment_failures_90d").fillna(0).clip(0, 3)
    tick = num("support_tickets_30d").fillna(0).clip(0, 4)
    inactive = (num("days_since_last_login") >= 14).astype(float)
    new = (num("tenure_months") <= 4).astype(float)
    mtm = (df["contract_type"].astype(str) == "Month-to-Month").astype(float)
    s = 0.08 + 0.14 * mtm + 0.16 * fail + 0.07 * tick + 0.12 * inactive + 0.08 * new
    return np.clip(s.to_numpy(dtype=float), 0.01, 0.95)
