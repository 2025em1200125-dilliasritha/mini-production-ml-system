"""Feature / score drift monitor: reference = TRAIN window, current = each monthly window.

Statuses (per feature):  CRITICAL  PSI >= 0.25
                         WARNING   PSI >= 0.10  OR  (KS p < 0.005 AND KS statistic >= 0.10)
                         NOMINAL   otherwise
(The KS effect-size guard stops tiny shifts from alarming merely because n is large.)
Retraining is recommended when the latest TWO windows are both CRITICAL (any feature or the
model-score distribution). WARNING in the latest window only notifies the owning team.

Run: python -m src.drift_monitor   -> reports/drift_report.csv, reports/drift_summary.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.data_pipeline import load_data, temporal_split
from src.preprocessing import CATEGORICAL, CONTINUOUS, DATE_COL, FEATURES

ROOT = Path(__file__).resolve().parents[1]
PSI_WARN, PSI_CRIT, KS_P, KS_D = 0.10, 0.25, 0.005, 0.10
EPS = 1e-4


def psi_numeric(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, EPS, None), np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref, cur):
    levels = sorted(set(ref.dropna()) | set(cur.dropna()))
    r = ref.value_counts(normalize=True).reindex(levels).fillna(0).clip(lower=EPS)
    c = cur.value_counts(normalize=True).reindex(levels).fillna(0).clip(lower=EPS)
    return float(((c - r) * np.log(c / r)).sum())


def status(psi, ks_stat=None, ks_p=None):
    if psi >= PSI_CRIT:
        return "CRITICAL"
    if psi >= PSI_WARN or (ks_p is not None and ks_p < KS_P and ks_stat >= KS_D):
        return "WARNING"
    return "NOMINAL"


def compare(ref: pd.DataFrame, cur: pd.DataFrame, score_ref=None, score_cur=None, window="window"):
    rows = []
    for f in CONTINUOUS:
        ks = ks_2samp(ref[f].dropna(), cur[f].dropna())
        psi = psi_numeric(ref[f], cur[f])
        rows.append({"window": window, "feature": f, "type": "numeric", "n_cur": len(cur),
                     "ref_mean": ref[f].mean(), "cur_mean": cur[f].mean(), "psi": psi,
                     "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                     "status": status(psi, ks.statistic, ks.pvalue)})
    for f in CATEGORICAL:
        psi = psi_categorical(ref[f], cur[f])
        rows.append({"window": window, "feature": f, "type": "categorical", "n_cur": len(cur),
                     "ref_mean": np.nan, "cur_mean": np.nan, "psi": psi, "ks_stat": np.nan,
                     "ks_p": np.nan, "status": status(psi)})
    if score_ref is not None:
        ks = ks_2samp(score_ref, score_cur)
        psi = psi_numeric(score_ref, score_cur)
        rows.append({"window": window, "feature": "MODEL_SCORE", "type": "score", "n_cur": len(score_cur),
                     "ref_mean": score_ref.mean(), "cur_mean": score_cur.mean(), "psi": psi,
                     "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue), "status": status(psi, ks.statistic, ks.pvalue)})
    return rows


def retrain_recommended(window_status: list[str]) -> bool:
    return len(window_status) >= 2 and all(s == "CRITICAL" for s in window_status[-2:])


def main():
    df = load_data()
    train = temporal_split(df)["train"]
    bundle = joblib.load(ROOT / "artifacts" / "churn_pipeline.joblib")
    score = lambda d: bundle["pipeline"].predict_proba(d[FEATURES])[:, 1]
    s_ref = score(train)
    rows, worst = [], []
    later = df[df[DATE_COL] >= "2025-08-01"]
    for month, cur in later.groupby(later[DATE_COL].dt.strftime("%Y-%m")):
        if month == "2025-07" or month == "2025-10":
            continue
        r = compare(train, cur, s_ref, score(cur), month)
        rows += r
        order = {"NOMINAL": 0, "WARNING": 1, "CRITICAL": 2}
        worst.append(max((x["status"] for x in r), key=order.get))
    q4 = temporal_split(df)["test"]
    rows += compare(train, q4, s_ref, score(q4), "test-window (2025-11..12)")
    rep = pd.DataFrame(rows)
    rep.to_csv(ROOT / "reports" / "drift_report.csv", index=False)
    months = sorted(set(rep.window) - {"test-window (2025-11..12)"})
    summary = {"windows": months, "worst_status_by_window": dict(zip(months, worst)),
               "retrain_recommended": retrain_recommended(worst)}
    (ROOT / "reports" / "drift_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print(rep[rep.window == "test-window (2025-11..12)"].round(4).to_string(index=False))
    print(rep.pivot(index="feature", columns="window", values="psi").round(3).to_string())
    print(summary)


if __name__ == "__main__":
    main()
