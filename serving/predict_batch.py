"""Batch scoring CLI.
Example: python -m serving.predict_batch --input data/churn_panel.csv --output reports/preds.csv --snapshot-after 2025-11-01
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from serving.inference import load_bundle, score_frame
from src.preprocessing import FEATURES, ID_COL

log = logging.getLogger("churn.batch")


def run(input_path, output_path, snapshot_after=None, force_fallback=False) -> dict:
    df = pd.read_csv(input_path)
    missing = [c for c in [ID_COL] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    if snapshot_after:
        if "snapshot_date" not in df.columns:
            raise ValueError("--snapshot-after needs a snapshot_date column")
        df = df[pd.to_datetime(df["snapshot_date"]) >= pd.Timestamp(snapshot_after)]
    if df[ID_COL].duplicated().any():
        log.warning("duplicate subscriber_id values found: %d", int(df[ID_COL].duplicated().sum()))
    t0 = time.perf_counter()
    r = score_frame(load_bundle(), df, force_fallback=force_fallback)
    dt = time.perf_counter() - t0
    out = pd.DataFrame({ID_COL: df[ID_COL].to_numpy(), "churn_probability": r["proba"].round(6),
                        "predicted_churn": r["predicted"].astype(int), "risk_tier": r["tier"],
                        "model_used": r["model_used"], "used_fallback": r["used_fallback"]})
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    stats = {"rows": len(out), "seconds": dt, "rows_per_sec": len(out) / max(dt, 1e-9),
             "used_fallback": r["used_fallback"], "fallback_reason": r["reason"],
             "predicted_churn_rate": float(out.predicted_churn.mean()) if len(out) else 0.0}
    log.info("scored %d rows in %.3fs (%.0f rows/s) model=%s fallback=%s", stats["rows"], dt,
             stats["rows_per_sec"], r["model_used"], r["used_fallback"])
    return stats


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--snapshot-after", default=None, help="only score rows with snapshot_date >= this date")
    ap.add_argument("--force-fallback", action="store_true")
    a = ap.parse_args(argv)
    try:
        run(a.input, a.output, a.snapshot_after, a.force_fallback)
        return 0
    except Exception as exc:  # noqa: BLE001
        log.error("batch scoring failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
