"""Empirical latency / throughput profiling.
Example: python -m serving.benchmark --spawn            (starts its own uvicorn on :8765)
         python -m serving.benchmark --url http://127.0.0.1:8000
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from serving.inference import load_bundle, score_frame
from src.data_pipeline import load_data, temporal_split
from src.preprocessing import FEATURES, ID_COL

ROOT = Path(__file__).resolve().parents[1]


def pct(a):
    return {f"p{q}": round(float(np.percentile(a, q)), 3) for q in (50, 95, 99)}


def payloads(n):
    test = temporal_split(load_data())["test"].head(n)
    rows = []
    for rec in test[[ID_COL] + FEATURES].to_dict("records"):
        rows.append({k: (None if isinstance(v, float) and np.isnan(v) else (v.item() if hasattr(v, "item") else v))
                     for k, v in rec.items()})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--spawn", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "reports" / "benchmark.json"))
    a = ap.parse_args()

    proc = None
    if a.spawn:
        port = a.url.rsplit(":", 1)[-1]
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", port,
                                 "--log-level", "warning"], cwd=ROOT)
        for _ in range(100):
            try:
                if requests.get(a.url + "/health", timeout=1).status_code == 200:
                    break
            except requests.RequestException:
                time.sleep(0.2)
    try:
        rows = payloads(a.n)
        s = requests.Session()
        for r in rows[:a.warmup]:
            s.post(a.url + "/predict", json=r)
        lat, t0 = [], time.perf_counter()
        for r in rows:                                     # sequential end-to-end HTTP
            t = time.perf_counter()
            resp = s.post(a.url + "/predict", json=r)
            lat.append((time.perf_counter() - t) * 1000)
            assert resp.status_code == 200, resp.text
        seq_rps = len(rows) / (time.perf_counter() - t0)

        def one(r):                                        # concurrent clients
            t = time.perf_counter()
            requests.post(a.url + "/predict", json=r)
            return (time.perf_counter() - t) * 1000
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.workers) as ex:
            clat = list(ex.map(one, rows))
        conc_rps = len(rows) / (time.perf_counter() - t0)
        server = requests.get(a.url + "/metrics").json()
    finally:
        if proc:
            proc.terminate()

    bundle = load_bundle()
    import pandas as pd
    single = [pd.DataFrame([r]) for r in rows]
    ip = []
    for df in single:                                      # in-process single-row scoring
        t = time.perf_counter()
        score_frame(bundle, df)
        ip.append((time.perf_counter() - t) * 1000)
    full = load_data()
    rates = []
    for _ in range(5):                                     # vectorised batch throughput
        t = time.perf_counter()
        score_frame(bundle, full)
        rates.append(len(full) / (time.perf_counter() - t))
    res = {"env": {"python": platform.python_version(), "machine": platform.machine(),
                   "note": "localhost, single uvicorn worker, requests.Session keep-alive"},
           "http_sequential": {"n": len(lat), **pct(lat), "throughput_rps": round(seq_rps, 1)},
           "http_concurrent": {"n": len(clat), "workers": a.workers, **pct(clat), "throughput_rps": round(conc_rps, 1)},
           "in_process_single_row": {"n": len(ip), **pct(ip)},
           "batch_vectorised": {"rows": len(full), "median_rows_per_sec": round(statistics.median(rates), 1),
                                "runs": [round(x, 1) for x in rates]},
           "server_side_metrics": server}
    Path(a.out).parent.mkdir(exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
