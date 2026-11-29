# ChurnGuard ML — Mini Production ML System (Option A: Customer Churn)

BITS Pilani WILP · ML Model Engineering · Graded Assignment 1
Student: **Dilli Asritha R** · Roll no. **2025em1200125**

End-to-end churn system: leak-free temporal split → class-weighted models vs. heuristic baseline →
serialized pipelines → FastAPI online service + batch CLI → latency/throughput profiling → drift monitor.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python data/fetch_or_generate.py            # 6,000-row synthetic 18-month panel (seeded, reproducible)
python -m src.train                         # fit on TRAIN, select on VALID, write artifacts/
python -m src.evaluate                      # TEST metrics, PR curve -> reports/
pytest -q tests/                            # 16 tests
```

## Online API
```bash
uvicorn serving.app:app --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "subscriber_id":"SUB-1","tenure_months":6,"monthly_charges":55,"total_charges":330,
  "avg_weekly_sessions":3.2,"support_tickets_30d":2,"payment_failures_90d":1,
  "days_since_last_login":9,"auto_pay_enabled":0,"discount_active":0,
  "contract_type":"Month-to-Month","plan_tier":"Standard","billing_channel":"Card","region":"North"}'
```
`GET /metrics` exposes request / 422 / 5xx / fallback counters and server-side latency percentiles.
Set `CHURN_FORCE_DEGRADED=1` to force the heuristic fallback (`/health` then reports `degraded`).

## Batch CLI
```bash
python -m serving.predict_batch --input data/churn_panel.csv --output reports/preds.csv --snapshot-after 2025-11-01
```

## Profiling, robustness, drift
```bash
python -m serving.benchmark --spawn         # p50/p95/p99 (sequential + 8 concurrent clients), rows/s -> reports/benchmark.json
python -m serving.edge_cases                # missing / unseen / outlier / malformed -> reports/edge_cases.json
python -m src.drift_monitor                 # PSI + KS per feature and model score -> reports/drift_report.csv
python report/build_report.py --github-user <your-github-username>     # regenerates the PDF report
```

## Layout
```
data/fetch_or_generate.py   synthetic panel generator (seeded)
src/preprocessing.py        ColumnTransformer: IQR clip -> median impute -> scale; OHE(handle_unknown=ignore)
src/data_pipeline.py        chronological split with 1-month purge gaps
src/train.py  evaluate.py   fitting + model selection / metrics, PR curve, feature importance
src/heuristic.py            interpretable baseline == runtime fallback
src/drift_monitor.py        PSI / KS monitoring + alert & retrain rules
serving/                    app.py, schemas.py, inference.py (shared by API+CLI), predict_batch.py, benchmark.py, edge_cases.py
tests/test_system.py        pytest suite
Dockerfile                  optional container build
```
Data note: the dataset is **synthetic** (public churn tables have no multi-month timestamps), so metrics and
feature importances describe the generator, not real customers. Replace `data/churn_panel.csv` with a real panel that has the same columns to reuse the pipeline.
