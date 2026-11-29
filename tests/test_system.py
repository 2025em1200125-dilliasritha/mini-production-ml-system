"""Unit / integration tests: split integrity, leakage, schemas, inference parity, fallback, API, CLI."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving import inference
from serving.app import create_app
from serving.predict_batch import main as batch_main
from serving.schemas import ChurnPredictionRequest
from src.data_pipeline import load_data, temporal_split
from src.drift_monitor import psi_numeric, retrain_recommended, status
from src.heuristic import heuristic_score
from src.preprocessing import FEATURES, IQROutlierClipper, build_preprocessor

GOOD = {"subscriber_id": "T-1", "tenure_months": 6, "monthly_charges": 55.0, "total_charges": 330.0,
        "avg_weekly_sessions": 3.2, "support_tickets_30d": 2, "payment_failures_90d": 1,
        "days_since_last_login": 9.0, "auto_pay_enabled": 0, "discount_active": 0,
        "contract_type": "Month-to-Month", "plan_tier": "Standard", "billing_channel": "Card", "region": "North"}


@pytest.fixture(scope="module")
def parts():
    return temporal_split(load_data())


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(force_degraded=False)) as c:
        yield c


# ---- data / leakage -------------------------------------------------------------------------
def test_chronological_split_has_no_overlap(parts):
    assert parts["train"].snapshot_date.max() < parts["valid"].snapshot_date.min()
    assert parts["valid"].snapshot_date.max() < parts["test"].snapshot_date.min()


def test_preprocessor_statistics_come_from_train_only(parts):
    tr, te = parts["train"], parts["test"]
    prep = build_preprocessor().fit(tr[FEATURES])
    scaler = prep.named_transformers_["cont"].named_steps["scale"]
    imputer = prep.named_transformers_["cont"].named_steps["impute"]
    assert imputer.statistics_.shape == scaler.mean_.shape
    # refitting on train+test would change the learnt statistics -> proves fit is partition-specific
    prep_all = build_preprocessor().fit(pd.concat([tr, te])[FEATURES])
    other = prep_all.named_transformers_["cont"].named_steps["impute"].statistics_
    assert not np.allclose(imputer.statistics_, other)


def test_clipper_never_collapses_sparse_columns():
    X = np.array([[0.0]] * 95 + [[1.0]] * 4 + [[50.0]])
    c = IQROutlierClipper().fit(X)
    assert c.upper_[0] > c.lower_[0]


# ---- schema ---------------------------------------------------------------------------------
def test_schema_accepts_nulls_and_rejects_bad_input():
    ChurnPredictionRequest(**{**GOOD, "avg_weekly_sessions": None})
    for bad in ({"tenure_months": -1}, {"auto_pay_enabled": 3}, {"unknown": 1}, {"support_tickets_30d": "x"}):
        with pytest.raises(Exception):
            ChurnPredictionRequest(**{**GOOD, **bad})


# ---- inference integrity -----------------------------------------------------------------
def test_online_equals_batch_scores(parts):
    bundle = inference.load_bundle()
    df = parts["test"].head(25)
    batch = inference.score_frame(bundle, df)["proba"]
    single = np.concatenate([inference.score_frame(bundle, df.iloc[[i]])["proba"] for i in range(len(df))])
    assert np.allclose(batch, single, atol=1e-9)


def test_unseen_category_and_missing_values_do_not_crash():
    bundle = inference.load_bundle()
    row = pd.DataFrame([{**GOOD, "contract_type": "Brand-New", "total_charges": None, "region": "Mars"}])
    r = inference.score_frame(bundle, row)
    assert not r["used_fallback"] and 0 <= r["proba"][0] <= 1


def test_fallback_when_model_raises(parts):
    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    bundle = {"pipeline": Broken(), "threshold": 0.5, "model_name": "broken"}
    r = inference.score_frame(bundle, parts["test"].head(5))
    assert r["used_fallback"] and r["reason"].startswith("scoring_error") and len(r["proba"]) == 5


def test_heuristic_is_bounded_and_robust():
    df = pd.DataFrame([{**GOOD, "payment_failures_90d": 99, "support_tickets_30d": 99, "days_since_last_login": np.nan}])
    s = heuristic_score(df)
    assert 0.01 <= s[0] <= 0.95


def test_missing_artifact_returns_none(tmp_path):
    assert inference.load_bundle(tmp_path / "nope.joblib") is None


# ---- API ------------------------------------------------------------------------------------
def test_health_and_predict(client):
    h = client.get("/health").json()
    assert h["status"] == "healthy" and not h["fallback_active"]
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    j = r.json()
    assert 0 <= j["churn_probability"] <= 1 and j["used_fallback"] is False and j["risk_tier"] in {"low", "medium", "high"}


def test_predict_rejects_malformed_payload(client):
    assert client.post("/predict", json={"tenure_months": -3}).status_code == 422
    assert client.post("/predict", json={**GOOD, "extra": 1}).status_code == 422


def test_degraded_mode_uses_fallback():
    with TestClient(create_app(force_degraded=True)) as c:
        assert c.get("/health").json()["status"] == "degraded"
        j = c.post("/predict", json=GOOD).json()
        assert j["used_fallback"] and j["model_used"] == "heuristic-fallback-v1"


# ---- batch CLI ------------------------------------------------------------------------------
def test_batch_cli_end_to_end(tmp_path, parts):
    src = tmp_path / "in.csv"
    parts["test"].head(40).to_csv(src, index=False)
    out = tmp_path / "out.csv"
    assert batch_main(["--input", str(src), "--output", str(out)]) == 0
    res = pd.read_csv(out)
    assert len(res) == 40 and list(res.subscriber_id) == list(parts["test"].head(40).subscriber_id)


def test_batch_cli_fails_cleanly_on_bad_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"subscriber_id": ["a"], "x": [1]}).to_csv(bad, index=False)
    assert batch_main(["--input", str(bad), "--output", str(tmp_path / "o.csv")]) == 1


# ---- drift ----------------------------------------------------------------------------------
def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi_numeric(a, a) < 1e-6
    assert psi_numeric(a, a + 2) > 0.25


def test_alert_rules():
    assert status(0.30) == "CRITICAL" and status(0.12) == "WARNING" and status(0.02) == "NOMINAL"
    assert status(0.05, 0.15, 0.001) == "WARNING" and status(0.05, 0.05, 0.001) == "NOMINAL"
    assert retrain_recommended(["WARNING", "CRITICAL", "CRITICAL"]) and not retrain_recommended(["CRITICAL", "WARNING"])
