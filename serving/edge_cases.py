"""Robustness matrix: sends awkward payloads through the real app and records behaviour.
Run: python -m serving.edge_cases  -> reports/edge_cases.json"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from serving.app import create_app

BASE = {"subscriber_id": "EDGE-1", "tenure_months": 6, "monthly_charges": 55.0, "total_charges": 330.0,
        "avg_weekly_sessions": 3.2, "support_tickets_30d": 2, "payment_failures_90d": 1,
        "days_since_last_login": 9.0, "auto_pay_enabled": 0, "discount_active": 0,
        "contract_type": "Month-to-Month", "plan_tier": "Standard", "billing_channel": "Card", "region": "North"}

CASES = {
    "Normal request": {},
    "Missing optional telemetry (null)": {"total_charges": None, "avg_weekly_sessions": None, "days_since_last_login": None},
    "Unseen categories": {"contract_type": "Quarterly-Pilot", "billing_channel": "Crypto", "region": "LATAM"},
    "Extreme outliers": {"monthly_charges": 49999.0, "days_since_last_login": 3000.0, "tenure_months": 590},
    "Negative tenure (invalid)": {"tenure_months": -3},
    "Missing required field": {"__drop__": ["monthly_charges", "region"]},
    "Unknown extra field": {"coupon": "X1"},
    "Wrong type (string number)": {"support_tickets_30d": "many"},
    "Invalid flag value": {"auto_pay_enabled": 2},
}


def main():
    out = []
    with TestClient(create_app(force_degraded=False)) as c:
        for name, patch in CASES.items():
            body = {k: v for k, v in BASE.items() if k not in patch.get("__drop__", [])}
            body.update({k: v for k, v in patch.items() if k != "__drop__"})
            r = c.post("/predict", json=body)
            j = r.json()
            out.append({"case": name, "http": r.status_code,
                        "prob": j.get("churn_probability"), "model": j.get("model_used"),
                        "fallback": j.get("used_fallback"),
                        "note": ("; ".join(f"{e['field']}: {e['problem']}" for e in j["errors"][:2]) if r.status_code == 422 else "")})
        out.append({"case": "Non-JSON body", "http": c.post("/predict", content=b"not json",
                    headers={"content-type": "application/json"}).status_code, "prob": None, "model": None, "fallback": None, "note": ""})
    with TestClient(create_app(force_degraded=True)) as c:
        h = c.get("/health").json()
        r = c.post("/predict", json=BASE).json()
        out.append({"case": "Degraded mode (artifact unavailable)", "http": 200, "prob": r["churn_probability"],
                    "model": r["model_used"], "fallback": r["used_fallback"], "note": f"health={h['status']}, reason={r['fallback_reason']}"})
    Path(__file__).resolve().parents[1].joinpath("reports", "edge_cases.json").write_text(json.dumps(out, indent=2))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
