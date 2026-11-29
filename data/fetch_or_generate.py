"""Deterministically generate an 18-month subscription-churn panel.

Each row is a point-in-time monthly snapshot of one active subscriber.
Target `churn_next_cycle` = 1 if the subscriber cancels before the next billing cycle.
A mild covariate shift (lower engagement, slightly higher prices) is injected from
2025-08 onward so that the drift monitor has something real to detect.

Usage: python data/fetch_or_generate.py [--rows 6000] [--seed 42]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = pd.date_range("2024-07-01", "2025-12-01", freq="MS")  # 18 monthly snapshots
TARGET_RATE = 0.13


def generate(n_rows: int = 6000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows
    month_idx = np.sort(rng.integers(0, len(MONTHS), n))
    snap = MONTHS[month_idx]

    contract = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], n, p=[0.55, 0.28, 0.17])
    plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.45, 0.38, 0.17])
    channel = rng.choice(["Card", "BankTransfer", "Wallet"], n, p=[0.5, 0.3, 0.2])
    region = rng.choice(["North", "South", "East", "West"], n, p=[0.28, 0.27, 0.22, 0.23])

    # drift factor ramps in after 2025-07 (month index >= 13)
    ramp = np.clip((month_idx - 12) / 5.0, 0, 1)

    tenure_scale = np.select([contract == "Two-Year", contract == "One-Year"], [14, 11], 8)
    tenure = np.clip(np.round(rng.gamma(2.0, tenure_scale)), 1, 72)
    base_price = np.select([plan == "Premium", plan == "Standard"], [90, 55], 30)
    charges = np.round(np.clip(base_price + rng.normal(0, 6, n), 10, None) * (1 + 0.04 * ramp), 2)
    total = np.round(tenure * charges * rng.uniform(0.9, 1.05, n), 2)
    plan_boost = np.select([plan == "Premium", plan == "Standard"], [1.2, 1.05], 0.9)
    sessions = np.round(rng.gamma(4.0, 1.3, n) * plan_boost * (1 - 0.15 * ramp), 2)
    tickets = rng.poisson(1.1, n)
    failures = rng.poisson(np.where(channel == "Wallet", 0.45, 0.25))
    days_login = np.round(np.clip(rng.exponential(5.0, n), 0, 60), 1)
    autopay = (rng.random(n) < np.where(channel == "Card", 0.75, 0.45)).astype(int)
    discount = (rng.random(n) < 0.2).astype(int)
    noise = rng.normal(0, 0.6, n)

    def logit(b0):
        return (b0 + 1.1 * (contract == "Month-to-Month") - 0.4 * (contract == "One-Year")
                - 0.9 * (contract == "Two-Year") - 0.035 * tenure - 0.28 * (sessions - 5)
                + 0.22 * tickets + 0.5 * failures + 0.04 * days_login - 0.4 * autopay
                - 0.3 * discount + 0.004 * (charges - 60) + noise)

    lo, hi = -8.0, 2.0
    for _ in range(40):  # bisection on intercept -> ~13% positive rate
        mid = (lo + hi) / 2
        rate = (1 / (1 + np.exp(-logit(mid)))).mean()
        lo, hi = (mid, hi) if rate < TARGET_RATE else (lo, mid)
    p = 1 / (1 + np.exp(-logit((lo + hi) / 2)))
    y = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "subscriber_id": [f"SUB-{i:06d}" for i in range(1, n + 1)],
        "snapshot_date": snap.strftime("%Y-%m-%d"),
        "tenure_months": tenure, "monthly_charges": charges, "total_charges": total,
        "avg_weekly_sessions": sessions, "support_tickets_30d": tickets,
        "payment_failures_90d": failures, "days_since_last_login": days_login,
        "auto_pay_enabled": autopay, "discount_active": discount,
        "contract_type": contract, "plan_tier": plan, "billing_channel": channel, "region": region,
        "churn_next_cycle": y,
    })
    for col, frac in [("avg_weekly_sessions", 0.06), ("days_since_last_login", 0.04), ("total_charges", 0.03)]:
        df.loc[rng.random(n) < frac, col] = np.nan  # realistic MCAR missingness
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(Path(__file__).parent / "churn_panel.csv"))
    a = ap.parse_args()
    d = generate(a.rows, a.seed)
    d.to_csv(a.out, index=False)
    print(f"wrote {len(d)} rows -> {a.out} | churn rate {d.churn_next_cycle.mean():.2%}")
