"""Evaluate saved artifacts on VALID and TEST; write reports/metrics.json + figures.

Run: python -m src.evaluate
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.data_pipeline import load_data, temporal_split, xy
from src.heuristic import HEURISTIC_THRESHOLD, heuristic_score
from src.metrics import COST_FP, COST_FN, choose_threshold, full_report
from src.preprocessing import FEATURES

ROOT = Path(__file__).resolve().parents[1]
ART, REP = ROOT / "artifacts", ROOT / "reports"


def bootstrap_ci(y, p, n=1000, seed=7):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum():
            vals.append(average_precision_score(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    REP.mkdir(exist_ok=True)
    parts = temporal_split(load_data())
    meta = json.loads((ART / "training_metadata.json").read_text())
    lr = joblib.load(ART / "baseline_pipeline.joblib")
    gb = joblib.load(ART / "gbdt_pipeline.joblib")
    out = {"champion": meta["champion"], "partitions": {}, "valid": {}, "test": {}, "bootstrap_pr_auc_ci": {}}
    for k, v in parts.items():
        out["partitions"][k] = {"rows": len(v), "positives": int(v.churn_next_cycle.sum()),
                                "churn_rate": float(v.churn_next_cycle.mean()),
                                "from": str(v.snapshot_date.min().date()), "to": str(v.snapshot_date.max().date())}
    scorers = {"heuristic": (lambda X: heuristic_score(X), HEURISTIC_THRESHOLD),
               "logreg": (lambda X: lr["pipeline"].predict_proba(X[FEATURES])[:, 1], lr["threshold"]),
               "gbdt": (lambda X: gb["pipeline"].predict_proba(X[FEATURES])[:, 1], gb["threshold"])}
    test_scores = {}
    for split in ("valid", "test"):
        X, y = xy(parts[split])
        for name, (fn, thr) in scorers.items():
            p = fn(X)
            out[split][name] = full_report(y, p, thr)
            if split == "test":
                test_scores[name] = p
                out["bootstrap_pr_auc_ci"][name] = bootstrap_ci(y, p)
    # cost sensitivity: unconstrained cost-optimal thresholds (picked on VALID) + trivial policies on TEST
    Xv0, yv0 = xy(parts["valid"]); Xt0, yt0 = xy(parts["test"])
    out["unconstrained_cost_optimal"] = {}
    for name, (fn, thr) in scorers.items():
        t = choose_threshold(yv0, fn(Xv0), 0.0)
        out["unconstrained_cost_optimal"][name] = full_report(yt0, test_scores[name], t)
    out["trivial_policies_test_cost"] = {"flag_nobody": float(yt0.sum() * COST_FN),
                                         "flag_everybody": float((1 - yt0).sum() * COST_FP)}
    # validation threshold sweep for the champion
    Xv, yv = xy(parts["valid"])
    pv = scorers[meta["champion"]][0](Xv)
    out["threshold_sweep_valid"] = [{"thr": t, **{k: v for k, v in full_report(yv, pv, t).items()
                                       if k in ("precision", "recall", "f1_macro", "cost")}}
                                    for t in (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)]
    # champion feature importance (gain), aggregated back to original columns
    champ_model = gb if meta["champion"] == "gbdt" else lr
    names = champ_model["pipeline"].named_steps["prep"].get_feature_names_out()
    clf = champ_model["pipeline"].named_steps["clf"]
    raw = clf.booster_.feature_importance("gain") if meta["champion"] == "gbdt" else np.abs(clf.coef_[0])
    agg = {}
    for n, g in zip(names, raw):
        base = next((c for c in FEATURES if n == c or n.startswith(c + "_")), n)
        agg[base] = agg.get(base, 0) + float(g)
    tot = sum(agg.values())
    out["feature_importance"] = sorted([{"feature": k, "share": v / tot} for k, v in agg.items()],
                                       key=lambda d: -d["share"])
    (REP / "metrics.json").write_text(json.dumps(out, indent=2))

    # PR curve figure (test)
    yt = xy(parts["test"])[1]
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    labels = {"heuristic": "Heuristic rule", "logreg": "Weighted LogReg", "gbdt": "Weighted LightGBM"}
    for name, p in test_scores.items():
        pr, rc, _ = precision_recall_curve(yt, p)
        ax.plot(rc, pr, label=f"{labels[name]} (PR-AUC {average_precision_score(yt, p):.3f})")
    ax.axhline(yt.mean(), ls=":", c="grey", label=f"No-skill ({yt.mean():.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02), title="Precision-Recall curve, test partition")
    ax.legend(fontsize=7); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(REP / "pr_curve.png"); plt.close(fig)
    for s in ("valid", "test"):
        for n, r in out[s].items():
            print(s, n, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print("CI", out["bootstrap_pr_auc_ci"])
    print("importance", [(d["feature"], round(d["share"], 3)) for d in out["feature_importance"][:7]])


if __name__ == "__main__":
    main()
