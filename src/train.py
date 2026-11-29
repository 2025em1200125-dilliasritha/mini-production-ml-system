"""Fit baseline + models. Everything is fitted on TRAIN; VALID is used only for
hyper-parameter search, champion selection and threshold choice. TEST is not touched here.

Run: python -m src.train
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from src.data_pipeline import load_data, temporal_split, xy
from src.heuristic import HEURISTIC_NAME, HEURISTIC_THRESHOLD, heuristic_score
from src.metrics import MIN_PRECISION, choose_threshold
from src.preprocessing import FEATURES, build_preprocessor

ART = Path(__file__).resolve().parents[1] / "artifacts"
SEED, N_TRIALS = 42, 25


def main():
    ART.mkdir(exist_ok=True)
    parts = temporal_split(load_data())
    Xtr, ytr = xy(parts["train"])
    Xva, yva = xy(parts["valid"])
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()          # inverse-frequency weight for the minority class

    prep = build_preprocessor().fit(Xtr)                  # fitted on TRAIN only
    Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)

    # ---- Logistic regression (class-weighted) -------------------------------------------
    lr = LogisticRegression(class_weight="balanced", max_iter=2000, C=1.0, random_state=SEED).fit(Ztr, ytr)
    lr_p = lr.predict_proba(Zva)[:, 1]
    lr_thr = choose_threshold(yva, lr_p)

    # ---- LightGBM: random search scored by VALID PR-AUC ----------------------------------
    rng = np.random.default_rng(SEED)
    space = {"num_leaves": [7, 15, 31], "learning_rate": [0.02, 0.05, 0.1],
             "n_estimators": [100, 200, 400], "min_child_samples": [20, 40, 80],
             "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
             "reg_lambda": [0.0, 1.0, 5.0, 10.0]}
    trials, best = [], None
    for i in range(N_TRIALS):
        params = {k: v[int(rng.integers(len(v)))] for k, v in space.items()}
        m = LGBMClassifier(**params, scale_pos_weight=pos_w, subsample_freq=1, random_state=SEED,
                           n_jobs=2, verbose=-1, deterministic=True, force_row_wise=True).fit(Ztr, ytr)
        score = average_precision_score(yva, m.predict_proba(Zva)[:, 1])
        trials.append({**params, "valid_pr_auc": round(float(score), 4)})
        if best is None or score > best[0]:
            best = (score, params, m)
    gb_score, gb_params, gb = best
    gb_p = gb.predict_proba(Zva)[:, 1]
    gb_thr = choose_threshold(yva, gb_p)

    # ---- champion = higher VALID PR-AUC (never chosen on test) -----------------------------
    lr_score = average_precision_score(yva, lr_p)
    champion = "gbdt" if gb_score >= lr_score else "logreg"

    lr_pipe = Pipeline([("prep", prep), ("clf", lr)])
    gb_pipe = Pipeline([("prep", prep), ("clf", gb)])
    bundles = {
        "logreg": {"pipeline": lr_pipe, "threshold": lr_thr, "model_name": "class-weighted-logreg-v1"},
        "gbdt": {"pipeline": gb_pipe, "threshold": gb_thr, "model_name": "class-weighted-lightgbm-v1"},
    }
    for b in bundles.values():
        b.update(feature_columns=FEATURES, version=datetime.now(timezone.utc).strftime("%Y%m%d"))
    joblib.dump(bundles[champion], ART / "churn_pipeline.joblib", compress=3)
    joblib.dump(bundles["logreg"], ART / "baseline_pipeline.joblib", compress=3)   # linear challenger
    joblib.dump(bundles["gbdt"], ART / "gbdt_pipeline.joblib", compress=3)

    meta = {"trained_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "champion": champion, "selection_rule": "highest validation PR-AUC",
            "threshold_rule": f"min expected cost s.t. precision >= {MIN_PRECISION} on validation",
            "pos_weight": float(pos_w), "gbdt_params": gb_params,
            "valid_pr_auc": {"logreg": float(lr_score), "gbdt": float(gb_score)},
            "thresholds": {"logreg": lr_thr, "gbdt": gb_thr, "heuristic": HEURISTIC_THRESHOLD},
            "heuristic": HEURISTIC_NAME, "n_trials": N_TRIALS, "trials": trials,
            "partition_sizes": {k: len(v) for k, v in parts.items()},
            "n_encoded_features": int(Ztr.shape[1])}
    (ART / "training_metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"champion={champion} | valid PR-AUC logreg={lr_score:.4f} gbdt={gb_score:.4f} | "
          f"thr logreg={lr_thr} gbdt={gb_thr} | encoded features={Ztr.shape[1]}")
    print("best params:", gb_params)


if __name__ == "__main__":
    t = time.time(); main(); print(f"done in {time.time()-t:.1f}s")
