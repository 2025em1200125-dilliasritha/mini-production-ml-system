"""Metric helpers shared by training, evaluation and tests."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score)

COST_FP, COST_FN = 15.0, 120.0   # outreach cost vs. lost-subscriber cost (stated business assumption)
MIN_PRECISION = 0.40             # assumed outreach-budget constraint for the deployed threshold


def expected_cost(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return fp * COST_FP + fn * COST_FN


def recall_at_precision(y, p, min_prec=0.60):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= min_prec
    return float(rec[ok].max()) if ok.any() else 0.0


def choose_threshold(y, p, min_precision=MIN_PRECISION):
    """Validation rule (same for every model): minimise expected cost subject to
    precision >= min_precision; fall back to max F1-macro if infeasible."""
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    best, best_cost = None, np.inf
    for t in grid:
        pred = (p >= t).astype(int)
        if pred.sum() == 0:
            continue
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        if tp / (tp + fp) >= min_precision:
            c = expected_cost(y, pred)
            if c < best_cost:
                best, best_cost = float(t), c
    if best is None:
        best = float(max(grid, key=lambda t: f1_score(y, (p >= t).astype(int), average="macro")))
    return best


def full_report(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": float(thr), "pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "f1_macro": float(f1_score(y, pred, average="macro")),
            "recall_at_p60": recall_at_precision(y, p, 0.60),
            "precision": float(tp / max(tp + fp, 1)), "recall": float(tp / max(tp + fn, 1)),
            "brier": float(brier_score_loss(y, p)), "cost": float(fp * COST_FP + fn * COST_FN),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
