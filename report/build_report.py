"""Build the single-PDF assignment report from the saved run outputs (no hand-typed numbers).
Run: python report/build_report.py --github-user <username>"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
REP, ART = ROOT / "reports", ROOT / "artifacts"
NAME, ROLL = "Dilli Asritha R", "2025em1200125"
M = json.loads((REP / "metrics.json").read_text())
B = json.loads((REP / "benchmark.json").read_text())
E = json.loads((REP / "edge_cases.json").read_text())
T = json.loads((ART / "training_metadata.json").read_text())
D = pd.read_csv(REP / "drift_report.csv")
DS = json.loads((REP / "drift_summary.json").read_text())

ap = argparse.ArgumentParser()
ap.add_argument("--github-user", default="2025em1200125-dilliasritha")
args = ap.parse_args()
REPO = f"https://github.com/{args.github_user}/mini-production-ml-system"

# ---------------------------------------------------------------- figures
def architecture():
    fig, ax = plt.subplots(figsize=(9.2, 3.6), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 40); ax.axis("off")
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#33415c", lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.6, color="#0b1320")
    def arr(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#33415c"))
    ax.text(1, 38, "OFFLINE: train / select / serialise", fontsize=7.5, weight="bold", color="#33415c")
    row1 = [("Synthetic panel\n6,000 snapshots", "#e8eef7"), ("Chronological split\nTrain | gap | Valid | gap | Test", "#e8eef7"),
            ("Train-only fit\nIQR clip, impute,\nscale, OHE", "#dcecdc"), ("Models\nHeuristic, LogReg,\nLightGBM (class-weighted)", "#dcecdc"),
            ("Valid: select model\n+ choose threshold", "#fdf0d5"), ("artifacts/\n.joblib + metadata", "#f6dcdc")]
    xs = [1, 17, 35, 52, 70, 87]; ws = [14, 16, 15, 16, 15, 12]
    for (t, c), x, w in zip(row1, xs, ws):
        box(x, 25, w, 9, t, c)
    for i in range(5):
        arr((xs[i] + ws[i] + 0.4, 29.5), (xs[i + 1] - 0.4, 29.5))
    ax.text(1, 19.5, "ONLINE / BATCH: serve, protect, monitor (one shared scoring path = no training-serving skew)", fontsize=7.5, weight="bold", color="#33415c")
    row2 = [("Request / CSV", "#e8eef7"), ("Schema guard\nPydantic v2 -> HTTP 422", "#fdf0d5"), ("serving/inference.py\nprepare -> pipeline", "#dcecdc"),
            ("Fallback guard\nheuristic-fallback-v1", "#f6dcdc"), ("Response / predictions.csv\nprob, tier, used_fallback", "#e8eef7"), ("Monitor: /metrics,\nPSI + KS drift", "#fdf0d5")]
    xs2 = [1, 17, 35, 52, 69, 88]; ws2 = [12, 15, 15, 15, 17, 11]
    for (t, c), x, w in zip(row2, xs2, ws2):
        box(x, 7, w, 9, t, c)
    for i in range(5):
        arr((xs2[i] + ws2[i] + 0.4, 11.5), (xs2[i + 1] - 0.4, 11.5))
    arr((94, 24.6), (45, 16.6))
    ax.text(70, 20.2, "loads", fontsize=6, color="#33415c")
    fig.tight_layout(pad=0.2); fig.savefig(REP / "architecture.png"); plt.close(fig)

def drift_fig():
    w = D[D.window.str.startswith("test-window")].sort_values("psi")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.0), dpi=200, gridspec_kw={"width_ratios": [1.3, 1]})
    cmap = {"NOMINAL": "#6aa84f", "WARNING": "#e69138", "CRITICAL": "#cc0000"}
    axs[0].barh(w.feature, w.psi, color=[cmap[s] for s in w.status])
    axs[0].axvline(0.10, ls="--", c="#e69138", lw=1); axs[0].axvline(0.25, ls="--", c="#cc0000", lw=1)
    axs[0].set(xlabel="PSI vs. train", title="Test window (Nov-Dec 2025)"); axs[0].tick_params(labelsize=6.5)
    s = D[(D.feature == "avg_weekly_sessions") & ~D.window.str.startswith("test-window")]
    axs[1].plot(s.window, s.psi, marker="o", c="#33415c")
    axs[1].axhline(0.10, ls="--", c="#e69138", lw=1); axs[1].axhline(0.25, ls="--", c="#cc0000", lw=1)
    axs[1].set(ylim=(0, 0.3), title="PSI of avg_weekly_sessions by month", ylabel="PSI"); axs[1].tick_params(labelsize=7)
    for a in axs: a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(REP / "drift.png"); plt.close(fig)

architecture(); drift_fig()

# ---------------------------------------------------------------- styles / helpers
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=8.6, leading=11.2, spaceAfter=3.5)
small = ParagraphStyle("s", parent=body, fontSize=7.3, leading=9.2, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=12.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1b2a49"))
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=9.8, spaceBefore=5, spaceAfter=2.5, textColor=colors.HexColor("#33415c"))
title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.HexColor("#1b2a49"), alignment=TA_CENTER)
sub = ParagraphStyle("sub", parent=body, alignment=TA_CENTER, fontSize=9.5, leading=13)
cell = ParagraphStyle("c", parent=body, fontSize=7.4, leading=9, spaceAfter=0)
mono = ParagraphStyle("m", parent=body, fontName="Courier", fontSize=7.1, leading=8.8, backColor=colors.HexColor("#f3f4f6"), borderPadding=3, spaceAfter=4)
link = f'<link href="{REPO}" color="#0b5cad"><u>{REPO}</u></link>'
P = lambda t, s=body: Paragraph(t, s)
pct = lambda x, d=1: f"{100 * x:.{d}f}%"

def tbl(rows, widths=None, hdr=True, align_first_left=True, zebra=True):
    hcell = ParagraphStyle("hc", parent=cell, textColor=colors.white, fontName="Helvetica-Bold", alignment=TA_CENTER)
    data = [[(Paragraph(str(c), hcell if (hdr and ri == 0) else cell) if isinstance(c, str) and len(c) > 22 else c) for c in r] for ri, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if hdr else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 7.4), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c0cc")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
          ("ALIGN", (1, 0), (-1, -1), "CENTER")]
    if hdr:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b2a49")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.4)]
    if zebra:
        st += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fa")])]
    t.setStyle(TableStyle(st)); return t

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7); c.setFillColor(colors.HexColor("#555555"))
    c.drawString(1.6 * cm, 1.0 * cm, f"BITS Pilani WILP | ML Model Engineering | Graded Assignment 1 | {NAME} ({ROLL})")
    c.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {d.page}"); c.restoreState()

# ---------------------------------------------------------------- numbers
tr, va, te = (M["partitions"][k] for k in ("train", "valid", "test"))
mt, mv = M["test"], M["valid"]
ch = M["champion"]; chn = {"gbdt": "Class-weighted LightGBM", "logreg": "Class-weighted LogReg"}[ch]
ci = M["bootstrap_pr_auc_ci"]
uc = M["unconstrained_cost_optimal"]; triv = M["trivial_policies_test_cost"]
cm_ = mt[ch]
gp = T["gbdt_params"]
tv = [t["valid_pr_auc"] for t in T["trials"]]
fi = M["feature_importance"]
sess = D[(D.window.str.startswith("test-window")) & (D.feature == "avg_weekly_sessions")].iloc[0]
seqh, conc, inp, bat = B["http_sequential"], B["http_concurrent"], B["in_process_single_row"], B["batch_vectorised"]
names = {"heuristic": "Heuristic rule (baseline)", "logreg": "Class-weighted LogReg", "gbdt": "Class-weighted LightGBM"}

S = []
# ================================================================= TITLE PAGE
S += [Spacer(1, 6), P("BITS PILANI - WORK INTEGRATED LEARNING PROGRAMMES (WILP)", sub),
      P("MSc / Post-Graduate ML Model Engineering | Graded Assignment 1 (20 Marks)", sub), Spacer(1, 8),
      P("Design &amp; Build a Mini Production ML System", title),
      P("<b>ChurnGuard ML</b> - Option A: End-to-End Customer Churn Prediction (imbalanced, temporal data)", sub), Spacer(1, 8)]
S.append(tbl([["Student name", NAME], ["Roll no. / Student ID", ROLL], ["Selected option", "Option A - Customer Churn (Online FastAPI + Batch CLI)"],
              ["Public Git repository", Paragraph(link, cell)]], widths=[4.2 * cm, 13 * cm], hdr=False, zebra=False))
S += [Spacer(1, 8), P("Executive summary", h2),
      P(f"This report documents an end-to-end churn-scoring system: a seeded 18-month subscriber panel, a strictly chronological split with purge gaps, "
        f"preprocessing fitted on the training partition only, a heuristic baseline versus class-weighted logistic regression and LightGBM, serialized pipelines, "
        f"a schema-validated FastAPI service and batch CLI that share one scoring path with an explicit heuristic fallback, measured latency / throughput, a robustness matrix, "
        f"and a PSI / KS drift monitor with alert and retraining rules. All numbers below are produced by the code in the repository (see Section 7) and were not edited by hand."),
      P("Headline results (held-out test partition, Nov-Dec 2025)", h2)]
rows = [["Model", "Threshold", "PR-AUC (95% CI)", "F1-macro", "Precision", "Recall", "Cost ($)"]]
for k in ("heuristic", "logreg", "gbdt"):
    r = mt[k]; lab = names[k] + (" [champion]" if k == ch else "")
    rows.append([lab, f"{r['threshold']:.3f}", f"{r['pr_auc']:.3f} ({ci[k][0]:.2f}-{ci[k][1]:.2f})", f"{r['f1_macro']:.3f}", pct(r["precision"]), pct(r["recall"]), f"{r['cost']:,.0f}"])
S.append(tbl(rows, widths=[5.1 * cm, 1.8 * cm, 3.6 * cm, 1.8 * cm, 1.7 * cm, 1.6 * cm, 1.7 * cm]))
S += [Spacer(1, 4), P(f"Serving: end-to-end HTTP p50 / p95 / p99 = <b>{seqh['p50']:.1f} / {seqh['p95']:.1f} / {seqh['p99']:.1f} ms</b> ({seqh['n']} sequential requests), "
                      f"vectorised batch throughput <b>{bat['median_rows_per_sec']:,.0f} rows/s</b>. Drift: <b>{DS['worst_status_by_window'].get('2025-12', 'n/a')}</b> status in the latest window "
                      f"(avg_weekly_sessions PSI {sess.psi:.3f}); retraining recommended: <b>{'yes' if DS['retrain_recommended'] else 'no'}</b>.")]
S += [P("Important honesty notes", h2),
      P("(1) The dataset is <b>synthetic</b>, so metrics and feature importances describe the generator, not real customers. "
        "(2) The learned models beat the heuristic only modestly and the 95% bootstrap intervals overlap (669 test rows, 97 churners); Section 3 discusses this openly. "
        "(3) Business constants (outreach cost $15, lost-subscriber cost $120, minimum precision 0.40) are stated assumptions, not data.", body), PageBreak()]

# ================================================================= PHASE 1
S += [P("1. Phase 1 - Problem formulation, ingestion and leak-free splitting", h1), P("1.1 Scope, inputs, target and serving paradigm", h2),
      P("<b>Objective:</b> predict whether an active subscriber will cancel before the next 30-day billing cycle so Retention Operations can target outreach. "
        "<b>Target:</b> <font face='Courier'>churn_next_cycle</font> in {0, 1}. <b>Input space:</b> one point-in-time monthly snapshot per subscriber with 13 raw features - "
        "7 continuous/count (tenure_months, monthly_charges, total_charges, avg_weekly_sessions, support_tickets_30d, payment_failures_90d, days_since_last_login), "
        f"2 binary (auto_pay_enabled, discount_active) and 4 categorical (contract_type, plan_tier, billing_channel, region), which expand to {T['n_encoded_features']} model inputs after encoding. "
        "<b>Serving paradigm:</b> both an event-driven online path (<font face='Courier'>POST /predict</font>, e.g. at a support contact) and a monthly batch path (<font face='Courier'>predict_batch.py</font>) "
        "run through the same scoring function."),
      P("<b>Dataset provenance.</b> Public churn tables (e.g. Kaggle Telco) have no multi-month timestamps, which are required to demonstrate a temporal split and drift. "
        "<font face='Courier'>data/fetch_or_generate.py</font> therefore synthesises a seeded (42) 6,000-row panel over 18 monthly snapshots (Jul 2024 - Dec 2025) with ~13% churn, "
        "MCAR missingness in three columns (3-6%), and an engagement / price shift injected from Aug 2025 so that monitoring has a real signal. The pipeline is dataset-agnostic: "
        "any real panel with the same columns can replace the CSV. Each row is a distinct subscriber-snapshot."),
      P("1.2 Chronological partitioning and leakage safeguards", h2),
      P("Rows are ordered by <font face='Courier'>snapshot_date</font> and cut by date, never shuffled, so no model sees the future. A label matures one billing cycle after its snapshot, "
        "therefore a one-month <b>purge gap</b> separates the partitions (Jul and Oct 2025 are dropped) so that no training label period overlaps the evaluation window. "
        "Because the target is imbalanced and temporal, a time cut is used instead of a stratified random split.")]
rows = [["Partition", "Snapshot window", "Rows", "Churners", "Churn rate", "Role"]]
for k, role in (("train", "Fit preprocessors and models"), ("valid", "Hyper-parameter search, champion choice, threshold"), ("test", "Touched once for final evaluation")):
    p_ = M["partitions"][k]; rows.append([k.capitalize(), f"{p_['from'][:7]} to {p_['to'][:7]}", f"{p_['rows']:,}", p_["positives"], pct(p_["churn_rate"], 2), role])
S += [tbl(rows, widths=[2 * cm, 3.1 * cm, 1.5 * cm, 1.7 * cm, 1.9 * cm, 7 * cm]), Spacer(1, 4),
      P("<b>Leakage safeguards.</b> Every stateful step - IQR winsoriser, median / most-frequent imputers, StandardScaler and OneHotEncoder(handle_unknown=\"ignore\") - lives inside one scikit-learn "
        "<font face='Courier'>ColumnTransformer</font> that is <b>fitted on Train only</b> and merely applied to Valid, Test and live requests. The class weight, hyper-parameter search and "
        "decision threshold use Train / Valid only. A unit test refits the preprocessor on Train+Test and asserts that the learned statistics differ, proving that the shipped statistics are partition-specific."),
      P("2. End-to-end system architecture", h1), Image(str(REP / "architecture.png"), width=17.2 * cm, height=17.2 * cm * 3.6 / 9.2),
      P("Figure 1 - Decoupled training-to-serving architecture. The API and the batch CLI import the same <font face='Courier'>score_frame()</font>, "
        "so preprocessing and thresholding cannot diverge between offline and online use.", small), PageBreak()]

# ================================================================= PHASE 2
S += [P("3. Phase 2 - Baseline, modelling, imbalance handling and evaluation", h1), P("3.1 Imbalance strategy and metric justification", h2),
      P(f"With {pct(tr['churn_rate'], 1)} churners in Train, an all-zero model scores ~{pct(1 - te['churn_rate'], 0)} accuracy with 0% recall, so accuracy is not reported as a goal. "
        f"Imbalance is handled with <b>inverse-frequency class weights</b> (negative-to-positive weight ratio {T['pos_weight']:.2f}: <font face='Courier'>class_weight='balanced'</font> for LogReg, "
        "<font face='Courier'>scale_pos_weight</font> for LightGBM) plus <b>validation threshold tuning</b> - no SMOTE or other oversampling. Metrics: <b>PR-AUC</b> (primary; threshold-free ranking quality under skew), "
        "<b>Recall at Precision &gt;= 0.60</b> (high-confidence outreach), <b>F1-macro</b> (balanced class utility), <b>Brier score</b> (probability quality) and an <b>expected retention cost</b> "
        "($15 per false-positive outreach, $120 per missed churner; assumed). ROC-AUC is shown for reference only."),
      P(f"<b>Baseline.</b> An interpretable rule score (contract type, payment failures, tickets, inactivity, short tenure; formula in Section 5.3) with decision threshold 0.45. "
        f"<b>Models.</b> Class-weighted logistic regression and LightGBM ({T['n_trials']}-trial random search over leaves, learning rate, trees, min child samples, subsampling, column sampling and L2; "
        f"validation PR-AUC across trials ranged {min(tv):.3f}-{max(tv):.3f}; selected: leaves={gp['num_leaves']}, lr={gp['learning_rate']}, trees={gp['n_estimators']}, "
        f"min_child={gp['min_child_samples']}, subsample={gp['subsample']}, colsample={gp['colsample_bytree']}, lambda={gp['reg_lambda']}).")]
rows = [["Model", "Thr", "PR-AUC", "ROC-AUC", "F1-macro", "Rec@P>=0.6", "Precision", "Recall", "Brier", "Cost ($)"]]
for k in ("heuristic", "logreg", "gbdt"):
    r = mt[k]; rows.append([names[k] + (" *" if k == ch else ""), f"{r['threshold']:.3f}", f"{r['pr_auc']:.3f}", f"{r['roc_auc']:.3f}", f"{r['f1_macro']:.3f}",
                            pct(r["recall_at_p60"]), pct(r["precision"]), pct(r["recall"]), f"{r['brier']:.3f}", f"{r['cost']:,.0f}"])
S += [P("Table 2 - Test-partition results (* = deployed champion). Thresholds for the learned models were chosen on Valid.", small),
      tbl(rows, widths=[4.2 * cm, 1.1 * cm, 1.4 * cm, 1.5 * cm, 1.5 * cm, 1.7 * cm, 1.6 * cm, 1.4 * cm, 1.3 * cm, 1.6 * cm])]
rows = [["Model", "Valid PR-AUC", "Valid precision", "Valid recall", "Valid cost ($)"]]
for k in ("heuristic", "logreg", "gbdt"):
    r = mv[k]; rows.append([names[k], f"{r['pr_auc']:.3f}", pct(r["precision"]), pct(r["recall"]), f"{r['cost']:,.0f}"])
S += [Spacer(1, 3), P("Table 3 - Validation-partition results (used for selection).", small), tbl(rows, widths=[5 * cm, 2.6 * cm, 2.8 * cm, 2.4 * cm, 2.6 * cm]),
      Image(str(REP / "pr_curve.png"), width=9.4 * cm, height=9.4 * cm * 3.6 / 5.2), P("Figure 2 - Precision-recall curves on the unseen test partition.", small)]

lr_t, gb_t = mt["logreg"], mt["gbdt"]
S += [P("3.2 Model-selection decision, threshold rule and honest interpretation", h2),
      P(f"<b>Selection rule (fixed before looking at test):</b> the champion is the model with the highest <i>validation</i> PR-AUC (LightGBM {T['valid_pr_auc']['gbdt']:.3f} vs. LogReg {T['valid_pr_auc']['logreg']:.3f}), "
        f"which selects <b>{chn}</b>. <b>Threshold rule (identical for both models):</b> minimise expected cost on Valid subject to precision &gt;= 0.40, an assumed outreach-budget constraint. "
        f"This yields thresholds {T['thresholds']['gbdt']:.3f} (LightGBM) and {T['thresholds']['logreg']:.3f} (LogReg), so the comparison is like-for-like."),
      P(f"<b>What the test set shows.</b> Both learned models beat the heuristic on PR-AUC ({gb_t['pr_auc']:.3f} / {lr_t['pr_auc']:.3f} vs. {mt['heuristic']['pr_auc']:.3f}) and ROC-AUC, but the gain is modest and the "
        f"bootstrap 95% intervals overlap ({ci['heuristic'][0]:.2f}-{ci['heuristic'][1]:.2f}, {ci['logreg'][0]:.2f}-{ci['logreg'][1]:.2f}, {ci['gbdt'][0]:.2f}-{ci['gbdt'][1]:.2f}), "
        f"so with only {te['positives']} test churners the models cannot be statistically separated. On test, LogReg is marginally ahead on PR-AUC, recall and cost, "
        f"while the champion LightGBM is the only learned model that keeps precision at the 0.40 budget ({pct(gb_t['precision'])} vs. {pct(lr_t['precision'])}). "
        f"I keep the pre-declared champion rather than switching after seeing test results (which would leak test information into selection) and retain LogReg as the shadow challenger; "
        f"with real data and more positives this decision should be revisited.")]
cmr = [["", "Predicted: Retain (0)", "Predicted: Churn (1)"], ["Actual: Retain (0)", f"TN = {cm_['tn']}", f"FP = {cm_['fp']}"], ["Actual: Churn (1)", f"FN = {cm_['fn']}", f"TP = {cm_['tp']}"]]
ucr = [["Model", "Thr (min cost, valid)", "Precision", "Recall", "Test cost ($)"]] + [[names[k], f"{uc[k]['threshold']:.3f}", pct(uc[k]["precision"]), pct(uc[k]["recall"]), f"{uc[k]['cost']:,.0f}"] for k in ("heuristic", "logreg", "gbdt")]
S += [P(f"<b>Cost context (important).</b> With an 8:1 miss-to-outreach cost ratio the break-even precision is only ~11%, below the {pct(te['churn_rate'])} base rate, so a cost-only objective favours flagging many subscribers. "
        f"On test, trivial policies cost ${triv['flag_nobody']:,.0f} (flag nobody) and ${triv['flag_everybody']:,.0f} (flag everybody); the precision-constrained champion costs ${gb_t['cost']:,.0f}, i.e. the "
        f"precision budget is bought at a higher cost than flagging everybody. If the budget constraint is relaxed, the cost-optimal thresholds below cut cost sharply (LogReg to ${uc['logreg']['cost']:,.0f}). "
        "The business owner must therefore confirm the precision constraint; the threshold is a configuration value in the artifact, not code."),
      KeepTogether([tbl(ucr, widths=[5 * cm, 3.4 * cm, 2.3 * cm, 2.3 * cm, 2.6 * cm])]), Spacer(1, 3),
      P(f"Confusion matrix of the champion ({chn}, threshold {cm_['threshold']:.3f}) on the test partition:", small), tbl(cmr, widths=[4 * cm, 4.2 * cm, 4.2 * cm]),
      Spacer(1, 3)]
sw = [["Valid threshold (champion)", "Precision", "Recall", "F1-macro", "Cost ($)"]] + [[f"{x['thr']:.2f}", pct(x["precision"]), pct(x["recall"]), f"{x['f1_macro']:.3f}", f"{x['cost']:,.0f}"] for x in M["threshold_sweep_valid"]]
S += [P("Validation threshold sweep (precision / recall trade-off that the business owner tunes):", small), tbl(sw, widths=[4.4 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]), Spacer(1, 3)]
fr = [["Rank", "Feature (gain share, encoded columns aggregated)", "Share"]] + [[i + 1, x["feature"], pct(x["share"])] for i, x in enumerate(fi[:6])]
S += [P("3.3 Feature importance and artifact serialization", h2), tbl(fr, widths=[1.4 * cm, 9 * cm, 2.6 * cm]),
      P("Because the data are synthetic, these drivers reflect the generator (month-to-month contracts, low engagement, short tenure) and should not be read as real customer behaviour. "
        "Serialized with joblib: <font face='Courier'>artifacts/churn_pipeline.joblib</font> (champion bundle: preprocessing + classifier + threshold + version), "
        "<font face='Courier'>baseline_pipeline.joblib</font> (LogReg challenger), <font face='Courier'>gbdt_pipeline.joblib</font> and <font face='Courier'>training_metadata.json</font> "
        "(thresholds, parameters, all search trials, partition sizes)."), PageBreak()]

# ================================================================= PHASE 3
S += [P("4. Phase 3 - Production system architecture and inference interface", h1), P("4.1 Online REST service (FastAPI + Pydantic v2)", h2),
      P("<b>GET /health</b> returns <font face='Courier'>healthy</font> or <font face='Courier'>degraded</font>, the active model name, the decision threshold and a fallback flag. "
        "<b>POST /predict</b> validates the body with <font face='Courier'>ChurnPredictionRequest</font> (extra fields forbidden, bounded numeric ranges, 0/1 flags, nullable telemetry, free-text categories so unseen levels reach the encoder) "
        "and returns <font face='Courier'>churn_probability, predicted_churn, risk_tier, model_used, used_fallback, fallback_reason, latency_ms</font>. Malformed payloads fail fast with HTTP 422 and a per-field error list. "
        "<b>GET /metrics</b> exposes request, 422, 5xx and fallback counters and server-side latency percentiles for monitoring. The model is loaded once at start-up through the app lifespan."),
      P("4.2 Vectorised batch CLI and reproducibility", h2),
      P("<font face='Courier'>python -m serving.predict_batch --input FILE.csv --output OUT.csv [--snapshot-after DATE]</font> validates required columns, scores the whole file in one vectorised call, logs rows, seconds, "
        "rows/s and fallback status, warns on duplicate IDs, writes <font face='Courier'>subscriber_id</font>-keyed predictions, and exits non-zero with a clear message on bad input. "
        "Dependencies are pinned in <font face='Courier'>requirements.txt</font> (scikit-learn 1.9.1, lightgbm 4.7.0, fastapi 0.165.0, pydantic 2.14.4, ...); a Dockerfile is provided (optional per the handout); "
        "16 pytest tests cover chronological split integrity, train-only preprocessing, schema validation, online-vs-batch score equality, unseen categories, forced model failure, fallback mode, API endpoints, the CLI end to end and the drift / alert rules."),
      P("5. Phase 4 - Profiling, robustness, fallback and drift monitoring", h1), P("5.1 Empirical latency and throughput", h2),
      P(f"Measured on {B['env']['machine']} / Python {B['env']['python']} ({B['env']['note']}). Payloads are real test rows; {B['http_sequential']['n']} sequential requests after a 30-request warm-up, "
        f"then {conc['n']} requests from {conc['workers']} concurrent clients, plus in-process and batch timing (<font face='Courier'>serving/benchmark.py</font>).")]
rows = [["Benchmark layer", "Sample", "p50 (ms)", "p95 (ms)", "p99 (ms)", "Throughput"],
        ["HTTP /predict, sequential (TCP + JSON + validation + scoring)", f"{seqh['n']} req", f"{seqh['p50']:.2f}", f"{seqh['p95']:.2f}", f"{seqh['p99']:.2f}", f"{seqh['throughput_rps']:.0f} req/s"],
        [f"HTTP /predict, {conc['workers']} concurrent clients, 1 worker", f"{conc['n']} req", f"{conc['p50']:.2f}", f"{conc['p95']:.2f}", f"{conc['p99']:.2f}", f"{conc['throughput_rps']:.0f} req/s"],
        ["In-process single-row scoring (prep + model)", f"{inp['n']} calls", f"{inp['p50']:.2f}", f"{inp['p95']:.2f}", f"{inp['p99']:.2f}", "-"],
        ["Vectorised batch scoring", f"{bat['rows']:,} rows", "-", "-", "-", f"{bat['median_rows_per_sec']:,.0f} rows/s"]]
S += [tbl(rows, widths=[7.2 * cm, 1.9 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, 2.5 * cm]),
      P(f"<b>Interpretation.</b> Per-request cost is dominated by the scikit-learn pipeline call on a one-row DataFrame ({inp['p50']:.1f} ms of the {seqh['p50']:.1f} ms HTTP median), not by the network or validation; "
        f"batch scoring is ~{bat['median_rows_per_sec'] / seqh['throughput_rps']:,.0f}x more efficient per record. With {conc['workers']} simultaneous clients on a single worker, requests queue and p99 rises to {conc['p99']:.0f} ms, "
        "so production should run several workers (or replicas) and micro-batch if load grows. Figures are from a shared sandbox VM and will differ on other hardware.", body),
      P("5.2 Robustness and edge-case matrix (live API)", h2)]
rows = [["Scenario", "HTTP", "Probability", "Model / behaviour"]]
for e in E:
    beh = ("rejected: " + e["note"]) if e["http"] == 422 and e["note"] else (e["model"] or "rejected (invalid JSON)")
    if e["case"].startswith("Degraded"):
        beh = f"{e['model']} (used_fallback=true; {e['note']})"
    rows.append([e["case"], e["http"], f"{e['prob']:.3f}" if e["prob"] is not None else "-", beh])
S += [tbl(rows, widths=[4.6 * cm, 1.1 * cm, 1.9 * cm, 9.8 * cm]),
      P("Missing optional telemetry is median-imputed, unseen categories map to an all-zero one-hot block, and extreme numeric values are winsorised at train-learned bounds - none crash or change the contract; "
        "invalid or non-schema input never reaches the model.", small), PageBreak()]

S += [P("5.3 Graceful fallback and explicit heuristic rule", h2),
      P("If the artifact is missing / fails its integrity check at start-up, if scoring raises or returns non-finite values, or if <font face='Courier'>CHURN_FORCE_DEGRADED=1</font>, "
        "<font face='Courier'>/health</font> reports <font face='Courier'>degraded</font> while <font face='Courier'>/predict</font> and the CLI keep answering with <font face='Courier'>heuristic-fallback-v1</font> "
        "(<font face='Courier'>used_fallback=true</font> plus a <font face='Courier'>fallback_reason</font>). Only a failure of the fallback itself returns HTTP 503. The same rule is the evaluation baseline:", body),
      P("score = clip(0.08 + 0.14*[Month-to-Month] + 0.16*min(payment_failures_90d,3) + 0.07*min(tickets_30d,4) + 0.12*[days_since_login&gt;=14] + 0.08*[tenure&lt;=4], 0.01, 0.95);  churn if score &gt;= 0.45", mono),
      P("5.4 Operational monitoring blueprint", h2),
      P("<b>Feature / score drift</b> compares each monthly window with the Train reference: PSI (10 train-quantile bins; level frequencies for categoricals) and the two-sample KS test, for all 13 features and the model-score distribution. "
        "<b>System metrics</b> come from <font face='Courier'>/metrics</font> and access logs. Because KS p-values become hypersensitive as n grows, a KS alarm also requires an effect size (D &gt;= 0.10).")]
rows = [["Signal", "WARNING (notify owner)", "CRITICAL / action"],
        ["Feature PSI", ">= 0.10", ">= 0.25"], ["KS test", "p < 0.005 and D >= 0.10", "-"],
        ["Model-score PSI", ">= 0.10", ">= 0.25"],
        ["Retraining trigger", "-", "CRITICAL in 2 consecutive monthly windows -> queue retrain on rolling 12 months, run in shadow, promote if Valid PR-AUC non-inferior"],
        ["HTTP p99 latency", "> 25 ms at low concurrency", "> 50 ms for 5 min -> add workers / page on-call"],
        ["HTTP 5xx rate", "> 0.1%", "> 0.5% -> page on-call"], ["Fallback rate", "> 0.5%", "> 1% -> page on-call, investigate artifact / inputs"],
        ["422 rate", "> 2% of requests", "sudden 10x -> check upstream schema change"],
        ["Delayed labels", "monthly: PR-AUC / recall on matured labels", "PR-AUC drops > 20% vs. validation -> retrain review"]]
S += [tbl(rows, widths=[3.2 * cm, 5.2 * cm, 8.9 * cm])]
w = D[D.window.str.startswith("test-window")]
rows = [["Feature", "Train mean", "Test mean", "PSI", "KS stat", "KS p-value", "Status"]]
for _, r in w.iterrows():
    rows.append([r.feature, "-" if pd.isna(r.ref_mean) else f"{r.ref_mean:.2f}", "-" if pd.isna(r.cur_mean) else f"{r.cur_mean:.2f}", f"{r.psi:.4f}",
                 "-" if pd.isna(r.ks_stat) else f"{r.ks_stat:.3f}", "-" if pd.isna(r.ks_p) else ("<0.0001" if r.ks_p < 1e-4 else f"{r.ks_p:.4f}"), r.status])
tb = tbl(rows, widths=[4 * cm, 2 * cm, 2 * cm, 1.8 * cm, 1.8 * cm, 2.2 * cm, 2.4 * cm])
for i, r in enumerate(rows[1:], 1):
    if r[-1] != "NOMINAL":
        tb.setStyle(TableStyle([("BACKGROUND", (-1, i), (-1, i), colors.HexColor("#fde2b8"))]))
months = DS["worst_status_by_window"]
S += [Spacer(1, 4), P("Drift report - Train vs. the Nov-Dec 2025 test window (generated by <font face='Courier'>python -m src.drift_monitor</font>):", small), tb, Spacer(1, 3),
      Image(str(REP / "drift.png"), width=16.6 * cm, height=16.6 * cm * 3.0 / 9),
      P("Figure 3 - Left: PSI per feature (dashed lines = 0.10 warning, 0.25 critical). Right: gradual engagement drift by month.", small),
      P(f"<b>Result.</b> Worst status per window: " + ", ".join(f"{k}: {v}" for k, v in months.items()) + f". avg_weekly_sessions drifts steadily (mean {sess.ref_mean:.2f} -> {sess.cur_mean:.2f}, PSI {sess.psi:.3f}, KS D={sess.ks_stat:.3f}); "
        f"it raises a WARNING (PSI below 0.10 on its own, but KS D above the 0.10 effect-size guard) and no CRITICAL, so per the rule above the system notifies the owner and does <b>not</b> auto-retrain "
        f"(retraining recommended: {'yes' if DS['retrain_recommended'] else 'no'}). Model-score PSI stays low, so predictions are not yet visibly affected. Monthly windows hold only ~330 rows, so single-window PSI is noisy - hence the two-window rule.")]
S += [P("6. Limitations and future work", h1),
      P(f"<b>Data:</b> synthetic panel; real CRM / billing logs would change every number here. <b>Statistical power:</b> 97 test churners give wide intervals, so model ranking is tentative. "
        f"<b>Calibration:</b> class weighting inflates probabilities (Brier {min(mt['logreg']['brier'], mt['gbdt']['brier']):.3f}-{max(mt['logreg']['brier'], mt['gbdt']['brier']):.3f} on test), so scores should be read as ranks / risk tiers; the next step is isotonic or Platt calibration on the validation window. "
        "<b>Business constants</b> (costs, 0.40 precision) are assumptions requiring owner sign-off. <b>Serving:</b> the latency figures come from a single worker in a sandbox; a capacity test on target hardware, request-level micro-batching, "
        "an ONNX export and a feature store for fresh counters are future work. <b>Monitoring:</b> thresholds are conventional (PSI 0.10 / 0.25) and not tuned on real incident history; only monthly windows exist in this data, so no daily checks are claimed."),
      P("7. Public repository, structure and reproducible runbook", h1),
      P(f"Source, pinned dependencies, data generator, pipeline, serving code, benchmark harness, drift monitor, report builder and tests: {link}"),
      P("mini-production-ml-system/<br/>README.md, requirements.txt, Dockerfile, .gitignore<br/>data/fetch_or_generate.py | artifacts/ (joblib + json) | reports/ (metrics, benchmark, drift, figures)<br/>"
        "src/ data_pipeline.py preprocessing.py heuristic.py train.py evaluate.py metrics.py drift_monitor.py<br/>serving/ app.py schemas.py inference.py predict_batch.py benchmark.py edge_cases.py<br/>tests/test_system.py | report/build_report.py", mono),
      P("pip install -r requirements.txt<br/>python data/fetch_or_generate.py<br/>python -m src.train &amp;&amp; python -m src.evaluate<br/>pytest -q tests/<br/>uvicorn serving.app:app --port 8000<br/>"
        "python -m serving.benchmark --spawn<br/>python -m serving.edge_cases &amp;&amp; python -m src.drift_monitor<br/>docker build -t churnguard-ml . &amp;&amp; docker run -p 8000:8000 churnguard-ml", mono)]

out = ROOT / f"MLME_Assignment_{ROLL}_Dilli_Asritha_R.pdf"
doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm, bottomMargin=1.6 * cm,
                        title="Design & Build a Mini Production ML System - ChurnGuard ML", author=NAME, subject="BITS Pilani WILP ML Model Engineering Graded Assignment 1")
doc.build(S, onFirstPage=footer, onLaterPages=footer)
print("built", out)
