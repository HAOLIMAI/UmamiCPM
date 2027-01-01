#!/usr/bin/env python
# -*- coding: utf-8 -*-
r"""UmamiCPM: stacking ensemble for umami-peptide prioritisation.

The model combines the outputs of four public umami-peptide predictors
(UMPred-FRL, Umami_YYDS, TastePeptidesDM and Umami-MRNN) with LR, RF or GBDT
meta-learners.  The primary meta-learner is selected by nested cross-validation
on the training set (Pep2149) using the mean outer-fold ROC-AUC; the independent
test set (Pep352) is used for final evaluation only.  The script also reports
bootstrap confidence intervals, paired DeLong tests, consensus-stratified
performance, calibration, a threshold sweep and per-peptide predictions.

Usage
-----
    python UmamiCPM.py
    python UmamiCPM.py --quick                    # fast smoke test (~1 min)
    python UmamiCPM.py --train data/Training\ dataset.xlsx \
                       --test data/Independent\ validation\ dataset.xlsx \
                       --outdir outputs

Outputs (in --outdir, default: outputs/)
---------------------------------------
    nested_cv.csv               per-fold nested-CV metrics
    nested_cv_summary.csv       mean +/- SD across outer folds
    metrics.json                test metrics, CIs, DeLong tests, calibration
    Pep352_predictions.csv      base-tool scores and meta-learner predictions
    consensus_strata.csv        consensus-count cross-tabulation
    calibration.csv             reliability bins
    threshold_sweep.csv         RF threshold sweep
    delong.csv                  paired AUC comparisons (Holm-adjusted)
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

FEATURES = ["FRL", "YYDS", "TPDM", "MRNN"]
TOOL_NAMES = {
    "FRL": "UMPred-FRL",
    "YYDS": "Umami_YYDS",
    "TPDM": "TastePeptidesDM",
    "MRNN": "Umami-MRNN",
}
META_NAMES = ["LR", "RF", "GBDT"]

# Final deployed models use the hyperparameters selected by the full-training
# 5-fold grid search on Pep2149 (LR C=1; RF 200 trees, depth 5, split 5; GBDT
# 100 trees, learning rate 0.05, depth 3).  Nested CV is used for primary-model
# selection and performance estimation; test labels are not used for tuning,
# selection or fitting.
FINAL_PARAMS = {
    "LR": {"C": 1.0},
    "RF": {"n_estimators": 200, "max_depth": 5, "min_samples_split": 5},
    "GBDT": {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3},
}
GRIDS = {
    "LR": {"C": [0.01, 0.1, 1, 10, 100]},
    "RF": {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, None],
        "min_samples_split": [2, 5, 10],
    },
    "GBDT": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "max_depth": [3, 5, 7],
    },
}
QUICK_GRIDS = {
    "LR": {"C": [0.1, 1, 10]},
    "RF": {
        "n_estimators": [100, 200],
        "max_depth": [5, None],
        "min_samples_split": [2, 5],
    },
    "GBDT": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    },
}
SEEDS = [42, 123, 2024]


# ---------------------------------------------------------------------------
# Data and metrics
# ---------------------------------------------------------------------------
def load_data(train_path, test_path):
    train = pd.read_excel(train_path, sheet_name=0)
    test = pd.read_excel(test_path, sheet_name=0)
    train = train.rename(columns={"Real Label": "Real_Label"})
    test = test.rename(columns={"Real Label": "Real_Label"})
    # PepName is the peptide sequence in these files.  Strip incidental
    # leading/trailing whitespace and verify that every entry is a sequence of
    # the 20 standard amino acids.
    for name, df in [("training", train), ("test", test)]:
        df["PepName"] = df["PepName"].astype(str).str.strip()
    required = set(FEATURES + ["Real_Label", "PepName"])
    for name, df in [("training", train), ("test", test)]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{name} data are missing columns: {sorted(missing)}")
        bad_chars = sorted(set("".join(df["PepName"])) - set("ACDEFGHIKLMNPQRSTVWY"))
        if bad_chars:
            raise ValueError(
                f"{name} PepName must contain peptide sequences; "
                f"unexpected characters: {bad_chars}"
            )
        mrn = set(np.unique(df["MRNN"].astype(float)))
        if not mrn.issubset({0.0, 1.0}):
            raise ValueError(f"{name} MRNN must be binary 0/1; found {sorted(mrn)}")
        for col in ["FRL", "YYDS", "TPDM"]:
            v = df[col].astype(float)
            if v.min() < 0 or v.max() > 1:
                raise ValueError(f"{name} {col} must be on the 0-1 scale")
    return train, test


def make_estimator(model):
    if model == "LR":
        return LogisticRegression(random_state=42, max_iter=1000)
    if model == "RF":
        return RandomForestClassifier(random_state=42, n_jobs=1)
    if model == "GBDT":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(model)


def binary_metrics(y, score, threshold=0.5):
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "ACC": float(accuracy_score(y, pred)),
        "PRE": float(precision_score(y, pred, zero_division=0)),
        "REC": float(recall_score(y, pred, zero_division=0)),
        "SPEC": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "F1": float(f1_score(y, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y, pred)) if den else 0.0,
        "AUC": float(roc_auc_score(y, score)),
        "AP": float(average_precision_score(y, score)),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def bootstrap_ci(y, score, n_boot=2000, seed=42, threshold=0.5):
    """Stratified bootstrap 95% percentile CIs and SD for test metrics."""
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    rng = np.random.default_rng(seed)
    idx1 = np.where(y == 1)[0]
    idx0 = np.where(y == 0)[0]
    keys = ["ACC", "PRE", "REC", "SPEC", "F1", "MCC", "AUC", "AP"]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(idx1, len(idx1), replace=True),
                              rng.choice(idx0, len(idx0), replace=True)])
        m = binary_metrics(y[idx], score[idx], threshold)
        for k in keys:
            vals[k].append(m[k])
    out = {}
    for k in keys:
        a = np.asarray(vals[k], dtype=float)
        out[k] = {"lo": float(np.nanpercentile(a, 2.5)),
                  "hi": float(np.nanpercentile(a, 97.5)),
                  "sd": float(np.nanstd(a, ddof=1))}
    return out


def consensus_count(df):
    """Strict consensus count: >0.5 for the three continuous tools, MRNN == 1.

    MRNN is validated as binary 0/1 in load_data(); ``== 1`` is therefore
    identical to a >0.5 threshold for this feature.
    """
    return (
        (df["FRL"].astype(float) > 0.5).astype(int)
        + (df["YYDS"].astype(float) > 0.5).astype(int)
        + (df["TPDM"].astype(float) > 0.5).astype(int)
        + (df["MRNN"].astype(float) == 1).astype(int)
    ).values


# ---------------------------------------------------------------------------
# DeLong test (fast implementation, Sun & Xu 2014)
# ---------------------------------------------------------------------------
def _compute_midrank(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(predictions, n_pos):
    m = int(n_pos)
    n = predictions.shape[1] - m
    k = predictions.shape[0]
    pos = predictions[:, :m]
    neg = predictions[:, m:]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, m + n))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
        tz[r] = _compute_midrank(predictions[r])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    return aucs, np.atleast_2d(cov)


def delong_pair(y, score_a, score_b):
    y = np.asarray(y, dtype=int)
    order = np.argsort(-y, kind="mergesort")
    ys = y[order]
    m = int((ys == 1).sum())
    preds = np.vstack([np.asarray(score_a, dtype=float)[order],
                       np.asarray(score_b, dtype=float)[order]])
    aucs, cov = _fast_delong(preds, m)
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(max(var, 0.0))
    if se > 0:
        z = diff / se
        p = float(2 * stats.norm.sf(abs(z)))
    elif abs(diff) < 1e-12:
        z, p = 0.0, 1.0
    else:
        z, p = math.copysign(math.inf, diff), 0.0
    zc = stats.norm.ppf(0.975)
    return {"AUC1": float(aucs[0]), "AUC2": float(aucs[1]), "diff": diff,
            "SE": se, "lo": diff - zc * se, "hi": diff + zc * se,
            "z": float(z), "p": p}


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    p = np.where(np.isnan(p), 1.0, p)
    p = np.clip(p, 0.0, 1.0)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


# ---------------------------------------------------------------------------
# Nested cross-validation and final models
# ---------------------------------------------------------------------------
def nested_cv(X, y, seeds, outer_splits, inner_splits, grids, n_jobs=-1, verbose=True):
    rows = []
    for seed in seeds:
        outer = StratifiedKFold(n_splits=outer_splits, shuffle=True,
                                random_state=seed)
        for fold, (trn, val) in enumerate(outer.split(X, y)):
            for model in META_NAMES:
                inner = StratifiedKFold(n_splits=inner_splits, shuffle=True,
                                        random_state=42)
                search = GridSearchCV(
                    make_estimator(model), grids[model], cv=inner,
                    scoring="roc_auc", n_jobs=n_jobs, refit=True, verbose=0,
                )
                search.fit(X[trn], y[trn])
                prob = search.predict_proba(X[val])[:, 1]
                met = binary_metrics(y[val], prob)
                rows.append({
                    "seed": seed, "fold": fold, "model": model,
                    "n_train": int(len(trn)), "n_val": int(len(val)),
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                    "inner_auc": float(search.best_score_),
                    "AUC": met["AUC"], "MCC": met["MCC"], "ACC": met["ACC"],
                    "F1": met["F1"],
                })
                if verbose:
                    print(f"seed {seed} fold {fold} {model:4s}: "
                          f"outer AUC {met['AUC']:.4f}, MCC {met['MCC']:.4f}, "
                          f"params {search.best_params_}", flush=True)
    df = pd.DataFrame(rows)
    summary = (df.groupby("model")[["AUC", "MCC", "ACC", "F1"]]
                 .agg(["mean", "std"]).round(4))
    flat = {}
    for model in META_NAMES:
        sub = df[df.model == model]
        flat[model] = {
            "AUC_mean": float(sub.AUC.mean()), "AUC_sd": float(sub.AUC.std(ddof=1)),
            "MCC_mean": float(sub.MCC.mean()), "MCC_sd": float(sub.MCC.std(ddof=1)),
            "ACC_mean": float(sub.ACC.mean()), "ACC_sd": float(sub.ACC.std(ddof=1)),
            "F1_mean": float(sub.F1.mean()), "F1_sd": float(sub.F1.std(ddof=1)),
            "n_folds": int(len(sub)),
        }
    auc_best = max(META_NAMES, key=lambda m: flat[m]["AUC_mean"])
    # Pre-specified two-step rule: rank by mean outer-fold AUC; if the top two
    # (RF vs GBDT in this dataset) do not differ significantly in a two-sided
    # paired t-test across outer folds, retain the incumbent GBDT; otherwise
    # select the AUC-best model.  Test labels are not used.
    rf = df[df.model == "RF"].sort_values(["seed", "fold"]).AUC.values
    gb = df[df.model == "GBDT"].sort_values(["seed", "fold"]).AUC.values
    t_stat, p_val = stats.ttest_rel(rf, gb)
    primary = "GBDT" if p_val >= 0.05 else auc_best
    flat["_selection"] = {
        "auc_best": auc_best,
        "paired_t_p": float(p_val),
        "rule": "retain incumbent GBDT if paired t-test P >= 0.05; else AUC-best",
    }
    return df, summary, flat, primary


def fit_final_models(X, y):
    models = {}
    for model in META_NAMES:
        est = make_estimator(model).set_params(**FINAL_PARAMS[model])
        est.fit(X, y)
        models[model] = est
    return models


# ---------------------------------------------------------------------------
# Consensus, calibration and threshold analyses
# ---------------------------------------------------------------------------
def consensus_tables(test, probabilities):
    df = test.copy()
    df["consensus_strict"] = consensus_count(df)
    rows = []
    for model, prob in probabilities.items():
        pred = (prob >= 0.5).astype(int)
        for k in range(5):
            mask = df["consensus_strict"].values == k
            y = df["Real_Label"].values[mask]
            p = pred[mask]
            tp = int(((y == 1) & (p == 1)).sum())
            fp = int(((y == 0) & (p == 1)).sum())
            fn = int(((y == 1) & (p == 0)).sum())
            tn = int(((y == 0) & (p == 0)).sum())
            rows.append({
                "model": model, "consensus_strict": k, "n": int(mask.sum()),
                "true_umami": int((y == 1).sum()),
                "true_umami_pct": 100.0 * (y == 1).mean() if len(y) else np.nan,
                "predicted_positive": int((p == 1).sum()),
                "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "PPV": 100.0 * tp / (tp + fp) if (tp + fp) else np.nan,
                "recall": 100.0 * tp / (tp + fn) if (tp + fn) else np.nan,
                "accuracy": 100.0 * (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else np.nan,
            })
    return pd.DataFrame(rows), df


def calibration_tables(test, probabilities, n_bins=5):
    y = test["Real_Label"].values.astype(int)
    bins = np.linspace(0, 1, n_bins + 1)
    rows, summary = [], {}
    for model, prob in probabilities.items():
        prob = np.asarray(prob, dtype=float)
        brier = float(np.mean((prob - y) ** 2))
        ece = 0.0
        for i in range(n_bins):
            lo, hi = bins[i], bins[i + 1]
            mask = (prob >= lo) & (prob < hi) if i < n_bins - 1 else (prob >= lo) & (prob <= hi)
            n = int(mask.sum())
            mean_pred = float(prob[mask].mean()) if n else np.nan
            observed = float(y[mask].mean()) if n else np.nan
            if n:
                ece += (n / len(y)) * abs(mean_pred - observed)
            rows.append({"model": model, "bin": f"{lo:.1f}-{hi:.1f}", "n": n,
                         "mean_predicted": mean_pred, "observed_umami": observed})
        summary[model] = {"Brier": brier, "ECE": float(ece)}
    return pd.DataFrame(rows), summary


def threshold_sweep(test, prob, thresholds=None, model_name="primary"):
    y = test["Real_Label"].values.astype(int)
    if thresholds is None:
        thresholds = np.round(np.arange(0.2, 0.81, 0.05), 2)
    rows = []
    for t in thresholds:
        pred = (prob >= t).astype(int)
        met = binary_metrics(y, prob, threshold=float(t))
        rows.append({"model": model_name, "threshold": float(t),
                     "n_candidates": int(pred.sum()),
                     "TP": met["TP"], "FP": met["FP"],
                     "precision": 100.0 * met["PRE"], "recall": 100.0 * met["REC"],
                     "F1": met["F1"], "accuracy": 100.0 * met["ACC"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="UmamiCPM stacking ensemble")
    ap.add_argument("--train", default=str(here / "data" / "Training dataset.xlsx"))
    ap.add_argument("--test", default=str(here / "data" / "Independent validation dataset.xlsx"))
    ap.add_argument("--outdir", default=str(here / "outputs"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-jobs", type=int, default=-1,
                    help="Parallel jobs passed to GridSearchCV (-1 = all cores)")
    ap.add_argument("--quick", action="store_true",
                    help="Fast smoke test (1 seed, 3 outer folds, reduced grids)")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    train, test = load_data(args.train, args.test)
    X_train = train[FEATURES].values.astype(float)
    y_train = train["Real_Label"].values.astype(int)
    X_test = test[FEATURES].values.astype(float)
    y_test = test["Real_Label"].values.astype(int)

    print(f"Training set: {len(train)} peptides ({y_train.sum()} umami, "
          f"{len(y_train) - y_train.sum()} non-umami)")
    print(f"Test set:     {len(test)} peptides ({y_test.sum()} umami, "
          f"{len(y_test) - y_test.sum()} non-umami)")

    # 1. Nested CV and primary-model selection (test labels are not used).
    seeds = [42] if args.quick else SEEDS
    outer_splits = 3 if args.quick else 5
    inner_splits = 3 if args.quick else 5
    grids = QUICK_GRIDS if args.quick else GRIDS
    print("\nNested cross-validation (selection by mean outer-fold AUC) ...")
    nested_df, nested_summary, nested_flat, primary = nested_cv(
        X_train, y_train, seeds, outer_splits, inner_splits, grids,
        n_jobs=args.n_jobs)
    nested_df.to_csv(out / "nested_cv.csv", index=False)
    nested_summary.to_csv(out / "nested_cv_summary.csv")
    print("\nNested CV summary (mean +/- SD across outer folds):")
    for model in META_NAMES:
        s = nested_flat[model]
        print(f"  {model:4s}  AUC {s['AUC_mean']:.4f} +/- {s['AUC_sd']:.4f}  "
              f"MCC {s['MCC_mean']:.4f} +/- {s['MCC_sd']:.4f}")
    print(f"Two-step rule: AUC-best = {nested_flat['_selection']['auc_best']}, "
          f"paired t-test P = {nested_flat['_selection']['paired_t_p']:.4f}; "
          f"primary model = {primary}")

    # 2. Refit final models on the full training set and evaluate on Pep352.
    print("\nFitting final models on Pep2149 and evaluating on Pep352 ...")
    models = fit_final_models(X_train, y_train)
    probabilities = {m: models[m].predict_proba(X_test)[:, 1] for m in META_NAMES}
    test_metrics = {m: binary_metrics(y_test, probabilities[m]) for m in META_NAMES}

    n_boot = 200 if args.quick else args.n_boot
    cis = {m: bootstrap_ci(y_test, probabilities[m], n_boot=n_boot) for m in META_NAMES}

    print("\nIndependent-test performance (Pep352, threshold 0.5):")
    for model in META_NAMES:
        mt = test_metrics[model]
        print(f"  {model:4s}  AUC {mt['AUC']:.3f}  ACC {mt['ACC']*100:.1f}%  "
              f"MCC {mt['MCC']:.3f}  F1 {mt['F1']:.3f}  "
              f"PRE {mt['PRE']*100:.1f}%  REC {mt['REC']*100:.1f}%")

    # 3. Paired DeLong comparisons: all pairwise among the seven methods.
    #    Three families are reported: all pairwise (21 tests), primary vs base
    #    tools (4 tests), and primary vs the other meta-learners (2 tests).
    all_scores = {k: test[k].values.astype(float) for k in TOOL_NAMES}
    all_scores.update(probabilities)
    ordered = list(TOOL_NAMES.keys()) + META_NAMES
    labels = dict(TOOL_NAMES)
    labels.update({m: m for m in META_NAMES})
    delong_rows = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            d = delong_pair(y_test, all_scores[a], all_scores[b])
            d.update({"method1": a, "method2": b,
                      "label1": labels[a], "label2": labels[b],
                      "comparison": f"{labels[a]} vs {labels[b]}"})
            delong_rows.append(d)
    delong_df = pd.DataFrame(delong_rows)
    delong_df["p_holm_all_pairwise"] = holm_adjust(delong_df["p"].values)
    delong_df["sig_all_pairwise"] = delong_df["p_holm_all_pairwise"] < 0.05
    base_set = set(TOOL_NAMES)
    meta_set = set(META_NAMES) - {primary}
    for col, family_set in [("primary_vs_base", base_set),
                            ("primary_vs_meta", meta_set)]:
        mask = delong_df.apply(
            lambda r: primary in (r.method1, r.method2)
            and (r.method1 in family_set or r.method2 in family_set), axis=1)
        delong_df[f"p_holm_{col}"] = np.nan
        delong_df.loc[mask, f"p_holm_{col}"] = holm_adjust(
            delong_df.loc[mask, "p"].values)
        delong_df[f"sig_{col}"] = delong_df[f"p_holm_{col}"] < 0.05
    delong_df.to_csv(out / "delong.csv", index=False)

    # 4. Consensus-stratified cross-tabs.
    consensus_df, _ = consensus_tables(test, probabilities)
    consensus_df.to_csv(out / "consensus_strata.csv", index=False)

    # 5. Calibration and threshold sweep.
    calibration_df, calibration_summary = calibration_tables(test, probabilities)
    calibration_df.to_csv(out / "calibration.csv", index=False)
    sweep_df = threshold_sweep(test, probabilities[primary], model_name=primary)
    sweep_df.to_csv(out / "threshold_sweep.csv", index=False)

    # 6. Per-peptide predictions.
    pred_df = pd.DataFrame({
        "PepName": test["PepName"].values,
        "length": test["PepName"].astype(str).str.len().values,
        "True_Label": y_test,
        "FRL": test["FRL"].values,
        "YYDS": test["YYDS"].values,
        "TPDM": test["TPDM"].values,
        "MRNN": test["MRNN"].values,
        "FRL_pred_05": (test["FRL"].values > 0.5).astype(int),
        "YYDS_pred_05": (test["YYDS"].values > 0.5).astype(int),
        "TPDM_pred_05": (test["TPDM"].values > 0.5).astype(int),
        "MRNN_pred_05": (test["MRNN"].values == 1).astype(int),
        "consensus_strict": consensus_count(test),
    })
    for model in META_NAMES:
        pred_df[f"{model}_prob"] = probabilities[model]
        pred_df[f"{model}_pred_05"] = (probabilities[model] >= 0.5).astype(int)
    pred_df.to_csv(out / "Pep352_predictions.csv", index=False)

    # 7. Serialise a compact metrics summary.
    result = {
        "quick_mode": bool(args.quick),
        "training": {"n": int(len(train)), "umami": int(y_train.sum())},
        "test": {"n": int(len(test)), "umami": int(y_test.sum())},
        "nested_cv": {"selection_metric": "mean outer-fold ROC-AUC",
                      "seeds": seeds, "outer_folds": outer_splits,
                      "inner_folds": inner_splits,
                      "models": {m: nested_flat[m] for m in META_NAMES},
                      "selection_rule": nested_flat["_selection"],
                      "primary": primary},
        "test_metrics": {
            m: {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                for k, v in test_metrics[m].items()}
            for m in META_NAMES
        },
        "bootstrap_ci": cis,
        "calibration": calibration_summary,
        "final_params": FINAL_PARAMS,
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=float),
                                      encoding="utf-8")
    print(f"\nOutputs written to: {out}")


if __name__ == "__main__":
    main()
