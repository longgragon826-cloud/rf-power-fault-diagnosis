"""Task 4: Zero-aging-prior anomaly detection (NASA) & industrial uncertainty/audit (AI4I).

Part A (NASA Power Devices):
- Excludes 4 SMU-confounded features (I_D_max, V_leak_max, I_leak_vmax, I_leak_slope) & R_off_vmax
- Uses 10 pure physical features with log transform on wide-range currents/resistances/noises
- 0 aged samples in training: 5-fold CV on 20 new MOSFETs (+ 40 all-new cohort reference)
- Compares Robust Mahalanobis (MinCovDet), PCA (T^2 + SPE), One-Class SVM, Isolation Forest, LOF

Part B (AI4I 2020):
- Same 5-fold StratifiedKFold as Task 1 with XGBoost (class_weight)
- Probability Calibration: Uncalibrated vs Platt Scaling (Sigmoid) vs Isotonic (ECE, Brier, LogLoss)
- Mondrian Split Conformal Prediction (class-conditional coverage) at alpha in {0.02, 0.05, 0.10}
- Confident Learning noisy-label audit against AI4I's 27 known label-inconsistency records
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.covariance import LedoitWolf, MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedShuffleSplit
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data.load_ai4i import NUMERIC_FEATURE_COLS, load_ai4i_dataset, resolve_project_path

PURE_PHYSICAL_FEATURES = [
    "V_GE_th",
    "V_GE_th_slope",
    "V_BR",
    "V_BR_slope",
    "I_leak_50V",
    "I_leak_100V",
    "R_off_100V",
    "curve_noise_turnon",
    "curve_noise_leakage",
    "curve_noise_breakdown",
]

LOG_TRANSFORM_COLS = {
    "I_leak_50V",
    "I_leak_100V",
    "R_off_100V",
    "curve_noise_turnon",
    "curve_noise_leakage",
    "curve_noise_breakdown",
}


def _extract_pure_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for c in PURE_PHYSICAL_FEATURES:
        vals = df[c].to_numpy(dtype=float)
        if c in LOG_TRANSFORM_COLS:
            vals = np.log10(np.maximum(np.abs(vals), 1e-12))
        cols.append(vals)
    return np.column_stack(cols)


def _recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.05) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = np.where(fpr <= max_fpr)[0]
    return float(tpr[valid[-1]]) if len(valid) > 0 else 0.0


def _score_zero_prior_model(
    model_name: str,
    X_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-prior anomaly detector ONLY on healthy X_tr and return (train_scores, test_scores)."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    n_tr, d = X_tr_s.shape

    if model_name == "Robust_Mahalanobis_MinCovDet":
        # Project to numerical full-rank subspace (removes exact collinearity between log10(|I_leak_100V|) and log10(R_off_100V))
        _, svals, _ = np.linalg.svd(X_tr_s, full_matrices=False)
        eff_rank = int(np.sum(svals > 1e-6))
        if eff_rank < d:
            pca_fr = PCA(n_components=eff_rank, random_state=seed).fit(X_tr_s)
            X_tr_m = pca_fr.transform(X_tr_s)
            X_te_m = pca_fr.transform(X_te_s)
        else:
            X_tr_m, X_te_m = X_tr_s, X_te_s
        dm = X_tr_m.shape[1]
        try:
            mcd = MinCovDet(support_fraction=0.90, random_state=seed)
            mcd.fit(X_tr_m)
            loc = mcd.location_
            cov = mcd.covariance_ + 1e-3 * np.eye(dm)
        except Exception:
            lw = LedoitWolf().fit(X_tr_m)
            loc = lw.location_
            cov = lw.covariance_ + 1e-3 * np.eye(dm)
        inv_cov = np.linalg.pinv(cov)
        tr_diff = X_tr_m - loc
        te_diff = X_te_m - loc
        s_tr = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", tr_diff, inv_cov, tr_diff), 0.0))
        s_te = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", te_diff, inv_cov, te_diff), 0.0))
        return s_tr, s_te

    if model_name == "PCA_T2_SPE":
        max_comp = max(2, min(n_tr - 2, d - 1))
        pca_full = PCA(n_components=max_comp, random_state=seed).fit(X_tr_s)
        cumvar = np.cumsum(pca_full.explained_variance_ratio_)
        k = int(np.searchsorted(cumvar, 0.90) + 1)
        k = max(2, min(k, max_comp))
        pca = PCA(n_components=k, random_state=seed).fit(X_tr_s)

        z_tr = pca.transform(X_tr_s)
        z_te = pca.transform(X_te_s)
        eigvals = np.maximum(pca.explained_variance_, 1e-6)
        t2_tr = np.sum((z_tr ** 2) / eigvals, axis=1)
        t2_te = np.sum((z_te ** 2) / eigvals, axis=1)

        rec_tr = pca.inverse_transform(z_tr)
        rec_te = pca.inverse_transform(z_te)
        spe_tr = np.sum((X_tr_s - rec_tr) ** 2, axis=1)
        spe_te = np.sum((X_te_s - rec_te) ** 2, axis=1)

        scale_t2 = float(np.percentile(t2_tr, 95)) + 1e-6
        scale_spe = float(np.percentile(spe_tr, 95)) + 1e-6
        return (t2_tr / scale_t2 + spe_tr / scale_spe), (t2_te / scale_t2 + spe_te / scale_spe)

    if model_name == "OneClassSVM_RBF":
        clf = OneClassSVM(kernel="rbf", nu=0.10, gamma="scale").fit(X_tr_s)
        return -clf.decision_function(X_tr_s), -clf.decision_function(X_te_s)

    if model_name == "IsolationForest":
        clf = IsolationForest(n_estimators=200, contamination="auto", random_state=seed).fit(X_tr_s)
        return -clf.score_samples(X_tr_s), -clf.score_samples(X_te_s)

    if model_name == "LOF_Novelty":
        n_nb = max(2, min(5, n_tr - 1))
        clf = LocalOutlierFactor(n_neighbors=n_nb, novelty=True).fit(X_tr_s)
        return -clf.decision_function(X_tr_s), -clf.decision_function(X_te_s)

    raise ValueError(f"Unknown anomaly model: {model_name}")


def run_nasa_zero_prior_anomaly(
    feat_csv: Path,
    n_folds: int,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run zero-aging-prior 5-fold anomaly detection on NASA power devices."""
    df = pd.read_csv(feat_csv)
    detectors = [
        "Robust_Mahalanobis_MinCovDet",
        "PCA_T2_SPE",
        "OneClassSVM_RBF",
        "IsolationForest",
        "LOF_Novelty",
    ]

    aged_df = df[df["cohort"] == "aged_mosfet"].reset_index(drop=True)
    X_aged = _extract_pure_matrix(aged_df)

    cohorts = [
        ("same_family_mosfet_5fold", df[df["cohort"] == "new_mosfet"].reset_index(drop=True), False),
        ("all_40_new_5fold", df[df["is_aged"] == 0].reset_index(drop=True), True),
    ]

    rows = []
    plot_score_store: dict[str, dict[str, np.ndarray]] = {}

    for cname, healthy_df, use_strat in cohorts:
        X_healthy = _extract_pure_matrix(healthy_df)
        if use_strat:
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(X_healthy, healthy_df["device_type"].to_numpy()))
        else:
            splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
            splits = list(splitter.split(X_healthy))

        for det in detectors:
            fold_rocs, fold_prs, fold_rec5 = [], [], []
            oof_healthy_scores = np.zeros(len(X_healthy), dtype=float)
            aged_fold_scores = []

            for tr_idx, va_idx in splits:
                X_tr = X_healthy[tr_idx]
                X_va_all = np.vstack([X_healthy[va_idx], X_aged])
                y_va_all = np.concatenate([np.zeros(len(va_idx), dtype=int), np.ones(len(X_aged), dtype=int)])

                _, s_te = _score_zero_prior_model(det, X_tr, X_va_all, seed=seed)
                oof_healthy_scores[va_idx] = s_te[: len(va_idx)]
                aged_fold_scores.append(s_te[len(va_idx) :])

                fold_rocs.append(float(roc_auc_score(y_va_all, s_te)))
                fold_prs.append(float(average_precision_score(y_va_all, s_te)))
                fold_rec5.append(_recall_at_fpr(y_va_all, s_te, max_fpr=0.05))

            mean_aged_scores = np.mean(np.vstack(aged_fold_scores), axis=0)
            pooled_y = np.concatenate([np.zeros(len(X_healthy), dtype=int), np.ones(len(X_aged), dtype=int)])
            pooled_s = np.concatenate([oof_healthy_scores, mean_aged_scores])

            rows.append(
                {
                    "cohort": cname,
                    "detector": det,
                    "n_healthy_total": int(len(X_healthy)),
                    "n_aged_test": int(len(X_aged)),
                    "roc_auc_mean": float(np.mean(fold_rocs)),
                    "roc_auc_std": float(np.std(fold_rocs)),
                    "pr_auc_mean": float(np.mean(fold_prs)),
                    "pr_auc_std": float(np.std(fold_prs)),
                    "recall_at_fpr5_mean": float(np.mean(fold_rec5)),
                    "recall_at_fpr5_std": float(np.std(fold_rec5)),
                    "pooled_roc_auc": float(roc_auc_score(pooled_y, pooled_s)),
                    "pooled_pr_auc": float(average_precision_score(pooled_y, pooled_s)),
                    "pooled_recall_at_fpr5": _recall_at_fpr(pooled_y, pooled_s, max_fpr=0.05),
                }
            )
            if cname == "same_family_mosfet_5fold":
                plot_score_store[det] = {"healthy": oof_healthy_scores, "aged": mean_aged_scores}

    res_df = pd.DataFrame(rows).sort_values(["cohort", "roc_auc_mean", "pr_auc_mean"], ascending=[True, False, False]).reset_index(drop=True)
    best_same = res_df[res_df["cohort"] == "same_family_mosfet_5fold"].iloc[0]
    best_det = str(best_same["detector"])
    return res_df, {"best_detector": best_det, "scores": plot_score_store[best_det]}


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) with uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            mask = (y_prob >= b0) & (y_prob <= b1)
        else:
            mask = (y_prob >= b0) & (y_prob < b1)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def _build_xgb_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", num_pipe, NUMERIC_FEATURE_COLS), ("cat", cat_pipe, ["Type"])],
        remainder="drop",
    )


def _fit_xgb_balanced(X_tr: pd.DataFrame, y_tr: np.ndarray, seed: int) -> Pipeline:
    pipe = Pipeline(
        [
            ("prep", _build_xgb_preprocessor()),
            (
                "clf",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=5,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=seed,
                    n_jobs=-1,
                    eval_metric="logloss",
                ),
            ),
        ]
    )
    sw = compute_sample_weight(class_weight="balanced", y=y_tr)
    pipe.fit(X_tr, y_tr, clf__sample_weight=sw)
    return pipe


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc)).reshape(-1, 1)


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def run_ai4i_uncertainty_and_audit(
    ai4i_csv: Path,
    cfg_t1: dict[str, Any],
    cfg_t4: dict[str, Any],
    seed: int,
    project_root: Path,
) -> dict[str, Any]:
    """Run Probability Calibration, Mondrian Conformal Prediction, and Confident Learning Audit on AI4I."""
    data = load_ai4i_dataset(
        csv_path=ai4i_csv,
        drop_cols=cfg_t1["drop_cols"],
        priority=cfg_t1["fault_priority"],
        missing_cols=cfg_t1["missing_cols"],
        missing_rate=float(cfg_t1["missing_rate"]),
        seed=seed,
        project_root=project_root,
    )
    X_clean: pd.DataFrame = data["X_clean"]
    y_bin: np.ndarray = data["y_binary"].to_numpy(dtype=int)
    raw_df = pd.read_csv(resolve_project_path(ai4i_csv, project_root))

    n_splits = int(cfg_t1["n_splits"])
    cal_frac = float(cfg_t4["calibration_fraction"])
    ece_bins = int(cfg_t4["ece_bins"])
    alphas = [float(a) for a in cfg_t4["conformal_alphas"]]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    n_samples = len(X_clean)

    # 1) Calibration & Mondrian Conformal Prediction (strictly inside each outer fold via proper_train/cal split)
    oof_probs: dict[str, np.ndarray] = {
        "Uncalibrated": np.zeros(n_samples, dtype=float),
        "Platt_Sigmoid": np.zeros(n_samples, dtype=float),
        "Isotonic": np.zeros(n_samples, dtype=float),
    }
    fold_cal_metrics: dict[str, list[dict[str, float]]] = {k: [] for k in oof_probs}

    # Store per-fold Mondrian conformal predictions using Platt_Sigmoid probabilities
    triage_fold_records: dict[float, list[dict[str, float]]] = {a: [] for a in alphas}
    triage_oof_sets: dict[float, tuple[np.ndarray, np.ndarray]] = {
        a: (np.zeros(n_samples, dtype=bool), np.zeros(n_samples, dtype=bool)) for a in alphas
    }

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_clean, y_bin)):
        X_tr_outer, y_tr_outer = X_clean.iloc[tr_idx], y_bin[tr_idx]
        X_va_outer, y_va_outer = X_clean.iloc[va_idx], y_bin[va_idx]

        # Inner stratified split: 75% proper_train / 25% calibration set
        sss = StratifiedShuffleSplit(n_splits=1, test_size=cal_frac, random_state=seed + fold_idx)
        pt_rel, cal_rel = next(sss.split(X_tr_outer, y_tr_outer))
        X_pt, y_pt = X_tr_outer.iloc[pt_rel], y_tr_outer[pt_rel]
        X_cal, y_cal = X_tr_outer.iloc[cal_rel], y_tr_outer[cal_rel]

        model = _fit_xgb_balanced(X_pt, y_pt, seed=seed)
        p_cal_raw = model.predict_proba(X_cal)[:, 1]
        p_va_raw = model.predict_proba(X_va_outer)[:, 1]

        # Platt scaling (Sigmoid on log-odds)
        platt = LogisticRegression(C=1e6, max_iter=1000)
        platt.fit(_logit(p_cal_raw), y_cal)
        p_cal_platt = platt.predict_proba(_logit(p_cal_raw))[:, 1]
        p_va_platt = platt.predict_proba(_logit(p_va_raw))[:, 1]

        # Isotonic regression
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(p_cal_raw, y_cal)
        p_va_iso = iso.predict(p_va_raw)

        preds_map = {
            "Uncalibrated": p_va_raw,
            "Platt_Sigmoid": p_va_platt,
            "Isotonic": p_va_iso,
        }
        for name, pv in preds_map.items():
            oof_probs[name][va_idx] = pv
            fold_cal_metrics[name].append(
                {
                    "ece": compute_ece(y_va_outer, pv, n_bins=ece_bins),
                    "brier": float(brier_score_loss(y_va_outer, pv)),
                    "log_loss": float(log_loss(y_va_outer, np.clip(pv, 1e-6, 1.0 - 1e-6))),
                    "pr_auc": float(average_precision_score(y_va_outer, pv)),
                }
            )

        # Mondrian Split Conformal Prediction on calibrated Platt probabilities
        # Nonconformity scores on cal set: s(x, 0) = p(1|x), s(x, 1) = 1 - p(1|x)
        cal_scores_0 = p_cal_platt[y_cal == 0]
        cal_scores_1 = 1.0 - p_cal_platt[y_cal == 1]

        for alpha in alphas:
            q0 = _conformal_quantile(cal_scores_0, alpha)
            q1 = _conformal_quantile(cal_scores_1, alpha)

            inc0 = p_va_platt <= q0
            inc1 = (1.0 - p_va_platt) <= q1
            triage_oof_sets[alpha][0][va_idx] = inc0
            triage_oof_sets[alpha][1][va_idx] = inc1

            auto_pass = inc0 & (~inc1)
            auto_reject = (~inc0) & inc1
            manual = ~(auto_pass | auto_reject)

            cov_all = float(np.where(y_va_outer == 0, inc0, inc1).mean())
            cov_norm = float(inc0[y_va_outer == 0].mean())
            cov_fault = float(inc1[y_va_outer == 1].mean())

            auto_mask = auto_pass | auto_reject
            auto_pred = np.where(auto_reject, 1, 0)
            auto_acc = float((auto_pred[auto_mask] == y_va_outer[auto_mask]).mean()) if auto_mask.any() else 1.0
            auto_rej_prec = float((y_va_outer[auto_reject] == 1).mean()) if auto_reject.any() else 0.0
            miss_rate = float(((y_va_outer == 1) & auto_pass).sum() / max((y_va_outer == 1).sum(), 1))

            triage_fold_records[alpha].append(
                {
                    "coverage_overall": cov_all,
                    "coverage_normal": cov_norm,
                    "coverage_fault": cov_fault,
                    "manual_review_rate": float(manual.mean()),
                    "auto_decision_rate": float(auto_mask.mean()),
                    "auto_decision_accuracy": auto_acc,
                    "auto_reject_precision": auto_rej_prec,
                    "auto_pass_fault_miss_rate": miss_rate,
                }
            )

    cal_rows = []
    for name in ["Uncalibrated", "Platt_Sigmoid", "Isotonic"]:
        fms = fold_cal_metrics[name]
        cal_rows.append(
            {
                "method": name,
                "ece_mean": float(np.mean([x["ece"] for x in fms])),
                "ece_std": float(np.std([x["ece"] for x in fms])),
                "brier_mean": float(np.mean([x["brier"] for x in fms])),
                "brier_std": float(np.std([x["brier"] for x in fms])),
                "log_loss_mean": float(np.mean([x["log_loss"] for x in fms])),
                "log_loss_std": float(np.std([x["log_loss"] for x in fms])),
                "pr_auc_mean": float(np.mean([x["pr_auc"] for x in fms])),
                "pr_auc_std": float(np.std([x["pr_auc"] for x in fms])),
                "oof_ece": compute_ece(y_bin, oof_probs[name], n_bins=ece_bins),
                "oof_brier": float(brier_score_loss(y_bin, oof_probs[name])),
            }
        )
    cal_df = pd.DataFrame(cal_rows)

    conformal_rows = []
    for alpha in alphas:
        recs = triage_fold_records[alpha]
        inc0_all, inc1_all = triage_oof_sets[alpha]
        auto_pass_all = inc0_all & (~inc1_all)
        auto_reject_all = (~inc0_all) & inc1_all
        manual_all = ~(auto_pass_all | auto_reject_all)
        auto_mask_all = auto_pass_all | auto_reject_all
        auto_pred_all = np.where(auto_reject_all, 1, 0)

        conformal_rows.append(
            {
                "alpha": alpha,
                "target_coverage": 1.0 - alpha,
                "coverage_overall_mean": float(np.mean([r["coverage_overall"] for r in recs])),
                "coverage_overall_std": float(np.std([r["coverage_overall"] for r in recs])),
                "coverage_normal_mean": float(np.mean([r["coverage_normal"] for r in recs])),
                "coverage_fault_mean": float(np.mean([r["coverage_fault"] for r in recs])),
                "coverage_fault_std": float(np.std([r["coverage_fault"] for r in recs])),
                "manual_review_rate_mean": float(np.mean([r["manual_review_rate"] for r in recs])),
                "manual_review_rate_std": float(np.std([r["manual_review_rate"] for r in recs])),
                "auto_decision_rate_mean": float(np.mean([r["auto_decision_rate"] for r in recs])),
                "auto_decision_accuracy_mean": float(np.mean([r["auto_decision_accuracy"] for r in recs])),
                "auto_reject_precision_mean": float(np.mean([r["auto_reject_precision"] for r in recs])),
                "auto_pass_fault_miss_rate_mean": float(np.mean([r["auto_pass_fault_miss_rate"] for r in recs])),
                "oof_manual_count": int(manual_all.sum()),
                "oof_auto_pass_count": int(auto_pass_all.sum()),
                "oof_auto_reject_count": int(auto_reject_all.sum()),
                "oof_auto_accuracy": float((auto_pred_all[auto_mask_all] == y_bin[auto_mask_all]).mean()) if auto_mask_all.any() else 1.0,
            }
        )
    conformal_df = pd.DataFrame(conformal_rows)

    # 2) Confident Learning Noisy Label Audit (Northcutt et al. JAIR 2021)
    p_oof = oof_probs["Platt_Sigmoid"]
    t0 = float(np.mean(1.0 - p_oof[y_bin == 0]))
    t1 = float(np.mean(p_oof[y_bin == 1]))
    self_conf = np.where(y_bin == 1, p_oof, 1.0 - p_oof)
    other_prob = 1.0 - self_conf
    other_thresh = np.where(y_bin == 1, t0, t1)
    confident_error_flag = other_prob >= other_thresh

    modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
    mode_sum = raw_df[modes].sum(axis=1).to_numpy()
    is_mf1_no_mode = (raw_df["Machine failure"].to_numpy() == 1) & (mode_sum == 0)  # 9 rows
    is_mf0_rnf1 = (raw_df["Machine failure"].to_numpy() == 0) & (raw_df["RNF"].to_numpy() == 1)  # 18 rows
    is_known_conflict = is_mf1_no_mode | is_mf0_rnf1  # 27 rows total

    order = np.argsort(self_conf)  # lowest self-confidence = highest suspicion
    audit_rows = []
    for k in [25, 50, 100, 200, 500]:
        top_idx = order[:k]
        hits_all = int(is_known_conflict[top_idx].sum())
        hits_mf1 = int(is_mf1_no_mode[top_idx].sum())
        hits_rnf = int(is_mf0_rnf1[top_idx].sum())
        base_rate_all = float(is_known_conflict.mean())
        base_rate_mf1 = float(is_mf1_no_mode.mean())
        audit_rows.append(
            {
                "slice": f"Top-{k}",
                "n_selected": k,
                "hits_all_27": hits_all,
                "recall_all_27": hits_all / 27.0,
                "lift_all_27": (hits_all / k) / base_rate_all,
                "hits_mf1_no_mode_9": hits_mf1,
                "recall_mf1_no_mode_9": hits_mf1 / 9.0,
                "lift_mf1_no_mode_9": (hits_mf1 / k) / base_rate_mf1,
                "hits_mf0_rnf1_18": hits_rnf,
                "recall_mf0_rnf1_18": hits_rnf / 18.0,
            }
        )

    cj_idx = np.where(confident_error_flag)[0]
    k_cj = len(cj_idx)
    hits_all_cj = int(is_known_conflict[cj_idx].sum())
    hits_mf1_cj = int(is_mf1_no_mode[cj_idx].sum())
    hits_rnf_cj = int(is_mf0_rnf1[cj_idx].sum())
    audit_rows.append(
        {
            "slice": "Confident_Joint_Flagged",
            "n_selected": k_cj,
            "hits_all_27": hits_all_cj,
            "recall_all_27": hits_all_cj / 27.0,
            "lift_all_27": (hits_all_cj / max(k_cj, 1)) / float(is_known_conflict.mean()),
            "hits_mf1_no_mode_9": hits_mf1_cj,
            "recall_mf1_no_mode_9": hits_mf1_cj / 9.0,
            "lift_mf1_no_mode_9": (hits_mf1_cj / max(k_cj, 1)) / float(is_mf1_no_mode.mean()),
            "hits_mf0_rnf1_18": hits_rnf_cj,
            "recall_mf0_rnf1_18": hits_rnf_cj / 18.0,
        }
    )
    audit_df = pd.DataFrame(audit_rows)

    return {
        "y_bin": y_bin,
        "oof_probs": oof_probs,
        "cal_df": cal_df,
        "conformal_df": conformal_df,
        "audit_df": audit_df,
        "cl_thresholds": {"t_normal": t0, "t_fault": t1, "n_flagged": k_cj},
    }


def plot_task4_summary(
    nasa_plot: dict[str, Any],
    ai4i_res: dict[str, Any],
    ece_bins: int,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=160)

    # Panel 1: NASA Zero-Prior Anomaly Score Distribution
    det_name = nasa_plot["best_detector"]
    s_new = nasa_plot["scores"]["healthy"]
    s_aged = nasa_plot["scores"]["aged"]
    bp = axes[0].boxplot(
        [s_new, s_aged],
        tick_labels=[f"New MOSFET\n(OOF, n={len(s_new)})", f"Aged F520\n(Zero-Prior, n={len(s_aged)})"],
        patch_artist=True,
        widths=0.45,
    )
    for patch, color in zip(bp["boxes"], ["#55a868", "#c44e52"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for i, vals in enumerate([s_new, s_aged], start=1):
        jitter = np.linspace(-0.07, 0.07, len(vals))
        axes[0].scatter(np.full_like(vals, i) + jitter, vals, color="#222222", s=20, alpha=0.85, zorder=4)
    axes[0].set_ylabel("Anomaly Score")
    axes[0].set_title(f"NASA Zero-Prior Anomaly ({det_name})")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: AI4I Reliability Diagram
    y_bin = ai4i_res["y_bin"]
    cal_df = ai4i_res["cal_df"].set_index("method")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfectly Calibrated")
    colors = {"Uncalibrated": "#d62728", "Platt_Sigmoid": "#1f77b4", "Isotonic": "#2ca02c"}
    for method in ["Uncalibrated", "Platt_Sigmoid", "Isotonic"]:
        prob_true, prob_pred = calibration_curve(y_bin, ai4i_res["oof_probs"][method], n_bins=ece_bins, strategy="uniform")
        ece_val = float(cal_df.loc[method, "oof_ece"])
        brier_val = float(cal_df.loc[method, "oof_brier"])
        axes[1].plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=1.8,
            color=colors[method],
            label=f"{method} (ECE={ece_val:.4f}, Brier={brier_val:.4f})",
        )
    axes[1].set_xlabel("Mean Predicted Probability")
    axes[1].set_ylabel("Empirical Positive Fraction")
    axes[1].set_title("AI4I Reliability Diagram (XGBoost)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.5, loc="upper left")

    # Panel 3: Mondrian Conformal Prediction Triage Trade-off
    cdf = ai4i_res["conformal_df"]
    x = np.arange(len(cdf))
    w = 0.25
    axes[2].bar(x - w, cdf["manual_review_rate_mean"] * 100, width=w, color="#ff7f0e", label="Manual Review Rate (%)")
    axes[2].bar(x, cdf["auto_decision_accuracy_mean"] * 100, width=w, color="#1f77b4", label="Auto-Decision Accuracy (%)")
    axes[2].bar(x + w, cdf["coverage_fault_mean"] * 100, width=w, color="#2ca02c", label="Fault Class Coverage (%)")
    for idx, row in cdf.iterrows():
        axes[2].text(idx - w, row["manual_review_rate_mean"] * 100 + 1.2, f"{row['manual_review_rate_mean']*100:.1f}%", ha="center", fontsize=7.5)
        axes[2].text(idx, row["auto_decision_accuracy_mean"] * 100 + 1.2, f"{row['auto_decision_accuracy_mean']*100:.1f}%", ha="center", fontsize=7.5)
        axes[2].text(idx + w, row["coverage_fault_mean"] * 100 + 1.2, f"{row['coverage_fault_mean']*100:.1f}%", ha="center", fontsize=7.5)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"α={a:.2f}\n(target {int((1-a)*100)}%)" for a in cdf["alpha"]], fontsize=8.5)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_title("Mondrian Conformal Industrial Triage")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=7.3, loc="lower right")

    plt.suptitle("Task 4: Zero-Prior Anomaly Detection & Industrial Uncertainty Quantification", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 4 zero-prior anomaly and uncertainty pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    cfg_t1 = cfg["task1"]
    cfg_t4 = cfg["task4"]
    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    feat_csv = results_dir / "device_features.csv"
    if not feat_csv.exists():
        raise FileNotFoundError(f"Missing {feat_csv}. Run Task 2 (src.analyze_degradation) first.")

    anomaly_df, nasa_plot = run_nasa_zero_prior_anomaly(
        feat_csv=feat_csv,
        n_folds=int(cfg_t4["anomaly_folds"]),
        seed=seed,
    )
    anomaly_df.to_csv(results_dir / "anomaly_zero_prior.csv", index=False, encoding="utf-8-sig")

    ai4i_res = run_ai4i_uncertainty_and_audit(
        ai4i_csv=cfg["paths"]["ai4i_csv"],
        cfg_t1=cfg_t1,
        cfg_t4=cfg_t4,
        seed=seed,
        project_root=project_root,
    )
    ai4i_res["cal_df"].to_csv(results_dir / "calibration_compare.csv", index=False, encoding="utf-8-sig")
    ai4i_res["conformal_df"].to_csv(results_dir / "conformal_triage.csv", index=False, encoding="utf-8-sig")
    ai4i_res["audit_df"].to_csv(results_dir / "noisy_label_audit.csv", index=False, encoding="utf-8-sig")

    plot_task4_summary(
        nasa_plot=nasa_plot,
        ai4i_res=ai4i_res,
        ece_bins=int(cfg_t4["ece_bins"]),
        out_png=results_dir / "calibration_conformal.png",
    )

    task4_payload = {
        "nasa_zero_prior_features_used": PURE_PHYSICAL_FEATURES,
        "nasa_zero_prior_excluded_confounded": ["I_D_max", "V_leak_max", "I_leak_vmax", "I_leak_slope", "R_off_vmax"],
        "nasa_zero_prior_results": anomaly_df.to_dict(orient="records"),
        "best_nasa_same_family": anomaly_df[anomaly_df["cohort"] == "same_family_mosfet_5fold"].iloc[0].to_dict(),
        "ai4i_calibration_results": ai4i_res["cal_df"].to_dict(orient="records"),
        "ai4i_conformal_triage": ai4i_res["conformal_df"].to_dict(orient="records"),
        "ai4i_noisy_label_audit": ai4i_res["audit_df"].to_dict(orient="records"),
        "ai4i_confident_learning_meta": ai4i_res["cl_thresholds"],
    }

    metrics_path = results_dir / "metrics.json"
    metrics_all = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics_all["task4"] = task4_payload
    metrics_path.write_text(json.dumps(metrics_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Task 4A: NASA Zero-Prior Anomaly Detection ===", flush=True)
    print(
        anomaly_df[
            ["cohort", "detector", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "recall_at_fpr5_mean", "pooled_roc_auc"]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== Task 4B: AI4I Calibration Comparison ===", flush=True)
    print(ai4i_res["cal_df"][["method", "ece_mean", "ece_std", "brier_mean", "log_loss_mean", "pr_auc_mean"]].to_string(index=False), flush=True)
    print("\n=== Task 4C: Mondrian Conformal Prediction Triage ===", flush=True)
    print(
        ai4i_res["conformal_df"][
            [
                "alpha",
                "coverage_overall_mean",
                "coverage_fault_mean",
                "manual_review_rate_mean",
                "auto_decision_accuracy_mean",
                "auto_reject_precision_mean",
                "auto_pass_fault_miss_rate_mean",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== Task 4D: Confident Learning Noisy Label Audit ===", flush=True)
    print(ai4i_res["audit_df"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
