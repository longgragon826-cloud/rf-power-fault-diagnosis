"""Task 1: Tabular power test record fault classification pipeline.

Runs leakage-free 5-fold StratifiedKFold across 5 models (LogisticRegression baseline,
GaussianNB, SVM-RBF, XGBoost, CatBoost) x 3 imbalance strategies (none, class_weight, smote),
plus MCAR imputation ablation, threshold cost-benefit analysis, and SHAP stability.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost
import xlrd
import yaml
import catboost
import imblearn
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.data.load_ai4i import NUMERIC_FEATURE_COLS, load_ai4i_dataset, resolve_project_path
from src.explain import run_shap_stability_analysis


def load_config(config_path: str | Path) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_ohe_preprocessor(imputer_strategy: str = "median", knn_k: int = 5) -> ColumnTransformer:
    if imputer_strategy == "knn":
        num_pipe = Pipeline([("scaler", StandardScaler()), ("imputer", KNNImputer(n_neighbors=knn_k))])
    else:
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy=imputer_strategy)), ("scaler", StandardScaler())])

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


def build_ordinal_preprocessor(imputer_strategy: str = "median") -> ColumnTransformer:
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ord", OrdinalEncoder(categories=[["L", "M", "H"]])),
        ]
    )
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy=imputer_strategy))])
    # Put Type at index 0 so CatBoost/SMOTENC can reference categorical_features=[0]
    return ColumnTransformer(
        [("cat", cat_pipe, ["Type"]), ("num", num_pipe, NUMERIC_FEATURE_COLS)],
        remainder="drop",
    )


def get_smote_sampler(y_train: np.ndarray, is_multiclass: bool, seed: int, use_nc: bool = False):
    classes, counts = np.unique(y_train, return_counts=True)
    min_count = int(counts.min())
    k_neighbors = max(1, min(5, min_count - 1))
    if is_multiclass:
        maj_count = int(counts.max())
        # Cap synthetic oversampling per minority class to 1200 to prevent O(N^2) blowup on SVM
        strategy = {int(c): min(maj_count, max(int(cnt), 1200)) for c, cnt in zip(classes, counts) if cnt < 1200}
        if not strategy:
            strategy = "not majority"
    else:
        strategy = "auto"

    if use_nc:
        return SMOTENC(categorical_features=[0], sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed)
    return SMOTE(sampling_strategy=strategy, k_neighbors=k_neighbors, random_state=seed)


def make_estimator(model_name: str, strategy: str, is_multiclass: bool, n_classes: int, seed: int):
    balanced = strategy == "class_weight"
    if model_name == "LogisticRegression":
        return LogisticRegression(
            max_iter=2000,
            C=1.0,
            class_weight="balanced" if balanced else None,
            random_state=seed,
        )
    if model_name == "GaussianNB":
        return GaussianNB()
    if model_name == "SVM_RBF":
        return CalibratedClassifierCV(
            SVC(
                kernel="rbf",
                C=2.0,
                gamma="scale",
                class_weight="balanced" if balanced else None,
                random_state=seed,
            ),
            cv=3,
            ensemble=False,
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=250,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            eval_metric="mlogloss" if is_multiclass else "logloss",
        )
    if model_name == "CatBoost":
        return CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.08,
            auto_class_weights="Balanced" if balanced else None,
            random_seed=seed,
            task_type="CPU",
            verbose=0,
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def fit_and_predict_fold(
    model_name: str,
    strategy: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    is_multiclass: bool,
    n_classes: int,
    seed: int,
    imputer_strategy: str = "median",
) -> tuple[np.ndarray, np.ndarray, Any, pd.DataFrame | None]:
    """Fit inside a single training fold (zero leakage) and return (y_pred, y_proba, raw_model, X_val_trans)."""
    if model_name == "CatBoost":
        prep = build_ordinal_preprocessor(imputer_strategy=imputer_strategy)
        X_tr_arr = prep.fit_transform(X_train)
        X_va_arr = prep.transform(X_val)

        if strategy == "smote":
            sampler = get_smote_sampler(y_train, is_multiclass=is_multiclass, seed=seed, use_nc=True)
            X_tr_arr, y_tr_fit = sampler.fit_resample(X_tr_arr, y_train)
        else:
            y_tr_fit = y_train

        # Column 0 is ordinal-encoded Type -> cast to int for CatBoost native categorical handling
        df_tr = pd.DataFrame(X_tr_arr, columns=["Type"] + NUMERIC_FEATURE_COLS)
        df_tr["Type"] = df_tr["Type"].round().astype(int)
        df_va = pd.DataFrame(X_va_arr, columns=["Type"] + NUMERIC_FEATURE_COLS)
        df_va["Type"] = df_va["Type"].round().astype(int)

        clf = make_estimator(model_name, strategy, is_multiclass, n_classes, seed)
        clf.fit(df_tr, y_tr_fit, cat_features=[0])
        y_pred = clf.predict(df_va).ravel().astype(int)
        y_proba = clf.predict_proba(df_va)
        return y_pred, y_proba, clf, df_va

    prep = build_ohe_preprocessor(imputer_strategy=imputer_strategy)
    clf = make_estimator(model_name, strategy, is_multiclass, n_classes, seed)

    if strategy == "smote":
        sampler = get_smote_sampler(y_train, is_multiclass=is_multiclass, seed=seed, use_nc=False)
        pipe = ImbPipeline([("prep", prep), ("smote", sampler), ("clf", clf)])
        pipe.fit(X_train, y_train)
    else:
        pipe = Pipeline([("prep", prep), ("clf", clf)])
        if strategy == "class_weight" and model_name in ("GaussianNB", "XGBoost"):
            sw = compute_sample_weight(class_weight="balanced", y=y_train)
            pipe.fit(X_train, y_train, clf__sample_weight=sw)
        else:
            pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_val).astype(int)
    y_proba = pipe.predict_proba(X_val)

    # Extract transformed validation DataFrame for SHAP if XGBoost
    X_va_trans_df = None
    if model_name == "XGBoost":
        ohe_names = list(pipe.named_steps["prep"].get_feature_names_out())
        clean_names = [n.replace("num__", "").replace("cat__", "") for n in ohe_names]
        X_va_trans_df = pd.DataFrame(pipe.named_steps["prep"].transform(X_val), columns=clean_names)

    return y_pred, y_proba, pipe.named_steps["clf"], X_va_trans_df


def evaluate_baselines(X: pd.DataFrame, y_bin: pd.Series, y_multi: pd.Series, skf: StratifiedKFold, tw_thresh: float) -> dict[str, Any]:
    """Compute Baseline A (all-normal) and Baseline B (Tool wear > threshold) across 5 folds."""
    pos_rate = float(y_bin.mean())
    b_pr_aucs, b_f1s, b_cont_pr_aucs = [], [], []
    a_multi_f1s = []

    for _, val_idx in skf.split(X, y_bin):
        yb_val = y_bin.iloc[val_idx].to_numpy()
        ym_val = y_multi.iloc[val_idx].to_numpy()
        tw_val = X.iloc[val_idx]["Tool wear [min]"].to_numpy()

        pred_b = (tw_val > tw_thresh).astype(int)
        b_pr_aucs.append(float(average_precision_score(yb_val, pred_b)))
        b_cont_pr_aucs.append(float(average_precision_score(yb_val, tw_val)))
        b_f1s.append(float(f1_score(yb_val, pred_b, zero_division=0)))
        a_multi_f1s.append(float(f1_score(ym_val, np.zeros_like(ym_val), average="macro", zero_division=0)))

    return {
        "baseline_a_all_normal": {
            "binary_pr_auc": pos_rate,
            "binary_f1": 0.0,
            "multiclass_macro_f1_mean": float(np.mean(a_multi_f1s)),
            "multiclass_macro_f1_std": float(np.std(a_multi_f1s)),
        },
        "baseline_b_tool_wear_gt_200": {
            "threshold": float(tw_thresh),
            "binary_indicator_pr_auc_mean": float(np.mean(b_pr_aucs)),
            "binary_indicator_pr_auc_std": float(np.std(b_pr_aucs)),
            "binary_continuous_pr_auc_mean": float(np.mean(b_cont_pr_aucs)),
            "binary_continuous_pr_auc_std": float(np.std(b_cont_pr_aucs)),
            "binary_f1_mean": float(np.mean(b_f1s)),
            "binary_f1_std": float(np.std(b_f1s)),
        },
    }


def run_imputation_ablation(
    X_mcar: pd.DataFrame,
    y_bin: pd.Series,
    skf: StratifiedKFold,
    seed: int,
) -> pd.DataFrame:
    """Compare median, KNN, and row-deletion imputation on 3% MCAR data inside CV."""
    strategies = ["median", "knn", "drop_rows"]
    models = ["XGBoost", "LogisticRegression"]
    rows = []

    for model_name in models:
        for imp in strategies:
            pr_aucs, f1s, train_keep_rates, val_keep_rates = [], [], [], []
            for tr_idx, va_idx in skf.split(X_mcar, y_bin):
                X_tr = X_mcar.iloc[tr_idx].copy()
                y_tr = y_bin.iloc[tr_idx].to_numpy()
                X_va = X_mcar.iloc[va_idx].copy()
                y_va = y_bin.iloc[va_idx].to_numpy()

                if imp == "drop_rows":
                    tr_mask = ~X_tr.isna().any(axis=1).to_numpy()
                    va_mask = ~X_va.isna().any(axis=1).to_numpy()
                    train_keep_rates.append(float(tr_mask.mean()))
                    val_keep_rates.append(float(va_mask.mean()))
                    X_tr_use, y_tr_use = X_tr.loc[tr_mask], y_tr[tr_mask]
                    X_va_use, y_va_use = X_va.loc[va_mask], y_va[va_mask]
                    prep_strat = "median"
                else:
                    train_keep_rates.append(1.0)
                    val_keep_rates.append(1.0)
                    X_tr_use, y_tr_use = X_tr, y_tr
                    X_va_use, y_va_use = X_va, y_va
                    prep_strat = imp

                y_pred, y_proba, _, _ = fit_and_predict_fold(
                    model_name=model_name,
                    strategy="class_weight",
                    X_train=X_tr_use,
                    y_train=y_tr_use,
                    X_val=X_va_use,
                    is_multiclass=False,
                    n_classes=2,
                    seed=seed,
                    imputer_strategy=prep_strat,
                )
                pr_aucs.append(float(average_precision_score(y_va_use, y_proba[:, 1])))
                f1s.append(float(f1_score(y_va_use, y_pred, zero_division=0)))

            rows.append(
                {
                    "model": model_name,
                    "imputation_strategy": imp,
                    "pr_auc_mean": float(np.mean(pr_aucs)),
                    "pr_auc_std": float(np.std(pr_aucs)),
                    "f1_mean": float(np.mean(f1s)),
                    "f1_std": float(np.std(f1s)),
                    "train_sample_retention": float(np.mean(train_keep_rates)),
                    "val_sample_retention": float(np.mean(val_keep_rates)),
                }
            )
    return pd.DataFrame(rows)


def threshold_cost_analysis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    baseline_a: float,
    baseline_b_recall: float,
    baseline_b_prec: float,
    cost_ratio: float,
    out_csv: Path,
    out_png: Path,
    best_model_label: str,
) -> dict[str, Any]:
    """Analyze PR curve and select operating point under missed-fault cost ratio N."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_score)
    # precision_recall_curve returns len(thresholds) == len(precisions) - 1
    p_t = precisions[:-1]
    r_t = recalls[:-1]

    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    # Evaluate cost-optimal threshold for cost_ratios [1, 3, 5, 10]
    cost_rows = []
    selected_info: dict[str, Any] = {}
    for ratio in [1.0, 3.0, 5.0, 10.0]:
        best_cost = float("inf")
        best_row = None
        for t, p, r in zip(thresholds, p_t, r_t):
            tp = r * n_pos
            fn = n_pos - tp
            fp = tp * (1.0 - p) / max(p, 1e-12)
            expected_cost = ratio * fn + 1.0 * fp
            if expected_cost < best_cost:
                best_cost = expected_cost
                f1_val = 2 * p * r / max(p + r, 1e-12)
                best_row = {
                    "missed_to_false_alarm_cost_ratio": float(ratio),
                    "optimal_threshold": float(t),
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f1_val),
                    "expected_cost": float(expected_cost),
                    "approx_fn": float(fn),
                    "approx_fp": float(fp),
                }
        cost_rows.append(best_row)
        if abs(ratio - cost_ratio) < 1e-9:
            selected_info = dict(best_row)

    pd.DataFrame(cost_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Also compute exact discrete metrics at selected threshold
    t_star = selected_info["optimal_threshold"]
    y_hat = (y_score >= t_star).astype(int)
    selected_info["exact_precision"] = float(precision_score(y_true, y_hat, zero_division=0))
    selected_info["exact_recall"] = float(recall_score(y_true, y_hat, zero_division=0))
    selected_info["exact_f1"] = float(f1_score(y_true, y_hat, zero_division=0))
    selected_info["oof_pr_auc"] = float(average_precision_score(y_true, y_score))

    # Plot PR Curve
    plt.figure(figsize=(8.2, 5.6), dpi=160)
    plt.plot(recalls, precisions, lw=2.2, color="#1f77b4", label=f"{best_model_label} (OOF PR-AUC = {selected_info['oof_pr_auc']:.4f})")
    plt.axhline(baseline_a, color="#7f7f7f", linestyle="--", lw=1.4, label=f"Baseline A: All-Normal (PR-AUC = {baseline_a:.4f})")
    plt.scatter([baseline_b_recall], [baseline_b_prec], color="#ff7f0e", s=80, zorder=5, label=f"Baseline B: Tool wear > 200 (P={baseline_b_prec:.3f}, R={baseline_b_recall:.3f})")
    plt.scatter(
        [selected_info["exact_recall"]],
        [selected_info["exact_precision"]],
        color="#d62728",
        s=110,
        marker="*",
        zorder=6,
        label=f"Operating Point (N={int(cost_ratio)}x, thr={t_star:.3f}, P={selected_info['exact_precision']:.3f}, R={selected_info['exact_recall']:.3f})",
    )
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title("Precision-Recall Curve & Cost-Optimal Operating Point (AI4I 2020)", fontsize=12)
    plt.xlim([0.0, 1.02])
    plt.ylim([0.0, 1.05])
    plt.grid(alpha=0.3)
    plt.legend(loc="lower left", fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()

    return {"selected": selected_info, "sweep": cost_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 1 tabular classification pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    cfg = load_config(resolve_project_path(args.config, project_root))
    seed = int(cfg["seed"])
    t1 = cfg["task1"]
    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_ai4i_dataset(
        csv_path=cfg["paths"]["ai4i_csv"],
        drop_cols=t1["drop_cols"],
        priority=t1["fault_priority"],
        missing_cols=t1["missing_cols"],
        missing_rate=float(t1["missing_rate"]),
        seed=seed,
        project_root=project_root,
    )
    X_clean: pd.DataFrame = data["X_clean"]
    X_mcar: pd.DataFrame = data["X_mcar"]
    y_bin: pd.Series = data["y_binary"]
    y_multi: pd.Series = data["y_multi"]

    skf = StratifiedKFold(n_splits=int(t1["n_splits"]), shuffle=True, random_state=seed)
    baselines = evaluate_baselines(X_clean, y_bin, y_multi, skf, float(t1["baseline_tool_wear_threshold"]))

    models = ["LogisticRegression", "GaussianNB", "SVM_RBF", "XGBoost", "CatBoost"]
    strategies = ["none", "class_weight", "smote"]

    cv_rows: list[dict[str, Any]] = []
    oof_store: dict[tuple[str, str], np.ndarray] = {}
    xgb_shap_models: dict[str, list[Any]] = {"none": [], "class_weight": [], "smote": []}
    xgb_shap_xval: dict[str, list[pd.DataFrame]] = {"none": [], "class_weight": [], "smote": []}
    xgb_feature_names: list[str] = []

    for model_name in models:
        for strategy in strategies:
            # --- Binary track (Machine failure 0/1) ---
            bin_pr_aucs, bin_f1s, bin_rocs = [], [], []
            oof_bin_proba = np.zeros(len(X_clean), dtype=float)
            for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_clean, y_bin)):
                X_tr, X_va = X_clean.iloc[tr_idx], X_clean.iloc[va_idx]
                y_tr, y_va = y_bin.iloc[tr_idx].to_numpy(), y_bin.iloc[va_idx].to_numpy()
                y_pred, y_proba, raw_clf, X_va_trans = fit_and_predict_fold(
                    model_name, strategy, X_tr, y_tr, X_va, is_multiclass=False, n_classes=2, seed=seed
                )
                oof_bin_proba[va_idx] = y_proba[:, 1]
                bin_pr_aucs.append(float(average_precision_score(y_va, y_proba[:, 1])))
                bin_f1s.append(float(f1_score(y_va, y_pred, zero_division=0)))
                bin_rocs.append(float(roc_auc_score(y_va, y_proba[:, 1])))
                if model_name == "XGBoost" and X_va_trans is not None:
                    xgb_shap_models[strategy].append(raw_clf)
                    xgb_shap_xval[strategy].append(X_va_trans)
                    xgb_feature_names = list(X_va_trans.columns)

            oof_store[(model_name, strategy)] = oof_bin_proba

            # --- Multi-class track (fault_code 0..5) ---
            macro_f1s_all, macro_f1s_det = [], []
            for tr_idx, va_idx in skf.split(X_clean, y_multi):
                X_tr, X_va = X_clean.iloc[tr_idx], X_clean.iloc[va_idx]
                y_tr, y_va = y_multi.iloc[tr_idx].to_numpy(), y_multi.iloc[va_idx].to_numpy()
                y_pred, _, _, _ = fit_and_predict_fold(
                    model_name, strategy, X_tr, y_tr, X_va, is_multiclass=True, n_classes=6, seed=seed
                )
                macro_f1s_all.append(float(f1_score(y_va, y_pred, average="macro", zero_division=0)))
                # Also report 5-class deterministic macro-F1 (excluding RNF=5 pure random label)
                macro_f1s_det.append(
                    float(f1_score(y_va, y_pred, labels=[0, 1, 2, 3, 4], average="macro", zero_division=0))
                )

            row = {
                "model": model_name,
                "imbalance_strategy": strategy,
                "binary_pr_auc_mean": float(np.mean(bin_pr_aucs)),
                "binary_pr_auc_std": float(np.std(bin_pr_aucs)),
                "binary_f1_mean": float(np.mean(bin_f1s)),
                "binary_f1_std": float(np.std(bin_f1s)),
                "binary_roc_auc_mean": float(np.mean(bin_rocs)),
                "binary_roc_auc_std": float(np.std(bin_rocs)),
                "multiclass_macro_f1_mean": float(np.mean(macro_f1s_all)),
                "multiclass_macro_f1_std": float(np.std(macro_f1s_all)),
                "multiclass_det5_macro_f1_mean": float(np.mean(macro_f1s_det)),
                "multiclass_det5_macro_f1_std": float(np.std(macro_f1s_det)),
            }
            cv_rows.append(row)
            print(
                f"[{model_name:18s} | {strategy:12s}] "
                f"PR-AUC={row['binary_pr_auc_mean']:.4f}+/-{row['binary_pr_auc_std']:.4f} | "
                f"Macro-F1(6c)={row['multiclass_macro_f1_mean']:.4f}+/-{row['multiclass_macro_f1_std']:.4f} | "
                f"Macro-F1(det5)={row['multiclass_det5_macro_f1_mean']:.4f}+/-{row['multiclass_det5_macro_f1_std']:.4f}",
                flush=True,
            )

    cv_df = pd.DataFrame(cv_rows).sort_values("binary_pr_auc_mean", ascending=False).reset_index(drop=True)
    cv_df.to_csv(results_dir / "cv_compare.csv", index=False, encoding="utf-8-sig")

    # Best binary model by mean PR-AUC
    best_row = cv_df.iloc[0].to_dict()
    best_key = (best_row["model"], best_row["imbalance_strategy"])

    # Baseline B exact OOF precision/recall
    tw_pred_all = (X_clean["Tool wear [min]"].to_numpy() > float(t1["baseline_tool_wear_threshold"])).astype(int)
    b_prec_all = float(precision_score(y_bin.to_numpy(), tw_pred_all, zero_division=0))
    b_rec_all = float(recall_score(y_bin.to_numpy(), tw_pred_all, zero_division=0))

    thresh_res = threshold_cost_analysis(
        y_true=y_bin.to_numpy(),
        y_score=oof_store[best_key],
        baseline_a=baselines["baseline_a_all_normal"]["binary_pr_auc"],
        baseline_b_recall=b_rec_all,
        baseline_b_prec=b_prec_all,
        cost_ratio=float(t1["missed_fault_cost_ratio"]),
        out_csv=results_dir / "threshold_analysis.csv",
        out_png=results_dir / "pr_curve.png",
        best_model_label=f"{best_key[0]} ({best_key[1]})",
    )

    # Imputation ablation on 3% MCAR data
    imp_df = run_imputation_ablation(X_mcar, y_bin, skf, seed)
    imp_df.to_csv(results_dir / "imputation_compare.csv", index=False, encoding="utf-8-sig")

    # SHAP stability (use XGBoost with best XGBoost strategy)
    xgb_best_strat = cv_df[cv_df["model"] == "XGBoost"].iloc[0]["imbalance_strategy"]
    shap_res = run_shap_stability_analysis(
        fold_models=xgb_shap_models[xgb_best_strat],
        fold_X_val=xgb_shap_xval[xgb_best_strat],
        feature_names=xgb_feature_names,
        out_png=results_dir / "shap_summary.png",
        out_csv=results_dir / "shap_stability.csv",
    )

    best_macro_row = cv_df.sort_values("multiclass_macro_f1_mean", ascending=False).iloc[0].to_dict()

    metrics_payload = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "imbalanced_learn": imblearn.__version__,
            "xgboost": xgboost.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
            "scipy": scipy.__version__,
            "xlrd": xlrd.__version__,
            "seed": seed,
        },
        "task1": {
            "audit": data["audit"],
            "baselines": baselines,
            "best_binary_model": best_row,
            "pr_auc_lift_vs_baseline_a": float(
                best_row["binary_pr_auc_mean"] / baselines["baseline_a_all_normal"]["binary_pr_auc"]
            ),
            "best_multiclass_model": best_macro_row,
            "cv_results": cv_rows,
            "imputation_ablation": imp_df.to_dict(orient="records"),
            "threshold_analysis": thresh_res,
            "shap_analysis": {
                "xgb_strategy_used": xgb_best_strat,
                **shap_res,
            },
        },
    }

    metrics_path = results_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            existing_payload = json.load(f)
    else:
        existing_payload = {}
    existing_payload.update(metrics_payload)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing_payload, f, ensure_ascii=False, indent=2)
    print(f"\nTask 1 complete. Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
