"""Task 3: NPC Inverter cross-load fault diagnosis & hierarchical ordinal severity grading.

Implements:
- 3 feature / domain-alignment pipelines: raw, physics_norm, physics_coral (unsupervised CORAL)
- 5 small-sample models: ExtraTrees, XGBoost, CatBoost, SVC_RBF, MLP
- 2 cross-load protocols: 5-fold GroupKFold by Load_pct + extreme load extrapolation (light/overload)
- Hierarchical ordinal severity (FaultType -> Severity): Unordered Multiclass vs Frank-Hall Ordinal
  vs Continuous Regression (Ridge & GradientBoostingRegressor) evaluated by Accuracy, Macro-F1, MAE, QWK.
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
from catboost import CatBoostClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, mean_absolute_error
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.data.load_ai4i import resolve_project_path
from src.data.load_npc import PHYSICS_NORM_FEATURES, RAW_NPC_FEATURES, load_and_audit_npc


def coral_align_source_to_target(
    X_source: np.ndarray,
    X_target: np.ndarray,
    reg: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised CORAL (Sun et al., AAAI 2016): align source covariance/mean to unlabeled target."""
    mu_s = X_source.mean(axis=0, keepdims=True)
    mu_t = X_target.mean(axis=0, keepdims=True)
    Xs_c = X_source - mu_s
    Xt_c = X_target - mu_t

    d = X_source.shape[1]
    cov_s = np.cov(Xs_c, rowvar=False) + reg * np.eye(d)
    cov_t = np.cov(Xt_c, rowvar=False) + reg * np.eye(d)

    eig_s, vec_s = np.linalg.eigh(cov_s)
    eig_t, vec_t = np.linalg.eigh(cov_t)
    eig_s = np.maximum(eig_s, 1e-6)
    eig_t = np.maximum(eig_t, 1e-6)

    cov_s_inv_sqrt = (vec_s * (eig_s ** -0.5)) @ vec_s.T
    cov_t_sqrt = (vec_t * (eig_t ** 0.5)) @ vec_t.T

    Xs_aligned = (Xs_c @ cov_s_inv_sqrt @ cov_t_sqrt) + mu_t
    return Xs_aligned, X_target


def prepare_features(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build leakage-free standardized features (with optional unsupervised CORAL on unlabeled target)."""
    cols = RAW_NPC_FEATURES if mode == "raw" else PHYSICS_NORM_FEATURES
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(df_train[cols].to_numpy(dtype=float))
    X_te = scaler.transform(df_test[cols].to_numpy(dtype=float))
    if mode == "physics_coral":
        X_tr, X_te = coral_align_source_to_target(X_tr, X_te, reg=1.0)
    return X_tr, X_te


def make_classifier(model_name: str, seed: int, is_binary: bool = False):
    if model_name == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            eval_metric="logloss" if is_binary else "mlogloss",
        )
    if model_name == "CatBoost":
        return CatBoostClassifier(
            iterations=200,
            depth=4,
            learning_rate=0.08,
            random_seed=seed,
            task_type="CPU",
            verbose=0,
        )
    if model_name == "SVC_RBF":
        return SVC(kernel="rbf", C=5.0, gamma="scale", random_state=seed)
    if model_name == "MLP":
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            max_iter=1500,
            alpha=1e-2,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")


def fit_predict_fault(
    model_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    le = LabelEncoder()
    y_tr_enc = le.fit_transform(y_tr)
    clf = make_classifier(model_name, seed=seed, is_binary=False)
    clf.fit(X_tr, y_tr_enc)
    y_pred_enc = np.asarray(clf.predict(X_te)).ravel().astype(int)
    return le.inverse_transform(y_pred_enc)


def run_cross_load_fault_experiments(
    df: pd.DataFrame,
    cfg_t3: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Evaluate 3 feature modes x 5 models on 5-fold GroupKFold and extreme load extrapolations."""
    modes = ["raw", "physics_norm", "physics_coral"]
    models = ["ExtraTrees", "XGBoost", "CatBoost", "SVC_RBF", "MLP"]

    gkf = GroupKFold(n_splits=int(cfg_t3["group_folds"]))
    groups = df["Load_pct"].to_numpy()
    y_all = df["FaultType"].to_numpy()

    mid_mask = df["Load_pct"].isin(cfg_t3["mid_loads"]).to_numpy()
    light_mask = df["Load_pct"].isin(cfg_t3["light_loads"]).to_numpy()
    over_mask = df["Load_pct"].isin(cfg_t3["overload_loads"]).to_numpy()

    rows: list[dict[str, Any]] = []
    for mode in modes:
        for model_name in models:
            # 1) 5-fold GroupKFold by Load_pct
            oof_pred = np.zeros_like(y_all)
            fold_accs, fold_f1s = [], []
            for tr_idx, te_idx in gkf.split(df, y_all, groups=groups):
                X_tr, X_te = prepare_features(df.iloc[tr_idx], df.iloc[te_idx], mode=mode)
                y_pred = fit_predict_fault(model_name, X_tr, y_all[tr_idx], X_te, seed=seed)
                oof_pred[te_idx] = y_pred
                present = np.unique(y_all[te_idx])
                fold_accs.append(float(accuracy_score(y_all[te_idx], y_pred)))
                fold_f1s.append(float(f1_score(y_all[te_idx], y_pred, labels=present, average="macro", zero_division=0)))

            rows.append(
                {
                    "protocol": "group_kfold_5",
                    "feature_mode": mode,
                    "model": model_name,
                    "n_train": int(len(df)),
                    "n_test": int(len(df)),
                    "accuracy": float(accuracy_score(y_all, oof_pred)),
                    "macro_f1": float(f1_score(y_all, oof_pred, average="macro", zero_division=0)),
                    "fold_acc_mean": float(np.mean(fold_accs)),
                    "fold_acc_std": float(np.std(fold_accs)),
                    "fold_macro_f1_mean": float(np.mean(fold_f1s)),
                    "fold_macro_f1_std": float(np.std(fold_f1s)),
                }
            )

            # 2) Extreme Light Load Extrapolation (25-80% -> 10-20%)
            df_tr = df.loc[mid_mask]
            df_light = df.loc[light_mask]
            X_tr_l, X_te_l = prepare_features(df_tr, df_light, mode=mode)
            y_pred_l = fit_predict_fault(model_name, X_tr_l, df_tr["FaultType"].to_numpy(), X_te_l, seed=seed)
            y_true_l = df_light["FaultType"].to_numpy()
            present_l = np.unique(y_true_l)
            rows.append(
                {
                    "protocol": "extrap_light_10_20",
                    "feature_mode": mode,
                    "model": model_name,
                    "n_train": int(len(df_tr)),
                    "n_test": int(len(df_light)),
                    "accuracy": float(accuracy_score(y_true_l, y_pred_l)),
                    "macro_f1": float(f1_score(y_true_l, y_pred_l, labels=present_l, average="macro", zero_division=0)),
                    "fold_acc_mean": np.nan,
                    "fold_acc_std": np.nan,
                    "fold_macro_f1_mean": np.nan,
                    "fold_macro_f1_std": np.nan,
                }
            )

            # 3) Extreme Overload Extrapolation (25-80% -> 90-110%)
            df_over = df.loc[over_mask]
            X_tr_o, X_te_o = prepare_features(df_tr, df_over, mode=mode)
            y_pred_o = fit_predict_fault(model_name, X_tr_o, df_tr["FaultType"].to_numpy(), X_te_o, seed=seed)
            y_true_o = df_over["FaultType"].to_numpy()
            present_o = np.unique(y_true_o)
            rows.append(
                {
                    "protocol": "extrap_overload_90_110",
                    "feature_mode": mode,
                    "model": model_name,
                    "n_train": int(len(df_tr)),
                    "n_test": int(len(df_over)),
                    "accuracy": float(accuracy_score(y_true_o, y_pred_o)),
                    "macro_f1": float(f1_score(y_true_o, y_pred_o, labels=present_o, average="macro", zero_division=0)),
                    "fold_acc_mean": np.nan,
                    "fold_acc_std": np.nan,
                    "fold_macro_f1_mean": np.nan,
                    "fold_macro_f1_std": np.nan,
                }
            )

    return pd.DataFrame(rows)


def _fit_optimal_cutpoints(y_true_tr: np.ndarray, y_cont_oof: np.ndarray) -> tuple[float, float]:
    """Grid-search optimal rounding thresholds (t1, t2) on training-fold OOF continuous predictions."""
    best_t1, best_t2 = 1.5, 2.5
    best_score = -1e9
    for t1 in np.linspace(1.25, 1.85, 25):
        for t2 in np.linspace(2.15, 2.75, 25):
            if t2 <= t1 + 0.25:
                continue
            pred = np.where(y_cont_oof < t1, 1, np.where(y_cont_oof < t2, 2, 3))
            qwk = cohen_kappa_score(y_true_tr, pred, weights="quadratic")
            mae = mean_absolute_error(y_true_tr, pred)
            score = qwk - 0.1 * mae
            if score > best_score:
                best_score = score
                best_t1, best_t2 = float(t1), float(t2)
    return best_t1, best_t2


def _predict_stage2_severity(
    strategy: str,
    X_tr_fault: np.ndarray,
    y_tr_fault: np.ndarray,
    X_te_fault: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Predict Severity in {1, 2, 3} for fault samples using unordered, Frank-Hall ordinal, or regression."""
    if len(X_te_fault) == 0:
        return np.array([], dtype=int)

    if strategy == "unordered_extratrees":
        clf = ExtraTreesClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
        clf.fit(X_tr_fault, y_tr_fault)
        return clf.predict(X_te_fault).astype(int)

    if strategy == "unordered_xgboost":
        clf = make_classifier("XGBoost", seed=seed, is_binary=False)
        clf.fit(X_tr_fault, y_tr_fault - 1)
        return clf.predict(X_te_fault).astype(int) + 1

    if strategy in ("frank_hall_extratrees", "frank_hall_xgboost"):
        base_name = "ExtraTrees" if "extratrees" in strategy else "XGBoost"
        clf_ge2 = make_classifier(base_name, seed=seed, is_binary=True)
        clf_ge3 = make_classifier(base_name, seed=seed + 1, is_binary=True)
        clf_ge2.fit(X_tr_fault, (y_tr_fault >= 2).astype(int))
        clf_ge3.fit(X_tr_fault, (y_tr_fault >= 3).astype(int))
        p_ge2 = clf_ge2.predict_proba(X_te_fault)[:, 1]
        p_ge3 = clf_ge3.predict_proba(X_te_fault)[:, 1]
        # Frank-Hall (2001) ordinal class probability reconstruction
        p1 = np.clip(1.0 - p_ge2, 0.0, 1.0)
        p2 = np.clip(p_ge2 - p_ge3, 0.0, 1.0)
        p3 = np.clip(p_ge3, 0.0, 1.0)
        probs = np.vstack([p1, p2, p3]).T
        return (np.argmax(probs, axis=1) + 1).astype(int)

    if strategy in ("regression_ridge", "regression_gbr"):
        def _make_reg():
            if strategy == "regression_ridge":
                return Ridge(alpha=1.0)
            return GradientBoostingRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.06, random_state=seed
            )

        # Learn cutpoints strictly on inner CV of training fold
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
        oof_cont = np.zeros(len(y_tr_fault), dtype=float)
        for itr, iva in inner_skf.split(X_tr_fault, y_tr_fault):
            reg_in = _make_reg()
            reg_in.fit(X_tr_fault[itr], y_tr_fault[itr].astype(float))
            oof_cont[iva] = reg_in.predict(X_tr_fault[iva])
        t1, t2 = _fit_optimal_cutpoints(y_tr_fault, oof_cont)

        reg = _make_reg()
        reg.fit(X_tr_fault, y_tr_fault.astype(float))
        y_cont = reg.predict(X_te_fault)
        return np.where(y_cont < t1, 1, np.where(y_cont < t2, 2, 3)).astype(int)

    raise ValueError(f"Unknown severity strategy: {strategy}")


def run_hierarchical_severity_experiments(
    df: pd.DataFrame,
    cfg_t3: dict[str, Any],
    best_feature_mode: str,
    best_fault_model: str,
    seed: int,
) -> pd.DataFrame:
    """Evaluate hierarchical FaultType -> Severity ordinal strategies under 5-fold GroupKFold."""
    strategies = [
        ("Multiclass (Unordered)", "unordered_extratrees"),
        ("Multiclass (Unordered)", "unordered_xgboost"),
        ("Frank-Hall Ordinal", "frank_hall_extratrees"),
        ("Frank-Hall Ordinal", "frank_hall_xgboost"),
        ("Continuous Regression", "regression_ridge"),
        ("Continuous Regression", "regression_gbr"),
    ]

    gkf = GroupKFold(n_splits=int(cfg_t3["group_folds"]))
    groups = df["Load_pct"].to_numpy()
    y_fault = df["FaultType"].to_numpy()
    y_sev = df["Severity"].to_numpy()

    # Precompute Stage-1 predicted FaultType OOF using best_fault_model + best_feature_mode
    stage1_oof = np.zeros_like(y_fault)
    fold_splits = list(gkf.split(df, y_sev, groups=groups))
    fold_features: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, te_idx in fold_splits:
        X_tr, X_te = prepare_features(df.iloc[tr_idx], df.iloc[te_idx], mode=best_feature_mode)
        fold_features.append((X_tr, X_te))
        stage1_oof[te_idx] = fit_predict_fault(best_fault_model, X_tr, y_fault[tr_idx], X_te, seed=seed)

    rows = []
    for family, strat in strategies:
        oof_hier = np.zeros_like(y_sev)
        oof_fault_only_pred = np.zeros_like(y_sev)
        fold_maes, fold_qwks = [], []

        for (tr_idx, te_idx), (X_tr, X_te) in zip(fold_splits, fold_features):
            tr_fault_mask = y_sev[tr_idx] > 0
            X_tr_f = X_tr[tr_fault_mask]
            y_tr_f = y_sev[tr_idx][tr_fault_mask]

            # End-to-end hierarchical: FaultType==0 -> Severity=0, else Stage 2
            pred_te_fault_mask = stage1_oof[te_idx] != 0
            sev_pred = np.zeros(len(te_idx), dtype=int)
            if pred_te_fault_mask.any():
                sev_pred[pred_te_fault_mask] = _predict_stage2_severity(
                    strat, X_tr_f, y_tr_f, X_te[pred_te_fault_mask], seed=seed
                )
            oof_hier[te_idx] = sev_pred
            fold_maes.append(float(mean_absolute_error(y_sev[te_idx], sev_pred)))
            fold_qwks.append(float(cohen_kappa_score(y_sev[te_idx], sev_pred, weights="quadratic")))

            # Pure fault-only Stage-2 evaluation (ground-truth fault samples)
            true_te_fault_mask = y_sev[te_idx] > 0
            if true_te_fault_mask.any():
                oof_fault_only_pred[te_idx[true_te_fault_mask]] = _predict_stage2_severity(
                    strat, X_tr_f, y_tr_f, X_te[true_te_fault_mask], seed=seed
                )

        fault_mask_all = y_sev > 0
        rows.append(
            {
                "strategy_family": family,
                "method": strat,
                "feature_mode": best_feature_mode,
                "stage1_fault_model": best_fault_model,
                "hier_accuracy": float(accuracy_score(y_sev, oof_hier)),
                "hier_macro_f1": float(f1_score(y_sev, oof_hier, average="macro", zero_division=0)),
                "hier_ordinal_mae": float(mean_absolute_error(y_sev, oof_hier)),
                "hier_qwk": float(cohen_kappa_score(y_sev, oof_hier, weights="quadratic")),
                "fold_mae_mean": float(np.mean(fold_maes)),
                "fold_mae_std": float(np.std(fold_maes)),
                "fold_qwk_mean": float(np.mean(fold_qwks)),
                "fold_qwk_std": float(np.std(fold_qwks)),
                "fault_only_accuracy": float(accuracy_score(y_sev[fault_mask_all], oof_fault_only_pred[fault_mask_all])),
                "fault_only_mae": float(mean_absolute_error(y_sev[fault_mask_all], oof_fault_only_pred[fault_mask_all])),
                "fault_only_qwk": float(
                    cohen_kappa_score(y_sev[fault_mask_all], oof_fault_only_pred[fault_mask_all], weights="quadratic")
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("hier_qwk", ascending=False).reset_index(drop=True)


def plot_npc_summary(
    cross_df: pd.DataFrame,
    sev_df: pd.DataFrame,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)
    models = ["ExtraTrees", "XGBoost", "CatBoost", "SVC_RBF", "MLP"]
    modes = ["raw", "physics_norm", "physics_coral"]
    mode_labels = {"raw": "Raw (10f)", "physics_norm": "Physics-Norm (16f)", "physics_coral": "Physics + CORAL"}
    colors = {"raw": "#7f7f7f", "physics_norm": "#1f77b4", "physics_coral": "#2ca02c"}

    # Panel 1: 5-fold GroupKFold Macro-F1
    gkf_df = cross_df[cross_df["protocol"] == "group_kfold_5"]
    x = np.arange(len(models))
    w = 0.25
    for idx, m in enumerate(modes):
        vals = [gkf_df[(gkf_df["model"] == mdl) & (gkf_df["feature_mode"] == m)]["macro_f1"].iloc[0] for mdl in models]
        axes[0].bar(x + (idx - 1) * w, vals, width=w, color=colors[m], label=mode_labels[m], alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=20, fontsize=8.5)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("OOF Macro-F1")
    axes[0].set_title("5-Fold GroupKFold by Load_pct")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower right")

    # Panel 2: Extreme Load Extrapolation (best per mode across models)
    extrap_protos = [("extrap_light_10_20", "Light Load\n(10-20%)"), ("extrap_overload_90_110", "Overload\n(90-110%)")]
    xe = np.arange(len(extrap_protos))
    for idx, m in enumerate(modes):
        vals = []
        for proto, _ in extrap_protos:
            sub = cross_df[(cross_df["protocol"] == proto) & (cross_df["feature_mode"] == m)]
            vals.append(float(sub["macro_f1"].max()))
        bars = axes[1].bar(xe + (idx - 1) * w, vals, width=w, color=colors[m], label=mode_labels[m], alpha=0.88)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_xticks(xe)
    axes[1].set_xticklabels([lbl for _, lbl in extrap_protos], fontsize=9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Best Model Macro-F1")
    axes[1].set_title("Extreme Load Extrapolation (Train: 25-80%)")
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: Ordinal Severity QWK vs MAE
    y_pos = np.arange(len(sev_df))
    short_names = sev_df["method"].str.replace("_", "\n", n=1).tolist()
    axes[2].barh(y_pos - 0.18, sev_df["hier_qwk"], height=0.34, color="#4c72b0", label="QWK (higher better)")
    axes[2].barh(y_pos + 0.18, sev_df["hier_ordinal_mae"], height=0.34, color="#dd8452", label="Ordinal MAE (lower better)")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(short_names, fontsize=8)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Metric Value")
    axes[2].set_title("Hierarchical Ordinal Severity (5-Fold GroupKFold)")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].legend(fontsize=7.8, loc="lower right")

    plt.suptitle("Task 3: NPC Inverter Cross-Load Fault Diagnosis & Ordinal Severity", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 3 NPC inverter cross-load pipeline.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    cfg_t3 = cfg["task3"]
    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    loaded = load_and_audit_npc(cfg["paths"]["npc_csv"], project_root=project_root)
    df: pd.DataFrame = loaded["df"]
    audit: dict[str, Any] = loaded["audit"]

    cross_df = run_cross_load_fault_experiments(df, cfg_t3, seed=seed)
    cross_df.to_csv(results_dir / "npc_cross_load_compare.csv", index=False, encoding="utf-8-sig")

    gkf_best = (
        cross_df[cross_df["protocol"] == "group_kfold_5"]
        .sort_values("macro_f1", ascending=False)
        .iloc[0]
        .to_dict()
    )
    light_best = (
        cross_df[cross_df["protocol"] == "extrap_light_10_20"]
        .sort_values("macro_f1", ascending=False)
        .iloc[0]
        .to_dict()
    )
    over_best = (
        cross_df[cross_df["protocol"] == "extrap_overload_90_110"]
        .sort_values("macro_f1", ascending=False)
        .iloc[0]
        .to_dict()
    )

    sev_df = run_hierarchical_severity_experiments(
        df=df,
        cfg_t3=cfg_t3,
        best_feature_mode=str(gkf_best["feature_mode"]),
        best_fault_model=str(gkf_best["model"]),
        seed=seed,
    )
    sev_df.to_csv(results_dir / "npc_severity_compare.csv", index=False, encoding="utf-8-sig")
    plot_npc_summary(cross_df, sev_df, results_dir / "npc_cross_load.png")

    # Summary by feature mode for GroupKFold and extreme extrapolations
    mode_summary = {}
    for proto in ["group_kfold_5", "extrap_light_10_20", "extrap_overload_90_110"]:
        sub = cross_df[cross_df["protocol"] == proto]
        mode_summary[proto] = {
            mode: {
                "mean_macro_f1": float(g["macro_f1"].mean()),
                "best_macro_f1": float(g["macro_f1"].max()),
                "best_model": str(g.sort_values("macro_f1", ascending=False).iloc[0]["model"]),
            }
            for mode, g in sub.groupby("feature_mode")
        }

    task3_payload = {
        "audit": audit,
        "best_group_kfold_5": gkf_best,
        "best_extrap_light_10_20": light_best,
        "best_extrap_overload_90_110": over_best,
        "mode_summary": mode_summary,
        "best_severity_method": sev_df.iloc[0].to_dict(),
        "severity_results": sev_df.to_dict(orient="records"),
    }

    metrics_path = results_dir / "metrics.json"
    metrics_all = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics_all["task3"] = task3_payload
    metrics_path.write_text(json.dumps(metrics_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Task 3: NPC Cross-Load Summary ===", flush=True)
    print(f"Clean rows: {audit['clean_rows']} (removed {audit['duplicate_rows_removed']} duplicates)", flush=True)
    print(
        f"Best GroupKFold-5: {gkf_best['model']} ({gkf_best['feature_mode']}) "
        f"OOF Acc={gkf_best['accuracy']:.4f}, OOF Macro-F1={gkf_best['macro_f1']:.4f} "
        f"(fold F1={gkf_best['fold_macro_f1_mean']:.4f}+/-{gkf_best['fold_macro_f1_std']:.4f})",
        flush=True,
    )
    print(
        f"Best Extrap Light (10-20%): {light_best['model']} ({light_best['feature_mode']}) "
        f"Acc={light_best['accuracy']:.4f}, Macro-F1={light_best['macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"Best Extrap Overload (90-110%): {over_best['model']} ({over_best['feature_mode']}) "
        f"Acc={over_best['accuracy']:.4f}, Macro-F1={over_best['macro_f1']:.4f}",
        flush=True,
    )
    print("\n=== Task 3: Hierarchical Ordinal Severity ===", flush=True)
    print(
        sev_df[["strategy_family", "method", "hier_accuracy", "hier_macro_f1", "hier_ordinal_mae", "hier_qwk", "fault_only_mae", "fault_only_qwk"]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
