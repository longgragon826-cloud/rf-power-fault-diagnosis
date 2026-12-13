"""SHAP explainability and 5-fold feature importance stability analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def run_shap_stability_analysis(
    fold_models: list[Any],
    fold_X_val: list[pd.DataFrame],
    feature_names: list[str],
    out_png: Path,
    out_csv: Path,
) -> dict[str, Any]:
    """Compute TreeExplainer SHAP values across 5 folds and verify top-5 stability."""
    all_shap_vals = []
    all_X_vals = []
    fold_top5: list[list[str]] = []

    for fold_idx, (model, X_val_df) in enumerate(zip(fold_models, fold_X_val), start=1):
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_val_df.to_numpy())
        if isinstance(sv, list):
            sv = sv[1]
        elif sv.ndim == 3:
            sv = sv[:, :, 1]

        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        top5 = [feature_names[i] for i in order[:5]]
        fold_top5.append(top5)

        all_shap_vals.append(sv)
        all_X_vals.append(X_val_df.to_numpy())

    shap_concat = np.vstack(all_shap_vals)
    X_concat = np.vstack(all_X_vals)
    X_concat_df = pd.DataFrame(X_concat, columns=feature_names)

    global_mean_abs = np.abs(shap_concat).mean(axis=0)
    global_order = np.argsort(global_mean_abs)[::-1]
    global_top5 = [feature_names[i] for i in global_order[:5]]

    # Count how many folds each global top-5 feature appears in the fold top-5
    rows = []
    for rank, idx in enumerate(global_order, start=1):
        fname = feature_names[idx]
        appearances = sum(1 for t5 in fold_top5 if fname in t5)
        rows.append(
            {
                "global_rank": rank,
                "feature": fname,
                "mean_abs_shap": float(global_mean_abs[idx]),
                "top5_fold_appearances": int(appearances),
                "in_global_top5": rank <= 5,
            }
        )

    stability_df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    stability_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # Summary plot
    plt.figure(figsize=(9, 5.5), dpi=160)
    shap.summary_plot(shap_concat, X_concat_df, show=False, max_display=10)
    plt.title("SHAP Summary (5-Fold Out-of-Fold, XGBoost Binary)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close()

    min_appearances_top5 = int(
        stability_df.loc[stability_df["in_global_top5"], "top5_fold_appearances"].min()
    )
    stable_count_ge4 = int(
        (stability_df.loc[stability_df["in_global_top5"], "top5_fold_appearances"] >= 4).sum()
    )

    return {
        "global_top5": global_top5,
        "fold_top5": fold_top5,
        "min_appearances_in_global_top5": min_appearances_top5,
        "top5_features_appearing_ge_4_folds": stable_count_ge4,
        "stability_table": rows,
    }
