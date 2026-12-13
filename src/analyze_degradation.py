"""Task 2: Power device V-I curve degradation feature extraction & statistical tests."""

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
from scipy.stats import mannwhitneyu

from src.data.load_ai4i import resolve_project_path
from src.data.load_igbt import DeviceRecord, load_all_devices, summarize_aging_log
from src.features.curve_features import extract_device_features


NUMERIC_TEST_COLS = [
    "V_GE_th",
    "V_GE_th_slope",
    "I_D_max",
    "V_BR",
    "V_BR_slope",
    "V_leak_max",
    "I_leak_vmax",
    "I_leak_100V",
    "I_leak_50V",
    "I_leak_slope",
    "R_off_vmax",
    "R_off_100V",
    "curve_noise_turnon",
    "curve_noise_leakage",
    "curve_noise_breakdown",
]


def cohens_d(x_aged: np.ndarray, x_new: np.ndarray) -> float:
    """Compute Cohen's d (aged - new) with pooled sample SD."""
    n1, n2 = len(x_aged), len(x_new)
    if n1 < 2 or n2 < 2:
        return 0.0
    s1 = float(np.var(x_aged, ddof=1))
    s2 = float(np.var(x_new, ddof=1))
    pooled = np.sqrt(((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2))
    if pooled < 1e-18:
        return 0.0
    return float((np.mean(x_aged) - np.mean(x_new)) / pooled)


def run_separability_tests(
    df: pd.DataFrame,
    p_thresh: float = 0.05,
    d_thresh: float = 0.8,
) -> pd.DataFrame:
    """Run Mann-Whitney U and Cohen's d for both same-family MOSFET and all-device cohorts."""
    cohorts = [
        ("same_family_mosfet_vs_aged", df[df["cohort"] == "aged_mosfet"], df[df["cohort"] == "new_mosfet"]),
        ("all_new_vs_aged", df[df["is_aged"] == 1], df[df["is_aged"] == 0]),
    ]
    rows = []
    for cname, g_aged, g_new in cohorts:
        for col in NUMERIC_TEST_COLS:
            xa = g_aged[col].to_numpy(dtype=float)
            xn = g_new[col].to_numpy(dtype=float)
            if np.ptp(xa) == 0 and np.ptp(xn) == 0 and np.mean(xa) == np.mean(xn):
                u_stat, p_val = 0.0, 1.0
            else:
                res = mannwhitneyu(xa, xn, alternative="two-sided")
                u_stat, p_val = float(res.statistic), float(res.pvalue)
            d_val = cohens_d(xa, xn)
            sig = bool((p_val < p_thresh) and (abs(d_val) > d_thresh))
            rows.append(
                {
                    "comparison": cname,
                    "feature": col,
                    "n_aged": len(xa),
                    "n_new": len(xn),
                    "aged_mean": float(np.mean(xa)),
                    "aged_std": float(np.std(xa, ddof=1)),
                    "new_mean": float(np.mean(xn)),
                    "new_std": float(np.std(xn, ddof=1)),
                    "mann_whitney_u": u_stat,
                    "p_value": p_val,
                    "cohens_d": d_val,
                    "abs_cohens_d": abs(d_val),
                    "significant_separable": sig,
                }
            )
    return pd.DataFrame(rows)


def plot_vth_boxplot(df: pd.DataFrame, out_png: Path) -> None:
    plt.figure(figsize=(7.6, 5.0), dpi=160)
    groups = [
        df.loc[df["cohort"] == "new_igbt", "V_GE_th"].to_numpy(),
        df.loc[df["cohort"] == "new_mosfet", "V_GE_th"].to_numpy(),
        df.loc[df["cohort"] == "aged_mosfet", "V_GE_th"].to_numpy(),
    ]
    labels = [
        f"New IGBT\nIRG4BC30K (n={len(groups[0])})",
        f"New MOSFET\nIRF520Npbf (n={len(groups[1])})",
        f"Aged MOSFET\nF520 (n={len(groups[2])})",
    ]
    bp = plt.boxplot(groups, tick_labels=labels, patch_artist=True, widths=0.5)
    colors = ["#4c72b0", "#55a868", "#c44e52"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    for i, vals in enumerate(groups, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        plt.scatter(np.full_like(vals, i) + jitter, vals, color="#222222", s=18, alpha=0.8, zorder=4)
    plt.ylabel("Threshold Voltage V_GE(th) / V_GS(th) [V]", fontsize=10.5)
    plt.title("Threshold Voltage Distribution at I_D = 250 uA (New vs Aged)", fontsize=11.5)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_leakage_compare(df: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)
    cohorts = ["new_igbt", "new_mosfet", "aged_mosfet"]
    labels = ["New IGBT (n=20)", "New MOSFET (n=20)", "Aged MOSFET (n=5)"]
    colors = ["#4c72b0", "#55a868", "#c44e52"]

    data_100v = [np.abs(df.loc[df["cohort"] == c, "I_leak_100V"].to_numpy()) + 1e-12 for c in cohorts]
    bp1 = axes[0].boxplot(data_100v, tick_labels=labels, patch_artist=True)
    for patch, color in zip(bp1["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("|I_leak @ 100V| [A] (log scale)")
    axes[0].set_title("Leakage Current at 100V")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", labelsize=8.5)

    data_noise = [df.loc[df["cohort"] == c, "curve_noise_leakage"].to_numpy() + 1e-12 for c in cohorts]
    bp2 = axes[1].boxplot(data_noise, tick_labels=labels, patch_artist=True)
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Leakage Curve Residual Noise [A] (log scale)")
    axes[1].set_title("Leakage Curve Smoothness Residual")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].tick_params(axis="x", labelsize=8.5)

    plt.suptitle("Off-State Leakage & Curve Noise Comparison (NASA Power Devices)", fontsize=11.5)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_curves_overlay(records: list[DeviceRecord], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=160)
    style = {
        "new_igbt": ("#4c72b0", 0.35, "New IGBT (n=20)"),
        "new_mosfet": ("#55a868", 0.45, "New MOSFET (n=20)"),
        "aged_mosfet": ("#c44e52", 0.90, "Aged MOSFET (n=5)"),
    }
    seen_labels = set()
    for rec in records:
        color, alpha, label = style[rec.cohort]
        lbl = label if rec.cohort not in seen_labels else None
        seen_labels.add(rec.cohort)

        to = rec.turn_on.sort_values("V")
        axes[0].plot(to["V"], to["I"] * 1e6, color=color, alpha=alpha, lw=1.2, label=lbl)

        lk = rec.leakage.sort_values("V")
        axes[1].semilogy(lk["V"], np.maximum(np.abs(lk["I"]), 1e-11), color=color, alpha=alpha, lw=1.1, label=lbl)

        bd = rec.breakdown.sort_values("V")
        axes[2].semilogy(bd["V"], np.maximum(np.abs(bd["I"]), 1e-11), color=color, alpha=alpha, lw=1.1, label=lbl)

    axes[0].axhline(250.0, color="#222222", ls="--", lw=1.0, label="I_D = 250 uA")
    axes[0].set_title("Turn-On Transfer Characteristics")
    axes[0].set_xlabel("V_GE / V_GS [V]")
    axes[0].set_ylabel("I_D [uA]")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="upper left")

    axes[1].set_title("Off-State Leakage I-V")
    axes[1].set_xlabel("V [V]")
    axes[1].set_ylabel("|I_leak| [A]")
    axes[1].grid(alpha=0.3)

    axes[2].set_title("Breakdown Characteristics")
    axes[2].set_xlabel("V [V]")
    axes[2].set_ylabel("|I| [A]")
    axes[2].grid(alpha=0.3)

    plt.suptitle("V-I Curve Overlay Across 45 Power Devices (New vs Aged)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 2 power device degradation analysis.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    t2 = cfg["task2"]
    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    records, load_summary = load_all_devices(
        nasa_root=cfg["paths"]["nasa_igbt_root"],
        expected_points=int(t2["expected_points_per_csv"]),
        project_root=project_root,
    )
    aging_log_info = summarize_aging_log(cfg["paths"]["aging_log_xls"], project_root=project_root)

    feat_df = extract_device_features(records, vth_current_a=float(t2["vth_current_a"]))
    feat_df.to_csv(results_dir / "device_features.csv", index=False, encoding="utf-8-sig")

    vth_lo, vth_hi = float(t2["vth_valid_range"][0]), float(t2["vth_valid_range"][1])
    oob_df = feat_df[(feat_df["V_GE_th"] < vth_lo) | (feat_df["V_GE_th"] > vth_hi)]

    test_df = run_separability_tests(
        feat_df,
        p_thresh=float(t2["p_value_threshold"]),
        d_thresh=float(t2["cohens_d_threshold"]),
    )
    test_df.to_csv(results_dir / "degradation_test.csv", index=False, encoding="utf-8-sig")

    plot_vth_boxplot(feat_df, results_dir / "vth_boxplot.png")
    plot_leakage_compare(feat_df, results_dir / "leakage_compare.png")
    plot_curves_overlay(records, results_dir / "curves_overlay.png")

    same_sig = test_df[(test_df["comparison"] == "same_family_mosfet_vs_aged") & (test_df["significant_separable"])]
    all_sig = test_df[(test_df["comparison"] == "all_new_vs_aged") & (test_df["significant_separable"])]

    task2_metrics = {
        "load_summary": load_summary,
        "aging_log": aging_log_info,
        "feature_table_shape": [int(feat_df.shape[0]), int(feat_df.shape[1])],
        "nan_count": int(feat_df.isna().sum().sum()),
        "vth_valid_range": [vth_lo, vth_hi],
        "vth_out_of_bounds_count": int(len(oob_df)),
        "vth_out_of_bounds_devices": oob_df["device_uid"].tolist(),
        "vth_summary_by_cohort": {
            cohort: {
                "n": int(len(sub)),
                "mean": float(sub["V_GE_th"].mean()),
                "std": float(sub["V_GE_th"].std(ddof=1)),
                "min": float(sub["V_GE_th"].min()),
                "max": float(sub["V_GE_th"].max()),
            }
            for cohort, sub in feat_df.groupby("cohort")
        },
        "same_family_mosfet_significant_count": int(len(same_sig)),
        "same_family_mosfet_significant_features": same_sig[
            ["feature", "p_value", "cohens_d"]
        ].to_dict(orient="records"),
        "all_new_vs_aged_significant_count": int(len(all_sig)),
        "all_new_vs_aged_significant_features": all_sig[
            ["feature", "p_value", "cohens_d"]
        ].to_dict(orient="records"),
    }

    metrics_path = results_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_all = json.load(f)
    else:
        metrics_all = {}
    metrics_all["task2"] = task2_metrics
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_all, f, ensure_ascii=False, indent=2)

    print(f"Loaded {load_summary['n_devices']} devices / {load_summary['n_csvs_validated']} CSVs (all 200 rows).")
    print(f"Vth out-of-bounds [{vth_lo}, {vth_hi}]: {len(oob_df)}")
    print(f"Same-family MOSFET (new n=20 vs aged n=5) significant features (p<0.05 & |d|>0.8): {len(same_sig)}")
    print(same_sig[["feature", "p_value", "cohens_d"]].to_string(index=False))
    print(f"\nAll-new (n=40) vs aged (n=5) significant features (p<0.05 & |d|>0.8): {len(all_sig)}")
    print(all_sig[["feature", "p_value", "cohens_d"]].to_string(index=False))


if __name__ == "__main__":
    main()
