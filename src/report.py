"""End-to-end deliverable verification helper for power-fault-diagnosis (Tasks 1-4)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from src.data.load_ai4i import resolve_project_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify results/metrics.json and summarize all deliverables.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    metrics_path = results_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}. Run pipeline scripts first.")

    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)

    expected_files = [
        # Task 1 & 2 (original 12)
        "metrics.json",
        "cv_compare.csv",
        "imputation_compare.csv",
        "threshold_analysis.csv",
        "shap_stability.csv",
        "pr_curve.png",
        "shap_summary.png",
        "device_features.csv",
        "degradation_test.csv",
        "vth_boxplot.png",
        "leakage_compare.png",
        "curves_overlay.png",
        # Task 3 (NPC Cross-Load & Ordinal Severity)
        "npc_cross_load_compare.csv",
        "npc_severity_compare.csv",
        "npc_cross_load.png",
        # Task 4 (Zero-Prior Anomaly & Industrial Uncertainty / Audit)
        "anomaly_zero_prior.csv",
        "calibration_compare.csv",
        "conformal_triage.csv",
        "noisy_label_audit.csv",
        "calibration_conformal.png",
        # Task 5 (Full-Lifecycle HI & Online LODO RUL Prediction)
        "aging_trajectories.csv",
        "hi_feature_ranking.csv",
        "rul_eval_compare.csv",
        "hi_trajectories.png",
        "rul_prediction_fan.png",
    ]
    missing = [fn for fn in expected_files if not (results_dir / fn).exists()]
    print("=== Deliverable Verification ===")
    print("Results dir:", results_dir)
    print(f"Missing files: {missing if missing else f'None (all {len(expected_files)} deliverables present)'}")

    if "task1" in m:
        t1 = m["task1"]
        best = t1["best_binary_model"]
        best_mc = t1["best_multiclass_model"]
        sel = t1["threshold_analysis"]["selected"]
        print(
            f"[Task 1] Best Binary: {best['model']} ({best['imbalance_strategy']}) "
            f"PR-AUC={best['binary_pr_auc_mean']:.4f}+/-{best['binary_pr_auc_std']:.4f}, "
            f"Lift={t1['pr_auc_lift_vs_baseline_a']:.2f}x"
        )
        print(
            f"[Task 1] Best Multiclass: {best_mc['model']} ({best_mc['imbalance_strategy']}) "
            f"Macro-F1(6c)={best_mc['multiclass_macro_f1_mean']:.4f}+/-{best_mc['multiclass_macro_f1_std']:.4f}, "
            f"Macro-F1(det5)={best_mc['multiclass_det5_macro_f1_mean']:.4f}+/-{best_mc['multiclass_det5_macro_f1_std']:.4f}"
        )
        print(
            f"[Task 1] Operating Point (5x cost): thr={sel['optimal_threshold']:.4f}, "
            f"P={sel['exact_precision']:.4f}, R={sel['exact_recall']:.4f}"
        )
        print(
            f"[Task 1] SHAP top-5: {t1['shap_analysis']['global_top5']} "
            f"(>=4 folds: {t1['shap_analysis']['top5_features_appearing_ge_4_folds']}/5)"
        )

    if "task2" in m:
        t2 = m["task2"]
        print(
            f"[Task 2] Devices={t2['load_summary']['n_devices']}, CSVs={t2['load_summary']['n_csvs_validated']}, "
            f"Shape={t2['feature_table_shape']}, NaNs={t2['nan_count']}, Vth OOB={t2['vth_out_of_bounds_count']}"
        )
        print(f"[Task 2] Same-family MOSFET significant: {t2['same_family_mosfet_significant_count']} features")
        print(f"[Task 2] All-new vs aged significant: {t2['all_new_vs_aged_significant_count']} features")

    if "task3" in m:
        t3 = m["task3"]
        gkf = t3["best_group_kfold_5"]
        lt = t3["best_extrap_light_10_20"]
        ov = t3["best_extrap_overload_90_110"]
        sev = t3["best_severity_method"]
        print(
            f"[Task 3] Best GroupKFold-5: {gkf['model']} ({gkf['feature_mode']}) "
            f"Acc={gkf['accuracy']:.4f}, Macro-F1={gkf['macro_f1']:.4f}"
        )
        print(
            f"[Task 3] Extrap Light(10-20%): {lt['model']} ({lt['feature_mode']}) Macro-F1={lt['macro_f1']:.4f} | "
            f"Overload(90-110%): {ov['model']} ({ov['feature_mode']}) Macro-F1={ov['macro_f1']:.4f}"
        )
        print(
            f"[Task 3] Best Ordinal Severity: {sev['method']} ({sev['strategy_family']}) "
            f"Acc={sev['hier_accuracy']:.4f}, MAE={sev['hier_ordinal_mae']:.4f}, QWK={sev['hier_qwk']:.4f}"
        )

    if "task4" in m:
        t4 = m["task4"]
        best_a = t4["best_nasa_same_family"]
        print(
            f"[Task 4A] NASA Zero-Prior (same-family MOSFET): {best_a['detector']} "
            f"ROC-AUC={best_a['roc_auc_mean']:.4f}+/-{best_a['roc_auc_std']:.4f}, "
            f"PR-AUC={best_a['pr_auc_mean']:.4f}, Recall@FPR<=5%={best_a['recall_at_fpr5_mean']:.4f}"
        )
        cal_map = {r["method"]: r for r in t4["ai4i_calibration_results"]}
        print(
            f"[Task 4B] AI4I Calibration ECE: Uncal={cal_map['Uncalibrated']['ece_mean']:.4f} -> "
            f"Platt={cal_map['Platt_Sigmoid']['ece_mean']:.4f}, Isotonic={cal_map['Isotonic']['ece_mean']:.4f}"
        )
        a05 = [r for r in t4["ai4i_conformal_triage"] if abs(r["alpha"] - 0.05) < 1e-9][0]
        print(
            f"[Task 4C] Mondrian Conformal (alpha=0.05): FaultCov={a05['coverage_fault_mean']:.4f}, "
            f"ManualReview={a05['manual_review_rate_mean']:.4f}, AutoAcc={a05['auto_decision_accuracy_mean']:.4f}"
        )
        top100 = [r for r in t4["ai4i_noisy_label_audit"] if r["slice"] == "Top-100"][0]
        print(
            f"[Task 4D] Confident Learning Audit (Top-100): "
            f"MF=1&no_mode={top100['hits_mf1_no_mode_9']}/9 ({top100['recall_mf1_no_mode_9']*100:.1f}%, {top100['lift_mf1_no_mode_9']:.1f}x lift)"
        )

    if "task5" in m:
        t5 = m["task5"]
        best_r = t5["best_rul_method_overall"]
        top_f = t5["top5_phm_features"][0]
        leads = [r["lead_time_cycles"] for r in t5["early_warning_summary"]]
        print(
            f"[Task 5A] Devices={t5['n_devices']}, Cycles={t5['total_cycles']}, "
            f"Top PHM Feature={top_f['feature']} (score={top_f['composite_phm_score']:.3f}, MK |Z|={top_f['mk_mean_abs_z']:.2f})"
        )
        print(
            f"[Task 5B] Selected HI={t5['hi_meta']['selected_hi_method']} | "
            f"Best LODO RUL={best_r['method']} MAE={best_r['mae_cycles']:.1f}c, "
            f"RMSE={best_r['rmse_cycles']:.1f}c, RE={best_r['mean_rel_error_pct']:.1f}%, "
            f"a-l(20%)={best_r['alpha_lambda_acc_20pct']*100:.1f}%, PICP90={best_r['picp_90']*100:.1f}%"
        )
        print(f"[Task 5C] Early Warning Lead Time (cycles): min={min(leads)}, median={sorted(leads)[len(leads)//2]}, max={max(leads)}")

    if missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
