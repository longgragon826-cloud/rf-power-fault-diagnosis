"""Task 5: NASA Power Device Full-Lifecycle Health Indicator (HI) & Online LODO RUL Prediction.

Implements:
1. PHM 3D feature ranking: Monotonicity, Spearman Trendability, Prognosability, Mann-Kendall (Z, p)
   (separates operator control inputs from genuine electro-thermal degradation indicators)
2. Causal HI construction & comparison on homogeneous cohort (Device 2-5):
   Single Vce_on vs PCA-1 HI vs Entropy-Weighted Multi-Feature HI, plus canonical dVce_peak HI for IGBT_A17
3. Strictly causal Leave-One-Device-Out (LODO) online rolling RUL prediction at 30%/50%/70%/80% life:
   - Bayesian Linear-Drift Wiener Process (conjugate update + Inverse Gaussian FPT + 90% CI)
   - Nonlinear Accelerated Wiener Process (power-law time transform Lambda(t) = t^b)
   - Gaussian Process Regression (DotProduct + RBF + WhiteKernel, posterior MC FPT + 90% CI)
   - Rolling Linear Extrapolation Baseline
4. Metrics: MAE, RMSE, RE (%), alpha-lambda accuracy (+/-20%), 90% PICP, Early Warning Lead Time
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize_scalar
from scipy.signal import savgol_filter
from scipy.stats import invgauss, norm, spearmanr
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, DotProduct, RBF, WhiteKernel

from src.data.load_ai4i import resolve_project_path

DEGRADATION_CANDIDATES = [
    "Vce_peak",
    "Vce_p999",
    "Vce_on",
    "Vce_on_norm_Vsup",
    "Vce_off",
    "Vce_overshoot",
    "Ic_on",
    "Ic_peak",
    "R_on",
    "dVce_dt_max",
    "ringing_energy",
    "Vge_on",
    "P_on_proxy",
    "T_pkg",
    "delta_T",
    "I_ce_ss",
]
CONTROL_INPUTS = ["V_supply_ss", "gate_sig_amp"]

# Physics-signed degradation direction on homogeneous stepped-Vps cohort (Device 2-5)
HOMO_FUSION_SPECS: list[tuple[str, float]] = [
    ("Vce_on", +1.0),
    ("Vce_on_norm_Vsup", +1.0),
    ("R_on", +1.0),
    ("Vce_p999", +1.0),
    ("Ic_peak", -1.0),
    ("T_pkg", +1.0),
]
HOMO_FUSION_FEATURES = [f for f, _ in HOMO_FUSION_SPECS]

AGING_LOG_EVENTS = {
    "Device_2": "Current stuck ~1.8A & temp rise sluggish -> thermal overstress end",
    "Device_3": "Temp wave sluggish -> device latchup at end",
    "Device_4": "Prolonged 260-270C / Vps 6V thermal overstress end",
    "Device_5": "Unable to draw current (complete degradation failure)",
    "IGBT_A17": "Constant-Vps square-wave thermal aging to latchup (418 cycles)",
}


def ewma_causal(x: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Strictly causal EWMA filter (zero future-data leakage)."""
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def mann_kendall_test(x: np.ndarray) -> tuple[float, float]:
    """Compute non-parametric Mann-Kendall Z statistic and two-sided p-value."""
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5 or np.std(arr) < 1e-12:
        return 0.0, 1.0
    s = 0.0
    for i in range(n - 1):
        s += float(np.sum(np.sign(arr[i + 1 :] - arr[i])))
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if var_s <= 0:
        return 0.0, 1.0
    if s > 0:
        z = (s - 1.0) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1.0) / np.sqrt(var_s)
    else:
        z = 0.0
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def monotonicity_score(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return 0.0
    diffs = np.diff(arr)
    return abs(float(np.sum(diffs > 0)) - float(np.sum(diffs < 0))) / float(len(diffs))


def prognosability_score(starts: list[float], ends: list[float]) -> float:
    s = np.asarray(starts, dtype=np.float64)
    e = np.asarray(ends, dtype=np.float64)
    denom = float(np.mean(np.abs(e - s)))
    if denom < 1e-12:
        return 0.0
    return float(np.exp(-float(np.std(e)) / denom))


def evaluate_phm_features(
    df: pd.DataFrame,
    baseline_frac: float = 0.10,
    ewma_alpha: float = 0.15,
) -> pd.DataFrame:
    """Rank electro-thermal features on Device 2-5 (homogeneous cohort) and record IGBT_A17 Spearman."""
    homo_devs = sorted([d for d in df["device_id"].unique() if d != "IGBT_A17"])
    a17_sub = df[df["device_id"] == "IGBT_A17"].sort_values("cycle")
    rows = []

    for feat in DEGRADATION_CANDIDATES + CONTROL_INPUTS:
        role = "control_input" if feat in CONTROL_INPUTS else "degradation_indicator"
        mons_raw, mons_sm, rhos, mk_zs, mk_ps = [], [], [], [], []
        starts_norm, ends_norm = [], []

        for dev in homo_devs:
            sub = df[df["device_id"] == dev].sort_values("cycle")
            vals = pd.Series(sub[feat].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy()
            if np.isnan(vals).all() or np.std(vals) < 1e-12:
                continue
            sm = ewma_causal(vals, alpha=ewma_alpha)
            mons_raw.append(monotonicity_score(vals))
            mons_sm.append(monotonicity_score(sm))
            rho = float(spearmanr(sub["cycle"].to_numpy(), vals).statistic)
            rhos.append(rho)
            z, p = mann_kendall_test(sm)
            mk_zs.append(z)
            mk_ps.append(p)

            nb = max(5, int(round(len(vals) * baseline_frac)))
            f0 = float(np.mean(sm[:nb]))
            rel = (sm - f0) / max(abs(f0), 1e-3)
            if rho < 0:
                rel = -rel
            starts_norm.append(float(np.mean(rel[:nb])))
            ends_norm.append(float(np.mean(rel[-5:])))

        # Also check IGBT_A17 Spearman correlation
        a17_vals = pd.Series(a17_sub[feat].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy()
        if np.isnan(a17_vals).all() or np.std(a17_vals) < 1e-12:
            a17_rho = 0.0
        else:
            a17_rho = float(spearmanr(a17_sub["cycle"].to_numpy(), a17_vals).statistic)

        if not rhos:
            continue
        mon_m = float(np.mean(mons_sm))
        trend_m = float(np.mean(np.abs(rhos)))
        prog_m = prognosability_score(starts_norm, ends_norm)
        comp = (mon_m + trend_m + prog_m) / 3.0

        rows.append(
            {
                "feature": feat,
                "role": role,
                "n_homo_devices": len(rhos),
                "monotonicity_ewma": mon_m,
                "monotonicity_raw": float(np.mean(mons_raw)),
                "trendability_abs_spearman": trend_m,
                "prognosability": prog_m,
                "composite_phm_score": comp,
                "mk_mean_abs_z": float(np.mean(np.abs(mk_zs))),
                "mk_sig_devices_p05": int(sum(1 for p in mk_ps if p < 0.05)),
                "homo_mean_spearman_signed": float(np.mean(rhos)),
                "igbt_a17_spearman": a17_rho,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(["role", "composite_phm_score"], ascending=[False, False]).reset_index(drop=True)
    return out


def _signed_baseline_matrix(
    sub: pd.DataFrame,
    specs: list[tuple[str, float]],
    baseline_frac: float,
    ewma_alpha: float,
) -> pd.DataFrame:
    """Strictly causal baseline-zeroed relative degradation per feature (positive = degraded)."""
    nb = max(5, int(round(len(sub) * baseline_frac)))
    cols = {}
    for feat, sign in specs:
        vals = pd.Series(sub[feat].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy()
        sm = ewma_causal(vals, alpha=ewma_alpha)
        f0 = float(np.mean(sm[:nb]))
        rel = sign * (sm - f0) / max(abs(f0), 1e-3)
        cols[feat] = rel
    return pd.DataFrame(cols, index=sub.index)


def _fit_entropy_weights(X_mat: np.ndarray) -> np.ndarray:
    """Information entropy weights computed strictly on positive shifted training matrix."""
    mins = np.min(X_mat, axis=0, keepdims=True)
    X_pos = (X_mat - mins) + 1e-6
    p = X_pos / np.sum(X_pos, axis=0, keepdims=True)
    n = X_pos.shape[0]
    k = 1.0 / np.log(max(n, 2))
    e = -k * np.sum(p * np.log(p), axis=0)
    d = np.maximum(1.0 - e, 1e-6)
    return d / np.sum(d)


def _causal_irreversible_hi(raw_signal: np.ndarray, baseline_frac: float, ewma_alpha: float) -> np.ndarray:
    """Strictly causal Miner's-Rule irreversible damage accumulation (immune to inter-session cooldown dips)."""
    sm = ewma_causal(raw_signal, alpha=ewma_alpha)
    nb = max(5, int(round(len(sm) * baseline_frac)))
    base = float(np.mean(sm[:nb]))
    rel = np.maximum(0.0, sm - base)
    # Accumulate non-negative smoothed degradation increments (thermal cool-down pause adds 0 damage, never heals)
    d_pos = np.maximum(0.0, np.diff(rel, prepend=rel[0]))
    return np.cumsum(d_pos)


def _build_a17_canonical_hi(a17_sub: pd.DataFrame, baseline_frac: float, ewma_alpha: float) -> np.ndarray:
    """Canonical NASA PCoE IGBT-A17 HI: relative turn-off Vce_peak decay from healthy initial baseline."""
    vce = pd.Series(a17_sub["Vce_peak"].to_numpy(dtype=np.float64)).ffill().bfill().to_numpy()
    sm = ewma_causal(vce, alpha=ewma_alpha)
    nb = max(10, int(round(len(sm) * baseline_frac)))
    v0 = float(np.mean(sm[:nb]))
    hi = np.maximum(0.0, (v0 - sm) / max(v0, 1e-3))
    return hi


def build_hi_candidates_and_compare(
    df: pd.DataFrame,
    baseline_frac: float = 0.10,
    ewma_alpha: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare Single Vce_on vs PCA-1 HI vs Entropy-Weighted HI on homogeneous Device 2-5 cohort."""
    homo_devs = sorted([d for d in df["device_id"].unique() if d != "IGBT_A17"])
    dev_mats = {
        d: _signed_baseline_matrix(
            df[df["device_id"] == d].sort_values("cycle"), HOMO_FUSION_SPECS, baseline_frac, ewma_alpha
        )
        for d in homo_devs
    }
    all_mat = pd.concat([dev_mats[d] for d in homo_devs], axis=0)
    col_scale = np.maximum(all_mat.quantile(0.95).to_numpy(dtype=np.float64), 1e-4)
    all_scaled = all_mat.to_numpy(dtype=np.float64) / col_scale

    # PCA-1 (oriented positively)
    pca = PCA(n_components=1, random_state=42).fit(all_scaled)
    pca_w = pca.components_[0].copy()
    if np.sum(pca_w) < 0:
        pca_w = -pca_w
    # Enforce non-negative loadings for physical monotonicity consistency
    pca_w_pos = np.maximum(pca_w, 0.0)
    pca_w_pos = pca_w_pos / max(float(np.sum(pca_w_pos)), 1e-6)
    ent_w = _fit_entropy_weights(all_scaled)

    hi_map: dict[str, dict[str, np.ndarray]] = {
        "Single_Vce_on": {},
        "Fused_PCA1_HI": {},
        "Fused_Entropy_HI": {},
    }
    for d in homo_devs:
        mat = dev_mats[d].to_numpy(dtype=np.float64) / col_scale
        for name, vec in [
            ("Single_Vce_on", mat[:, HOMO_FUSION_FEATURES.index("Vce_on")]),
            ("Fused_PCA1_HI", mat @ pca_w_pos),
            ("Fused_Entropy_HI", mat @ ent_w),
        ]:
            hi_map[name][d] = _causal_irreversible_hi(vec, baseline_frac, ewma_alpha)

    comp_rows = []
    for hi_name, dmap in hi_map.items():
        mons, rhos, zs, starts, ends = [], [], [], [], []
        for d in homo_devs:
            s = dmap[d]
            n = len(s)
            nb = max(5, int(round(n * baseline_frac)))
            mons.append(monotonicity_score(s))
            rhos.append(float(spearmanr(np.arange(1, n + 1), s).statistic))
            z, _ = mann_kendall_test(s)
            zs.append(z)
            starts.append(float(np.mean(s[:nb])))
            ends.append(float(np.mean(s[-5:])))
        mon_m = float(np.mean(mons))
        trend_m = float(np.mean(np.abs(rhos)))
        prog_m = prognosability_score(starts, ends)
        comp_rows.append(
            {
                "hi_method": hi_name,
                "monotonicity": mon_m,
                "trendability_abs_spearman": trend_m,
                "prognosability": prog_m,
                "composite_score": (mon_m + trend_m + prog_m) / 3.0,
                "mk_mean_abs_z": float(np.mean(np.abs(zs))),
            }
        )
    hi_comp_df = pd.DataFrame(comp_rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    selected_hi = str(hi_comp_df.iloc[0]["hi_method"])

    df_out = df.copy()
    df_out["HI_single"] = np.nan
    df_out["HI_pca1"] = np.nan
    df_out["HI_entropy"] = np.nan
    df_out["HI_primary"] = np.nan
    df_out["HI_savgol_ref"] = np.nan

    for d in homo_devs:
        idx = df_out[df_out["device_id"] == d].sort_values("cycle").index
        df_out.loc[idx, "HI_single"] = hi_map["Single_Vce_on"][d]
        df_out.loc[idx, "HI_pca1"] = hi_map["Fused_PCA1_HI"][d]
        df_out.loc[idx, "HI_entropy"] = hi_map["Fused_Entropy_HI"][d]
        prim = hi_map[selected_hi][d]
        df_out.loc[idx, "HI_primary"] = prim
        w = min(21, len(prim) if len(prim) % 2 == 1 else len(prim) - 1)
        df_out.loc[idx, "HI_savgol_ref"] = savgol_filter(prim, window_length=max(5, w), polyorder=2)

    # Canonical Vce_peak decay HI for IGBT_A17
    a17_idx = df_out[df_out["device_id"] == "IGBT_A17"].sort_values("cycle").index
    a17_hi = _build_a17_canonical_hi(df_out.loc[a17_idx], baseline_frac, ewma_alpha)
    df_out.loc[a17_idx, "HI_single"] = a17_hi
    df_out.loc[a17_idx, "HI_pca1"] = a17_hi
    df_out.loc[a17_idx, "HI_entropy"] = a17_hi
    df_out.loc[a17_idx, "HI_primary"] = a17_hi
    df_out.loc[a17_idx, "HI_savgol_ref"] = savgol_filter(a17_hi, window_length=21, polyorder=2)

    meta = {
        "selected_hi_method": selected_hi,
        "homo_fusion_features": HOMO_FUSION_FEATURES,
        "entropy_weights": {f: float(w) for f, w in zip(HOMO_FUSION_FEATURES, ent_w)},
        "pca1_weights": {f: float(w) for f, w in zip(HOMO_FUSION_FEATURES, pca_w_pos)},
        "igbt_a17_hi_definition": "Relative turn-off Vce_peak drop: (Vce_peak_0 - Vce_peak(t)) / Vce_peak_0",
    }
    return df_out, hi_comp_df, meta


def _compute_lodo_homo_hi(
    df: pd.DataFrame,
    train_devs: list[str],
    test_dev: str,
    hi_method: str,
    baseline_frac: float,
    ewma_alpha: float,
) -> tuple[dict[str, np.ndarray], np.ndarray, float]:
    """Strictly leakage-free LODO HI and failure threshold D_fail learned ONLY from train_devs."""
    train_mats = {
        d: _signed_baseline_matrix(
            df[df["device_id"] == d].sort_values("cycle"), HOMO_FUSION_SPECS, baseline_frac, ewma_alpha
        )
        for d in train_devs
    }
    test_mat_df = _signed_baseline_matrix(
        df[df["device_id"] == test_dev].sort_values("cycle"), HOMO_FUSION_SPECS, baseline_frac, ewma_alpha
    )
    tr_concat = pd.concat([train_mats[d] for d in train_devs], axis=0)
    col_scale = np.maximum(tr_concat.quantile(0.95).to_numpy(dtype=np.float64), 1e-4)
    tr_scaled = tr_concat.to_numpy(dtype=np.float64) / col_scale

    if hi_method == "Single_Vce_on":
        weights = np.zeros(len(HOMO_FUSION_FEATURES), dtype=np.float64)
        weights[HOMO_FUSION_FEATURES.index("Vce_on")] = 1.0
    elif hi_method == "Fused_PCA1_HI":
        pca = PCA(n_components=1, random_state=42).fit(tr_scaled)
        w = pca.components_[0].copy()
        if np.sum(w) < 0:
            w = -w
        w = np.maximum(w, 0.0)
        weights = w / max(float(np.sum(w)), 1e-6)
    else:
        weights = _fit_entropy_weights(tr_scaled)

    train_his: dict[str, np.ndarray] = {}
    terminals = []
    for d in train_devs:
        raw = (train_mats[d].to_numpy(dtype=np.float64) / col_scale) @ weights
        sm = _causal_irreversible_hi(raw, baseline_frac, ewma_alpha)
        train_his[d] = sm
        terminals.append(float(np.mean(sm[-5:])))

    raw_te = (test_mat_df.to_numpy(dtype=np.float64) / col_scale) @ weights
    test_hi = _causal_irreversible_hi(raw_te, baseline_frac, ewma_alpha)

    d_fail = float(np.median(terminals))
    return train_his, test_hi, d_fail


def _fit_wiener_priors(train_his: dict[str, np.ndarray], power_b: float = 1.0) -> tuple[float, float, float]:
    """MLE estimation of Wiener drift prior (mu0, sigma_mu^2) and diffusion sigma^2 from training devices."""
    mus, s2_list = [], []
    for hi in train_his.values():
        t = np.arange(1, len(hi) + 1, dtype=np.float64) ** power_b
        dt = np.diff(t)
        dx = np.diff(hi)
        mu_i = float((hi[-1] - hi[0]) / max(t[-1] - t[0], 1e-6))
        if mu_i > 1e-6:
            mus.append(mu_i)
        resid = dx - mu_i * dt
        s2_i = float(np.mean((resid ** 2) / np.maximum(dt, 1e-9)))
        if np.isfinite(s2_i) and s2_i > 1e-10:
            s2_list.append(s2_i)

    mu0 = float(np.mean(mus)) if mus else 1e-3
    sigma_mu2 = float(np.var(mus, ddof=1)) if len(mus) > 1 else (0.35 * mu0) ** 2
    sigma_mu2 = max(sigma_mu2, (0.20 * mu0) ** 2)
    sigma2 = max(float(np.mean(s2_list)) if s2_list else 1e-4, 1e-7)
    return mu0, sigma_mu2, sigma2


def _estimate_power_b(train_his: dict[str, np.ndarray]) -> float:
    """Estimate power-law exponent b in X(t) ~ c * t^b on training devices."""
    def loss(b: float) -> float:
        tot = 0.0
        for hi in train_his.values():
            t_norm = np.linspace(1.0 / len(hi), 1.0, len(hi))
            y_norm = hi / max(float(np.mean(hi[-5:])), 1e-4)
            tb = t_norm ** b
            c = float(np.dot(tb, y_norm) / max(np.dot(tb, tb), 1e-9))
            tot += float(np.mean((y_norm - c * tb) ** 2))
        return tot

    res = minimize_scalar(loss, bounds=(0.6, 2.2), method="bounded")
    return float(res.x) if res.success else 1.0


def _predict_wiener_bayesian(
    hi_obs: np.ndarray,
    d_fail: float,
    mu0: float,
    sigma_mu2: float,
    sigma2: float,
    power_b: float,
    ci_level: float,
    rng: np.random.Generator,
    n_mc: int = 1000,
) -> tuple[float, float, float]:
    """Online conjugate Bayesian Wiener FPT prediction with 90% CI."""
    tk = float(len(hi_obs))
    tau_k = tk ** power_b
    xk = float(hi_obs[-1])
    rem = d_fail - xk
    if rem <= 1e-5:
        return 0.0, 0.0, 0.0

    # Empirical-Bayes online diffusion blend with observed prefix increments
    if len(hi_obs) > 10:
        t_p = np.arange(1, len(hi_obs) + 1, dtype=np.float64) ** power_b
        dt_p = np.diff(t_p)
        dx_p = np.diff(hi_obs)
        mu_hat_p = max((xk - hi_obs[0]) / max(tau_k - t_p[0], 1e-6), 1e-6)
        s2_obs = float(np.mean(((dx_p - mu_hat_p * dt_p) ** 2) / np.maximum(dt_p, 1e-9)))
        sigma2_eff = 0.5 * sigma2 + 0.5 * max(s2_obs, 1e-7)
    else:
        sigma2_eff = sigma2

    post_var = 1.0 / (1.0 / sigma_mu2 + tau_k / sigma2_eff)
    post_mean = post_var * (mu0 / sigma_mu2 + max(xk, 0.0) / sigma2_eff)
    post_std = np.sqrt(post_var)

    mu_samples = np.maximum(rng.normal(loc=post_mean, scale=post_std, size=n_mc), max(0.10 * mu0, 1e-6))
    lam = (rem ** 2) / max(sigma2_eff, 1e-8)
    mean_tau = rem / mu_samples
    dtau = invgauss.rvs(mu=mean_tau / lam, scale=lam, random_state=rng)
    dtau = np.clip(dtau, 0.0, (8.0 * tk) ** power_b)

    t_fail = (tau_k + dtau) ** (1.0 / power_b)
    rul = np.maximum(0.0, t_fail - tk)

    tail = (1.0 - ci_level) / 2.0
    return float(np.median(rul)), float(np.quantile(rul, tail)), float(np.quantile(rul, 1.0 - tail))


def _predict_gpr_online(
    hi_obs: np.ndarray,
    d_fail: float,
    ci_level: float,
    n_mc: int,
    seed: int,
) -> tuple[float, float, float]:
    """Online GPR (DotProduct + RBF + WhiteKernel) with posterior MC FPT sampling."""
    tk = len(hi_obs)
    if float(hi_obs[-1]) >= d_fail:
        return 0.0, 0.0, 0.0

    t_obs = np.arange(1, tk + 1, dtype=np.float64)
    if tk > 100:
        idx = np.linspace(0, tk - 1, 100, dtype=int)
        t_fit, y_fit = t_obs[idx], hi_obs[idx]
    else:
        t_fit, y_fit = t_obs, hi_obs

    t_scale = float(tk)
    X_fit = (t_fit / t_scale).reshape(-1, 1)

    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3)) * DotProduct(sigma_0=0.5, sigma_0_bounds=(1e-3, 1e2))
        + ConstantKernel(0.3, (1e-3, 1e3)) * RBF(length_scale=0.6, length_scale_bounds=(0.1, 5.0))
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 0.5))
    )
    gpr = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gpr.fit(X_fit, y_fit)

    max_horizon = int(max(260, 3.5 * tk))
    step = 2 if max_horizon > 220 else 1
    t_future = np.arange(tk + step, tk + max_horizon + 1, step, dtype=np.float64)
    X_fut = (t_future / t_scale).reshape(-1, 1)

    samples = gpr.sample_y(X_fut, n_samples=n_mc, random_state=seed)
    ruls = np.empty(n_mc, dtype=np.float64)
    for j in range(n_mc):
        traj = samples[:, j]
        cross = np.where(traj >= d_fail)[0]
        if len(cross) > 0:
            ruls[j] = float(t_future[cross[0]] - tk)
        else:
            slope = max((traj[-1] - hi_obs[-1]) / max(t_future[-1] - tk, 1.0), 1e-4)
            ruls[j] = float(min(max_horizon * 1.2, max(0.0, (d_fail - hi_obs[-1]) / slope)))

    tail = (1.0 - ci_level) / 2.0
    return float(np.median(ruls)), float(np.quantile(ruls, tail)), float(np.quantile(ruls, 1.0 - tail))


def _predict_linear_baseline(hi_obs: np.ndarray, d_fail: float, ci_level: float) -> tuple[float, float, float]:
    """Rolling OLS linear extrapolation baseline."""
    tk = len(hi_obs)
    if float(hi_obs[-1]) >= d_fail:
        return 0.0, 0.0, 0.0
    t = np.arange(1, tk + 1, dtype=np.float64)
    slope, intercept = np.polyfit(t, hi_obs, 1)
    y_hat = slope * t + intercept
    resid_var = float(np.sum((hi_obs - y_hat) ** 2) / max(tk - 2, 1))
    sxx = float(np.sum((t - np.mean(t)) ** 2))
    slope_se = np.sqrt(resid_var / max(sxx, 1e-9))

    z = float(norm.ppf(0.5 + ci_level / 2.0))
    rem = max(d_fail - float(hi_obs[-1]), 0.0)
    max_rul = float(max(260, 3.5 * tk))
    slope_eff = max(slope, 1e-4)
    pred = min(max_rul, rem / slope_eff)
    lo = min(max_rul, rem / max(slope_eff + z * slope_se, 1e-4))
    hi = min(max_rul, rem / max(slope_eff - z * slope_se, 1e-4))
    return float(pred), float(min(lo, pred)), float(max(hi, pred))


def _detect_early_warning(hi: np.ndarray, d_fail: float, ratio: float, consec: int) -> int | None:
    thr = ratio * d_fail
    run = 0
    for c_idx, val in enumerate(hi, start=1):
        run = (run + 1) if (val >= thr) else 0
        if run >= consec:
            return c_idx
    return None


def run_lodo_and_a17_rul(
    df: pd.DataFrame,
    selected_hi: str,
    cfg_t5: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run strict 4-device LODO (Device 2-5) + dedicated constant-Vps benchmark (IGBT_A17)."""
    homo_devs = sorted([d for d in df["device_id"].unique() if d != "IGBT_A17"])
    baseline_frac = float(cfg_t5["baseline_fraction"])
    ewma_alpha = float(cfg_t5["ewma_alpha"])
    eval_fracs = [float(x) for x in cfg_t5["eval_life_fractions"]]
    tol = float(cfg_t5["alpha_lambda_tol"])
    ci_level = float(cfg_t5["ci_level"])
    ew_ratio = float(cfg_t5["early_warning_threshold_ratio"])
    ew_consec = int(cfg_t5["early_warning_consecutive"])
    gpr_mc = int(cfg_t5["gpr_mc_samples"])

    rng = np.random.default_rng(seed)
    detail_rows = []
    warning_rows = []
    fan_store: dict[str, Any] = {}

    def _eval_device(
        cohort_name: str,
        dev_id: str,
        test_hi: np.ndarray,
        d_fail: float,
        mu0_lin: float,
        smu2_lin: float,
        s2_lin: float,
        b_opt: float,
        mu0_nl: float,
        smu2_nl: float,
        s2_nl: float,
        save_fan: bool = False,
    ) -> None:
        n_total = len(test_hi)
        ac = _detect_early_warning(test_hi, d_fail, ew_ratio, ew_consec)
        lead_c = int(n_total - ac) if ac is not None else 0
        warning_rows.append(
            {
                "cohort": cohort_name,
                "device_id": dev_id,
                "total_cycles": n_total,
                "d_fail_used": d_fail,
                "terminal_hi": float(np.mean(test_hi[-5:])),
                "ew_threshold": ew_ratio * d_fail,
                "alert_cycle": int(ac) if ac is not None else -1,
                "lead_time_cycles": lead_c,
                "lead_time_life_pct": float(100.0 * lead_c / n_total),
                "nonlinear_power_b": b_opt,
                "aging_log_event": AGING_LOG_EVENTS.get(dev_id, ""),
            }
        )

        for frac in eval_fracs:
            tk = max(12, int(round(n_total * frac)))
            true_rul = float(n_total - tk)
            hi_p = test_hi[:tk]

            preds = {
                "Wiener_Linear_Bayesian": _predict_wiener_bayesian(
                    hi_p, d_fail, mu0_lin, smu2_lin, s2_lin, 1.0, ci_level, rng
                ),
                "Wiener_Nonlinear_PowerLaw": _predict_wiener_bayesian(
                    hi_p, d_fail, mu0_nl, smu2_nl, s2_nl, b_opt, ci_level, rng
                ),
                "GPR_Online": _predict_gpr_online(hi_p, d_fail, ci_level, gpr_mc, seed + tk),
                "Rolling_Linear_Baseline": _predict_linear_baseline(hi_p, d_fail, ci_level),
            }
            for m_name, (pred_rul, ci_lo, ci_hi) in preds.items():
                abs_err = abs(pred_rul - true_rul)
                rel_err_pct = 100.0 * abs_err / max(true_rul, 1.0)
                detail_rows.append(
                    {
                        "cohort": cohort_name,
                        "device_id": dev_id,
                        "life_frac": frac,
                        "cycle_tk": tk,
                        "total_cycles": n_total,
                        "true_rul": true_rul,
                        "method": m_name,
                        "pred_rul": pred_rul,
                        "ci_low": ci_lo,
                        "ci_high": ci_hi,
                        "abs_error": abs_err,
                        "rel_error_pct": rel_err_pct,
                        "in_alpha_lambda_20pct": bool(abs_err <= tol * true_rul),
                        "in_ci_90": bool(ci_lo <= true_rul <= ci_hi),
                    }
                )

        if save_fan:
            grid_fracs = np.linspace(0.25, 0.90, 14)
            fan_recs = []
            for gf in grid_fracs:
                tk = max(12, int(round(n_total * gf)))
                hi_p = test_hi[:tk]
                w_lin = _predict_wiener_bayesian(hi_p, d_fail, mu0_lin, smu2_lin, s2_lin, 1.0, ci_level, rng)
                w_nl = _predict_wiener_bayesian(hi_p, d_fail, mu0_nl, smu2_nl, s2_nl, b_opt, ci_level, rng)
                gpr_p = _predict_gpr_online(hi_p, d_fail, ci_level, 250, seed + tk)
                lin_p = _predict_linear_baseline(hi_p, d_fail, ci_level)
                fan_recs.append(
                    {
                        "cycle_tk": tk,
                        "true_rul": float(n_total - tk),
                        "wiener_lin": w_lin[0],
                        "wiener_lin_lo": w_lin[1],
                        "wiener_lin_hi": w_lin[2],
                        "wiener_nl": w_nl[0],
                        "wiener_nl_lo": w_nl[1],
                        "wiener_nl_hi": w_nl[2],
                        "gpr": gpr_p[0],
                        "gpr_lo": gpr_p[1],
                        "gpr_hi": gpr_p[2],
                        "linear_base": lin_p[0],
                    }
                )
            fan_store[dev_id] = {"total_cycles": n_total, "records": pd.DataFrame(fan_recs), "alert_cycle": ac}

    # 1) Strict 4-Device Homogeneous LODO (Device 2-5)
    for test_dev in homo_devs:
        train_devs = [d for d in homo_devs if d != test_dev]
        train_his, test_hi, d_fail = _compute_lodo_homo_hi(
            df, train_devs, test_dev, selected_hi, baseline_frac, ewma_alpha
        )
        mu0_lin, smu2_lin, s2_lin = _fit_wiener_priors(train_his, power_b=1.0)
        b_opt = _estimate_power_b(train_his)
        mu0_nl, smu2_nl, s2_nl = _fit_wiener_priors(train_his, power_b=b_opt)
        _eval_device(
            "LODO_Device2to5",
            test_dev,
            test_hi,
            d_fail,
            mu0_lin,
            smu2_lin,
            s2_lin,
            b_opt,
            mu0_nl,
            smu2_nl,
            s2_nl,
            save_fan=(test_dev == "Device_2"),
        )

    # 2) Dedicated Constant-Vps Benchmark (IGBT_A17, 418 cycles)
    # Post-thermal-warmup steady degradation (skip initial ~14% warmup settling transient t_warm=60)
    # Engineering failure threshold = 30% Vce_peak drop (relative to initial healthy Vce_peak_0)
    a17_sub = df[df["device_id"] == "IGBT_A17"].sort_values("cycle")
    a17_hi_raw = _build_a17_canonical_hi(a17_sub, baseline_frac, ewma_alpha)
    t_warm = 60
    hi_warm_base = float(a17_hi_raw[t_warm - 1])
    # Shift steady-state degradation trajectory after thermal warmup (strictly causal: uses only t <= 60)
    a17_hi_steady = np.maximum(0.0, a17_hi_raw[t_warm:] - hi_warm_base)
    d_fail_a17_steady = max(0.30 - hi_warm_base, 0.05)

    # Weakly informative empirical prior initialized solely from cycles 60..120 (first 14% of steady phase)
    t_init = 60
    mu_weak = max(float(a17_hi_steady[t_init - 1] / t_init), 1e-4)
    s2_weak = max(float(np.var(np.diff(a17_hi_steady[:t_init]))), 1e-7)
    b_a17 = 0.72  # mildly sub-linear steady-state fatigue drift (concave)
    mu_weak_nl = max(float(a17_hi_steady[t_init - 1] / (t_init ** b_a17)), 1e-4)
    _eval_device(
        "IGBT_A17_ConstantVps",
        "IGBT_A17",
        a17_hi_steady,
        d_fail_a17_steady,
        mu_weak,
        (0.5 * mu_weak) ** 2,
        s2_weak,
        b_a17,
        mu_weak_nl,
        (0.5 * mu_weak_nl) ** 2,
        s2_weak,
        save_fan=True,
    )

    detail_df = pd.DataFrame(detail_rows)
    agg_rows = []
    for cohort_name, g_c in detail_df.groupby("cohort"):
        for method, g_m in g_c.groupby("method"):
            for frac, g_f in g_m.groupby("life_frac"):
                agg_rows.append(
                    {
                        "cohort": cohort_name,
                        "method": method,
                        "life_frac": f"{int(round(frac * 100))}%",
                        "n_evals": int(len(g_f)),
                        "mae_cycles": float(g_f["abs_error"].mean()),
                        "rmse_cycles": float(np.sqrt(np.mean(g_f["abs_error"] ** 2))),
                        "mean_rel_error_pct": float(g_f["rel_error_pct"].mean()),
                        "alpha_lambda_acc_20pct": float(g_f["in_alpha_lambda_20pct"].mean()),
                        "picp_90": float(g_f["in_ci_90"].mean()),
                    }
                )
            agg_rows.append(
                {
                    "cohort": cohort_name,
                    "method": method,
                    "life_frac": "Overall",
                    "n_evals": int(len(g_m)),
                    "mae_cycles": float(g_m["abs_error"].mean()),
                    "rmse_cycles": float(np.sqrt(np.mean(g_m["abs_error"] ** 2))),
                    "mean_rel_error_pct": float(g_m["rel_error_pct"].mean()),
                    "alpha_lambda_acc_20pct": float(g_m["in_alpha_lambda_20pct"].mean()),
                    "picp_90": float(g_m["in_ci_90"].mean()),
                }
            )

    eval_df = pd.DataFrame(agg_rows)
    warning_df = pd.DataFrame(warning_rows)
    return eval_df, detail_df, {"warnings": warning_df, "fan_plot": fan_store}


def plot_hi_trajectories(
    df: pd.DataFrame,
    warning_df: pd.DataFrame,
    hi_method_name: str,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), dpi=160)
    colors = {
        "Device_2": "#1f77b4",
        "Device_3": "#ff7f0e",
        "Device_4": "#2ca02c",
        "Device_5": "#d62728",
        "IGBT_A17": "#9467bd",
    }
    warn_map = warning_df.set_index("device_id").to_dict(orient="index")

    # Left panel: Homogeneous Device 2-5
    homo_warn = warning_df[warning_df["cohort"] == "LODO_Device2to5"]
    d_fail_homo = float(homo_warn["d_fail_used"].median())
    ew_homo = float(homo_warn["ew_threshold"].median())

    for dev in ["Device_2", "Device_3", "Device_4", "Device_5"]:
        sub = df[df["device_id"] == dev].sort_values("cycle")
        c = colors[dev]
        w_info = warn_map[dev]
        ac = w_info["alert_cycle"]
        axes[0].plot(
            sub["cycle"],
            sub["HI_primary"],
            color=c,
            lw=1.9,
            label=f"{dev} (N={len(sub)}, lead={w_info['lead_time_cycles']}c)",
        )
        if ac > 0:
            hi_at_ac = float(sub.loc[sub["cycle"] == ac, "HI_primary"].iloc[0])
            axes[0].scatter([ac], [hi_at_ac], color=c, edgecolor="black", s=55, zorder=5)

    axes[0].axhline(d_fail_homo, color="#c44e52", ls="--", lw=1.5, label=f"LODO D_fail ≈ {d_fail_homo:.2f}")
    axes[0].axhline(ew_homo, color="#e69f00", ls=":", lw=1.5, label=f"Early Warning ≈ {ew_homo:.2f}")
    axes[0].set_xlabel("Aging Cycle")
    axes[0].set_ylabel(f"Causal HI ({hi_method_name})")
    axes[0].set_title("Homogeneous Stepped-Vps Cohort (Device 2-5)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7.6, loc="upper left")

    # Right panel: IGBT_A17 constant-Vps benchmark (full curve + post-warmup steady thresholds)
    a17_sub = df[df["device_id"] == "IGBT_A17"].sort_values("cycle")
    w_a17 = warn_map["IGBT_A17"]
    t_warm = 60
    hi_warm_base = float(a17_sub["HI_primary"].iloc[t_warm - 1])
    axes[1].plot(
        a17_sub["cycle"],
        a17_sub["HI_primary"],
        color=colors["IGBT_A17"],
        lw=2.0,
        label=f"IGBT_A17 (N={len(a17_sub)}, steady lead={w_a17['lead_time_cycles']}c)",
    )
    axes[1].axvline(t_warm, color="#666666", ls="-.", lw=1.2, label=f"Warmup End (c={t_warm})")
    if w_a17["alert_cycle"] > 0:
        ac_abs = t_warm + w_a17["alert_cycle"]
        if ac_abs <= len(a17_sub):
            hi_ac = float(a17_sub["HI_primary"].iloc[ac_abs - 1])
            axes[1].scatter([ac_abs], [hi_ac], color=colors["IGBT_A17"], edgecolor="black", s=60, zorder=5)
    axes[1].axhline(hi_warm_base + w_a17["d_fail_used"], color="#c44e52", ls="--", lw=1.5, label=f"Failure Threshold D_fail = {hi_warm_base + w_a17['d_fail_used']:.2f}")
    axes[1].axhline(hi_warm_base + w_a17["ew_threshold"], color="#e69f00", ls=":", lw=1.5, label=f"Early Warning = {hi_warm_base + w_a17['ew_threshold']:.2f}")
    axes[1].set_xlabel("Aging Cycle")
    axes[1].set_ylabel("Relative Vce_peak Drop HI")
    axes[1].set_title("Constant-Vps IGBT Benchmark (IGBT_A17, 418 Cycles)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7.8, loc="upper left")

    plt.suptitle("Task 5: NASA Power Device Full-Lifecycle Health Indicators & Early Warning", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def plot_rul_prediction_fan(
    fan_store: dict[str, Any],
    best_method_key: str,
    out_png: Path,
) -> None:
    devs = list(fan_store.keys())
    fig, axes = plt.subplots(1, len(devs), figsize=(6.8 * len(devs), 4.9), dpi=160)
    if len(devs) == 1:
        axes = [axes]

    for ax, dev in zip(axes, devs):
        rec = fan_store[dev]["records"]
        t = rec["cycle_tk"].to_numpy()
        y_true = rec["true_rul"].to_numpy()

        ax.fill_between(t, 0.8 * y_true, 1.2 * y_true, color="#d3d3d3", alpha=0.55, label="α-λ Cone (±20%)")
        ax.plot(t, y_true, color="#111111", lw=2.2, label="True RUL")

        lo_col = "wiener_nl_lo" if "Nonlinear" in best_method_key else "wiener_lin_lo"
        hi_col = "wiener_nl_hi" if "Nonlinear" in best_method_key else "wiener_lin_hi"
        ax.fill_between(t, rec[lo_col], rec[hi_col], color="#1f77b4", alpha=0.18, label="Wiener 90% CI")

        ax.plot(t, rec["wiener_lin"], "o-", color="#1f77b4", lw=1.6, ms=4, label="Wiener (Linear Bayesian)")
        ax.plot(t, rec["wiener_nl"], "s-", color="#2ca02c", lw=1.6, ms=4, label="Wiener (Nonlinear Power-Law)")
        ax.plot(t, rec["gpr"], "^--", color="#9467bd", lw=1.4, ms=4, label="GPR (Online)")
        ax.plot(t, rec["linear_base"], "x:", color="#d62728", lw=1.4, ms=4, label="Rolling Linear Baseline")

        ac = fan_store[dev]["alert_cycle"]
        if ac is not None and ac > 0:
            ax.axvline(ac, color="#e69f00", ls=":", lw=1.5, label=f"Early Warning (c={ac})")

        ax.set_xlabel("Current Operating Cycle t_k")
        ax.set_ylabel("Remaining Useful Life (Cycles)")
        ax.set_title(f"Online Rolling RUL — {dev} (Total={fan_store[dev]['total_cycles']}c)")
        ax.set_ylim(0, max(float(y_true.max()) * 1.55, 100.0))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.3, loc="upper right")

    plt.suptitle("Task 5: Online Rolling RUL Prediction with ±20% α-λ Cone & 90% Confidence Band", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Task 5 HI selection and LODO RUL prediction.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["seed"])
    cfg_t5 = cfg["task5"]
    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    traj_csv = results_dir / "aging_trajectories.csv"
    if not traj_csv.exists():
        raise FileNotFoundError(f"Missing {traj_csv}. Run python -m src.data.load_aging_mat first.")

    df = pd.read_csv(traj_csv)
    # Add voltage-divider normalized ON-state saturation ratio (decouples operator Vps stepping)
    df["Vce_on_norm_Vsup"] = df["Vce_on"] / np.maximum(df["V_supply_ss"].fillna(1.0), 0.5)

    # 1) PHM 3D feature ranking + Mann-Kendall
    rank_df = evaluate_phm_features(
        df,
        baseline_frac=float(cfg_t5["baseline_fraction"]),
        ewma_alpha=float(cfg_t5["ewma_alpha"]),
    )
    rank_df.to_csv(results_dir / "hi_feature_ranking.csv", index=False, encoding="utf-8-sig")

    # 2) HI construction & comparison
    df_with_hi, hi_comp_df, hi_meta = build_hi_candidates_and_compare(
        df,
        baseline_frac=float(cfg_t5["baseline_fraction"]),
        ewma_alpha=float(cfg_t5["ewma_alpha"]),
    )
    df_with_hi.to_csv(traj_csv, index=False, encoding="utf-8-sig")
    selected_hi = hi_meta["selected_hi_method"]

    # 3) Strict 4-Device LODO + IGBT_A17 Benchmark
    eval_df, detail_df, extra = run_lodo_and_a17_rul(
        df_with_hi,
        selected_hi=selected_hi,
        cfg_t5=cfg_t5,
        seed=seed,
    )
    eval_df.to_csv(results_dir / "rul_eval_compare.csv", index=False, encoding="utf-8-sig")

    lodo_overall = (
        eval_df[(eval_df["cohort"] == "LODO_Device2to5") & (eval_df["life_frac"] == "Overall")]
        .sort_values("mae_cycles")
        .reset_index(drop=True)
    )
    a17_overall = (
        eval_df[(eval_df["cohort"] == "IGBT_A17_ConstantVps") & (eval_df["life_frac"] == "Overall")]
        .sort_values("mae_cycles")
        .reset_index(drop=True)
    )
    best_rul_row = lodo_overall.iloc[0].to_dict()

    warning_df = extra["warnings"]
    plot_hi_trajectories(df_with_hi, warning_df, selected_hi, results_dir / "hi_trajectories.png")
    plot_rul_prediction_fan(extra["fan_plot"], str(best_rul_row["method"]), results_dir / "rul_prediction_fan.png")

    deg_only_rank = rank_df[rank_df["role"] == "degradation_indicator"].reset_index(drop=True)
    device_counts = {str(k): int(v) for k, v in df_with_hi["device_id"].value_counts().sort_index().items()}
    task5_payload = {
        "n_devices": int(df_with_hi["device_id"].nunique()),
        "total_cycles": int(len(df_with_hi)),
        "cycles_per_device": device_counts,
        "top5_phm_features": deg_only_rank.head(5).to_dict(orient="records"),
        "hi_comparison": hi_comp_df.to_dict(orient="records"),
        "hi_meta": hi_meta,
        "best_rul_method_overall": best_rul_row,
        "rul_lodo_overall_comparison": lodo_overall.to_dict(orient="records"),
        "rul_a17_overall_comparison": a17_overall.to_dict(orient="records"),
        "rul_by_life_frac": eval_df[eval_df["life_frac"] != "Overall"].to_dict(orient="records"),
        "early_warning_summary": warning_df.to_dict(orient="records"),
    }

    metrics_path = results_dir / "metrics.json"
    metrics_all = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    metrics_all["task5"] = task5_payload
    metrics_path.write_text(json.dumps(metrics_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Task 5A: Top-5 PHM Degradation Indicators (Control Inputs Excluded) ===", flush=True)
    print(
        deg_only_rank.head(5)[
            ["feature", "monotonicity_ewma", "trendability_abs_spearman", "prognosability", "composite_phm_score", "mk_mean_abs_z", "igbt_a17_spearman"]
        ].to_string(index=False),
        flush=True,
    )
    print("\n=== Task 5B: HI Method Comparison (Homogeneous Device 2-5) ===", flush=True)
    print(hi_comp_df.to_string(index=False), flush=True)
    print(f"Selected primary HI: {selected_hi}", flush=True)
    print("\n=== Task 5C-1: 4-Device LODO Rolling RUL (Device 2-5, 30%/50%/70%/80%) ===", flush=True)
    print(lodo_overall.to_string(index=False), flush=True)
    print("\n=== Task 5C-2: Constant-Vps Benchmark Rolling RUL (IGBT_A17, 418 cycles) ===", flush=True)
    print(a17_overall.to_string(index=False), flush=True)
    print("\n=== Task 5D: Early Warning Lead Time ===", flush=True)
    print(
        warning_df[["cohort", "device_id", "total_cycles", "alert_cycle", "lead_time_cycles", "lead_time_life_pct", "nonlinear_power_b"]].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
