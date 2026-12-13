"""Extract >=12 physical electrical features per power device from 3 V-I curves."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.data.load_igbt import DeviceRecord


def _curve_noise_residual(y: np.ndarray, window: int = 11, polyorder: int = 2) -> float:
    """Residual std relative to Savitzky-Golay smoothed curve (reflects measurement noise/degradation)."""
    w = min(window, len(y) if len(y) % 2 == 1 else len(y) - 1)
    if w <= polyorder:
        return 0.0
    y_smooth = savgol_filter(y, window_length=w, polyorder=polyorder)
    return float(np.std(y - y_smooth))


def _interp_vth(turn_on: pd.DataFrame, target_i: float = 2.5e-4) -> tuple[float, float]:
    """Interpolate V_GE(th) at I_D = 250 uA and estimate local transconductance slope dI/dV."""
    df = turn_on.sort_values("V").reset_index(drop=True)
    v = df["V"].to_numpy(dtype=float)
    i = df["I"].to_numpy(dtype=float)

    # Find first upward crossing of target_i
    cross_idx = np.where(i >= target_i)[0]
    if len(cross_idx) > 0 and cross_idx[0] > 0:
        k = int(cross_idx[0])
        v0, v1 = v[k - 1], v[k]
        i0, i1 = i[k - 1], i[k]
        if abs(i1 - i0) > 1e-15:
            vth = v0 + (target_i - i0) * (v1 - v0) / (i1 - i0)
        else:
            vth = float(v1)
    elif len(cross_idx) > 0:
        vth = float(v[0])
    else:
        # Fallback if curve never hits target_i
        order = np.argsort(i)
        vth = float(np.interp(target_i, i[order], v[order]))

    # Local slope dI/dV in window around Vth (nearest points within +/- 0.15 V, min 7 pts)
    mask = np.abs(v - vth) <= 0.15
    if mask.sum() < 7:
        nearest = np.argsort(np.abs(v - vth))[:7]
        v_loc, i_loc = v[nearest], i[nearest]
    else:
        v_loc, i_loc = v[mask], i[mask]
    slope = float(np.polyfit(v_loc, i_loc, 1)[0]) if np.ptp(v_loc) > 1e-9 else 0.0
    return float(vth), slope


def _breakdown_features(breakdown: pd.DataFrame) -> tuple[float, float, int]:
    """Extract breakdown voltage V_BR, breakdown zone slope dI/dV, and compliance-trip flag."""
    df = breakdown.sort_values("V").reset_index(drop=True)
    v = df["V"].to_numpy(dtype=float)
    i = df["I"].to_numpy(dtype=float)

    # Detect sharp order-of-magnitude jump into breakdown (> 1e-5 A after initial transient)
    # Skip first 3 points to ignore initial SMU capacitive charging spike
    jump_idx = np.where(i[3:] > 1e-5)[0]
    if len(jump_idx) > 0:
        idx = int(jump_idx[0] + 3)
        v_br = float(v[idx])
        lo = max(0, idx - 3)
        hi = min(len(v), idx + 4)
        dv = np.ptp(v[lo:hi])
        v_br_slope = float(np.polyfit(v[lo:hi], i[lo:hi], 1)[0]) if dv > 1e-9 else 0.0
        tripped = 1
    else:
        # IGBT sweeps up to ~650V without hitting SMU compliance trip
        v_br = float(v[-1])
        tail = slice(max(0, len(v) - 20), len(v))
        v_br_slope = float(np.polyfit(v[tail], i[tail], 1)[0]) if np.ptp(v[tail]) > 1e-9 else 0.0
        tripped = 0
    return v_br, v_br_slope, tripped


def _leakage_features(leakage: pd.DataFrame) -> dict[str, float]:
    """Extract leakage currents, log-slope, and off-state resistance across voltage scales."""
    df = leakage.sort_values("V").reset_index(drop=True)
    v = df["V"].to_numpy(dtype=float)
    i = df["I"].to_numpy(dtype=float)

    v_max = float(v[-1])
    i_vmax = float(np.mean(i[-5:]))
    i_100v = float(np.interp(100.0, v, i))
    i_50v = float(np.interp(50.0, v, i))

    # Upper-band log10(|I|) vs V slope: [0.65 * V_max, V_max]
    band = v >= (0.65 * v_max)
    log_i = np.log10(np.maximum(np.abs(i[band]), 1e-12))
    leak_slope = float(np.polyfit(v[band], log_i, 1)[0]) if band.sum() >= 3 and np.ptp(v[band]) > 1e-9 else 0.0

    r_off_vmax = float(v_max / max(abs(i_vmax), 1e-12))
    r_off_100v = float(100.0 / max(abs(i_100v), 1e-12))

    return {
        "V_leak_max": v_max,
        "I_leak_vmax": i_vmax,
        "I_leak_100V": i_100v,
        "I_leak_50V": i_50v,
        "I_leak_slope": leak_slope,
        "R_off_vmax": r_off_vmax,
        "R_off_100V": r_off_100v,
    }


def extract_device_features(records: list[DeviceRecord], vth_current_a: float = 2.5e-4) -> pd.DataFrame:
    """Build 45-row device feature table with zero NaNs."""
    rows = []
    for rec in records:
        vth, vth_slope = _interp_vth(rec.turn_on, target_i=vth_current_a)
        id_max = float(rec.turn_on["I"].max())
        v_br, v_br_slope, br_tripped = _breakdown_features(rec.breakdown)
        lk = _leakage_features(rec.leakage)

        noise_to = _curve_noise_residual(rec.turn_on["I"].to_numpy(dtype=float))
        noise_lk = _curve_noise_residual(rec.leakage["I"].to_numpy(dtype=float))
        noise_bd = _curve_noise_residual(rec.breakdown["I"].to_numpy(dtype=float))

        row = {
            "device_uid": rec.device_uid,
            "device_type": rec.device_type,
            "device_model": rec.device_model,
            "part_id": rec.part_id,
            "cohort": rec.cohort,
            "is_aged": rec.is_aged,
            "V_GE_th": vth,
            "V_GE_th_slope": vth_slope,
            "I_D_max": id_max,
            "V_BR": v_br,
            "V_BR_slope": v_br_slope,
            "br_compliance_tripped": br_tripped,
            **lk,
            "curve_noise_turnon": noise_to,
            "curve_noise_leakage": noise_lk,
            "curve_noise_breakdown": noise_bd,
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.isna().any().any():
        nan_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Unexpected NaNs in extracted device features: {nan_cols}")
    return df
