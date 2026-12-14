"""High-frequency switching transient physical feature extraction for NASA IGBT/MOSFET aging."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d


def extract_transient_cycle_features(
    v_gate_sig: np.ndarray,
    v_ge: np.ndarray,
    v_ce: np.ndarray,
    i_c: np.ndarray,
    dt: float,
) -> dict[str, float]:
    """Extract electro-thermal switching degradation features from one 125k-point transient cycle."""
    vge = np.asarray(v_ge, dtype=np.float64)
    vce = np.asarray(v_ce, dtype=np.float64)
    ic = np.asarray(i_c, dtype=np.float64)
    vg = np.asarray(v_gate_sig, dtype=np.float64)
    dt_val = float(dt) if (dt is not None and np.isfinite(dt) and dt > 0) else 8e-9

    # Replace any isolated NaNs safely
    valid = np.isfinite(vge) & np.isfinite(vce) & np.isfinite(ic)
    if valid.sum() < 100:
        return {k: float("nan") for k in [
            "Vce_peak", "Vce_p999", "Vce_on", "Vce_off", "Vce_overshoot",
            "Ic_on", "Ic_peak", "R_on", "dVce_dt_max", "ringing_energy",
            "Vge_on", "gate_sig_amp", "duty_cycle", "P_on_proxy",
        ]}

    vge = vge[valid]
    vce = vce[valid]
    ic = ic[valid]
    vg = vg[valid] if len(vg) == len(valid) else vg[np.isfinite(vg)]

    # Identify ON vs OFF state using robust midpoint of V_GE (5th & 95th percentiles)
    vge_lo = float(np.percentile(vge, 5))
    vge_hi = float(np.percentile(vge, 95))
    vge_span = vge_hi - vge_lo
    if vge_span > 1.0:
        vge_mid = 0.5 * (vge_lo + vge_hi)
        on_mask = vge > vge_mid
        off_mask = ~on_mask
    else:
        # Fallback if gate didn't switch cleanly (e.g., severe latchup / dead device)
        on_mask = np.ones(len(vge), dtype=bool)
        off_mask = np.zeros(len(vge), dtype=bool)

    duty_cycle = float(on_mask.mean())

    # Trim switching edges from ON plateau (inner 60% of ON samples by sorting / erosion)
    # Fast binary erosion via moving average avoids turn-on/turn-off spikes when measuring plateau
    if on_mask.sum() > 200:
        on_smooth = uniform_filter1d(on_mask.astype(np.float64), size=101, mode="nearest")
        on_core = on_smooth > 0.99
        if on_core.sum() < 50:
            on_core = on_mask
    else:
        on_core = on_mask

    if off_mask.sum() > 200:
        off_smooth = uniform_filter1d(off_mask.astype(np.float64), size=101, mode="nearest")
        off_core = off_smooth > 0.99
        if off_core.sum() < 50:
            off_core = off_mask
    else:
        off_core = off_mask

    vce_peak = float(np.max(vce))
    vce_p999 = float(np.percentile(vce, 99.9))
    vce_on = float(np.median(vce[on_core])) if on_core.any() else float(np.median(vce))
    vce_off = float(np.median(vce[off_core])) if off_core.any() else float(np.percentile(vce, 95))
    vce_overshoot = float(max(0.0, vce_peak - vce_off))

    ic_on = float(np.median(ic[on_core])) if on_core.any() else float(np.median(ic))
    ic_peak = float(np.percentile(ic, 99.5))
    # Equivalent ON-state resistance proxy R_on = V_CE_on / max(|I_C_on|, 0.05A)
    r_on = float(vce_on / max(abs(ic_on), 0.05))
    p_on_proxy = float(vce_on * max(ic_on, 0.0))

    vge_on = float(np.median(vge[on_core])) if on_core.any() else float(np.percentile(vge, 90))
    gate_sig_amp = float(np.percentile(vg, 95) - np.percentile(vg, 5)) if len(vg) > 10 else float("nan")

    # Turn-off slew rate dV_CE/dt (smoothed over 5 samples to suppress 1-sample ADC quantization jitter)
    vce_s5 = uniform_filter1d(vce, size=5, mode="nearest")
    dv_dt = np.diff(vce_s5) / dt_val
    # Use 99.95th percentile of positive slew rate (V/us) for robust turn-off edge speed
    dvce_dt_max_v_per_us = float(np.percentile(np.maximum(dv_dt, 0.0), 99.95) * 1e-6)

    # High-frequency turn-off ringing residual energy (difference from 51-pt moving average)
    vce_base = uniform_filter1d(vce, size=51, mode="nearest")
    ring_resid = vce - vce_base
    ringing_energy = float(np.sqrt(np.mean(ring_resid ** 2)))

    return {
        "Vce_peak": vce_peak,
        "Vce_p999": vce_p999,
        "Vce_on": vce_on,
        "Vce_off": vce_off,
        "Vce_overshoot": vce_overshoot,
        "Ic_on": ic_on,
        "Ic_peak": ic_peak,
        "R_on": r_on,
        "dVce_dt_max": dvce_dt_max_v_per_us,
        "ringing_energy": ringing_energy,
        "Vge_on": vge_on,
        "gate_sig_amp": gate_sig_amp,
        "duty_cycle": duty_cycle,
        "P_on_proxy": p_on_proxy,
    }
