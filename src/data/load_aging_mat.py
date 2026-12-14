"""Streaming MAT-v5 loader for NASA IGBT/MOSFET full-lifecycle aging trajectories.

Streams compressed MATLAB v5 files to a temporary uncompressed stream on disk and parses one
transient cycle at a time, skipping large FFT arrays (`frequencyDomain`), so peak RAM stays
under ~30 MB even for the 87.7 MB (1.37 GB uncompressed) `IGBT-A17` file.
"""

from __future__ import annotations

import argparse
import gc
import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
import yaml

from src.data.load_ai4i import resolve_project_path
from src.features.aging_features import extract_transient_cycle_features

# MAT-v5 numeric element data types -> numpy dtypes
_MI_TO_NP = {
    1: np.int8,
    2: np.uint8,
    3: np.int16,
    4: np.uint16,
    5: np.int32,
    6: np.uint32,
    7: np.float32,
    9: np.float64,
    12: np.int64,
    13: np.uint64,
}


def _read_tag(f: BinaryIO) -> tuple[int, int, bool]:
    raw = f.read(8)
    if len(raw) < 8:
        raise EOFError("Unexpected EOF reading MAT-v5 element tag.")
    t, n = struct.unpack("<II", raw)
    small_n = (t >> 16) & 0xFFFF
    if small_n != 0:
        f.seek(-4, os.SEEK_CUR)
        return (t & 0xFFFF), small_n, True
    return t, n, False


def _pad_len(n: int, is_small: bool) -> int:
    return ((4 - n) % 4) if is_small else ((8 - (n % 8)) % 8)


def _skip_element(f: BinaryIO) -> None:
    _, n, is_small = _read_tag(f)
    f.seek(n + _pad_len(n, is_small), os.SEEK_CUR)


def _read_raw_bytes(f: BinaryIO) -> tuple[int, bytes]:
    dtype, n, is_small = _read_tag(f)
    data = f.read(n)
    pad = _pad_len(n, is_small)
    if pad:
        f.seek(pad, os.SEEK_CUR)
    return dtype, data


def _read_matrix_header(f: BinaryIO) -> tuple[int, int, tuple[int, ...], str, int]:
    """Read miMATRIX tag, flags, dims, name; return (end_pos, mx_class, dims, name, body_start)."""
    dtype, n, is_small = _read_tag(f)
    if dtype != 14:
        raise ValueError(f"Expected miMATRIX (14), got dtype={dtype}")
    start_pos = f.tell()
    end_pos = start_pos + n + _pad_len(n, is_small)

    # 1) Array flags (8 bytes)
    _, flags_bytes = _read_raw_bytes(f)
    mx_class = flags_bytes[0]
    # 2) Dimensions
    _, dims_bytes = _read_raw_bytes(f)
    dims = struct.unpack(f"<{len(dims_bytes)//4}i", dims_bytes)
    # 3) Array name
    _, name_bytes = _read_raw_bytes(f)
    name = name_bytes.decode("ascii", errors="ignore")
    return end_pos, mx_class, dims, name, f.tell()


def _read_struct_header(f: BinaryIO) -> tuple[int, int, list[str]]:
    """Read a MATLAB struct matrix header and return (end_pos, n_elements, field_names)."""
    end_pos, mx_class, dims, _, _ = _read_matrix_header(f)
    if mx_class != 2:
        raise ValueError(f"Expected mxSTRUCT_CLASS (2), got class={mx_class}")
    n_elem = int(np.prod(dims))
    _, flen_bytes = _read_raw_bytes(f)
    flen = struct.unpack("<i", flen_bytes)[0]
    _, fnames_bytes = _read_raw_bytes(f)
    fnames = [
        fnames_bytes[i : i + flen].split(b"\x00", 1)[0].decode("ascii", errors="ignore")
        for i in range(0, len(fnames_bytes), flen)
    ]
    return end_pos, n_elem, fnames


def _read_numeric_or_char_matrix(f: BinaryIO) -> Any:
    """Read a numeric scalar/1D array or MATLAB char string from current miMATRIX position."""
    end_pos, mx_class, dims, _, _ = _read_matrix_header(f)
    n_elem = int(np.prod(dims))
    if n_elem == 0:
        f.seek(end_pos)
        return np.array([], dtype=np.float64)

    if mx_class == 4:  # mxCHAR_CLASS
        dtype, raw = _read_raw_bytes(f)
        f.seek(end_pos)
        if dtype in (4, 17):
            return raw.decode("utf-16-le", errors="ignore")
        return raw.decode("latin1", errors="ignore")

    dtype, raw = _read_raw_bytes(f)
    f.seek(end_pos)
    np_dt = _MI_TO_NP.get(dtype, np.float64)
    arr = np.frombuffer(raw, dtype=np_dt).astype(np.float64, copy=False)
    if arr.size == 1:
        return float(arr[0])
    return arr


def _decompress_mat_to_temp(mat_path: Path, tmp_dir: Path) -> Path:
    """Decompress first miCOMPRESSED block of a MAT-v5 file into a temp file on D: drive."""
    fd, tmp_name = tempfile.mkstemp(prefix="matstream_", suffix=".bin", dir=str(tmp_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)

    with open(mat_path, "rb") as fin, open(tmp_path, "wb") as fout:
        fin.seek(128)  # skip 128-byte MAT-v5 header
        t, n = struct.unpack("<II", fin.read(8))
        if t == 15:  # miCOMPRESSED
            decomp = zlib.decompressobj()
            remaining = n
            chunk_size = 256 * 1024
            max_out = 2 * 1024 * 1024
            while remaining > 0:
                chunk = fin.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                data_in = chunk
                while data_in:
                    out = decomp.decompress(data_in, max_out)
                    if out:
                        fout.write(out)
                    data_in = decomp.unconsumed_tail
            while True:
                tail = decomp.flush(max_out)
                if not tail:
                    break
                fout.write(tail)
        elif t == 14:  # already uncompressed miMATRIX
            fout.write(struct.pack("<II", t, n))
            remaining = n
            chunk_size = 4 * 1024 * 1024
            while remaining > 0:
                chunk = fin.read(min(chunk_size, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                fout.write(chunk)
        else:
            raise ValueError(f"Unsupported top-level MAT element type {t} in {mat_path}")
    return tmp_path


def parse_aging_mat_streaming(mat_path: Path, tmp_dir: Path) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Stream-parse one NASA aging .mat file into transient cycle feature dicts + steadyState DataFrame."""
    tmp_path = _decompress_mat_to_temp(mat_path, tmp_dir)
    transient_rows: list[dict[str, Any]] = []
    ss_rows: list[dict[str, float]] = []

    try:
        with open(tmp_path, "rb") as f:
            _, n_meas, top_fields = _read_struct_header(f)
            if n_meas != 1:
                raise ValueError(f"Expected scalar measurement struct, got {n_meas}")

            for field in top_fields:
                if field == "transient":
                    tr_end, n_tr, tr_fields = _read_struct_header(f)
                    for k in range(n_tr):
                        date_str = ""
                        epoch = float("nan")
                        td_feats: dict[str, float] = {}
                        for tf in tr_fields:
                            if tf == "date":
                                date_str = str(_read_numeric_or_char_matrix(f))
                            elif tf in ("timeEpoch", "timeSinceEpoch"):
                                val = _read_numeric_or_char_matrix(f)
                                epoch = float(val) if np.ndim(val) == 0 else float(val[0])
                            elif tf == "timeDomain":
                                td_end, n_td, td_fields = _read_struct_header(f)
                                td_map: dict[str, Any] = {}
                                for _ in range(n_td):
                                    for tdf in td_fields:
                                        if tdf in (
                                            "dt",
                                            "gateSignalVoltage",
                                            "gateEmitterVoltage",
                                            "collectorEmitterVoltage",
                                            "collectorEmitterCurrentSignal",
                                        ):
                                            td_map[tdf] = _read_numeric_or_char_matrix(f)
                                        else:
                                            _skip_element(f)
                                f.seek(td_end)
                                td_feats = extract_transient_cycle_features(
                                    v_gate_sig=td_map.get("gateSignalVoltage", np.array([])),
                                    v_ge=td_map.get("gateEmitterVoltage", np.array([])),
                                    v_ce=td_map.get("collectorEmitterVoltage", np.array([])),
                                    i_c=td_map.get("collectorEmitterCurrentSignal", np.array([])),
                                    dt=td_map.get("dt", 8e-9),
                                )
                                td_map.clear()
                            else:
                                # Skip frequencyDomain immediately (saves >50% RAM & time)
                                _skip_element(f)

                        transient_rows.append(
                            {
                                "source_file": mat_path.name,
                                "local_cycle_idx": k,
                                "date": date_str,
                                "timeEpoch": epoch,
                                **td_feats,
                            }
                        )
                    f.seek(tr_end)

                elif field == "steadyState":
                    ss_end, n_ss, ss_fields = _read_struct_header(f)
                    for _ in range(n_ss):
                        ep = float("nan")
                        rec: dict[str, float] = {}
                        for sf in ss_fields:
                            if sf in ("timeEpoch", "timeSinceEpoch"):
                                val = _read_numeric_or_char_matrix(f)
                                ep = float(val) if np.ndim(val) == 0 else float(val[0])
                            elif sf == "timeDomain":
                                td_end, n_td, td_fields = _read_struct_header(f)
                                for _ in range(n_td):
                                    for tdf in td_fields:
                                        if tdf in (
                                            "supplyVoltage",
                                            "collectorEmitterCurrent",
                                            "heatSinkTemperature",
                                            "heatSinkTempurature",
                                            "packageTemperature",
                                            "packageTempurature",
                                            "internalTemperature",
                                            "ambientTemperature",
                                        ):
                                            v = _read_numeric_or_char_matrix(f)
                                            canonical = (
                                                "heatSinkTemperature"
                                                if tdf == "heatSinkTempurature"
                                                else ("packageTemperature" if tdf == "packageTempurature" else tdf)
                                            )
                                            rec[canonical] = (
                                                float(v) if (np.ndim(v) == 0 and np.isfinite(v)) else float("nan")
                                            )
                                        else:
                                            _skip_element(f)
                                f.seek(td_end)
                            else:
                                _skip_element(f)
                        if np.isfinite(ep) and ep > 1e8:
                            rec["timeEpoch"] = ep
                            ss_rows.append(rec)
                    f.seek(ss_end)
                else:
                    _skip_element(f)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    ss_df = pd.DataFrame(ss_rows)
    return transient_rows, ss_df


def _clean_temperature(series: pd.Series) -> pd.Series:
    """Filter physically impossible / disconnected thermocouple readings (outside [0, 400] C)."""
    return series.where((series > 0.0) & (series < 400.0), np.nan)


def _align_steady_state(tr_df: pd.DataFrame, ss_df: pd.DataFrame) -> pd.DataFrame:
    """Align each transient cycle to valid steadyState measurements around its timeEpoch."""
    out = tr_df.copy()
    if ss_df.empty:
        for col in ["T_pkg", "T_hs", "delta_T", "V_supply_ss", "I_ce_ss"]:
            out[col] = np.nan
        return out

    ss = ss_df.sort_values("timeEpoch").reset_index(drop=True)
    for tcol in ["packageTemperature", "heatSinkTemperature", "ambientTemperature"]:
        if tcol in ss.columns:
            ss[tcol] = _clean_temperature(ss[tcol])

    ss_epochs = ss["timeEpoch"].to_numpy(dtype=np.float64)
    tr_epochs = out["timeEpoch"].to_numpy(dtype=np.float64)

    t_pkg_list, t_hs_list, dt_list, vsup_list, ice_list = [], [], [], [], []
    for idx, ep in enumerate(tr_epochs):
        # Match steady-state samples in [prev_epoch, ep + 2s] or within +/- 10s
        t_lo = tr_epochs[idx - 1] if (idx > 0 and (ep - tr_epochs[idx - 1]) < 120.0) else (ep - 10.0)
        t_hi = ep + 2.0
        i0 = int(np.searchsorted(ss_epochs, t_lo, side="left"))
        i1 = int(np.searchsorted(ss_epochs, t_hi, side="right"))
        if i1 <= i0:
            # Fallback to nearest 5 samples
            nearest = int(np.clip(np.searchsorted(ss_epochs, ep), 0, len(ss_epochs) - 1))
            i0 = max(0, nearest - 2)
            i1 = min(len(ss_epochs), nearest + 3)

        sub = ss.iloc[i0:i1]
        tp = float(sub["packageTemperature"].mean()) if "packageTemperature" in sub else float("nan")
        th = float(sub["heatSinkTemperature"].mean()) if "heatSinkTemperature" in sub else float("nan")
        # If heatSinkTemperature thermocouple was disconnected (all NaN), fallback to ambient or 25 C baseline
        if not np.isfinite(th):
            if "ambientTemperature" in sub and sub["ambientTemperature"].notna().any():
                th = float(sub["ambientTemperature"].mean())
            else:
                th = 25.0
        t_pkg_list.append(tp)
        t_hs_list.append(th)
        dt_list.append(tp - th if np.isfinite(tp) and np.isfinite(th) else float("nan"))
        vsup_list.append(float(sub["supplyVoltage"].mean()) if "supplyVoltage" in sub else float("nan"))
        ice_list.append(float(sub["collectorEmitterCurrent"].mean()) if "collectorEmitterCurrent" in sub else float("nan"))

    out["T_pkg"] = t_pkg_list
    out["T_hs"] = t_hs_list
    out["delta_T"] = dt_list
    out["V_supply_ss"] = vsup_list
    out["I_ce_ss"] = ice_list
    # Forward/backward fill any isolated single-cycle NaN within a device
    for col in ["T_pkg", "T_hs", "delta_T", "V_supply_ss", "I_ce_ss"]:
        out[col] = out[col].ffill().bfill()
    return out


def build_all_aging_trajectories(
    nasa_root: str | Path,
    results_dir: Path,
    project_root: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract and stitch all 5 full-lifecycle square-wave aging devices into aging_trajectories.csv."""
    root = resolve_project_path(nasa_root, project_root)
    sq_dir = root / "Thermal Overstress Aging with Square Signal at gate and SMU data" / "Aging Data"
    a17_path = root / "Thermal Overstress Aging with Square Signal at gate" / "april22nd-23rdIgbtIRCG40BC30kd-A17.mat"
    dc_path = root / "Thermal Overstress Aging with DC at gate" / "20080429T135531.mat"

    device_files: dict[str, list[Path]] = {
        "Device_2": [sq_dir / "Device 2" / "Device2  1.mat", sq_dir / "Device 2" / "Device2b  1.mat"],
        "Device_3": [sq_dir / "Device 3" / "Device3  1.mat", sq_dir / "Device 3" / "Device3b  1.mat"],
        "Device_4": [sq_dir / "Device 4" / "Device4  1.mat", sq_dir / "Device 4" / "Device4b  1.mat"],
        "Device_5": [sq_dir / "Device 5" / "Device5  1.mat"],
        "IGBT_A17": [a17_path],
    }
    check_files = [
        sq_dir / "Device 2" / "Device2check  1.mat",
        sq_dir / "Device 3" / "Device3check  1.mat",
        sq_dir / "Device 5" / "Device5check  1.mat",
    ]

    tmp_dir = results_dir / "_tmp_mat"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_dfs: list[pd.DataFrame] = []
    device_stats: dict[str, Any] = {}
    total_ss_points = 0

    try:
        for dev_id, files in device_files.items():
            tr_all: list[dict[str, Any]] = []
            ss_parts: list[pd.DataFrame] = []
            for fp in files:
                if not fp.exists():
                    raise FileNotFoundError(f"Missing aging .mat file: {fp}")
                print(f"  Streaming {dev_id}: {fp.name} ({fp.stat().st_size / 1e6:.1f} MB)...", flush=True)
                tr_rows, ss_df = parse_aging_mat_streaming(fp, tmp_dir=tmp_dir)
                tr_all.extend(tr_rows)
                if not ss_df.empty:
                    ss_parts.append(ss_df)

            tr_df = pd.DataFrame(tr_all)
            tr_df = tr_df.sort_values("timeEpoch", kind="mergesort").reset_index(drop=True)
            ss_cat = pd.concat(ss_parts, ignore_index=True) if ss_parts else pd.DataFrame()
            total_ss_points += len(ss_cat)

            aligned = _align_steady_state(tr_df, ss_cat)
            n_cycles = len(aligned)
            aligned.insert(0, "device_id", dev_id)
            aligned.insert(1, "cycle", np.arange(1, n_cycles + 1, dtype=int))
            aligned.insert(2, "life_frac", aligned["cycle"] / float(n_cycles))
            aligned.insert(3, "true_rul", n_cycles - aligned["cycle"])
            aligned["elapsed_sec"] = aligned["timeEpoch"] - aligned["timeEpoch"].iloc[0]

            all_dfs.append(aligned)
            device_stats[dev_id] = {
                "n_cycles": int(n_cycles),
                "n_steady_state_valid": int(len(ss_cat)),
                "source_files": [p.name for p in files],
                "elapsed_minutes": float(aligned["elapsed_sec"].iloc[-1] / 60.0),
                "T_pkg_min": float(aligned["T_pkg"].min()),
                "T_pkg_max": float(aligned["T_pkg"].max()),
                "Vce_peak_start": float(aligned["Vce_peak"].iloc[: max(1, n_cycles // 10)].mean()),
                "Vce_peak_end": float(aligned["Vce_peak"].iloc[-max(1, n_cycles // 10) :].mean()),
            }
            print(
                f"    -> {dev_id}: {n_cycles} cycles, {len(ss_cat)} valid steadyState pts, "
                f"Vce_peak {device_stats[dev_id]['Vce_peak_start']:.3f} -> {device_stats[dev_id]['Vce_peak_end']:.3f} V",
                flush=True,
            )
            del tr_all, ss_parts, tr_df, ss_cat
            gc.collect()
    finally:
        if tmp_dir.exists():
            for leftover in tmp_dir.glob("*"):
                leftover.unlink(missing_ok=True)
            tmp_dir.rmdir()

    full_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = results_dir / "aging_trajectories.csv"
    full_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    audit = {
        "n_devices": len(device_files),
        "total_transient_cycles": int(len(full_df)),
        "total_valid_steady_state_points": int(total_ss_points),
        "isolated_check_files": [p.name for p in check_files if p.exists()],
        "isolated_dc_reference": dc_path.name if dc_path.exists() else None,
        "devices": device_stats,
    }
    return full_df, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract NASA IGBT full-lifecycle aging trajectories.")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[2]
    with open(resolve_project_path(args.config, project_root), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    results_dir = resolve_project_path(cfg["paths"]["results_dir"], project_root)
    results_dir.mkdir(parents=True, exist_ok=True)
    _, audit = build_all_aging_trajectories(cfg["paths"]["nasa_igbt_root"], results_dir, project_root)
    print(f"\nDone! Saved aging_trajectories.csv ({audit['total_transient_cycles']} rows across {audit['n_devices']} devices).")


if __name__ == "__main__":
    main()
