"""Loader and physics-normalized feature engineering for the NPC Inverter dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.load_ai4i import resolve_project_path

RAW_NPC_FEATURES = [
    "Load_pct",
    "MeanSpeed_rpm",
    "SpeedRipple",
    "MeanTorque",
    "TorqueRipple",
    "RMS_Current",
    "THD",
    "Kurtosis",
    "Skewness",
    "CrestFactor",
]

PHYSICS_NORM_FEATURES = RAW_NPC_FEATURES + [
    "TorqueRipple_ratio",
    "SpeedRipple_ratio",
    "Current_per_Load",
    "MechPower_proxy",
    "Harmonic_Current",
    "THD_per_Load",
]


def add_physics_normalized_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create load-invariant dimensionless and electrical interaction features."""
    out = df.copy()
    eps = 1e-6
    out["TorqueRipple_ratio"] = out["TorqueRipple"] / (np.abs(out["MeanTorque"]) + eps)
    out["SpeedRipple_ratio"] = out["SpeedRipple"] / (np.abs(out["MeanSpeed_rpm"]) + eps)
    out["Current_per_Load"] = out["RMS_Current"] / (np.abs(out["Load_pct"]) + eps)
    out["MechPower_proxy"] = out["MeanSpeed_rpm"] * out["MeanTorque"]
    out["Harmonic_Current"] = out["THD"] * out["RMS_Current"] / 100.0
    out["THD_per_Load"] = out["THD"] / (np.abs(out["Load_pct"]) + eps)
    return out


def load_and_audit_npc(
    csv_path: str | Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Load final_dataset.csv, drop exact duplicate records, and return engineered DataFrame."""
    path = resolve_project_path(csv_path, project_root)
    raw_df = pd.read_csv(path)
    raw_rows = int(len(raw_df))
    dup_count = int(raw_df.duplicated().sum())
    dup_fault_types = raw_df[raw_df.duplicated()]["FaultType"].value_counts().to_dict()

    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    feat_df = add_physics_normalized_features(clean_df)

    audit = {
        "raw_rows": raw_rows,
        "raw_cols": int(raw_df.shape[1]),
        "duplicate_rows_removed": dup_count,
        "duplicate_fault_types": {int(k): int(v) for k, v in dup_fault_types.items()},
        "clean_rows": int(len(clean_df)),
        "missing_values": int(clean_df.isna().sum().sum()),
        "load_levels": [int(x) for x in sorted(clean_df["Load_pct"].unique())],
        "fault_type_counts": {int(k): int(v) for k, v in clean_df["FaultType"].value_counts().sort_index().items()},
        "severity_counts": {int(k): int(v) for k, v in clean_df["Severity"].value_counts().sort_index().items()},
    }
    return {
        "df": feat_df,
        "audit": audit,
    }
