"""Load, audit, clean, merge fault labels, and inject MCAR missingness for AI4I 2020."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
NUMERIC_FEATURE_COLS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
FAULT_MODES_DEFAULT = ["HDF", "OSF", "PWF", "TWF", "RNF"]


def resolve_project_path(rel_path: str | Path, root: Path | None = None) -> Path:
    base = root if root is not None else Path(__file__).resolve().parents[2]
    p = Path(rel_path)
    return p if p.is_absolute() else (base / p)


def audit_ai4i(df: pd.DataFrame, priority: list[str] | None = None) -> dict[str, Any]:
    """Run data-quality and physical consistency checks on raw AI4I 2020."""
    modes = priority or FAULT_MODES_DEFAULT
    mode_sum = df[modes].sum(axis=1)
    multi_df = df[mode_sum > 1]
    combo_counts = {
        "+".join([m for m, v in zip(modes, idx) if v == 1]): int(cnt)
        for idx, cnt in multi_df[modes].value_counts().items()
    }

    checks = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "n_duplicates": int(df.duplicated().sum()),
        "n_missing_raw": int(df.isna().sum().sum()),
        "type_counts": {str(k): int(v) for k, v in df["Type"].value_counts().items()},
        "machine_failure_pos": int((df["Machine failure"] == 1).sum()),
        "machine_failure_rate": float((df["Machine failure"] == 1).mean()),
        "mode_counts": {m: int(df[m].sum()) for m in modes},
        "n_multilabel_conflicts": int((mode_sum > 1).sum()),
        "multilabel_combos": combo_counts,
        "n_mf1_no_mode": int(((df["Machine failure"] == 1) & (mode_sum == 0)).sum()),
        "n_mf0_with_rnf1": int(((df["Machine failure"] == 0) & (df["RNF"] == 1)).sum()),
        "physical_sanity": {
            "non_positive_rpm": int((df["Rotational speed [rpm]"] <= 0).sum()),
            "non_positive_torque": int((df["Torque [Nm]"] <= 0).sum()),
            "negative_tool_wear": int((df["Tool wear [min]"] < 0).sum()),
            "non_positive_air_temp_k": int((df["Air temperature [K]"] <= 0).sum()),
            "non_positive_process_temp_k": int((df["Process temperature [K]"] <= 0).sum()),
            "process_temp_le_air_temp": int(
                (df["Process temperature [K]"] <= df["Air temperature [K]"]).sum()
            ),
        },
        "ranges": {
            col: {"min": float(df[col].min()), "max": float(df[col].max())}
            for col in NUMERIC_FEATURE_COLS
        },
    }
    return checks


def merge_fault_codes(df: pd.DataFrame, priority: list[str] | None = None) -> pd.Series:
    """Resolve multi-label fault bits into single fault_code (0=Normal, 1..5=priority)."""
    modes = priority or FAULT_MODES_DEFAULT
    codes = pd.Series(0, index=df.index, dtype=int)
    for code, col in enumerate(modes, start=1):
        mask = (codes == 0) & (df[col] == 1)
        codes.loc[mask] = code
    return codes


def inject_mcar_missingness(
    X: pd.DataFrame,
    cols: list[str],
    rate: float = 0.03,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Inject MCAR NaNs independently per specified column."""
    rng = np.random.default_rng(seed)
    X_miss = X.copy()
    injected_counts: dict[str, int] = {}
    n = len(X_miss)
    n_drop = int(round(n * rate))
    for col in cols:
        idx = rng.choice(X_miss.index.to_numpy(), size=n_drop, replace=False)
        X_miss.loc[idx, col] = np.nan
        injected_counts[col] = int(n_drop)
    return X_miss, injected_counts


def load_ai4i_dataset(
    csv_path: str | Path,
    drop_cols: list[str] | None = None,
    priority: list[str] | None = None,
    missing_cols: list[str] | None = None,
    missing_rate: float = 0.03,
    seed: int = 42,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Load AI4I 2020, audit, drop ID columns, resolve fault_code, and inject MCAR NaNs."""
    resolved = resolve_project_path(csv_path, project_root)
    raw_df = pd.read_csv(resolved)
    audit = audit_ai4i(raw_df, priority=priority)

    fault_code = merge_fault_codes(raw_df, priority=priority)
    y_binary = raw_df["Machine failure"].astype(int).copy()

    cols_to_drop = drop_cols or ["UDI", "Product ID"]
    target_cols = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
    X_clean = raw_df.drop(columns=cols_to_drop + target_cols).copy()

    # Keep Type as clean category/string; encoding happens inside CV pipelines
    X_clean["Type"] = X_clean["Type"].astype(str)

    m_cols = missing_cols or ["Tool wear [min]", "Torque [Nm]", "Process temperature [K]"]
    X_mcar, injected_counts = inject_mcar_missingness(
        X_clean, cols=m_cols, rate=missing_rate, seed=seed
    )

    audit["fault_code_distribution"] = {
        int(k): int(v) for k, v in fault_code.value_counts().sort_index().items()
    }
    audit["mcar_injected_counts"] = injected_counts
    audit["mcar_rows_with_any_nan"] = int(X_mcar.isna().any(axis=1).sum())

    return {
        "X_clean": X_clean,
        "X_mcar": X_mcar,
        "y_binary": y_binary,
        "y_multi": fault_code,
        "audit": audit,
    }
