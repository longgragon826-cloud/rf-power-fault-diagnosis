"""Load and validate all 45 NASA IGBT/MOSFET devices (135 CSVs) and aging logs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.load_ai4i import resolve_project_path

PART_PATTERN = re.compile(r"Part\s*([A-Za-z0-9]+)", re.IGNORECASE)


@dataclass
class DeviceRecord:
    device_uid: str
    device_type: str
    device_model: str
    part_id: str
    is_aged: int
    cohort: str
    meta: dict[str, str]
    breakdown: pd.DataFrame
    leakage: pd.DataFrame
    turn_on: pd.DataFrame


def parse_part_id(dir_name: str) -> str:
    m = PART_PATTERN.search(dir_name)
    if not m:
        raise ValueError(f"Cannot extract part_id from directory name: {dir_name}")
    return m.group(1)


def parse_meta_txt(part_dir: Path, part_id: str) -> dict[str, str]:
    txt_candidates = list(part_dir.glob("*.txt"))
    if not txt_candidates:
        return {"raw_txt": "", "lot": "", "model": "", "date": ""}
    lines = [ln.strip() for ln in txt_candidates[0].read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    return {
        "txt_file": txt_candidates[0].name,
        "txt_part": lines[0] if len(lines) > 0 else part_id,
        "lot": lines[1] if len(lines) > 1 else "",
        "model": lines[2] if len(lines) > 2 else "",
        "operator": lines[3] if len(lines) > 3 else "",
        "site": lines[4] if len(lines) > 4 else "",
        "date": lines[5] if len(lines) > 5 else "",
        "time": lines[6] if len(lines) > 6 else "",
    }


def _read_curve_csv(csv_path: Path, expected_points: int) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing curve CSV: {csv_path}")
    df = pd.read_csv(csv_path, header=None, names=["V", "I"])
    if len(df) != expected_points:
        raise ValueError(f"Expected {expected_points} rows in {csv_path}, got {len(df)}")
    if df.isna().any().any():
        raise ValueError(f"Found NaN values in {csv_path}")
    return df


def load_all_devices(
    nasa_root: str | Path,
    expected_points: int = 200,
    project_root: Path | None = None,
) -> tuple[list[DeviceRecord], dict[str, Any]]:
    """Load all 45 devices (135 CSVs) with strict 200-row validation."""
    root_dir = resolve_project_path(nasa_root, project_root)
    groups = [
        ("IGBT", "IRG4BC30K", 0, "new_igbt", root_dir / "SMU Data for new devices" / "IGBT-IRG4BC30K"),
        ("MOSFET", "IRF520Npbf", 0, "new_mosfet", root_dir / "SMU Data for new devices" / "MOSFET-IRF520Npbf"),
        (
            "MOSFET",
            "F520",
            1,
            "aged_mosfet",
            root_dir / "Thermal Overstress Aging with Square Signal at gate and SMU data" / "SMU Parameter Characterization",
        ),
    ]

    records: list[DeviceRecord] = []
    csv_count = 0
    for dtype, dmodel, is_aged, cohort, gdir in groups:
        if not gdir.exists():
            raise FileNotFoundError(f"Missing device group directory: {gdir}")
        part_dirs = sorted([p for p in gdir.iterdir() if p.is_dir()], key=lambda p: p.name)
        for pdir in part_dirs:
            part_id = parse_part_id(pdir.name)
            meta = parse_meta_txt(pdir, part_id)
            bd = _read_curve_csv(pdir / "Breakdown.csv", expected_points)
            lk = _read_curve_csv(pdir / "LeakageIV.csv", expected_points)
            to = _read_curve_csv(pdir / "Turn On.csv", expected_points)
            csv_count += 3

            uid = f"{cohort}_{part_id}"
            records.append(
                DeviceRecord(
                    device_uid=uid,
                    device_type=dtype,
                    device_model=dmodel,
                    part_id=part_id,
                    is_aged=is_aged,
                    cohort=cohort,
                    meta=meta,
                    breakdown=bd,
                    leakage=lk,
                    turn_on=to,
                )
            )

    summary = {
        "n_devices": len(records),
        "n_csvs_validated": csv_count,
        "expected_points_per_csv": expected_points,
        "cohort_counts": {
            "new_igbt": sum(1 for r in records if r.cohort == "new_igbt"),
            "new_mosfet": sum(1 for r in records if r.cohort == "new_mosfet"),
            "aged_mosfet": sum(1 for r in records if r.cohort == "aged_mosfet"),
        },
    }
    return records, summary


def summarize_aging_log(xls_path: str | Path, project_root: Path | None = None) -> dict[str, Any]:
    """Extract sheet counts and failure remarks from Device Aging log.xls."""
    resolved = resolve_project_path(xls_path, project_root)
    xl = pd.ExcelFile(resolved, engine="xlrd")
    sheets_summary: dict[str, Any] = {}
    for sheet in xl.sheet_names:
        df = pd.read_excel(resolved, sheet_name=sheet, engine="xlrd")
        text_cells = []
        for col in df.columns:
            for val in df[col].dropna():
                s = str(val).strip()
                if len(s) > 3:
                    text_cells.append(s)
        sheets_summary[sheet] = {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "non_empty_entries": len(text_cells),
        }
    return {"sheets": list(xl.sheet_names), "details": sheets_summary}
