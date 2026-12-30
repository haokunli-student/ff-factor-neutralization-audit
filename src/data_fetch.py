"""Download, parse, validate, and cache Ken French Data Library factor series.

Datasets:
1. F-F_Research_Data_5_Factors_2x3_CSV.zip (monthly FF5 factors + RF)
2. 49_Industry_Portfolios_CSV.zip (monthly value-weighted 49 industry portfolios)

All returns are converted from percent to decimal monthly returns and saved to
local ``data/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests

FF5_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
IND49_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip"

REQUEST_HEADERS = {"User-Agent": "ff-factor-neutralization-audit/1.0"}
MONTHLY_ROW_RE = re.compile(r"^\s*(\d{6})\s*,")
SENTINEL_VALUES = (-99.99, -999.0)


def _download_zip_bytes(url: str, timeout: int = 30) -> bytes:
    response = requests.get(url, headers=REQUEST_HEADERS, timeout=timeout)
    response.raise_for_status()
    return response.content


def _extract_first_csv_text(zip_bytes: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if not csv_names:
            raise ValueError(f"No CSV file found in zip archive: {zf.namelist()}")
        raw = zf.read(csv_names[0])
    return raw.decode("utf-8", errors="replace")


def parse_ken_french_first_monthly_table(csv_text: str, dataset_name: str) -> Tuple[pd.DataFrame, int]:
    """Parse the first monthly table from a Ken French CSV text blob.

    For FF5, this extracts the monthly factor returns (Mkt-RF, SMB, HML, RMW, CMA, RF).
    For 49 Industry Portfolios, the first table is Average Value Weighted Returns -- Monthly.

    Returns
    -------
    df : pd.DataFrame
        Monthly decimal returns indexed by month-end Timestamp.
    sentinel_count : int
        Number of missing-value sentinel entries replaced with NaN.
    """
    lines = csv_text.splitlines()
    header_idx: int | None = None
    data_lines: list[str] = []

    for i, line in enumerate(lines):
        if MONTHLY_ROW_RE.match(line):
            if header_idx is None:
                # Header is the nearest preceding non-empty line with commas.
                for j in range(i - 1, -1, -1):
                    if lines[j].strip() and "," in lines[j]:
                        header_idx = j
                        break
                if header_idx is None:
                    raise ValueError(f"Could not locate CSV header for {dataset_name}")
            data_lines.append(line)
        elif data_lines:
            # First non-YYYYMM row after monthly block terminates the first table.
            break

    if header_idx is None or not data_lines:
        raise ValueError(f"No monthly data block found for {dataset_name}")

    header_cols = [c.strip() for c in lines[header_idx].split(",")]
    raw_table = "\n".join([",".join(header_cols), *data_lines])
    df = pd.read_csv(io.StringIO(raw_table), dtype=str)

    # First column is the YYYYMM date index.
    date_col = df.columns[0]
    dates = df[date_col].str.strip()
    df = df.drop(columns=[date_col])
    df.columns = [c.strip() for c in df.columns]

    # Drop any trailing unnamed blank column if present.
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed:")]]

    # Parse numeric values and detect Ken French missing sentinels.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.strip(), errors="coerce")

    sentinel_mask = np.zeros(df.shape, dtype=bool)
    for sentinel in SENTINEL_VALUES:
        sentinel_mask |= np.isclose(df.to_numpy(dtype=float, na_value=np.nan), sentinel, equal_nan=False)
    sentinel_count = int(sentinel_mask.sum())
    df = df.mask(sentinel_mask, np.nan)

    # Convert percentage returns to decimal returns.
    df = df / 100.0

    # Align index to month-end timestamps.
    df.index = pd.to_datetime(dates, format="%Y%m") + pd.offsets.MonthEnd(0)
    df.index.name = "date"
    return df, sentinel_count


def _validate_monthly_frame(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        raise ValueError(f"{name} is empty")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{name} index is not strictly monotonic increasing")
    if df.index.has_duplicates:
        raise ValueError(f"{name} index contains duplicate dates")

    expected_months = pd.date_range(df.index.min(), df.index.max(), freq="ME")
    missing_months = len(expected_months.difference(df.index))
    total_cells = int(df.size)
    missing_cells = int(df.isna().sum().sum())
    missing_rate = float(missing_cells / total_cells) if total_cells > 0 else 0.0

    return {
        "name": name,
        "start_date": df.index.min().strftime("%Y-%m-%d"),
        "end_date": df.index.max().strftime("%Y-%m-%d"),
        "n_months": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "missing_calendar_months": int(missing_months),
        "missing_cells": missing_cells,
        "total_cells": total_cells,
        "missing_rate": missing_rate,
    }


def fetch_public_factors(out_dir: Path = Path("data"), refresh: bool = False) -> dict:
    """Fetch, parse, validate, and cache FF5 factors and 49 Industry VW returns."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ff5_path = out_dir / "ff5_monthly.csv"
    ind_path = out_dir / "ind49_vw_monthly.csv"
    manifest_path = out_dir / "manifest.json"

    if not refresh and ff5_path.exists() and ind_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"[data_fetch] Using cached files in {out_dir} (pass --refresh to re-download).")
        _print_summary(manifest)
        return manifest

    print(f"[data_fetch] Downloading FF5 factors from {FF5_URL} ...")
    ff5_zip = _download_zip_bytes(FF5_URL)
    ff5_raw, ff5_sentinels = parse_ken_french_first_monthly_table(
        _extract_first_csv_text(ff5_zip), "FF5"
    )

    print(f"[data_fetch] Downloading 49 Industry Portfolios from {IND49_URL} ...")
    ind_zip = _download_zip_bytes(IND49_URL)
    ind_raw, ind_sentinels = parse_ken_french_first_monthly_table(
        _extract_first_csv_text(ind_zip), "IND49_VW"
    )

    # Align to overlapping monthly date range.
    common_idx = ff5_raw.index.intersection(ind_raw.index).sort_values()
    if common_idx.empty:
        raise ValueError("No overlapping dates between FF5 and 49 Industry Portfolios.")

    ff5 = ff5_raw.loc[common_idx]
    ind = ind_raw.loc[common_idx]

    required_ff5_cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    missing_cols = [c for c in required_ff5_cols if c not in ff5.columns]
    if missing_cols:
        raise ValueError(f"FF5 dataset missing required columns: {missing_cols}")
    ff5 = ff5[required_ff5_cols]

    ff5_stats = _validate_monthly_frame(ff5, "FF5_Factors_Monthly")
    ff5_stats["sentinel_count_raw"] = ff5_sentinels
    ind_stats = _validate_monthly_frame(ind, "49_Industry_VW_Monthly")
    ind_stats["sentinel_count_raw"] = ind_sentinels

    ff5.to_csv(ff5_path, float_format="%.8f")
    ind.to_csv(ind_path, float_format="%.8f")

    ind_missing_by_col = ind.isna().mean().sort_values(ascending=False)
    top_missing = {k: round(float(v), 6) for k, v in ind_missing_by_col.head(5).items() if v > 0}

    manifest = {
        "source": "Ken French Data Library (Dartmouth Tuck)",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "urls": {"ff5": FF5_URL, "ind49": IND49_URL},
        "sha256_zip": {
            "ff5": hashlib.sha256(ff5_zip).hexdigest(),
            "ind49": hashlib.sha256(ind_zip).hexdigest(),
        },
        "aligned_start_date": common_idx.min().strftime("%Y-%m-%d"),
        "aligned_end_date": common_idx.max().strftime("%Y-%m-%d"),
        "aligned_months": int(len(common_idx)),
        "ff5": ff5_stats,
        "ind49": ind_stats,
        "ind49_top_missing_columns": top_missing,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _print_summary(manifest)
    return manifest


def _print_summary(manifest: dict) -> None:
    ff5 = manifest["ff5"]
    ind = manifest["ind49"]
    print(f"Source        : {manifest['source']}")
    print(f"Aligned range : {manifest['aligned_start_date']} to {manifest['aligned_end_date']} ({manifest['aligned_months']} months)")
    print(
        f"FF5 factors   : {ff5['n_months']} x {ff5['n_columns']} | "
        f"missing={ff5['missing_cells']}/{ff5['total_cells']} ({ff5['missing_rate']*100:.4f}%) | "
        f"calendar_gaps={ff5['missing_calendar_months']} | sentinels_raw={ff5['sentinel_count_raw']}"
    )
    print(
        f"IND49 (VW)    : {ind['n_months']} x {ind['n_columns']} | "
        f"missing={ind['missing_cells']}/{ind['total_cells']} ({ind['missing_rate']*100:.4f}%) | "
        f"calendar_gaps={ind['missing_calendar_months']} | sentinels_raw={ind['sentinel_count_raw']}"
    )
    if manifest.get("ind49_top_missing_columns"):
        formatted = ", ".join(f"{k}:{v*100:.2f}%" for k, v in manifest["ind49_top_missing_columns"].items())
        print(f"IND49 top miss: {formatted}")


def load_local_data(data_dir: Path = Path("data")) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load validated local FF5 factors and 49 Industry VW returns."""
    ff5_path = data_dir / "ff5_monthly.csv"
    ind_path = data_dir / "ind49_vw_monthly.csv"
    if not ff5_path.exists() or not ind_path.exists():
        raise FileNotFoundError(
            f"Cached data not found in {data_dir}. Run `python -m src.data_fetch` first."
        )
    ff5 = pd.read_csv(ff5_path, index_col="date", parse_dates=True)
    ind = pd.read_csv(ind_path, index_col="date", parse_dates=True)
    common_idx = ff5.index.intersection(ind.index).sort_values()
    return ff5.loc[common_idx], ind.loc[common_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and validate Ken French factor data.")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--refresh", action="store_true", help="Force re-download even if cached.")
    args = parser.parse_args()
    fetch_public_factors(args.out_dir, refresh=args.refresh)


if __name__ == "__main__":
    main()
