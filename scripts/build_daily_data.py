"""Build the compact daily data file from the official UCI dataset.

The deployed dashboard cannot include the 127 MB raw minute file, so this
script reduces it to one row per calendar day while keeping everything the
analysis needs: daily total kWh, completeness (minutes, missing and
invalid power), and evening usage (6 p.m. to midnight) for K-Means.

Usage (from the repository root, with the raw file in place):

    python scripts/build_daily_data.py

Input:
    data/household_power_consumption.txt
    Download it from the UCI Machine Learning Repository:
    https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
    Dataset: Individual Household Electric Power Consumption.
    Please credit UCI and the dataset creators when reusing it.

Outputs:
    data/daily_electricity.csv    one row per calendar day
    data/dataset_metadata.json    row counts and diagnostics from the raw file

The conversion matches the notebook exactly: each minute contributes
Global_active_power (kW) / 60 kWh; a day is complete only with all 1,440
minutes and no missing or negative power. Missing days stay blank, not 0.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "household_power_consumption.txt"
COMPACT_PATH = ROOT / "data" / "daily_electricity.csv"
METADATA_PATH = ROOT / "data" / "dataset_metadata.json"
UCI_URL = (
    "https://archive.ics.uci.edu/dataset/235/"
    "individual+household+electric+power+consumption"
)


def main():
    if not RAW_PATH.exists():
        raise SystemExit(
            f"Raw UCI file not found: {RAW_PATH}\n"
            f"Download it from {UCI_URL}, unzip it, and put "
            "household_power_consumption.txt in the data/ folder."
        )

    df = pd.read_csv(RAW_PATH, sep=";", na_values=["?"], low_memory=False)
    n_rows = len(df)
    n_missing_power = int(df["Global_active_power"].isna().sum())
    max_power = float(df["Global_active_power"].max())

    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    n_unreadable = int(df["datetime"].isna().sum())
    df = df.sort_values("datetime").reset_index(drop=True)
    n_duplicates = int(df.duplicated(subset=["datetime"]).sum())
    df_clean = df.dropna(subset=["datetime"]).drop_duplicates(
        subset=["datetime"], keep="first"
    ).copy()

    df_clean["date"] = df_clean["datetime"].dt.normalize()
    df_clean["kwh_per_minute"] = df_clean["Global_active_power"] / 60.0
    daily = df_clean.groupby("date").agg(
        total_kwh=("kwh_per_minute", "sum"),
        minutes=("Global_active_power", "size"),
        missing_power=("Global_active_power", lambda s: int(s.isna().sum())),
        invalid_power=("Global_active_power", lambda s: int((s < 0).sum())),
    )
    daily["is_complete"] = (
        (daily["minutes"] == 1440)
        & (daily["missing_power"] == 0)
        & (daily["invalid_power"] == 0)
    )
    full_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily_full = daily.reindex(full_days)
    daily_full.index.name = "date"
    daily_full["is_complete"] = daily_full["is_complete"].fillna(False).astype(bool)

    evening = df_clean[df_clean["datetime"].dt.hour >= 18].groupby("date").agg(
        evening_kwh=("kwh_per_minute", "sum"),
        evening_minutes=("kwh_per_minute", "size"),
    )
    compact = daily_full.join(evening, how="left").reset_index()
    compact["date"] = compact["date"].dt.strftime("%Y-%m-%d")
    compact = compact[[
        "date", "total_kwh", "minutes", "missing_power", "invalid_power",
        "is_complete", "evening_kwh", "evening_minutes",
    ]]
    compact.to_csv(COMPACT_PATH, index=False, float_format="%.17g")

    metadata = {
        "dataset": "UCI Individual Household Electric Power Consumption",
        "uci_url": UCI_URL,
        "generated_by": "scripts/build_daily_data.py",
        "generated_from": "data/household_power_consumption.txt",
        "n_rows": n_rows,
        "n_missing_power": n_missing_power,
        "max_power_kw": max_power,
        "n_duplicates": n_duplicates,
        "n_unreadable": n_unreadable,
        "calendar_days": int(len(compact)),
        "complete_days": int(compact["is_complete"].sum()),
        "excluded_days": int(len(compact) - compact["is_complete"].sum()),
        "columns": {
            "date": "Calendar day (YYYY-MM-DD)",
            "total_kwh": "Sum of minute kW/60 for the day; blank if no readings",
            "minutes": "Minute readings recorded that day",
            "missing_power": "Minutes with missing Global_active_power",
            "invalid_power": "Minutes with negative Global_active_power",
            "is_complete": "True only with 1440 minutes and no missing/invalid power",
            "evening_kwh": "kWh used from 18:00 to midnight",
            "evening_minutes": "Evening minute readings recorded (360 for a full evening)",
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {COMPACT_PATH} ({len(compact)} calendar days, "
          f"{metadata['complete_days']} complete, {metadata['excluded_days']} excluded)")
    print(f"Wrote {METADATA_PATH}")


if __name__ == "__main__":
    main()
