"""Analysis for the Smart Electricity Consumption dashboard.

This module holds all the analysis, separate from the Streamlit user
interface in app.py. It reuses the exact logic from the verified notebook
`electricity_forecast.ipynb` (Milestones 1-4), in the same order:

1. Load the UCI minute readings and build a daily kWh table.
2. Build the forecast rows and split them by target date (no shuffling).
3. Train Linear Regression and compare it with the "tomorrow = today" baseline.
4. Group complete days with K-Means (total kWh + evening-use %).
5. Estimate an energy charge: kWh x PKR per kWh.

Nothing here is hardcoded from a past run. Every number the dashboard
shows is calculated from the data file when the app starts. If the file
is missing, `load_all()` reports that and the dashboard shows a clear
message instead of fake results.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "household_power_consumption.txt"
COMPACT_DATA_PATH = Path(__file__).parent / "data" / "daily_electricity.csv"
METADATA_PATH = Path(__file__).parent / "data" / "dataset_metadata.json"
UCI_URL = (
    "https://archive.ics.uci.edu/dataset/235/"
    "individual+household+electric+power+consumption"
)

FEATURES_NUMERIC = ["kwh_day_D", "avg_7d"]
FEATURES_CATEGORICAL = ["weekday_next"]
FEATURES_ALL = FEATURES_NUMERIC + FEATURES_CATEGORICAL


def meter_daily_usage(readings):
    values = np.asarray(readings, dtype=float)
    if values.shape not in ((2,), (8,)) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Enter all meter readings as non-negative numbers.")
    usage = np.diff(values)
    if (usage < 0).any():
        raise ValueError("Cumulative readings must not decrease. Use daily totals if the meter reset.")
    return usage


def forecast_manual_usage(model, daily_usage, last_day):
    usage = np.asarray(daily_usage, dtype=float)
    if usage.shape != (7,) or not np.isfinite(usage).all() or (usage < 0).any():
        raise ValueError("Enter seven non-negative daily totals, oldest to newest.")
    target = pd.Timestamp(last_day) + pd.Timedelta(days=1)
    inputs = pd.DataFrame([[usage[-1], usage.mean(), target.weekday()]], columns=FEATURES_ALL)
    forecast = float(model.predict(inputs)[0])
    if not math.isfinite(forecast) or forecast < 0:
        raise ValueError("The model did not return a usable kWh estimate for those readings.")
    return forecast


def estimate_cost(kwh, rate_pkr_per_kwh):
    """Estimated energy charge in PKR: kWh x PKR per kWh.

    Rejects negative or non-finite (infinity / missing) values.
    Zero is valid for both kWh and rate.
    Returns the exact (unrounded) cost - only the displayed cost
    is rounded to two decimal places.
    """
    try:
        kwh_value = float(kwh)
        rate_value = float(rate_pkr_per_kwh)
    except (TypeError, ValueError):
        raise ValueError("kWh and tariff must be numbers.")
    if not math.isfinite(kwh_value):
        raise ValueError(f"kWh must be a finite number, got {kwh!r}.")
    if not math.isfinite(rate_value):
        raise ValueError(f"Tariff must be a finite number, got {rate_pkr_per_kwh!r}.")
    if kwh_value < 0:
        raise ValueError(f"kWh cannot be negative, got {kwh_value}.")
    if rate_value < 0:
        raise ValueError(f"Tariff cannot be negative, got {rate_value}.")
    charge = kwh_value * rate_value
    if not math.isfinite(charge):
        raise ValueError("Estimated charge is too large.")
    return charge


def _scores(y_true, y_pred):
    return {
        "MAE_kWh": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_kWh": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def _daily_from_raw():
    """Build the daily table and evening totals from the raw UCI file."""

    # --- Milestone 1, Step 1: load and inspect ---------------------------
    df = pd.read_csv(DATA_PATH, sep=";", na_values=["?"], low_memory=False)
    n_rows = len(df)
    n_missing_power = int(df["Global_active_power"].isna().sum())
    max_power = float(df["Global_active_power"].max())

    # --- Milestone 1, Step 2a: combine date + time, sort, check ----------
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

    # --- Milestone 1, Step 2b: one total per calendar day, in kWh --------
    # kWh for one minute = kW / 60. Add up all minutes of the same day.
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
    # Keep missing calendar days visible: blank (NaN), not 0.
    full_days = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily_full = daily.reindex(full_days)
    daily_full.index.name = "date"
    daily_full["is_complete"] = daily_full["is_complete"].fillna(False).astype(bool)
    daily_full["complete_kwh"] = daily_full["total_kwh"].where(daily_full["is_complete"])

    complete = daily_full[daily_full["is_complete"]]["complete_kwh"]
    n_complete = int(daily_full["is_complete"].sum())
    n_excluded = int(len(daily_full) - n_complete)

    evening = df_clean[df_clean["datetime"].dt.hour >= 18].groupby("date").agg(
        evening_kwh=("kwh_per_minute", "sum"),
        evening_minutes=("kwh_per_minute", "size"),
    )
    diagnostics = {
        "n_rows": n_rows,
        "n_missing_power": n_missing_power,
        "max_power": max_power,
        "n_duplicates": n_duplicates,
        "n_unreadable": n_unreadable,
    }
    return daily_full, evening, diagnostics


def _daily_from_compact():
    """Build the same daily table from the compact daily CSV in the repo.

    The compact file is generated from the official UCI data by
    scripts/build_daily_data.py. It keeps one row per calendar day with
    completeness and evening usage, so the forecast and K-Means results
    are the same as from the raw minute file, without publishing the
    127 MB raw file.
    """
    compact = pd.read_csv(COMPACT_DATA_PATH, parse_dates=["date"])
    compact = compact.set_index("date").sort_index()
    daily_full = compact[["total_kwh", "minutes", "missing_power",
                            "invalid_power", "is_complete"]].copy()
    daily_full.index.name = "date"
    daily_full["is_complete"] = daily_full["is_complete"].fillna(False).astype(bool)
    daily_full["complete_kwh"] = daily_full["total_kwh"].where(daily_full["is_complete"])
    evening = compact[["evening_kwh", "evening_minutes"]].copy()
    if METADATA_PATH.exists():
        metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    else:
        metadata = {}
    diagnostics = {
        "n_rows": int(metadata.get("n_rows", 0)),
        "n_missing_power": int(metadata.get(
            "n_missing_power", compact["missing_power"].fillna(0).sum())),
        "max_power": float(metadata.get("max_power_kw", 0.0)),
        "n_duplicates": int(metadata.get("n_duplicates", 0)),
        "n_unreadable": int(metadata.get("n_unreadable", 0)),
    }
    return daily_full, evening, diagnostics


def load_all():
    """Run Milestones 1-4 and return everything the dashboard shows.

    Uses the raw UCI file when it is present locally; otherwise uses the
    compact daily file included in the repository (the deployed app).
    If neither is present, returns {"available": False, ...} and the
    dashboard shows a clear message instead of fake results.
    """
    if DATA_PATH.exists():
        daily_full, evening, diagnostics = _daily_from_raw()
        data_source, used_path = "raw UCI minute file", DATA_PATH
    elif COMPACT_DATA_PATH.exists():
        daily_full, evening, diagnostics = _daily_from_compact()
        data_source, used_path = "compact daily file generated from UCI data", COMPACT_DATA_PATH
    else:
        return {"available": False, "data_path": str(DATA_PATH), "uci_url": UCI_URL}
    n_rows = diagnostics["n_rows"]
    n_missing_power = diagnostics["n_missing_power"]
    max_power = diagnostics["max_power"]
    n_duplicates = diagnostics["n_duplicates"]
    n_unreadable = diagnostics["n_unreadable"]
    complete = daily_full[daily_full["is_complete"]]["complete_kwh"]
    n_complete = int(daily_full["is_complete"].sum())
    n_excluded = int(len(daily_full) - n_complete)

    # --- Milestone 1, Step 3: forecast rows -------------------------------
    work = daily_full[["complete_kwh"]].rename(columns={"complete_kwh": "total_kwh"}).copy()
    work["avg_7d"] = work["total_kwh"].rolling(window=7, min_periods=7).mean()
    work["target_kwh"] = work["total_kwh"].shift(-1)
    work["date_Dplus1"] = work.index + pd.Timedelta(days=1)
    work["weekday_next"] = work["date_Dplus1"].map(lambda d: d.weekday())
    work["weekday_next_name"] = work["date_Dplus1"].dt.day_name()
    forecast = work.dropna(subset=["total_kwh", "avg_7d", "target_kwh"]).copy()
    forecast = forecast.reset_index().rename(
        columns={"date": "date_D", "total_kwh": "kwh_day_D"}
    )
    forecast = forecast[
        ["date_D", "date_Dplus1", "kwh_day_D", "avg_7d",
         "weekday_next", "weekday_next_name", "target_kwh"]
    ]

    # --- Milestone 2, Step 4: split by target date, no shuffling ---------
    forecast_sorted = forecast.sort_values("date_Dplus1").reset_index(drop=True)
    n = len(forecast_sorted)
    n_train = int(n * 0.70)
    n_val_end = int(n * 0.85)
    train_df = forecast_sorted.iloc[:n_train].copy()
    val_df = forecast_sorted.iloc[n_train:n_val_end].copy()
    test_df = forecast_sorted.iloc[n_val_end:].copy()

    # --- Milestone 2, Step 5: Linear Regression, training data only ------
    preprocessor = ColumnTransformer([
        ("numbers", "passthrough", FEATURES_NUMERIC),
        ("weekday", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
         FEATURES_CATEGORICAL),
    ])
    model = Pipeline([("prep", preprocessor), ("model", LinearRegression())])
    model.fit(train_df[FEATURES_ALL], train_df["target_kwh"])

    # --- Milestone 2, Step 6: score both methods on the same dates -------
    rows = []
    for split_name, split_df in [("Validation", val_df), ("Test", test_df)]:
        actual = split_df["target_kwh"]
        pred_lr = model.predict(split_df[FEATURES_ALL])
        pred_base = split_df["kwh_day_D"].to_numpy()
        for method, pred in [("Linear Regression", pred_lr),
                             ("Baseline (tomorrow = today)", pred_base)]:
            rows.append({"Split": split_name, "Method": method,
                         "Rows": len(split_df), **_scores(actual, pred)})
    results = pd.DataFrame(rows)
    test_results = test_df[["date_Dplus1", "target_kwh", "kwh_day_D"]].copy()
    test_results["pred_lr"] = model.predict(test_df[FEATURES_ALL])
    test_results["pred_baseline"] = test_df["kwh_day_D"].to_numpy()

    # --- Milestone 3, Step 7: clustering inputs ---------------------------
    complete_days = daily_full[daily_full["is_complete"]].index
    cluster = pd.DataFrame(
        {"total_kwh": daily_full.loc[complete_days, "complete_kwh"]}
    ).join(evening, how="left")
    cluster["can_calculate"] = (
        (cluster["evening_minutes"] == 360)
        & (cluster["total_kwh"] > 0)
        & cluster["evening_kwh"].notna()
    )
    n_cluster_excluded = int((~cluster["can_calculate"]).sum())
    cluster_df = cluster[cluster["can_calculate"]].copy()
    cluster_df["evening_pct"] = (
        cluster_df["evening_kwh"] / cluster_df["total_kwh"] * 100
    )
    cluster_df = cluster_df[["total_kwh", "evening_kwh", "evening_pct"]]

    # --- Milestone 3, Step 8: scale, try K = 2-5, pick highest silhouette
    from sklearn.metrics import silhouette_score

    X = cluster_df[["total_kwh", "evening_pct"]]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    silhouette_rows = []
    kmeans_models = {}
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        kmeans_models[k] = km
        silhouette_rows.append({
            "K (groups)": k,
            "Silhouette score": float(silhouette_score(X_scaled, labels)),
            "Smallest group (days)": int(np.bincount(labels).min()),
            "Largest group (days)": int(np.bincount(labels).max()),
        })
    silhouette_df = pd.DataFrame(silhouette_rows)
    chosen_k = int(silhouette_df.loc[
        silhouette_df["Silhouette score"].idxmax(), "K (groups)"])
    best_model = kmeans_models[chosen_k]

    # --- Milestone 3, Step 9: group summary + descriptive names ----------
    cluster_df = cluster_df.copy()
    cluster_df["cluster"] = best_model.labels_
    centres = pd.DataFrame(
        scaler.inverse_transform(best_model.cluster_centers_),
        columns=["centre_total_kwh", "centre_evening_pct"],
    )
    centres.index.name = "cluster"
    group_summary = cluster_df.groupby("cluster").agg(
        days=("total_kwh", "size"),
        typical_kwh=("total_kwh", "median"),
        mean_kwh=("total_kwh", "mean"),
        typical_evening_pct=("evening_pct", "median"),
        mean_evening_pct=("evening_pct", "mean"),
    ).join(centres)
    group_summary = group_summary.sort_values("typical_kwh")
    median_kwh = float(cluster_df["total_kwh"].median())
    median_evening = float(cluster_df["evening_pct"].median())

    def _descriptive_name(row):
        use = "Higher use" if row["typical_kwh"] >= median_kwh else "Lower use"
        eve = ("evening-heavy" if row["typical_evening_pct"] >= median_evening
               else "evening-light")
        return f"{use}, {eve}"

    group_summary["group_name"] = group_summary.apply(_descriptive_name, axis=1)
    group_summary["group_label"] = [
        f"Cluster {int(idx)} — {name}"
        for idx, name in zip(group_summary.index, group_summary["group_name"])
    ]
    cluster_df["group_label"] = cluster_df["cluster"].map(
        dict(zip(group_summary.index, group_summary["group_label"]))
    )

    # --- Milestone 4: reference examples (median day, first test row) -----
    median_kwh_value = float(complete.median())
    median_day = complete.sub(median_kwh_value).abs().idxmin()
    median_day_kwh = float(complete.loc[median_day])
    first_test = test_results.iloc[0]
    example_a = {"date": median_day, "kwh": median_day_kwh}
    example_b = {
        "date": first_test["date_Dplus1"],
        "predicted_kwh": float(first_test["pred_lr"]),
        "actual_kwh": float(first_test["target_kwh"]),
    }

    return {
        "available": True,
        "data_path": str(used_path),
        "data_source": data_source,
        "uci_url": UCI_URL,
        "n_rows": n_rows,
        "n_missing_power": n_missing_power,
        "max_power": max_power,
        "n_duplicates": n_duplicates,
        "n_unreadable": n_unreadable,
        "daily_full": daily_full,
        "n_complete": n_complete,
        "n_excluded": n_excluded,
        "mean_daily_kwh": float(complete.mean()),
        "median_daily_kwh": median_kwh_value,
        "forecast": forecast_sorted,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "model": model,
        "results": results,
        "test_results": test_results,
        "cluster_df": cluster_df,
        "n_cluster_excluded": n_cluster_excluded,
        "silhouette_df": silhouette_df,
        "chosen_k": chosen_k,
        "group_summary": group_summary,
        "median_kwh": median_kwh,
        "median_evening": median_evening,
        "example_a": example_a,
        "example_b": example_b,
    }


def get_complete_day_kwh(bundle, date_text):
    """Total kWh for one complete historical day, or (None, reason).

    Missing usage is never returned as 0.
    """
    daily_full = bundle["daily_full"]
    try:
        date = pd.Timestamp(date_text)
    except (TypeError, ValueError):
        return None, f"Cannot read the date {date_text!r}. Use YYYY-MM-DD."
    if date not in daily_full.index:
        return None, f"{date.date()} is outside the dates in the file."
    if not bool(daily_full.loc[date, "is_complete"]):
        return None, (
            f"{date.date()} is not a complete day — its total is not "
            "trusted, so no estimate is available for it."
        )
    return float(daily_full.loc[date, "complete_kwh"]), ""
