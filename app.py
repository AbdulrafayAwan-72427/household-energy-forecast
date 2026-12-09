"""Smart Electricity Consumption — local Streamlit dashboard.

Opens directly on the dashboard (no landing page). All analysis lives in
`pfai_analysis.py`, which reuses the exact logic from the verified notebook
`electricity_forecast.ipynb` (Milestones 1-4). The dashboard only shows
what that analysis calculates — nothing is hardcoded from a past run.

Run it from the PFAI Project folder in VS Code:
    python -m streamlit run app.py
Then open the local URL Streamlit prints (usually http://localhost:8501).
"""

import math
from calendar import day_name
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from pfai_analysis import (
    COMPACT_DATA_PATH, DATA_PATH, UCI_URL, estimate_cost, forecast_manual_usage,
    get_complete_day_kwh, load_all, meter_daily_usage,
)
from research_benchmarks import BENCHMARKS, results_markdown

st.set_page_config(
    page_title="Household Energy",
    page_icon=":material/electric_bolt:",
    layout="wide",
)

VIEWS = [
    "Overview and Usage History",
    "My Meter Forecast",
    "Forecast Evaluation",
    "Model Lab",
    "Usage Groups",
    "Estimated Energy Cost",
    "Data and Method",
    "Research & Results",
]
VIEW_ICONS = dict(zip(VIEWS, ("monitoring", "electric_meter", "query_stats", "science", "scatter_plot", "calculate", "database", "library_books")))
CHART_COLORS = ("#08746B", "#2464A4", "#AC592E", "#74528F", "#61732B")


@st.cache_resource
def get_bundle(file_signature):
    """Load the file, build the daily table, train the model and cluster
    the days — once. Changing a filter or a tariff does not reload the
    file or retrain the model."""
    return load_all()


def missing_data_message():
    st.error("Dataset not found.")
    st.write(
        "The dashboard needs either the compact daily file included in this "
        "repository (`data/daily_electricity.csv`) or the raw UCI file at "
        "`data/household_power_consumption.txt`. Download the raw file from "
        "the official UCI record, unzip it, and put the `.txt` file in the "
        "`data/` folder, then refresh this page."
    )
    st.link_button("Open the UCI dataset record", UCI_URL)
    st.write(f"Expected compact file: `{COMPACT_DATA_PATH}`")
    st.write(f"Or raw file: `{DATA_PATH}`")


def render_chart(chart, description):
    st.altair_chart(chart.properties(height=310), width="stretch", alt=description)


def view_overview(bundle):
    st.header("Overview and Usage History", anchor=False)
    if not bundle["available"]:
        missing_data_message()
        return
    daily = bundle["daily_full"]
    st.caption(f"Dataset: {daily.index.min().date()} to {daily.index.max().date()}")
    with st.container(key="overview_metrics"):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Calendar days", f"{len(daily):,}", border=True)
        col2.metric("Daily average (kWh)", f"{bundle['mean_daily_kwh']:.2f}", border=True)
        col3.metric("Complete days", f"{bundle['n_complete']:,}", border=True)
        col4.metric("Excluded days", f"{bundle['n_excluded']:,}", border=True)

    st.subheader("Daily usage", anchor=False)
    min_date = daily.index.min().date()
    max_date = daily.index.max().date()
    fcol1, fcol2 = st.columns(2)
    start = fcol1.date_input("From", value=min_date, min_value=min_date, max_value=max_date)
    end = fcol2.date_input("To", value=max_date, min_value=min_date, max_value=max_date)
    if start > end:
        st.warning("The start date is after the end date. Pick a start date on or before the end date.")
        return
    filtered = daily.loc[pd.Timestamp(start):pd.Timestamp(end)]
    complete_filtered = filtered[filtered["is_complete"]]
    st.write(
        f"Showing **{len(complete_filtered):,} complete days** "
        f"from {start} to {end}."
    )
    if len(complete_filtered) == 0:
        st.info("No complete days in this date range. Try a wider range.")
        return
    resolution = st.segmented_control("Chart resolution", ["Monthly average", "Daily"],
                                      default="Monthly average", key="history_resolution")
    if resolution == "Daily":
        chart_data = filtered.reset_index()
        chart = alt.Chart(chart_data).mark_line(
            color=CHART_COLORS[0], point=True, invalid="break-paths-filter-domains",
        ).encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("complete_kwh:Q", title="Daily use (kWh)"),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                     alt.Tooltip("complete_kwh:Q", title="kWh", format=".2f")],
        ).interactive(bind_y=False)
        st.caption("Gaps mark missing or incomplete days.")
    else:
        monthly = filtered["complete_kwh"].resample("MS").agg(["mean", "count"]).reset_index()
        chart = alt.Chart(monthly).mark_bar(
            color=CHART_COLORS[0], cornerRadiusTopLeft=3, cornerRadiusTopRight=3,
        ).encode(
            x=alt.X("date:T", title=None, timeUnit="yearmonth"),
            y=alt.Y("mean:Q", title="Average daily use (kWh)"),
            tooltip=[alt.Tooltip("yearmonth(date):T", title="Month", format="%b %Y"),
                     alt.Tooltip("mean:Q", title="Average kWh", format=".2f"),
                     alt.Tooltip("count:Q", title="Complete days")],
        )
        st.caption("Monthly averages include only complete days in the selected date range.")
    render_chart(chart, "Electricity usage over the selected dates")

    st.subheader("Daily totals")
    table = filtered.reset_index().rename(columns={"date": "Date"})
    table["Date"] = table["Date"].dt.date
    table["Total (kWh)"] = table["complete_kwh"].round(2)
    table["Status"] = table["is_complete"].map(
        lambda v: "Complete" if v else "Excluded / missing")
    table = table[["Date", "Total (kWh)", "Status"]]
    st.dataframe(table, width="stretch")
    st.download_button(
        "Download this table as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="daily-electricity-use.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def view_manual_forecast(bundle):
    st.header("My meter forecast")
    st.caption("Use completed 24-hour readings from the same meter, in kWh.")
    modes = ["One day", "Seven daily totals", "Seven days of meter readings"]
    mode = st.selectbox("Available readings", modes, key="meter_mode")
    if mode != modes[0] and not bundle["available"]:
        st.warning("Linear Regression needs the local training dataset. One-day estimates still work.")
    with st.form(f"meter_form_{modes.index(mode)}"):
        last_day = st.date_input("Last completed usage date", value=date.today() - timedelta(days=1),
                                 max_value=date.today(), key="meter_last_day")
        if mode == modes[0]:
            start, end = st.columns(2)
            readings = [start.number_input("Start reading (kWh)", min_value=0.0, value=None, key="meter_start"),
                        end.number_input("End reading (kWh)", min_value=0.0, value=None, key="meter_end")]
        else:
            count = 7 if mode == modes[1] else 8
            st.caption("Enter values oldest to newest. For cumulative readings, use the same time each day.")
            readings = []
            for index in range(count):
                label = (f"Day {index + 1} usage (kWh)" if count == 7
                         else f"Boundary {index + 1} reading (kWh)")
                readings.append(st.number_input(label, min_value=0.0, value=None,
                                                key=f"meter_{count}_{index}"))
        tariff = st.number_input(
            "Tariff (Rs per kWh)", min_value=0.0, value=30.0, step=1.0,
            key="meter_tariff",
            help="Illustrative flat rate for the estimated charge. It is not an official tariff or a full bill.",
        )
        submitted = st.form_submit_button("Estimate next-day usage", icon=":material/arrow_forward:", type="primary")
    if not submitted:
        return
    if any(value is None for value in readings):
        st.warning("Enter every reading before estimating.")
        return
    try:
        usage = readings if mode == modes[1] else meter_daily_usage(readings)
        baseline = usage[-1]
        prediction = (forecast_manual_usage(bundle["model"], usage, last_day)
                      if len(usage) == 7 and bundle["available"] else None)
    except ValueError as error:
        st.error(str(error))
        return
    if tariff is None or not math.isfinite(float(tariff)) or float(tariff) < 0:
        st.error("The tariff must be zero or more. Please enter a valid rate.")
        return
    tariff = float(tariff)
    st.subheader(f"Estimate for {last_day + timedelta(days=1):%d %b %Y}")
    st.metric("Last completed day (kWh)", f"{baseline:.2f}")
    st.metric("Baseline estimate (kWh)", f"{baseline:.2f}",
              help="Assumes the next day uses the same kWh as the last completed day.")
    st.metric("Estimated charge (Rs)", f"Rs {estimate_cost(baseline, tariff):,.2f}")
    st.caption(
        f"Estimated usage and estimated charge are shown separately: "
        f"{baseline:.2f} kWh at Rs {tariff:.2f}/kWh. Energy charge only, not a full bill."
    )
    if prediction is None:
        st.caption("Baseline only for one day. Choose seven completed days to also get the Linear Regression estimate.")
    else:
        st.metric("Linear Regression estimate (kWh)", f"{prediction:.2f}", border=True)
        st.metric("Linear Regression estimated charge (Rs)",
                  f"Rs {estimate_cost(prediction, tariff):,.2f}", border=True)
        st.caption(f"Seven-day average: {sum(usage) / 7:.2f} kWh. "
                   "This model was trained on one historical household, not your home. "
                   "Its errors on your home are unknown.")


def view_forecast(bundle):
    st.header("Forecast Evaluation")
    st.subheader("Historical Forecast Test")
    st.info(
        "This is a **Historical Forecast Test**. The model was tested on past "
        "dates it had never seen. It is **not a live prediction** for tomorrow, "
        "and it does not prove the model works for a new household."
    )
    if not bundle["available"]:
        missing_data_message()
        return
    st.write(
        "Linear Regression predicts tomorrow's total from today's total, "
        "the last 7 days' average, and tomorrow's weekday. The baseline "
        "simply says tomorrow will use exactly what today used."
    )

    st.subheader("Date ranges and row counts")
    splits = [
        ("Training (earliest 70%)", bundle["train_df"]),
        ("Validation (next 15%)", bundle["val_df"]),
        ("Test (final 15%)", bundle["test_df"]),
    ]
    split_rows = [{
        "Split": name,
        "Rows": len(df),
        "Target dates": f"{df['date_Dplus1'].min().date()} to {df['date_Dplus1'].max().date()}",
    } for name, df in splits]
    st.dataframe(pd.DataFrame(split_rows), width="stretch")

    st.subheader("Scores — MAE is the main result (kWh, smaller is better)")
    results = bundle["results"].copy()
    results["MAE_kWh"] = results["MAE_kWh"].round(2)
    results["RMSE_kWh"] = results["RMSE_kWh"].round(2)
    results["R2"] = results["R2"].round(3)
    st.dataframe(results, width="stretch")
    test = bundle["results"].query("Split == 'Test'").set_index("Method")
    mae_lr = float(test.loc["Linear Regression", "MAE_kWh"])
    mae_base = float(test.loc["Baseline (tomorrow = today)", "MAE_kWh"])
    diff = mae_base - mae_lr
    if diff > 0:
        st.write(
            f"On the held-out test dates, Linear Regression had the lower MAE: "
            f"**{mae_lr:.2f} kWh** vs the baseline **{mae_base:.2f} kWh** — "
            f"{diff:.2f} kWh better on a typical day."
        )
    elif diff < 0:
        st.write(
            f"On the held-out test dates, the baseline had the lower MAE: "
            f"**{mae_base:.2f} kWh** vs Linear Regression **{mae_lr:.2f} kWh**."
        )
    else:
        st.write("On the held-out test dates, both methods had the same MAE.")

    st.subheader("Actual vs predicted on the held-out test dates")
    test_results = bundle["test_results"]
    series = ["Actual", "Linear Regression", "Baseline"]
    lines = test_results.rename(columns=dict(zip(["target_kwh", "pred_lr", "pred_baseline"], series)))
    lines = lines.melt("date_Dplus1", value_vars=series, var_name="Series", value_name="kWh")
    render_chart(alt.Chart(lines).mark_line(point=True).encode(
        x=alt.X("date_Dplus1:T", title=None),
        y=alt.Y("kWh:Q", title="Daily use (kWh)"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=series, range=list(CHART_COLORS[:3])),
                        legend=alt.Legend(orient="top", columns=1)),
        tooltip=[alt.Tooltip("date_Dplus1:T", title="Date", format="%d %b %Y"),
                 "Series:N", alt.Tooltip("kWh:Q", format=".2f")],
    ).interactive(bind_y=False), "Actual and predicted kWh on historical test dates")

    st.subheader("Look up one test date")
    options = test_results["date_Dplus1"].dt.date.tolist()
    chosen = st.selectbox("Test date", options, index=0)
    row = test_results[test_results["date_Dplus1"].dt.date == chosen].iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Actual use (kWh)", f"{float(row['target_kwh']):.2f}")
    c2.metric("Linear Regression prediction (kWh)", f"{float(row['pred_lr']):.2f}")
    c3.metric("Baseline prediction (kWh)", f"{float(row['pred_baseline']):.2f}")
    st.write(
        f"On {chosen}, the house actually used {float(row['target_kwh']):.2f} kWh. "
        f"The model predicted {float(row['pred_lr']):.2f} kWh and the baseline "
        f"predicted {float(row['pred_baseline']):.2f} kWh."
    )


def view_model_lab(bundle):
    st.header("Model Lab")
    st.caption("Training, held-out forecasts, and a high-usage decision check")
    if not bundle["available"]:
        missing_data_message()
        return

    training = bundle["train_df"]
    validation = bundle["val_df"]
    test_rows = bundle["test_results"]
    split_columns = st.columns(3)
    for column, label, rows in zip(
        split_columns, ("Training", "Validation", "Held-out test"),
        (training, validation, test_rows),
    ):
        column.metric(label, f"{len(rows)} days", border=True)
        column.caption(f"{rows['date_Dplus1'].min():%d %b %Y} to {rows['date_Dplus1'].max():%d %b %Y}")

    training_tab, demo_tab, matrix_tab = st.tabs([
        ":material/model_training: Training",
        ":material/play_arrow: Try a forecast",
        ":material/grid_on: Confusion matrix",
    ])
    with training_tab:
        st.subheader("How Linear Regression learns")
        st.write(
            "For each day, the model sees that day's kWh, the average for the seven days ending "
            "that day, and the next day's weekday. It learns weights that minimize squared errors "
            "against the next day's actual kWh. Weekdays are categorical, with Monday as the reference."
        )
        st.caption(
            "The encoder and model were fitted only on the earliest 70% of eligible target dates. "
            "Validation and test dates came later, without shuffling."
        )
        fitted = bundle["model"]
        weights = pd.DataFrame({
            "Input": ["Today's kWh", "Seven-day average (kWh)"] + [
                day_name[int(weekday)]
                for weekday in fitted.named_steps["prep"].named_transformers_["weekday"].categories_[0][1:]
            ],
            "Weight": fitted.named_steps["model"].coef_.round(3),
        })
        st.dataframe(weights, hide_index=True, width="stretch")
        st.caption(f"Intercept: {fitted.named_steps['model'].intercept_:.3f} kWh. Weekday weights are offsets from Monday.")
        st.subheader("Regression scores")
        test_scores = bundle["results"].query("Split == 'Test'").drop(columns="Split")
        st.dataframe(test_scores.round({"MAE_kWh": 2, "RMSE_kWh": 2, "R2": 3}),
                     hide_index=True, width="stretch")
        st.caption(
            "MAE is average absolute error; RMSE penalizes larger misses more. Both are in kWh "
            "and lower is better. R² measures fit relative to a mean-only reference; it is not percent accuracy."
        )

    with demo_tab:
        st.subheader("Replay a held-out forecast")
        st.caption("Historical household data only. These are not live predictions.")
        demo = bundle["test_df"].set_index("date_Dplus1")
        date_key = st.selectbox("Forecast target date", demo.index.tolist(),
                                format_func=lambda date: date.strftime("%d %b %Y"), key="model_demo_date")
        row = demo.loc[date_key]
        outcome = test_rows.set_index("date_Dplus1").loc[date_key]
        first, second, third = st.columns(3)
        first.metric("Previous day (kWh)", f"{row['kwh_day_D']:.2f}")
        second.metric("Seven-day average (kWh)", f"{row['avg_7d']:.2f}")
        third.metric("Target weekday", row["weekday_next_name"])
        history = bundle["daily_full"].loc[row["date_D"] - pd.Timedelta(days=6):row["date_D"]]
        render_chart(alt.Chart(history.reset_index()).mark_bar(color=CHART_COLORS[0]).encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b")),
            y=alt.Y("complete_kwh:Q", title="Known usage (kWh)"),
            tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                     alt.Tooltip("complete_kwh:Q", title="kWh", format=".2f")],
        ), "Seven complete days available before the historical forecast")
        model_col, baseline_col = st.columns(2)
        model_col.metric("Model forecast (kWh)", f"{outcome['pred_lr']:.2f}", border=True)
        baseline_col.metric("Baseline forecast (kWh)", f"{outcome['pred_baseline']:.2f}", border=True)
        if st.toggle("Reveal actual usage", key=f"reveal_{date_key:%Y%m%d}"):
            st.metric("Actual usage (kWh)", f"{outcome['target_kwh']:.2f}")
            st.caption(f"Absolute model error: {abs(outcome['target_kwh'] - outcome['pred_lr']):.2f} kWh.")

    with matrix_tab:
        st.subheader("Did the forecast flag a high-usage day?")
        cutoff = float(training["target_kwh"].quantile(0.75))
        st.caption(
            f"High usage means at least {cutoff:.2f} kWh, the 75th percentile of training targets. "
            "The same cutoff is applied to actual and forecast kWh. This is a derived high-usage check, not a separate model."
        )
        method = st.segmented_control("Forecast method", ["Linear Regression", "Baseline"],
                                      default="Linear Regression", key="matrix_method")
        actual_high = test_rows["target_kwh"].ge(cutoff)
        predicted_high = test_rows["pred_baseline" if method == "Baseline" else "pred_lr"].ge(cutoff)
        tp = int((actual_high & predicted_high).sum())
        tn = int((~actual_high & ~predicted_high).sum())
        fp = int((~actual_high & predicted_high).sum())
        fn = int((actual_high & ~predicted_high).sum())
        matrix = pd.DataFrame({
            "Actual usage": ["Not high", "High"],
            "Predicted not high": [f"{tn} · TN", f"{fn} · FN"],
            "Predicted high": [f"{fp} · FP", f"{tp} · TP"],
        })
        st.dataframe(matrix, hide_index=True, width="stretch")
        accuracy_col, recall_col = st.columns(2)
        accuracy_col.metric("High-usage classification accuracy", f"{(tp + tn) / len(test_rows):.1%}",
                            help="Correct high and not-high labels divided by all held-out test dates.")
        recall_col.metric("High days detected", f"{tp} of {tp + fn}",
                          help="True positives out of all actual high-usage test days.")
        st.caption(f"Always predicting “not high” on these dates gives {(tn + fp) / len(test_rows):.1%} accuracy "
                   "but detects no high days.")
        st.caption("TP: high day flagged. TN: normal day left unflagged. FP: false alarm. FN: high day missed.")


def view_groups(bundle):
    st.header("Usage Groups")
    st.subheader("K-Means clustering")
    st.write(
        "K-Means sorts past days into groups of days that behaved in a "
        "similar way. These groups describe **past usage only**. They do "
        "not identify appliances, and they do not change the forecast."
    )
    if not bundle["available"]:
        missing_data_message()
        return
    cluster_df = bundle["cluster_df"]
    summary = bundle["group_summary"]
    st.caption("K-Means groups days by daily kWh and evening share. Both features are scaled before fitting. "
               "The selected K has the highest silhouette score among 2–5 groups.")
    st.subheader("Silhouette scores — higher is better (up to 1)")
    sil = bundle["silhouette_df"].copy()
    sil["Silhouette score"] = sil["Silhouette score"].round(3)
    st.dataframe(sil, width="stretch")
    st.write(
        f"Selected number of groups: **K = {bundle['chosen_k']}** "
        f"(highest silhouette score: "
        f"{float(sil.loc[sil['K (groups)'] == bundle['chosen_k'], 'Silhouette score'].iloc[0]):.3f}). "
        "The groups summarize differences in typical usage; the boundaries "
        "are not sharp."
    )

    st.subheader("Daily kWh against evening-use percentage")
    points = cluster_df.reset_index()
    scatter = alt.Chart(points).mark_circle(size=40, opacity=0.65).encode(
        x=alt.X("total_kwh:Q", title="Daily use (kWh)"),
        y=alt.Y("evening_pct:Q", title="Evening share (%)"),
        color=alt.Color("group_label:N", legend=None,
                        scale=alt.Scale(domain=summary["group_label"].tolist(),
                                        range=list(CHART_COLORS[:len(summary)]))),
        tooltip=[alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                 alt.Tooltip("group_label:N", title="Group"),
                 alt.Tooltip("total_kwh:Q", title="Daily kWh", format=".2f"),
                 alt.Tooltip("evening_pct:Q", title="Evening %", format=".1f")],
    )
    centres = alt.Chart(summary.reset_index()).mark_point(
        shape="diamond", filled=True, color="#172C35", stroke="white", size=155,
    ).encode(x="centre_total_kwh:Q", y="centre_evening_pct:Q",
             tooltip=[alt.Tooltip("group_label:N", title="Group centre")])
    render_chart((scatter + centres).interactive(), "K-Means groups by daily usage and evening share")
    st.caption("Each dot is one day. Diamonds mark the cluster centres.")

    st.subheader("What each group means")
    table = summary[["group_label", "days", "typical_kwh", "mean_kwh",
                     "typical_evening_pct", "mean_evening_pct"]].copy()
    table.columns = ["Group", "Days", "Typical kWh (median)", "Mean kWh",
                     "Typical evening % (median)", "Mean evening %"]
    table["Typical kWh (median)"] = table["Typical kWh (median)"].round(2)
    table["Mean kWh"] = table["Mean kWh"].round(2)
    table["Typical evening % (median)"] = table["Typical evening % (median)"].round(1)
    table["Mean evening %"] = table["Mean evening %"].round(1)
    st.dataframe(table, width="stretch")
    st.write(
        f"Groups are based on {len(cluster_df):,} complete days. "
        f"{bundle['n_cluster_excluded']} complete days were excluded because "
        "their evening percentage could not be calculated. Group names "
        "describe amounts and timing only — for example, 'evening-heavy' "
        "only means more electricity was used in the evening."
    )


def view_cost(bundle):
    st.header("Estimated Energy Cost")
    st.write(
        "Price one day's electricity at a flat rate. This is an **energy-charge "
        "estimate only** — it is not an actual bill. It excludes taxes, fixed "
        "fees, tariff slabs, and adjustments."
    )
    tariff = st.number_input(
        "Flat tariff (PKR per kWh)",
        min_value=0.0,
        value=30.0,
        step=1.0,
        help="Illustrative default of PKR 30 per kWh — not an official rate. Zero is allowed.",
    )
    if tariff is None or not math.isfinite(float(tariff)) or float(tariff) < 0:
        st.error("The tariff must be zero or more. Please enter a valid rate.")
        return
    tariff = float(tariff)
    st.write(f"Rate in use: **PKR {tariff:.2f} per kWh** (illustrative, not official).")
    if not bundle["available"]:
        missing_data_message()
        return

    choice = st.radio(
        "Price what?",
        ["A complete historical day", "A held-out model prediction"],
        key="cost_source",
    )
    if choice == "A complete historical day":
        default_day = bundle["example_a"]["date"].date()
        daily = bundle["daily_full"]
        chosen = st.date_input(
            "Select a complete historical day",
            value=default_day,
            min_value=daily.index.min().date(),
            max_value=daily.index.max().date(),
            help="Defaults to the median complete day — the same day as the notebook's Example A.",
        )
        kwh, reason = get_complete_day_kwh(bundle, chosen)
        if kwh is None:
            st.warning(reason + " No estimate is available for this day.")
            return
        label = "Measured use"
        date_label = chosen
        actual_note = ""
    else:
        st.info(
            "This is a **historical test prediction** from the forecast test, "
            "not a live forecast for tomorrow. The charge is based on the "
            "model's predicted use."
        )
        test_results = bundle["test_results"]
        options = test_results["date_Dplus1"].dt.date.tolist()
        chosen = st.selectbox(
            "Select a held-out test date",
            options,
            index=0,
            help="Defaults to the first held-out test date — the same prediction as the notebook's Example B.",
        )
        row = test_results[test_results["date_Dplus1"].dt.date == chosen].iloc[0]
        kwh = float(row["pred_lr"])
        date_label = chosen
        label = "Predicted use"
        actual_note = f"Actual use that day was {float(row['target_kwh']):.2f} kWh (for comparison only)."

    try:
        cost = estimate_cost(kwh, tariff)
    except ValueError as e:
        st.error(f"No estimate is available: {e}")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Date", str(date_label))
    c2.metric(f"{label} (kWh)", f"{kwh:.2f}")
    c3.metric("Rate (PKR per kWh)", f"{tariff:.2f}")
    c4.metric("Energy charge (PKR)", f"{cost:,.2f}", border=True)
    if actual_note:
        st.write(actual_note)
    st.write(
        "The charge uses the full-precision usage and tariff values."
    )


def view_method(bundle):
    st.header("Data and Method")
    st.subheader("Dataset")
    st.write(
        "Individual Household Electric Power Consumption, from the "
        "UCI Machine Learning Repository."
    )
    st.link_button("Open the official UCI record", UCI_URL)
    st.write(
        "**This dataset represents one historical household in France.** "
        "It is a demo for one household — the results do not prove the "
        "model works for a new customer's home."
    )
    if bundle["available"]:
        daily = bundle["daily_full"]
        st.write(
            f"Date range in the file: **{daily.index.min().date()} to "
            f"{daily.index.max().date()}**. Minute readings loaded: "
            f"**{bundle['n_rows']:,}**. Complete days: **{bundle['n_complete']:,}**. "
            f"Excluded days: **{bundle['n_excluded']:,}**."
        )
        st.caption(
            "This run uses the "
            + bundle.get("data_source", "local data file")
            + ". The deployed app uses the compact daily file in "
            "`data/daily_electricity.csv`, generated from the official UCI "
            "data by `scripts/build_daily_data.py`; locally, the raw UCI "
            "minute file is used when it is present."
        )
    else:
        st.write("The dataset file is not loaded here — see the missing-file message in the other views for where to put it.")
        missing_data_message()

    st.subheader("How minute readings become daily kWh")
    st.write(
        "Each row is one minute. The important column, Global active power, "
        "is the average power during that minute, in kW. For each minute, "
        "kWh = kW ÷ 60, because one minute is 1/60 of an hour. All the "
        "minutes of one calendar day are then added up to give that day's "
        "total in kWh."
    )
    st.subheader("What was excluded, and why")
    st.write(
        "A day counts as complete only if it has all 1,440 minutes and no "
        "missing or negative power values. Incomplete or missing days are "
        "kept blank, never filled with zero — a blank day means 'we do not "
        "know that day', not '0 kWh'. Duplicate minutes are kept only once."
    )
    if bundle["available"]:
        st.write(
            f"In this file: {bundle['n_duplicates']} duplicate minutes, "
            f"{bundle['n_unreadable']} unreadable dates, and "
            f"{bundle['n_missing_power']:,} minutes with missing power. "
            f"That is why {bundle['n_excluded']} of "
            f"{len(bundle['daily_full'])} calendar days are excluded."
        )
    st.subheader("How the four milestones work")
    st.write(
        "**1. Daily table:** minute readings → one total per calendar day, "
        "complete days only.\n\n"
        "**2. Next-day forecast:** Linear Regression learns from today's total, "
        "the last 7 days' average, and tomorrow's weekday. It is trained on "
        "the earliest 70% of forecast rows, checked on the next 15%, and "
        "tested once on the final 15%, without shuffling. The baseline says "
        "tomorrow will use exactly what today used.\n\n"
        "**3. Usage groups:** K-Means groups complete days by total kWh and "
        "evening-use percentage (6 p.m. to midnight), after scaling both "
        "inputs. The groups describe past patterns only.\n\n"
        "**4. Estimated cost:** a flat tariff in PKR per kWh multiplied by "
        "the kWh for one day or one past prediction. Energy charge only — "
        "not a full bill."
    )


def view_research(bundle):
    st.header("Research & results", anchor=False)
    st.caption("UCI Individual Household Electric Power Consumption")
    if bundle["available"]:
        scores = bundle["results"].query("Split == 'Test'").set_index("Method")
        model = scores.loc["Linear Regression"]
        baseline = scores.loc["Baseline (tomorrow = today)"]
        test_dates = bundle["test_results"]["date_Dplus1"]
        with st.container(key="research_results"):
            st.subheader("Our daily forecast", anchor=False)
            st.caption(f"{len(test_dates)} held-out dates · {test_dates.min():%d %b %Y} to {test_dates.max():%d %b %Y}")
            model_col, baseline_col, variance_col = st.columns(3)
            model_col.metric("Linear Regression MAE", f"{model.MAE_kWh:.2f} kWh", border=True)
            baseline_col.metric("Baseline MAE", f"{baseline.MAE_kWh:.2f} kWh", border=True)
            variance_col.metric("Linear Regression R²", f"{model.R2:.3f}", border=True)
            st.caption("Baseline: tomorrow equals today. These results are for one historical household.")
            report = results_markdown(bundle, UCI_URL)
            st.download_button("Download results summary", report, "household-energy-results.md",
                               mime="text/markdown", icon=":material/download:", key="download_research")
            with st.expander("Copy results as text"):
                st.code(report, language=None)
    else:
        st.info("Local results are unavailable until the UCI dataset is loaded. External results are listed below.")

    st.subheader("Other projects using the same data", anchor=False)
    st.caption("Source-reported results, not reproduced here. Hourly targets, units, and splits differ from our daily test; these scores are not a ranking.")
    for index, (column, source) in enumerate(zip(st.columns(2), BENCHMARKS)):
        with column:
            with st.container(border=True, key=f"research_source_{index}"):
                st.caption(source["attribution"])
                st.markdown(f"**{source['title']}**")
                st.metric("Reported error", source["metrics"])
                st.write(source["setup"])
                st.caption(source["detail"])
                st.link_button("View original source", source["url"], icon=":material/open_in_new:")


def main():
    st.html(Path(__file__).with_name("dashboard_motion.css"))
    with st.container(key="dashboard_heading", gap="xxsmall"):
        st.caption(":material/electric_bolt: **Household Energy**")
        st.title("Smart Electricity Consumption", anchor=False)
    file_signature = None
    for candidate in (DATA_PATH, COMPACT_DATA_PATH):
        try:
            stats = candidate.stat()
            file_signature = (str(candidate), stats.st_mtime_ns, stats.st_size)
            break
        except FileNotFoundError:
            continue
    bundle = get_bundle(file_signature)
    with st.sidebar:
        st.subheader("Energy dashboard", anchor=False)
        view = st.session_state.get("active_view", VIEWS[0])
        with st.container(key="sidebar_navigation", gap="xxsmall"):
            for index, name in enumerate(VIEWS):
                if st.button(name, key=f"sidebar_view_{index}", icon=f":material/{VIEW_ICONS[name]}:",
                             type="primary" if name == view else "tertiary", width="stretch"):
                    st.session_state["active_view"] = name
                    st.rerun()
        st.divider()
        if bundle["available"]:
            st.badge("UCI dataset loaded", icon=":material/check_circle:", color="green")
        else:
            st.warning("Dataset not found — see Data and Method for where to put it.")

    views = (view_overview, view_manual_forecast, view_forecast, view_model_lab, view_groups,
             view_cost, view_method, view_research)
    views[VIEWS.index(view)](bundle)


if __name__ == "__main__":
    main()
