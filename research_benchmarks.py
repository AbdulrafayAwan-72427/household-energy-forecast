"""Source-reported results for other uses of the UCI household dataset."""

BENCHMARKS = (
    {
        "title": "Household energy forecasting with LSTM",
        "attribution": "Hyeon et al. · The Journal of Engineering · 2020",
        "setup": "Hourly energy series, last year held out. Best vanilla LSTM result uses a 72-hour input window.",
        "metrics": "4.4776 RMSE",
        "detail": "Reported as mean sliding-window RMSE (Table 1); not daily-total RMSE in kWh.",
        "url": "https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/joe.2019.1219",
    },
    {
        "title": "Hourly household power forecast",
        "attribution": "anga-as · Public GitHub project",
        "setup": "One-hour-ahead mean active power, with a chronological holdout.",
        "metrics": "0.3274 kW MAE",
        "detail": "Saved example: Random Forest RMSE 0.4814 kW. Linear Regression MAE 0.3472 kW.",
        "url": "https://github.com/anga-as/kw-hourly-forecast#saved-example-results",
    },
)


def results_markdown(bundle, dataset_url):
    scores = bundle["results"].query("Split == 'Test'").set_index("Method")
    model = scores.loc["Linear Regression"]
    baseline = scores.loc["Baseline (tomorrow = today)"]
    dates = bundle["test_results"]["date_Dplus1"]
    return (
        "# Smart Electricity Consumption\n\n"
        "Abdul Rafay Awan\n\n"
        f"Dataset: [UCI Individual Household Electric Power Consumption]({dataset_url}).\n\n"
        "Task: predict one household's next-day total electricity use in kWh. "
        f"The chronological holdout contains {len(dates)} dates "
        f"({dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}).\n\n"
        "| Method | MAE (kWh) | RMSE (kWh) | R² |\n"
        "|---|---:|---:|---:|\n"
        f"| Linear Regression | {model.MAE_kWh:.2f} | {model.RMSE_kWh:.2f} | {model.R2:.3f} |\n"
        f"| Tomorrow equals today | {baseline.MAE_kWh:.2f} | {baseline.RMSE_kWh:.2f} | {baseline.R2:.3f} |\n\n"
        f"Baseline MAE minus model MAE: {baseline.MAE_kWh - model.MAE_kWh:+.2f} kWh on the same dates.\n\n"
        "These are historical results for one household, not validated accuracy for new homes. "
        "Hourly studies on the same dataset are not directly comparable with this daily-total forecast. "
        "This summary contains no manually entered meter readings.\n"
    )
