# Household Energy

Smart Electricity Consumption Analysis and Next-Day Prediction Using Machine Learning.

Household Energy estimates a household's next-day total electricity use in kWh
from recent daily totals. It also groups past days with K-Means and shows an
illustrative energy-charge estimate at a flat tariff.

![Overview and Usage History](assets/screenshots/overview.png)

![Model Lab](assets/screenshots/model-lab.png)

![My Meter Forecast](assets/screenshots/my-meter-forecast.png)

## What the dashboard shows

Eight views: Overview and Usage History, My Meter Forecast, Forecast
Evaluation, Model Lab, Usage Groups, Estimated Energy Cost, Data and Method,
and Research & Results.

- **My Meter Forecast** turns completed meter readings into daily totals and
  shows the estimated usage in kWh and the estimated charge in rupees
  separately (for example, 12.50 kWh at Rs 30/kWh is Rs 375.00).
- **Forecast Evaluation and Model Lab** replay a chronological held-out test:
  Linear Regression MAE 4.01 kWh vs 4.30 kWh for the "tomorrow equals today"
  baseline on 137 test dates, with 1,358 complete days in the daily table.
- **Usage Groups** shows three K-Means groups. They describe past patterns
  only, do not identify appliances, and do not change the forecast.
- **Estimated Energy Cost** is an energy-charge estimate only. It excludes
  taxes, fixed fees, tariff slabs and adjustments, and is not a full bill.

These are historical results for one household, not validated accuracy for a
new home.

## Run locally

Python 3.12 is used for deployment.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

No dataset upload is needed. The app uses the compact daily file in
`data/daily_electricity.csv`. If you place the raw UCI minute file at
`data/household_power_consumption.txt`, the app uses that instead and the
notebook `electricity_forecast.ipynb` can be run top to bottom.

## Data and credit

Dataset: **Individual Household Electric Power Consumption**, UCI Machine
Learning Repository:
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The data represents one historical household in France, with minute readings
from December 2006 to November 2010. Please credit UCI and the dataset
creators when reusing it.

The 127 MB raw minute file is not included in this repository. The compact
file `data/daily_electricity.csv` (one row per calendar day, with daily
completeness and evening usage) was generated from the official UCI data.
To regenerate it after downloading the raw file into `data/`:

```bash
python scripts/build_daily_data.py
```

Each minute contributes `Global_active_power` (kW) / 60 kWh. A day is
complete only with all 1,440 minutes and no missing or negative power.
Missing days stay blank, never zero.

## Project files

- `app.py` — Streamlit dashboard (entry point)
- `pfai_analysis.py` — analysis shared by the dashboard
- `research_benchmarks.py` — source-reported external results and the
  downloadable results summary
- `dashboard_motion.css` — dashboard styling
- `electricity_forecast.ipynb` — reproducible step-by-step analysis
- `scripts/build_daily_data.py` — builds the compact daily data file
- `data/daily_electricity.csv` and `data/dataset_metadata.json` — compact
  daily data generated from the UCI dataset, with attribution metadata
