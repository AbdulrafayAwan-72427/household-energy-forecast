<div align="center">

# ⚡ Household Energy

### Smart Electricity Consumption Analysis and Next-Day Prediction Using Machine Learning

Estimate tomorrow's household electricity use in **kWh** — and the estimated
charge in **rupees** — from recent daily meter readings.

[![Live App](https://img.shields.io/badge/▶_Live_App-Streamlit-08746B?style=for-the-badge)](https://household-energy-forecast.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.12-2464A4?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-AC592E?style=for-the-badge)](LICENSE)

**[Open the live dashboard →](https://household-energy-forecast.streamlit.app/)**

</div>

![Overview and Usage History](assets/screenshots/overview.png)

---

## ✨ Highlights

| Highlight | Detail |
|---|---|
| 📅 **1,358 complete days** | Daily totals built from 2,075,259 minute readings (Dec 2006 – Nov 2010) |
| 🔮 **Next-day forecast** | Linear Regression MAE **4.01 kWh** vs **4.30 kWh** for the "tomorrow equals today" baseline |
| 🧪 **Honest test** | Chronological holdout — 137 test dates the model had never seen, no shuffling |
| 👥 **Usage groups** | K-Means finds **3 groups** of days by total use and evening share |
| 🧮 **Meter + rupees** | Enter your own readings; estimated **kWh** and estimated **Rs charge** are shown separately |

> Example: **12.50 kWh at Rs 30/kWh → Rs 375.00** estimated energy charge.

---

## 🖥️ The dashboard

Eight views, opening straight onto the data:

| View | What it shows |
|---|---|
| **Overview and Usage History** | Daily usage chart, date filter, downloadable daily totals |
| **My Meter Forecast** | Your completed readings → estimated usage (kWh) and charge (Rs), separately |
| **Forecast Evaluation** | Historical Forecast Test: actual vs model vs baseline on held-out dates |
| **Model Lab** | How Linear Regression learns, replay a forecast, high-usage decision check |
| **Usage Groups** | K-Means groups by daily kWh and evening-use percentage |
| **Estimated Energy Cost** | Price one day at a flat tariff (energy charge only, not a full bill) |
| **Data and Method** | Dataset, exclusions, and how minute readings become daily kWh |
| **Research & Results** | Downloadable results summary and other projects using the same data |

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/model-lab.png" alt="Model Lab"></td>
    <td width="50%"><img src="assets/screenshots/my-meter-forecast.png" alt="My Meter Forecast"></td>
  </tr>
  <tr>
    <td align="center"><b>Model Lab</b></td>
    <td align="center"><b>My Meter Forecast</b></td>
  </tr>
</table>

---

## 📊 Results

Chronological split by target date — train 636 days, validation 136 days,
test **137 days** (9 May – 25 Nov 2010):

| Method | MAE (kWh) ↓ | RMSE (kWh) ↓ | R² |
|---|---:|---:|---:|
| **Linear Regression** | **4.01** | **5.63** | **0.455** |
| Baseline (tomorrow = today) | 4.30 | 6.31 | 0.315 |

The model predicts tomorrow's total from today's total, the last 7 days'
average, and tomorrow's weekday. K-Means groups describe past patterns only —
they do not identify appliances and do not change the forecast.

> ⚠️ These are historical results for **one household**. They are not
> validated accuracy for a new home.

---

## 🚀 Run locally

Python **3.12** is used for deployment.

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

No dataset upload is needed — the app uses the compact daily file in
`data/daily_electricity.csv`. If you place the raw UCI minute file at
`data/household_power_consumption.txt`, the app uses that instead, and the
notebook `electricity_forecast.ipynb` can be run top to bottom.

---

## 🗂️ Data and credit

Dataset: **[Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)**,
UCI Machine Learning Repository — one historical household in France, minute
readings from December 2006 to November 2010. Please credit UCI and the
dataset creators when reusing it.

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

---

## 📁 Project files

| File | Purpose |
|---|---|
| `app.py` | Streamlit dashboard (entry point) |
| `pfai_analysis.py` | Analysis shared by the dashboard |
| `research_benchmarks.py` | Source-reported external results and downloadable summary |
| `dashboard_motion.css` | Dashboard styling |
| `electricity_forecast.ipynb` | Reproducible step-by-step analysis |
| `scripts/build_daily_data.py` | Builds the compact daily data file |
| `data/daily_electricity.csv` | Compact daily data generated from the UCI dataset |
| `data/dataset_metadata.json` | Dataset attribution and diagnostics |

---

## 📜 License

This project is released under the **[MIT License](LICENSE)**.

You are welcome to use, copy, modify and share this project — **but credit is
required**: the copyright notice **"Copyright (c) 2026 Abdul Rafay Awan"** and
the license notice must be included in all copies or substantial portions of
the software. Please also link back to this repository when you build on it.

The MIT License covers this project's code and documentation. The UCI dataset
remains under its own terms — credit UCI and the dataset creators for the data.

<div align="center">

Made by **Abdul Rafay Awan** · [Live app](https://household-energy-forecast.streamlit.app/) · [GitHub](https://github.com/AbdulrafayAwan-72427/household-energy-forecast)

</div>
