# EU Inflation Analyser

Analysis of European inflation trends using HICP data from the Eurostat REST API, ccovering 12 EU economies plus the EU27 average, from 2015 to present. Includes summary statistics, 6-month trend detection, and a 12-month linear regression forecast per country, with an interactive HTML dashboard.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Data Source](https://img.shields.io/badge/Data-Eurostat%20API-003399?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## Overview

The HICP (Harmonised Index of Consumer Prices) is the standardised inflation measure used by the European Central Bank to set interest rate policy. This project pulls the monthly annual rate of change (`prc_hicp_manr`) for 12 economies, computes summary statistics, and generates a 12-month forecast using OLS linear regression trained on a trailing 36-month window.

Countries: Germany, France, Spain, Italy, Poland, Netherlands, Ireland, 
Sweden, Portugal, Switzerland, Hungary, Greece — plus the EU27 average.

---

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Fetch live data from Eurostat and generate data.json
python3 inflation_analysis.py

# Serve the dashboard locally
python3 -m http.server 8080
# then open http://localhost:8080/dashboard.html
```

Note: open the dashboard via the local server rather than directly from the file system — browsers block fetch() requests on file:// URLs.

---

## Project structure

```
eu-inflation-analyser/
├── inflation_analysis.py   # data ingestion, analysis, forecasting, export
├── dashboard.html          # interactive visualisation (self-contained)
├── data.json               # generated output — refresh by re-running the script
├── requirements.txt
└── README.md
```

---

## Methodology

**Data ingestion**

Eurostat returns SDMX-JSON — a compact format where values are stored as a flat dict keyed by a position integer rather than labelled directly. The script decodes this by reversing the dimension index maps and reconstructing each record using the formula `(geo_position × n_time_periods) + time_position`.

**Summary statistics**

Per country: latest rate, all-time peak and the date it occurred, period average since 2015, and current trend direction. Trend is determined by fitting a regression line to the last 6 months and reading the slope — positive above 0.1 is rising, negative below -0.1 is falling.

**Forecasting**

OLS linear regression via scikit-learn, trained on the trailing 36 months of data per country. The confidence band is ±1 standard deviation of in-sample residuals. This is a deliberately simple model — it assumes the recent trend continues linearly, which is a known limitation. It does not account for structural breaks, monetary policy shifts, or external shocks. Future iterations will explore ARIMA and Prophet for more robust time series modelling.

---

## Sample output

```
EU Inflation Analyser

Fetching HICP data from Eurostat...
Fetched 840 records | 7 countries | Jan 2015 to Dec 2025

Summary statistics:

      Country  Latest Rate (%)  Peak Rate (%)  Peak Date  Period Average (%)  Current Trend
       Poland             4.90          15.50   Feb 2023                4.12       ↓ Falling
        Spain             2.80          10.80   Jul 2022                2.41       ↑ Rising
   EU Average             2.40           9.20   Oct 2022                2.35       → Stable
  Netherlands             3.10          17.10   Sep 2022                2.48       ↑ Rising
      Germany             2.10          10.40   Oct 2022                2.28       ↓ Falling
        Italy             1.60          11.80   Oct 2022                1.83       ↓ Falling
       France             1.50           7.30   Feb 2023                1.68       ↓ Falling
```

---

## Planned extensions

- ARIMA / Prophet forecasting to handle non-linear trends and seasonality
- Additional HICP sub-categories (energy, food, services, housing)
- Correlation analysis against unemployment and GDP growth data
- Expanded country coverage across all EU member states

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| requests | >=2.31 | Eurostat API calls |
| pandas | >=2.0 | data manipulation |
| numpy | >=1.24 | numerical operations |
| scikit-learn | >=1.3 | linear regression |

Data: [Eurostat](https://ec.europa.eu/eurostat) — free reuse with attribution.
