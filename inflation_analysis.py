"""
EU Inflation Analyser
Author: Stein McGale
Data: Eurostat HICP monthly annual rates of change (prc_hicp_manr)
Source: https://ec.europa.eu/eurostat
"""

import requests
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import json
import warnings
warnings.filterwarnings("ignore")


# -- Configuration ------------------------------------------------------------

COUNTRIES = {
    "EU27_2020": "EU Average",
    "DE": "Germany",
    "FR": "France",
    "ES": "Spain",
    "IT": "Italy",
    "PL": "Poland",
    "NL": "Netherlands",
}

# CP00 = all items, RCH_A = annual rate of change
EUROSTAT_API = (
    "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
    "prc_hicp_manr"
    "?format=JSON"
    "&lang=EN"
    "&coicop=CP00"
    "&unit=RCH_A"
    "&{geo_params}"
    "&sinceTimePeriod=2015-01"
)


# -- Data fetching ------------------------------------------------------------

def fetch_eurostat_data(countries: dict) -> pd.DataFrame:
    """
    Fetch HICP data from the Eurostat REST API and return a tidy DataFrame.

    Eurostat returns SDMX-JSON — a compact format where values are stored
    as a flat dict keyed by a single integer that encodes position across
    all dimensions. We reverse the index maps to recover date and geo labels.

    Returns columns: date, country_code, country_name, inflation_rate
    """
    geo_params = "&".join([f"geo={code}" for code in countries.keys()])
    url = EUROSTAT_API.replace("{geo_params}", geo_params)

    print(f"Fetching HICP data from Eurostat...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    dimensions = data["dimension"]
    values = data["value"]

    time_index = dimensions["time"]["category"]["index"]
    geo_index  = dimensions["geo"]["category"]["index"]

    n_times = len(time_index)

    # Reverse: position -> label
    time_by_pos = {v: k for k, v in time_index.items()}
    geo_by_pos  = {v: k for k, v in geo_index.items()}

    # Flat index formula: (geo_pos * n_times) + time_pos
    records = []
    for flat_idx_str, rate in values.items():
        flat_idx = int(flat_idx_str)
        geo_pos  = flat_idx // n_times
        time_pos = flat_idx % n_times

        geo_code   = geo_by_pos.get(geo_pos)
        time_label = time_by_pos.get(time_pos)

        if geo_code and time_label and rate is not None:
            records.append({
                "date":           pd.to_datetime(time_label, format="%Y-%m"),
                "country_code":   geo_code,
                "country_name":   countries.get(geo_code, geo_code),
                "inflation_rate": float(rate),
            })

    df = pd.DataFrame(records).sort_values(["country_code", "date"]).reset_index(drop=True)
    print(f"Fetched {len(df)} records | {df['country_code'].nunique()} countries | "
          f"{df['date'].min().strftime('%b %Y')} to {df['date'].max().strftime('%b %Y')}")
    return df


# -- Analysis -----------------------------------------------------------------

def compute_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-country summary statistics:
    latest rate, all-time peak, period average, and 6-month trend direction.
    """
    summaries = []

    for code, name in COUNTRIES.items():
        country_df = df[df["country_code"] == code].copy()
        if country_df.empty:
            continue

        latest    = country_df.iloc[-1]["inflation_rate"]
        peak      = country_df["inflation_rate"].max()
        peak_date = country_df.loc[country_df["inflation_rate"].idxmax(), "date"]
        average   = country_df["inflation_rate"].mean()

        # Fit a line to the last 6 months — slope direction = trend
        recent = country_df.tail(6)
        if len(recent) >= 3:
            x     = np.arange(len(recent)).reshape(-1, 1)
            y     = recent["inflation_rate"].values
            slope = LinearRegression().fit(x, y).coef_[0]
            trend = "↑ Rising" if slope > 0.1 else ("↓ Falling" if slope < -0.1 else "→ Stable")
        else:
            trend = "N/A"

        summaries.append({
            "Country":            name,
            "Latest Rate (%)":    round(latest, 2),
            "Peak Rate (%)":      round(peak, 2),
            "Peak Date":          peak_date.strftime("%b %Y"),
            "Period Average (%)": round(average, 2),
            "Current Trend":      trend,
        })

    return pd.DataFrame(summaries).sort_values("Latest Rate (%)", ascending=False)


# -- Forecasting --------------------------------------------------------------

def forecast_inflation(df: pd.DataFrame, months_ahead: int = 12) -> pd.DataFrame:
    """
    Generate a 12-month linear regression forecast per country.

    Training window: trailing 36 months.
    Confidence band: +-1 std deviation of in-sample residuals.
    """
    all_forecasts = []

    for code, name in COUNTRIES.items():
        country_df = df[df["country_code"] == code].copy()
        if len(country_df) < 12:
            continue

        train_df = country_df.tail(36)

        x = np.arange(len(train_df)).reshape(-1, 1)
        y = train_df["inflation_rate"].values

        model = LinearRegression()
        model.fit(x, y)

        last_date    = country_df["date"].max()
        future_x     = np.arange(len(train_df), len(train_df) + months_ahead).reshape(-1, 1)
        future_dates = pd.date_range(
            start=last_date + pd.DateOffset(months=1),
            periods=months_ahead,
            freq="MS"
        )

        predictions = model.predict(future_x)
        std_error   = (y - model.predict(x)).std()

        for date, pred in zip(future_dates, predictions):
            all_forecasts.append({
                "date":         date,
                "country_code": code,
                "country_name": name,
                "forecast":     round(pred, 2),
                "lower_bound":  round(pred - std_error, 2),
                "upper_bound":  round(pred + std_error, 2),
                "is_forecast":  True,
            })

    return pd.DataFrame(all_forecasts)


# -- Export -------------------------------------------------------------------

def export_for_dashboard(df: pd.DataFrame, forecast_df: pd.DataFrame, summary_df: pd.DataFrame):
    """
    Serialise all outputs to data.json for the HTML dashboard.
    Dates are converted to strings (JSON has no native date type).
    """
    historical_json = [
        {
            "date":           row["date"].strftime("%Y-%m"),
            "country_code":   row["country_code"],
            "country_name":   row["country_name"],
            "inflation_rate": row["inflation_rate"],
            "is_forecast":    False,
        }
        for _, row in df.iterrows()
    ]

    forecast_json = [
        {
            "date":         row["date"].strftime("%Y-%m"),
            "country_code": row["country_code"],
            "country_name": row["country_name"],
            "forecast":     row["forecast"],
            "lower_bound":  row["lower_bound"],
            "upper_bound":  row["upper_bound"],
            "is_forecast":  True,
        }
        for _, row in forecast_df.iterrows()
    ]

    output = {
        "historical": historical_json,
        "forecast":   forecast_json,
        "summary":    summary_df.to_dict(orient="records"),
        "metadata": {
            "generated": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M UTC"),
            "source":    "Eurostat HICP (prc_hicp_manr)",
            "countries": list(COUNTRIES.values()),
        }
    }

    with open("data.json", "w") as f:
        json.dump(output, f, indent=2)

    print("Exported data.json")
    return output


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("EU Inflation Analyser\n" + "-" * 40)

    df = fetch_eurostat_data(COUNTRIES)

    print("\nSummary statistics:\n")
    summary_df = compute_summary_stats(df)
    print(summary_df.to_string(index=False))

    print("\nGenerating 12-month forecasts...")
    forecast_df = forecast_inflation(df, months_ahead=12)

    eu_forecast = forecast_df[forecast_df["country_code"] == "EU27_2020"][
        ["date", "forecast", "lower_bound", "upper_bound"]
    ]
    print("\nEU Average -- next 12 months:")
    print(eu_forecast.to_string(index=False))

    export_for_dashboard(df, forecast_df, summary_df)
    print("\nDone. Open dashboard.html to explore the results.")
