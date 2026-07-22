"""
COM7020 - Big Data and Cloud Computing
Proof of Concept: Smart Meter Energy Analytics for MetroEnergy Solutions (MES)

Dataset : "Smart Meters in London" (Kaggle) - daily_dataset blocks,
          household information, and Darksky daily weather.
Purpose : Demonstrates one component of the proposed MES big data
          architecture - the batch analytics & forecasting layer:
            1. Automated ingestion of fragmented vendor files (112 CSV blocks)
            2. Data cleaning / standardisation
            3. Energy usage trend & seasonal analysis
            4. Peak demand prediction using machine learning
            5. Visualisation outputs for dashboards / reporting

Run:  python mes_energy_poc.py
Outputs are written to ./outputs/
"""

import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------------------- config ----
DATA_DIR = os.environ.get("MES_DATA_DIR", "./data")
DAILY_DIR = os.path.join(DATA_DIR, "daily_dataset")
HOUSEHOLDS = os.path.join(DATA_DIR, "informations_households.csv")
WEATHER = os.path.join(DATA_DIR, "weather_daily_darksky.csv")
OUT = "./outputs"
os.makedirs(OUT, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 120


# ==================================================== 1. AUTOMATED INGESTION
def ingest_daily_blocks() -> pd.DataFrame:
    """Simulates an automated ingestion pipeline: MES receives data in
    fragmented, vendor-specific files. Here 112 block CSVs are merged
    into a single standardised table."""
    files = sorted(glob.glob(os.path.join(DAILY_DIR, "block_*.csv")))
    print(f"[INGEST] Found {len(files)} raw block files")
    frames = []
    for f in files:
        df = pd.read_csv(f, usecols=["LCLid", "day", "energy_sum"])
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    print(f"[INGEST] Combined records: {len(data):,}")
    return data


# ======================================================== 2. DATA CLEANING
def clean(data: pd.DataFrame) -> pd.DataFrame:
    """Standardises formats and removes invalid readings - equivalent to
    the validation stage of the MES ingestion pipeline."""
    before = len(data)
    data["day"] = pd.to_datetime(data["day"], errors="coerce")
    data["energy_sum"] = pd.to_numeric(data["energy_sum"], errors="coerce")
    data = data.dropna(subset=["day", "energy_sum"])
    data = data[data["energy_sum"] >= 0]                     # sensor errors
    data = data.drop_duplicates(subset=["LCLid", "day"])     # duplicate feeds
    print(f"[CLEAN ] Removed {before - len(data):,} invalid/duplicate rows "
          f"({len(data):,} remain)")
    return data


def load_weather() -> pd.DataFrame:
    w = pd.read_csv(WEATHER)
    w["day"] = pd.to_datetime(w["time"]).dt.normalize()
    w = (w[["day", "temperatureMax", "temperatureMin", "humidity",
            "windSpeed", "cloudCover"]]
         .groupby("day").mean().reset_index())
    w["temp_avg"] = (w["temperatureMax"] + w["temperatureMin"]) / 2
    return w


def load_households() -> pd.DataFrame:
    h = pd.read_csv(HOUSEHOLDS)
    return h[["LCLid", "stdorToU", "Acorn_grouped"]]


# ============================================== 3. TRENDS & SEASONALITY
def aggregate_daily(data: pd.DataFrame) -> pd.DataFrame:
    daily = (data.groupby("day")
             .agg(total_kwh=("energy_sum", "sum"),
                  avg_kwh=("energy_sum", "mean"),
                  households=("LCLid", "nunique"))
             .reset_index())
    # keep the well-populated period only
    daily = daily[(daily["households"] >= 1000) & (daily["avg_kwh"] > 2)]  # drop partial-coverage days
    return daily


def plot_trend(daily: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(daily["day"], daily["avg_kwh"], lw=0.8, color="#1f77b4")
    ax.plot(daily["day"],
            daily["avg_kwh"].rolling(30, center=True).mean(),
            lw=2.2, color="crimson", label="30-day rolling mean")
    ax.set(title="Average Daily Household Consumption (London Smart Meters)",
           xlabel="Date", ylabel="kWh per household")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_daily_trend.png")
    plt.close(fig)


def plot_seasonality(daily: pd.DataFrame):
    d = daily.copy()
    d["month"] = d["day"].dt.month
    d["weekday"] = d["day"].dt.day_name()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.boxplot(data=d, x="month", y="avg_kwh", ax=axes[0],
                color="#4c9be8", fliersize=1)
    axes[0].set(title="Monthly Seasonality", xlabel="Month",
                ylabel="kWh per household")
    order = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
    sns.barplot(data=d, x="weekday", y="avg_kwh", order=order,
                ax=axes[1], color="#66c2a5", errorbar="sd")
    axes[1].set(title="Weekly Pattern", xlabel="", ylabel="kWh per household")
    axes[1].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_seasonality.png")
    plt.close(fig)


def plot_weather_relation(daily: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.scatterplot(data=daily, x="temp_avg", y="avg_kwh",
                    s=14, alpha=0.5, ax=ax, color="#1f77b4")
    sns.regplot(data=daily, x="temp_avg", y="avg_kwh", scatter=False,
                order=2, ax=ax, color="crimson")
    r = daily["temp_avg"].corr(daily["avg_kwh"])
    ax.set(title=f"Consumption vs Temperature (r = {r:.2f})",
           xlabel="Average temperature (°C)", ylabel="kWh per household")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_temperature.png")
    plt.close(fig)


def plot_segments(data: pd.DataFrame, households: pd.DataFrame):
    merged = data.merge(households, on="LCLid", how="left")
    seg = (merged.groupby("Acorn_grouped")["energy_sum"]
           .mean().sort_values(ascending=False).reset_index())
    seg = seg[seg["Acorn_grouped"].isin(["Affluent", "Comfortable",
                                         "Adversity"])]
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=seg, x="Acorn_grouped", y="energy_sum",
                hue="Acorn_grouped", legend=False, palette="viridis", ax=ax)
    ax.set(title="Average Daily Consumption by Customer Segment (ACORN)",
           xlabel="", ylabel="kWh per household per day")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_segments.png")
    plt.close(fig)


# ============================================ 4. PEAK DEMAND PREDICTION
def forecast_peak_demand(daily: pd.DataFrame):
    """Predicts next-day average household demand from calendar features,
    weather and lagged consumption - a simplified version of the
    forecasting service in the proposed MES architecture."""
    d = daily.sort_values("day").copy()
    d["month"] = d["day"].dt.month
    d["dayofweek"] = d["day"].dt.dayofweek
    d["is_weekend"] = (d["dayofweek"] >= 5).astype(int)
    for lag in (1, 7):
        d[f"lag_{lag}"] = d["avg_kwh"].shift(lag)
    d["roll7"] = d["avg_kwh"].shift(1).rolling(7).mean()
    d = d.dropna()

    features = ["month", "dayofweek", "is_weekend", "temp_avg",
                "humidity", "windSpeed", "cloudCover",
                "lag_1", "lag_7", "roll7"]
    X, y = d[features], d["avg_kwh"]

    split = int(len(d) * 0.8)                       # chronological split
    model = RandomForestRegressor(n_estimators=300, random_state=42,
                                  n_jobs=-1)
    model.fit(X.iloc[:split], y.iloc[:split])
    pred = model.predict(X.iloc[split:])
    actual = y.iloc[split:]

    mae = mean_absolute_error(actual, pred)
    mape = np.mean(np.abs((actual - pred) / actual)) * 100
    r2 = r2_score(actual, pred)
    print(f"[MODEL ] MAE={mae:.3f} kWh  MAPE={mape:.2f}%  R2={r2:.3f}")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    days = d["day"].iloc[split:]
    ax.plot(days, actual, label="Actual", lw=1.6)
    ax.plot(days, pred, label="Predicted", lw=1.6, ls="--", color="crimson")
    ax.set(title=f"Next-Day Demand Forecast (Random Forest)  "
                 f"MAE={mae:.2f} kWh, MAPE={mape:.1f}%, R²={r2:.2f}",
           xlabel="Date", ylabel="Avg kWh per household")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_forecast.png")
    plt.close(fig)

    imp = (pd.Series(model.feature_importances_, index=features)
           .sort_values())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    imp.plot.barh(ax=ax, color="#4c9be8")
    ax.set(title="Forecast Model - Feature Importance")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig6_feature_importance.png")
    plt.close(fig)
    return mae, mape, r2


# ------------------------------------------------------------------- main --
def main():
    data = clean(ingest_daily_blocks())
    daily = aggregate_daily(data).merge(load_weather(), on="day", how="inner")
    daily.to_csv(f"{OUT}/processed_daily_summary.csv", index=False)

    print("[VIZ   ] Generating charts...")
    plot_trend(daily)
    plot_seasonality(daily)
    plot_weather_relation(daily)
    plot_segments(data, load_households())
    forecast_peak_demand(daily)
    print(f"[DONE  ] All outputs saved to {OUT}/")


if __name__ == "__main__":
    main()
