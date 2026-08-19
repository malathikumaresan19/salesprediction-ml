"""
features.py
------------
Feature engineering for the sales dataset: turns a raw date + sales
series into a model-ready table with calendar features, lag features,
and rolling statistics.
"""

import pandas as pd


def load_data(path="data/sales_data.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def add_calendar_features(df):
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    return df


def add_lag_and_rolling_features(df, target="sales", lags=(1, 7, 14), windows=(7, 30)):
    df = df.copy()
    for lag in lags:
        df[f"{target}_lag_{lag}"] = df[target].shift(lag)
    for window in windows:
        df[f"{target}_rollmean_{window}"] = df[target].shift(1).rolling(window).mean()
        df[f"{target}_rollstd_{window}"] = df[target].shift(1).rolling(window).std()
    return df


def build_feature_table(path="data/sales_data.csv"):
    df = load_data(path)
    df = add_calendar_features(df)
    df = add_lag_and_rolling_features(df)
    df = df.dropna().reset_index(drop=True)  # drop rows with no lag history yet
    return df


FEATURE_COLUMNS = [
    "promo_spend", "year", "month", "day", "day_of_week", "day_of_year",
    "is_weekend", "week_of_year",
    "sales_lag_1", "sales_lag_7", "sales_lag_14",
    "sales_rollmean_7", "sales_rollstd_7",
    "sales_rollmean_30", "sales_rollstd_30",
]
TARGET_COLUMN = "sales"
