"""
features.py
------------
Feature engineering utilities for the hospital bed-occupancy forecasting
project. Produces a model-ready table with:

    - Lag features (occupancy_rate, admissions, discharges at t-1..t-28)
    - Rolling window statistics (mean / std / min / max)
    - Calendar features (day-of-week, month, weekend/holiday flags,
      cyclical sin/cos encodings)
    - A simple linear time-trend index

The function operates on a single-department time series (one row per day)
and is designed to be applied independently to ICU and General Ward data.
"""

import numpy as np
import pandas as pd

LAGS = [1, 2, 3, 7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]


def add_calendar_features(df, date_col="date"):
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["day_of_week_num"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["day_of_year"] = dt.dt.dayofyear
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)

    # cyclical encodings so the model understands "Sunday is close to Monday"
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week_num"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week_num"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def add_lag_and_rolling_features(df, cols, lags=LAGS, windows=ROLLING_WINDOWS):
    df = df.copy()
    for col in cols:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
        for w in windows:
            # shift(1) first so the window never sees the current day's value
            shifted = df[col].shift(1)
            df[f"{col}_roll_mean{w}"] = shifted.rolling(w).mean()
            df[f"{col}_roll_std{w}"] = shifted.rolling(w).std()
            df[f"{col}_roll_min{w}"] = shifted.rolling(w).min()
            df[f"{col}_roll_max{w}"] = shifted.rolling(w).max()
    return df


def add_trend_index(df):
    df = df.copy()
    df["time_idx"] = np.arange(len(df))
    return df


def build_feature_table(dept_df, target_col="occupancy_rate",
                         extra_cols=("admissions", "discharges")):
    """
    Build the full feature table for a single department.

    Parameters
    ----------
    dept_df : DataFrame, sorted by date, single department
    target_col : column to forecast
    extra_cols : additional numeric columns to lag/roll (besides target)

    Returns
    -------
    DataFrame with engineered features + target column, NaNs (from
    lag/rolling warm-up) dropped.
    """
    df = dept_df.sort_values("date").reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_trend_index(df)

    lag_cols = [target_col] + [c for c in extra_cols if c in df.columns]
    df = add_lag_and_rolling_features(df, lag_cols)

    # keep holiday flag if present
    keep_meta = ["date", "department", target_col, "is_holiday"]
    feature_cols = [c for c in df.columns if c not in
                     ["department", "day_of_week", "total_beds", "available_beds",
                      "occupied_beds", "nurses_required", "nurses_on_duty",
                      "avg_length_of_stay_days"] + list(extra_cols)]
    # ensure target & date are present, drop raw extra_cols (only lagged versions used)
    feature_cols = list(dict.fromkeys(feature_cols))

    df = df[feature_cols]
    df = df.dropna().reset_index(drop=True)
    return df


def build_simple_feature_table(dept_df, target_col="occupancy_rate"):
    """
    A lighter-weight feature table using ONLY the target series + calendar
    features (no admissions/discharges). This is the table used for
    recursive multi-step *future* forecasting, since admissions/discharges
    for future dates are not known and would otherwise need their own
    forecasts.
    """
    df = dept_df.sort_values("date").reset_index(drop=True)
    df = add_calendar_features(df)
    df = add_trend_index(df)
    df = add_lag_and_rolling_features(df, [target_col])

    keep_cols = ["date", target_col, "is_holiday", "day_of_week_num", "month",
                  "day_of_year", "week_of_year", "is_weekend", "dow_sin", "dow_cos",
                  "month_sin", "month_cos", "doy_sin", "doy_cos", "time_idx"]
    keep_cols += [c for c in df.columns if c.startswith(f"{target_col}_lag")
                   or c.startswith(f"{target_col}_roll")]
    df = df[keep_cols].dropna().reset_index(drop=True)
    return df


if __name__ == "__main__":
    raw = pd.read_csv("data/raw/hospital_bed_occupancy.csv", parse_dates=["date"])
    for dept in raw["department"].unique():
        sub = raw[raw["department"] == dept]
        feat = build_feature_table(sub)
        out_path = f"data/processed/{dept.lower().replace(' ', '_')}_features.csv"
        feat.to_csv(out_path, index=False)
        print(dept, feat.shape, "->", out_path)
        print(feat.columns.tolist())
