"""
forecast.py
------------
Recursive multi-step forecasting of future bed-occupancy rates.

Because lag/rolling features for future dates depend on values we haven't
observed yet, we forecast one day at a time and feed each prediction back
in as if it were observed history before computing the next day's features.

This module works with the "simple" feature set (target lags + rolling
stats + calendar features only - see features.build_simple_feature_table),
which keeps the recursion self-contained.
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import add_calendar_features, add_trend_index, LAGS, ROLLING_WINDOWS


def recursive_forecast(model, history_df, target_col, horizon=14, scaler=None):
    """
    Parameters
    ----------
    model : a fitted regressor with .predict()
    history_df : DataFrame with at least ['date', target_col], sorted by date,
                  containing enough history to compute the longest lag/rolling window
                  (>= max(LAGS, ROLLING_WINDOWS) days)
    target_col : name of the column being forecast (e.g. 'occupancy_rate')
    horizon : number of future days to forecast
    scaler : optional fitted StandardScaler (for linear models)

    Returns
    -------
    DataFrame with columns ['date', 'forecast'] for the `horizon` future days.
    """
    series = history_df[["date", target_col]].copy().reset_index(drop=True)
    series["date"] = pd.to_datetime(series["date"])
    last_date = series["date"].max()
    time_idx_start = len(series)

    forecasts = []
    for step in range(1, horizon + 1):
        future_date = last_date + pd.Timedelta(days=step)

        # Build one-row frame for the future date, then compute features
        # using the (growing) series that includes prior forecasts.
        row = pd.DataFrame({"date": [future_date], target_col: [np.nan]})
        extended = pd.concat([series, row], ignore_index=True)

        feat_row = add_calendar_features(extended)
        feat_row["time_idx"] = np.arange(len(feat_row))

        for lag in LAGS:
            feat_row[f"{target_col}_lag{lag}"] = feat_row[target_col].shift(lag)
        for w in ROLLING_WINDOWS:
            shifted = feat_row[target_col].shift(1)
            feat_row[f"{target_col}_roll_mean{w}"] = shifted.rolling(w).mean()
            feat_row[f"{target_col}_roll_std{w}"] = shifted.rolling(w).std()
            feat_row[f"{target_col}_roll_min{w}"] = shifted.rolling(w).min()
            feat_row[f"{target_col}_roll_max{w}"] = shifted.rolling(w).max()

        x_row = feat_row.iloc[[-1]].drop(columns=["date", target_col])
        if "is_holiday" not in x_row.columns:
            x_row["is_holiday"] = 0  # unknown for future dates; assume non-holiday
        x_row = x_row.fillna(0)  # safety net (std on first windows etc.)

        # align column order to what the model expects, if available
        if hasattr(model, "feature_names_in_"):
            x_row = x_row[model.feature_names_in_]

        if scaler is not None:
            pred = model.predict(scaler.transform(x_row))[0]
        else:
            pred = model.predict(x_row)[0]

        pred = float(np.clip(pred, 0.05, 0.999))
        forecasts.append({"date": future_date, "forecast": pred})

        # append the prediction to the growing series so the next step's
        # lag/rolling features can use it
        series = pd.concat([series, pd.DataFrame({"date": [future_date], target_col: [pred]})],
                            ignore_index=True)

    return pd.DataFrame(forecasts)
