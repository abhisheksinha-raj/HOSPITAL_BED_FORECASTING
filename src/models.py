"""
models.py
---------
Model definitions, training, and evaluation utilities for the bed
occupancy forecasting project.

Models compared:
    1. Seasonal Naive          - y_hat(t) = y(t-7)   (last week, same weekday)
    2. Moving Average (7-day)  - y_hat(t) = mean(y[t-7:t])
    3. Ridge Regression        - linear model on engineered features
    4. Random Forest Regressor - non-linear ensemble (sklearn)
    5. Gradient Boosting Reg.  - boosted trees (sklearn, "XGBoost-style")

All models are evaluated on a chronological hold-out test set
(no shuffling - this is critical for time series!).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def mape(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    nonzero = y_true != 0
    return np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100


def evaluate(y_true, y_pred, name):
    return {
        "model": name,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE_%": mape(y_true, y_pred),
    }


# ----------------------------------------------------------------------
# Train / test split (chronological)
# ----------------------------------------------------------------------
def time_train_test_split(df, target_col, test_size=90, drop_cols=("date",)):
    """Split a feature table chronologically. Last `test_size` rows = test."""
    df = df.sort_values("date").reset_index(drop=True)
    train_df = df.iloc[:-test_size]
    test_df = df.iloc[-test_size:]

    feature_cols = [c for c in df.columns if c not in list(drop_cols) + [target_col]]

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    return X_train, y_train, X_test, y_test, train_df, test_df, feature_cols


# ----------------------------------------------------------------------
# Baseline models
# ----------------------------------------------------------------------
def seasonal_naive_predict(test_df, target_col, lag_col=None):
    """y_hat(t) = y(t-7). Requires the lag-7 column already present."""
    lag_col = lag_col or f"{target_col}_lag7"
    return test_df[lag_col].values


def moving_average_predict(test_df, target_col, window=7):
    col = f"{target_col}_roll_mean{window}"
    return test_df[col].values


# ----------------------------------------------------------------------
# ML models
# ----------------------------------------------------------------------
def train_ridge(X_train, y_train, alpha=1.0):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    model = Ridge(alpha=alpha, random_state=42)
    model.fit(X_scaled, y_train)
    return model, scaler


def train_random_forest(X_train, y_train, n_estimators=300, max_depth=8):
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        random_state=42, n_jobs=-1, min_samples_leaf=3,
    )
    model.fit(X_train, y_train)
    return model


def train_gradient_boosting(X_train, y_train, n_estimators=300, max_depth=3, learning_rate=0.05):
    model = GradientBoostingRegressor(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=learning_rate, random_state=42,
        subsample=0.9,
    )
    model.fit(X_train, y_train)
    return model


# ----------------------------------------------------------------------
# Full comparison pipeline for one department
# ----------------------------------------------------------------------
def run_model_comparison(feat_df, target_col="occupancy_rate", test_size=90):
    X_train, y_train, X_test, y_test, train_df, test_df, feature_cols = \
        time_train_test_split(feat_df, target_col, test_size=test_size)

    results = []
    predictions = {"date": test_df["date"].values, "actual": y_test.values}

    # 1. Seasonal naive
    pred = seasonal_naive_predict(test_df, target_col)
    results.append(evaluate(y_test.values, pred, "Seasonal Naive (t-7)"))
    predictions["Seasonal Naive"] = pred

    # 2. Moving average
    pred = moving_average_predict(test_df, target_col, window=7)
    results.append(evaluate(y_test.values, pred, "7-Day Moving Average"))
    predictions["Moving Average (7d)"] = pred

    # 3. Ridge regression
    ridge, scaler = train_ridge(X_train, y_train)
    pred = ridge.predict(scaler.transform(X_test))
    results.append(evaluate(y_test.values, pred, "Ridge Regression"))
    predictions["Ridge Regression"] = pred

    # 4. Random Forest
    rf = train_random_forest(X_train, y_train)
    pred = rf.predict(X_test)
    results.append(evaluate(y_test.values, pred, "Random Forest"))
    predictions["Random Forest"] = pred

    # 5. Gradient Boosting
    gb = train_gradient_boosting(X_train, y_train)
    pred = gb.predict(X_test)
    results.append(evaluate(y_test.values, pred, "Gradient Boosting"))
    predictions["Gradient Boosting"] = pred

    results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    preds_df = pd.DataFrame(predictions)

    models = {
        "ridge": (ridge, scaler),
        "random_forest": rf,
        "gradient_boosting": gb,
    }
    return results_df, preds_df, models, feature_cols, test_df


def feature_importance(model, feature_cols, top_n=15):
    importances = model.feature_importances_
    fi = pd.DataFrame({"feature": feature_cols, "importance": importances})
    return fi.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)
