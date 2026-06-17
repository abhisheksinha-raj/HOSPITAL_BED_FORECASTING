"""
visualize.py
-------------
Plotting utilities for EDA and model-result visualizations. All functions
save a PNG to outputs/figures/ and return the path.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parents[1] / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = {"ICU": "#d62728", "General Ward": "#1f77b4"}


def _save(fig, name):
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_occupancy_overview(raw_df, name="01_occupancy_overview"):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, dept in zip(axes, ["ICU", "General Ward"]):
        sub = raw_df[raw_df["department"] == dept]
        ax.plot(sub["date"], sub["occupancy_rate"] * 100, color=COLORS[dept], lw=0.8)
        ax.axhline(100, color="gray", ls="--", lw=0.6)
        ax.set_title(f"{dept} - Daily Occupancy Rate (%)")
        ax.set_ylabel("Occupancy (%)")
        ax.set_ylim(30, 105)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("Date")
    fig.suptitle("Hospital Bed Occupancy: 2021-2024", fontsize=13, y=1.02)
    fig.tight_layout()
    return _save(fig, name)


def plot_weekly_seasonality(raw_df, name="02_weekly_seasonality"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for dept in ["ICU", "General Ward"]:
        sub = raw_df[raw_df["department"] == dept]
        means = sub.groupby("day_of_week")["occupancy_rate"].mean().reindex(order) * 100
        ax.plot(order, means.values, marker="o", label=dept, color=COLORS[dept])
    ax.set_title("Average Occupancy Rate by Day of Week")
    ax.set_ylabel("Avg Occupancy (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return _save(fig, name)


def plot_monthly_seasonality(raw_df, name="03_monthly_seasonality"):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for dept in ["ICU", "General Ward"]:
        sub = raw_df[raw_df["department"] == dept]
        means = sub.groupby("month")["occupancy_rate"].mean() * 100
        ax.plot(means.index, means.values, marker="o", label=dept, color=COLORS[dept])
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
    ax.set_title("Average Occupancy Rate by Month (Annual Seasonality)")
    ax.set_ylabel("Avg Occupancy (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return _save(fig, name)


def plot_model_comparison(results_dict, name="04_model_comparison_rmse"):
    """results_dict: {department: results_df}"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (dept, results_df) in zip(axes, results_dict.items()):
        df_sorted = results_df.sort_values("RMSE")
        bars = ax.barh(df_sorted["model"], df_sorted["RMSE"],
                        color=[COLORS.get(dept, "#555")] * len(df_sorted))
        ax.set_title(f"{dept}: Test RMSE by Model")
        ax.set_xlabel("RMSE (occupancy rate)")
        ax.invert_yaxis()
        for bar, val in zip(bars, df_sorted["RMSE"]):
            ax.text(val, bar.get_y() + bar.get_height()/2, f" {val:.4f}", va="center", fontsize=8)
        ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    return _save(fig, name)


def plot_actual_vs_predicted(preds_df, dept, best_model_col, name_suffix):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    dates = pd.to_datetime(preds_df["date"])
    ax.plot(dates, preds_df["actual"] * 100, label="Actual", color="black", lw=1.4)
    ax.plot(dates, preds_df[best_model_col] * 100, label=f"Predicted ({best_model_col})",
            color=COLORS.get(dept, "#1f77b4"), lw=1.4, ls="--")
    ax.set_title(f"{dept}: Actual vs Predicted Occupancy (Test Set, last {len(preds_df)} days)")
    ax.set_ylabel("Occupancy (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    name = f"05_actual_vs_pred_{name_suffix}"
    return _save(fig, name)


def plot_feature_importance(fi_df, dept, name_suffix):
    fig, ax = plt.subplots(figsize=(8, 5))
    fi_sorted = fi_df.sort_values("importance")
    ax.barh(fi_sorted["feature"], fi_sorted["importance"], color=COLORS.get(dept, "#555"))
    ax.set_title(f"{dept}: Top Feature Importances (Gradient Boosting)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    name = f"06_feature_importance_{name_suffix}"
    return _save(fig, name)


def plot_future_forecast(history_df, forecast_df, dept, name_suffix, history_days=60):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    hist = history_df.tail(history_days)
    ax.plot(pd.to_datetime(hist["date"]), hist["occupancy_rate"] * 100,
            label="History", color="black", lw=1.2)
    ax.plot(pd.to_datetime(forecast_df["date"]), forecast_df["forecast"] * 100,
            label="Forecast", color="#d62728", lw=1.6, ls="--", marker="o", ms=4)

    # Shade alert zones
    ax.axhspan(95, 105, color="red", alpha=0.08, label="Critical (>=95%)")
    ax.axhspan(85, 95, color="orange", alpha=0.08, label="High (85-95%)")
    ax.axhspan(70, 85, color="yellow", alpha=0.08, label="Elevated (70-85%)")

    ax.set_ylim(40, 105)
    ax.set_title(f"{dept}: {history_days}-Day History + {len(forecast_df)}-Day Forecast")
    ax.set_ylabel("Occupancy (%)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    name = f"07_future_forecast_{name_suffix}"
    return _save(fig, name)


def plot_staffing_gap(plan_df, dept, name_suffix):
    fig, ax = plt.subplots(figsize=(11, 4))
    dates = pd.to_datetime(plan_df["date"])
    width = 0.6
    colors = plan_df["alert_level"].map({
        "NORMAL": "#2ca02c", "ELEVATED": "#ffdd57", "HIGH": "#ff7f0e", "CRITICAL": "#d62728"
    })
    ax.bar(dates, plan_df["nurses_required_per_shift"], width=width, color=colors,
           label="Nurses required / shift")
    ax.axhline(plan_df["currently_scheduled_per_shift"].iloc[0], color="black",
               ls="--", lw=1.2, label="Currently scheduled / shift")
    ax.set_title(f"{dept}: Forecasted Nurse Staffing Need per Shift")
    ax.set_ylabel("Nurses / shift")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.autofmt_xdate()
    fig.tight_layout()
    name = f"08_staffing_gap_{name_suffix}"
    return _save(fig, name)
