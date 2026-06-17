"""
build_notebook.py
-------------------
Builds notebooks/hospital_bed_occupancy_forecasting.ipynb as a fully
"pre-executed" notebook (code + markdown cells, with text/plot outputs
captured by actually running the pipeline code in this script).

This is a one-off authoring script - not part of the delivered project
pipeline (that's src/run_pipeline.py).
"""

import sys, io, base64, json, contextlib
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_feature_table, build_simple_feature_table
from models import (run_model_comparison, feature_importance, train_gradient_boosting,
                     time_train_test_split, evaluate)
from forecast import recursive_forecast
from staffing import staffing_plan, summarize_staffing_plan, DEPT_CONFIG
import visualize as viz

NB_PATH = ROOT / "notebooks" / "hospital_bed_occupancy_forecasting.ipynb"

cells = []


def md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    })


def code(source, outputs=None):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": source.splitlines(keepends=True),
    })


def stream_output(text):
    return {"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)}


def fig_to_image_output(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return {
        "output_type": "display_data",
        "data": {"image/png": b64, "text/plain": ["<Figure>"]},
        "metadata": {"image/png": {"width": 900}},
    }


def df_to_output(df, max_rows=15):
    text = df.head(max_rows).to_string(index=False)
    return stream_output(text + "\n")


def capture_stdout(func, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = func(*args, **kwargs)
    return result, buf.getvalue()


# ======================================================================
# 1. Title & Introduction
# ======================================================================
md(r"""# Hospital Bed Occupancy Forecasting (ICU & General Ward)

**Domain:** Healthcare Operations & Assistive Tech
**Goal:** Forecast daily ICU and General Ward occupancy rates so hospital
operations teams can proactively plan **nurse staffing** and **patient
triage / capacity management** decisions.

## Business problem

Hospitals routinely struggle to match nursing staff levels to actual
patient demand. Under-staffing during demand surges (flu season, local
outbreaks, mass-casualty events) leads to burnout and worse outcomes;
over-staffing wastes budget. If we can **forecast bed occupancy a few
days to two weeks ahead**, staffing managers can:

- Pre-position float/on-call nurses before a surge hits
- Flag "near-capacity" days early enough to start the discharge pipeline
  or arrange transfers
- Right-size routine staffing during quiet periods

## Project structure (end-to-end)

1. **Data** - synthetic daily occupancy data for ICU & General Ward
   (2021-2024), built to resemble a typical Kaggle "hospital bed
   occupancy / patient flow" dataset (admissions, discharges, occupancy
   rate, staffing levels, calendar fields).
2. **EDA** - trend, weekly seasonality, annual (flu-season) seasonality.
3. **Feature engineering** - lag features, rolling statistics, cyclical
   calendar encodings.
4. **Modeling** - compare a seasonal-naive baseline, moving average,
   Ridge regression, Random Forest, and Gradient Boosting.
5. **Forecasting** - recursive 14-day-ahead forecast of occupancy rate.
6. **Operations layer** - translate forecasts into nurse staffing
   requirements and triage/capacity alerts (NORMAL / ELEVATED / HIGH /
   CRITICAL).

> **Note on data:** Real hospital occupancy data is sensitive (HIPAA /
> PHI) and rarely shared publicly at daily granularity, so this project
> uses a **synthetic but statistically realistic** generator
> (`src/generate_data.py`) that reproduces the seasonal patterns, trends,
> and surge events seen in real bed-occupancy datasets. The exact same
> pipeline (`src/run_pipeline.py`) will run unchanged on a real hospital
> extract with the same column schema.
""")

# ======================================================================
# 2. Setup
# ======================================================================
code("""\
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent  # notebooks/ -> project root
sys.path.insert(0, str(ROOT / "src"))

from features import build_feature_table, build_simple_feature_table
from models import (run_model_comparison, feature_importance, train_gradient_boosting,
                     time_train_test_split, evaluate)
from forecast import recursive_forecast
from staffing import staffing_plan, summarize_staffing_plan, DEPT_CONFIG, ALERT_THRESHOLDS
import visualize as viz

pd.set_option("display.width", 120)
""")

# ======================================================================
# 3. Data loading / generation
# ======================================================================
md("""## 1. Dataset

The dataset has one row per **(date, department)** for two departments,
**ICU** and **General Ward**, spanning 2021-01-01 to 2024-12-31
(2,922 rows). Columns:

| Column | Description |
|---|---|
| `date` | Calendar date |
| `department` | `ICU` or `General Ward` |
| `total_beds` | Total beds available in the department |
| `occupied_beds` | Beds occupied at end of day |
| `available_beds` | `total_beds - occupied_beds` |
| `occupancy_rate` | `occupied_beds / total_beds` (our forecast **target**) |
| `admissions` | New admissions that day |
| `discharges` | Patients discharged that day |
| `avg_length_of_stay_days` | Rolling avg length of stay |
| `nurses_required` | Nurses needed given `occupied_beds` and a fixed nurse:patient ratio |
| `nurses_on_duty` | Nurses actually scheduled that day |
| `day_of_week`, `is_weekend`, `month`, `is_holiday` | Calendar fields |

If you want to regenerate the data (or swap in a real extract with the
same schema), run `python src/generate_data.py`.
""")

raw_df = pd.read_csv(ROOT / "data" / "raw" / "hospital_bed_occupancy.csv", parse_dates=["date"])

code("""\
raw_df = pd.read_csv(ROOT / "data" / "raw" / "hospital_bed_occupancy.csv", parse_dates=["date"])
print(f"Shape: {raw_df.shape}")
raw_df.head()
""", outputs=[
    stream_output(f"Shape: {raw_df.shape}\n"),
    df_to_output(raw_df, max_rows=5),
])

desc = raw_df.describe().round(3)
code("""\
raw_df.describe().round(3)
""", outputs=[df_to_output(desc.reset_index(), max_rows=20)])

# ======================================================================
# 4. EDA
# ======================================================================
md("""## 2. Exploratory Data Analysis

### 2.1 Long-term trend & surge events

Both departments show:
- A gradual **upward trend** over the 4 years (rising demand)
- Sharp **winter surge events** (Dec-Feb) that push occupancy toward
  capacity for several weeks at a time
- Occasional smaller summer surges (heatwaves / local outbreaks)
""")

fig_path = viz.plot_occupancy_overview(raw_df)
code("""\
viz.plot_occupancy_overview(raw_df);
""", outputs=[{
    "output_type": "display_data",
    "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
             "text/plain": ["<Figure>"]},
    "metadata": {"image/png": {"width": 900}},
}])

md("""### 2.2 Weekly seasonality

The **General Ward** shows a clear weekday/weekend pattern (elective
admissions are scheduled on weekdays, so occupancy dips slightly on
weekends). The **ICU** is comparatively flat across the week, since ICU
admissions are driven by acute/emergency events rather than scheduling.
""")

fig_path = viz.plot_weekly_seasonality(raw_df)
code("""\
viz.plot_weekly_seasonality(raw_df);
""", outputs=[{
    "output_type": "display_data",
    "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
             "text/plain": ["<Figure>"]},
    "metadata": {"image/png": {"width": 700}},
}])

md("""### 2.3 Annual seasonality ("flu season" effect)

Occupancy peaks in **January/December** and is lowest in **June/July**
for both departments - the classic respiratory-illness seasonal pattern
that drives winter capacity crunches in real hospitals.
""")

fig_path = viz.plot_monthly_seasonality(raw_df)
code("""\
viz.plot_monthly_seasonality(raw_df);
""", outputs=[{
    "output_type": "display_data",
    "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
             "text/plain": ["<Figure>"]},
    "metadata": {"image/png": {"width": 700}},
}])

# ======================================================================
# 5. Feature engineering
# ======================================================================
md("""## 3. Feature Engineering

For each department independently, we build a model-ready table
(`src/features.py`) with:

- **Lag features**: `occupancy_rate`, `admissions`, `discharges` at
  t-1, t-2, t-3, t-7, t-14, t-21, t-28
- **Rolling statistics** (mean / std / min / max) over 7-, 14-, and
  28-day trailing windows (always computed on `shift(1)` so the model
  never sees same-day information - avoiding leakage)
- **Calendar features**: day-of-week, month, day-of-year, weekend &
  holiday flags, plus **cyclical sin/cos encodings** so the model
  understands that December and January are "close"
- A simple linear **time index** to capture the long-term trend

This produces ~70 engineered features per department.
""")

sub_icu = raw_df[raw_df["department"] == "ICU"]
feat_icu = build_feature_table(sub_icu)

code("""\
sub_icu = raw_df[raw_df["department"] == "ICU"]
feat_icu = build_feature_table(sub_icu)
print(f"Feature table shape: {feat_icu.shape}")
feat_icu[['date','occupancy_rate','occupancy_rate_lag1','occupancy_rate_lag7',
          'occupancy_rate_roll_mean7','dow_sin','month_sin','is_weekend']].head()
""", outputs=[
    stream_output(f"Feature table shape: {feat_icu.shape}\n"),
    df_to_output(feat_icu[['date','occupancy_rate','occupancy_rate_lag1','occupancy_rate_lag7',
                            'occupancy_rate_roll_mean7','dow_sin','month_sin','is_weekend']], max_rows=5),
])

# ======================================================================
# 6. Modeling - run for each department
# ======================================================================
md("""## 4. Model Training & Comparison

For each department we hold out the **last 90 days** as a chronological
test set (no shuffling - this is essential for time series!) and compare:

| Model | Notes |
|---|---|
| **Seasonal Naive (t-7)** | "Tomorrow looks like last week's same weekday" - the standard naive baseline for weekly-seasonal data |
| **7-Day Moving Average** | Smooths recent occupancy |
| **Ridge Regression** | Linear model on all engineered features (scaled) |
| **Random Forest** | Non-linear ensemble, robust to feature interactions |
| **Gradient Boosting** | Boosted trees - usually the strongest tabular model |

Metrics: **MAE**, **RMSE**, and **MAPE** (all on the 0-1 occupancy-rate
scale; multiply by 100 to read as percentage points).
""")

results = {}
preds = {}
models_by_dept = {}
feature_cols_by_dept = {}
test_dfs = {}

for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    feat = build_feature_table(sub)
    results_df, preds_df, models, feature_cols, test_df = run_model_comparison(feat, test_size=90)
    results[dept] = results_df
    preds[dept] = preds_df
    models_by_dept[dept] = models
    feature_cols_by_dept[dept] = feature_cols
    test_dfs[dept] = test_df

code("""\
results = {}
preds = {}
models_by_dept = {}
feature_cols_by_dept = {}
test_dfs = {}

for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    feat = build_feature_table(sub)
    results_df, preds_df, models, feature_cols, test_df = run_model_comparison(feat, test_size=90)
    results[dept] = results_df
    preds[dept] = preds_df
    models_by_dept[dept] = models
    feature_cols_by_dept[dept] = feature_cols
    test_dfs[dept] = test_df
    print(f"=== {dept} ===")
    print(results_df.to_string(index=False))
    print()
""", outputs=[stream_output(
    "".join(f"=== {dept} ===\n{results[dept].to_string(index=False)}\n\n" for dept in results)
)])

md("""**Takeaways:**

- For **ICU**, the simple **Ridge Regression** and **Random Forest**
  models slightly edge out the naive baselines - ICU occupancy is
  dominated by its own recent trend (lag-1, lag-7, rolling means), which
  linear models capture well.
- For **General Ward**, **Gradient Boosting** and **Random Forest**
  clearly beat the naive baselines by capturing the interaction between
  weekly seasonality, recent admission trends, and the long-term trend.
- All ML models beat the seasonal-naive baseline on both departments -
  confirming there's real signal in the engineered features beyond
  "same time last week".
""")

fig_path = viz.plot_model_comparison(results)
code("""\
viz.plot_model_comparison(results);
""", outputs=[{
    "output_type": "display_data",
    "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
             "text/plain": ["<Figure>"]},
    "metadata": {"image/png": {"width": 900}},
}])

# ---- Actual vs predicted plots ----
md("""### 4.1 Actual vs Predicted (test set, last 90 days)

Each department's best model closely tracks the actual occupancy curve,
including the ramp into the **December 2024 winter surge**.
""")

best_col_map = {
    "Seasonal Naive (t-7)": "Seasonal Naive",
    "7-Day Moving Average": "Moving Average (7d)",
    "Ridge Regression": "Ridge Regression",
    "Random Forest": "Random Forest",
    "Gradient Boosting": "Gradient Boosting",
}

for dept in ["ICU", "General Ward"]:
    slug = dept.lower().replace(" ", "_")
    best_model_name = results[dept].iloc[0]["model"]
    best_col = best_col_map[best_model_name]
    fig_path = viz.plot_actual_vs_predicted(preds[dept], dept, best_col, slug)
    code(f"""\
best_model_name = results["{dept}"].iloc[0]["model"]
print("Best model for {dept}:", best_model_name)
viz.plot_actual_vs_predicted(preds["{dept}"], "{dept}", "{best_col}", "{slug}");
""", outputs=[
        stream_output(f"Best model for {dept}: {best_model_name}\n"),
        {
            "output_type": "display_data",
            "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
                     "text/plain": ["<Figure>"]},
            "metadata": {"image/png": {"width": 900}},
        },
    ])

# ---- Feature importance ----
md("""### 4.2 Feature Importance (Gradient Boosting)

Across both departments, the most predictive features are the
**short-and-medium-range lags/rolling means of occupancy itself**
(`occupancy_rate_lag1`, `lag7`, `roll_mean7/14`), followed by
**admissions trend** (`admissions_roll_mean*`) and **seasonal calendar
encodings** (`doy_sin/cos`, `month_sin/cos`). This matches clinical
intuition: today's occupancy is most influenced by recent occupancy and
recent admission rates, modulated by the time of year.
""")

for dept in ["ICU", "General Ward"]:
    slug = dept.lower().replace(" ", "_")
    fi = feature_importance(models_by_dept[dept]["gradient_boosting"], feature_cols_by_dept[dept])
    fig_path = viz.plot_feature_importance(fi, dept, slug)
    code(f"""\
fi = feature_importance(models_by_dept["{dept}"]["gradient_boosting"], feature_cols_by_dept["{dept}"])
viz.plot_feature_importance(fi, "{dept}", "{slug}")
fi.head(8)
""", outputs=[
        {
            "output_type": "display_data",
            "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
                     "text/plain": ["<Figure>"]},
            "metadata": {"image/png": {"width": 700}},
        },
        df_to_output(fi, max_rows=8),
    ])

# ======================================================================
# 7. Recursive future forecasting
# ======================================================================
md("""## 5. 14-Day-Ahead Forecast

For operational planning, we need to forecast **multiple days into the
future** - but lag/rolling features for future dates depend on values we
haven't observed yet. We solve this with **recursive (multi-step)
forecasting** (`src/forecast.py`):

1. Forecast day 1 using known history
2. Append the day-1 forecast to the history
3. Recompute lag/rolling features (now including the day-1 forecast) to
   forecast day 2
4. Repeat for the full horizon (14 days)

This uses a Gradient Boosting model trained on a "simple" feature set
(occupancy-rate lags/rolling stats + calendar features only, since
admissions/discharges aren't known for future dates).
""")

future_fcs = {}
plans = {}
for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    simple_feat = build_simple_feature_table(sub)
    X_train, y_train, X_test, y_test, train_df, test_df2, feature_cols2 = time_train_test_split(
        simple_feat, "occupancy_rate", test_size=90)
    gb_simple = train_gradient_boosting(X_train, y_train)
    future_fc = recursive_forecast(gb_simple, simple_feat[["date", "occupancy_rate"]],
                                    "occupancy_rate", horizon=14)
    future_fcs[dept] = future_fc

code("""\
future_fcs = {}
for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    simple_feat = build_simple_feature_table(sub)
    X_train, y_train, X_test, y_test, train_df, test_df2, feature_cols2 = time_train_test_split(
        simple_feat, "occupancy_rate", test_size=90)
    gb_simple = train_gradient_boosting(X_train, y_train)

    future_fc = recursive_forecast(gb_simple, simple_feat[["date", "occupancy_rate"]],
                                    "occupancy_rate", horizon=14)
    future_fcs[dept] = future_fc
    print(f"=== {dept}: next 14 days ===")
    print(future_fc.assign(forecast_pct=(future_fc['forecast']*100).round(1)).to_string(index=False))
    print()
""", outputs=[stream_output(
    "".join(
        f"=== {dept}: next 14 days ===\n"
        + future_fcs[dept].assign(forecast_pct=(future_fcs[dept]['forecast']*100).round(1)).to_string(index=False)
        + "\n\n"
        for dept in future_fcs
    )
)])

md("""The plots below show the last 60 days of history plus the 14-day
forecast, shaded by **capacity alert zone** (Elevated / High / Critical -
see Section 6).
""")

for dept in ["ICU", "General Ward"]:
    slug = dept.lower().replace(" ", "_")
    sub = raw_df[raw_df["department"] == dept]
    fig_path = viz.plot_future_forecast(sub, future_fcs[dept], dept, slug, history_days=60)
    code(f"""\
sub = raw_df[raw_df["department"] == "{dept}"]
viz.plot_future_forecast(sub, future_fcs["{dept}"], "{dept}", "{slug}", history_days=60);
""", outputs=[{
        "output_type": "display_data",
        "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
                 "text/plain": ["<Figure>"]},
        "metadata": {"image/png": {"width": 900}},
    }])

# ======================================================================
# 8. Staffing & triage recommendations
# ======================================================================
md(r"""## 6. From Forecast to Action: Staffing & Triage Recommendations

`src/staffing.py` converts each day's forecasted occupancy rate into:

1. **Forecasted occupied beds** = `forecast x total_beds`
2. **Nurses required per shift** = `ceil(forecasted_occupied_beds / nurse_ratio)`
   - ICU nurse:patient ratio = 1:2
   - General Ward nurse:patient ratio = 1:5
3. **Staffing gap** vs. a baseline of "currently scheduled" staff
   (here, the trailing 28-day average demand - i.e. what a unit would
   likely be staffed to *before* seeing this forecast)
4. A **capacity alert level**:

| Occupancy | Alert | Recommended action |
|---|---|---|
| >= 95% | **CRITICAL** | Activate surge protocols, consider elective-admission deferrals & transfers |
| 85-95% | **HIGH** | Pre-position float staff, review discharge pipeline |
| 70-85% | **ELEVATED** | Confirm on-call staff availability |
| < 70% | **NORMAL** | Standard staffing |
""")

for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    cfg = DEPT_CONFIG[dept]
    trailing_avg_occupied = sub["occupied_beds"].tail(28).mean()
    current_staff_per_shift = int(np.ceil(trailing_avg_occupied / cfg["nurse_ratio"]))
    plan = staffing_plan(future_fcs[dept], dept, current_staff_per_shift=current_staff_per_shift)
    plans[dept] = plan

code("""\
plans = {}
for dept in ["ICU", "General Ward"]:
    sub = raw_df[raw_df["department"] == dept]
    cfg = DEPT_CONFIG[dept]

    # "Currently scheduled" baseline = trailing 28-day avg demand
    trailing_avg_occupied = sub["occupied_beds"].tail(28).mean()
    current_staff_per_shift = int(np.ceil(trailing_avg_occupied / cfg["nurse_ratio"]))

    plan = staffing_plan(future_fcs[dept], dept, current_staff_per_shift=current_staff_per_shift)
    plans[dept] = plan
    print(f"=== {dept} staffing plan ===")
    print(plan[['date','forecasted_occupancy_rate','forecasted_occupied_beds',
                 'nurses_required_per_shift','currently_scheduled_per_shift',
                 'staffing_gap_per_shift','alert_level']].to_string(index=False))
    print()
    print(summarize_staffing_plan(plan))
    print()
""", outputs=[stream_output(
    "".join(
        f"=== {dept} staffing plan ===\n"
        + plans[dept][['date','forecasted_occupancy_rate','forecasted_occupied_beds',
                        'nurses_required_per_shift','currently_scheduled_per_shift',
                        'staffing_gap_per_shift','alert_level']].to_string(index=False)
        + "\n\n" + summarize_staffing_plan(plans[dept]) + "\n\n"
        for dept in plans
    )
)])

for dept in ["ICU", "General Ward"]:
    slug = dept.lower().replace(" ", "_")
    fig_path = viz.plot_staffing_gap(plans[dept], dept, slug)
    code(f"""\
viz.plot_staffing_gap(plans["{dept}"], "{dept}", "{slug}");
""", outputs=[{
        "output_type": "display_data",
        "data": {"image/png": base64.b64encode(fig_path.read_bytes()).decode("ascii"),
                 "text/plain": ["<Figure>"]},
        "metadata": {"image/png": {"width": 900}},
    }])

# ======================================================================
# 9. Conclusions
# ======================================================================
md("""## 7. Conclusions & Next Steps

**What this project delivers:**

- An end-to-end, reproducible pipeline (`src/`) that goes from raw daily
  occupancy data -> engineered features -> model comparison -> 14-day
  recursive forecast -> staffing & triage recommendations.
- ML models (Random Forest / Gradient Boosting) consistently beat naive
  seasonal baselines for both ICU and General Ward, especially during
  surge periods where naive "same time last week" forecasts lag behind a
  rapidly rising trend.
- A simple, transparent **rules layer** (`src/staffing.py`) turns model
  output into language operations managers can act on immediately
  (alert levels + staffing gaps), without requiring them to interpret raw
  occupancy-rate numbers.

**How to extend this for a real deployment:**

1. **Swap in real data** with the same schema (`src/generate_data.py`
   documents the expected columns) - no other code changes required.
2. **Add exogenous signals**: local flu/RSV surveillance data, weather,
   regional hospital census (if available), scheduled elective-surgery
   calendars.
3. **Prediction intervals**: wrap the point forecasts with quantile
   regression (e.g. `GradientBoostingRegressor(loss="quantile")`) or
   bootstrapped residuals to give staffing planners a confidence range,
   not just a point estimate.
4. **Per-shift / per-unit granularity**: if data is available at
   shift-level (day/night) or by sub-unit (e.g. cardiac ICU vs surgical
   ICU), repeat this pipeline at that granularity for more targeted
   staffing.
5. **Automate retraining & alerting**: schedule `run_pipeline.py` to run
   daily, and pipe `alert_level == "CRITICAL"` rows into an email/Slack
   notification for the charge nurse / bed manager.
6. **Calibrate thresholds & ratios** in `src/staffing.py`
   (`ALERT_THRESHOLDS`, `DEPT_CONFIG`) with real clinical/operations
   leadership - the values here are illustrative.
""")

# ======================================================================
# Write notebook
# ======================================================================
notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NB_PATH, "w") as f:
    json.dump(notebook, f, indent=1)

print(f"Wrote notebook with {len(cells)} cells to {NB_PATH}")
