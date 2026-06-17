
# Hospital Bed Occupancy Forecasting (ICU & General Ward)

**Domain:** Healthcare Operations & Assistive Tech
**Type:** End-to-end time-series ML project

Forecasts daily ICU and General Ward occupancy rates and converts those
forecasts into **nurse staffing requirements** and **capacity / triage
alerts** (NORMAL / ELEVATED / HIGH / CRITICAL) for hospital operations
teams.

---

## Project structure

```
hospital_bed_forecasting/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/hospital_bed_occupancy.csv          # synthetic source data (2021-2024)
│   └── processed/*.csv                          # engineered feature tables
├── src/
│   ├── generate_data.py     # synthetic dataset generator (Kaggle-style schema)
│   ├── features.py          # lag / rolling / calendar feature engineering
│   ├── models.py             # baselines + ML models, evaluation metrics
│   ├── forecast.py           # recursive multi-step forecasting
│   ├── staffing.py           # forecast -> staffing & triage recommendations
│   ├── visualize.py           # all plotting functions
│   ├── run_pipeline.py        # END-TO-END PIPELINE (run this)
│   └── build_notebook.py      # (dev tool) builds the analysis notebook
├── notebooks/
│   └── hospital_bed_occupancy_forecasting.ipynb   # full walkthrough w/ results
└── outputs/
    ├── figures/                # all generated charts (PNG)
    ├── forecasts/              # per-department predictions/forecasts/staffing plans
    └── model_comparison_metrics.csv
```

## Quick start

```bash
pip install -r requirements.txt

# 1. (Re)generate the synthetic dataset
python src/generate_data.py

# 2. Run the full pipeline: EDA -> features -> modeling -> forecast -> staffing
python src/run_pipeline.py
```

Or open `notebooks/hospital_bed_occupancy_forecasting.ipynb` for the full
narrative walkthrough with all charts and results already rendered.

---

## The dataset

A synthetic, but statistically realistic, daily dataset (2021-01-01 to
2024-12-31, 2,922 rows) for two departments - **ICU** (30 beds) and
**General Ward** (150 beds) - built to mirror the structure of common
Kaggle "hospital bed occupancy / patient flow" datasets.

| Column | Description |
|---|---|
| `date` | Calendar date |
| `department` | `ICU` or `General Ward` |
| `total_beds` | Department capacity |
| `occupied_beds` | Beds occupied at end of day |
| `available_beds` | `total_beds - occupied_beds` |
| `occupancy_rate` | **Forecast target** = `occupied_beds / total_beds` |
| `admissions` / `discharges` | Daily patient flow |
| `avg_length_of_stay_days` | Rolling average length of stay |
| `nurses_required` / `nurses_on_duty` | Staffing context |
| `day_of_week`, `is_weekend`, `month`, `is_holiday` | Calendar fields |

The generator (`src/generate_data.py`) builds in: a long-term upward
trend, weekly seasonality (weekday-heavy elective admissions in General
Ward), annual "flu season" seasonality (winter peaks, summer troughs),
random multi-week surge events, holiday effects, and autocorrelated
noise. **Swap this CSV for a real hospital extract with the same columns
and the rest of the pipeline runs unchanged.**

---

## Methodology

### 1. Feature engineering (`src/features.py`)
- Lag features (t-1, 2, 3, 7, 14, 21, 28) for occupancy, admissions, discharges
- Rolling mean/std/min/max over 7/14/28-day windows (leakage-safe, computed on `shift(1)`)
- Cyclical calendar encodings (day-of-week, month, day-of-year)
- Linear time-trend index

### 2. Models compared (`src/models.py`)
| Model | Role |
|---|---|
| Seasonal Naive (t-7) | Baseline: "same as last week" |
| 7-Day Moving Average | Smoothed baseline |
| Ridge Regression | Linear model on engineered features |
| Random Forest | Non-linear ensemble |
| Gradient Boosting | Strongest tabular model (sklearn `GradientBoostingRegressor`, an XGBoost-style booster) |

Evaluated on a **chronological 90-day hold-out** with MAE, RMSE, and MAPE.
ML models beat naive baselines on both departments.

### 3. Recursive forecasting (`src/forecast.py`)
14-day-ahead forecasts generated one day at a time, feeding each day's
prediction back in to compute the next day's lag/rolling features.

### 4. Operations layer (`src/staffing.py`)
Converts forecasted occupancy -> forecasted occupied beds -> required
nurses per shift (using department nurse:patient ratios), compares
against a "currently scheduled" staffing baseline, and assigns a capacity
alert level with a recommended action:

| Occupancy | Alert | Action |
|---|---|---|
| ≥ 95% | **CRITICAL** | Activate surge protocols, defer elective admissions / arrange transfers |
| 85-95% | **HIGH** | Pre-position float staff, review discharge pipeline |
| 70-85% | **ELEVATED** | Confirm on-call staff availability |
| < 70% | **NORMAL** | Standard staffing |

---

## Extending to a real deployment

1. Replace `data/raw/hospital_bed_occupancy.csv` with a real extract
   using the same column schema.
2. Add exogenous signals: regional flu/RSV surveillance, weather, elective
   surgery schedules.
3. Add prediction intervals (quantile regression / bootstrapped
   residuals) so planners see a confidence range, not just a point estimate.
4. Run at shift-level or per-unit granularity if your data supports it.
5. Schedule `run_pipeline.py` to run daily and route `CRITICAL` alerts to
   an email/Slack notification for the charge nurse / bed manager.
6. Calibrate `ALERT_THRESHOLDS` and `DEPT_CONFIG` (nurse ratios) in
   `src/staffing.py` with real clinical/ops leadership input.

---

## Disclaimer

This project uses **synthetic data only** and is intended as a
methodology / portfolio demonstration. The alert thresholds and staffing
ratios are illustrative defaults, not clinical guidance.

# ABHISHEK-RAJ-g37-ai-ml
>>>>>>> 84063a376440df2554b5c1d388d3024be1ed7e5d
