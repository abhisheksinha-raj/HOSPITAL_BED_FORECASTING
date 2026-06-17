"""
generate_data.py
-----------------
Generates a synthetic, but realistic, daily hospital bed-occupancy dataset
that mirrors the structure of common Kaggle "hospital bed occupancy /
patient admission" datasets.

Two departments are simulated for a single hospital:
    - ICU (Intensive Care Unit)
    - General Ward

The generator builds in:
    - A long-term upward trend (aging population / rising demand)
    - Weekly seasonality (elective admissions drop on weekends)
    - Annual seasonality (winter respiratory-illness surge)
    - Random "outbreak" surge events (e.g. flu waves, heatwaves)
    - Realistic admissions / discharges that are consistent with
      day-to-day changes in occupied beds
    - Gaussian noise

Output: data/raw/hospital_bed_occupancy.csv
"""

import numpy as np
import pandas as pd
from pathlib import Path

RANDOM_SEED = 42
START_DATE = "2021-01-01"
END_DATE = "2024-12-31"

# Department configuration: (total_beds, base_occupancy_rate,
#                             weekly_amplitude, annual_amplitude,
#                             noise_std, nurse_ratio (patients per nurse per shift))
DEPARTMENTS = {
    "ICU": {
        "total_beds": 30,
        "base_rate": 0.78,
        "weekly_amp": 0.02,   # ICU is fairly flat across week
        "annual_amp": 0.10,   # but still affected by winter surges
        "trend_per_year": 0.01,
        "noise_std": 0.025,
        "nurse_ratio": 2,     # 1 nurse : 2 ICU patients per shift
    },
    "General Ward": {
        "total_beds": 150,
        "base_rate": 0.70,
        "weekly_amp": 0.06,   # strong weekday/weekend pattern (elective surgeries)
        "annual_amp": 0.12,
        "trend_per_year": 0.015,
        "noise_std": 0.03,
        "nurse_ratio": 5,     # 1 nurse : 5 general ward patients per shift
    },
}

# Surge / outbreak events: (start_date, duration_days, peak_extra_rate, departments_affected)
SURGE_EVENTS = [
    ("2021-12-15", 35, 0.18, ["ICU", "General Ward"]),  # winter wave
    ("2022-07-10", 18, 0.10, ["General Ward"]),          # summer heatwave -> ER/general admissions
    ("2022-12-20", 40, 0.20, ["ICU", "General Ward"]),  # winter wave
    ("2023-08-05", 14, 0.08, ["General Ward"]),          # local outbreak
    ("2023-12-18", 38, 0.22, ["ICU", "General Ward"]),  # winter wave (more severe)
    ("2024-02-10", 12, 0.09, ["ICU"]),                   # late flu spike in ICU
    ("2024-12-05", 30, 0.19, ["ICU", "General Ward"]),  # winter wave
]

# Public holidays (US-style, illustrative) that shift admission patterns
HOLIDAYS = [
    "2021-01-01", "2021-07-04", "2021-11-25", "2021-12-25",
    "2022-01-01", "2022-07-04", "2022-11-24", "2022-12-25",
    "2023-01-01", "2023-07-04", "2023-11-23", "2023-12-25",
    "2024-01-01", "2024-07-04", "2024-11-28", "2024-12-25",
]


def gaussian_bump(dates, center, width_days, height):
    """Smooth gaussian-shaped bump centered on `center` date."""
    center = pd.Timestamp(center)
    delta_days = (dates - center).days.values.astype(float)
    sigma = width_days / 2.5
    return height * np.exp(-(delta_days ** 2) / (2 * sigma ** 2))


def build_department_series(dept_name, cfg, dates, holidays, rng):
    n = len(dates)
    day_of_year = dates.dayofyear.values
    day_of_week = dates.dayofweek.values  # Mon=0 ... Sun=6
    years_elapsed = (dates - dates[0]).days.values / 365.25

    # 1) Long-term trend
    trend = cfg["base_rate"] + cfg["trend_per_year"] * years_elapsed

    # 2) Annual seasonality - peak in winter (Jan), trough in summer (Jul)
    annual_cycle = cfg["annual_amp"] * np.cos(2 * np.pi * (day_of_year - 15) / 365.25)

    # 3) Weekly seasonality - General Ward dips on weekends, ICU near-flat
    if dept_name == "General Ward":
        weekly_cycle = np.where(day_of_week >= 5, -cfg["weekly_amp"], cfg["weekly_amp"] * 0.4)
    else:
        weekly_cycle = np.where(day_of_week >= 5, cfg["weekly_amp"] * 0.5, 0.0)

    # 4) Holiday effect - elective admissions drop, but ICU/ER ticks up slightly
    holiday_effect = np.zeros(n)
    holiday_dates = pd.to_datetime(holidays)
    for hd in holiday_dates:
        mask = (dates - hd).days.values
        for offset, eff_general, eff_icu in [(0, -0.08, 0.02), (-1, -0.03, 0.0), (1, -0.03, 0.01)]:
            idx = np.where(mask == offset)[0]
            if len(idx):
                holiday_effect[idx] += eff_general if dept_name == "General Ward" else eff_icu

    # 5) Surge events (gaussian bumps)
    surge_effect = np.zeros(n)
    for start, dur, height, depts in SURGE_EVENTS:
        if dept_name in depts:
            surge_effect += gaussian_bump(dates, start, dur, height)

    # 6) Random noise (AR(1) style for realism)
    noise = np.zeros(n)
    eps = rng.normal(0, cfg["noise_std"], size=n)
    phi = 0.5
    for i in range(1, n):
        noise[i] = phi * noise[i - 1] + eps[i]
    noise += eps[0]

    occupancy_rate = trend + annual_cycle + weekly_cycle + holiday_effect + surge_effect + noise
    occupancy_rate = np.clip(occupancy_rate, 0.30, 0.99)

    occupied_beds = np.round(occupancy_rate * cfg["total_beds"]).astype(int)
    occupied_beds = np.clip(occupied_beds, 0, cfg["total_beds"])

    return occupied_beds, occupancy_rate


def derive_flows(occupied_beds, rng, avg_los):
    """Derive plausible daily admissions/discharges consistent with bed changes."""
    n = len(occupied_beds)
    admissions = np.zeros(n, dtype=int)
    discharges = np.zeros(n, dtype=int)

    for i in range(1, n):
        delta = occupied_beds[i] - occupied_beds[i - 1]
        # Baseline "turnover" - some patients always discharged & admitted
        baseline_turnover = max(1, int(occupied_beds[i - 1] / avg_los))
        baseline_turnover += rng.poisson(0.5)

        if delta >= 0:
            discharge_today = baseline_turnover
            admission_today = baseline_turnover + delta
        else:
            admission_today = max(0, baseline_turnover + delta)
            discharge_today = baseline_turnover - delta

        admissions[i] = max(0, admission_today)
        discharges[i] = max(0, discharge_today)

    admissions[0] = max(1, int(occupied_beds[0] / avg_los))
    discharges[0] = admissions[0]
    return admissions, discharges


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    records = []
    for dept_name, cfg in DEPARTMENTS.items():
        occupied_beds, occupancy_rate = build_department_series(dept_name, cfg, dates, HOLIDAYS, rng)
        avg_los = 7.5 if dept_name == "ICU" else 4.0
        admissions, discharges = derive_flows(occupied_beds, rng, avg_los)

        avg_los_series = np.clip(
            avg_los + rng.normal(0, 0.6, size=len(dates)) + 0.4 * np.sin(2 * np.pi * dates.dayofyear / 365.25),
            1.0, None,
        )

        staff_required = np.ceil(occupied_beds / cfg["nurse_ratio"]).astype(int)
        # Actual nurses on duty - hospitals staff to a rolling avg of recent demand,
        # so there's a realistic lag/mismatch worth detecting in the project.
        rolling_demand = pd.Series(staff_required).rolling(7, min_periods=1).mean().round().astype(int).values
        staff_on_duty = rolling_demand + rng.integers(-1, 2, size=len(dates))
        staff_on_duty = np.clip(staff_on_duty, 1, None)

        df = pd.DataFrame({
            "date": dates,
            "department": dept_name,
            "total_beds": cfg["total_beds"],
            "occupied_beds": occupied_beds,
            "available_beds": cfg["total_beds"] - occupied_beds,
            "occupancy_rate": np.round(occupancy_rate, 4),
            "admissions": admissions,
            "discharges": discharges,
            "avg_length_of_stay_days": np.round(avg_los_series, 2),
            "nurses_required": staff_required,
            "nurses_on_duty": staff_on_duty,
        })
        records.append(df)

    full_df = pd.concat(records, ignore_index=True)

    # Calendar features useful downstream
    full_df["day_of_week"] = full_df["date"].dt.day_name()
    full_df["is_weekend"] = full_df["date"].dt.dayofweek.isin([5, 6]).astype(int)
    full_df["month"] = full_df["date"].dt.month
    full_df["is_holiday"] = full_df["date"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)

    full_df = full_df.sort_values(["department", "date"]).reset_index(drop=True)

    out_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "hospital_bed_occupancy.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(out_path, index=False)
    print(f"Saved {len(full_df):,} rows to {out_path}")
    print(full_df.head(10))
    print(full_df["department"].value_counts())


if __name__ == "__main__":
    main()
