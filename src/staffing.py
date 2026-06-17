"""
staffing.py
------------
Translate occupancy-rate forecasts into actionable operations
recommendations:

    1. Forecast occupied beds & required nursing staff
       (using department-specific nurse:patient ratios)
    2. Compare required vs. currently-scheduled staff -> staffing gap
    3. Assign a triage / capacity alert level based on occupancy thresholds

These thresholds are illustrative and should be calibrated with a
hospital's clinical & operations leadership in a real deployment.
"""

import numpy as np
import pandas as pd

# Department configuration (must match generate_data.py)
DEPT_CONFIG = {
    "ICU": {"total_beds": 30, "nurse_ratio": 2},
    "General Ward": {"total_beds": 150, "nurse_ratio": 5},
}

# Occupancy-rate thresholds -> alert level
ALERT_THRESHOLDS = [
    (0.95, "CRITICAL", "Near-full capacity. Activate surge protocols, "
                        "consider elective-admission deferrals & transfers."),
    (0.85, "HIGH", "Occupancy elevated. Pre-position float staff, "
                    "review discharge pipeline for early-discharge candidates."),
    (0.70, "ELEVATED", "Above-average demand expected. Confirm on-call "
                        "staff availability for the period."),
    (0.0, "NORMAL", "Occupancy within normal operating range. Standard staffing."),
]


def alert_level(occupancy_rate):
    for threshold, level, action in ALERT_THRESHOLDS:
        if occupancy_rate >= threshold:
            return level, action
    return "NORMAL", ALERT_THRESHOLDS[-1][2]


def staffing_plan(forecast_df, department, shifts_per_day=3, current_staff_per_shift=None):
    """
    Parameters
    ----------
    forecast_df : DataFrame with columns ['date', 'forecast'] (occupancy_rate)
    department : 'ICU' or 'General Ward'
    shifts_per_day : number of nursing shifts to staff per day (default 3 x 8h)
    current_staff_per_shift : optional int, current scheduled nurses/shift
                               (for gap analysis). If None, uses a 7-day
                               trailing-average heuristic (= forecast mean).

    Returns
    -------
    DataFrame with forecasted occupancy, required beds/nurses, alert level,
    and recommended action.
    """
    cfg = DEPT_CONFIG[department]
    df = forecast_df.copy()
    df["department"] = department
    df["forecasted_occupied_beds"] = np.round(df["forecast"] * cfg["total_beds"]).astype(int)
    df["nurses_required_per_shift"] = np.ceil(df["forecasted_occupied_beds"] / cfg["nurse_ratio"]).astype(int)
    df["total_nurse_shifts_per_day"] = df["nurses_required_per_shift"] * shifts_per_day

    if current_staff_per_shift is None:
        # naive heuristic: staff to the average of the forecast window
        current_staff_per_shift = int(np.ceil(
            (df["forecast"].mean() * cfg["total_beds"]) / cfg["nurse_ratio"]
        ))
    df["currently_scheduled_per_shift"] = current_staff_per_shift
    df["staffing_gap_per_shift"] = df["nurses_required_per_shift"] - df["currently_scheduled_per_shift"]

    levels_actions = df["forecast"].apply(alert_level)
    df["alert_level"] = levels_actions.apply(lambda x: x[0])
    df["recommended_action"] = levels_actions.apply(lambda x: x[1])

    cols = ["date", "department", "forecast", "forecasted_occupied_beds",
            "nurses_required_per_shift", "currently_scheduled_per_shift",
            "staffing_gap_per_shift", "alert_level", "recommended_action"]
    return df[cols].rename(columns={"forecast": "forecasted_occupancy_rate"})


def summarize_staffing_plan(plan_df):
    """Return a short text summary of a staffing plan for reporting."""
    n_critical = (plan_df["alert_level"] == "CRITICAL").sum()
    n_high = (plan_df["alert_level"] == "HIGH").sum()
    max_gap = plan_df["staffing_gap_per_shift"].max()
    total_extra_shifts = plan_df["staffing_gap_per_shift"].clip(lower=0).sum()

    lines = [
        f"Forecast horizon: {len(plan_df)} days "
        f"({plan_df['date'].min().date()} to {plan_df['date'].max().date()})",
        f"Days at HIGH alert: {n_high}",
        f"Days at CRITICAL alert: {n_critical}",
        f"Peak per-shift staffing gap: {max_gap:+d} nurse(s)",
        f"Total additional nurse-shifts needed over horizon: {int(total_extra_shifts)}",
    ]
    return "\n".join(lines)
