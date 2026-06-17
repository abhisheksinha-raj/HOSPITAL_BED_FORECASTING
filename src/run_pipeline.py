"""
run_pipeline.py
-----------------
End-to-end pipeline:
    1. Load raw data (generate if missing)
    2. EDA plots
    3. Feature engineering
    4. Train & compare models (per department)
    5. Plot results (actual vs predicted, feature importance, model comparison)
    6. Recursive future forecast (next FORECAST_HORIZON days)
    7. Translate forecasts into staffing/triage recommendations
    8. Save all metrics, predictions, forecasts & figures to outputs/
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from features import build_feature_table, build_simple_feature_table
from models import run_model_comparison, feature_importance, train_gradient_boosting, time_train_test_split
from forecast import recursive_forecast
from staffing import staffing_plan, summarize_staffing_plan
import visualize as viz

DEPARTMENTS = ["ICU", "General Ward"]
TEST_SIZE = 90
FORECAST_HORIZON = 14
OUT_DIR = ROOT / "outputs"


def main():
    raw_path = ROOT / "data" / "raw" / "hospital_bed_occupancy.csv"
    if not raw_path.exists():
        from generate_data import main as gen_main
        gen_main()

    raw_df = pd.read_csv(raw_path, parse_dates=["date"])

    # ---------------- EDA ----------------
    viz.plot_occupancy_overview(raw_df)
    viz.plot_weekly_seasonality(raw_df)
    viz.plot_monthly_seasonality(raw_df)

    all_results = {}
    all_metrics_rows = []

    for dept in DEPARTMENTS:
        slug = dept.lower().replace(" ", "_")
        sub = raw_df[raw_df["department"] == dept]

        # -------- Full feature table (with admissions/discharges) --------
        feat = build_feature_table(sub)
        results_df, preds_df, models, feature_cols, test_df = run_model_comparison(
            feat, target_col="occupancy_rate", test_size=TEST_SIZE
        )
        results_df["department"] = dept
        all_results[dept] = results_df
        all_metrics_rows.append(results_df)

        best_model_name = results_df.iloc[0]["model"]
        print(f"\n=== {dept}: model comparison ===")
        print(results_df.to_string(index=False))
        print(f"Best model: {best_model_name}")

        best_col_map = {
            "Seasonal Naive (t-7)": "Seasonal Naive",
            "7-Day Moving Average": "Moving Average (7d)",
            "Ridge Regression": "Ridge Regression",
            "Random Forest": "Random Forest",
            "Gradient Boosting": "Gradient Boosting",
        }
        viz.plot_actual_vs_predicted(preds_df, dept, best_col_map[best_model_name], slug)

        fi = feature_importance(models["gradient_boosting"], feature_cols)
        viz.plot_feature_importance(fi, dept, slug)

        preds_df.to_csv(OUT_DIR / "forecasts" / f"{slug}_test_predictions.csv", index=False)

        # -------- Simple feature table (for recursive forecasting) --------
        simple_feat = build_simple_feature_table(sub, target_col="occupancy_rate")
        X_train, y_train, X_test, y_test, train_df, test_df2, feature_cols2 = time_train_test_split(
            simple_feat, "occupancy_rate", test_size=TEST_SIZE
        )
        gb_simple = train_gradient_boosting(X_train, y_train)

        future_fc = recursive_forecast(
            gb_simple, simple_feat[["date", "occupancy_rate"]],
            "occupancy_rate", horizon=FORECAST_HORIZON
        )
        future_fc.to_csv(OUT_DIR / "forecasts" / f"{slug}_future_forecast.csv", index=False)
        viz.plot_future_forecast(sub, future_fc, dept, slug, history_days=60)

        # -------- Staffing recommendations --------
        # Baseline "currently scheduled" staffing = trailing 28-day average
        # historical demand (i.e. what a hospital would likely be staffed to
        # *before* seeing this forecast).
        import numpy as np
        from staffing import DEPT_CONFIG
        cfg = DEPT_CONFIG[dept]
        trailing_avg_occupied = sub["occupied_beds"].tail(28).mean()
        current_staff_per_shift = int(np.ceil(trailing_avg_occupied / cfg["nurse_ratio"]))

        plan = staffing_plan(future_fc, dept, current_staff_per_shift=current_staff_per_shift)
        plan.to_csv(OUT_DIR / "forecasts" / f"{slug}_staffing_plan.csv", index=False)
        viz.plot_staffing_gap(plan, dept, slug)

        print(f"\n--- {dept}: {FORECAST_HORIZON}-day staffing summary ---")
        print(summarize_staffing_plan(plan))

    viz.plot_model_comparison(all_results)

    metrics_df = pd.concat(all_metrics_rows, ignore_index=True)
    metrics_df.to_csv(OUT_DIR / "model_comparison_metrics.csv", index=False)

    print("\nAll outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
