import pandas as pd
import numpy as np
import os


def engineer_features(df):
    """
    Generates ball-by-ball features for the 2nd innings (chasing team).
    Features: score, wickets, runs_required, balls_remaining, crr, rrr
    Target: result (1 = batting team wins, 0 = loses)
    """
    records = []

    match_groups = df.groupby("match_id")
    total_matches = len(match_groups)
    processed = 0

    for match_id, match in match_groups:
        match = match.sort_values(["innings", "over", "ball"]).reset_index(drop=True)

        # --- Calculate target from 1st innings ---
        innings1 = match[match["innings"] == 1]
        innings2 = match[match["innings"] == 2]

        if innings1.empty or innings2.empty:
            continue

        runs_1st = innings1["runs_off_bat"].sum() + innings1["extras"].sum()
        target = int(runs_1st) + 1  # Target = 1st innings total + 1

        # --- Determine winner ---
        winner = None
        if "winner" in match.columns:
            winner = match["winner"].dropna().iloc[0] if not match["winner"].dropna().empty else None

        batting_team = innings2["batting_team"].iloc[0]
        result = 1 if winner == batting_team else 0

        total_balls = 120  # T20 format (20 overs x 6 balls)
        score = 0
        wickets = 0
        balls_bowled = 0
        recent_runs = []  # Track last 6 balls for recent run rate

        for _, row in innings2.iterrows():
            ball_runs = row.get("runs_off_bat", 0) + row.get("extras", 0)
            is_wicket = 1 if str(row.get("wicket_type", "")) not in ["", "nan"] else 0

            score += ball_runs
            wickets += is_wicket
            balls_bowled += 1

            recent_runs.append(ball_runs)
            if len(recent_runs) > 6:
                recent_runs.pop(0)

            runs_required = max(target - score, 0)
            balls_remaining = max(total_balls - balls_bowled, 0)
            crr = round((score / balls_bowled) * 6, 2) if balls_bowled > 0 else 0.0
            rrr = round((runs_required / balls_remaining) * 6, 2) if balls_remaining > 0 else 99.0
            recent_rr = round(sum(recent_runs), 2)

            records.append({
                "match_id": match_id,
                "balls_bowled": balls_bowled,
                "score": score,
                "wickets": wickets,
                "runs_required": runs_required,
                "balls_remaining": balls_remaining,
                "crr": crr,
                "rrr": rrr,
                "recent_rr": recent_rr,
                "result": result
            })

        processed += 1
        if processed % 100 == 0:
            print(f"Processed {processed}/{total_matches} matches...")

    features_df = pd.DataFrame(records)
    print(f"Feature engineering complete. Total records: {len(features_df)}")
    return features_df


def save_features(df, out_path="data/processed/features.csv"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved features to {out_path}")


if __name__ == "__main__":
    df = pd.read_csv("data/processed/raw_merged.csv")
    features = engineer_features(df)
    save_features(features)
