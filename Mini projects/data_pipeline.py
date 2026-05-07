import pandas as pd
import os

def load_data(raw_dir="data/raw"):
    """
    Loads all CSV files from the raw data directory and merges them.
    Returns a single merged DataFrame.
    """
    all_files = [f for f in os.listdir(raw_dir) if f.endswith(".csv")]
    
    if not all_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}. Please download data from https://cricsheet.org/")
    
    dfs = []
    for f in all_files:
        try:
            df = pd.read_csv(os.path.join(raw_dir, f))
            dfs.append(df)
        except Exception as e:
            print(f"Skipping {f}: {e}")
    
    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(all_files)} files. Total rows: {len(df)}")
    
    return df


def clean_data(df):
    """
    Cleans the raw merged DataFrame:
    - Drops rows with missing critical columns
    - Fills missing numeric values with 0
    - Resets index
    """
    critical_cols = ["match_id", "innings", "over", "ball", "batting_team", "bowling_team"]
    existing_critical = [c for c in critical_cols if c in df.columns]
    df = df.dropna(subset=existing_critical)

    # Fill missing runs/extras/wicket columns with 0 or empty
    if "runs_off_bat" in df.columns:
        df["runs_off_bat"] = df["runs_off_bat"].fillna(0)
    if "extras" in df.columns:
        df["extras"] = df["extras"].fillna(0)
    if "wicket_type" in df.columns:
        df["wicket_type"] = df["wicket_type"].fillna("")

    df = df.reset_index(drop=True)
    print(f"After cleaning: {len(df)} rows remaining.")
    return df


def save_merged(df, out_path="data/processed/raw_merged.csv"):
    """Saves the merged and cleaned DataFrame to a CSV."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved merged data to {out_path}")


if __name__ == "__main__":
    df = load_data("data/raw")
    df = clean_data(df)
    save_merged(df)
