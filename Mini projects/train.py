import numpy as np
import pandas as pd
import pickle
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from model import build_lstm_model, get_callbacks

# ── Config ────────────────────────────────────────────────────
SEQ_LEN  = 10   # Use last 10 balls as one input sequence
FEATURES = ["score", "wickets", "runs_required",
            "balls_remaining", "crr", "rrr", "recent_rr"]
EPOCHS   = 30
BATCH    = 32
# ─────────────────────────────────────────────────────────────


def create_sequences(df):
    """
    Converts ball-by-ball data into fixed-length sequences.
    Each sequence = SEQ_LEN consecutive balls from the same match.
    Label = result of that match (1=win, 0=loss).
    """
    X, y = [], []

    for match_id, group in df.groupby("match_id"):
        group = group.reset_index(drop=True)
        vals   = group[FEATURES].values
        labels = group["result"].values

        if len(vals) < SEQ_LEN:
            continue  # Skip very short innings

        for i in range(SEQ_LEN, len(vals)):
            X.append(vals[i - SEQ_LEN : i])
            y.append(labels[i])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train():
    # 1. Load features
    features_path = "data/processed/features.csv"
    if not os.path.exists(features_path):
        raise FileNotFoundError("Run feature_engineering.py first to generate features.csv")

    df = pd.read_csv(features_path)
    print(f"Loaded features: {df.shape}")

    # 2. Handle missing/infinite values
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    # 3. Scale features
    scaler = MinMaxScaler()
    df[FEATURES] = scaler.fit_transform(df[FEATURES])

    os.makedirs("models", exist_ok=True)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("Scaler saved to models/scaler.pkl")

    # 4. Create sequences
    print("Generating sequences...")
    X, y = create_sequences(df)
    print(f"X shape: {X.shape}, y shape: {y.shape}")

    # 5. Train / Val / Test split (70 / 15 / 15)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    # Save test set for evaluation
    np.save("models/X_test.npy", X_test)
    np.save("models/y_test.npy", y_test)

    # 6. Build and train model
    model = build_lstm_model(input_shape=(SEQ_LEN, len(FEATURES)))
    callbacks = get_callbacks("models/best_model.h5")

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH,
        callbacks=callbacks,
        verbose=1
    )

    # 7. Save final model and history
    model.save("models/cricket_model.h5")
    print("Model saved to models/cricket_model.h5")

    history_df = pd.DataFrame(history.history)
    history_df.to_csv("models/training_history.csv", index=False)
    print("Training history saved to models/training_history.csv")

    return history


if __name__ == "__main__":
    train()
