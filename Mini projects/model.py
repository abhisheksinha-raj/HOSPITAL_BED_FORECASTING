from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os


def build_lstm_model(input_shape):
    """
    Builds an LSTM-based binary classification model.
    input_shape: (sequence_length, num_features)
    """
    model = Sequential([
        LSTM(128, input_shape=input_shape, return_sequences=True),
        BatchNormalization(),
        Dropout(0.3),

        LSTM(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),

        Dense(32, activation="relu"),
        Dropout(0.2),

        Dense(1, activation="sigmoid")  # Win probability output
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("LSTM Model Summary:")
    model.summary()
    return model


def build_gru_model(input_shape):
    """
    Alternative GRU-based model (lighter and faster than LSTM).
    """
    model = Sequential([
        GRU(128, input_shape=input_shape, return_sequences=True),
        BatchNormalization(),
        Dropout(0.3),

        GRU(64, return_sequences=False),
        BatchNormalization(),
        Dropout(0.3),

        Dense(32, activation="relu"),
        Dropout(0.2),

        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("GRU Model Summary:")
    model.summary()
    return model


def get_callbacks(model_save_path="models/best_model.h5"):
    """
    Returns training callbacks:
    - EarlyStopping: stops if val_loss doesn't improve for 5 epochs
    - ModelCheckpoint: saves the best model automatically
    """
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_save_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]
    return callbacks
