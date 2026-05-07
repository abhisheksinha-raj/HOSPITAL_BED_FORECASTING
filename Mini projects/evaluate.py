import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    accuracy_score, roc_auc_score, log_loss,
    confusion_matrix, classification_report, roc_curve
)


def evaluate(model_path="models/cricket_model.h5"):
    """
    Loads the saved model and test data, then prints all evaluation metrics
    and saves plots to models/ folder.
    """
    # 1. Load model and test data
    if not os.path.exists(model_path):
        raise FileNotFoundError("Train the model first using train.py")

    model   = load_model(model_path)
    X_test  = np.load("models/X_test.npy")
    y_test  = np.load("models/y_test.npy")

    print(f"Test samples: {len(y_test)}")

    # 2. Predictions
    y_pred_prob = model.predict(X_test, verbose=0).flatten()
    y_pred      = (y_pred_prob > 0.5).astype(int)

    # 3. Metrics
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_pred_prob)
    logloss = log_loss(y_test, y_pred_prob)

    print("\n" + "="*40)
    print("       MODEL EVALUATION RESULTS")
    print("="*40)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Log Loss  : {logloss:.4f}")
    print("="*40)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Loss", "Win"]))

    # 4. Confusion Matrix plot
    cm = confusion_matrix(y_test, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion matrix
    axes[0].imshow(cm, cmap="Blues")
    axes[0].set_title("Confusion Matrix", fontsize=14)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["Loss", "Win"])
    axes[0].set_yticks([0, 1]); axes[0].set_yticklabels(["Loss", "Win"])
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm[i][j]),
                         ha="center", va="center",
                         color="white" if cm[i][j] > cm.max()/2 else "black",
                         fontsize=16, fontweight="bold")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
    axes[1].plot(fpr, tpr, color="steelblue", lw=2, label=f"AUC = {auc:.3f}")
    axes[1].plot([0,1],[0,1], "k--", lw=1)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve", fontsize=14)
    axes[1].legend(loc="lower right")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("models/evaluation_plots.png", dpi=150)
    plt.show()
    print("Plots saved to models/evaluation_plots.png")

    # 5. Training history plot
    history_path = "models/training_history.csv"
    if os.path.exists(history_path):
        hist = pd.read_csv(history_path)
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))

        axes2[0].plot(hist["loss"],     label="Train Loss", color="tomato")
        axes2[0].plot(hist["val_loss"], label="Val Loss",   color="steelblue")
        axes2[0].set_title("Loss over Epochs")
        axes2[0].set_xlabel("Epoch"); axes2[0].set_ylabel("Loss")
        axes2[0].legend(); axes2[0].grid(True, alpha=0.3)

        axes2[1].plot(hist["accuracy"],     label="Train Acc", color="tomato")
        axes2[1].plot(hist["val_accuracy"], label="Val Acc",   color="steelblue")
        axes2[1].set_title("Accuracy over Epochs")
        axes2[1].set_xlabel("Epoch"); axes2[1].set_ylabel("Accuracy")
        axes2[1].legend(); axes2[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("models/training_curves.png", dpi=150)
        plt.show()
        print("Training curves saved to models/training_curves.png")

    return acc, auc, logloss


if __name__ == "__main__":
    evaluate()
