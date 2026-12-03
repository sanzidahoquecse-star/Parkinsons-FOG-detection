
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    roc_auc_score
)

from cnn_bimamba_tdcsfog import (
    FoGCNNBiMamba,
    load_split
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" /
    "best_tdcsfog_cnn_bimamba.pt"
)

RESULT_DIR = (
    ROOT / "results" /
    "tdcsfog_bimamba_evaluation"
)

BATCH_SIZE = 64

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. MAIN EVALUATION
# ==========================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("TDCSFOG CNN + BiMamba Testing")
    print("=" * 60)

    print("Device:", DEVICE)

    # ======================================
    # 3. LOAD TEST DATA
    # ======================================

    test_dataset, y_true = load_split("test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Test Windows:", len(test_dataset))

    # ======================================
    # 4. LOAD SAVED MODEL
    # ======================================

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model = FoGCNNBiMamba().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    threshold = float(
        checkpoint["threshold"]
    )

    print("Model loaded successfully.")
    print("Best Epoch:", checkpoint["epoch"])
    print("Threshold:", threshold)

    # ======================================
    # 5. TEST PREDICTIONS
    # ======================================

    probabilities = []

    print("\nStarting test evaluation...")

    with torch.inference_mode():

        for batch_id, (X, y) in enumerate(
            test_loader, start=1
        ):

            X = X.to(DEVICE)

            logits = model(X)

            probs = torch.softmax(
                logits, dim=1
            )[:, 1]

            probabilities.extend(
                probs.cpu().numpy().tolist()
            )

            if (
                batch_id % 10 == 0
                or batch_id == len(test_loader)
            ):
                print(
                    f"Testing Batch "
                    f"{batch_id}/{len(test_loader)}",
                    flush=True
                )

    probabilities = np.asarray(probabilities)

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid probabilities.")

    if len(probabilities) != len(y_true):
        raise ValueError("Prediction length mismatch.")

    y_pred = (
        probabilities >= threshold
    ).astype(np.int64)

    # ======================================
    # 6. EVALUATION METRICS
    # ======================================

    cm = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "dataset": "TDCSFOG",
        "model": "CNN + BiMamba",
        "best_epoch": int(checkpoint["epoch"]),
        "threshold": threshold,
        "test_windows": len(y_true),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "specificity": float(
            tn / (tn + fp)
        ),

        "roc_auc": float(
            roc_auc_score(
                y_true, probabilities
            )
        ),

        "confusion_matrix": cm.tolist()
    }

    # ======================================
    # 7. DISPLAY RESULTS
    # ======================================

    print("\n" + "=" * 60)
    print("FINAL TDCSFOG TEST RESULTS")
    print("=" * 60)

    for key in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "specificity",
        "roc_auc"
    ]:

        print(
            f"{key.upper()}: "
            f"{metrics[key] * 100:.2f}%"
        )

    print("\nConfusion Matrix:")
    print(cm)

    print("\nTrue Negative:", tn)
    print("False Positive:", fp)
    print("False Negative:", fn)
    print("True Positive:", tp)

    # ======================================
    # 8. SAVE METRICS
    # ======================================

    with open(
        RESULT_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    # ======================================
    # 9. CLASSIFICATION REPORT
    # ======================================

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Non-FoG", "FoG"],
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    with open(
        RESULT_DIR / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # ======================================
    # 10. SAVE TEST PREDICTIONS
    # ======================================

    predictions = pd.DataFrame({
        "window_index": np.arange(len(y_true)),
        "true_label": y_true,
        "predicted_label": y_pred,
        "fog_probability": probabilities
    })

    predictions.to_csv(
        RESULT_DIR / "test_predictions.csv",
        index=False
    )

    # ======================================
    # 11. CONFUSION MATRIX PLOT
    # ======================================

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-FoG", "FoG"]
    )

    display.plot(
        cmap="Blues",
        values_format="d",
        ax=ax
    )

    ax.set_title(
        "TDCSFOG CNN + BiMamba\nConfusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        RESULT_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close(fig)

    # ======================================
    # 12. FINAL SUMMARY
    # ======================================

    print("\nResults saved:", RESULT_DIR)

    print(
        "\nTDCSFOG CNN + BiMamba "
        "TESTING COMPLETED!"
    )


if __name__ == "__main__":
    main()
