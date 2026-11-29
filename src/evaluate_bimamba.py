
import csv
import json
from pathlib import Path

import numpy as np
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
    roc_auc_score,
    ConfusionMatrixDisplay
)

from cnn_model import FoGCNN, load_split
from cnn_bimamba_detection import FoGCNNBiMamba


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "bimamba_evaluation"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 32


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

def load_model(model, filename, wrapped=False):

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    if wrapped:

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        threshold = float(
            checkpoint["threshold"]
        )

    else:

        model.load_state_dict(checkpoint)
        threshold = 0.5

    model = model.to(DEVICE)
    model.eval()

    return model, threshold


# ==========================================
# 3. TEST MODEL
# ==========================================

def evaluate_model(
    name,
    model,
    filename,
    test_loader,
    wrapped=False
):

    model, threshold = load_model(
        model,
        filename,
        wrapped
    )

    actual = []
    probabilities = []

    print("\n" + "=" * 60)
    print("Evaluating:", name)
    print("Threshold:", threshold)
    print("=" * 60)

    with torch.inference_mode():

        for x, y in test_loader:

            x = x.to(DEVICE)

            logits = model(x)

            probs = torch.softmax(
                logits, dim=1
            )[:, 1]

            actual.extend(
                y.reshape(-1).cpu().tolist()
            )

            probabilities.extend(
                probs.cpu().tolist()
            )

    actual = np.asarray(actual)

    probabilities = np.asarray(
        probabilities
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite model probabilities."
        )

    if wrapped:

        predicted = (
            probabilities >= threshold
        ).astype(int)

    else:

        predicted = (
            probabilities > 0.5
        ).astype(int)

    cm = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    metrics = {

        "model": name,

        "threshold": threshold,

        "accuracy": accuracy_score(
            actual, predicted
        ),

        "precision": precision_score(
            actual,
            predicted,
            zero_division=0
        ),

        "recall": recall_score(
            actual,
            predicted,
            zero_division=0
        ),

        "f1": f1_score(
            actual,
            predicted,
            zero_division=0
        ),

        "balanced_accuracy":
            balanced_accuracy_score(
                actual, predicted
            ),

        "specificity": float(
            tn / (tn + fp)
        ),

        "roc_auc": roc_auc_score(
            actual,
            probabilities
        )
    }

    output_dir = RESULT_DIR / name

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save metrics

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                **metrics,
                "confusion_matrix": cm.tolist()
            },
            file,
            indent=4
        )

    # Classification report

    report = classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Non-FoG", "FoG"],
        zero_division=0
    )

    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report)

    # Save individual predictions

    with open(
        output_dir / "test_predictions.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "window_index",
            "actual",
            "fog_probability",
            "predicted"
        ])

        for i in range(len(actual)):

            writer.writerow([
                i,
                actual[i],
                probabilities[i],
                predicted[i]
            ])

    # Confusion matrix

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Non-FoG", "FoG"]
    )

    display.plot(cmap="Blues")

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        output_dir / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(cm)

    for key, value in metrics.items():

        if key not in ["model", "threshold"]:

            print(
                f"{key}: {value * 100:.2f}%"
            )

    return metrics


# ==========================================
# 4. MODEL COMPARISON CHART
# ==========================================

def create_comparison_chart(results):

    names = [
        "Baseline CNN",
        "Optimized CNN",
        "CNN + BiMamba"
    ]

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy"
    ]

    metric_labels = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Balanced Accuracy"
    ]

    x = np.arange(len(metric_names))
    width = 0.25

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for i, result in enumerate(results):

        values = [
            result[metric] * 100
            for metric in metric_names
        ]

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=names[i]
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            fontsize=8,
            padding=2
        )

    ax.set_ylabel("Performance (%)")

    ax.set_title(
        "DAPHNET FoG Detection: Test Comparison"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)

    ax.set_ylim(0, 110)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close()


# ==========================================
# 5. MAIN EVALUATION PIPELINE
# ==========================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("FINAL FoG DETECTION EVALUATION")
    print("=" * 60)

    print("Device:", DEVICE)

    required_models = [

        "best_fog_cnn.pt",

        "best_fog_cnn_improved.pt",

        "best_fog_cnn_bimamba.pt"
    ]

    for filename in required_models:

        if not (MODEL_DIR / filename).exists():

            raise FileNotFoundError(
                f"Missing model: {filename}"
            )

    test_dataset, test_labels = load_split(
        "test"
    )

    if set(
        np.asarray(test_labels).reshape(-1)
    ) != {0, 1}:

        raise ValueError(
            "Test data must contain both classes."
        )

    print(
        "Test windows:",
        len(test_dataset)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    results = []

    # Model 1: Baseline CNN

    results.append(

        evaluate_model(
            "baseline_cnn",
            FoGCNN(),
            "best_fog_cnn.pt",
            test_loader,
            wrapped=False
        )
    )

    # Model 2: Optimized CNN

    results.append(

        evaluate_model(
            "optimized_cnn",
            FoGCNN(),
            "best_fog_cnn_improved.pt",
            test_loader,
            wrapped=True
        )
    )

    # Model 3: CNN + BiMamba

    results.append(

        evaluate_model(
            "cnn_bimamba",
            FoGCNNBiMamba(),
            "best_fog_cnn_bimamba.pt",
            test_loader,
            wrapped=True
        )
    )

    # Save comparison table

    with open(
        RESULT_DIR / "model_comparison.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                results[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(results)

    create_comparison_chart(results)

    print("\n" + "=" * 75)
    print("FINAL TEST PERFORMANCE COMPARISON")
    print("=" * 75)

    print(
        f"{'Model':<20}"
        f"{'Accuracy':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
    )

    for result in results:

        print(
            f"{result['model']:<20}"
            f"{result['accuracy'] * 100:>11.2f}%"
            f"{result['precision'] * 100:>11.2f}%"
            f"{result['recall'] * 100:>11.2f}%"
            f"{result['f1'] * 100:>11.2f}%"
        )

    print("\nEvaluation completed successfully.")

    print(
        "Results saved in:",
        RESULT_DIR
    )


if __name__ == "__main__":
    main()
