
from pathlib import Path
import json
import csv

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from cnn_bimamba_detection import (
    FoGCNNBiMamba,
    set_seed,
    run_epoch
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed_tdcsfog"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "tdcsfog_bimamba"

MODEL_PATH = MODEL_DIR / "best_tdcsfog_cnn_bimamba.pt"

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001
THRESHOLD = 0.5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


# ==========================================
# 2. LOAD TDCSFOG DATASET
# ==========================================

def load_split(split):

    path = DATA_DIR / f"{split}.npz"

    if not path.exists():
        raise FileNotFoundError(path)

    with np.load(path) as data:

        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

    if X.ndim != 3 or X.shape[1:] != (512, 3):
        raise ValueError(
            f"Invalid input shape: {X.shape}"
        )

    if y.ndim != 1 or len(X) != len(y):
        raise ValueError("X and y mismatch.")

    if not np.isfinite(X).all():
        raise ValueError("Invalid sensor values.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Both classes required.")

    print(f"\n{split.upper()} DATASET")
    print("X Shape:", X.shape)
    print("y Shape:", y.shape)
    print("Class Distribution:", np.bincount(y))

    X_tensor = torch.from_numpy(X).permute(
        0, 2, 1
    ).contiguous()

    y_tensor = torch.from_numpy(y)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    return dataset, y


# ==========================================
# 3. MAIN TRAINING PIPELINE
# ==========================================

def main():

    set_seed()

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("TDCSFOG CNN + BiMamba Detection")
    print("=" * 60)

    print("Device:", DEVICE)

    # Load training and validation data only

    train_dataset, train_labels = load_split(
        "train"
    )

    val_dataset, val_labels = load_split(
        "val"
    )

    # ======================================
    # 4. DATA LOADERS
    # ======================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # ======================================
    # 5. MODEL INITIALIZATION
    # ======================================

    model = FoGCNNBiMamba().to(DEVICE)

    print("\nModel Architecture:")
    print(model)

    # Verify input compatibility

    model.eval()

    with torch.no_grad():

        dummy = torch.zeros(
            1, 3, 512,
            device=DEVICE
        )

        output = model(dummy)

        if output.shape != (1, 2):
            raise ValueError(
                f"Unexpected output: {output.shape}"
            )

        if not torch.isfinite(output).all():
            raise ValueError("Non-finite output.")

    print("\nInput shape verification passed.")

    # ======================================
    # 6. CLASS WEIGHTS
    # ======================================

    counts = np.bincount(
        train_labels,
        minlength=2
    )

    weights = len(train_labels) / (
        2.0 * counts
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    print("\nClass Weights:", weights)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    # ======================================
    # 7. TRAINING AND VALIDATION
    # ======================================

    history_path = (
        RESULT_DIR / "training_history.csv"
    )

    best_val_f1 = -1.0
    best_epoch = 0

    print("\nStarting TDCSFOG Training...")
    print("Training Windows:", len(train_dataset))
    print("Validation Windows:", len(val_dataset))

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        for epoch in range(1, EPOCHS + 1):

            train_metrics = run_epoch(
                model,
                train_loader,
                criterion,
                optimizer
            )

            val_metrics = run_epoch(
                model,
                val_loader,
                criterion
            )

            row = {
                "epoch": epoch,

                **{
                    "train_" + key: value
                    for key, value
                    in train_metrics.items()
                },

                **{
                    "val_" + key: value
                    for key, value
                    in val_metrics.items()
                }
            }

            if epoch == 1:

                writer = csv.DictWriter(
                    file,
                    fieldnames=list(row.keys())
                )

                writer.writeheader()

            writer.writerow(row)
            file.flush()

            print(
                f"Epoch {epoch:02d}/{EPOCHS} | "
                f"Train Loss: "
                f"{train_metrics['loss']:.4f} | "
                f"Val Loss: "
                f"{val_metrics['loss']:.4f} | "
                f"Val Accuracy: "
                f"{val_metrics['accuracy']:.4f} | "
                f"Val Recall: "
                f"{val_metrics['recall']:.4f} | "
                f"Val F1: "
                f"{val_metrics['f1']:.4f}",
                flush=True
            )

            # Save best model using validation F1

            if val_metrics["f1"] > best_val_f1:

                best_val_f1 = val_metrics["f1"]
                best_epoch = epoch

                summary = {
                    "dataset": "TDCSFOG",
                    "architecture": "FoGCNNBiMamba",
                    "epoch": epoch,
                    "seed": SEED,
                    "threshold": THRESHOLD,
                    "window_size": 512,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LR,
                    "validation": val_metrics
                }

                torch.save(
                    {
                        "model_state_dict":
                            model.state_dict(),
                        **summary
                    },
                    MODEL_PATH
                )

                with open(
                    RESULT_DIR / "best_validation.json",
                    "w",
                    encoding="utf-8"
                ) as output:

                    json.dump(
                        summary,
                        output,
                        indent=4
                    )

                print("Best model saved.")

    # ======================================
    # 8. FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 60)
    print("TDCSFOG CNN + BiMamba TRAINING COMPLETED")
    print("=" * 60)

    print("Best Epoch:", best_epoch)

    print(
        f"Best Validation F1: "
        f"{best_val_f1 * 100:.2f}%"
    )

    print("Model saved:", MODEL_PATH)
    print("Results saved:", RESULT_DIR)

    print("Test dataset was not used.")


if __name__ == "__main__":
    main()
