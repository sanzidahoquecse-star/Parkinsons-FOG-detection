
from pathlib import Path
import random
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from cnn_model import FoGCNN

# 1. Configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed_tdcsfog"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "tdcsfog_baseline"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "best_tdcsfog_cnn.pt"

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# 2. Load Dataset

def load_dataset(split):

    path = DATA_DIR / f"{split}.npz"

    with np.load(path) as data:

        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.int64)

    if X.ndim != 3 or X.shape[1:] != (512, 3):
        raise ValueError(f"Invalid shape: {X.shape}")

    if len(X) != len(y):
        raise ValueError("X and y length mismatch.")

    if not np.isfinite(X).all():
        raise ValueError("Invalid sensor values.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Invalid or missing classes.")

    print(f"\n{split.upper()} Dataset")
    print("X Shape:", X.shape)
    print("y Shape:", y.shape)
    print("Class Distribution:", np.bincount(y))

    X = torch.from_numpy(X).permute(0, 2, 1)
    y_tensor = torch.from_numpy(y)

    dataset = TensorDataset(X, y_tensor)

    return dataset, y


train_dataset, y_train = load_dataset("train")
val_dataset, _ = load_dataset("val")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# 3. Class Weights

class_counts = np.bincount(
    y_train, minlength=2
)

class_weights = len(y_train) / (
    2.0 * class_counts
)

weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nClass Weights:", class_weights)


# 4. CNN Model

model = FoGCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss(
    weight=weights
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nCNN Architecture:")
print(model)


# 5. Evaluation Function

def evaluate(loader):

    model.eval()

    actual = []
    predicted = []

    with torch.no_grad():

        for X, y in loader:

            X = X.to(DEVICE)

            outputs = model(X)

            predictions = outputs.argmax(dim=1)

            actual.extend(y.numpy().tolist())

            predicted.extend(
                predictions.cpu().numpy().tolist()
            )

    metrics = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predicted
        )
    }

    return metrics, actual, predicted


# 6. Model Training

best_f1 = -1.0
best_epoch = 0
history = []

print("\nStarting TDCSFOG CNN Training...")

for epoch in range(1, EPOCHS + 1):

    model.train()

    total_loss = 0.0

    for X, y in train_loader:

        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X)

        loss = criterion(outputs, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    train_loss = total_loss / len(train_dataset)

    val_metrics, _, _ = evaluate(val_loader)

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        **val_metrics
    })

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Loss: {train_loss:.4f} | "
        f"Val Accuracy: {val_metrics['accuracy']:.4f} | "
        f"Val Recall: {val_metrics['recall']:.4f} | "
        f"Val F1: {val_metrics['f1']:.4f}"
    )

    if val_metrics["f1"] > best_f1:

        best_f1 = val_metrics["f1"]
        best_epoch = epoch

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print("Best model saved.")


# 7. Save Training History

pd.DataFrame(history).to_csv(
    RESULT_DIR / "training_history.csv",
    index=False
)

print("\nTraining Completed!")
print("Best Epoch:", best_epoch)
print("Best Validation F1:", best_f1)


# 8. Final Test Evaluation

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

test_dataset, _ = load_dataset("test")

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_metrics, actual, predicted = evaluate(
    test_loader
)

print("\n" + "=" * 50)
print("TDCSFOG BASELINE CNN TEST RESULTS")
print("=" * 50)

for name, value in test_metrics.items():

    print(f"{name}: {value * 100:.2f}%")


# 9. Confusion Matrix

cm = confusion_matrix(
    actual, predicted, labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

report = classification_report(
    actual,
    predicted,
    labels=[0, 1],
    target_names=["Non-FoG", "FoG"],
    zero_division=0
)

print("\nClassification Report:")
print(report)


# 10. Save Results

results = {
    "model": "Baseline CNN",
    "dataset": "TDCSFOG",
    "seed": SEED,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LEARNING_RATE,
    "best_epoch": best_epoch,
    "best_validation_f1": best_f1,
    "test_metrics": test_metrics,
    "confusion_matrix": cm.tolist()
}

with open(
    RESULT_DIR / "metrics.json", "w"
) as f:

    json.dump(results, f, indent=4)

with open(
    RESULT_DIR / "classification_report.txt", "w"
) as f:

    f.write(report)

pd.DataFrame({
    "actual": actual,
    "predicted": predicted
}).to_csv(
    RESULT_DIR / "test_predictions.csv",
    index=False
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Non-FoG", "FoG"]
)

disp.plot(cmap="Blues")

plt.title("TDCSFOG Baseline CNN")
plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

print("\nModel saved:", MODEL_PATH)
print("Results saved:", RESULT_DIR)

print("\nTDCSFOG CNN TRAINING AND EVALUATION COMPLETED!")
