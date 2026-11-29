
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score
)

from cnn_model import load_split


# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "cnn_bimamba"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.001
THRESHOLD = 0.5


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 2. MAMBA-STYLE SELECTIVE SSM
# ==========================================

class SelectiveSSM(nn.Module):

    def __init__(self, d_model=64, d_state=8):

        super().__init__()

        self.d_state = d_state
        self.inner = d_model * 2
        self.dt_rank = max(1, (d_model + 15) // 16)

        self.in_proj = nn.Linear(
            d_model,
            2 * self.inner,
            bias=False
        )

        self.conv = nn.Conv1d(
            self.inner,
            self.inner,
            kernel_size=4,
            groups=self.inner,
            padding=3
        )

        self.param_proj = nn.Linear(
            self.inner,
            self.dt_rank + 2 * d_state,
            bias=False
        )

        self.dt_proj = nn.Linear(
            self.dt_rank,
            self.inner
        )

        A = torch.arange(
            1,
            d_state + 1,
            dtype=torch.float32
        )

        self.A_log = nn.Parameter(
            A.log().repeat(self.inner, 1)
        )

        self.D = nn.Parameter(
            torch.ones(self.inner)
        )

        self.out_proj = nn.Linear(
            self.inner,
            d_model,
            bias=False
        )

        with torch.no_grad():

            dt = torch.exp(
                torch.empty(self.inner).uniform_(
                    np.log(0.001),
                    np.log(0.1)
                )
            )

            self.dt_proj.bias.copy_(
                dt + torch.log(-torch.expm1(-dt))
            )

    def forward(self, x):

        length = x.size(1)

        u, gate = self.in_proj(x).chunk(
            2, dim=-1
        )

        u = self.conv(
            u.transpose(1, 2)
        )[:, :, :length]

        u = F.silu(u.transpose(1, 2))

        params = self.param_proj(u)

        dt, B, C = params.split(
            [
                self.dt_rank,
                self.d_state,
                self.d_state
            ],
            dim=-1
        )

        dt = F.softplus(self.dt_proj(dt))

        A = -torch.exp(self.A_log)

        decay = torch.exp(
            dt.unsqueeze(-1) * A
        )

        drive = (
            dt.unsqueeze(-1)
            * B.unsqueeze(-2)
            * u.unsqueeze(-1)
        )

        # Parallel selective scan
        offset = 1

        while offset < length:

            drive = torch.cat(
                [
                    drive[:, :offset],
                    drive[:, offset:]
                    + decay[:, offset:]
                    * drive[:, :-offset]
                ],
                dim=1
            )

            decay = torch.cat(
                [
                    decay[:, :offset],
                    decay[:, offset:]
                    * decay[:, :-offset]
                ],
                dim=1
            )

            offset *= 2

        y = (
            drive * C.unsqueeze(-2)
        ).sum(dim=-1)

        y = y + self.D * u

        y = y * F.silu(gate)

        return self.out_proj(y)


# ==========================================
# 3. BIDIRECTIONAL MAMBA-STYLE BLOCK
# ==========================================

class BiMamba(nn.Module):

    def __init__(self, d_model=64):

        super().__init__()

        self.norm = nn.LayerNorm(d_model)

        self.forward_ssm = SelectiveSSM(d_model)
        self.backward_ssm = SelectiveSSM(d_model)

        self.fusion = nn.Linear(
            2 * d_model,
            d_model
        )

    def forward(self, x):

        normalized = self.norm(x)

        forward_output = self.forward_ssm(
            normalized
        )

        backward_output = self.backward_ssm(
            torch.flip(normalized, dims=[1])
        )

        backward_output = torch.flip(
            backward_output,
            dims=[1]
        )

        combined = torch.cat(
            [forward_output, backward_output],
            dim=-1
        )

        return x + self.fusion(combined)


# ==========================================
# 4. CNN + BIMAMBA MODEL
# ==========================================

class FoGCNNBiMamba(nn.Module):

    def __init__(self):

        super().__init__()

        self.cnn = nn.Sequential(

            nn.Conv1d(
                3, 32,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                32, 64,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(
                64, 128,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        self.projection = nn.Linear(128, 64)

        self.bimamba = BiMamba(d_model=64)

        self.classifier = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )

    def forward(self, x):

        # Input: (Batch, 3, 256)

        x = self.cnn(x)

        # CNN output: (Batch, 128, 64)

        x = x.transpose(1, 2)

        # Shape: (Batch, 64, 128)

        x = self.projection(x)

        x = self.bimamba(x)

        # Temporal average pooling
        x = x.mean(dim=1)

        return self.classifier(x)


# ==========================================
# 5. TRAINING AND VALIDATION
# ==========================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None
):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_weight = 0.0

    actual = []
    predicted = []

    with torch.set_grad_enabled(training):

        for x, y in loader:

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            if training:
                optimizer.zero_grad()

            logits = model(x)

            loss = criterion(logits, y)

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")

            if training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

            weight = criterion.weight[y].sum().item()

            total_loss += loss.item() * weight
            total_weight += weight

            probabilities = torch.softmax(
                logits.detach(),
                dim=1
            )[:, 1]

            predictions = (
                probabilities >= THRESHOLD
            ).long()

            actual.extend(y.cpu().tolist())

            predicted.extend(
                predictions.cpu().tolist()
            )

    return {

        "loss": total_loss / total_weight,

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

        "balanced_accuracy": balanced_accuracy_score(
            actual,
            predicted
        )
    }


# ==========================================
# 6. MAIN TRAINING PIPELINE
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
    print("CNN + BiMamba FoG Detection")
    print("=" * 60)

    print("Device:", DEVICE)

    train_dataset, train_labels = load_split(
        "train"
    )

    val_dataset, val_labels = load_split(
        "val"
    )

    for dataset, labels in [
        (train_dataset, train_labels),
        (val_dataset, val_labels)
    ]:

        if set(labels.tolist()) != {0, 1}:
            raise ValueError(
                "Both classes are required."
            )

        if dataset.tensors[0].shape[1:] != (3, 256):
            raise ValueError(
                "Expected input shape (N, 3, 256)."
            )

    print("Training windows:", len(train_dataset))
    print("Validation windows:", len(val_dataset))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = FoGCNNBiMamba().to(DEVICE)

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

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR
    )

    model_path = (
        MODEL_DIR / "best_fog_cnn_bimamba.pt"
    )

    history_path = (
        RESULT_DIR / "training_history.csv"
    )

    best_val_f1 = -1.0

    print("\nStarting training...", flush=True)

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
                f"Val Accuracy: "
                f"{val_metrics['accuracy']:.4f} | "
                f"Val Recall: "
                f"{val_metrics['recall']:.4f} | "
                f"Val F1: "
                f"{val_metrics['f1']:.4f}",
                flush=True
            )

            if val_metrics["f1"] > best_val_f1:

                best_val_f1 = val_metrics["f1"]

                summary = {
                    "architecture": "FoGCNNBiMamba",
                    "epoch": epoch,
                    "seed": SEED,
                    "threshold": THRESHOLD,
                    "validation": val_metrics
                }

                torch.save(
                    {
                        "model_state_dict":
                            model.state_dict(),
                        **summary
                    },
                    model_path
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

    print("\nTraining completed successfully.")

    print(
        f"Best Validation F1: "
        f"{best_val_f1 * 100:.2f}%"
    )

    print("Model saved:", model_path)

    print("Test dataset was not used.")


if __name__ == "__main__":
    main()
