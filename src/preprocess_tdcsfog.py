
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Configuration

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "tdcsfog"
TRAIN_DIR = DATA_DIR / "train" / "tdcsfog"
METADATA_PATH = DATA_DIR / "tdcsfog_metadata.csv"

OUTPUT_DIR = ROOT / "data" / "processed_tdcsfog"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLING_RATE = 128
WINDOW_SIZE = 512
STRIDE = 256
SEED = 42

SENSOR_COLS = ["AccV", "AccML", "AccAP"]

LABEL_COLS = [
    "StartHesitation",
    "Turn",
    "Walking"
]

# 2. Load Metadata

metadata = pd.read_csv(
    METADATA_PATH,
    dtype={"Id": str, "Subject": str}
)

if metadata[["Id", "Subject"]].isna().any().any():
    raise ValueError("Missing metadata IDs.")

if metadata["Id"].duplicated().any():
    raise ValueError("Duplicate recording IDs.")

subjects = sorted(metadata["Subject"].unique())

print("Total Subjects:", len(subjects))
print("Total Recordings:", len(metadata))

# 3. Subject-wise Split

train_subjects, remaining_subjects = train_test_split(
    subjects,
    test_size=0.30,
    random_state=SEED
)

val_subjects, test_subjects = train_test_split(
    remaining_subjects,
    test_size=0.50,
    random_state=SEED
)

assert not set(train_subjects) & set(val_subjects)
assert not set(train_subjects) & set(test_subjects)
assert not set(val_subjects) & set(test_subjects)

print("\nTrain Subjects:", len(train_subjects))
print("Validation Subjects:", len(val_subjects))
print("Test Subjects:", len(test_subjects))

# 4. Load and Clean Recording

def load_recording(recording_id):

    path = TRAIN_DIR / f"{recording_id}.csv"

    required = ["Time"] + SENSOR_COLS + LABEL_COLS

    df = pd.read_csv(path, usecols=required)

    for col in required:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=required)

    valid_labels = df[LABEL_COLS].isin([0, 1]).all(axis=1)
    df = df.loc[valid_labels].copy()

    df = df.sort_values("Time")
    df = df.drop_duplicates(subset="Time")

    df["FoG"] = (
        df[LABEL_COLS].eq(1).any(axis=1)
    ).astype(np.int64)

    return df


# 5. Calculate Training Statistics

def calculate_statistics():

    train_metadata = metadata[
        metadata["Subject"].isin(train_subjects)
    ]

    total = np.zeros(3, dtype=np.float64)
    squared_total = np.zeros(3, dtype=np.float64)
    count = 0

    for recording_id in train_metadata["Id"]:

        df = load_recording(recording_id)

        values = df[SENSOR_COLS].to_numpy(
            dtype=np.float64
        )

        total += values.sum(axis=0)
        squared_total += (values ** 2).sum(axis=0)
        count += len(values)

    if count == 0:
        raise ValueError("No valid training samples.")

    mean = total / count

    variance = np.maximum(
        squared_total / count - mean ** 2,
        0
    )

    std = np.sqrt(variance)
    std[std < 1e-8] = 1.0

    return mean, std


print("\nCalculating training statistics...")

mean, std = calculate_statistics()

print("Mean:", mean)
print("Standard Deviation:", std)

np.savez(
    OUTPUT_DIR / "normalization_stats.npz",
    mean=mean,
    std=std
)

# 6. Window Creation

def create_windows(df):

    X = df[SENSOR_COLS].to_numpy(
        dtype=np.float32
    )

    y = df["FoG"].to_numpy(
        dtype=np.int64
    )

    time = df["Time"].to_numpy()

    X = ((X - mean) / std).astype(np.float32)

    windows = []
    labels = []

    for start in range(
        0,
        len(X) - WINDOW_SIZE + 1,
        STRIDE
    ):

        end = start + WINDOW_SIZE

        # Skip windows containing recording gaps

        if not np.all(
            np.diff(time[start:end]) == 1
        ):
            continue

        window = X[start:end]

        # FoG if at least 50% of samples are FoG

        label = int(
            y[start:end].mean() >= 0.50
        )

        windows.append(window)
        labels.append(label)

    return windows, labels


# 7. Process Each Split

def process_split(split_name, selected_subjects):

    selected_metadata = metadata[
        metadata["Subject"].isin(selected_subjects)
    ]

    all_windows = []
    all_labels = []
    all_subjects = []
    all_recordings = []

    total_files = len(selected_metadata)

    for i, (_, row) in enumerate(
        selected_metadata.iterrows(), start=1
    ):

        recording_id = row["Id"]
        subject_id = row["Subject"]

        df = load_recording(recording_id)

        windows, labels = create_windows(df)

        all_windows.extend(windows)
        all_labels.extend(labels)

        all_subjects.extend(
            [subject_id] * len(labels)
        )

        all_recordings.extend(
            [recording_id] * len(labels)
        )

        print(
            f"[{split_name}] "
            f"{i}/{total_files} "
            f"Windows: {len(windows)}"
        )

    if not all_windows:
        raise ValueError(
            f"No valid windows in {split_name}"
        )

    X = np.asarray(
        all_windows,
        dtype=np.float32
    )

    y = np.asarray(
        all_labels,
        dtype=np.int64
    )

    np.savez_compressed(
        OUTPUT_DIR / f"{split_name}.npz",
        X=X,
        y=y,
        subjects=np.asarray(all_subjects),
        recording_ids=np.asarray(all_recordings)
    )

    counts = np.bincount(y, minlength=2)

    print("\n" + "=" * 50)
    print(split_name.upper(), "SUMMARY")
    print("X Shape:", X.shape)
    print("y Shape:", y.shape)
    print("Non-FoG:", counts[0])
    print("FoG:", counts[1])
    print("=" * 50)

    if np.any(counts == 0):
        raise ValueError(
            f"Missing class in {split_name}"
        )

    return {
        "windows": len(y),
        "non_fog": int(counts[0]),
        "fog": int(counts[1])
    }


# 8. Process Train, Validation and Test

summary = {}

summary["train"] = process_split(
    "train", train_subjects
)

summary["val"] = process_split(
    "val", val_subjects
)

summary["test"] = process_split(
    "test", test_subjects
)

# 9. Save Split Information

split_info = {
    "sampling_rate": SAMPLING_RATE,
    "window_size": WINDOW_SIZE,
    "stride": STRIDE,
    "random_seed": SEED,
    "fog_label_threshold": 0.5,
    "sensor_columns": SENSOR_COLS,
    "train_subjects": list(train_subjects),
    "val_subjects": list(val_subjects),
    "test_subjects": list(test_subjects),
    "summary": summary
}

with open(
    OUTPUT_DIR / "split_info.json",
    "w"
) as f:
    json.dump(split_info, f, indent=4)

print("\nTDCSFOG PREPROCESSING COMPLETED!")
print("Saved to:", OUTPUT_DIR)
