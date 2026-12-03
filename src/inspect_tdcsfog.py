
from pathlib import Path
import pandas as pd

# ==============================
# 1. Dataset Paths
# ==============================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "tdcsfog"
TRAIN_DIR = DATA_DIR / "train" / "tdcsfog"

METADATA_PATH = DATA_DIR / "tdcsfog_metadata.csv"
SUBJECTS_PATH = DATA_DIR / "subjects.csv"

# ==============================
# 2. Verify Dataset Files
# ==============================

files = sorted(TRAIN_DIR.glob("*.csv"))

print("=" * 60)
print("TDCSFOG DATASET VERIFICATION")
print("=" * 60)

print("Dataset location:", DATA_DIR)
print("Total recording files:", len(files))

if not files:
    raise FileNotFoundError("TDCSFOG files not found.")

# ==============================
# 3. Read Metadata
# ==============================

metadata = pd.read_csv(METADATA_PATH)
subjects = pd.read_csv(SUBJECTS_PATH)

print("\nMetadata Shape:", metadata.shape)
print("Metadata Columns:", metadata.columns.tolist())

print("\nMetadata Sample:")
print(metadata.head().to_string(index=False))

print("\nSubjects Shape:", subjects.shape)
print("Subjects Columns:", subjects.columns.tolist())

if "Subject" in metadata.columns:
    print("\nUnique Subjects:",
          metadata["Subject"].nunique())

# ==============================
# 4. Verify Recording IDs
# ==============================

expected_ids = set(metadata["Id"].astype(str))
downloaded_ids = {f.stem for f in files}

missing_ids = expected_ids - downloaded_ids
extra_ids = downloaded_ids - expected_ids

print("\nExpected Recordings:", len(expected_ids))
print("Downloaded Recordings:", len(downloaded_ids))
print("Missing Recordings:", len(missing_ids))
print("Extra Recordings:", len(extra_ids))

if missing_ids:
    print("Missing IDs:", sorted(missing_ids))

# ==============================
# 5. Inspect Sample Recording
# ==============================

df = pd.read_csv(files[0])

print("\nSample File:", files[0].name)
print("Sample Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head().to_string(index=False))

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

# ==============================
# 6. Sensor and Label Columns
# ==============================

sensor_cols = ["AccV", "AccML", "AccAP"]

label_cols = [
    "StartHesitation",
    "Turn",
    "Walking"
]

required_cols = ["Time"] + sensor_cols + label_cols

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:
    raise ValueError(
        f"Missing columns: {missing_cols}"
    )

print("\nSensor Statistics:")
print(df[sensor_cols].describe())

# ==============================
# 7. FoG Label Distribution
# ==============================

print("\nIndividual FoG Labels:")

for col in label_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))

# Combine all three FoG labels

df["FoG"] = (
    df[label_cols].eq(1).any(axis=1)
).astype(int)

print("\nCombined FoG Distribution:")
print(df["FoG"].value_counts())

# ==============================
# 8. Verification Summary
# ==============================

print("\n" + "=" * 60)

if not missing_ids and not extra_ids:
    print("All expected recording IDs are present.")
else:
    print("Recording mismatch detected.")

print("Dataset inspection completed.")
print("=" * 60)
