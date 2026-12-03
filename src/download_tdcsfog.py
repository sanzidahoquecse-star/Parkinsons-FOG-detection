import kagglehub
import pandas as pd
from pathlib import Path
import shutil

COMPETITION = "tlvmc-parkinsons-freezing-gait-prediction"

OUTPUT = Path("data/tdcsfog")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Download metadata
for filename in ["tdcsfog_metadata.csv", "subjects.csv"]:
    path = kagglehub.competition_download(
        COMPETITION,
        path=filename
    )
    shutil.copy2(path, OUTPUT / filename)

# Read recording IDs
metadata = pd.read_csv(OUTPUT / "tdcsfog_metadata.csv")

recording_ids = metadata["Id"].unique()

print("Total recordings:", len(recording_ids))

# Download only TDCSFOG recordings
train_dir = OUTPUT / "train" / "tdcsfog"
train_dir.mkdir(parents=True, exist_ok=True)

for i, recording_id in enumerate(recording_ids, 1):

    filename = f"{recording_id}.csv"
    destination = train_dir / filename

    if destination.exists() and destination.stat().st_size > 0:
        continue

    path = kagglehub.competition_download(
        COMPETITION,
        path=f"train/tdcsfog/{filename}"
    )

    shutil.copy2(path, destination)

    print(f"[{i}/{len(recording_ids)}] Downloaded: {filename}")

print("TDCSFOG download completed!")
