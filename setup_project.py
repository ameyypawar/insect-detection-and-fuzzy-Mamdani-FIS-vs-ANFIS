"""Extract dataset from archive.zip and validate."""
import os
import zipfile
import shutil
from config import DATA_DIR, ARCHIVE_PATH, OUTPUT_DIR, PROJECT_DIR


def setup():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_parent = os.path.join(PROJECT_DIR, "data")
    os.makedirs(data_parent, exist_ok=True)

    if os.path.exists(DATA_DIR) and len(os.listdir(DATA_DIR)) > 0:
        print("Dataset already extracted.")
    else:
        print(f"Extracting {ARCHIVE_PATH} ...")
        with zipfile.ZipFile(ARCHIVE_PATH, "r") as z:
            z.extractall(data_parent)
        print("Extraction complete.")

    # Validate
    if not os.path.isdir(DATA_DIR):
        print(f"ERROR: Expected directory not found: {DATA_DIR}")
        return False

    classes = sorted(
        d for d in os.listdir(DATA_DIR)
        if os.path.isdir(os.path.join(DATA_DIR, d))
    )
    print(f"\nFound {len(classes)} classes:")
    total = 0
    for c in classes:
        count = len(os.listdir(os.path.join(DATA_DIR, c)))
        total += count
        print(f"  {c}: {count} images")
    print(f"\nTotal images: {total}")
    return True


if __name__ == "__main__":
    setup()
