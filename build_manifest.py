"""
Scans data/raw_exdark/<ClassName>/*.jpg and builds a manifest CSV
with one row per image: image_path, class_name.

Run from project root:
    python data/build_manifest.py
"""

import os
import pandas as pd
from pathlib import Path

RAW_DATA_DIR = Path("data/raw_exdark")
OUTPUT_CSV = Path("data/manifest.csv")

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def build_manifest():
    if not RAW_DATA_DIR.exists():
        raise FileNotFoundError(
            f"{RAW_DATA_DIR} not found. Make sure ExDark is extracted into data/raw_exdark/ "
            f"with class folders (Bicycle, Boat, ...) directly inside it."
        )

    rows = []
    class_folders = sorted([d for d in RAW_DATA_DIR.iterdir() if d.is_dir()])

    if not class_folders:
        raise ValueError(
            f"No class folders found inside {RAW_DATA_DIR}. "
            f"Did you flatten the nested ExDark/ subfolder?"
        )

    print(f"Found {len(class_folders)} class folders: {[c.name for c in class_folders]}")

    for class_dir in class_folders:
        class_name = class_dir.name
        image_files = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix in VALID_EXTENSIONS
        ]
        print(f"  {class_name}: {len(image_files)} images")

        for img_path in image_files:
            rows.append({
                "image_path": str(img_path.as_posix()),
                "class_name": class_name,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\nTotal images indexed: {len(df)}")
    print(f"Manifest saved to: {OUTPUT_CSV}")
    print(f"\nClass distribution:\n{df['class_name'].value_counts()}")


if __name__ == "__main__":
    build_manifest()
