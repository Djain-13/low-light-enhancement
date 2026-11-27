"""
Creates stratified train/val/test splits from data/manifest.csv.
Stratifies by class_name so all 12 classes are represented proportionally
in each split. Writes image file paths, one per line, to:
    data/splits/train.txt
    data/splits/val.txt
    data/splits/test.txt

Split ratio: 70% train / 15% val / 15% test

Run from project root:
    python data/make_splits.py
"""

import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

MANIFEST_PATH = Path("data/manifest.csv")
SPLITS_DIR = Path("data/splits")

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

RANDOM_SEED = 42


def make_splits():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"{MANIFEST_PATH} not found. Run data/build_manifest.py first."
        )

    df = pd.read_csv(MANIFEST_PATH)
    print(f"Loaded manifest: {len(df)} images across {df['class_name'].nunique()} classes")

    # First split: train vs (val+test), stratified by class
    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_RATIO,
        stratify=df["class_name"],
        random_state=RANDOM_SEED,
    )

    # Second split: val vs test, from the remaining (val+test) portion
    val_relative_size = VAL_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_relative_size,
        stratify=temp_df["class_name"],
        random_state=RANDOM_SEED,
    )

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = SPLITS_DIR / f"{split_name}.txt"
        with open(out_path, "w", encoding="utf-8") as f:
            for path in split_df["image_path"]:
                f.write(f"{path}\n")
        print(f"\n{split_name}: {len(split_df)} images -> {out_path}")
        print(split_df["class_name"].value_counts())

    print(f"\nTotal: {len(train_df)} train / {len(val_df)} val / {len(test_df)} test")


if __name__ == "__main__":
    make_splits()