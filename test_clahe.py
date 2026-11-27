"""
Runs CLAHE enhancement on a handful of sample images from the validation split
and saves side-by-side before/after comparisons so you can visually confirm
it's working before building the full evaluation pipeline.

Run from project root:
    python test_clahe.py
"""

import cv2
import numpy as np
import random
from pathlib import Path
from clahe_enhancer import apply_clahe

VAL_SPLIT_PATH = Path("data/splits/val.txt")
OUTPUT_DIR = Path("results/clahe_test")
NUM_SAMPLES = 6
RANDOM_SEED = 42


def main():
    if not VAL_SPLIT_PATH.exists():
        raise FileNotFoundError(f"{VAL_SPLIT_PATH} not found. Run data/make_splits.py first.")

    with open(VAL_SPLIT_PATH, "r") as f:
        image_paths = [line.strip() for line in f if line.strip()]

    random.seed(RANDOM_SEED)
    sample_paths = random.sample(image_paths, min(NUM_SAMPLES, len(image_paths)))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for img_path in sample_paths:
        image = cv2.imread(img_path)
        if image is None:
            print(f"  Could not read: {img_path}")
            continue

        enhanced = apply_clahe(image)

        # Resize both to the same height for a clean side-by-side if they differ
        h = min(image.shape[0], enhanced.shape[0])
        orig_resized = cv2.resize(image, (int(image.shape[1] * h / image.shape[0]), h))
        enh_resized = cv2.resize(enhanced, (int(enhanced.shape[1] * h / enhanced.shape[0]), h))

        # Side-by-side comparison with a thin white divider
        divider = np.full((h, 10, 3), 255, dtype=np.uint8)
        comparison = np.hstack([orig_resized, divider, enh_resized])

        out_name = Path(img_path).stem + "_comparison.jpg"
        out_path = OUTPUT_DIR / out_name
        cv2.imwrite(str(out_path), comparison)
        print(f"  Saved: {out_path}  (left=original, right=CLAHE-enhanced)")

    print(f"\nDone. Open the images in {OUTPUT_DIR} to check results.")


if __name__ == "__main__":
    main()