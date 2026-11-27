"""
Saves side-by-side comparisons (original | CLAHE | Zero-DCE) for a few test images
and prints the mean brightness (0-255) of each, to diagnose what Zero-DCE is doing.

Run from project root:
    python test_zero_dce.py
"""

import random
from pathlib import Path

import cv2
import numpy as np

from clahe_enhancer import apply_clahe
from zero_dce_enhancer import apply_zero_dce

TEST_SPLIT_PATH = Path("data/splits/test.txt")
OUTPUT_DIR = Path("results/zero_dce_test")
NUM_SAMPLES = 8
SEED = 7
PANEL_HEIGHT = 400


def resize_to_height(img, h):
    return cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h))


def add_label(img, text):
    out = img.copy()
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def main():
    with open(TEST_SPLIT_PATH) as f:
        paths = [l.strip() for l in f if l.strip()]

    random.seed(SEED)
    sample = random.sample(paths, NUM_SAMPLES)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"{'image':<22}{'original':>10}{'CLAHE':>10}{'ZeroDCE':>10}   (mean brightness, 0-255)")
    for p in sample:
        img = cv2.imread(p)
        if img is None:
            continue
        clahe = apply_clahe(img)
        zdce = apply_zero_dce(img)

        name = Path(p).stem
        print(f"{name:<22}{img.mean():>10.1f}{clahe.mean():>10.1f}{zdce.mean():>10.1f}")

        panels = [
            add_label(resize_to_height(img, PANEL_HEIGHT), "original"),
            add_label(resize_to_height(clahe, PANEL_HEIGHT), "CLAHE"),
            add_label(resize_to_height(zdce, PANEL_HEIGHT), "Zero-DCE"),
        ]
        divider = np.full((PANEL_HEIGHT, 10, 3), 255, dtype=np.uint8)
        row = np.hstack([panels[0], divider, panels[1], divider, panels[2]])
        cv2.imwrite(str(OUTPUT_DIR / f"{name}_compare.jpg"), row)

    print(f"\nImages saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()