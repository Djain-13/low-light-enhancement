"""
CLAHE-based low-light image enhancement.

CLAHE (Contrast Limited Adaptive Histogram Equalization) is applied only to
the L (lightness) channel in LAB color space, not to the raw RGB channels
directly. This brightens/adds contrast to the image without distorting its
colors, which is the main failure mode of naive histogram equalization.

This module is written as a standalone, importable function so it can later
be plugged into the backend's enhancer service as one of several methods.
"""

import cv2
import numpy as np


def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Enhances a low-light image using CLAHE on the L channel (LAB color space).

    Args:
        image: Input image as a numpy array, BGR format (as read by cv2.imread).
        clip_limit: Threshold for contrast limiting. Higher = more aggressive
                    contrast enhancement, but more risk of noise amplification.
        tile_grid_size: Size of the grid for histogram equalization. Smaller
                         tiles = more local/adaptive enhancement.

    Returns:
        Enhanced image as a numpy array, BGR format.
    """
    # Convert BGR -> LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE only to the lightness channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    # Merge back and convert to BGR
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    return enhanced_image


def enhance_image_file(input_path: str, output_path: str, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)):
    """Reads an image from disk, applies CLAHE, and saves the result."""
    image = cv2.imread(input_path)
    if image is None:
        raise ValueError(f"Could not read image: {input_path}")

    enhanced = apply_clahe(image, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    cv2.imwrite(output_path, enhanced)