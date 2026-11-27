"""
Zero-DCE enhancement for inference. Loads the trained DCE-Net weights once
and exposes apply_zero_dce(image_bgr) -> enhanced image_bgr, matching the
interface of apply_clahe so both can be swapped in the evaluation harness.
"""

import os
from pathlib import Path

import cv2
import numpy as np
import torch

from zero_dce_model import DCENet

WEIGHTS_PATH = Path(os.environ.get("ZERO_DCE_WEIGHTS", "checkpoints/zero_dce_best.pth"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Very large images are shrunk to this size (long side) before enhancement to avoid
# running out of memory, then the result is scaled back to the original size.
MAX_SIDE = 1024

_model = None


def _get_model():
    global _model
    if _model is None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(
                f"{WEIGHTS_PATH} not found. Download zero_dce_best.pth from Drive "
                f"(zero_dce_checkpoints folder) into the project's checkpoints/ folder."
            )
        model = DCENet().to(DEVICE)
        model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=DEVICE))
        model.eval()
        _model = model
    return _model


def apply_zero_dce(image: np.ndarray) -> np.ndarray:
    """image: BGR uint8 (cv2 format). Returns enhanced BGR uint8, same size as input."""
    model = _get_model()

    orig_h, orig_w = image.shape[:2]
    work = image
    scale = MAX_SIDE / max(orig_h, orig_w)
    if scale < 1:
        work = cv2.resize(image, (int(orig_w * scale), int(orig_h * scale)), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).float().div(255.0).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        _, enhanced, _ = model(tensor)

    out = enhanced.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    out = (out * 255.0).round().astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    if out.shape[:2] != (orig_h, orig_w):
        out = cv2.resize(out, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    return out