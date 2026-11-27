"""
Evaluates frozen pretrained YOLOv8 on raw vs. CLAHE-enhanced ExDark test images,
computing mAP@0.5 for each, overall and per-class.

This is the core measurement for the project's research question:
does enhancement actually improve downstream detection accuracy?

Run from project root:
    python evaluate.py
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from clahe_enhancer import apply_clahe
from zero_dce_enhancer import apply_zero_dce

TEST_SPLIT_PATH = Path("data/splits/test.txt")
YOLO_LABELS_DIR = Path("data/annotations_yolo")
RESULTS_DIR = Path("results")

IOU_THRESHOLD = 0.5
CONFIDENCE_THRESHOLD = 0.25  # YOLO's default detection confidence cutoff

# ExDark class order (must match convert_annotations.py's CLASS_NAMES)
EXDARK_CLASSES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]

# Maps ExDark class name -> COCO class id (as predicted by pretrained YOLOv8)
EXDARK_TO_COCO_ID = {
    "Bicycle": 1,
    "Boat": 8,
    "Bottle": 39,
    "Bus": 5,
    "Car": 2,
    "Cat": 15,
    "Chair": 56,
    "Cup": 41,
    "Dog": 16,
    "Motorbike": 3,   # COCO calls this "motorcycle"
    "People": 0,      # COCO calls this "person"
    "Table": 60,      # COCO calls this "dining table"
}
# Reverse lookup: COCO id -> ExDark class id (0-11, our own indexing)
COCO_ID_TO_EXDARK_ID = {
    coco_id: EXDARK_CLASSES.index(name)
    for name, coco_id in EXDARK_TO_COCO_ID.items()
}


def load_ground_truth_boxes(image_path: Path, img_width: int, img_height: int):
    """
    Loads YOLO-format ground truth labels for an image and converts them
    to pixel-coordinate (x1, y1, x2, y2, class_id) boxes.
    """
    label_path = YOLO_LABELS_DIR / f"{image_path.stem}.txt"
    boxes = []

    if not label_path.exists():
        return boxes

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            class_id, x_c, y_c, w, h = parts
            class_id = int(class_id)
            x_c, y_c, w, h = map(float, (x_c, y_c, w, h))

            x_c_px, y_c_px = x_c * img_width, y_c * img_height
            w_px, h_px = w * img_width, h * img_height

            x1 = x_c_px - w_px / 2
            y1 = y_c_px - h_px / 2
            x2 = x_c_px + w_px / 2
            y2 = y_c_px + h_px / 2

            boxes.append((x1, y1, x2, y2, class_id))

    return boxes


def box_iou(box_a, box_b):
    """IoU between two (x1, y1, x2, y2) boxes."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def compute_ap(recalls, precisions):
    """
    Computes Average Precision from recall/precision arrays using the
    all-point interpolation method (standard for COCO/Pascal-VOC-style AP).
    """
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([0.0], precisions, [0.0]))

    # Make precision monotonically decreasing (standard AP trick)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # Integrate area under the precision-recall curve
    indices = np.where(recalls[1:] != recalls[:-1])[0]
    ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
    return ap


def evaluate_class(detections, ground_truths, class_id, iou_threshold):
    """
    detections: list of (image_id, confidence, x1, y1, x2, y2) for this class
    ground_truths: dict of image_id -> list of (x1, y1, x2, y2) boxes for this class

    Returns AP for this class.
    """
    # Sort detections by confidence, descending
    detections = sorted(detections, key=lambda d: d[1], reverse=True)

    total_gt = sum(len(boxes) for boxes in ground_truths.values())
    if total_gt == 0:
        return None  # class not present in ground truth, skip

    matched = {img_id: [False] * len(boxes) for img_id, boxes in ground_truths.items()}

    tp = np.zeros(len(detections))
    fp = np.zeros(len(detections))

    for i, (img_id, conf, x1, y1, x2, y2) in enumerate(detections):
        gt_boxes = ground_truths.get(img_id, [])
        best_iou = 0.0
        best_idx = -1

        for j, gt_box in enumerate(gt_boxes):
            if matched[img_id][j]:
                continue
            iou = box_iou((x1, y1, x2, y2), gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = j

        if best_iou >= iou_threshold and best_idx >= 0:
            tp[i] = 1
            matched[img_id][best_idx] = True
        else:
            fp[i] = 1

    tp_cumsum = np.cumsum(tp)
    fp_cumsum = np.cumsum(fp)

    recalls = tp_cumsum / total_gt
    precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)

    return compute_ap(recalls, precisions)


def run_inference_and_collect(model, image_paths, enhance_fn=None):
    """
    Runs YOLOv8 on each image (raw or CLAHE-enhanced) and collects
    detections + ground truths, organized per class.

    Returns:
        detections_by_class: dict[class_id] -> list of (image_id, conf, x1, y1, x2, y2)
        ground_truths_by_class: dict[class_id] -> dict[image_id] -> list of boxes
    """
    detections_by_class = {cid: [] for cid in range(len(EXDARK_CLASSES))}
    ground_truths_by_class = {cid: {} for cid in range(len(EXDARK_CLASSES))}

    for image_id, img_path_str in enumerate(image_paths):
        img_path = Path(img_path_str)
        image = cv2.imread(str(img_path))
        if image is None:
            continue

        img_height, img_width = image.shape[:2]

        if enhance_fn is not None:
            image = enhance_fn(image)

        # Ground truth
        gt_boxes = load_ground_truth_boxes(img_path, img_width, img_height)
        for x1, y1, x2, y2, class_id in gt_boxes:
            ground_truths_by_class[class_id].setdefault(image_id, []).append((x1, y1, x2, y2))

        # Run YOLO inference (verbose=False to keep output clean)
        results = model.predict(image, conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

        for box in results.boxes:
            coco_cls_id = int(box.cls.item())
            if coco_cls_id not in COCO_ID_TO_EXDARK_ID:
                continue  # not one of our 12 classes, ignore

            exdark_cls_id = COCO_ID_TO_EXDARK_ID[coco_cls_id]
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detections_by_class[exdark_cls_id].append((image_id, conf, x1, y1, x2, y2))

        if (image_id + 1) % 100 == 0:
            print(f"    Processed {image_id + 1}/{len(image_paths)} images...")

    return detections_by_class, ground_truths_by_class


def run_full_evaluation(model, image_paths, enhance_fn, label: str):
    print(f"\nRunning inference on {label} images...")
    detections_by_class, ground_truths_by_class = run_inference_and_collect(
        model, image_paths, enhance_fn
    )

    print(f"Computing mAP@{IOU_THRESHOLD} for {label}...")
    per_class_ap = {}
    for class_id, class_name in enumerate(EXDARK_CLASSES):
        ap = evaluate_class(
            detections_by_class[class_id],
            ground_truths_by_class[class_id],
            class_id,
            IOU_THRESHOLD,
        )
        per_class_ap[class_name] = ap

    valid_aps = [ap for ap in per_class_ap.values() if ap is not None]
    mean_ap = float(np.mean(valid_aps)) if valid_aps else 0.0

    return mean_ap, per_class_ap


def main():
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError(f"{TEST_SPLIT_PATH} not found. Run data/make_splits.py first.")

    with open(TEST_SPLIT_PATH, "r") as f:
        image_paths = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(image_paths)} test images")
    print("Loading YOLOv8n pretrained model...")
    model = YOLO("yolov8n.pt")

    methods = {
        "Raw": None,
        "CLAHE": apply_clahe,
        "ZeroDCE": apply_zero_dce,
    }

    overall = {}
    per_class = {}
    for name, fn in methods.items():
        overall[name], per_class[name] = run_full_evaluation(model, image_paths, fn, name.upper())

    names = list(methods.keys())
    print("\n" + "=" * 70)
    print("RESULTS: mAP@0.5 comparison")
    print("=" * 70)
    print(f"{'Class':<12}" + "".join(f"{n:>12}" for n in names))
    print("-" * 70)
    for class_name in EXDARK_CLASSES:
        row = f"{class_name:<12}"
        for n in names:
            v = per_class[n][class_name]
            row += f"{(f'{v:.4f}' if v is not None else 'N/A'):>12}"
        print(row)
    print("-" * 70)
    print(f"{'OVERALL mAP':<12}" + "".join(f"{overall[n]:>12.4f}" for n in names))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    import csv
    out_path = RESULTS_DIR / "all_methods_map.csv"
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_name"] + names)
        for class_name in EXDARK_CLASSES:
            writer.writerow([class_name] + [per_class[n][class_name] for n in names])
        writer.writerow(["OVERALL"] + [overall[n] for n in names])

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()