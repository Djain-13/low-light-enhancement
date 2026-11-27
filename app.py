"""
Low-light enhancement comparison demo (FastAPI backend + React frontend).

Upload a dark image -> returns Original, CLAHE and Zero-DCE versions, each with
YOLOv8 detections drawn on it, plus object counts and average confidence.
Also serves the mAP comparison table from results/all_methods_map.csv.

Run from the project root:
    python -m uvicorn app:app --port 8000
then open http://localhost:8000
"""

import base64
import csv
import os
from pathlib import Path

# Use the retrained (target exposure 0.4) model unless overridden
os.environ.setdefault("ZERO_DCE_WEIGHTS", "checkpoints/zero_dce_exp04_best.pth")

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from ultralytics import YOLO

from clahe_enhancer import apply_clahe
from zero_dce_enhancer import apply_zero_dce

RESULTS_CSV = Path("results/all_methods_map.csv")
INDEX_HTML = Path("index.html")
MAX_SIDE = 1280          # cap input size to keep the demo fast
CONF_THRESHOLD = 0.25

# COCO class id (as predicted by YOLOv8) -> the 12 ExDark class names
COCO_TO_EXDARK = {
    1: "Bicycle", 8: "Boat", 39: "Bottle", 5: "Bus", 2: "Car", 15: "Cat",
    56: "Chair", 41: "Cup", 16: "Dog", 3: "Motorbike", 0: "People", 60: "Table",
}

app = FastAPI(title="Low-Light Enhancement Comparison")

print("Loading YOLOv8n...")
yolo = YOLO("yolov8n.pt")
print("Loading Zero-DCE weights...")
apply_zero_dce(np.zeros((32, 32, 3), dtype=np.uint8))  # warm-up, loads weights once
print("Ready.")


def detect_and_draw(image: np.ndarray):
    """Runs YOLO on the image, draws boxes for the 12 ExDark classes, returns (drawn_image, detections)."""
    result = yolo.predict(image, conf=CONF_THRESHOLD, verbose=False)[0]
    drawn = image.copy()
    thickness = max(2, int(round(max(image.shape[:2]) / 400)))
    font_scale = max(0.5, max(image.shape[:2]) / 1200)
    detections = []

    for box in result.boxes:
        coco_id = int(box.cls.item())
        if coco_id not in COCO_TO_EXDARK:
            continue
        name = COCO_TO_EXDARK[coco_id]
        conf = float(box.conf.item())
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        detections.append({"class": name, "confidence": conf})

        cv2.rectangle(drawn, (x1, y1), (x2, y2), (0, 255, 0), thickness)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(drawn, (x1, top), (x1 + tw + 6, top + th + 6), (0, 255, 0), -1)
        cv2.putText(drawn, label, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    return drawn, detections


def to_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@app.get("/")
def index():
    if not INDEX_HTML.exists():
        raise HTTPException(500, "index.html not found in the project root.")
    return FileResponse(INDEX_HTML)


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/enhance")
async def enhance(file: UploadFile = File(...)):
    data = await file.read()
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not read that file as an image.")

    h, w = image.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    versions = {
        "Original": image,
        "CLAHE": apply_clahe(image),
        "Zero-DCE": apply_zero_dce(image),
    }

    out = []
    for name, img in versions.items():
        drawn, dets = detect_and_draw(img)
        counts = {}
        for d in dets:
            counts[d["class"]] = counts.get(d["class"], 0) + 1
        avg_conf = float(np.mean([d["confidence"] for d in dets])) if dets else 0.0
        out.append({
            "method": name,
            "image": to_data_url(drawn),
            "mean_brightness": round(float(img.mean()), 1),
            "num_objects": len(dets),
            "avg_confidence": round(avg_conf, 3),
            "class_counts": counts,
        })
    return {"results": out}


@app.get("/api/results")
def results():
    """mAP@0.5 comparison table produced by evaluate.py (empty if not generated yet)."""
    if not RESULTS_CSV.exists():
        return {"methods": [], "rows": []}
    with open(RESULTS_CSV, newline="") as f:
        reader = csv.DictReader(f)
        methods = [c for c in reader.fieldnames if c != "class_name"]
        rows = []
        for r in reader:
            vals = {}
            for m in methods:
                try:
                    vals[m] = float(r[m])
                except (TypeError, ValueError):
                    vals[m] = None
            rows.append({"class_name": r["class_name"], "values": vals})
    return {"methods": methods, "rows": rows}
