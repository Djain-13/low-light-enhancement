"""
Converts ExDark bbGt-format annotations (data/raw_exdark_annotations/<Class>/<image>.txt)
into YOLO-format label files (data/annotations_yolo/<image_stem>.txt).

Expects:
  data/raw_exdark/<Class>/<image>.jpg              (images, from build_manifest.py stage)
  data/raw_exdark_annotations/<Class>/<image>.txt  (bbGt annotations)

bbGt format (after the "% bbGt version=3" header line):
  label x y w h occ occ_x occ_y occ_w occ_h ign
  where x,y = top-left corner, w,h = width/height, all in pixel coordinates.

YOLO format (one line per object):
  class_id x_center_norm y_center_norm width_norm height_norm

Run from project root:
    python data/convert_annotations.py
"""

from pathlib import Path
from PIL import Image

RAW_IMAGES_DIR = Path("data/raw_exdark")
RAW_ANNOTATIONS_DIR = Path("data/raw_exdark_annotations")
OUTPUT_DIR = Path("data/annotations_yolo")

# Class order must match build_manifest.py's sorted() folder listing
CLASS_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]
CLASS_TO_ID = {name.lower(): idx for idx, name in enumerate(CLASS_NAMES)}


def parse_bbgt_file(txt_path: Path):
    """Yields (label, x, y, w, h) tuples in pixel coords from a bbGt annotation file."""
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    for line in lines:
        line = line.strip()
        if not line or line.startswith("%"):
            continue  # skip header / blank lines

        parts = line.split()
        if len(parts) < 5:
            continue  # malformed line, skip

        label = parts[0]
        try:
            x, y, w, h = map(float, parts[1:5])
        except ValueError:
            continue  # couldn't parse coordinates, skip

        yield label, x, y, w, h


def convert_box_to_yolo(x, y, w, h, img_width, img_height):
    """bbGt (top-left x,y,w,h in pixels) -> YOLO (normalized center x,y,w,h)."""
    x_center = (x + w / 2) / img_width
    y_center = (y + h / 2) / img_height
    w_norm = w / img_width
    h_norm = h / img_height
    return x_center, y_center, w_norm, h_norm


def convert_all():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    converted_count = 0
    skipped_no_annotation = 0
    skipped_unknown_label = 0
    unknown_labels_seen = set()
    skipped_examples = []  # (class_name, missing_image_filename, sample_files_in_ann_folder)

    class_folders = sorted([d for d in RAW_IMAGES_DIR.iterdir() if d.is_dir()])

    for class_dir in class_folders:
        class_name = class_dir.name
        image_files = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        ann_class_dir = RAW_ANNOTATIONS_DIR / class_name

        for img_path in image_files:
            ann_path = ann_class_dir / f"{img_path.name}.txt"

            if not ann_path.exists():
                # Fallback: match by filename stem, ignoring extension mismatches
                # (ExDark sometimes has inconsistent extensions between images and annotations)
                matches = list(ann_class_dir.glob(f"{img_path.stem}.*.txt"))
                if len(matches) == 1:
                    ann_path = matches[0]
                elif len(matches) > 1:
                    print(f"  WARNING: multiple annotation matches for {img_path.name}: {matches}")
                    ann_path = matches[0]
                else:
                    skipped_no_annotation += 1
                    if len(skipped_examples) < 15:
                        sample_files = [f.name for f in list(ann_class_dir.iterdir())[:5]] if ann_class_dir.exists() else ["<annotation class folder missing>"]
                        skipped_examples.append((class_name, img_path.name, sample_files))
                    continue

            try:
                with Image.open(img_path) as im:
                    img_width, img_height = im.size
            except Exception as e:
                print(f"  Could not open image {img_path}: {e}")
                continue

            yolo_lines = []
            for label, x, y, w, h in parse_bbgt_file(ann_path):
                class_id = CLASS_TO_ID.get(label.lower())
                if class_id is None:
                    skipped_unknown_label += 1
                    unknown_labels_seen.add(label)
                    continue

                x_c, y_c, w_n, h_n = convert_box_to_yolo(x, y, w, h, img_width, img_height)
                yolo_lines.append(f"{class_id} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}")

            # Output file named after image stem (without extension), matching image name
            out_path = OUTPUT_DIR / f"{img_path.stem}.txt"
            with open(out_path, "w", encoding="utf-8") as out_f:
                out_f.write("\n".join(yolo_lines))

            converted_count += 1

        print(f"  {class_name}: done")

    print(f"\nConverted: {converted_count} label files")
    print(f"Skipped (no matching annotation file): {skipped_no_annotation}")
    print(f"Skipped boxes with unknown label: {skipped_unknown_label}")
    if unknown_labels_seen:
        print(f"Unknown labels seen: {sorted(unknown_labels_seen)}")
    print(f"YOLO labels saved to: {OUTPUT_DIR}")

    if skipped_examples:
        print("\n--- DEBUG: sample of skipped images ---")
        for class_name, missing_img, sample_files in skipped_examples:
            print(f"  [{class_name}] missing annotation for: {missing_img}")
            print(f"    sample files actually in {class_name} annotation folder: {sample_files}")


if __name__ == "__main__":
    convert_all()