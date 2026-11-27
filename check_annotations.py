from pathlib import Path

d = Path("data/raw_exdark_annotations")

if not d.exists():
    print(f"Folder not found: {d}")
else:
    class_folders = sorted(p for p in d.iterdir() if p.is_dir())
    if not class_folders:
        print(f"No subfolders found inside {d}")
    for cls in class_folders:
        count = len(list(cls.glob("*.txt")))
        print(f"{cls.name}: {count} annotation files")