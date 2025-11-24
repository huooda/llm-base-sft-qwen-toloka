import argparse
import json
import os
from typing import Any, Dict, List


def restore_images_in_file(path: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    changed = 0
    for ex in data:
        img = ex.get("image")
        if isinstance(img, str):
            filename = os.path.basename(img)
            ex["image"] = f"images/{filename}"
            changed += 1

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✅ Restored {changed} image paths in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Restore Toloka image paths back to images/xxxxxx.jpg."
    )
    parser.add_argument(
        "--files",
        type=str,
        default="dataset/toloka_bbox/train.json,dataset/toloka_bbox/toloka_bbox_train.json,dataset/toloka_bbox/toloka_bbox_val.json",
        help="Comma-separated list of JSON files to restore.",
    )

    args = parser.parse_args()
    files = [p.strip() for p in args.files.split(",") if p.strip()]

    for file_path in files:
        restore_images_in_file(file_path)


if __name__ == "__main__":
    main()

