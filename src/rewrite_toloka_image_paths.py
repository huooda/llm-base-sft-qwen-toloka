import argparse
import json
import os
from typing import Any, Dict, List


def rewrite_images_in_file(path: str, prefix: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    changed = 0
    for ex in data:
        img = ex.get("image")
        if isinstance(img, str):
            # 始终只保留文件名，避免出现 images/images/000000.jpg 这类情况
            filename = os.path.basename(img)
            ex["image"] = os.path.join(prefix, filename).replace("\\", "/")
            changed += 1

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✅ Rewrote {changed} image paths in {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rewrite Toloka image paths to include dataset/toloka_bbox prefix."
    )
    parser.add_argument(
        "--files",
        type=str,
        default="dataset/toloka_bbox/train.json,dataset/toloka_bbox/toloka_bbox_train.json,dataset/toloka_bbox/toloka_bbox_val.json",
        help="Comma-separated list of JSON files to rewrite.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="dataset/toloka_bbox/images",
        help="Directory that actually contains the images (e.g. dataset/toloka_bbox/images).",
    )

    args = parser.parse_args()
    files = [p.strip() for p in args.files.split(",") if p.strip()]

    for file_path in files:
        rewrite_images_in_file(file_path, args.prefix)


if __name__ == "__main__":
    main()
