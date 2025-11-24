import argparse
import json
import os
import shutil
from typing import Any, Dict, List


def load_examples(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of examples in {path}, got {type(data)}")

    return data


def resolve_image_path(image: str, dataset_root: str) -> str:
    candidates = []

    if os.path.isabs(image):
        candidates.append(image)

    candidates.append(os.path.join(dataset_root, image))

    filename = os.path.basename(image)
    candidates.append(os.path.join(dataset_root, "toloka_bbox", "images", filename))

    candidates.append(image)

    for p in candidates:
        if os.path.isfile(p):
            return p

    raise FileNotFoundError(f"Could not resolve image path for: {image}")


def copy_images(
    examples: List[Dict[str, Any]],
    output_dir: str,
    dataset_root: str = "dataset",
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    copied = 0
    missing = 0
    skipped_duplicates = 0

    seen_filenames = set()

    for ex in examples:
        images = ex.get("images") or []
        if not isinstance(images, list):
            continue

        for img in images:
            if not isinstance(img, str):
                continue

            filename = os.path.basename(img)
            if filename in seen_filenames:
                skipped_duplicates += 1
                continue

            try:
                src_path = resolve_image_path(img, dataset_root)
            except FileNotFoundError as e:
                print(e)
                missing += 1
                continue

            dst_path = os.path.join(output_dir, filename)
            if not os.path.isfile(dst_path):
                shutil.copy2(src_path, dst_path)
                copied += 1

            seen_filenames.add(filename)

    print(f"Copied images: {copied}")
    print(f"Missing images: {missing}")
    print(f"Skipped duplicates by filename: {skipped_duplicates}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy images referenced in toloka_qwenvl JSON into a separate directory.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/toloka_bbox/toloka_qwenvl_val.json",
        help="Path to the toloka_qwenvl JSON file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="dataset/toloka_bbox/image_val",
        help="Directory where the images will be copied.",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="dataset",
        help="Root directory that contains the toloka_bbox images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    examples = load_examples(args.input)
    copy_images(
        examples=examples,
        output_dir=args.output_dir,
        dataset_root=args.dataset_root,
    )


if __name__ == "__main__":
    main()

