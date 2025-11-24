import argparse
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List


def load_examples(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of examples in {path}, got {type(data)}")

    return data


def split_by_image(
    examples: List[Dict[str, Any]],
    val_ratio: float,
    seed: int = 42,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    # 以图片路径为单位分组，确保同一张图不会同时出现在 train 和 val 中
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        img = ex.get("image") or ex.get("images")
        if img is None:
            raise ValueError("Example without `image`/`images` field found, cannot split by image.")
        # 如果是列表，取第一个路径作为分组键
        if isinstance(img, list):
            key = img[0]
        else:
            key = img
        groups[key].append(ex)

    image_keys = list(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(image_keys)

    num_val_images = max(1, int(len(image_keys) * val_ratio))
    val_image_set = set(image_keys[:num_val_images])

    train_examples: List[Dict[str, Any]] = []
    val_examples: List[Dict[str, Any]] = []

    for img_key, items in groups.items():
        if img_key in val_image_set:
            val_examples.extend(items)
        else:
            train_examples.extend(items)

    return train_examples, val_examples


def save_examples(path: str, examples: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(examples, f, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Split toloka_bbox dataset into train/val sets by image.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="dataset/toloka_bbox/train.json",
        help="Path to the original Toloka JSON file.",
    )
    parser.add_argument(
        "--train_output",
        type=str,
        default="dataset/toloka_bbox/toloka_bbox_train.json",
        help="Path to save the training split.",
    )
    parser.add_argument(
        "--val_output",
        type=str,
        default="dataset/toloka_bbox/toloka_bbox_val.json",
        help="Path to save the validation split.",
    )
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.05,
        help="Fraction of images to use for validation (0, 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling images.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"📂 Loading examples from: {args.input}")
    examples = load_examples(args.input)
    print(f"✅ Loaded {len(examples)} examples.")

    train_examples, val_examples = split_by_image(
        examples, val_ratio=args.val_ratio, seed=args.seed
    )

    print(f"✂️  Split by image with val_ratio={args.val_ratio}")
    print(f"   - Train examples: {len(train_examples)}")
    print(f"   - Val examples:   {len(val_examples)}")

    save_examples(args.train_output, train_examples)
    save_examples(args.val_output, val_examples)

    print(f"💾 Saved train split to: {args.train_output}")
    print(f"💾 Saved val split   to: {args.val_output}")


if __name__ == "__main__":
    main()

