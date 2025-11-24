import argparse
import json
import os
from typing import Any, Dict, List


def convert_file(src_path: str, dst_path: str) -> None:
    if not os.path.isfile(src_path):
        raise FileNotFoundError(f"Source file not found: {src_path}")

    with open(src_path, "r", encoding="utf-8") as f:
        data: List[Dict[str, Any]] = json.load(f)

    converted: List[Dict[str, Any]] = []
    for ex in data:
        image_path = ex.get("image")
        convs = ex.get("conversations", [])
        if not isinstance(image_path, str) or not isinstance(convs, list) or len(convs) == 0:
            continue

        messages: List[Dict[str, str]] = []
        for turn in convs:
            sender = turn.get("from")
            content = turn.get("value", "")
            if sender == "human":
                role = "user"
            elif sender == "assistant":
                role = "assistant"
            else:
                # skip unknown roles
                continue

            messages.append({"role": role, "content": content})

        if len(messages) == 0:
            continue

        filename = os.path.basename(image_path)
        converted.append(
            {
                "messages": messages,
                "images": [f"toloka_bbox/images/{filename}"],
            }
        )

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    with open(dst_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)

    print(f"✅ Converted {len(converted)} examples from {src_path} to {dst_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert Toloka bbox dataset to Qwen2-VL-style mllm_demo format."
    )
    parser.add_argument(
        "--train_src",
        type=str,
        default="dataset/toloka_bbox/toloka_bbox_train.json",
        help="Source train JSON in original Toloka format.",
    )
    parser.add_argument(
        "--val_src",
        type=str,
        default="dataset/toloka_bbox/toloka_bbox_val.json",
        help="Source val JSON in original Toloka format.",
    )
    parser.add_argument(
        "--train_dst",
        type=str,
        default="dataset/toloka_bbox/toloka_qwenvl_train.json",
        help="Output train JSON in Qwen2-VL mllm_demo style.",
    )
    parser.add_argument(
        "--val_dst",
        type=str,
        default="dataset/toloka_bbox/toloka_qwenvl_val.json",
        help="Output val JSON in Qwen2-VL mllm_demo style.",
    )
    args = parser.parse_args()

    convert_file(args.train_src, args.train_dst)
    convert_file(args.val_src, args.val_dst)


if __name__ == "__main__":
    main()

