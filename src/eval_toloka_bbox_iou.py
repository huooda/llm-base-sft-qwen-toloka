import argparse
import ast
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


try:
    from qwen_vl_utils import process_vision_info
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "qwen-vl-utils is required for this script. Install it via `pip install qwen-vl-utils`."
    ) from exc


BBox = Tuple[float, float, float, float]


@dataclass
class Metrics:
    ious: List[float] = field(default_factory=list)
    abs_errors: List[Tuple[float, float, float, float]] = field(default_factory=list)
    num_total: int = 0
    num_parsed: int = 0
    num_failed: int = 0

    def update(self, pred: Optional[BBox], gt: Optional[BBox]) -> None:
        self.num_total += 1
        if pred is None or gt is None:
            self.num_failed += 1
            return

        self.num_parsed += 1
        iou = bbox_iou(pred, gt)
        self.ious.append(iou)

        errs = tuple(abs(p - g) for p, g in zip(pred, gt))
        self.abs_errors.append(errs)  # type: ignore[arg-type]

    def summarize(self) -> Dict[str, Any]:
        if self.num_parsed == 0:
            return {
                "num_total": self.num_total,
                "num_parsed": 0,
                "num_failed": self.num_failed,
            }

        mean_iou = sum(self.ious) / len(self.ious)
        sorted_ious = sorted(self.ious)
        median_iou = sorted_ious[len(sorted_ious) // 2]
        frac_iou_05 = sum(i >= 0.5 for i in self.ious) / len(self.ious)
        frac_iou_075 = sum(i >= 0.75 for i in self.ious) / len(self.ious)

        mean_abs = [0.0, 0.0, 0.0, 0.0]
        for e in self.abs_errors:
            for i in range(4):
                mean_abs[i] += e[i]
        mean_abs = [v / len(self.abs_errors) for v in mean_abs]

        return {
            "num_total": self.num_total,
            "num_parsed": self.num_parsed,
            "num_failed": self.num_failed,
            "mean_iou": mean_iou,
            "median_iou": median_iou,
            "frac_iou>=0.5": frac_iou_05,
            "frac_iou>=0.75": frac_iou_075,
            "mean_abs_error[x1,y1,x2,y2]": mean_abs,
        }


def bbox_iou(box1: BBox, box2: BBox) -> float:
    x11, y11, x12, y12 = box1
    x21, y21, x22, y22 = box2

    xi1 = max(x11, x21)
    yi1 = max(y11, y21)
    xi2 = min(x12, x22)
    yi2 = min(y12, y22)

    inter_w = max(0.0, xi2 - xi1)
    inter_h = max(0.0, yi2 - yi1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, x12 - x11) * max(0.0, y12 - y11)
    area2 = max(0.0, x22 - x21) * max(0.0, y22 - y21)
    union = area1 + area2 - inter_area

    if union <= 0:
        return 0.0
    return inter_area / union


_COORD_PATTERN = re.compile(
    r"\[\s*([-+]?\d+\.?\d*)\s*,\s*([-+]?\d+\.?\d*)\s*,\s*([-+]?\d+\.?\d*)\s*,\s*([-+]?\d+\.?\d*)\s*\]"
)


def parse_bbox(text: str) -> Optional[BBox]:
    """Parse bbox from text like '[x1, y1, x2, y2]'."""
    match = _COORD_PATTERN.search(text)
    if match:
        try:
            vals = [float(match.group(i)) for i in range(1, 5)]
            return vals[0], vals[1], vals[2], vals[3]
        except Exception:
            return None

    try:
        obj = ast.literal_eval(text)
        if isinstance(obj, (list, tuple)) and len(obj) == 4:
            vals = [float(v) for v in obj]
            return vals[0], vals[1], vals[2], vals[3]
    except Exception:
        return None

    return None


def build_messages(image_path: str, question: str) -> List[Dict[str, Any]]:
    """Build Qwen2-VL chat messages with one image and one text."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path},
                {"type": "text", "text": question},
            ],
        }
    ]


def load_toloka_examples(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list in {path}, got {type(data)}")

    return data


def extract_question_and_gt(sample: Dict[str, Any]) -> Tuple[str, Optional[BBox]]:
    convs = sample.get("conversations", [])
    if not isinstance(convs, Sequence) or len(convs) < 2:
        return "", None

    user_turn = convs[0]
    asst_turn = convs[1]

    raw_q = str(user_turn.get("value", ""))
    # remove `<image>` placeholder and leading/trailing whitespace
    question = raw_q.replace("<image>", "").strip()

    gt_text = str(asst_turn.get("value", "")).strip()
    gt_bbox = parse_bbox(gt_text)
    return question, gt_bbox


def evaluate(
    model_name_or_path: str,
    dataset_path: str,
    device: str = "cuda",
    max_samples: Optional[int] = None,
    max_new_tokens: int = 64,
) -> None:
    print(f"Loading model from: {model_name_or_path}")
    device_ = torch.device(device if torch.cuda.is_available() else "cpu")

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16 if device_.type == "cuda" else torch.float32,
        device_map="auto" if device_.type == "cuda" else None,
    )
    processor = AutoProcessor.from_pretrained(model_name_or_path)

    examples = load_toloka_examples(dataset_path)
    if max_samples is not None:
        examples = examples[:max_samples]

    base_dir = os.path.dirname(dataset_path)
    metrics = Metrics()

    for sample in tqdm(examples, desc="Evaluating", unit="example"):
        image_rel = sample.get("image")
        if not isinstance(image_rel, str):
            metrics.update(None, None)
            continue

        image_path = os.path.join(base_dir, image_rel)
        if not os.path.isfile(image_path):
            print(f"Warning: image not found: {image_path}")
            metrics.update(None, None)
            continue

        question, gt_bbox = extract_question_and_gt(sample)
        if not question or gt_bbox is None:
            metrics.update(None, gt_bbox)
            continue

        messages = build_messages(image_path, question)
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(device_)

        with torch.no_grad():
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        # only take generated part
        gen_ids = gen_ids[:, inputs["input_ids"].shape[1] :]
        output_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

        pred_bbox = parse_bbox(output_text)
        metrics.update(pred_bbox, gt_bbox)

    summary = metrics.summarize()
    print("\nEvaluation summary:")
    for k, v in summary.items():
        print(f"- {k}: {v}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Qwen2-VL bbox prediction on Toloka val set (IoU / coord errors)."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="models/Qwen2-VL-2B-Instruct",
        help="Path or HF id of the (fine-tuned) Qwen2-VL model.",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default="dataset/toloka_bbox/toloka_bbox_val.json",
        help="Path to the Toloka val JSON (original format with `image` and `conversations`).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run on (e.g. 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional limit on number of samples to evaluate.",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=64,
        help="Maximum tokens to generate for each answer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(
        model_name_or_path=args.model_name_or_path,
        dataset_path=args.dataset_path,
        device=args.device,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
    )


if __name__ == "__main__":
    main()

