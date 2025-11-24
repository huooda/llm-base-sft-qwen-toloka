import gradio as gr
import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from peft import PeftModel
from PIL import Image, ImageDraw
import numpy as np
import tempfile
import json
import re


# =============================================================
# 1. 加载模型（你可根据需要换成 LoRA 版本）
# =============================================================
base_model = "models/Qwen2-VL-2B-Instruct"
lora_model = "saves/qwen2-vl-2b/toloka_bbox/lora/sft/checkpoint-435"   # 需要演示的 LoRA

print("[Loading base model...]")
model = Qwen2VLForConditionalGeneration.from_pretrained(
    lora_model,
    torch_dtype=torch.float32,
    device_map=None,
    trust_remote_code=True
).to("cuda")

print("[Applying LoRA...]")
model = PeftModel.from_pretrained(model, lora_model)
model = model.merge_and_unload()

processor = AutoProcessor.from_pretrained(lora_model, trust_remote_code=True)


# =============================================================
# 2. 解析模型输出 bbox
# =============================================================
def parse_bbox(text):
    """
    模型一般输出 "[x1,y1,x2,y2]"，此函数负责提取数字。
    """
    nums = re.findall(r"\d+", text)
    if len(nums) != 4:
        return None
    return list(map(int, nums))


# =============================================================
# 3. 核心推理函数（会返回 bbox + 标注后的图片）
# =============================================================
def run_inference(image, question):
    # --- A. Gradio 给的是 ndarray，需要保存为文件 ---
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    Image.fromarray(image).save(temp_file.name)
    img_path = temp_file.name
    print(question)
    # --- B. 构造 Qwen 输入 ---
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text", "text": question}
            ]
        }
    ]

    # vision info
    image_inputs, video_inputs = process_vision_info(messages)

    # 模板
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    # Pack inputs
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt"
    ).to("cuda")

    # --- C. 推理 ---
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=64)

    out_text = processor.batch_decode(
        output[:, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )[0].strip()

    # --- D. 解析 BBOX ---
    bbox = parse_bbox(out_text)

    # --- E. 绘制 bbox ---
    pil_img = Image.fromarray(image)

    if bbox:
        draw = ImageDraw.Draw(pil_img)
        draw.rectangle(bbox, outline="red", width=4)
        draw.text((bbox[0], bbox[1] - 20), out_text, fill="red")
    else:
        out_text += " （未能解析出 bbox）"

    return pil_img, out_text


# =============================================================
# 4. Gradio UI
# =============================================================
demo = gr.Interface(
    fn=run_inference,
    inputs=[
        gr.Image(type="numpy", label="上传图片"),
        gr.Textbox(label="输入问题，例如：'Where can you touch to open something?'")
    ],
    outputs=[
        gr.Image(label="识别结果（已画框）"),
        gr.Textbox(label="模型输出")
    ],
    title="Qwen2-VL 目标区域识别演示",
    description="上传图片并提问，系统将返回目标区域坐标并在图中框出目标"
)

demo.launch(server_name="0.0.0.0", server_port=7860)
