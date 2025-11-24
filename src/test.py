import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image, ImageDraw, ImageFont
import re

model_path = "saves/qwen2-vl-2b/toloka_bbox/lora/sft/checkpoint-435"

# 加载模型
model = Qwen2VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)

processor = AutoProcessor.from_pretrained(model_path, use_fast=False)

# 加载图片
image_path = "dataset/toloka_bbox/images/000022.jpg"
image = Image.open(image_path).convert("RGB")

# chat 格式输入
conversation = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "你应该触碰哪里来打开这个东西"}
        ]
    }
]

# 生成 prompt
text_prompt = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True,
    tokenize=False
)

inputs = processor(
    text=text_prompt,
    images=image,
    return_tensors="pt"
).to("cuda")

# 推理
with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=50
    )

response = processor.batch_decode(output_ids, skip_special_tokens=True)[0]
print("模型输出：", response)

# ---------------------------------------------------------------
# 🔍 第一步：解析 bbox（允许任意空格与逗号）
# ---------------------------------------------------------------
pattern = r"(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)"
match = re.search(pattern, response)

if not match:
    print("❌ 未检测到坐标，请检查模型输出格式")
    exit()

left, top, right, bottom = map(int, match.groups())
print("解析出的坐标：", left, top, right, bottom)

# ---------------------------------------------------------------
# ✏️ 第二步：绘制框到图片上
# ---------------------------------------------------------------
draw = ImageDraw.Draw(image)

# 红色 bounding box
draw.rectangle([left, top, right, bottom], outline="red", width=4)

# 可选：写 label
# font = ImageFont.truetype("arial.ttf", 20)
# draw.text((left, top - 20), "pred", fill="red", font=font)

output_path = "output_bbox.jpg"
image.save(output_path)

print(f"✅ 已保存可视化结果：{output_path}")
