import os
import json
import requests
from datasets import load_dataset
from concurrent.futures import ThreadPoolExecutor, as_completed

# 使用镜像源
os.environ["HF_ENDPOINT"] = "http://hf-mirror.com"

SAVE_ROOT = "dataset/toloka_bbox"
IMAGE_DIR = os.path.join(SAVE_ROOT, "images")
JSON_PATH = os.path.join(SAVE_ROOT, "train.json")

os.makedirs(IMAGE_DIR, exist_ok=True)

# =============================
# 下载相关配置
# =============================
NUM_THREADS = 16          # 多线程数（建议 8~32）
RETRY_TIMES = 3           # 下载失败重试次数
TIMEOUT = 10              # 超时时间（秒）
# =============================


def download_image(url, filename):
    """多线程下载图片，自动跳过已存在文件"""
    if os.path.exists(filename):
        return True

    for attempt in range(RETRY_TIMES):
        try:
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()

            with open(filename, "wb") as f:
                f.write(resp.content)

            return True

        except Exception as e:
            print(f"❌ 下载失败（第{attempt+1}次）: {url} 错误: {e}")

    return False


def main():
    print("🚀 使用镜像源加载 toloka/WSDMCup2023 数据集...")

    dataset = load_dataset(
        "toloka/WSDMCup2023",
        name="default",
        split="train",
    )

    print(f"📦 数据加载完成，共 {len(dataset)} 条样本")
    print("⚡ 启动多线程下载图片...")

    # 先准备所有下载任务
    download_tasks = []
    entries = []

    for idx, item in enumerate(dataset):
        url = item["image"]
        img_name = f"{idx:06d}.jpg"
        img_path = os.path.join(IMAGE_DIR, img_name)

        # bbox
        bbox = [
            item["left"],
            item["top"],
            item["right"],
            item["bottom"]
        ]

        entry = {
            "image": f"images/{img_name}",
            "conversations": [
                {
                    "from": "human",
                    "value": f"<image>\n{item['question']}\n请返回目标区域的坐标，格式为[x1,y1,x2,y2]。"
                },
                {
                    "from": "assistant",
                    "value": str(bbox)
                }
            ]
        }

        entries.append(entry)
        download_tasks.append((url, img_path))

    # =============================
    # 多线程执行下载
    # =============================
    success = 0
    total = len(download_tasks)

    with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
        futures = {
            executor.submit(download_image, url, path): (url, path)
            for url, path in download_tasks
        }

        for i, future in enumerate(as_completed(futures)):
            if future.result():
                success += 1

            if i % 500 == 0:
                print(f"🟢 已处理 {i}/{total} - 成功 {success}")

    print(f"🎉 下载完成：成功 {success}/{total}")

    # =============================
    # 写 JSON
    # =============================
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

    print("\n📄 JSON 生成完成：", JSON_PATH)
    print("📁 图片目录：", IMAGE_DIR)


if __name__ == "__main__":
    main()
