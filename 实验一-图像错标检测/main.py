"""用 CLIP 图文匹配和近邻投票检测错标图像。"""
import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-large-patch14-336"
TEMPLATES = (
    "a photo of a {}.", "a close-up photo of a {}.",
    "a photo of the {}.", "a cropped photo of a {}.",
    "a photo of a small {}.", "a photo of a large {}.",
    "a bright photo of a {}.", "a photo of one {}.",
)


def read_data(root):
    rows = json.loads((root / "experiment_1_infos.json").read_text(encoding="utf-8"))
    paths = [root / "Experiment1_Image" / row["filename"] for row in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("标注文件中存在重复文件名")
    labels = [row["annotation_cls"] for row in rows]
    classes = sorted(set(labels))
    indices = torch.tensor([classes.index(label) for label in labels])
    return paths, classes, indices


def load_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


@torch.inference_mode()
def encode(paths, classes, model_id, device, batch_size):
    processor = CLIPProcessor.from_pretrained(model_id, use_fast=False)
    model = CLIPModel.from_pretrained(model_id).eval().to(device)
    text = []
    for template in TEMPLATES:
        prompts = [template.format(label) for label in classes]
        tokens = processor(text=prompts, padding=True, return_tensors="pt").to(device)
        text.append(F.normalize(model.get_text_features(**tokens)))
    prototypes = F.normalize(torch.stack(text).mean(0))
    images = []
    for i in range(0, len(paths), batch_size):
        batch = [load_image(path) for path in paths[i:i + batch_size]]
        pixels = processor(images=batch, return_tensors="pt").pixel_values.to(device)
        regular = F.normalize(model.get_image_features(pixels))
        flipped = F.normalize(model.get_image_features(pixels.flip(-1)))
        images.append(F.normalize(regular + flipped).cpu())
    return torch.cat(images), prototypes.cpu(), model.logit_scale.exp().item()


def detect(images, prototypes, scale, labels, count, weight=3.0):
    # 图文相似度给出初始分布，近邻图像为细分类别补充证据。
    logits = scale * images @ prototypes.T
    visual = images @ images.T
    visual.fill_diagonal_(-torch.inf)
    values, neighbors = visual.topk(min(5, len(images) - 1), dim=1)
    votes = torch.zeros_like(logits)
    votes.scatter_add_(1, labels[neighbors], (values / 0.06).softmax(dim=1))
    scores = logits + weight * votes
    original = scores.gather(1, labels[:, None]).squeeze(1)
    scores.scatter_(1, labels[:, None], -torch.inf)
    alternative, predictions = scores.max(dim=1)
    margin = alternative - original
    selected = margin.argsort(descending=True)[:count]
    return selected, predictions, margin


class CommandParser(argparse.ArgumentParser):
    def format_help(self):
        text = super().format_help()
        for source, target in [
            ("usage:", "用法"), ("options:", "选项"), ("positional arguments:", "位置参数"),
            ("show this help message and exit", "查看命令帮助"),
        ]:
            text = text.replace(source, target)
        return text


def main():
    parser = CommandParser(description=__doc__)
    parser.add_argument("data", type=Path, help="含图片目录与标注文件的数据目录")
    parser.add_argument("--model", default=MODEL, help="模型名称或本地目录")
    parser.add_argument("--count", type=int, default=50, help="输出的错标图片数量")
    parser.add_argument("--batch-size", type=int, default=12, help="每批图片数量")
    parser.add_argument("--output", type=Path, default=Path("results/corrections.csv"),
                        help="结果文件路径")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu", help="推理设备")
    args = parser.parse_args()
    paths, classes, labels = read_data(args.data)
    if not 0 < args.count <= len(paths) or args.batch_size <= 0 or len(classes) < 2:
        parser.error("请检查类别数、批量大小和输出数量")
    print(f"载入 {len(paths)} 张图片，{len(classes)} 个类别，设备 {args.device}")
    features = encode(paths, classes, args.model, args.device, args.batch_size)
    selected, predictions, margin = detect(*features, labels, args.count)
    if args.count < len(paths):
        _, _, baseline = detect(*features, labels, args.count, weight=0)
        for name, values in [("图文匹配", baseline), ("图文匹配与近邻投票", margin)]:
            boundary = values.sort(descending=True).values[args.count - 1:args.count + 1]
            print(f"{name}，入选与未入选的相邻分差为 {boundary[0] - boundary[1]:.3f}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["文件名", "原标签", "修正标签"])
        for i in selected.tolist():
            writer.writerow([paths[i].name, classes[labels[i]], classes[predictions[i]]])
    print(f"已将 {len(selected)} 条修正记录写入 {args.output}")


if __name__ == "__main__":
    main()
