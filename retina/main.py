import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageDraw
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights
from torchvision.ops import box_convert

from data import CocoDataset, collate, prepare_image
from model import RetinaNet


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    resize = (args.min_size, args.max_size)
    dataset = CocoDataset(args.images, args.annotations, resize, training=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, collate_fn=collate)
    weights = None if args.no_pretrained else ResNet50_Weights.IMAGENET1K_V1
    model = RetinaNet(len(dataset.categories), weights=weights).to(device).train()
    if weights is not None:
        # 小批次训练时沿用预训练主干的 BatchNorm 统计量。
        for layer in model.backbone.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval().requires_grad_(False)

    # 论文的全局 batch size 为 16，基准学习率为 0.01。
    lr = args.lr if args.lr is not None else 0.01 * args.batch_size / 16
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[8, 11], gamma=0.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        running_losses = torch.zeros(2, device=device)
        for step, (images, targets) in enumerate(loader, 1):
            images = [image.to(device) for image in images]
            targets = [
                {"boxes": target["boxes"].to(device), "labels": target["labels"].to(device)}
                for target in targets
            ]
            optimizer.zero_grad(set_to_none=True)
            losses = model(images, targets)
            cls_loss, box_loss = losses["classification"], losses["regression"]
            (cls_loss + box_loss).backward()
            optimizer.step()

            running_losses += torch.stack((cls_loss.detach(), box_loss.detach()))
            if step % 50 == 0 or step == len(loader):
                cls_mean, box_mean = (running_losses / step).tolist()
                print(f"Epoch {epoch}/{args.epochs} | {step}/{len(loader)} | "
                      f"cls {cls_mean:.4f} | box {box_mean:.4f}", flush=True)

        scheduler.step()
        checkpoint = {"model": model.state_dict(), "categories": dataset.categories,
                      "resize": resize}
        with TemporaryDirectory(dir=args.output.parent) as temporary_dir:
            temporary_path = Path(temporary_dir) / "weights.pt"
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(args.output)


def load_model(
    path: str | Path, device: torch.device
) -> tuple[RetinaNet, dict[int, str], tuple[int, int]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    categories = checkpoint["categories"]
    model = RetinaNet(len(categories))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), categories, checkpoint["resize"]


@torch.inference_mode()
def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    model, categories, resize = load_model(args.weights, device)
    dataset = CocoDataset(args.images, args.annotations, resize)
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                        collate_fn=collate)
    category_ids = list(categories)
    results = []
    for images, targets in loader:
        predictions = model([image.to(device) for image in images])
        for prediction, target in zip(predictions, targets):
            boxes = prediction["boxes"].cpu() / target["scale"]
            boxes = box_convert(boxes, in_fmt="xyxy", out_fmt="xywh").tolist()
            scores = prediction["scores"].tolist()
            labels = prediction["labels"].tolist()
            for box, score, label in zip(boxes, scores, labels):
                results.append({
                    "image_id": target["image_id"], "category_id": category_ids[label],
                    "bbox": box, "score": score,
                })

    if results:
        detections = dataset.coco.loadRes(results)
    else:
        # COCO.loadRes 需要至少一条预测，空结果也应正常参与评估。
        detections = COCO()
        detections.dataset = {**dataset.coco.dataset, "annotations": []}
        detections.createIndex()
    evaluator = COCOeval(dataset.coco, detections, "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()


@torch.inference_mode()
def predict(args: argparse.Namespace, device: torch.device) -> None:
    model, categories, resize = load_model(args.weights, device)
    with Image.open(args.image) as original:
        image = original.convert("RGB")
    tensor, scale = prepare_image(image, *resize)
    prediction, = model([tensor.to(device)], score_threshold=args.score_threshold)

    boxes = (prediction["boxes"].cpu() / scale).tolist()
    scores = prediction["scores"].tolist()
    labels = prediction["labels"].tolist()
    names = list(categories.values())
    draw = ImageDraw.Draw(image)
    for box, score, label in zip(boxes, scores, labels):
        draw.rectangle(box, outline="lime", width=2)
        draw.text(box[:2], f"{names[label]} {score:.2f}", fill="white",
                  stroke_width=1, stroke_fill="black")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"{len(boxes)} detections saved to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RetinaNet on COCO")
    commands = parser.add_subparsers(required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    coco = argparse.ArgumentParser(add_help=False, parents=[common])
    coco.add_argument("--batch-size", type=int, default=2)
    coco.add_argument("--workers", type=int, default=2)

    training = commands.add_parser("train", parents=[coco])
    training.add_argument("--images", type=Path, default=Path("data/coco/train2017"))
    training.add_argument("--annotations", type=Path,
                          default=Path("data/coco/annotations/instances_train2017.json"))
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--min-size", type=int, default=600)
    training.add_argument("--max-size", type=int, default=1333)
    training.add_argument("--lr", type=float)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--no-pretrained", action="store_true")
    training.add_argument("--output", type=Path, default=Path("runs/retinanet.pt"))
    training.set_defaults(run=train)

    testing = commands.add_parser("eval", parents=[coco])
    testing.add_argument("--images", type=Path, default=Path("data/coco/val2017"))
    testing.add_argument("--annotations", type=Path,
                         default=Path("data/coco/annotations/instances_val2017.json"))
    testing.add_argument("weights", type=Path)
    testing.set_defaults(run=evaluate)

    inference = commands.add_parser("predict", parents=[common])
    inference.add_argument("weights", type=Path)
    inference.add_argument("image", type=Path)
    inference.add_argument("--score-threshold", type=float, default=0.05)
    inference.add_argument("--output", type=Path, default=Path("runs/prediction.png"))
    inference.set_defaults(run=predict)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.run(args, torch.device(args.device))
