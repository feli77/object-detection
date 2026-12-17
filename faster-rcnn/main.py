import argparse
import random
from collections.abc import Iterator
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import DataLoader

from data import VOC_CLASSES, VOC2007, prepare_image, read_image
from evaluate import evaluate_voc2007
from model import FasterRCNN


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def shuffled_images(dataset: VOC2007) -> Iterator[tuple[Image.Image, dict[str, Tensor]]]:
    loader = DataLoader(dataset, batch_size=None, shuffle=True)
    while True:
        yield from loader


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    dataset = VOC2007(args.voc_root, "trainval")
    images = shuffled_images(dataset)
    model = FasterRCNN(pretrained=not args.no_pretrained).to(args.device)
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (biases if name.endswith(".bias") else weights).append(parameter)
    optimizer = torch.optim.SGD(
        [{"params": weights}, {"params": biases, "lr": 0.002, "weight_decay": 0}],
        lr=0.001, momentum=0.9, weight_decay=0.0005,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[args.lr_drop], gamma=0.1)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_losses = {}
        # 每次前向只放一张图，两张图的梯度平均后再更新（原版 iter_size=2）。
        for _ in range(2):
            image, target = next(images)
            ordinary = ~target["difficult"]
            image, _, scale, boxes = prepare_image(image, args.short_side, target["boxes"][ordinary])
            target = {"boxes": boxes.to(args.device), "labels": target["labels"][ordinary].to(args.device)}
            losses = model(image.to(args.device), target, image_scale=scale)
            (sum(losses.values()) / 2).backward()
            for name, loss in losses.items():
                step_losses[name] = step_losses.get(name, 0) + loss.detach() / 2
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 20 == 0 or step == args.steps:
            detail = "  ".join(f"{name}={loss.item():.4f}" for name, loss in step_losses.items())
            print(f"{step}/{args.steps}  {detail}", flush=True)
        if step % 5000 == 0 or step == args.steps:
            torch.save(model.state_dict(), args.output)


def load_detector(args: argparse.Namespace) -> FasterRCNN:
    model = FasterRCNN()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    return model.to(args.device).eval()


@torch.inference_mode()
def detect(model: FasterRCNN, image: Image.Image, args: argparse.Namespace) -> dict[str, Tensor]:
    tensor, xyxy_scale, scale, _ = prepare_image(image, args.short_side)
    result = model(tensor.to(args.device), image_scale=scale, score_threshold=args.score_threshold)
    result = {key: value.cpu() for key, value in result.items()}
    result["boxes"] /= xyxy_scale
    return result


def evaluate(args: argparse.Namespace) -> None:
    dataset = VOC2007(args.voc_root, "test")
    model = load_detector(args)
    predictions = []
    for index, (image, _) in enumerate(dataset, start=1):
        predictions.append(detect(model, image, args))
        if index % 100 == 0:
            print(f"{index}/{len(dataset)}", flush=True)
    ap = evaluate_voc2007(dataset.annotations, predictions)
    for name, value in ap.items():
        print(f"{name:12s} {value:.2%}")
    if ap:
        print(f"VOC 2007 mAP@0.5: {sum(ap.values()) / len(ap):.2%}")


def predict(args: argparse.Namespace) -> None:
    model = load_detector(args)
    image = read_image(args.image)
    result = detect(model, image, args)
    draw = ImageDraw.Draw(image)
    for box, score, label in zip(result["boxes"], result["scores"], result["labels"]):
        draw.rectangle(box.tolist(), outline="lime", width=2)
        draw.text(box[:2].tolist(), f"{VOC_CLASSES[label]} {score:.2f}", fill="lime", stroke_width=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"{len(result['boxes'])} detections → {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Faster R-CNN on PASCAL VOC 2007")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--steps", type=int, default=70000)
    training.add_argument("--lr-drop", type=int, default=50000)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--no-pretrained", action="store_true")
    training.add_argument("--output", type=Path, default=Path("runs/faster-rcnn.pt"))
    evaluation = commands.add_parser("eval")
    prediction = commands.add_parser("predict")
    prediction.add_argument("--output", type=Path, default=Path("runs/prediction.jpg"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for command, run in ((training, train), (evaluation, evaluate), (prediction, predict)):
        command.set_defaults(run=run)
        command.add_argument("--device", default=device)
        command.add_argument("--short-side", type=int, default=600)
    for command in (training, evaluation):
        command.add_argument("--voc-root", type=Path, required=True)
    for command, threshold in ((evaluation, 0.05), (prediction, 0.5)):
        command.add_argument("checkpoint", type=Path)
        command.add_argument("--score-threshold", type=float, default=threshold)
    prediction.add_argument("image", type=Path)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
