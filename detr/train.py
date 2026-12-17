import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from detr.data import CocoDetection, collate_fn
from detr.loss import SetCriterion
from detr.model import DETR
from evaluate import evaluate


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> None:
    model.train()
    total_loss = 0.0
    for step, (images, mask, targets) in enumerate(loader, start=1):
        targets = [
            {"labels": target["labels"].to(device), "boxes": target["boxes"].to(device)}
            for target in targets
        ]
        outputs = model(images.to(device), mask.to(device))
        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1, error_if_nonfinite=True)
        optimizer.step()

        total_loss += loss.item()
        if step % 100 == 0 or step == len(loader):
            print(f"  step {step}/{len(loader)}  loss={total_loss / step:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DETR-R50 on COCO 2017")
    parser.add_argument("--coco", required=True)
    parser.add_argument("--output-dir", default="outputs/detr-r50")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr-drop", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="skip ImageNet initialization")
    parser.add_argument("--resume", help="resume from a training checkpoint")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set = CocoDetection(args.coco, "train", short_side=args.short_side, max_size=args.max_size)
    val_set = CocoDetection(args.coco, "val", short_side=args.short_side, max_size=args.max_size)
    loader_options = dict(batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fn)
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    val_loader = DataLoader(val_set, **loader_options)

    model = DETR(pretrained_backbone=not (args.no_pretrained or args.resume)).to(device)
    criterion = SetCriterion().to(device)
    # backbone 的学习率比 Transformer 和检测头低一个数量级。
    backbone, detector = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (backbone if name.startswith("backbone.") else detector).append(parameter)
    optimizer = torch.optim.AdamW([
        {"params": detector, "lr": 1e-4},
        {"params": backbone, "lr": 1e-5},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_drop, gamma=0.1)

    start_epoch = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = checkpoint["epoch"] + 1

    checkpoint_path = output_dir / "checkpoint.pth"
    temporary_path = checkpoint_path.with_suffix(".tmp")
    for epoch in range(start_epoch, args.epochs):
        # 以 epoch 为单位固定随机种子，续训时仍能重现当轮的数据顺序和增强。
        seed_everything(args.seed + epoch)
        print(f"epoch {epoch + 1}/{args.epochs}", flush=True)
        train_one_epoch(model, criterion, train_loader, optimizer, device)
        scheduler.step()
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "args": vars(args),
        }, temporary_path)
        temporary_path.replace(checkpoint_path)
        evaluate(model, val_loader, val_set.coco, device)


if __name__ == "__main__":
    main()
