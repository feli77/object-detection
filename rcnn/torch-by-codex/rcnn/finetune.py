from __future__ import annotations

import json
import time
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from .data import Record, VOCDetection, load_proposals, training_rois
from .model import RCNN, WarpCrop
from .utils import save_torch, seed_everything, sha256

if TYPE_CHECKING:
    from .caffenet import CaffeCrop


@lru_cache(maxsize=8)
def load_image(
    path: str | Path, architecture: str = "torchvision-alexnet"
) -> Image.Image | np.ndarray:
    if architecture == "caffenet":
        return cv2.imread(str(path), cv2.IMREAD_COLOR)
    with Image.open(path) as image:
        return image.convert("RGB")


class RegionDataset(Dataset[tuple[Tensor, int]]):
    def __init__(
        self,
        dataset: Iterable[Record],
        proposals: str | Path,
        cropper: WarpCrop | CaffeCrop | None = None,
        architecture: str = "torchvision-alexnet",
    ) -> None:
        self.records = list(dataset)
        self.rois: list[dict[str, np.ndarray]] = []
        for record in self.records:
            rois = training_rois(record, load_proposals(proposals, record))
            if architecture == "caffenet":
                # The author's window file serializes overlap with fprintf("%.3f").
                overlaps = rois["overlaps"]
                foreground = np.round(overlaps.max(1).astype(np.float64), 3) >= 0.5
                rois["labels"] = np.where(foreground, overlaps.argmax(1) + 1, 0)
            self.rois.append({"boxes": rois["boxes"], "labels": rois["labels"]})
        self.offsets = np.concatenate(([0], np.cumsum([len(r["boxes"]) for r in self.rois])))
        labels = np.concatenate([r["labels"] for r in self.rois])
        self.positive = np.flatnonzero(labels > 0)
        self.negative = np.flatnonzero(labels == 0)
        self.cropper = cropper or WarpCrop()
        self.architecture = architecture

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        record_index = int(np.searchsorted(self.offsets, index, side="right") - 1)
        roi_index = int(index - self.offsets[record_index])
        rois = self.rois[record_index]
        crop = self.cropper(load_image(self.records[record_index].image_path, self.architecture),
                            rois["boxes"][roi_index],
                            flip=bool(torch.rand(()) < 0.5))
        return crop, int(rois["labels"][roi_index])


class BalancedBatchSampler(Sampler[list[int]]):
    """Sample globally over windows, with replacement, 25% foreground per batch."""

    def __init__(
        self,
        positive: np.ndarray,
        negative: np.ndarray,
        batch_size: int = 128,
        steps: int = 70000,
        seed: int = 0,
    ) -> None:
        if batch_size < 4 or batch_size % 4:
            raise ValueError("batch_size must be a positive multiple of 4")
        if steps < 1 or not len(positive) or not len(negative):
            raise ValueError("Need positive and background regions and at least one training step")
        self.positive, self.negative = positive, negative
        self.batch_size, self.steps, self.seed = batch_size, steps, seed

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        for _ in range(self.steps):
            p = rng.choice(self.positive, self.batch_size // 4, replace=True)
            n = rng.choice(self.negative, self.batch_size * 3 // 4, replace=True)
            yield rng.permutation(np.concatenate((p, n))).tolist()


def finetune(
    dataset: VOCDetection,
    proposals: str | Path,
    output: str | Path,
    device: torch.device,
    steps: int = 70000,
    batch_size: int = 128,
    lr: float = 0.001,
    step_size: int = 20000,
    workers: int = 4,
    seed: int = 0,
    pretrained: bool = True,
    resume: str | Path | None = None,
    save_every: int = 1000,
    architecture: str = "torchvision-alexnet",
    initialization: str | Path | None = None,
) -> None:
    if steps < 1 or step_size < 1 or save_every < 1 or workers < 0 or lr <= 0:
        raise ValueError("Invalid training schedule")
    seed_everything(seed)
    if resume:
        checkpoint = torch.load(resume, map_location="cpu", weights_only=True)
        architecture = checkpoint["architecture"]
    if architecture == "caffenet":
        from .caffenet import CaffeNet
        from .optim import CaffeSGD

        model = CaffeNet(len(dataset.classes))
        if pretrained and not resume:
            if not initialization:
                raise ValueError("CaffeNet training requires --initialization from original weights")
            model.initialize(initialization)
            manifest = json.loads((Path(proposals) / "manifest.json").read_text())
            if manifest.get("origin") != "rcnn-release1-selective-search":
                raise ValueError("Paper-aligned training requires original Selective Search proposals")
        if resume:
            model.load_state_dict(checkpoint["model"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        model = RCNN(len(dataset.classes), pretrained=pretrained and resume is None)
    regions = RegionDataset(dataset, proposals, model.cropper(training=True), architecture)
    model.to(device)
    groups = []
    for name, parameter in model.named_parameters():
        multiplier = 10 if name.startswith("head.") else 1
        is_bias = name.endswith("bias")
        groups.append({"params": [parameter], "lr": lr * multiplier * (2 if is_bias else 1),
                       "lr_mult": multiplier * (2 if is_bias else 1),
                       "weight_decay": 0 if is_bias else 0.0005})
    optimizer = CaffeSGD(groups) if architecture == "caffenet" else torch.optim.SGD(groups, momentum=0.9)
    scheduler = (None if architecture == "caffenet" else
                 torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1))
    start = 0
    identity = dataset.identity()
    if resume:
        if checkpoint["classes"] != list(dataset.classes) or checkpoint["dataset"] != identity:
            raise ValueError("Resume checkpoint uses a different dataset")
        if checkpoint["preprocess"] != model.preprocess:
            raise ValueError("Resume checkpoint uses different preprocessing")
        if checkpoint["schedule"] != {"lr": lr, "step_size": step_size}:
            raise ValueError("Resume with the same --lr and --step-size")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start = checkpoint["step"]
    if start >= steps:
        raise ValueError("--steps must exceed the resumed checkpoint step")
    sampler = BalancedBatchSampler(regions.positive, regions.negative, batch_size,
                                   steps - start, seed + start)
    loader = DataLoader(regions, batch_sampler=sampler, num_workers=workers,
                        pin_memory=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()
    model.train()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(output).parent / "train.jsonl"
    begin = time.monotonic()
    init_sha = (checkpoint.get("initialization_sha256") if resume else
                sha256(initialization) if initialization else None)
    progress = tqdm(loader, initial=start, total=steps, desc="Fine-tune")
    for step, (images, labels) in enumerate(progress, start + 1):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if architecture == "caffenet":
            for group in optimizer.param_groups:
                group["lr"] = lr * 0.1 ** (step // step_size) * group["lr_mult"]
        loss = criterion(model(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite fine-tuning loss at step {step}")
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        progress.set_postfix(loss=f"{loss.item():.4f}")
        if step == start + 1 or step % 20 == 0:
            metric = {"step": step, "loss": loss.item(), "lr": optimizer.param_groups[0]["lr"],
                      "elapsed_seconds": time.monotonic() - begin}
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(metric) + "\n")
            print(json.dumps(metric), flush=True)
        if step % save_every == 0 or step == steps:
            save_torch(output, {"architecture": architecture, "preprocess": model.preprocess,
                                   "classes": list(dataset.classes), "model": model.state_dict(),
                                   "optimizer": optimizer.state_dict(),
                                   "scheduler": scheduler.state_dict() if scheduler else None,
                                   "step": step, "dataset": identity, "seed": seed,
                                   "schedule": {"lr": lr, "step_size": step_size},
                                   "initialization_sha256": init_sha,
                                   "pretrained": pretrained if not resume else checkpoint["pretrained"]})
