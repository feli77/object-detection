from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from PIL import Image
from torch import Tensor, nn
from torchvision.models import AlexNet_Weights, alexnet
from torchvision.transforms import functional as TF

from .utils import sha256

if TYPE_CHECKING:
    from .caffenet import CaffeNet

PREPROCESS = {"size": 227, "padding": 16, "mean": [0.485, 0.456, 0.406],
              "std": [0.229, 0.224, 0.225], "version": 1}


class WarpCrop:
    """Warp each independent region with 16 output pixels of context on each side."""

    def __init__(self, size: int = 227, padding: int = 16) -> None:
        if size <= 2 * padding or padding < 0:
            raise ValueError("Crop size must exceed twice its padding")
        self.size, self.padding = size, padding

    def __call__(self, image: Image.Image, box: ArrayLike, flip: bool = False) -> Tensor:
        x1, y1, x2, y2 = map(float, box)
        factor = self.size / (self.size - 2 * self.padding)
        w, h = (x2 - x1) * factor, (y2 - y1) * factor
        if min(w, h) <= 0:
            raise ValueError("Crop box must have positive width and height")
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        # Affine sampling allows fractional bounds and mean-filled context outside the image.
        crop = image.transform((self.size, self.size), Image.Transform.AFFINE,
                               (w / self.size, 0, cx - w / 2,
                                0, h / self.size, cy - h / 2),
                               resample=Image.Resampling.BILINEAR,
                               fillcolor=tuple(round(v * 255) for v in PREPROCESS["mean"]))
        if flip:
            crop = TF.hflip(crop)
        return TF.normalize(TF.to_tensor(crop), PREPROCESS["mean"], PREPROCESS["std"])


class RCNN(nn.Module):
    """AlexNet with a disposable (K+1)-way fine-tuning head, no shared-image RoI pooling."""

    architecture: str = "torchvision-alexnet"
    preprocess: dict[str, Any] = PREPROCESS

    def __init__(self, num_classes: int = 20, pretrained: bool = True) -> None:
        super().__init__()
        net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features
        self.avgpool = net.avgpool
        self.fc = nn.Sequential(*list(net.classifier.children())[:-1])
        self.head = nn.Linear(4096, num_classes + 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.num_classes = num_classes

    def extract(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pool5 = self.avgpool(self.features(x)).flatten(1)
        fc7 = self.fc(pool5)
        return fc7, pool5

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.extract(x)[0])

    def cropper(self, training: bool = False) -> WarpCrop:
        return WarpCrop()


def load_cnn(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[RCNN | CaffeNet, dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("architecture") == "caffenet":
        from .caffenet import CaffeNet

        model = CaffeNet(len(checkpoint["classes"]))
    elif checkpoint.get("architecture") == "torchvision-alexnet":
        model = RCNN(num_classes=len(checkpoint["classes"]), pretrained=False)
    else:
        raise ValueError("Expected an R-CNN fine-tuning checkpoint")
    if checkpoint.get("preprocess") != model.preprocess:
        raise ValueError("Checkpoint preprocessing is incompatible")
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint


@torch.inference_mode()
def extract_regions(
    model: RCNN | CaffeNet,
    image: Image.Image,
    boxes: np.ndarray,
    device: str | torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    cropper = model.cropper()
    fc7, pool5 = [], []
    for start in range(0, len(boxes), batch_size):
        batch = torch.stack([cropper(image, b) for b in boxes[start:start + batch_size]])
        f, p = model.extract(batch.to(device))
        fc7.append(f.cpu().numpy())
        pool5.append(p.cpu().numpy())
    return (np.concatenate(fc7) if fc7 else np.empty((0, 4096), np.float32),
            np.concatenate(pool5) if pool5 else np.empty((0, 9216), np.float32))


def network_identity(path: str | Path) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return {"sha256": sha256(path), "preprocess": checkpoint["preprocess"]}
