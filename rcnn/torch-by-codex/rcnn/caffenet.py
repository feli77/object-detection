"""PyTorch implementation of the CaffeNet used by the original R-CNN release."""

from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import ArrayLike
from PIL import Image
from torch import Tensor, nn

CAFFE_PREPROCESS = {"size": 227, "padding": 16, "order": "BGR", "scale": 1.0,
                    "mean": "ilsvrc_2012_mean_center_crop", "version": 1}


def caffe_round(value: float | np.floating[Any]) -> int:
    return int(np.copysign(np.floor(abs(value) + 0.5), value))


class CaffeCrop:
    """Caffe v0.999 WindowDataLayer warp, including integer bounds and mean placement.

    PIL inputs are RGB; ndarray inputs are OpenCV BGR. Input boxes are half-open xyxy.
    """

    def __init__(self, mean_image: ArrayLike, training: bool = False) -> None:
        self.mean = np.asarray(mean_image, np.float32)
        self.training = training
        if self.mean.shape != (3, 227, 227):
            raise ValueError("Caffe mean image must be CHW 3x227x227")

    def __call__(
        self, image: Image.Image | np.ndarray, box: ArrayLike, flip: bool = False
    ) -> Tensor:
        pixels = np.asarray(image)
        if isinstance(image, Image.Image):
            pixels = pixels[:, :, ::-1]
        if not self.training:
            pixels = pixels.astype(np.float32)
        # WindowDataLayer uses zero-based inclusive endpoints and float32 arithmetic.
        x1, y1, x2, y2 = np.asarray(box, np.int64)
        x2, y2 = x2 - 1, y2 - 1
        half_w, half_h = np.float32(x2 - x1 + 1) / 2, np.float32(y2 - y1 + 1) / 2
        cx, cy = np.float32(x1) + half_w, np.float32(y1) + half_h
        scale = np.float32(227) / np.float32(195)
        x1, x2 = caffe_round(cx - half_w * scale), caffe_round(cx + half_w * scale)
        y1, y2 = caffe_round(cy - half_h * scale), caffe_round(cy + half_h * scale)
        width, height = x2 - x1 + 1, y2 - y1 + 1
        left, top = max(0, -x1), max(0, -y1)
        right, bottom = max(0, x2 - pixels.shape[1] + 1), max(0, y2 - pixels.shape[0] + 1)
        x1, x2, y1, y2 = x1 + left, x2 - right, y1 + top, y2 - bottom
        sx, sy = np.float32(227) / width, np.float32(227) / height
        out_w, out_h = caffe_round((x2 - x1 + 1) * sx), caffe_round((y2 - y1 + 1) * sy)
        pad_x = caffe_round((right if flip else left) * sx)
        pad_y = caffe_round(top * sy)
        out_w, out_h = min(out_w, 227 - pad_x), min(out_h, 227 - pad_y)
        warped = cv2.resize(pixels[y1:y2 + 1, x1:x2 + 1], (out_w, out_h),
                            interpolation=cv2.INTER_LINEAR)
        if flip:
            warped = warped[:, ::-1]
        result = np.zeros((3, 227, 227), np.float32)
        result[:, pad_y:pad_y + out_h, pad_x:pad_x + out_w] = (
            warped.transpose(2, 0, 1).astype(np.float32)
            - self.mean[:, pad_y:pad_y + out_h, pad_x:pad_x + out_w])
        return torch.from_numpy(result)


class CaffeNet(nn.Module):
    architecture: str = "caffenet"
    preprocess: dict[str, Any] = CAFFE_PREPROCESS
    mean_image: Tensor

    def __init__(self, num_classes: int = 20, mean_image: ArrayLike | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(OrderedDict([
            ("conv1", nn.Conv2d(3, 96, 11, stride=4)), ("relu1", nn.ReLU()),
            ("pool1", nn.MaxPool2d(3, stride=2, ceil_mode=True)),
            ("norm1", nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=1)),
            ("conv2", nn.Conv2d(96, 256, 5, padding=2, groups=2)), ("relu2", nn.ReLU()),
            ("pool2", nn.MaxPool2d(3, stride=2, ceil_mode=True)),
            ("norm2", nn.LocalResponseNorm(5, alpha=1e-4, beta=0.75, k=1)),
            ("conv3", nn.Conv2d(256, 384, 3, padding=1)), ("relu3", nn.ReLU()),
            ("conv4", nn.Conv2d(384, 384, 3, padding=1, groups=2)), ("relu4", nn.ReLU()),
            ("conv5", nn.Conv2d(384, 256, 3, padding=1, groups=2)), ("relu5", nn.ReLU()),
            ("pool5", nn.MaxPool2d(3, stride=2, ceil_mode=True)),
        ]))
        self.fc = nn.Sequential(OrderedDict([
            ("fc6", nn.Linear(9216, 4096)), ("relu6", nn.ReLU()), ("drop6", nn.Dropout(0.5)),
            ("fc7", nn.Linear(4096, 4096)), ("relu7", nn.ReLU()), ("drop7", nn.Dropout(0.5)),
        ]))
        self.head = nn.Linear(4096, num_classes + 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        self.register_buffer("mean_image", torch.zeros(3, 227, 227) if mean_image is None
                             else torch.as_tensor(mean_image, dtype=torch.float32).clone())

    def cropper(self, training: bool = False) -> CaffeCrop:
        return CaffeCrop(self.mean_image.detach().cpu().numpy(), training=training)

    def extract(self, x: Tensor) -> tuple[Tensor, Tensor]:
        pool5 = self.features(x).flatten(1)
        return self.fc(pool5), pool5

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.extract(x)[0])

    def initialize(self, path: str | Path) -> None:
        initial = torch.load(path, map_location="cpu", weights_only=True)
        if initial["architecture"] != self.architecture:
            raise ValueError("Expected converted original CaffeNet initialization")
        missing, extra = self.load_state_dict(initial["model"], strict=False)
        if set(missing) != {"head.weight", "head.bias"} or extra:
            raise ValueError(f"Invalid initialization parameters: missing={missing}, extra={extra}")
