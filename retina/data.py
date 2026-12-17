from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torchvision.datasets import CocoDetection
from torchvision.ops import box_convert, clip_boxes_to_image
from torchvision.transforms import functional as TF


def prepare_image(image: Image.Image, min_size: int, max_size: int) -> tuple[Tensor, Tensor]:
    """等比缩放 RGB 图像，返回归一化张量和变换 xyxy 坐标的比例。"""
    width, height = image.size
    ratio = min(min_size / min(width, height), max_size / max(width, height))
    new_width = max(1, round(width * ratio))
    new_height = max(1, round(height * ratio))
    image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    image = TF.pil_to_tensor(image).float().div_(255)
    image = TF.normalize(image, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    # 取整后，宽、高的实际缩放比例可能略有不同。
    sx, sy = new_width / width, new_height / height
    return image, torch.tensor((sx, sy, sx, sy))


class CocoDataset(CocoDetection):
    def __init__(
        self,
        images: str | Path,
        annotations: str | Path,
        resize: tuple[int, int],
        training: bool = False,
    ) -> None:
        super().__init__(images, str(annotations))
        self.resize = resize
        self.training = training
        self.categories = {key: self.coco.cats[key]["name"] for key in sorted(self.coco.cats)}
        self.category_to_label = {key: label for label, key in enumerate(self.categories)}

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Any]]:
        image, annotations = super().__getitem__(index)
        image, scale = prepare_image(image, *self.resize)

        instances = [ann for ann in annotations if not ann.get("iscrowd", 0)]
        boxes = torch.tensor([ann["bbox"] for ann in instances], dtype=torch.float32)
        boxes = box_convert(boxes.reshape(-1, 4), in_fmt="xywh", out_fmt="xyxy") * scale
        boxes = clip_boxes_to_image(boxes, image.shape[-2:])
        labels = torch.tensor(
            [self.category_to_label[ann["category_id"]] for ann in instances],
            dtype=torch.long,
        )
        valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes, labels = boxes[valid], labels[valid]

        if self.training and torch.rand(()) < 0.5:
            image = image.flip(-1)
            boxes[:, [0, 2]] = image.shape[-1] - boxes[:, [2, 0]]

        return image, {
            "boxes": boxes, "labels": labels, "image_id": self.ids[index], "scale": scale,
        }


def collate(
    batch: Sequence[tuple[Tensor, dict[str, Any]]],
) -> tuple[tuple[Tensor, ...], tuple[dict[str, Any], ...]]:
    # 各图尺寸和框数量可以不同，交由模型统一 padding。
    return tuple(zip(*batch))
