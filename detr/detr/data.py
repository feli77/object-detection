import random
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import Tensor
from torchvision.datasets import CocoDetection as TorchvisionCocoDetection
from torchvision.ops import box_convert, clip_boxes_to_image
from torchvision.transforms import RandomCrop
from torchvision.transforms import functional as F


def _resize(image: Image.Image, short_side: int, max_size: int | None = None) -> Image.Image:
    width, height = image.size
    original_short, original_long = min(width, height), max(width, height)
    if max_size is not None and original_long * short_side > max_size * original_short:
        short_side = max(1, round(max_size * original_short / original_long))
    return F.resize(image, [height * short_side // original_short, width * short_side // original_short])


def preprocess_image(image: Image.Image, short_side: int = 800, max_size: int = 1333) -> Tensor:
    """验证和推理共用的缩放与 ImageNet 归一化。"""
    image = _resize(image.convert("RGB"), short_side, max_size)
    return F.normalize(F.to_tensor(image), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class CocoDetection(TorchvisionCocoDetection):
    def __init__(self, root: str | Path, split: str, *, short_side: int = 800, max_size: int = 1333) -> None:
        root = Path(root)
        super().__init__(root / f"{split}2017", root / "annotations" / f"instances_{split}2017.json")
        self.is_train = split == "train"
        self.short_side = short_side
        self.max_size = max_size

        # 自定义短边时，训练的各个尺度按相同比例缩放。
        def scale(size: int) -> int:
            return max(1, round(size * short_side / 800))

        self.train_scales = [scale(size) for size in range(480, 801, 32)]
        self.pre_crop_scales = [scale(size) for size in (400, 500, 600)]
        self.crop_min, self.crop_max = scale(384), scale(600)

    def _augment(self, image: Image.Image, boxes: Tensor) -> tuple[Image.Image, Tensor]:
        width, height = image.size
        if random.random() < 0.5:
            image = F.hflip(image)
            # 翻转时，旧框的右边界变成新框的左边界。
            boxes[:, 0::2] = width - boxes[:, [2, 0]]

        # 一半的图像在最终多尺度缩放前，先缩放一次，再随机裁剪。
        if random.random() >= 0.5:
            image = _resize(image, random.choice(self.pre_crop_scales))
            resized_width, resized_height = image.size
            scale_x, scale_y = resized_width / width, resized_height / height
            boxes = boxes * boxes.new_tensor([scale_x, scale_y, scale_x, scale_y])

            crop_width = random.randint(self.crop_min, min(resized_width, self.crop_max))
            crop_height = random.randint(self.crop_min, min(resized_height, self.crop_max))
            top, left, _, _ = RandomCrop.get_params(image, (crop_height, crop_width))
            image = F.crop(image, top, left, crop_height, crop_width)
            boxes = boxes - boxes.new_tensor([left, top, left, top])
        return image, boxes

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        image, annotations = super().__getitem__(index)
        original_width, original_height = image.size
        annotations = [obj for obj in annotations if not obj.get("iscrowd", 0)]
        boxes = torch.tensor([obj["bbox"] for obj in annotations], dtype=torch.float32).reshape(-1, 4)
        boxes = box_convert(boxes, in_fmt="xywh", out_fmt="xyxy")
        # 保留稀疏的 COCO category_id，以便直接使用官方检测权重。
        labels = torch.tensor([obj["category_id"] for obj in annotations], dtype=torch.long)

        short_side = self.short_side
        if self.is_train:
            image, boxes = self._augment(image, boxes)
            short_side = random.choice(self.train_scales)

        width, height = image.size
        boxes = clip_boxes_to_image(boxes, (height, width))
        keep = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
        boxes = box_convert(boxes[keep], in_fmt="xyxy", out_fmt="cxcywh")
        # 按未填充的图像尺寸归一化，最终缩放同时改变像素坐标和图像尺寸，比例不变。
        boxes = boxes / boxes.new_tensor([width, height, width, height])
        target = {
            "boxes": boxes,
            "labels": labels[keep],
            "image_id": torch.tensor(self.ids[index]),
            "orig_size": torch.tensor([original_height, original_width]),
        }
        return preprocess_image(image, short_side, self.max_size), target


def pad_images(images: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """在右侧和下方填充图像，掩码的 True 表示填充位置。"""
    max_height = max(image.shape[-2] for image in images)
    max_width = max(image.shape[-1] for image in images)
    batch = images[0].new_zeros((len(images), 3, max_height, max_width))
    padding_mask = images[0].new_ones((len(images), max_height, max_width), dtype=torch.bool)
    for index, image in enumerate(images):
        height, width = image.shape[-2:]
        batch[index, :, :height, :width] = image
        padding_mask[index, :height, :width] = False
    return batch, padding_mask


def collate_fn(
    batch: Sequence[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[Tensor, Tensor, tuple[dict[str, Tensor], ...]]:
    images, targets = zip(*batch)
    images, padding_mask = pad_images(images)
    return images, padding_mask, targets
