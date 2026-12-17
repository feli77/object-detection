import xml.etree.ElementTree as ET
from pathlib import Path

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize, to_tensor


VOC_CLASSES = (
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person", "pottedplant",
    "sheep", "sofa", "train", "tvmonitor",
)


def read_image(path: str | Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


class VOC2007(Dataset[tuple[Image.Image, dict[str, Tensor]]]):
    def __init__(self, root: str | Path, split: str) -> None:
        self.root = Path(root)
        self.ids = (self.root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
        self.annotations = [self.read_annotation(image_id) for image_id in self.ids]

    def read_annotation(self, image_id: str) -> dict[str, Tensor]:
        xml = ET.parse(self.root / "Annotations" / f"{image_id}.xml")
        boxes, labels, difficult = [], [], []
        for obj in xml.findall("object"):
            # VOC 的坐标从 1 开始、两端闭合。转成半开区间时只移动左上角。
            boxes.append([
                int(obj.findtext("bndbox/xmin")) - 1, int(obj.findtext("bndbox/ymin")) - 1,
                int(obj.findtext("bndbox/xmax")), int(obj.findtext("bndbox/ymax")),
            ])
            labels.append(VOC_CLASSES.index(obj.findtext("name")))
            difficult.append(obj.findtext("difficult", "0") == "1")
        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.long),
            "difficult": torch.tensor(difficult, dtype=torch.bool),
        }

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[Image.Image, dict[str, Tensor]]:
        return read_image(self.root / "JPEGImages" / f"{self.ids[index]}.jpg"), self.annotations[index]


def prepare_image(
    image: Image.Image, short_side: int, boxes: Tensor | None = None
) -> tuple[Tensor, Tensor, float, Tensor | None]:
    width, height = image.size
    if boxes is not None and torch.rand(()) < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        boxes = boxes.clone()
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

    scale = min(short_side / min(width, height), 1000 / max(width, height))
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    image = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    image = normalize(to_tensor(image), mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    # 取实际宽高的比值，框在缩放和还原时不会积累取整误差。
    xyxy_scale = torch.tensor([new_width / width, new_height / height] * 2)
    return image, xyxy_scale, scale, boxes * xyxy_scale if boxes is not None else None
