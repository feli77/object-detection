import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .boxes import as_boxes, box_iou, clip_boxes
from .utils import sha256

VOC_CLASSES = (
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
)


@dataclass
class Record:
    image_id: str
    image_path: Path
    width: int
    height: int
    boxes: np.ndarray
    labels: np.ndarray
    difficult: np.ndarray


class VOCDetection:
    """Read an extracted VOC2007/VOC2012 directory without downloading implicitly."""

    classes: tuple[str, ...] = VOC_CLASSES

    def __init__(
        self, root: str | Path, split: str = "trainval", limit: int | None = None
    ) -> None:
        self.root = Path(root).resolve()
        self.split = split
        split_file = self.root / "ImageSets" / "Main" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Missing {split_file}; --voc-root must point to VOC2007 itself.")
        self.ids = [line.split()[0] for line in split_file.read_text().splitlines() if line.strip()]
        if limit is not None:
            if limit < 1:
                raise ValueError("--limit must be positive")
            self.ids = self.ids[:limit]
        if not self.ids or len(self.ids) != len(set(self.ids)):
            raise ValueError("VOC split is empty or contains duplicate image IDs")

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator[Record]:
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int) -> Record:
        image_id = self.ids[index]
        xml_path = self.root / "Annotations" / f"{image_id}.xml"
        xml = ET.parse(xml_path).getroot()
        width, height = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
        boxes, labels, difficult = [], [], []
        for obj in xml.findall("object"):
            name = obj.findtext("name")
            if name not in self.classes:
                raise ValueError(f"Unknown class {name!r} in {xml_path}")
            b = [float(obj.findtext(f"bndbox/{key}")) for key in ("xmin", "ymin", "xmax", "ymax")]
            b[0] -= 1
            b[1] -= 1
            boxes.append(b)
            labels.append(self.classes.index(name) + 1)
            difficult.append(int(obj.findtext("difficult", "0")) != 0)
        boxes = clip_boxes(boxes, width, height)
        if np.any(boxes[:, 2:] <= boxes[:, :2]):
            raise ValueError(f"Degenerate annotation in {xml_path}")
        return Record(image_id, self.root / "JPEGImages" / f"{image_id}.jpg", width, height,
                      boxes, np.asarray(labels, np.int64), np.asarray(difficult, bool))

    def identity(self) -> dict[str, Any]:
        return {"root": str(self.root), "split": self.split, "ids": self.ids,
                "annotations": [sha256(self.root / "Annotations" / f"{i}.xml") for i in self.ids],
                "images": [[(self.root / "JPEGImages" / f"{i}.jpg").stat().st_size,
                            (self.root / "JPEGImages" / f"{i}.jpg").stat().st_mtime_ns]
                           for i in self.ids]}


def load_proposals(directory: str | Path, record: Record) -> np.ndarray:
    path = Path(directory) / f"{record.image_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; run the proposals stage first.")
    with np.load(path, allow_pickle=False) as data:
        boxes = as_boxes(data["boxes"])
    if not np.isfinite(boxes).all():
        raise ValueError(f"Non-finite proposals: {path}")
    boxes = clip_boxes(boxes, record.width, record.height)
    return boxes[(boxes[:, 2:] > boxes[:, :2]).all(1)]


def training_rois(
    record: Record, proposals: ArrayLike, num_classes: int = 20
) -> dict[str, np.ndarray]:
    """As in the author's roidb, all GT (including difficult) participates in training."""
    boxes = np.concatenate((record.boxes, as_boxes(proposals)))
    gt_classes = np.zeros(len(boxes), np.int64)
    gt_classes[:len(record.boxes)] = record.labels
    overlaps = np.zeros((len(boxes), num_classes), np.float32)
    all_iou = box_iou(boxes, record.boxes)
    for cls in range(1, num_classes + 1):
        mask = record.labels == cls
        if mask.any():
            overlaps[:, cls - 1] = all_iou[:, mask].max(1)
    labels = np.zeros(len(boxes), np.int64)
    matched_boxes = np.zeros_like(boxes)
    max_iou = np.zeros(len(boxes), np.float32)
    if len(record.boxes):
        assignment = all_iou.argmax(1)
        max_iou = all_iou[np.arange(len(boxes)), assignment]
        labels[max_iou >= 0.5] = record.labels[assignment[max_iou >= 0.5]]
        matched_boxes = record.boxes[assignment]
    return {"boxes": boxes, "labels": labels, "gt_classes": gt_classes, "overlaps": overlaps,
                "matched_boxes": matched_boxes, "max_iou": max_iou}
