from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike
from PIL import Image, ImageDraw

from .boxes import as_boxes, clip_boxes, decode_boxes, nms
from .model import extract_regions, load_cnn
from .proposals import selective_search
from .regression import predict_deltas
from .utils import sha256


class Detector:
    def __init__(
        self,
        checkpoint: str | Path,
        svm: str | Path,
        bbox: str | Path | None,
        device: str | torch.device,
        batch_size: int = 128,
    ) -> None:
        self.model, metadata = load_cnn(checkpoint, device)
        self.classes = metadata["classes"]
        self.device, self.batch_size = device, batch_size
        digest = sha256(checkpoint)
        with np.load(svm, allow_pickle=False) as data:
            self.svm = dict(data)
        self.bbox: dict[str, np.ndarray] | None = None
        if bbox:
            with np.load(bbox, allow_pickle=False) as data:
                self.bbox = dict(data)
        for name, component in (("SVM", self.svm), ("regressor", self.bbox)):
            if component is None:
                continue
            if component["classes"].tolist() != self.classes:
                raise ValueError(f"{name} classes differ from the CNN")
            if component["network_sha256"].item() != digest:
                raise ValueError(f"{name} was trained with another CNN checkpoint")
        if (self.bbox is not None
                and self.svm["cache_sha256"].item() != self.bbox["cache_sha256"].item()):
            raise ValueError("SVM and regressor were trained on different feature caches")

    def predict(
        self,
        image: Image.Image,
        boxes: ArrayLike | None = None,
        score_threshold: float = 0.0,
        nms_threshold: float = 0.3,
        mode: str = "fast",
        max_proposals: int | None = None,
        min_size: int = 10,
    ) -> list[dict[str, Any]]:
        image = image.convert("RGB")
        if not 0 <= nms_threshold <= 1:
            raise ValueError("NMS threshold must lie in [0,1]")
        if boxes is None:
            boxes = selective_search(np.asarray(image), mode, max_proposals, min_size)
        boxes = clip_boxes(boxes, *image.size)
        boxes = boxes[(boxes[:, 2:] > boxes[:, :2]).all(1)]
        fc7, pool5 = extract_regions(self.model, image, boxes, self.device, self.batch_size)
        scores = (fc7 * self.svm["scale"]) @ self.svm["weights"].T + self.svm["biases"]
        if self.bbox is not None:
            pool5 *= self.bbox["scale"]
        detections = []
        for cls, name in enumerate(self.classes):
            selected = np.flatnonzero(scores[:, cls] > score_threshold)
            class_boxes = boxes[selected]
            class_scores = scores[selected, cls]
            if self.bbox is not None and len(selected):
                deltas = predict_deltas(pool5[selected], self.bbox["weights"][cls],
                                        self.bbox["means"][cls], self.bbox["inverses"][cls])
                class_boxes = clip_boxes(decode_boxes(class_boxes, deltas), *image.size)
            valid = (class_boxes[:, 2:] > class_boxes[:, :2]).all(1)
            class_boxes, class_scores = class_boxes[valid], class_scores[valid]
            for index in nms(class_boxes, class_scores, nms_threshold):
                detections.append({"label": cls + 1, "class_name": name,
                                       "score": float(class_scores[index]),
                                       "box": class_boxes[index].tolist()})
        return sorted(detections, key=lambda d: -d["score"])


def draw_detections(
    image: Image.Image, detections: Sequence[dict[str, Any]], output: str | Path
) -> None:
    image = image.convert("RGB").copy()
    draw = ImageDraw.Draw(image)
    for detection in detections:
        box = as_boxes([detection["box"]])[0].tolist()
        cls = detection["label"]
        color = ((37 * cls + 80) % 256, (97 * cls + 100) % 256, (67 * cls + 160) % 256)
        draw.rectangle(box, outline=color, width=2)
        text = f"{detection['class_name']} {detection['score']:.2f}"
        draw.text((box[0], max(0, box[1] - 12)), text, fill=color)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    image.save(output)
