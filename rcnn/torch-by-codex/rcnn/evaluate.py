from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike
from PIL import Image
from tqdm import tqdm

from .boxes import as_boxes, box_iou
from .data import Record, VOCDetection, load_proposals
from .utils import save_json

if TYPE_CHECKING:
    from .detector import Detector


def voc_ap(recall: ArrayLike, precision: ArrayLike, use_07_metric: bool = True) -> float:
    recall, precision = np.asarray(recall), np.asarray(precision)
    if use_07_metric:
        return float(sum(precision[recall >= t].max() if np.any(recall >= t) else 0
                         for t in np.linspace(0, 1, 11)) / 11)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    indices = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[indices + 1] - mrec[indices]) * mpre[indices + 1]))


def evaluate_detections(
    records: Iterable[Record],
    predictions: Mapping[str, Sequence[dict[str, Any]]],
    classes: Sequence[str],
    use_07_metric: bool = True,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    records = list(records)
    ids = {r.image_id for r in records}
    if set(predictions) != ids:
        raise ValueError("Predictions must contain exactly the evaluation image IDs (including empty lists)")
    per_class = {}
    for cls, name in enumerate(classes, 1):
        ground_truth = {}
        num_positives = 0
        for record in records:
            mask = record.labels == cls
            difficult = record.difficult[mask]
            ground_truth[record.image_id] = {"boxes": record.boxes[mask], "difficult": difficult,
                                               "detected": np.zeros(mask.sum(), bool)}
            num_positives += int((~difficult).sum())
        detections = [(image_id, det) for image_id, ds in predictions.items()
                      for det in ds if det["label"] == cls]
        detections.sort(key=lambda item: -item[1]["score"])
        tp, fp = np.zeros(len(detections)), np.zeros(len(detections))
        for i, (image_id, det) in enumerate(detections):
            gt = ground_truth[image_id]
            overlap = box_iou(as_boxes([det["box"]]), gt["boxes"])[0]
            if len(overlap) and overlap.max() > iou_threshold:
                match = overlap.argmax()
                if gt["difficult"][match]:
                    continue  # difficult matches are neither TP nor FP
                if not gt["detected"][match]:
                    tp[i] = 1
                    gt["detected"][match] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        tp, fp = tp.cumsum(), fp.cumsum()
        recall = tp / max(num_positives, 1)
        precision = tp / np.maximum(tp + fp, 1e-12)
        ap = voc_ap(recall, precision, use_07_metric) if num_positives else None
        per_class[name] = {"ap": ap, "num_positives": num_positives, "num_detections": len(detections)}
    aps = [d["ap"] for d in per_class.values() if d["ap"] is not None]
    return {"mAP": float(np.mean(aps)) if aps else None, "per_class": per_class,
                "metric": "VOC2007 11-point AP" if use_07_metric else "VOC integral AP",
                "iou_threshold": iou_threshold, "num_images": len(records), "evaluated_classes": len(aps)}


def export_voc(
    predictions: Mapping[str, Sequence[dict[str, Any]]],
    classes: Sequence[str],
    output: str | Path,
) -> None:
    """Convert internal half-open coordinates back to VOC one-based inclusive boxes."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for cls, name in enumerate(classes, 1):
        lines = []
        for image_id, detections in predictions.items():
            for det in detections:
                if det["label"] != cls:
                    continue
                x1, y1, x2, y2 = det["box"]
                lines.append(f"{image_id} {det['score']:.8f} {x1 + 1:.4f} {y1 + 1:.4f} "
                             f"{x2:.4f} {y2:.4f}\n")
        (output / f"det_{name}.txt").write_text("".join(lines))


def evaluate_dataset(
    detector: Detector,
    dataset: VOCDetection,
    output: str | Path,
    proposals: str | Path | None = None,
    use_07_metric: bool = True,
    score_threshold: float = -float("inf"),
    nms_threshold: float = 0.3,
    mode: str = "fast",
    max_proposals: int | None = None,
    min_size: int = 10,
) -> dict[str, Any]:
    predictions = {}
    for record in tqdm(dataset, desc="Detect evaluation split"):
        # No training_rois call: evaluation must never append GT boxes to proposals.
        boxes = load_proposals(proposals, record) if proposals else None
        with Image.open(record.image_path) as image:
            predictions[record.image_id] = detector.predict(
                image, boxes, score_threshold, nms_threshold, mode, max_proposals, min_size)
    metrics = evaluate_detections(dataset, predictions, detector.classes, use_07_metric)
    output = Path(output)
    save_json(output / "detections.json", predictions)
    save_json(output / "metrics.json", metrics)
    export_voc(predictions, detector.classes, output / "voc_results")
    return metrics
