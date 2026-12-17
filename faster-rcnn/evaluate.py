from collections.abc import Sequence

import torch
from torch import Tensor
from torchvision.ops import box_iou

from data import VOC_CLASSES


def evaluate_voc2007(
    annotations: Sequence[dict[str, Tensor]], predictions: Sequence[dict[str, Tensor]]
) -> dict[str, float]:
    """每类按置信度遍历检测结果，按 VOC 2007 规则计算 AP@0.5。"""
    average_precision = {}
    for label, name in enumerate(VOC_CLASSES[1:], start=1):
        ground_truth = []
        detections = []
        for index, (target, prediction) in enumerate(zip(annotations, predictions, strict=True)):
            mask = target["labels"] == label
            ground_truth.append((target["boxes"][mask], target["difficult"][mask]))
            mask = prediction["labels"] == label
            detections.extend(
                (score, index, box)
                for score, box in zip(prediction["scores"][mask].tolist(), prediction["boxes"][mask])
            )

        total = sum((~difficult).sum().item() for _, difficult in ground_truth)
        if not total:
            continue
        detections.sort(key=lambda detection: detection[0], reverse=True)
        matched = set()
        true_positives = []
        for _, index, box in detections:
            gt_boxes, difficult = ground_truth[index]
            if len(gt_boxes):
                best_iou, best_index = box_iou(box[None], gt_boxes)[0].max(dim=0)
                if best_iou > 0.5:
                    gt_index = best_index.item()
                    if difficult[gt_index]:
                        continue  # difficult 匹配既不是 TP 也不是 FP。
                    key = (index, gt_index)
                    true_positives.append(key not in matched)
                    matched.add(key)
                    continue
            true_positives.append(False)

        tp = torch.tensor(true_positives, dtype=torch.float32).cumsum(dim=0)
        recall = tp / total
        precision = tp / torch.arange(1, len(tp) + 1)
        # 加入 recall 不足时的 precision=0，11 个阈值取平均。
        interpolated = [max(precision[recall >= t / 10].tolist(), default=0.0) for t in range(11)]
        average_precision[name] = sum(interpolated) / 11
    return average_precision
