from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F
from torchvision.ops import box_iou

from boxes import centers_in_image, encode_boxes


def focal_loss(
    logits: Tensor, targets: Tensor, alpha: float = 0.25, gamma: float = 2.0
) -> Tensor:
    """逐元素计算 sigmoid Focal Loss，targets 是布尔张量。"""
    # p_t 是模型为真实标签给出的概率。用 logits 稳定地计算 -log(p_t) 和 1-p_t。
    signed_logits = torch.where(targets, logits, -logits)
    cross_entropy = F.softplus(-signed_logits)
    modulating_factor = (-signed_logits).sigmoid().pow(gamma)
    alpha_t = torch.where(targets, alpha, 1 - alpha)
    return alpha_t * modulating_factor * cross_entropy


def match_anchors(anchors: Tensor, gt_boxes: Tensor) -> Tensor:
    """返回每个 anchor 匹配的 GT 索引，-1 表示背景，-2 表示忽略。"""
    if len(gt_boxes) == 0:
        return torch.full((len(anchors),), -1, dtype=torch.long, device=anchors.device)

    iou, matches = box_iou(anchors, gt_boxes).max(dim=1)
    matches[(iou >= 0.4) & (iou < 0.5)] = -2
    matches[iou < 0.4] = -1
    return matches


def retinanet_loss(
    anchors: Sequence[Tensor],
    logits: Sequence[Tensor],
    deltas: Sequence[Tensor],
    targets: Sequence[dict[str, Tensor]],
    image_sizes: Sequence[tuple[int, int]],
) -> dict[str, Tensor]:
    anchors = torch.cat(anchors)
    logits = torch.cat(logits, dim=1)
    deltas = torch.cat(deltas, dim=1)
    classification, regression = [], []

    for image_logits, image_deltas, target, image_size in zip(
        logits, deltas, targets, image_sizes, strict=True
    ):
        matches = match_anchors(anchors, target["boxes"])
        matches[~centers_in_image(anchors, image_size)] = -2
        positive = matches >= 0
        supervised = matches != -2
        gt_indices = matches[positive]
        normalizer = positive.sum().clamp(min=1)

        # 每个正 anchor 的对应类别为 1，背景 anchor 的所有类别为 0。
        class_targets = torch.zeros_like(image_logits, dtype=torch.bool)
        class_targets[positive, target["labels"][gt_indices]] = True
        classification.append(
            focal_loss(image_logits[supervised], class_targets[supervised]).sum() / normalizer
        )

        box_targets = encode_boxes(anchors[positive], target["boxes"][gt_indices])
        regression.append(
            F.smooth_l1_loss(image_deltas[positive], box_targets, beta=0.11, reduction="sum")
            / normalizer
        )

    return {
        "classification": torch.stack(classification).mean(),
        "regression": torch.stack(regression).mean(),
    }
