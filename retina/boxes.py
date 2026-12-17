import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torchvision.ops import batched_nms, clip_boxes_to_image

STRIDES = (8, 16, 32, 64, 128)
SCALES = (1, 2 ** (1 / 3), 2 ** (2 / 3))
ASPECT_RATIOS = (0.5, 1, 2)  # h / w
ANCHORS_PER_LOCATION = len(SCALES) * len(ASPECT_RATIOS)


def make_anchors(feature: Tensor, stride: int) -> Tensor:
    """为一个 FPN 层生成 [H × W × 9, 4] 个连续 xyxy 框。"""
    height, width = feature.shape[-2:]
    half_sizes = []
    for scale in SCALES:
        for ratio in ASPECT_RATIOS:
            half_side = 4 * stride * scale / 2
            half_sizes.append((half_side / math.sqrt(ratio), half_side * math.sqrt(ratio)))
    half_sizes = torch.tensor(half_sizes, device=feature.device, dtype=torch.float32)

    x = (torch.arange(width, device=feature.device) + 0.5) * stride
    y = (torch.arange(height, device=feature.device) + 0.5) * stride
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    centers = torch.stack((xx, yy), dim=-1).unsqueeze(-2)
    # 与检测头一致，先遍历行和列，再遍历同一位置的 9 个 anchor。
    return torch.cat((centers - half_sizes, centers + half_sizes), dim=-1).reshape(-1, 4)


def centers_in_image(anchors: Tensor, image_size: tuple[int, int]) -> Tensor:
    height, width = image_size
    x, y = ((anchors[:, :2] + anchors[:, 2:]) / 2).unbind(dim=1)
    # 允许框跨过边界，去掉中心落在图像外的 anchor。
    return (x < width) & (y < height)


def encode_boxes(anchors: Tensor, boxes: Tensor) -> Tensor:
    anchor_wh = anchors[:, 2:] - anchors[:, :2]
    box_wh = boxes[:, 2:] - boxes[:, :2]
    anchor_centers = anchors[:, :2] + anchor_wh / 2
    box_centers = boxes[:, :2] + box_wh / 2
    center_delta = (box_centers - anchor_centers) / anchor_wh
    size_delta = (box_wh / anchor_wh).log()
    return torch.cat((center_delta, size_delta), dim=1)


def decode_boxes(anchors: Tensor, deltas: Tensor) -> Tensor:
    anchor_wh = anchors[:, 2:] - anchors[:, :2]
    anchor_centers = anchors[:, :2] + anchor_wh / 2
    centers = anchor_centers + deltas[:, :2] * anchor_wh
    # 截断过大的尺度增量，避免 exp 溢出。
    wh = anchor_wh * deltas[:, 2:].clamp(max=math.log(1000 / 16)).exp()
    return torch.cat((centers - wh / 2, centers + wh / 2), dim=1)


def postprocess(
    anchors: Sequence[Tensor],
    logits: Sequence[Tensor],
    deltas: Sequence[Tensor],
    image_size: tuple[int, int],
    score_threshold: float,
) -> dict[str, Tensor]:
    """解码单张图像，输出缩放后图像坐标中的预测。"""
    boxes_by_level, scores_by_level, labels_by_level = [], [], []
    for level_anchors, level_logits, level_deltas in zip(anchors, logits, deltas):
        num_classes = level_logits.shape[-1]
        valid = centers_in_image(level_anchors, image_size)
        scores = level_logits.sigmoid().masked_fill(~valid[:, None], -torch.inf).flatten()
        # 在 anchor × 类别的分数中取 top-k，再去掉低分候选。
        scores, indices = scores.topk(min(1000, scores.numel()))
        keep = scores > score_threshold
        indices, scores = indices[keep], scores[keep]
        anchor_indices = indices // num_classes
        boxes = decode_boxes(level_anchors[anchor_indices], level_deltas[anchor_indices])
        boxes_by_level.append(clip_boxes_to_image(boxes, image_size))
        scores_by_level.append(scores)
        labels_by_level.append(indices % num_classes)

    boxes = torch.cat(boxes_by_level)
    scores = torch.cat(scores_by_level)
    labels = torch.cat(labels_by_level)
    nonempty = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
    boxes, scores, labels = boxes[nonempty], scores[nonempty], labels[nonempty]
    # batched_nms 按类别分别抑制。保留 COCO 评估所用的前 100 个检测。
    keep = batched_nms(boxes, scores, labels, iou_threshold=0.5)[:100]
    return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
