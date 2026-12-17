"""All internal boxes are zero-based, continuous, half-open [x1,y1,x2,y2]."""

import numpy as np
from numpy.typing import ArrayLike


def as_boxes(boxes: ArrayLike) -> np.ndarray:
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def box_iou(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    a, b = as_boxes(a), as_boxes(b)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.maximum(rb - lt, 0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(a[:, 2:] - a[:, :2], 0).prod(1)
    area_b = np.maximum(b[:, 2:] - b[:, :2], 0).prod(1)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-8)


def clip_boxes(boxes: ArrayLike, width: float, height: float) -> np.ndarray:
    result = as_boxes(boxes).copy()
    result[:, 0::2] = np.clip(result[:, 0::2], 0, width)
    result[:, 1::2] = np.clip(result[:, 1::2], 0, height)
    return result


def encode_boxes(src: ArrayLike, target: ArrayLike) -> np.ndarray:
    src, target = as_boxes(src), as_boxes(target)
    wh = np.maximum(src[:, 2:] - src[:, :2], 1e-8)
    gt_wh = np.maximum(target[:, 2:] - target[:, :2], 1e-8)
    center = (src[:, :2] + src[:, 2:]) / 2
    gt_center = (target[:, :2] + target[:, 2:]) / 2
    return np.concatenate(((gt_center - center) / wh, np.log(gt_wh / wh)), axis=1)


def decode_boxes(src: ArrayLike, deltas: ArrayLike) -> np.ndarray:
    src, deltas = as_boxes(src), as_boxes(deltas)
    wh = src[:, 2:] - src[:, :2]
    center = (src[:, :2] + src[:, 2:]) / 2 + deltas[:, :2] * wh
    pred_wh = np.exp(np.clip(deltas[:, 2:], -10, 10)) * wh
    return np.concatenate((center - pred_wh / 2, center + pred_wh / 2), axis=1)


def nms(boxes: ArrayLike, scores: ArrayLike, threshold: float = 0.3) -> np.ndarray:
    boxes = as_boxes(boxes)
    order = np.argsort(-np.asarray(scores), kind="stable")
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        overlap = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][overlap <= threshold]
    return np.asarray(keep, dtype=np.int64)
