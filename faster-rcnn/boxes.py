import torch
from torch import Tensor


# 坐标使用从 0 开始的半开区间 xyxy；宽高等于右下角减左上角。
def encode_boxes(boxes: Tensor, targets: Tensor) -> Tensor:
    size = boxes[..., 2:] - boxes[..., :2]
    center = boxes[..., :2] + 0.5 * size
    target_size = targets[..., 2:] - targets[..., :2]
    target_center = targets[..., :2] + 0.5 * target_size
    return torch.cat(((target_center - center) / size, (target_size / size).log()), dim=-1)


def decode_boxes(boxes: Tensor, deltas: Tensor) -> Tensor:
    size = boxes[..., 2:] - boxes[..., :2]
    center = boxes[..., :2] + 0.5 * size
    center = center + deltas[..., :2] * size
    half_size = 0.5 * size * deltas[..., 2:].exp()
    return torch.cat((center - half_size, center + half_size), dim=-1)


def grid_anchors(features: Tensor, stride: int) -> Tensor:
    height, width = features.shape[-2:]
    scales = features.new_tensor([128, 256, 512])
    ratios = features.new_tensor([0.5, 1, 2]).sqrt()  # sqrt(width / height)
    widths = (scales[:, None] * ratios).flatten()
    heights = (scales[:, None] / ratios).flatten()
    half_sizes = 0.5 * torch.stack((widths, heights), dim=1)
    base = torch.cat((-half_sizes, half_sizes), dim=1)

    y, x = torch.meshgrid(
        torch.arange(height, device=features.device, dtype=features.dtype),
        torch.arange(width, device=features.device, dtype=features.dtype),
        indexing="ij",
    )
    centers = (torch.stack((x, y, x, y), dim=-1).reshape(-1, 4) + 0.5) * stride
    # 每个格点依次摆 9 个 anchor，再移动到下一个格点。
    return (centers[:, None] + base[None]).reshape(-1, 4)


def sample_labels(labels: Tensor, total: int, max_positive: int) -> Tensor:
    """从标签 > 0 的前景与标签 = 0 的背景中采样，跳过 -1。"""
    positive = torch.where(labels > 0)[0]
    negative = torch.where(labels == 0)[0]
    positive = positive[torch.randperm(len(positive), device=labels.device)[:max_positive]]
    negative = negative[torch.randperm(len(negative), device=labels.device)[:total - len(positive)]]
    return torch.cat((positive, negative))
