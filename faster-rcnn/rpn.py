import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import box_iou, clip_boxes_to_image, nms, remove_small_boxes

from boxes import decode_boxes, encode_boxes, grid_anchors, sample_labels


class RegionProposalNetwork(nn.Module):
    def __init__(self, channels: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(channels, 512, kernel_size=3, padding=1)
        self.objectness = nn.Conv2d(512, 9 * 2, kernel_size=1)
        self.regressor = nn.Conv2d(512, 9 * 4, kernel_size=1)
        for layer in (self.conv, self.objectness, self.regressor):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(
        self,
        features: Tensor,
        image_size: tuple[int, int],
        target_boxes: Tensor | None,
        image_scale: float,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        hidden = F.relu(self.conv(features))
        # H、W、anchor 的展平顺序必须和 grid_anchors 一致。
        logits = self.objectness(hidden).permute(0, 2, 3, 1).reshape(-1, 2)
        deltas = self.regressor(hidden).permute(0, 2, 3, 1).reshape(-1, 4)
        anchors = grid_anchors(features, self.stride)
        proposals = self.propose(anchors, logits, deltas, image_size, image_scale)
        losses = self.losses(anchors, logits, deltas, image_size, target_boxes) if self.training else {}
        return proposals, losses

    @torch.no_grad()
    def propose(
        self,
        anchors: Tensor,
        logits: Tensor,
        deltas: Tensor,
        image_size: tuple[int, int],
        image_scale: float,
    ) -> Tensor:
        # 近似联合训练：检测头使用 proposal，但不对 proposal 坐标反传。
        before_nms, after_nms = (12000, 2000) if self.training else (6000, 300)
        scores = logits.softmax(dim=1)[:, 1]
        boxes = clip_boxes_to_image(decode_boxes(anchors, deltas), image_size)
        keep = remove_small_boxes(boxes, 16 * image_scale)
        order = scores[keep].argsort(descending=True)[:before_nms]
        keep = keep[order]
        boxes, scores = boxes[keep], scores[keep]
        return boxes[nms(boxes, scores, 0.7)[:after_nms]]

    def losses(
        self,
        anchors: Tensor,
        logits: Tensor,
        deltas: Tensor,
        image_size: tuple[int, int],
        target_boxes: Tensor,
    ) -> dict[str, Tensor]:
        height, width = image_size
        # 越界 anchor 不参与损失，但仍可产生 proposal。
        inside = ((anchors[:, :2] >= 0).all(dim=1)
                  & (anchors[:, 2] <= width) & (anchors[:, 3] <= height))
        anchors, logits, deltas = anchors[inside], logits[inside], deltas[inside]
        labels = torch.zeros(len(anchors), dtype=torch.long, device=anchors.device)
        matched = torch.zeros_like(labels)
        if len(target_boxes) and len(anchors):
            iou = box_iou(anchors, target_boxes)
            best_iou, matched = iou.max(dim=1)
            labels[best_iou >= 0.3] = -1
            labels[best_iou >= 0.7] = 1
            # 每个 GT 的最佳匹配优先标为前景，保留同分的 anchor。
            labels[(iou == iou.max(dim=0).values).any(dim=1)] = 1

        sampled = sample_labels(labels, total=256, max_positive=128)
        positive = sampled[labels[sampled] == 1]
        regression_targets = encode_boxes(anchors[positive], target_boxes[matched[positive]])
        normalizer = max(len(sampled), 1)
        return {
            "rpn_cls": F.cross_entropy(logits[sampled], labels[sampled], reduction="sum") / normalizer,
            "rpn_box": F.smooth_l1_loss(
                deltas[positive], regression_targets, beta=1 / 9, reduction="sum"
            ) / normalizer,
        }
