from collections.abc import Sequence
from typing import Any

import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import box_convert, generalized_box_iou


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    return box_convert(boxes, in_fmt="cxcywh", out_fmt="xyxy")


@torch.no_grad()
def hungarian_match(
    outputs: dict[str, Any], targets: Sequence[dict[str, Tensor]]
) -> list[tuple[Tensor, Tensor]]:
    """为每张图返回一对下标，分别索引预测槽位和与之匹配的真值。"""
    matches = []
    probabilities = outputs["pred_logits"].softmax(dim=-1)
    for probs, boxes, target in zip(probabilities, outputs["pred_boxes"], targets):
        labels, target_boxes = target["labels"], target["boxes"]
        class_cost = -probs[:, labels]
        l1_cost = torch.cdist(boxes, target_boxes, p=1)
        giou_cost = -generalized_box_iou(cxcywh_to_xyxy(boxes), cxcywh_to_xyxy(target_boxes))
        cost = class_cost + 5 * l1_cost + 2 * giou_cost  # [num_queries, num_targets]
        query_ids, target_ids = linear_sum_assignment(cost.cpu().numpy())
        matches.append((
            torch.as_tensor(query_ids, device=boxes.device),
            torch.as_tensor(target_ids, device=boxes.device),
        ))
    return matches


class SetCriterion(nn.Module):
    class_weights: Tensor

    def __init__(self, num_classes: int = 91) -> None:
        super().__init__()
        self.no_object = num_classes
        class_weights = torch.ones(num_classes + 1)
        class_weights[self.no_object] = 0.1
        self.register_buffer("class_weights", class_weights)

    def forward(self, outputs: dict[str, Any], targets: Sequence[dict[str, Tensor]]) -> Tensor:
        num_boxes = max(sum(len(target["labels"]) for target in targets), 1)
        loss = self.layer_loss(outputs, targets, num_boxes)
        # 共享预测头的每一层各自重新匹配，再加上同样的损失。
        for auxiliary in outputs["aux_outputs"]:
            loss = loss + self.layer_loss(auxiliary, targets, num_boxes)
        return loss

    def layer_loss(self, outputs: dict[str, Any], targets: Sequence[dict[str, Tensor]], num_boxes: int) -> Tensor:
        logits, boxes = outputs["pred_logits"], outputs["pred_boxes"]
        matches = hungarian_match(outputs, targets)
        # 未匹配的槽位只接受 no-object 分类监督。
        classes = torch.full(logits.shape[:2], self.no_object, device=logits.device)
        matched_boxes, target_boxes = [], []
        for i, ((query_ids, target_ids), target) in enumerate(zip(matches, targets)):
            classes[i, query_ids] = target["labels"][target_ids]
            matched_boxes.append(boxes[i, query_ids])
            target_boxes.append(target["boxes"][target_ids])

        classification = F.cross_entropy(logits.transpose(1, 2), classes, self.class_weights)
        matched_boxes, target_boxes = torch.cat(matched_boxes), torch.cat(target_boxes)
        l1 = F.l1_loss(matched_boxes, target_boxes, reduction="sum")
        # GIoU 返回两组框的两两矩阵，对角线对应配对后的框。
        giou = generalized_box_iou(cxcywh_to_xyxy(matched_boxes), cxcywh_to_xyxy(target_boxes))
        return classification + (5 * l1 + 2 * (1 - giou.diag()).sum()) / num_boxes
