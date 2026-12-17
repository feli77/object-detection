import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import batched_nms, box_iou, clip_boxes_to_image, remove_small_boxes, roi_pool

from boxes import decode_boxes, encode_boxes, sample_labels


class RoIHead(nn.Module):
    box_std: Tensor

    def __init__(self, classifier: nn.Module, num_classes: int, stride: int) -> None:
        super().__init__()
        self.classifier = classifier  # ImageNet VGG-16 的 fc6、fc7，去掉最后的分类层。
        self.num_classes = num_classes  # 含背景类 0。
        self.stride = stride
        self.class_logits = nn.Linear(4096, num_classes)
        self.box_deltas = nn.Linear(4096, 4 * num_classes)
        self.register_buffer("box_std", torch.tensor([0.1, 0.1, 0.2, 0.2]))
        nn.init.normal_(self.class_logits.weight, std=0.01)
        nn.init.normal_(self.box_deltas.weight, std=0.001)
        nn.init.zeros_(self.class_logits.bias)
        nn.init.zeros_(self.box_deltas.bias)

    def forward(self, features: Tensor, proposals: Tensor) -> tuple[Tensor, Tensor]:
        # torchvision 的 RoI Pool 使用闭区间终点，转换后再投影到特征图。
        pool_boxes = proposals - proposals.new_tensor([0, 0, 1, 1])
        pooled = roi_pool(features, [pool_boxes], output_size=(7, 7), spatial_scale=1 / self.stride)
        hidden = self.classifier(pooled.flatten(1))
        logits = self.class_logits(hidden)
        deltas = self.box_deltas(hidden).reshape(len(proposals), self.num_classes, 4)
        return logits, deltas

    def sample(self, proposals: Tensor, target: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        gt_boxes = target["boxes"]
        # 拼入真值框，RPN 训练早期也有前景 RoI 可供采样。
        proposals = torch.cat((proposals, gt_boxes))
        labels = torch.zeros(len(proposals), dtype=torch.long, device=proposals.device)
        regression_targets = torch.zeros_like(proposals)
        if len(gt_boxes):
            best_iou, matched = box_iou(proposals, gt_boxes).max(dim=1)
            labels = target["labels"][matched]
            labels[best_iou < 0.5] = 0
            positive = labels > 0
            regression_targets[positive] = (
                encode_boxes(proposals[positive], gt_boxes[matched[positive]]) / self.box_std
            )
        sampled = sample_labels(labels, total=128, max_positive=32)
        return proposals[sampled], labels[sampled], regression_targets[sampled]

    def losses(
        self, logits: Tensor, deltas: Tensor, labels: Tensor, regression_targets: Tensor
    ) -> dict[str, Tensor]:
        positive = torch.where(labels > 0)[0]
        normalizer = max(len(labels), 1)
        return {
            "roi_cls": F.cross_entropy(logits, labels, reduction="sum") / normalizer,
            "roi_box": F.smooth_l1_loss(
                deltas[positive, labels[positive]], regression_targets[positive], reduction="sum"
            ) / normalizer,
        }

    def detect(
        self,
        proposals: Tensor,
        logits: Tensor,
        deltas: Tensor,
        image_size: tuple[int, int],
        score_threshold: float,
    ) -> dict[str, Tensor]:
        # 每个 proposal 有一套按类别区分的框；丢弃背景类。
        scores = logits.softmax(dim=1)[:, 1:]
        roi_indices, class_indices = torch.where(scores > score_threshold)
        labels = class_indices + 1
        boxes = decode_boxes(proposals[roi_indices], deltas[roi_indices, labels] * self.box_std)
        boxes = clip_boxes_to_image(boxes, image_size)
        scores = scores[roi_indices, class_indices]
        keep = remove_small_boxes(boxes, min_size=1)
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        keep = batched_nms(boxes, scores, labels, 0.3)[:100]
        return {"boxes": boxes[keep], "scores": scores[keep], "labels": labels[keep]}
