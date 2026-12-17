from torch import Tensor, nn
from torchvision.models import VGG16_Weights, vgg16

from roi_head import RoIHead
from rpn import RegionProposalNetwork


class FasterRCNN(nn.Module):
    def __init__(self, num_classes: int = 21, pretrained: bool = False) -> None:
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None, init_weights=False)
        self.backbone = vgg.features[:-1]  # 保留到 conv5_3 + ReLU，不做第五次池化。
        for layer in self.backbone:
            if isinstance(layer, nn.MaxPool2d):
                layer.ceil_mode = True  # 与原 Caffe VGG 对齐。
        self.backbone[:10].requires_grad_(False)  # 冻结前两个卷积块。
        stride = 16
        self.rpn = RegionProposalNetwork(channels=512, stride=stride)
        self.roi_head = RoIHead(vgg.classifier[:-1], num_classes, stride)

    def forward(
        self,
        image: Tensor,
        target: dict[str, Tensor] | None = None,
        *,
        image_scale: float = 1.0,
        score_threshold: float = 0.05,
    ) -> dict[str, Tensor]:
        """输入单张 [3, H, W] 图像；训练返回四项损失，推理返回检测结果。"""
        if self.training and target is None:
            raise ValueError("Training requires a target with boxes and labels.")

        image_size = image.shape[-2:]
        features = self.backbone(image.unsqueeze(0))
        target_boxes = target["boxes"] if self.training else None
        proposals, rpn_losses = self.rpn(features, image_size, target_boxes, image_scale)

        if self.training:
            proposals, labels, regression_targets = self.roi_head.sample(proposals, target)
            logits, deltas = self.roi_head(features, proposals)
            roi_losses = self.roi_head.losses(logits, deltas, labels, regression_targets)
            return {**rpn_losses, **roi_losses}

        logits, deltas = self.roi_head(features, proposals)
        return self.roi_head.detect(proposals, logits, deltas, image_size, score_threshold)
