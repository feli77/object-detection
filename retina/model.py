import math
from collections.abc import Sequence

from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from boxes import ANCHORS_PER_LOCATION, STRIDES, make_anchors, postprocess
from loss import retinanet_loss


class ResNet50FPN(nn.Module):
    """用 ResNet-50 的 C3、C4、C5 生成 P3 到 P7。"""

    def __init__(self, weights: ResNet50_Weights | None, channels: int) -> None:
        super().__init__()
        resnet = resnet50(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.lateral3 = nn.Conv2d(512, channels, 1)
        self.lateral4 = nn.Conv2d(1024, channels, 1)
        self.lateral5 = nn.Conv2d(2048, channels, 1)
        self.output3 = nn.Conv2d(channels, channels, 3, padding=1)
        self.output4 = nn.Conv2d(channels, channels, 3, padding=1)
        self.output5 = nn.Conv2d(channels, channels, 3, padding=1)
        self.output6 = nn.Conv2d(2048, channels, 3, stride=2, padding=1)
        self.output7 = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        for layer in (
            self.lateral3, self.lateral4, self.lateral5,
            self.output3, self.output4, self.output5, self.output6, self.output7,
        ):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        c2 = self.layer1(self.stem(images))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        # 融合特征用于继续向下传递，各层再做 3×3 卷积得到输出。
        m5 = self.lateral5(c5)
        m4 = self.lateral4(c4) + F.interpolate(m5, size=c4.shape[-2:], mode="nearest")
        m3 = self.lateral3(c3) + F.interpolate(m4, size=c3.shape[-2:], mode="nearest")
        p6 = self.output6(c5)
        p7 = self.output7(p6.relu())
        return self.output3(m3), self.output4(m4), self.output5(m5), p6, p7


class Head(nn.Module):
    """每个 anchor 预测 num_outputs 个值，同一头用于所有 FPN 层。"""

    def __init__(self, channels: int, num_outputs: int) -> None:
        super().__init__()
        self.num_outputs = num_outputs
        layers = []
        for _ in range(4):
            layers.extend((nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU()))
        self.tower = nn.Sequential(*layers)
        self.output = nn.Conv2d(channels, ANCHORS_PER_LOCATION * num_outputs, 3, padding=1)
        for layer in [*self.tower[::2], self.output]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, feature: Tensor) -> Tensor:
        output = self.output(self.tower(feature))
        # [N, A × K, H, W] → [N, H × W × A, K]，回归头的 K 为 4。
        return output.permute(0, 2, 3, 1).reshape(output.shape[0], -1, self.num_outputs)


def batch_images(images: Sequence[Tensor]) -> Tensor:
    # 右下补零到批次的最大高宽，并对齐 ResNet 的最大步长 32。
    height = max(image.shape[-2] for image in images)
    width = max(image.shape[-1] for image in images)
    height, width = (height + 31) // 32 * 32, (width + 31) // 32 * 32
    batch = images[0].new_zeros((len(images), 3, height, width))
    for image, padded in zip(images, batch):
        h, w = image.shape[-2:]
        padded[:, :h, :w] = image
    return batch


class RetinaNet(nn.Module):
    def __init__(self, num_classes: int, weights: ResNet50_Weights | None = None) -> None:
        super().__init__()
        self.backbone = ResNet50FPN(weights, channels=256)
        self.classifier = Head(256, num_classes)
        self.regressor = Head(256, 4)
        # 让初始前景概率约为 0.01，降低大量背景 anchor 的初始损失。
        nn.init.constant_(self.classifier.output.bias, -math.log(99))

    def forward(
        self,
        images: Sequence[Tensor],
        targets: Sequence[dict[str, Tensor]] | None = None,
        *,
        score_threshold: float = 0.05,
    ) -> dict[str, Tensor] | list[dict[str, Tensor]]:
        """接收缩放并归一化的 RGB 张量列表。

        给定 targets 时返回两项训练损失，否则返回每张图的检测结果。
        框使用缩放后图像的 xyxy 坐标，类别编号从 0 开始。
        """
        image_sizes = [image.shape[-2:] for image in images]
        features = self.backbone(batch_images(images))
        anchors = [make_anchors(feature, stride) for feature, stride in zip(features, STRIDES)]
        logits = [self.classifier(feature) for feature in features]
        deltas = [self.regressor(feature) for feature in features]

        if targets is not None:
            return retinanet_loss(anchors, logits, deltas, targets, image_sizes)

        return [
            postprocess(
                anchors, [level[i] for level in logits], [level[i] for level in deltas],
                size, score_threshold,
            )
            for i, size in enumerate(image_sizes)
        ]
