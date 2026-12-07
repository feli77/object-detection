from collections.abc import Sequence

from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50


class FPN(nn.Module):
    """输入 C2、C3、C4、C5，按分辨率从高到低返回 P2、P3、P4、P5。"""

    def __init__(self, in_channels: Sequence[int], out_channels: int = 256) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.lateral_convs = nn.ModuleList(
            nn.Conv2d(channels, out_channels, kernel_size=1) for channels in in_channels
        )
        self.output_convs = nn.ModuleList(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels
        )

    def forward(self, features: Sequence[Tensor]) -> dict[str, Tensor]:
        outputs = []
        top_down = None
        for feature, lateral, output in zip(
            reversed(features),
            reversed(self.lateral_convs),
            reversed(self.output_convs),
            strict=True,
        ):
            merged = lateral(feature)
            if top_down is not None:
                # 用当前层的实际尺寸对齐，兼容奇数高宽。
                merged = merged + F.interpolate(
                    top_down, size=merged.shape[-2:], mode="nearest"
                )
            # 融合结果继续向下传递，3×3 卷积单独生成当前层的输出。
            top_down = merged
            outputs.append(output(merged))

        return {f"p{level}": feature for level, feature in enumerate(reversed(outputs), 2)}


class ResNet50FPN(nn.Module):
    """用 ResNet-50 生成 P2 到 P5，再为 RPN 生成 P6。"""

    def __init__(self, weights: ResNet50_Weights | None = None) -> None:
        super().__init__()
        resnet = resnet50(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.fpn = FPN((256, 512, 1024, 2048))
        self.out_channels = self.fpn.out_channels

    def forward(self, images: Tensor) -> dict[str, Tensor]:
        c2 = self.layer1(self.stem(images))  # 相对于输入图像的步长为 4。
        c3 = self.layer2(c2)  # 步长为 8。
        c4 = self.layer3(c3)  # 步长为 16。
        c5 = self.layer4(c4)  # 步长为 32。

        pyramid = self.fpn((c2, c3, c4, c5))
        pyramid["p6"] = pyramid["p5"][..., ::2, ::2]  # 隔点采样，步长为 64。
        return pyramid
