import torch
from torch import Tensor
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign

from fpn import ResNet50FPN


class PyramidRoIAlign(MultiScaleRoIAlign):
    def forward(
        self,
        features: dict[str, Tensor],
        boxes: list[Tensor],
        image_shapes: list[tuple[int, int]],
    ) -> Tensor:
        # Torchvision 用图像尺寸推断特征步长。P2 的高宽乘 4 得到填充后的尺寸。
        height, width = features["p2"].shape[-2:]
        return super().forward(features, boxes, [(height * 4, width * 4)])


def build_detector(
    num_classes: int,
    *,
    backbone_weights: ResNet50_Weights | None = None,
    min_size: int = 800,
    max_size: int = 1333,
) -> FasterRCNN:
    """构造目标检测模型，num_classes 包含背景类。"""
    # P2 到 P6 各负责一种 anchor 尺度，每种尺度有三个长宽比。
    anchors = AnchorGenerator(
        sizes=((32,), (64,), (128,), (256,), (512,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    # RoI 根据框的面积在 P2 到 P5 中选一层，再提取 7×7 特征。
    roi_pool = PyramidRoIAlign(
        featmap_names=["p2", "p3", "p4", "p5"],
        output_size=7,
        sampling_ratio=2,
        canonical_scale=224,
        canonical_level=4,
    )
    return FasterRCNN(
        ResNet50FPN(weights=backbone_weights),
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
        size_divisible=64,  # 让填充后的尺寸能被 P6 的步长整除。
        rpn_anchor_generator=anchors,
        box_roi_pool=roi_pool,
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    model = build_detector(num_classes=2, min_size=128, max_size=160).eval()
    image = torch.rand(3, 129, 159)

    with torch.inference_mode():
        for level, feature in model.backbone(image.unsqueeze(0)).items():
            print(f"{level}: {tuple(feature.shape)}")
        (prediction,) = model([image])

    for name, value in prediction.items():
        print(f"{name}: {tuple(value.shape)}")
