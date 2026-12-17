import math
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import FrozenBatchNorm2d, box_convert

from .transformer import Transformer


OFFICIAL_WEIGHTS = "https://dl.fbaipublicfiles.com/detr/detr-r50-e632da11.pth"


def sine_position_embedding(padding_mask: Tensor, hidden_dim: int) -> Tensor:
    # 沿两个轴分别数有效格点，再把坐标归一化到 [0, 2π]。
    valid = ~padding_mask
    y = valid.cumsum(1, dtype=torch.float32)
    x = valid.cumsum(2, dtype=torch.float32)
    y = y / (y[:, -1:, :] + 1e-6) * (2 * math.pi)
    x = x / (x[:, :, -1:] + 1e-6) * (2 * math.pi)

    axis_dim = hidden_dim // 2
    index = torch.arange(axis_dim, device=padding_mask.device, dtype=torch.float32)
    wavelengths = 10000 ** (2 * index.div(2, rounding_mode="floor") / axis_dim)
    x = x[..., None] / wavelengths
    y = y[..., None] / wavelengths
    x = torch.stack((x[..., 0::2].sin(), x[..., 1::2].cos()), dim=-1).flatten(-2)
    y = torch.stack((y[..., 0::2].sin(), y[..., 1::2].cos()), dim=-1).flatten(-2)
    return torch.cat((y, x), dim=-1).permute(0, 3, 1, 2)


class BoxHead(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Linear(hidden_dim, 4),
        ])

    def forward(self, features: Tensor) -> Tensor:
        for layer in self.layers[:-1]:
            features = layer(features).relu()
        return self.layers[-1](features).sigmoid()


class DETR(nn.Module):
    def __init__(self, num_classes: int = 91, num_queries: int = 100, *, pretrained_backbone: bool = False) -> None:
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
        resnet = resnet50(weights=weights, norm_layer=FrozenBatchNorm2d)
        # 取 ResNet 的 C5 特征，去掉平均池化和分类头。
        self.backbone = nn.Sequential(OrderedDict(list(resnet.named_children())[:-2]))
        self.backbone.conv1.requires_grad_(False)
        self.backbone.layer1.requires_grad_(False)

        self.hidden_dim = 256
        self.input_proj = nn.Conv2d(2048, self.hidden_dim, kernel_size=1)
        self.transformer = Transformer(self.hidden_dim)
        self.query_embed = nn.Embedding(num_queries, self.hidden_dim)
        # COCO 的 80 个类别沿用稀疏的 category_id，最后一列是 no-object。
        self.class_embed = nn.Linear(self.hidden_dim, num_classes + 1)
        self.bbox_embed = BoxHead(self.hidden_dim)

    def forward(self, images: Tensor, padding_mask: Tensor) -> dict[str, Any]:
        features = self.input_proj(self.backbone(images))
        # 将像素级 mask 对齐到特征图，每个格点对应一个 attention token。
        mask = F.interpolate(padding_mask[:, None].float(), size=features.shape[-2:])[:, 0].bool()
        position = sine_position_embedding(mask, self.hidden_dim).to(features.dtype)
        states = self.transformer(features, mask, self.query_embed.weight, position)
        if not self.training:
            states = states[-1:]
        logits = self.class_embed(states)
        boxes = self.bbox_embed(states)  # 相对于各自输入图像的归一化 cxcywh。
        return {
            "pred_logits": logits[-1],
            "pred_boxes": boxes[-1],
            "aux_outputs": [
                {"pred_logits": layer_logits, "pred_boxes": layer_boxes}
                for layer_logits, layer_boxes in zip(logits[:-1], boxes[:-1])
            ],
        }


def load_detector(checkpoint: str | Path) -> DETR:
    model = DETR()
    if checkpoint == "official":
        checkpoint = torch.hub.load_state_dict_from_url(
            OFFICIAL_WEIGHTS, map_location="cpu", check_hash=True, weights_only=True
        )
    else:
        checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)

    # 兼容官方 checkpoint 的模块命名，也可直接读取本项目训练的权重。
    state = {
        key.replace("backbone.0.body.", "backbone.")
        .replace("transformer.encoder.layers.", "transformer.encoder.")
        .replace("transformer.decoder.layers.", "transformer.decoder.")
        .replace("transformer.decoder.norm.", "transformer.decoder_norm."): value
        for key, value in checkpoint["model"].items()
    }
    model.load_state_dict(state)
    return model


def postprocess(outputs: dict[str, Any], image_sizes: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """将归一化框还原成原图的 xyxy 像素坐标。image_sizes 按 (高, 宽) 排列。"""
    # 概率包含 no-object，但预测类别只从前景类别中选取。
    scores, labels = outputs["pred_logits"].softmax(dim=-1)[..., :-1].max(dim=-1)
    boxes = box_convert(outputs["pred_boxes"], in_fmt="cxcywh", out_fmt="xyxy")
    height, width = image_sizes.unbind(dim=-1)
    scale = torch.stack((width, height, width, height), dim=-1)
    return scores, labels, boxes * scale[:, None, :]
