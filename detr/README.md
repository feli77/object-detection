# DETR-R50

用 PyTorch 复现 DETR 的目标检测基线。ResNet-50 提取特征，Transformer encoder 在空间格点之间建模，decoder 的 100 个可学习查询并行读取图像特征。每个查询预测一个类别和一个框，推理时按前景置信度筛选，无需 NMS。[原论文](https://arxiv.org/abs/2005.12872) · [官方实现](https://github.com/facebookresearch/detr)

## 阅读顺序

1. [detr/model.py](detr/model.py) 将 ResNet 的 C5 特征投影到 256 维，为每个格点计算二维正弦位置编码，再用两个共享预测头输出类别与归一化框 $(c_x,c_y,w,h)$。
2. [detr/transformer.py](detr/transformer.py) 展开 6 层 encoder 和 6 层 decoder 的注意力。每层将位置编码加到注意力的 $Q$ 和 $K$。Decoder 的内容向量从零开始，可学习的 object queries 给各槽位提供位置向量。
3. [detr/loss.py](detr/loss.py) 对每张图求一次预测与真值之间的匈牙利匹配。匹配代价用负类别概率、框的 L1 距离和负 GIoU，权重分别为 1、5、2。训练用交叉熵监督所有槽位，未匹配槽位的 `no-object` 类权重为 0.1。框损失只作用在匹配的槽位上，decoder 的每层各自匹配并计算损失。
4. [detr/data.py](detr/data.py) 读取 COCO 标注并同步变换图像和框。批内图像向右、向下填充，padding mask 随特征图缩放，在注意力中屏蔽填充位置。

## 运行

```bash
uv venv
uv pip install -r requirements.txt
```

用发布的 DETR-R50 权重检测一张图。首次运行会下载权重，之后使用 PyTorch 缓存。

```bash
.venv/bin/python predict.py path/to/image.jpg --output outputs/prediction.jpg
```

训练与评估使用 [COCO 2017](https://cocodataset.org/#download)，将图像和标注解压到以下目录结构。

```text
data/coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

```bash
# 用官方权重评估 COCO val2017，输出 bbox AP。
.venv/bin/python evaluate.py --coco data/coco

# 从 ImageNet 预训练的 ResNet-50 开始训练 DETR，每轮保存权重并评估。
.venv/bin/python train.py --coco data/coco

# 评估自己训练的权重。
.venv/bin/python evaluate.py --coco data/coco --checkpoint outputs/detr-r50/checkpoint.pth
```

训练入口使用单设备，默认 300 个 epoch，第 200 个 epoch 后降低学习率。论文报告 42.0 AP 的训练配置使用 500 个 epoch，第 400 个 epoch 后降低学习率，并使用多 GPU。本项目可用 `--epochs 500 --lr-drop 400` 设置相同的训练轮数和降学习率时点。[论文的训练配置](https://arxiv.org/html/2005.12872#S4)

想先走通训练流程，可以在同样目录结构的小数据集上运行 `train.py`，指定 `--epochs 1 --batch-size 1 --short-side 320 --max-size 533`。用 `--resume outputs/detr-r50/checkpoint.pth` 续训，`--epochs` 表示训练的总轮数。
