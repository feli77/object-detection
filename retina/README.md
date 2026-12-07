# RetinaNet

用 PyTorch 实现《Focal Loss for Dense Object Detection》中的 RetinaNet。主干采用 torchvision 的 ResNet-50，FPN、检测头、anchor 匹配和 Focal Loss 都可以直接在本项目里阅读。[原论文](https://arxiv.org/html/1708.02002#S4)

## 阅读顺序

1. [model.py](model.py) 中的 `RetinaNet.forward` 串起整个数据流。P3 到 P5 由 FPN 融合 ResNet 特征生成，P6 直接卷积 C5，P7 由 P6 生成。分类和回归各用一套卷积头，每套头在五层上共享权重。
2. [boxes.py](boxes.py) 为每个特征图位置生成 9 个 anchor，展平顺序与检测头一致。框回归使用中心偏移和宽高的对数比例。推理时逐层取分数最高的候选，解码后按类别做 NMS。
3. [loss.py](loss.py) 根据最大 IoU 分配 anchor。至少 0.5 为前景，低于 0.4 为背景，中间区间忽略。分类用 sigmoid Focal Loss，回归对正 anchor 用 Smooth L1，两项都先按每图正 anchor 数归一化，再取批次均值。
4. [data.py](data.py) 缩放图像和边界框，将 COCO 的类别 ID 映射为从 0 开始的连续编号。[main.py](main.py) 将预测还原到原图坐标，评估时将类别编号转回 COCO 的类别 ID。

## 运行

```bash
uv venv
uv pip install -r requirements.txt --torch-backend=auto
source .venv/bin/activate
```

将 COCO 2017 解压到 `data/coco/`，其中包含 `train2017/`、`val2017/` 和 `annotations/`。训练和评估也可分别用 `--images`、`--annotations` 指定路径。[COCO 下载](https://cocodataset.org/#download)

```bash
python main.py train
python main.py eval runs/retinanet.pt
python main.py predict runs/retinanet.pt data/coco/val2017/000000000139.jpg
```

训练默认加载 ImageNet 预训练主干，每轮将检测权重写到 `runs/retinanet.pt`。评估输出 COCO bbox AP 和 AR，推理图保存到 `runs/prediction.png`。可以用 `--batch-size 1` 降低显存占用，或用 `--no-pretrained` 进行随机初始化。

默认训练设置为单设备、短边 600、长边最多 1333、12 个 epoch，学习率按 batch size 线性缩放，在第 8 和 11 轮结束后衰减。论文使用 COCO trainval35k 和全局 batch size 16，按 90k iterations 调度。这里的 Smooth L1 取作者 Detectron 配置的 $\beta=0.11$。[论文训练设置](https://arxiv.org/html/1708.02002#S4.SS1.SSSS4) · [Detectron 配置](https://github.com/facebookresearch/Detectron/blob/main/detectron/core/config.py#L468-L479)
