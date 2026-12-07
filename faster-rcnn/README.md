# Faster R-CNN

用 PyTorch 实现 [Faster R-CNN](https://arxiv.org/html/1506.01497) 的 VGG-16 版本。一张图只计算一次卷积特征。RPN 从这张特征图预测候选框，Fast R-CNN 再从同一张图中提取每个候选框的特征，预测类别和更精确的边框。torchvision 提供 VGG-16、RoI Pooling、IoU 和 NMS；两个检测分支的逻辑在这里展开。

## 阅读顺序

1. [model.py](model.py) 串起前向过程。VGG-16 保留到 `conv5_3`，输出步长为 16 的单层特征图，共享给 RPN 和检测头。
2. [rpn.py](rpn.py) 在每个格点用同一个 $3\times3$ 卷积，为 9 个 anchor 各预测一组前景 / 背景分数和 4 个框偏移。每个真值框 IoU 最高的 anchor 和 IoU ≥ 0.7 的 anchor 是前景，IoU < 0.3 的其余 anchor 是背景。训练忽略越界 anchor，采样至多 256 个，前景至多占一半。生成候选框时解码、裁剪、过滤小框，再用 0.7 IoU 的 NMS；测试保留至多 300 个框。
3. [roi_head.py](roi_head.py) 训练时将真值框与候选框合并，采样至多 128 个 RoI，其中至多 32 个前景（IoU ≥ 0.5）。RoI Pooling 将每个区域变成 $7\times7$，经 `fc6` 和 `fc7` 预测 21 类分数（含背景）与逐类框偏移。推理时按类做 0.3 IoU 的 NMS。两个分支都用交叉熵做分类，只对前景用 Smooth L1 回归边框。
4. [boxes.py](boxes.py) 展开 anchor 网格与框的编解码。两个分支使用相同的回归形式：$t_x=(x^*-x)/w$、$t_y=(y^*-y)/h$、$t_w=\log(w^*/w)$、$t_h=\log(h^*/h)$，其中 $(x,y)$ 是参考框的中心，星号表示目标框。RPN 的参考框是 anchor，检测头的参考框是 proposal。

本实现采用论文的**近似联合训练**：两组损失都更新共享特征，但检测头不通过候选框坐标更新 RPN。训练日程沿用[作者的联合训练配置](https://github.com/rbgirshick/py-faster-rcnn/tree/master/models/pascal_voc/VGG16/faster_rcnn_end2end)：SGD 70,000 次更新，前 50,000 次的基础学习率为 0.001，之后为 0.0001；每次更新累计两张图的梯度，VGG 前两个卷积块冻结。初始化和归一化用 torchvision 的 ImageNet 版本。论文中 VOC 2007 的 69.9% mAP 来自四阶段交替训练。

## 运行

在本目录下安装依赖。GPU 环境请选用与本机驱动匹配的 [PyTorch / torchvision](https://pytorch.org/get-started/locally/) 版本。

```bash
uv venv
uv pip install -r requirements.txt --torch-backend=auto
source .venv/bin/activate
```

`--voc-root` 指向含 `JPEGImages/`、`Annotations/`、`ImageSets/Main/` 的 [VOC2007](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) 目录。训练用 `trainval`，评估用 `test`，报告 VOC 2007 的 11 点插值 mAP@0.5。

```bash
VOC_ROOT=../rcnn/torch-by-codex/data/VOCdevkit/VOC2007
python main.py train --voc-root "$VOC_ROOT"
python main.py eval runs/faster-rcnn.pt --voc-root "$VOC_ROOT"
python main.py predict runs/faster-rcnn.pt "$VOC_ROOT/JPEGImages/000001.jpg"
```

训练默认加载 ImageNet 权重，首次使用会下载；输入短边缩放到 600，长边最多 1000。检查训练流程时可加 `--no-pretrained --steps 1 --short-side 256 --output runs/smoke.pt`。
