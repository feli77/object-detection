# Feature Pyramid Networks（FPN）

[fpn.py](fpn.py) 实现论文的特征金字塔。ResNet-50 的四个残差阶段输出 $C_2$ 到 $C_5$，相对于图像的步长分别是 4、8、16、32。FPN 从 $C_5$ 开始，用 $1\times1$ 卷积把各层通道统一为 256，再把上一层融合结果做最近邻上采样，与当前层逐元素相加。每层融合结果各过一个 $3\times3$ 卷积来减轻上采样造成的混叠，生成 $P_2$ 到 $P_5$。因此高分辨率的 $P_2$ 同时含有浅层的空间细节和深层的语义信息。[FPN 原论文](https://openaccess.thecvf.com/content_cvpr_2017/html/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.html)

[demo.py](demo.py) 将 FPN 接入 Torchvision 的 Faster R-CNN。RPN 在 $P_2$ 到 $P_6$ 上分别使用 32、64、128、256、512 像素的 anchor 尺度，$P_6$ 由 $P_5$ 隔点采样得到。对于宽 $w$、高 $h$ 的候选框，RoI head 按以下公式在 $P_2$ 到 $P_5$ 中选一层。[Torchvision 选层机制](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.MultiScaleRoIAlign.html)

$$
k = \operatorname{clip}\left(\left\lfloor 4 + \log_2\left(\frac{\sqrt{wh}}{224}\right)\right\rfloor,\ 2,\ 5\right)
$$

选层后，示例用 RoIAlign 提取 $7\times7$ 特征。原论文在这一步使用 RoI Pooling。

## 运行

在已安装 PyTorch 和 Torchvision 的环境中运行 `python demo.py`。新环境可以这样创建：

```bash
uv venv
uv pip install torch torchvision
.venv/bin/python demo.py
```

示例用随机输入和随机初始化权重，打印五层特征图的形状，以及检测输出 `boxes`、`labels`、`scores` 的形状。
