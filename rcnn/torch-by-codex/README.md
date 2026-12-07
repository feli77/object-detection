# R-CNN · PyTorch

实现原始 R-CNN 的独立区域计算和分阶段训练：

```text
Selective Search → 每个候选框独立裁剪、拉伸 → CaffeNet → 分类别线性 SVM → 边框回归 → 分类别 NMS
```

检测任务先用包含背景类的 softmax 微调 CNN，再固定 CNN 提取特征，分别训练 SVM 和边框回归器。推理使用 SVM 分数。每个区域独立经过卷积网络。

## 安装

```bash
uv venv .venv
source .venv/bin/activate
# GPU 环境：按 https://pytorch.org/get-started/locally/ 选择适合驱动的 torch/torchvision。
# CPU 环境：
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install -e '.[test]'
python -m rcnn --help
```

OpenCV 必须带 `contrib` 模块；依赖中使用 `opencv-contrib-python-headless`，不要在同一环境另装其他 OpenCV 发行包。

已验证环境为 Python 3.13.15、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128，完整依赖版本保存在 `requirements.lock`。

## 数据与训练

论文对齐流程使用 VOC 2007 的 5011 张 `trainval` 图像训练、4952 张 `test` 图像评估，并加载作者的 ImageNet 初始权重、空间均值图和预计算候选框。下载并核对发布校验和：

```bash
python scripts/download_voc2007.py
python scripts/fetch_original_assets.py models
python scripts/fetch_original_assets.py proposals
python scripts/fetch_original_assets.py mean
```

`--voc-root` 指向包含 `JPEGImages/`、`Annotations/`、`ImageSets/Main/` 的 `VOC2007` 目录。已有数据可以直接使用。

完整流程：

```bash
VOC_ROOT=data/VOCdevkit/VOC2007 bash scripts/train_voc2007.sh
```

默认输出到 `work/voc2007-paper/`。脚本先转换原始 Caffe 权重，并用 OpenCV 独立执行原网络，对比 pool5/fc7 输出；通过后导入原版候选框，再依次执行 CNN 微调、特征缓存、SVM、边框回归和测试集评估。

脚本支持 `VOC_ROOT`、`ASSETS`、`RUN_DIR`、`DEVICE`、`BATCH_SIZE` 环境变量。本机已验证 batch 128 可在 GPU 上执行完整参数更新。只运行微调：

```bash
python -m rcnn finetune --voc-root data/VOCdevkit/VOC2007 \
  --proposals work/voc2007-paper/proposals_trainval \
  --architecture caffenet --initialization data/rcnn/initialization.pt \
  --output work/voc2007-paper/cnn.pt --device cuda --seed 0
```

微调默认 70,000 步，batch size 128，其中 32 个前景、96 个背景，SGD momentum 0.9、权重衰减 0.0005，基础学习率 0.001，每 20,000 步乘 0.1。新分类头的学习率是基础值的 10 倍；bias 学习率再乘 2，且不做权重衰减。候选框与任一真实框 IoU ≥ 0.5 时作为前景，否则作为背景。训练使用真实框和候选框，并随机水平翻转。

SVM 使用 fc7 的 4096 维特征，每类仅以该类真实框为正样本，以和该类所有真实框 IoU < 0.3 的区域为负样本。训练使用 L2 正则化 hinge loss、`C=0.001`、正样本损失权重 2、bias feature 10，默认扫描一次训练集进行困难负样本挖掘。特征缩放到平均 L2 范数为 20；按作者过程以种子 3 抽取最多 200 张图、每图最多 200 个区域估计范数。

边框回归使用 pool5 的 9216 维特征，每类拟合 4 个线性 ridge 回归输出，训练区域要求 IoU > 0.6，正则系数 1000。目标为中心平移和宽高对数比例，训练前做目标白化，预测时还原。

训练按作者代码使用包括 `difficult` 在内的真实框；评估时忽略匹配 `difficult` 的检测。

中断后恢复微调：

```bash
python -m rcnn finetune --voc-root data/VOCdevkit/VOC2007 \
  --proposals work/voc2007-paper/proposals_trainval \
  --resume work/voc2007-paper/cnn.pt --output work/voc2007-paper/cnn.pt
```

恢复网络、优化器和学习率进度，重新初始化区域采样随机流。`--steps` 表示累计目标步数。候选框和特征缓存按图保存，可以续跑；数据、候选框或 CNN 改变时，特征缓存需要使用新目录。SVM 和回归器记录对应 CNN 的哈希，推理会检查其一致性。

`train.jsonl` 每 20 步记录 loss 和学习率，checkpoint 默认每 1000 步保存。默认缓存 float32 特征，约 2000 区域/图时，仅 fc7 每图约 33 MB，VOC 2007 trainval 约 165 GB。`features --dtype float16` 可以减半这部分存储；pool5 仅保存回归训练需要的区域。SVM 默认不限制困难负样本数量，内存有限时可设置 `--max-negatives`。

## 推理与评估

```bash
python -m rcnn predict --image path/to/image.jpg \
  --checkpoint work/voc2007-paper/cnn.pt --svm work/voc2007-paper/svm.npz \
  --bbox work/voc2007-paper/bbox.npz \
  --output outputs/prediction.jpg

python -m rcnn evaluate --voc-root data/VOCdevkit/VOC2007 --split test \
  --proposals work/voc2007-paper/proposals_test --checkpoint work/voc2007-paper/cnn.pt \
  --svm work/voc2007-paper/svm.npz --bbox work/voc2007-paper/bbox.npz --output outputs/evaluation
```

单图推理输出标注图片和同名 JSON。JSON 中的 `score` 是 SVM 原始分数，`box` 是从 0 开始的半开区间 `[x1,y1,x2,y2]`。默认分数阈值为 0，NMS 阈值为 0.3；先回归，再执行 NMS。`--no-bbox` 替代 `--bbox` 可评估不使用回归的结果。

评估默认保留所有分数，使用 IoU > 0.5 的 VOC 2007 11 点 AP，输出 `metrics.json`、`detections.json` 和逐类 VOC 格式结果文件。VOC 格式结果已转换为从 1 开始的闭区间坐标。VOC 2010/2012 的验证集使用 `--split val --metric integral`。没有普通真实框的类别以 `null` 记录 AP，并从平均值中排除。评估候选框中不添加真实框。

## 实现范围与验证

CaffeNet 按作者定义实现：卷积通道为 96/256/384/384/256，conv2/4/5 使用分组卷积，pool1/2 后接 LRN，fc6/7 后使用 dropout。输入是减去空间均值的 227×227 BGR 像素；训练裁剪与 Caffe WindowDataLayer 对齐。优化器保留 Caffe v0.999 的 momentum 和学习率更新方式。完整配置与来源见 [论文设置](docs/paper-settings.md)。

`--architecture torchvision-alexnet` 仍可运行 torchvision AlexNet 版本。

```bash
pytest -q
```

测试覆盖坐标变换、NMS、训练标注、平衡采样、真实 Selective Search、AlexNet 和 CaffeNet 的前向与反向、空间均值裁剪、CaffeSGD、ridge 回归、VOC 评估、完整分阶段流程和断点恢复。另已验证 RTX 5060 上 batch 128 的完整参数更新。

依据：[R-CNN 论文](https://arxiv.org/abs/1311.2524)、[作者代码](https://github.com/rbgirshick/rcnn)。
