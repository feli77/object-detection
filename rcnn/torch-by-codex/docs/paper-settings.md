# VOC 2007 R-CNN 设置

采用作者发布的 VOC 2007 实验：`trainval` 的 5011 张图像用于 CNN 微调、SVM 和边框回归训练，`test` 的 4952 张用于 VOC 2007 11 点 AP 评估。训练保留全部真实框，包括 `difficult`；评估忽略匹配 `difficult` 的检测。依据为 [论文](https://arxiv.org/abs/1311.2524)、[作者实验代码](https://github.com/rbgirshick/rcnn/blob/master/experiments/rcnn_exp_train_and_test.m) 和 [区域标注代码](https://github.com/rbgirshick/rcnn/blob/master/imdb/roidb_from_voc.m)。

## 数据、初始化和候选框

VOC 原始归档是 `VOCtrainval_06-Nov-2007.tar` 与 `VOCtest_06-Nov-2007.tar`，MD5 分别为 `c52e279531787c972589f7e41ab4ae64`、`b6e924de25625d8de591ea690078ad9f`。不使用 VOC 2012、VOC 2007+2012 或重新划分的数据。

初始化使用作者模型包中的 `caffe_nets/ilsvrc_2012_train_iter_310k`。这是 ILSVRC 2012 分类训练 310k 步的网络；加载 conv1 至 fc7，重新初始化 21 类检测头。作者的 [模型说明](https://github.com/rbgirshick/rcnn/blob/master/data/README.md) 明确将其作为 VOC 微调起点。

原始资源：

- [作者模型包](https://dl.dropboxusercontent.com/s/og7ghmiken2olzh/r-cnn-release1-data.tgz)，MD5 `758aff9fa51d830be3281f91a8b03126`。
- [作者 Selective Search 包](https://dl.dropboxusercontent.com/s/uf2i1y2oee7c6n1/r-cnn-release1-selective-search.tgz)，MD5 `6cf6df219c1e514f64482f11d00bd0b4`。使用其中 `voc_2007_trainval.mat` 与 `voc_2007_test.mat`，按图像 ID 对应。原始框顺序为 `[y1,x1,y2,x2]`、1 起点闭区间，载入时转换成项目的坐标表示。
- [Caffe v0.999 ImageNet 辅助包](https://www.dropbox.com/s/g5myor4y2scdv95/caffe_ilsvrc12.tar.gz)，提供 `imagenet_mean.binaryproto`；来源是当时的 [官方辅助数据脚本](https://github.com/BVLC/caffe/blob/v0.999/data/ilsvrc12/get_ilsvrc_aux.sh)。

同版官方仓库直接提供 [ilsvrc_2012_mean.mat](https://raw.githubusercontent.com/BVLC/caffe/v0.999/matlab/caffe/ilsvrc_2012_mean.mat)。其中 `image_mean` 为 H×W×BGR；官方 [MATLAB demo](https://github.com/BVLC/caffe/blob/v0.999/matlab/caffe/matcaffe_demo.m) 在与 H×W×BGR 图像相减后才转置空间轴送入 Caffe。用 SciPy 读该文件时不应再交换 H、W；读取 binaryproto 则按 NCHW 解释。

VOC 2007 候选框来自作者采用的 IJCV Selective Search 预计算结果，使用 fast mode，约 2000 框/图，保留发布的全部框。OpenCV 重新生成的候选框不保证相同。[作者数据说明](https://github.com/rbgirshick/rcnn/blob/master/data/README.md)

## 网络与输入

按 [VOC 2007 网络定义](https://github.com/rbgirshick/rcnn/blob/master/finetuning/voc_2007_prototxt/pascal_finetune_train.prototxt) 实现 CaffeNet：

```text
输入 3×227×227
conv1: 3→96, 11×11, stride 4, padding 0 → ReLU → pool → LRN
conv2: 96→256, 5×5, padding 2, groups 2 → ReLU → pool → LRN
conv3: 256→384, 3×3, padding 1 → ReLU
conv4: 384→384, 3×3, padding 1, groups 2 → ReLU
conv5: 384→256, 3×3, padding 1, groups 2 → ReLU → pool
flatten: 256×6×6 = 9216
fc6: 9216→4096 → ReLU → dropout 0.5
fc7: 4096→4096 → ReLU → dropout 0.5
检测头: 4096→21
```

所有 pool 为 max pooling，kernel 3、stride 2、`ceil_mode=True`。Caffe v0.999 用 `ceil((size-kernel)/stride)+1` 计算输出尺寸。LRN 跨通道，size 5、alpha 0.0001、beta 0.75，常数项为 1；对应 PyTorch `LocalResponseNorm(5, alpha=1e-4, beta=.75, k=1)`。常数项 1 是 v0.999 CPU/GPU 实现中的显式值。[pool 实现](https://github.com/BVLC/caffe/blob/v0.999/src/caffe/layers/pooling_layer.cpp)、[LRN 实现](https://github.com/BVLC/caffe/blob/v0.999/src/caffe/layers/lrn_layer.cpp)

输入使用 BGR 顺序、0–255 像素，减空间均值图，不除以 255、不做通道标准差归一化。均值图从 ImageNet 256×256 均值的中心取 227×227，即 Python 空间索引 `[14:241,14:241]`。

裁剪采用 warp，输出 227×227，上下文为输出尺度每侧 16 像素。按原始闭区间框的宽高 `x2-x1+1`、`y2-y1+1` 扩展，比例为 `227/195`；扩展边界、缩放后尺寸和 padding 使用 C++ `round` 的半数远离零规则。裁剪出图像内部分后用 OpenCV 双线性插值缩放，越界区域在减均值空间置 0。训练随机水平翻转先作用于像素，再按最终位置减空间均值，不能翻转已经减完空间均值的整张张量。[WindowDataLayer 实现](https://github.com/BVLC/caffe/blob/v0.999/src/caffe/layers/window_data_layer.cpp)

## 微调

检测头权重从均值 0、标准差 0.01 的 Gaussian 初始化，bias 为 0；其余层使用作者 ImageNet 权重。每批 128 个区域，32 个前景、96 个背景，在全体区域池有放回采样并随机水平翻转。与真实框最大 IoU ≥ 0.5 为前景，IoU < 0.5 为背景。候选框和真实框均进入训练池。作者生成的 window file 将 IoU 写成三位小数，再由 Caffe 按阈值分类。

训练 70,000 步，SGD momentum 0.9、权重衰减 0.0005。已有层 weight/bias 的学习率倍数为 1/2，新检测头为 10/20；bias 权重衰减为 0。基础学习率 0.001，每 20,000 步乘 0.1。[训练定义](https://github.com/rbgirshick/rcnn/blob/master/finetuning/voc_2007_prototxt/pascal_finetune_train.prototxt)、[solver](https://github.com/rbgirshick/rcnn/blob/master/finetuning/voc_2007_prototxt/pascal_finetune_solver.prototxt)

有两处版本细节需要明确：

- solver 文件的 `max_iter` 为 100,000，但作者发布的模型和实验说明实际使用 70,000 步，本次采用 70,000。
- Caffe v0.999 的更新编号从 1 开始，基础学习率为 $\eta_t=0.001\times0.1^{\lfloor t/20000\rfloor}$，所以第 20,000 次更新即开始使用 0.0001。其 momentum 保存的是已乘学习率的更新：$v_t=0.9v_{t-1}+\eta_t(g_t+\lambda w_t)$、$w_t=w_{t-1}-v_t$。PyTorch 普通 SGD 加 StepLR 在学习率变化处的 momentum 缩放和边界不同，应采用 Caffe 的更新形式。[v0.999 solver 实现](https://github.com/BVLC/caffe/blob/v0.999/src/caffe/solver.cpp)

作者微调 solver 未指定随机种子，Caffe 默认使用时钟派生种子。本次应固定并记录种子；该值属于复现运行配置。作者用于后续特征范数统计的 MATLAB 随机种子为 3，不是已知的 CNN 微调种子。

## 固定 CNN 后的阶段

SVM 使用 fc7 特征，每类真实框为正样本，与该类所有真实框 IoU < 0.3 的区域为负样本。L2 正则化 hinge loss、`C=0.001`、正样本损失权重 2、bias feature 10。困难负样本阈值为 -1.0001，淘汰分数低于 -1.2 的容易样本，新增负样本超过 2000 时重新拟合，扫描训练集一遍。

边框回归使用 pool5 特征、IoU > 0.6 的区域，逐类 ridge 正则系数 1000，目标平移与宽高对数比例经过白化。特征使用全局因子缩放到平均 L2 范数 20；作者以种子 3 随机选最多 200 张图、每图最多 200 个区域估计平均范数。推理先回归，再逐类执行 IoU 阈值 0.3 的 NMS。[SVM](https://github.com/rbgirshick/rcnn/blob/master/rcnn_train.m)、[回归](https://github.com/rbgirshick/rcnn/blob/master/bbox_regression/rcnn_train_bbox_regressor.m)、[范数统计](https://github.com/rbgirshick/rcnn/blob/master/rcnn_feature_stats.m)
