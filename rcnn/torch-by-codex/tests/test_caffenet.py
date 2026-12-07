import numpy as np
import pytest
import torch
from torch import nn

from rcnn.caffenet import CaffeCrop, CaffeNet, caffe_round
from rcnn.finetune import finetune
from rcnn.model import load_cnn
from rcnn.optim import CaffeSGD


def test_caffenet_layers_and_backward():
    torch.manual_seed(0)
    model = CaffeNet()
    assert model.features.conv1.weight.shape == (96, 3, 11, 11)
    assert model.features.conv2.groups == model.features.conv4.groups == model.features.conv5.groups == 2
    assert model.features.pool1.ceil_mode and model.features.norm1.k == 1
    assert isinstance(model.fc[0], nn.Linear) and isinstance(model.fc[2], nn.Dropout)
    assert isinstance(model.fc[-1], nn.Dropout) and model.head.out_features == 21
    x = torch.randn(1, 3, 227, 227)
    fc7, pool5 = model.extract(x)
    assert fc7.shape == (1, 4096) and pool5.shape == (1, 9216)
    model(x).sum().backward()
    assert model.features.conv1.weight.grad.abs().sum() > 0


def test_caffe_crop_bgr_mean_and_integer_rounding():
    assert [caffe_round(x) for x in [-1.5, -0.5, 0.5, 1.5]] == [-2, -1, 1, 2]
    mean = np.broadcast_to(np.arange(227, dtype=np.float32), (3, 227, 227)).copy()
    pixels = np.full((64, 64, 3), [10, 20, 30], np.uint8)
    crop = CaffeCrop(mean, training=True)(pixels, [0, 0, 64, 64])
    assert crop.shape == (3, 227, 227) and (crop[:, 0, 0] == 0).all()
    np.testing.assert_allclose(crop[:, 113, 113], np.array([10, 20, 30]) - 113)
    flipped = CaffeCrop(mean, training=True)(pixels, [0, 0, 64, 64], flip=True)
    # Mean stays at the destination coordinate after a mirror, rather than being mirrored.
    np.testing.assert_allclose(flipped[:, 113, 113], np.array([10, 20, 30]) - 113)


def test_caffe_sgd_retains_scaled_history_at_lr_drop():
    p = nn.Parameter(torch.tensor([1.0]))
    optimizer = CaffeSGD([{"params": [p], "lr": 0.1}])
    p.grad = torch.tensor([2.0])
    optimizer.step()
    assert p.item() == pytest.approx(0.8)
    optimizer.param_groups[0]["lr"] = 0.01
    p.grad = torch.tensor([3.0])
    optimizer.step()
    assert p.item() == pytest.approx(0.59)


def test_caffenet_finetune_checkpoint_and_resume(tiny_voc, tmp_path):
    dataset, proposals = tiny_voc
    output = tmp_path / "caffe.pt"
    config = {"device": torch.device("cpu"), "batch_size": 4, "workers": 0,
              "pretrained": False, "architecture": "caffenet", "step_size": 1}
    finetune(dataset, proposals, output, steps=1, **config)
    finetune(dataset, proposals, output, steps=2, resume=output, **config)
    model, metadata = load_cnn(output)
    assert model.architecture == "caffenet" and metadata["step"] == 2
    assert metadata["scheduler"] is None
    assert metadata["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.00001)
    assert "history" in next(iter(metadata["optimizer"]["state"].values()))
