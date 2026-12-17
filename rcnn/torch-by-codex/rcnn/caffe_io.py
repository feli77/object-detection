"""Convert original Caffe weights without depending on a Caffe installation."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .caffenet import CaffeNet
from .utils import save_json, save_torch, seed_everything, sha256


def convert_initialization(
    caffemodel: str | Path, prototxt: str | Path, mean_file: str | Path, output: str | Path
) -> dict[str, Any]:
    seed_everything(0)
    net = cv2.dnn.readNetFromCaffe(str(prototxt), str(caffemodel))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    net.enableFusion(False)
    mean = np.load(mean_file, allow_pickle=False).astype(np.float32)
    if mean.shape != (3, 256, 256):
        raise ValueError("Expected the original 3x256x256 ImageNet spatial mean")
    model = CaffeNet(mean_image=mean[:, 14:241, 14:241]).eval()
    with torch.no_grad():
        for prefix, names in (("features", ("conv1", "conv2", "conv3", "conv4", "conv5")),
                              ("fc", ("fc6", "fc7"))):
            for name in names:
                module = getattr(getattr(model, prefix), name)
                layer = net.getLayer(net.getLayerId(name))
                module.weight.copy_(torch.from_numpy(layer.blobs[0].reshape(module.weight.shape)))
                module.bias.copy_(torch.from_numpy(layer.blobs[1].reshape(module.bias.shape)))
    # Independent OpenCV execution checks layout, grouping, LRN, pooling and fc flattening.
    rng = np.random.default_rng(0)
    sample = rng.normal(0, 50, (1, 3, 227, 227)).astype(np.float32)
    net.setInput(sample)
    caffe_pool5, caffe_fc7 = net.forward(["pool5", "relu7"])
    with torch.inference_mode():
        torch_fc7, torch_pool5 = model.extract(torch.from_numpy(sample))
    verification = {}
    for name, expected, actual in (("pool5", caffe_pool5, torch_pool5),
                                    ("fc7", caffe_fc7, torch_fc7)):
        expected = expected.reshape(1, -1)
        actual = actual.numpy()
        error = float(np.linalg.norm(expected - actual) / max(np.linalg.norm(expected), 1e-12))
        verification[name] = {"relative_l2_error": error,
                              "max_absolute_error": float(np.abs(expected - actual).max())}
        if error > 1e-4:
            raise ValueError(f"Caffe/PyTorch {name} verification failed: {verification[name]}")
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("head.")}
    metadata = {"architecture": "caffenet", "preprocess": model.preprocess,
                "source_caffemodel": str(Path(caffemodel).resolve()),
                "source_sha256": sha256(caffemodel), "mean_sha256": sha256(mean_file),
                "prototxt_sha256": sha256(prototxt), "verification": verification}
    save_torch(output, {**metadata, "model": state})
    save_json(Path(output).with_suffix(".json"), {**metadata, "sha256": sha256(output)})
    return metadata
