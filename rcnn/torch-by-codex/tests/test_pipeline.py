import json

import numpy as np
import torch
from PIL import Image

from rcnn.detector import Detector
from rcnn.evaluate import evaluate_dataset
from rcnn.features import FeatureCache, cache_features
from rcnn.finetune import finetune
from rcnn.regression import train_regressors
from rcnn.svm import train_svms


def test_real_multistage_pipeline(tiny_voc, tmp_path):
    """Real AlexNet SGD -> disk features -> liblinear SVMs -> ridge -> detection -> VOC AP.

    Synthetic data only exercises plumbing; its AP is not a detection benchmark.
    """
    dataset, proposals = tiny_voc
    device = torch.device("cpu")
    checkpoint = tmp_path / "cnn.pt"
    finetune(dataset, proposals, checkpoint, device, steps=1, batch_size=4,
             workers=0, pretrained=False, seed=0, step_size=1)
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metadata["step"] == 1 and metadata["pretrained"] is False
    del metadata
    finetune(dataset, proposals, checkpoint, device, steps=2, batch_size=4,
             workers=0, pretrained=False, seed=0, step_size=1, resume=checkpoint)
    metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert metadata["step"] == 2
    assert abs(metadata["optimizer"]["param_groups"][0]["lr"] - 0.00001) < 1e-10
    del metadata
    directory = tmp_path / "features"
    cache_features(dataset, proposals, checkpoint, directory, device, batch_size=8)
    cache = FeatureCache(directory)
    svm, bbox = tmp_path / "svm.npz", tmp_path / "bbox.npz"
    train_svms(cache, svm)
    train_regressors(cache, bbox)
    detector = Detector(checkpoint, svm, bbox, device, batch_size=8)
    metrics = evaluate_dataset(detector, dataset, tmp_path / "eval", proposals)
    assert 0 <= metrics["mAP"] <= 1 and metrics["evaluated_classes"] == 20
    predictions = json.loads((tmp_path / "eval/detections.json").read_text())["000001"]
    assert predictions and all(np.isfinite(d["score"]) for d in predictions)
    assert len(list((tmp_path / "eval/voc_results").glob("*.txt"))) == 20
    with Image.open(dataset[0].image_path) as image:
        # Empty proposal lists produce no detections, never injected ground-truth boxes.
        assert detector.predict(image, boxes=np.empty((0, 4), np.float32)) == []
