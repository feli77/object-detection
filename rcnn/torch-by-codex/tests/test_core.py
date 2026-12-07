from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image

from rcnn.boxes import box_iou, decode_boxes, encode_boxes, nms
from rcnn.data import load_proposals, training_rois
from rcnn.evaluate import evaluate_detections, export_voc, voc_ap
from rcnn.finetune import BalancedBatchSampler
from rcnn.model import PREPROCESS, RCNN, WarpCrop
from rcnn.proposals import selective_search
from rcnn.regression import fit_regressor, predict_deltas
from rcnn.utils import check_manifest


def test_boxes_roundtrip_and_nms():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
    targets = np.array([[2, 3, 14, 18], [0, 0, 8, 6], [25, 24, 30, 38]], np.float32)
    np.testing.assert_allclose(decode_boxes(boxes, encode_boxes(boxes, targets)), targets, atol=1e-5)
    assert box_iou(boxes[:1], boxes[1:2])[0, 0] == pytest.approx(81 / 119)
    assert nms(boxes, [0.9, 0.8, 0.7], 0.3).tolist() == [0, 2]
    assert box_iou([], boxes).shape == (0, 3)
    assert nms([], []).size == 0
    # Half-open boxes touching at the edge have zero IoU.
    assert box_iou([[0, 0, 1, 1]], [[1, 0, 2, 1]])[0, 0] == 0


def test_voc_coordinates_and_distinct_training_labels(tiny_voc):
    dataset, proposals = tiny_voc
    record = dataset[0]
    np.testing.assert_array_equal(record.boxes[0], [24, 24, 50, 52])
    rois = training_rois(record, load_proposals(proposals, record))
    assert (rois["gt_classes"][:20] == np.arange(1, 21)).all()
    assert (rois["gt_classes"][20:] == 0).all()  # SVM: proposals are never positives
    assert (rois["labels"][20:40] > 0).all()  # fine-tune: near proposals ARE positives
    assert (rois["labels"][-2:] == 0).all()
    assert rois["overlaps"][20, 0] > 0.6


def test_balanced_sampler_reproducible():
    sampler = BalancedBatchSampler(np.arange(3), np.arange(3, 15), batch_size=128, steps=3, seed=4)
    batches = list(sampler)
    assert batches == list(sampler)
    assert all(np.sum(np.asarray(batch) < 3) == 32 for batch in batches)
    assert all(len(batch) == 128 for batch in batches)


def test_crop_context_and_alexnet_backward():
    image = Image.new("RGB", (64, 64), (255, 0, 0))
    cropper = WarpCrop()
    crop = cropper(image, [0, 0, 64, 64])
    assert crop.shape == (3, 227, 227)
    assert crop[:, 0, 0].abs().max() < 0.02  # mean-filled padding normalizes near zero
    expected = (1 - PREPROCESS["mean"][0]) / PREPROCESS["std"][0]
    assert crop[0, 113, 113].item() == pytest.approx(expected)
    torch.manual_seed(0)
    model = RCNN(pretrained=False)
    model.eval()
    fc7, pool5 = model.extract(crop[None])
    assert fc7.shape == (1, 4096) and pool5.shape == (1, 9216)
    model.train()
    loss = torch.nn.functional.cross_entropy(model(crop[None]), torch.tensor([1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert model.features[0].weight.grad.abs().sum() > 0


def test_ridge_recovers_nonzero_targets():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 8)).astype(np.float32)
    y = x @ rng.normal(size=(8, 4)) * 0.1 + [0.1, -0.1, 0.2, -0.2]
    w, mean, inverse = fit_regressor(x, y, alpha=1e-5)
    np.testing.assert_allclose(predict_deltas(x, w, mean, inverse), y, atol=1e-4)


def test_voc_ap_difficult_duplicate_and_empty(tiny_voc, tmp_path):
    dataset, _ = tiny_voc
    record = dataset[0]
    record = replace(record, boxes=np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32),
                     labels=np.array([1, 1]), difficult=np.array([False, True]))
    predictions = {record.image_id: [
        {"label": 1, "score": 0.99, "box": [20, 20, 30, 30]},  # ignored difficult
        {"label": 1, "score": 0.90, "box": [40, 40, 50, 50]},  # FP
        {"label": 1, "score": 0.80, "box": [0, 0, 10, 10]},    # TP
        {"label": 1, "score": 0.70, "box": [0, 0, 10, 10]},    # duplicate FP
    ]}
    metrics = evaluate_detections([record], predictions, ["object"])
    assert metrics["mAP"] == pytest.approx(0.5)
    assert metrics["per_class"]["object"]["num_positives"] == 1
    assert evaluate_detections([record], {record.image_id: []}, ["object"])["mAP"] == 0
    assert voc_ap([0.5, 1.0], [1.0, 0.5], False) == pytest.approx(0.75)
    export_voc(predictions, ["object"], tmp_path / "voc")
    assert (tmp_path / "voc/det_object.txt").read_text().splitlines()[2].endswith(
        "1.0000 1.0000 10.0000 10.0000")


def test_manifest_refuses_stale_network(tmp_path):
    check_manifest(tmp_path / "cache", {"network": "a"})
    check_manifest(tmp_path / "cache", {"network": "a"})
    with pytest.raises(ValueError, match="configuration changed"):
        check_manifest(tmp_path / "cache", {"network": "b"})


def test_real_selective_search():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (80, 96, 3), dtype=np.uint8)
    boxes = selective_search(image, max_proposals=12, min_size=2)
    assert 0 < len(boxes) <= 12
    assert (boxes[:, 2:] > boxes[:, :2]).all()
    assert (boxes[:, 0::2] <= 96).all() and (boxes[:, 1::2] <= 80).all()
