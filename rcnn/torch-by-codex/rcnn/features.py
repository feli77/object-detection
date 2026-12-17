from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from numpy.lib.npyio import NpzFile
from PIL import Image
from tqdm import tqdm

from .data import VOCDetection, load_proposals, training_rois
from .model import extract_regions, load_cnn, network_identity
from .utils import check_manifest, save_npz, sha256


def cache_features(
    dataset: VOCDetection,
    proposals: str | Path,
    checkpoint: str | Path,
    output: str | Path,
    device: str | torch.device,
    batch_size: int = 128,
    dtype: str = "float32",
) -> None:
    if dtype not in ("float32", "float16"):
        raise ValueError("Feature dtype must be float32 or float16")
    output, proposals = Path(output), Path(proposals)
    expected = {"version": 3, "dataset": dataset.identity(), "network": network_identity(checkpoint),
                    "classes": list(dataset.classes), "dtype": dtype, "reg_min_iou": 0.6,
                    "proposals": [sha256(proposals / f"{i}.npz") for i in dataset.ids]}
    check_manifest(output, expected)
    model, metadata = load_cnn(checkpoint, device)
    if metadata["classes"] != list(dataset.classes):
        raise ValueError("CNN classes do not match the dataset")
    for record in tqdm(dataset, desc="Cache CNN features"):
        path = output / f"{record.image_id}.npz"
        if path.exists():
            continue
        rois = training_rois(record, load_proposals(proposals, record))
        with Image.open(record.image_path) as image:
            fc7, pool5 = extract_regions(model, image.convert("RGB"), rois["boxes"],
                                         device, batch_size)
        # Only regression training rows need pool5; storing it for every proposal wastes disk.
        reg_indices = np.flatnonzero((rois["max_iou"] > 0.6) & (rois["labels"] > 0))
        save_npz(path, **rois, fc7=fc7.astype(dtype),
                 pool5=pool5[reg_indices].astype(dtype), reg_indices=reg_indices,
                 pool5_norm_sum=np.linalg.norm(pool5, axis=1).sum(dtype=np.float64),
                 pool5_count=len(pool5), pool5_norms=np.linalg.norm(pool5, axis=1))
    if metadata["architecture"] == "caffenet":
        estimate_feature_norms(output, dataset.ids)


def estimate_feature_norms(directory: str | Path, image_ids: Sequence[str]) -> None:
    """Author's 200 images x 200 regions estimator, using MT19937 with seed 3."""
    rng = np.random.RandomState(3)
    chosen = rng.choice(len(image_ids), min(len(image_ids), 200), replace=False)
    fc7_norms, pool5_norms = [], []
    for index in chosen:
        with np.load(Path(directory) / f"{image_ids[index]}.npz", allow_pickle=False) as data:
            rows = rng.choice(len(data["fc7"]), min(len(data["fc7"]), 200), replace=False)
            fc7_norms.append(np.linalg.norm(data["fc7"][rows].astype(np.float32), axis=1))
            pool5_norms.append(data["pool5_norms"][rows])
    save_npz(Path(directory) / "feature_stats.npz", seed=3, image_ids=np.asarray(image_ids)[chosen],
             fc7_mean_norm=np.concatenate(fc7_norms).mean(dtype=np.float64),
             pool5_mean_norm=np.concatenate(pool5_norms).mean(dtype=np.float64))


class FeatureCache:
    def __init__(self, directory: str | Path) -> None:
        import json

        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        self.classes = self.manifest["classes"]
        self.paths = [self.directory / f"{i}.npz" for i in self.manifest["dataset"]["ids"]]
        if not self.paths or not all(p.exists() for p in self.paths):
            raise ValueError("Incomplete feature cache; finish the features stage first")

    def __iter__(self) -> Iterator[NpzFile]:
        for path in self.paths:
            with np.load(path, allow_pickle=False) as data:
                yield data

    @property
    def fingerprint(self) -> str:
        return sha256(self.directory / "manifest.json")

    def mean_norm(self, layer: str) -> float | None:
        path = self.directory / "feature_stats.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                return float(data[f"{layer}_mean_norm"])
        return None
