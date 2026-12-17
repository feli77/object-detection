from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from sklearn.svm import LinearSVC
from tqdm import tqdm

from .utils import save_npz

if TYPE_CHECKING:
    from .features import FeatureCache


def train_svms(
    cache: FeatureCache,
    output: str | Path,
    c: float = 0.001,
    passes: int = 1,
    retrain_every: int = 2000,
    max_negatives: int | None = None,
    seed: int = 0,
) -> None:
    """One-vs-rest L2-regularized hinge SVM, GT positives, streaming hard negatives.

    Features are scaled with ONE global factor, never per-region unit normalized.
    """
    if c <= 0 or passes < 1 or retrain_every < 1:
        raise ValueError("Require C>0, passes>0 and retrain_every>0")
    if max_negatives is not None and max_negatives < 1:
        raise ValueError("max_negatives must be positive when specified")
    positives = [[] for _ in cache.classes]
    norm_sum, count = 0.0, 0
    for data in tqdm(cache, total=len(cache.paths), desc="SVM positives / feature norm"):
        features = data["fc7"].astype(np.float32)
        norm_sum += np.linalg.norm(features, axis=1).sum(dtype=np.float64)
        count += len(features)
        for cls in range(1, len(cache.classes) + 1):
            mask = data["gt_classes"] == cls
            if mask.any():
                positives[cls - 1].append(features[mask])
    if not count or norm_sum <= 0:
        raise ValueError("Feature cache has no nonzero features")
    missing = [name for name, p in zip(cache.classes, positives) if not p]
    if missing:
        raise ValueError(f"No GT positives for classes: {missing}; use the full trainval split")
    scale = 20.0 / (cache.mean_norm("fc7") or (norm_sum / count))
    weights, biases = [], []
    counts = []
    for cls, name in enumerate(cache.classes):
        pos = np.concatenate(positives[cls]).astype(np.float32) * scale
        negative = np.empty((0, pos.shape[1]), np.float32)
        keys = np.empty(0, np.int64)
        model = None
        added = 0

        def refit(positive: np.ndarray) -> None:
            nonlocal model, negative, keys, added
            if not len(negative):
                return
            x = np.concatenate((positive, negative))
            y = np.concatenate((np.ones(len(positive)), -np.ones(len(negative))))
            model = LinearSVC(C=c, loss="hinge", penalty="l2", dual=True,
                              intercept_scaling=10, class_weight={1: 2.0},
                              max_iter=10000, tol=1e-4, random_state=seed)
            model.fit(x, y)
            scores = model.decision_function(negative)
            keep = np.flatnonzero(scores >= -1.2)
            if max_negatives is not None and len(keep) > max_negatives:
                keep = keep[np.argsort(scores[keep])[-max_negatives:]]
            negative, keys = negative[keep], keys[keep]
            added = 0

        for epoch in range(passes):
            for image_index, data in enumerate(tqdm(cache, total=len(cache.paths),
                                                   desc=f"SVM {name} {epoch + 1}/{passes}")):
                candidates = np.flatnonzero(data["overlaps"][:, cls] < 0.3)
                candidate_keys = (np.int64(image_index) << np.int64(32)) + candidates
                fresh = ~np.isin(candidate_keys, keys)
                candidates, candidate_keys = candidates[fresh], candidate_keys[fresh]
                if not len(candidates):
                    continue
                x = data["fc7"][candidates].astype(np.float32) * scale
                if model is not None:
                    hard = model.decision_function(x) > -1.0001
                    x, candidate_keys = x[hard], candidate_keys[hard]
                negative = np.concatenate((negative, x))
                keys = np.concatenate((keys, candidate_keys))
                added += len(x)
                if model is None or added > retrain_every:
                    refit(pos)
            refit(pos)
        if model is None:
            raise ValueError(f"No negative examples for class {name}")
        weights.append(model.coef_[0].astype(np.float32))
        biases.append(float(model.intercept_[0]))
        counts.append([len(pos), len(negative)])
    save_npz(output, weights=np.stack(weights), biases=np.asarray(biases, np.float32),
             scale=np.float32(scale), classes=np.asarray(cache.classes),
             network_sha256=cache.manifest["network"]["sha256"], cache_sha256=cache.fingerprint,
             c=c, passes=passes, counts=np.asarray(counts),
             max_negatives=-1 if max_negatives is None else max_negatives)
