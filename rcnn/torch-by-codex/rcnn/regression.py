import numpy as np
from sklearn.linear_model import Ridge
from tqdm import tqdm

from .boxes import encode_boxes
from .utils import save_npz


def fit_regressor(features, targets, alpha=1000.0):
    """Original target whitening and a regularized constant feature; LSQR saves RAM."""
    x = np.asarray(features, np.float32)
    y = np.asarray(targets, np.float64)
    mu = y.mean(0)
    centered = y - mu
    eigvals, eigvecs = np.linalg.eigh(centered.T @ centered / len(y))
    root = np.sqrt(np.maximum(eigvals, 0) + 0.001)
    transform = (eigvecs / root) @ eigvecs.T
    inverse = (eigvecs * root) @ eigvecs.T
    x = np.column_stack((x, np.ones(len(x), np.float32)))
    model = Ridge(alpha=alpha, fit_intercept=False, solver="lsqr", tol=1e-6)
    model.fit(x, (centered @ transform).astype(np.float32))
    return model.coef_.T.astype(np.float32), mu.astype(np.float32), inverse.astype(np.float32)


def predict_deltas(features, weights, mean, inverse):
    return (features @ weights[:-1] + weights[-1]) @ inverse + mean


def train_regressors(cache, output, alpha=1000.0):
    if alpha <= 0:
        raise ValueError("Ridge alpha must be positive")
    features = [[] for _ in cache.classes]
    targets = [[] for _ in cache.classes]
    norm_sum, count = 0.0, 0
    for data in tqdm(cache, total=len(cache.paths), desc="Regression examples"):
        indices = data["reg_indices"]
        x = data["pool5"].astype(np.float32)
        norm_sum += float(data["pool5_norm_sum"])
        count += int(data["pool5_count"])
        labels = data["labels"][indices]
        y = encode_boxes(data["boxes"][indices], data["matched_boxes"][indices])
        for cls in range(1, len(cache.classes) + 1):
            mask = labels == cls
            if mask.any():
                features[cls - 1].append(x[mask])
                targets[cls - 1].append(y[mask])
    missing = [name for name, x in zip(cache.classes, features) if not x]
    if missing or norm_sum <= 0:
        raise ValueError(f"No regression examples/nonzero features for classes: {missing}")
    scale = 20.0 / (cache.mean_norm("pool5") or (norm_sum / count))
    weights, means, inverses = [], [], []
    for cls in tqdm(range(len(cache.classes)), desc="Fit class-specific ridge"):
        x, y = np.concatenate(features[cls]) * scale, np.concatenate(targets[cls])
        w, mu, inverse = fit_regressor(x, y, alpha)
        weights.append(w)
        means.append(mu)
        inverses.append(inverse)
    save_npz(output, weights=np.stack(weights), means=np.stack(means),
             inverses=np.stack(inverses), scale=np.float32(scale), alpha=alpha,
             classes=np.asarray(cache.classes), cache_sha256=cache.fingerprint,
             network_sha256=cache.manifest["network"]["sha256"])
