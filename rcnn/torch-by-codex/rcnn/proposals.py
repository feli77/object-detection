from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from tqdm import tqdm

from .boxes import clip_boxes
from .utils import check_manifest, save_npz

if TYPE_CHECKING:
    from .data import VOCDetection


def selective_search(
    image: np.ndarray,
    mode: str = "fast",
    max_proposals: int | None = None,
    min_size: int = 10,
) -> np.ndarray:
    """OpenCV Selective Search; input RGB uint8, output half-open xyxy."""
    if mode not in ("fast", "quality"):
        raise ValueError("mode must be fast or quality")
    if not hasattr(cv2, "ximgproc") or not hasattr(cv2.ximgproc, "segmentation"):
        raise RuntimeError("Selective Search requires opencv-contrib-python-headless")
    if (max_proposals is not None and max_proposals < 1) or min_size < 1:
        raise ValueError("max_proposals and min_size must be positive")
    cv2.setRNGSeed(0)
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))
    if mode == "fast":
        ss.switchToSelectiveSearchFast()
    else:
        ss.switchToSelectiveSearchQuality()
    rects = np.asarray(ss.process(), np.float32).reshape(-1, 4)
    rects = rects[(rects[:, 2:] >= min_size).all(1)]
    rects[:, 2:] += rects[:, :2]
    boxes = clip_boxes(rects, image.shape[1], image.shape[0])
    # Keep Selective Search ranking, not the lexicographic order of np.unique.
    _, first = np.unique(boxes, axis=0, return_index=True)
    return boxes[np.sort(first)][:max_proposals]


def generate_proposals(
    dataset: VOCDetection,
    directory: str | Path,
    mode: str = "fast",
    max_proposals: int | None = None,
    min_size: int = 10,
) -> None:
    from PIL import Image

    directory = Path(directory)
    expected = {"version": 1, "dataset": dataset.identity(), "mode": mode,
                    "max_proposals": max_proposals, "min_size": min_size, "opencv": cv2.__version__}
    check_manifest(directory, expected)
    for record in tqdm(dataset, desc="Selective Search"):
        path = directory / f"{record.image_id}.npz"
        if path.exists():
            continue
        with Image.open(record.image_path) as im:
            boxes = selective_search(np.asarray(im.convert("RGB")), mode, max_proposals, min_size)
        if not len(boxes):
            raise ValueError(f"No proposals for {record.image_id}; lower --min-size")
        save_npz(path, boxes=boxes)
