"""Import the original R-CNN MATLAB proposal files into half-open xyxy NPZ caches."""

import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from rcnn.data import VOCDetection
from rcnn.utils import check_manifest, save_npz, sha256


def import_proposals(voc_root, split, mat_file, output):
    dataset = VOCDetection(voc_root, split)
    source = loadmat(mat_file, squeeze_me=True)
    names = [str(name).removesuffix(".jpg") for name in np.asarray(source["images"]).reshape(-1)]
    boxes = np.asarray(source["boxes"], dtype=object).reshape(-1)
    if len(names) != len(boxes) or set(names) != set(dataset.ids):
        raise ValueError("Original proposals do not match this VOC split")
    check_manifest(output, {"version": 1, "origin": "rcnn-release1-selective-search",
                            "source_sha256": sha256(mat_file), "dataset": dataset.identity()})
    for name, original in zip(names, boxes):
        # Original MATLAB files use [y1,x1,y2,x2], one-based inclusive.
        xyxy = np.asarray(original, np.float32).reshape(-1, 4)[:, [1, 0, 3, 2]]
        xyxy[:, :2] -= 1
        save_npz(Path(output) / f"{name}.npz", boxes=xyxy)
    return len(names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voc-root", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--mat", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(f"Imported {import_proposals(args.voc_root, args.split, args.mat, args.output)} images")
