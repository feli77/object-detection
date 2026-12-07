import numpy as np
import pytest
import torch
from PIL import Image

from rcnn.data import VOC_CLASSES, VOCDetection
from rcnn.utils import save_npz


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    torch.set_num_threads(2)


@pytest.fixture
def tiny_voc(tmp_path):
    root = tmp_path / "VOC2007"
    for folder in ("Annotations", "JPEGImages", "ImageSets/Main"):
        (root / folder).mkdir(parents=True)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    Image.fromarray(image).save(root / "JPEGImages/000001.jpg")
    objects, near_boxes = [], []
    for i, cls in enumerate(VOC_CLASSES):
        x, y = 24 + 40 * (i % 5), 24 + 45 * (i // 5)
        objects.append(f"""<object><name>{cls}</name><difficult>0</difficult>
          <bndbox><xmin>{x + 1}</xmin><ymin>{y + 1}</ymin>
          <xmax>{x + 26}</xmax><ymax>{y + 28}</ymax></bndbox></object>""")
        near_boxes.append([x - 1, y - 1, x + 27, y + 29])
    xml = "<annotation><size><width>256</width><height>256</height></size>"
    (root / "Annotations/000001.xml").write_text(xml + "".join(objects) + "</annotation>")
    for split in ("trainval", "test"):
        (root / f"ImageSets/Main/{split}.txt").write_text("000001\n")
    proposals = tmp_path / "proposals"
    save_npz(proposals / "000001.npz",
             boxes=np.asarray(near_boxes + [[0, 0, 18, 18], [225, 225, 255, 255]], np.float32))
    return VOCDetection(root), proposals
