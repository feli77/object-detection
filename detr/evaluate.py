import argparse
from typing import Any

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import nn
from torch.utils.data import DataLoader
from torchvision.ops import box_convert

from detr.data import CocoDetection, collate_fn
from detr.model import load_detector, postprocess


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader[Any], coco: COCO, device: str | torch.device) -> None:
    model.eval()
    detections = []
    for images, mask, targets in loader:
        outputs = model(images.to(device), mask.to(device))
        original_sizes = torch.stack([target["orig_size"] for target in targets]).to(device)
        scores, labels, boxes = postprocess(outputs, original_sizes)
        boxes = box_convert(boxes, in_fmt="xyxy", out_fmt="xywh")
        # COCO 评估接收全部预测，由评估器按置信度排序。
        for target, image_scores, image_labels, image_boxes in zip(
            targets, scores.tolist(), labels.tolist(), boxes.tolist()
        ):
            image_id = target["image_id"].item()
            detections.extend(
                {"image_id": image_id, "category_id": label, "bbox": box, "score": score}
                for score, label, box in zip(image_scores, image_labels, image_boxes)
            )

    evaluator = COCOeval(coco, coco.loadRes(detections), iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DETR-R50 on COCO 2017 val")
    parser.add_argument("--coco", required=True)
    parser.add_argument("--checkpoint", default="official")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    dataset = CocoDetection(args.coco, "val", short_side=args.short_side, max_size=args.max_size)
    loader = DataLoader(dataset, args.batch_size, num_workers=args.workers, collate_fn=collate_fn)
    model = load_detector(args.checkpoint).to(args.device)
    evaluate(model, loader, dataset.coco, args.device)


if __name__ == "__main__":
    main()
