import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

from detr.data import pad_images, preprocess_image
from detr.model import load_detector, postprocess


# Torchvision 的 COCO 类别表也保留了原始 category_id，可直接按下标查询。
COCO_NAMES = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Run DETR-R50 on one image")
    parser.add_argument("image")
    parser.add_argument("--checkpoint", default="official")
    parser.add_argument("--output", type=Path, default=Path("outputs/prediction.jpg"))
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--short-side", type=int, default=800)
    parser.add_argument("--max-size", type=int, default=1333)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model = load_detector(args.checkpoint).to(args.device).eval()
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    images, mask = pad_images([preprocess_image(image, args.short_side, args.max_size)])
    outputs = model(images.to(args.device), mask.to(args.device))
    scores, labels, boxes = postprocess(
        outputs, torch.tensor([[image.height, image.width]], device=args.device)
    )

    draw = ImageDraw.Draw(image)
    for score, label, box in zip(scores[0].tolist(), labels[0].tolist(), boxes[0].tolist()):
        name = COCO_NAMES[label]
        if score >= args.threshold and name not in ("N/A", "__background__"):
            draw.rectangle(box, outline="lime", width=3)
            text_origin = (max(0, box[0] + 3), max(0, box[1] + 3))
            draw.text(text_origin, f"{name} {score:.2f}", fill="lime", stroke_width=2, stroke_fill="black")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
