import argparse
import json
from collections.abc import Sequence
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Original multi-stage R-CNN in PyTorch")
    commands = p.add_subparsers(dest="command", required=True)

    def dataset_options(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--voc-root", required=True, help="Extracted VOC2007/VOC2012 directory")
        cmd.add_argument("--split", default="trainval")
        cmd.add_argument("--limit", type=int, help="First N images, for debugging only")

    def compute_options(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:0")
        cmd.add_argument("--batch-size", type=int, default=128)

    def search_options(cmd: argparse.ArgumentParser) -> None:
        cmd.add_argument("--mode", choices=("fast", "quality"), default="fast")
        cmd.add_argument("--max-proposals", type=int, help="Optional proposal count limit")
        cmd.add_argument("--min-size", type=int, default=10)

    def detector_options(cmd: argparse.ArgumentParser) -> None:
        compute_options(cmd)
        cmd.add_argument("--checkpoint", required=True)
        cmd.add_argument("--svm", required=True)
        bbox = cmd.add_mutually_exclusive_group(required=True)
        bbox.add_argument("--bbox", help="Class-specific pool5 ridge regressors")
        bbox.add_argument("--no-bbox", action="store_true", help="Disable box regression (ablation)")
        cmd.add_argument("--nms-threshold", type=float, default=0.3)
        search_options(cmd)

    cmd = commands.add_parser("download-voc", help="Download/extract VOC with torchvision")
    cmd.add_argument("--root", default="data")
    cmd.add_argument("--year", choices=("2007", "2012"), default="2007")
    cmd.add_argument("--split", choices=("trainval", "test"), default="trainval")

    cmd = commands.add_parser("proposals", help="Cache Selective Search proposals")
    dataset_options(cmd)
    search_options(cmd)
    cmd.add_argument("--output", required=True)

    cmd = commands.add_parser("finetune", help="Fine-tune ImageNet CNN with K+1 softmax")
    dataset_options(cmd)
    compute_options(cmd)
    cmd.add_argument("--proposals", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--steps", type=int, default=70000)
    cmd.add_argument("--lr", type=float, default=0.001)
    cmd.add_argument("--step-size", type=int, default=20000)
    cmd.add_argument("--workers", type=int, default=4)
    cmd.add_argument("--seed", type=int, default=0)
    cmd.add_argument("--save-every", type=int, default=1000)
    cmd.add_argument("--resume", help="Resume model, SGD state and learning-rate schedule")
    cmd.add_argument("--no-pretrained", action="store_true", help="Random init, smoke tests only")
    cmd.add_argument("--architecture", choices=("torchvision-alexnet", "caffenet"),
                     default="torchvision-alexnet")
    cmd.add_argument("--initialization", help="Converted original CaffeNet ImageNet initialization")

    cmd = commands.add_parser("features", help="Cache fine-tuned fc7 and regression pool5")
    dataset_options(cmd)
    compute_options(cmd)
    cmd.add_argument("--proposals", required=True)
    cmd.add_argument("--checkpoint", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--dtype", choices=("float32", "float16"), default="float32")

    cmd = commands.add_parser("svm", help="Train per-class linear SVMs with hard-negative mining")
    cmd.add_argument("--features", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--c", type=float, default=0.001)
    cmd.add_argument("--passes", type=int, default=1)
    cmd.add_argument("--retrain-every", type=int, default=2000)
    cmd.add_argument("--max-negatives", type=int, help="Optional hard-negative cache limit")
    cmd.add_argument("--seed", type=int, default=0)

    cmd = commands.add_parser("bbox", help="Train per-class pool5 ridge regressors")
    cmd.add_argument("--features", required=True)
    cmd.add_argument("--output", required=True)
    cmd.add_argument("--alpha", type=float, default=1000)

    cmd = commands.add_parser("predict", help="Detect one image, write JSON and annotated image")
    detector_options(cmd)
    cmd.add_argument("--image", required=True)
    cmd.add_argument("--output", default="outputs/prediction.jpg")
    cmd.add_argument("--score-threshold", type=float, default=0.0, help="Raw SVM margin, not probability")

    cmd = commands.add_parser("evaluate", help="VOC AP/mAP with difficult/duplicate handling")
    dataset_options(cmd)
    detector_options(cmd)
    cmd.set_defaults(split="test")
    cmd.add_argument("--proposals", help="Optional precomputed evaluation-only proposals")
    cmd.add_argument("--output", default="outputs/evaluation")
    cmd.add_argument("--score-threshold", type=float, default=-float("inf"))
    cmd.add_argument("--metric", choices=("voc07", "integral"), default="voc07")
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    if args.command == "download-voc":
        from torchvision.datasets import VOCDetection as TorchVOC

        if args.year == "2012" and args.split == "test":
            raise ValueError("VOC2012 test annotations are not publicly available; use val")
        TorchVOC(args.root, year=args.year, image_set=args.split, download=True)
        return

    from .utils import device_for

    if hasattr(args, "voc_root"):
        from .data import VOCDetection

        dataset = VOCDetection(args.voc_root, args.split, args.limit)
    if args.command == "proposals":
        from .proposals import generate_proposals

        generate_proposals(dataset, args.output, args.mode, args.max_proposals, args.min_size)
    elif args.command == "finetune":
        from .finetune import finetune

        finetune(dataset, args.proposals, args.output, device_for(args.device),
                 steps=args.steps, batch_size=args.batch_size, lr=args.lr, step_size=args.step_size,
                 workers=args.workers, seed=args.seed, pretrained=not args.no_pretrained,
                 resume=args.resume, save_every=args.save_every, architecture=args.architecture,
                 initialization=args.initialization)
    elif args.command == "features":
        from .features import cache_features

        cache_features(dataset, args.proposals, args.checkpoint, args.output,
                       device_for(args.device), args.batch_size, args.dtype)
    elif args.command in ("svm", "bbox"):
        from .features import FeatureCache

        cache = FeatureCache(args.features)
        if args.command == "svm":
            from .svm import train_svms

            train_svms(cache, args.output, args.c, args.passes, args.retrain_every,
                       args.max_negatives, args.seed)
        else:
            from .regression import train_regressors

            train_regressors(cache, args.output, args.alpha)
    elif args.command in ("predict", "evaluate"):
        from .detector import Detector

        detector = Detector(args.checkpoint, args.svm, args.bbox, device_for(args.device),
                            args.batch_size)
        if args.command == "predict":
            from PIL import Image

            from .detector import draw_detections
            from .utils import save_json

            with Image.open(args.image) as image:
                detections = detector.predict(image, score_threshold=args.score_threshold,
                                               nms_threshold=args.nms_threshold, mode=args.mode,
                                               max_proposals=args.max_proposals,
                                               min_size=args.min_size)
                draw_detections(image, detections, args.output)
            save_json(Path(args.output).with_suffix(".json"), detections)
            print(f"Wrote {len(detections)} detections to {args.output}")
        else:
            from .evaluate import evaluate_dataset

            metrics = evaluate_dataset(detector, dataset, args.output, args.proposals,
                                       args.metric == "voc07", args.score_threshold,
                                       args.nms_threshold, args.mode, args.max_proposals,
                                       args.min_size)
            print(json.dumps(metrics, ensure_ascii=False, indent=2))
