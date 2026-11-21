"""Fine-tune a pretrained YOLO model to find people in drone images.

"Fine-tuning" means we start from a model that already knows what people look like
(trained on COCO, a large public dataset) and teach it what they look like from a drone.
This needs far less data and time than training from zero.

Examples (from the project folder):
    Trial run, 1 epoch, to measure time and memory:
        .venv\\Scripts\\python -I scripts\\train.py --epochs 1 --name trial_960
    Full run:
        .venv\\Scripts\\python -I scripts\\train.py --epochs 50 --name yolo26n_960
    Keep training our v2 model, with some photos shown in black-and-white:
        .venv\\Scripts\\python -I scripts\\train.py --model models\\yolo26n_person_v2.pt --data configs\\mixed_person.yaml --epochs 50 --gray 0.25 --name yolo26n_v3_960
    Continue a run that stopped (power cut, closed laptop, etc.):
        .venv\\Scripts\\python -I scripts\\train.py --resume runs\\train\\yolo26n_960\\weights\\last.pt

Words used below:
    epoch       one full pass over all training images
    batch       how many images the GPU processes at once
    image size  images are resized to this many pixels on their longest side before the model sees them
    workers     helper processes that load and prepare images while the GPU trains
    patience    stop early if the score hasn't improved for this many epochs

Why these defaults (measured on an RTX 3050 Laptop GPU, 4 GB, with 16 GB RAM):
    - Batch 3 at 960 px. Batch 4 fit at first (about 3.3 GB), but during the full run GPU memory crept up to
      3.7 of the 4 GB. When the GPU runs short, Windows lends it normal RAM. When RAM also ran low,
      Windows moved that memory to disk and training froze after 13 epochs. Batch 3 leaves more headroom.
      1280 px with batch 4, or 960 px with batch 8, needs over 5 GB. Automatic batch sizing (batch -1)
      crashed at 1280 px.
    - 1 worker: on Windows each worker loads its own copy of PyTorch's GPU libraries (about 1.5 GB each),
      and scoring after each epoch uses twice as many workers. 4 workers ran the laptop out of memory.
      1 worker was as fast as 2 (6.4 vs 6.1 batches/s), because the GPU is the bottleneck, not image loading.
"""

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))  # so the helper processes can also find human_detect

from human_detect.augment import add_gray_to_training  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "yolo26n.pt"), help="starting weights")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "configs" / "visdrone_person.yaml"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=3, help="lower it if you see 'out of memory' or training freezes")
    parser.add_argument("--workers", type=int, default=1, help="raise it only if you have plenty of free RAM")
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--name", default="yolo26n_960", help="folder name under runs/train/")
    parser.add_argument("--resume", default=None, help="path to last.pt of a run to continue")
    parser.add_argument(
        "--gray",
        type=float,
        default=0.0,
        help="share of training photos shown in black-and-white, e.g. 0.25 (pass it again when resuming)",
    )
    args = parser.parse_args()

    if args.gray > 0:
        add_gray_to_training(args.gray)
        print(f"Black-and-white practice: about {args.gray:.0%} of training photos are shown in grey.")

    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Training on the CPU would take days, so stopping here. Run scripts/check_env.py.")

    if args.resume:
        model = YOLO(args.resume)
        # Batch and workers can be changed when resuming, e.g. to use less memory.
        model.train(resume=True, batch=args.batch, workers=args.workers)
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data,
            imgsz=args.imgsz,
            epochs=args.epochs,
            batch=args.batch,
            workers=args.workers,
            patience=args.patience,
            device=0,
            project=str(PROJECT_ROOT / "runs" / "train"),
            name=args.name,
            seed=0,  # same random choices each time, so runs can be compared fairly
            plots=True,
        )

    save_dir = Path(model.trainer.save_dir)
    print(f"\nTraining finished. Results folder: {save_dir}")
    print(f"Best model: {save_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
