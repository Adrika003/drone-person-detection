"""Measure how well one or more models find people on a dataset split.

Scores printed (all between 0 and 1, higher is better):
    precision  of the boxes the model drew, how many really were people
    recall     of the real people, how many the model found
    mAP50      overall score: a box counts as correct if it overlaps the real one by 50% or more
    mAP50-95   stricter overall score: averages over overlap thresholds from 50% to 95%

Examples (from the project folder):
    .venv\\Scripts\\python -I scripts\\evaluate.py --model models\\yolo26n.pt models\\yolo11n.pt
    .venv\\Scripts\\python -I scripts\\evaluate.py --model models\\yolo26n.pt --imgsz 1280
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = PROJECT_ROOT / "configs" / "visdrone_person.yaml"
PERSON_CLASS_ID = 0  # "person" is class 0 in COCO-pretrained models and in our dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", required=True, help="one or more model files (.pt)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dataset config (.yaml)")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640, help="image size the model sees, in pixels")
    parser.add_argument("--batch", type=int, default=8, help="images per step; lower it if the GPU runs out of memory")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for model_path in args.model:
        name = Path(model_path).stem
        model = YOLO(model_path)
        metrics = model.val(
            data=str(args.data),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            classes=[PERSON_CLASS_ID],
            project=str(PROJECT_ROOT / "runs" / "eval"),
            name=f"{name}_{args.split}_{args.imgsz}",
            exist_ok=True,
            verbose=False,
        )
        box = metrics.box
        rows.append((name, box.mp, box.mr, box.map50, box.map, metrics.speed["inference"]))

    print(f"\n=== People on '{args.split}' split, image size {args.imgsz} ===")
    print(f"{'model':<16} {'precision':>9} {'recall':>7} {'mAP50':>6} {'mAP50-95':>9} {'ms/img':>7}")
    for name, p, r, m50, m, ms in rows:
        print(f"{name:<16} {p:>9.3f} {r:>7.3f} {m50:>6.3f} {m:>9.3f} {ms:>7.1f}")
    print(f"\nPlots and details saved under: {PROJECT_ROOT / 'runs' / 'eval'}")


if __name__ == "__main__":
    main()
