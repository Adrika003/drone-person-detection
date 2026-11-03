"""Break down how reliable the model is, beyond the single mAP number.

Reports, on a dataset split:
  1. Recall by person size: how many people of each size (height in pixels) the model finds.
  2. Image-level results: does the model correctly say "people present" / "no people"?
  3. Precision: of the boxes it draws, how many are real (labelled) people.

A detection counts as finding a person when its box overlaps the labelled box by at least
--iou (0.5 = the same rule mAP50 uses). Only detections above --conf are used, like in real use.

Example (from the project folder):
    .venv\\Scripts\\python -I scripts\\analyze_detections.py --split test --imgsz 1280
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "visdrone_person"
SIZE_BINS = [(0, 16, "tiny (under 16 px)"), (16, 32, "small (16-32 px)"), (32, 64, "medium (32-64 px)"), (64, 10_000, "large (64+ px)")]


def load_labels(label_path: Path, w: int, h: int) -> np.ndarray:
    """YOLO label file -> array of [x1, y1, x2, y2] in pixels."""
    rows = [list(map(float, line.split()[1:])) for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return np.zeros((0, 4))
    xc, yc, bw, bh = np.array(rows).T
    return np.stack([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], axis=1)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overlap (intersection over union) between every box in a and every box in b."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(preds: np.ndarray, confs: np.ndarray, gts: np.ndarray, iou_thr: float) -> tuple[np.ndarray, int]:
    """Greedy matching, most confident detections first. Returns (which labels were found, matched count)."""
    found = np.zeros(len(gts), dtype=bool)
    if len(preds) == 0 or len(gts) == 0:
        return found, 0
    ious = iou_matrix(preds, gts)
    matched = 0
    for i in np.argsort(-confs):
        candidates = np.where(~found & (ious[i] >= iou_thr))[0]
        if len(candidates):
            found[candidates[np.argmax(ious[i, candidates])]] = True
            matched += 1
    return found, matched


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "yolo26n_drone_person.pt"))
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25, help="minimum confidence for a detection to count")
    parser.add_argument("--iou", type=float, default=0.5, help="minimum overlap to count as finding a person")
    args = parser.parse_args()

    model = YOLO(args.model)
    device = 0 if torch.cuda.is_available() else "cpu"
    image_dir = DATA / "images" / args.split

    heights, found_all = [], []
    total_preds = total_matched = 0
    frames = {"tp": 0, "fn": 0, "fp": 0, "tn": 0}

    for result in model.predict(str(image_dir), imgsz=args.imgsz, conf=args.conf, device=device, stream=True, verbose=False):
        h, w = result.orig_shape
        gts = load_labels(DATA / "labels" / args.split / f"{Path(result.path).stem}.txt", w, h)
        preds = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        found, matched = match(preds, confs, gts, args.iou)
        heights.extend((gts[:, 3] - gts[:, 1]).tolist())
        found_all.extend(found.tolist())
        total_preds += len(preds)
        total_matched += matched

        has_people, said_people = len(gts) > 0, len(preds) > 0
        frames[("tp" if said_people else "fn") if has_people else ("fp" if said_people else "tn")] += 1

    heights, found_all = np.array(heights), np.array(found_all)
    print(f"\n=== {Path(args.model).name} on '{args.split}', image size {args.imgsz}, conf >= {args.conf}, overlap >= {args.iou} ===")

    print("\n1) People found, by size (height in the original image)")
    print(f"   {'size':<20} {'people':>7} {'found':>7} {'recall':>7}")
    for lo, hi, name in SIZE_BINS:
        sel = (heights >= lo) & (heights < hi)
        if sel.any():
            print(f"   {name:<20} {sel.sum():>7} {found_all[sel].sum():>7} {found_all[sel].mean():>7.0%}")
    print(f"   {'all':<20} {len(heights):>7} {found_all.sum():>7} {found_all.mean():>7.0%}")

    with_people = frames["tp"] + frames["fn"]
    without = frames["fp"] + frames["tn"]
    print("\n2) 'Is a human in this image?'")
    print(f"   Images with people:    {with_people:>5}  -> model said yes for {frames['tp']} ({frames['tp'] / max(with_people, 1):.0%})")
    print(f"   Images without people: {without:>5}  -> model wrongly said yes for {frames['fp']} ({frames['fp'] / max(without, 1):.0%})")

    print("\n3) Of all boxes the model drew, real labelled people:"
          f" {total_matched} of {total_preds} ({total_matched / max(total_preds, 1):.0%})")


if __name__ == "__main__":
    main()
