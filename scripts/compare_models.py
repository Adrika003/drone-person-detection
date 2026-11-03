"""Make side-by-side pictures: untrained model (left) vs trained model (right).

Each picture shows the boxes each model drew, and how many people it found compared with the labelled count.
Useful for reports and presentations.

Example (from the project folder):
    .venv\\Scripts\\python -I scripts\\compare_models.py --count 4
"""

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "visdrone_person"


def draw(image: np.ndarray, boxes: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image.copy()
    for x1, y1, x2, y2 in boxes.astype(int):
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    return out


def banner(image: np.ndarray, text: str) -> np.ndarray:
    bar = np.full((60, image.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(bar, text, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, image])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--before", default=str(PROJECT_ROOT / "models" / "yolo26n.pt"))
    parser.add_argument("--after", default=str(PROJECT_ROOT / "models" / "yolo26n_drone_person.pt"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--count", type=int, default=4, help="how many pictures to make")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--seed", type=int, default=7, help="change it to pick different images")
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    before, after = YOLO(args.before), YOLO(args.after)
    out_dir = PROJECT_ROOT / "runs" / "compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick images with a moderate number of people (10-80), so the boxes are easy to see.
    labels_dir = DATA / "labels" / args.split
    candidates = []
    for label in sorted(labels_dir.glob("*.txt")):
        n = len(label.read_text(encoding="utf-8").splitlines())
        if 10 <= n <= 80:
            candidates.append((label.stem, n))
    random.Random(args.seed).shuffle(candidates)

    for stem, labelled in candidates[: args.count]:
        image_path = DATA / "images" / args.split / f"{stem}.jpg"
        image = cv2.imread(str(image_path))
        # COCO models know 80 classes, so keep only class 0 (person) for the untrained one.
        b = before.predict(image, imgsz=args.imgsz, classes=[0], device=device, verbose=False)[0].boxes.xyxy.cpu().numpy()
        a = after.predict(image, imgsz=args.imgsz, device=device, verbose=False)[0].boxes.xyxy.cpu().numpy()

        left = banner(draw(image, b, (0, 0, 255)), f"Untrained: {len(b)} found / {labelled} labelled")
        right = banner(draw(image, a, (0, 220, 0)), f"Trained: {len(a)} found / {labelled} labelled")
        gap = np.full((left.shape[0], 12, 3), 255, dtype=np.uint8)
        out_path = out_dir / f"{stem}_compare.jpg"
        cv2.imwrite(str(out_path), np.hstack([left, gap, right]), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{out_path.name}: untrained {len(b)}, trained {len(a)}, labelled {labelled}")

    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
