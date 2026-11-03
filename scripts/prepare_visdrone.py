"""Convert the VisDrone zip files into a one-class 'person' dataset in YOLO format.

VisDrone labels 10 kinds of objects. We keep only the two human ones:
    1 = pedestrian (standing or walking)
    2 = people     (any other pose, e.g. sitting or lying)
and merge them into one class: 0 = person. Vehicles and other objects are dropped.

VisDrone annotation line (one object per line, pixel units):
    x_left, y_top, width, height, score, category, truncation, occlusion
'score' 0 marks an "ignored region" (a blurry crowd nobody labelled one by one),
so we skip those lines.

YOLO label line (one person per line, all values between 0 and 1):
    class x_center y_center width height

Run from the project folder:
    .venv\\Scripts\\python -I scripts\\prepare_visdrone.py
"""

import argparse
import shutil
import statistics
import zipfile
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# split name -> zip file name, as downloaded into data/raw/visdrone/<split>/
SPLITS = {
    "train": "VisDrone2019-DET-train.zip",
    "val": "VisDrone2019-DET-val.zip",
    "test": "VisDrone2019-DET-test-dev.zip",
}
HUMAN_CATEGORIES = {1, 2}  # pedestrian, people


def safe_name(member: str, folder: str, suffix: str) -> str | None:
    """Return the file name if a zip entry is <something>/<folder>/<name><suffix>, else None.

    Using only the bare file name means nothing in the zip can be written outside our folders.
    """
    parts = Path(member).parts
    if len(parts) >= 2 and parts[-2] == folder and member.lower().endswith(suffix):
        return parts[-1]
    return None


def convert_line(line: str, img_w: int, img_h: int) -> tuple[str, float] | None:
    """Turn one VisDrone line into a YOLO line. Returns (line, box height in px) or None to skip."""
    fields = [f.strip() for f in line.split(",")]
    if len(fields) < 6:
        return None
    x, y, w, h, score, category = (int(v) for v in fields[:6])
    if score == 0 or category not in HUMAN_CATEGORIES:
        return None

    # Keep the box inside the image (a few VisDrone boxes stick out a little).
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    if x2 <= x1 or y2 <= y1:
        return None

    xc = (x1 + x2) / 2 / img_w
    yc = (y1 + y2) / 2 / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", float(y2 - y1)


def convert_split(split: str, zip_path: Path, out_dir: Path) -> dict:
    images_dir = out_dir / "images" / split
    labels_dir = out_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        print(f"[{split}] checking the zip file is complete...")
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"[{split}] zip is damaged at {bad}. Delete {zip_path} and download it again.")

        members = zf.namelist()

        # 1) Copy images out of the zip.
        image_names = []
        for member in members:
            name = safe_name(member, "images", ".jpg")
            if name:
                with zf.open(member) as src, open(images_dir / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                image_names.append(name)
        print(f"[{split}] {len(image_names)} images extracted")

        # 2) Convert annotations, using each image's real size.
        annotations = {}
        for member in members:
            name = safe_name(member, "annotations", ".txt")
            if name:
                annotations[Path(name).stem] = member

        boxes, heights, with_people = 0, [], 0
        for image_name in image_names:
            stem = Path(image_name).stem
            with Image.open(images_dir / image_name) as img:
                img_w, img_h = img.size

            lines = []
            if stem in annotations:
                text = zf.read(annotations[stem]).decode("utf-8", errors="replace")
                for raw in text.splitlines():
                    converted = convert_line(raw, img_w, img_h)
                    if converted:
                        lines.append(converted[0])
                        heights.append(converted[1])

            # An empty label file is fine: it teaches the model "no people here".
            (labels_dir / f"{stem}.txt").write_text("".join(lines), encoding="utf-8")
            boxes += len(lines)
            with_people += bool(lines)

    return {
        "split": split,
        "images": len(image_names),
        "with_people": with_people,
        "boxes": boxes,
        "median_h": statistics.median(heights) if heights else 0,
        "under_20px": sum(h < 20 for h in heights) / len(heights) if heights else 0,
    }


def write_dataset_yaml(out_dir: Path, yaml_path: Path) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        "# VisDrone2019-DET, humans only (pedestrian + people merged into 'person').\n"
        "# Made by scripts/prepare_visdrone.py\n"
        f"path: {out_dir.as_posix()}\n"
        "train: images/train  # 6471 images\n"
        "val: images/val      # 548 images\n"
        "test: images/test    # 1610 images (test-dev)\n"
        "\n"
        "names:\n"
        "  0: person\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=PROJECT_ROOT / "data" / "raw" / "visdrone")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "visdrone_person")
    parser.add_argument("--yaml", type=Path, default=PROJECT_ROOT / "configs" / "visdrone_person.yaml")
    args = parser.parse_args()

    stats = []
    for split, zip_name in SPLITS.items():
        zip_path = args.raw / split / zip_name
        if not zip_path.exists():
            raise SystemExit(f"Missing {zip_path}. Download it first.")
        stats.append(convert_split(split, zip_path, args.out))

    write_dataset_yaml(args.out, args.yaml)

    print("\n=== Summary ===")
    print(f"{'split':<6} {'images':>7} {'with people':>12} {'person boxes':>13} {'median height':>14} {'under 20 px':>12}")
    for s in stats:
        print(
            f"{s['split']:<6} {s['images']:>7} {s['with_people']:>12} {s['boxes']:>13} "
            f"{s['median_h']:>11.0f} px {s['under_20px']:>11.0%}"
        )
    print(f"\nDataset written to: {args.out}")
    print(f"Dataset config:     {args.yaml}")


if __name__ == "__main__":
    main()
