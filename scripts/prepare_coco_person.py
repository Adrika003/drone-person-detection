"""Make a small 'person' dataset from COCO: everyday photos of people, taken from the ground.

Why: our drone model learned what people look like only from above, so it misses people photographed
from the ground. Training it again on drone photos plus these photos teaches it both views.

What it does:
    1. Reads COCO's official person labels from data/raw/coco/annotations_trainval2017.zip
       (download it first, 241 MB: http://images.cocodataset.org/annotations/annotations_trainval2017.zip).
    2. Picks photos at random (the same ones every time): photos with people, plus a few with nobody
       in them, so the model also sees ground-level scenes that contain no people.
    3. Downloads only those photos (about 160 KB each). Already-downloaded photos are skipped, so if the
       connection drops, just run it again.
    4. Writes YOLO labels with one class: 0 = person.

Skipped: photos where COCO marked a crowd as one big region instead of one box per person. In those, many
people have no box, which would teach the model that people are background.

COCO: https://cocodataset.org. Labels are CC BY 4.0. Photos come from Flickr under their owners'
Creative Commons licenses; fine for study and research.

Run from the project folder:
    .venv\\Scripts\\python -I scripts\\prepare_coco_person.py --dry-run     (only pick and report sizes)
    .venv\\Scripts\\python -I scripts\\prepare_coco_person.py
"""

import argparse
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_ZIP = PROJECT_ROOT / "data" / "raw" / "coco" / "annotations_trainval2017.zip"
OUT_DIR = PROJECT_ROOT / "data" / "coco_person"
AVG_PHOTO_KB = 160  # average COCO photo size, for the size estimate

# split -> (file inside the zip, photos with people, photos without people)
SPLITS = {
    "train": ("annotations/person_keypoints_train2017.json", 4000, 200),
    "val": ("annotations/person_keypoints_val2017.json", 500, 25),
}


def load_split(zip_path: Path, member: str):
    """Return (images by id, person boxes by image id, ids of images that contain a crowd region)."""
    with zipfile.ZipFile(zip_path) as zf, zf.open(member) as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    boxes: dict[int, list[list[float]]] = {}
    crowd: set[int] = set()
    for ann in data["annotations"]:  # this file holds only 'person' annotations
        if ann.get("iscrowd"):
            crowd.add(ann["image_id"])
        else:
            boxes.setdefault(ann["image_id"], []).append(ann["bbox"])
    return images, boxes, crowd


def pick(images, boxes, crowd, n_people: int, n_empty: int, rng: random.Random) -> tuple[list[int], list[int]]:
    with_people = sorted(i for i in boxes if i not in crowd)
    empty = sorted(i for i in images if i not in boxes and i not in crowd)
    return rng.sample(with_people, min(n_people, len(with_people))), rng.sample(empty, min(n_empty, len(empty)))


def yolo_lines(bboxes: list[list[float]], w: int, h: int) -> list[str]:
    """COCO box (x_left, y_top, width, height in pixels) -> YOLO line (class x_center y_center width height, 0-1)."""
    lines = []
    for x, y, bw, bh in bboxes:
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def is_good_image(path: Path) -> bool:
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def download(url: str, dest: Path, tries: int = 6) -> int:
    """Download one photo (skipped if already here). Returns bytes downloaded."""
    if dest.exists() and is_good_image(dest):
        return 0
    part = dest.with_suffix(".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                part.write_bytes(r.read())
            if is_good_image(part):
                part.replace(dest)
                return dest.stat().st_size
        except Exception:
            pass
        time.sleep(min(30, 2 ** attempt))
    part.unlink(missing_ok=True)
    raise RuntimeError(f"failed after {tries} tries: {url}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="only pick photos and estimate the download size")
    parser.add_argument("--threads", type=int, default=8, help="photos downloaded at the same time")
    args = parser.parse_args()

    if not ANNOTATIONS_ZIP.exists():
        raise SystemExit(f"Download the COCO labels first, into: {ANNOTATIONS_ZIP}")

    rng = random.Random(0)
    jobs = []  # (split, image info, label lines)
    for split, (member, n_people, n_empty) in SPLITS.items():
        print(f"Reading {member} ...", flush=True)
        images, boxes, crowd = load_split(ANNOTATIONS_ZIP, member)
        people_ids, empty_ids = pick(images, boxes, crowd, n_people, n_empty, rng)
        n_boxes = 0
        for i in people_ids + empty_ids:
            img = images[i]
            lines = yolo_lines(boxes.get(i, []), img["width"], img["height"])
            n_boxes += len(lines)
            jobs.append((split, img, lines))
        print(f"  {split}: {len(people_ids)} photos with people ({n_boxes} people), {len(empty_ids)} without. "
              f"Skipped {len(crowd)} photos with crowd regions.")

    print(f"\n{len(jobs)} photos, about {len(jobs) * AVG_PHOTO_KB / 1024:.0f} MB to download.")
    if args.dry_run:
        return

    for split in SPLITS:
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Labels first (instant), then the photos.
    for split, img, lines in jobs:
        stem = Path(img["file_name"]).stem
        (OUT_DIR / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    done, failed, total_bytes, start = 0, [], 0, time.perf_counter()
    with ThreadPoolExecutor(args.threads) as pool:
        futures = {
            pool.submit(download, img["coco_url"], OUT_DIR / "images" / split / img["file_name"]): img["file_name"]
            for split, img, _ in jobs
        }
        for fut in as_completed(futures):
            try:
                total_bytes += fut.result()
            except Exception as exc:
                failed.append(f"{futures[fut]}: {exc}")
            done += 1
            if done % 250 == 0 or done == len(jobs):
                mb = total_bytes / 1024 ** 2
                print(f"  {done}/{len(jobs)} photos  ({mb:.0f} MB, {mb / (time.perf_counter() - start):.1f} MB/s)", flush=True)

    with open(OUT_DIR / "SOURCE.txt", "w", encoding="utf-8") as f:
        f.write("COCO 2017 (https://cocodataset.org), person boxes only, made by scripts/prepare_coco_person.py.\n"
                "Labels: CC BY 4.0. Photos: Flickr, under their owners' Creative Commons licenses.\n"
                "Photos with crowd regions were left out.\n")
    if failed:
        print(f"\n{len(failed)} photos failed. Run the script again to retry them:")
        print("\n".join(failed[:10]))
        raise SystemExit(1)
    print(f"\nDone: {OUT_DIR}")


if __name__ == "__main__":
    main()
