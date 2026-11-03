"""Summarise a video run from scripts/predict.py (footage without labels).

Without labelled ground truth we can't compute precision/recall, so this reports what we *can* measure:
how often people are detected, confidence and box-size distributions, how much the count flickers
between frames, a timeline in 10-second blocks, and a sheet of sample frames for checking by eye.

Example (from the project folder):
    .venv\\Scripts\\python scripts\\analyze_video_run.py --run runs\\predict\\pexels_beach_1280
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="folder created by predict.py")
    parser.add_argument("--block", type=float, default=10.0, help="timeline block length in seconds")
    parser.add_argument("--frames", type=float, nargs="*", default=None, help="times (s) to put on the sample sheet")
    parser.add_argument("--sheet", default="sample_frames.jpg", help="file name for the sample sheet")
    args = parser.parse_args()

    log_path = next(args.run.glob("*_log.csv"))
    boxes_path = next(args.run.glob("*_boxes.csv"))
    video_path = next(args.run.glob("*_detected.mp4"))
    log = read_csv(log_path)
    boxes = read_csv(boxes_path)

    counts = np.array([int(r["people_in_view"]) for r in log])
    times = np.array([float(r["time_s"]) for r in log])
    fps_vals = np.array([float(r["fps"]) for r in log if float(r["fps"]) > 0])
    conf = np.array([float(b["confidence"]) for b in boxes])
    heights = np.array([float(b["y2"]) - float(b["y1"]) for b in boxes])

    print(f"=== {video_path.name} ===")
    print(f"Frames: {len(counts)}  ({times[-1]:.0f} s)")
    print(f"Frames with at least one person: {np.mean(counts > 0):.0%}")
    print(f"People per frame: mean {counts.mean():.1f}, median {np.median(counts):.0f}, max {counts.max()}")
    print(f"Processing speed (on-screen FPS): median {np.median(fps_vals):.1f}, 10th-90th pct {np.percentile(fps_vals, 10):.1f}-{np.percentile(fps_vals, 90):.1f}")

    print(f"\nConfidence of {len(conf)} boxes: mean {conf.mean():.2f}, median {np.median(conf):.2f}")
    for lo, hi in [(0.25, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        print(f"   {lo:.2f}-{min(hi, 1):.2f}: {np.mean((conf >= lo) & (conf < hi)):.0%}")

    print("\nBox heights (pixels in the 1080p frame):")
    for lo, hi, name in [(0, 16, "tiny <16"), (16, 32, "small 16-32"), (32, 64, "medium 32-64"), (64, 200, "large 64-200"), (200, 5000, "very large 200+")]:
        sel = (heights >= lo) & (heights < hi)
        if sel.any():
            print(f"   {name:<16} {sel.mean():>4.0%}  (mean conf {conf[sel].mean():.2f})")

    # Flicker: how often the count changes between consecutive frames, and on/off switching.
    changes = np.abs(np.diff(counts))
    present = counts > 0
    toggles = np.sum(present[1:] != present[:-1])
    print(f"\nFrame-to-frame count change: mean {changes.mean():.2f}, frames where it changes: {np.mean(changes > 0):.0%}")
    print(f"'Person present' switched on/off {toggles} times (before the alert's 0.5 s hold smooths it)")

    print(f"\nTimeline ({args.block:.0f} s blocks): mean people, max, mean confidence")
    box_frames = np.array([int(b["frame"]) for b in boxes])
    frame_ids = np.array([int(r["frame"]) for r in log])
    for start in np.arange(0, times[-1] + 1e-6, args.block):
        sel = (times >= start) & (times < start + args.block)
        if not sel.any():
            continue
        fr = frame_ids[sel]
        c = conf[(box_frames >= fr.min()) & (box_frames <= fr.max())]
        mm, ss = divmod(int(start), 60)
        print(f"   {mm}:{ss:02d}  mean {counts[sel].mean():5.1f}  max {counts[sel].max():3d}  conf {c.mean() if len(c) else float('nan'):.2f}")

    # Sample sheet: chosen times, or spread evenly across the video.
    sample_times = args.frames or list(np.linspace(times[-1] * 0.03, times[-1] * 0.97, 8))
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    tiles = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            f = cv2.resize(f, (960, 540))
            mm, ss = divmod(int(t), 60)
            cv2.putText(f, f"{mm}:{ss:02d}", (12, 525), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
            tiles.append(f)
    cap.release()
    while len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
    sheet_path = args.run / args.sheet
    cv2.imwrite(str(sheet_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"\nSample frames sheet: {sheet_path}")


if __name__ == "__main__":
    main()
