"""Make a short demo video from a still drone photo by slowly panning and zooming across it.

Useful for testing video detection and tracking before you have real drone footage.
It imitates a drone camera drifting over a scene (the people themselves don't move).

Example (from the project folder):
    .venv\\Scripts\\python scripts\\make_demo_video.py
"""

import argparse
import random
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA = PROJECT_ROOT / "data" / "visdrone_person"


def pick_image(split: str, seed: int) -> Path:
    """A large image with a good number of people (20-80), so there's something to see."""
    options = []
    for label in (DATA / "labels" / split).glob("*.txt"):
        n = len(label.read_text(encoding="utf-8").splitlines())
        img = DATA / "images" / split / f"{label.stem}.jpg"
        if 20 <= n <= 80:
            options.append(img)
    random.Random(seed).shuffle(options)
    for img in options:
        h, w = cv2.imread(str(img)).shape[:2]
        if w >= 1900 and h >= 1000:
            return img
    raise SystemExit("No suitable image found.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=None, help="photo to use (default: picks one from the test set)")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "samples" / "demo_pan.mp4")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    image_path = args.image or pick_image("test", args.seed)
    image = cv2.imread(str(image_path))
    h, w = image.shape[:2]
    out_w, out_h = 1280, 720
    n_frames = int(args.seconds * args.fps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(args.out), (out_w, out_h), fps=args.fps, codec="libx264",
                                         pix_fmt_in="bgr24", quality=8, macro_block_size=2, ffmpeg_log_level="error")
    writer.send(None)
    for i in range(n_frames):
        p = i / max(n_frames - 1, 1)
        ease = 0.5 - 0.5 * np.cos(np.pi * p)  # smooth start and stop
        # The crop window zooms from 90% to 60% of the photo while drifting from left to right.
        crop_w = w * (0.9 - 0.3 * ease)
        crop_h = crop_w * out_h / out_w
        crop_h = min(crop_h, h)
        x0 = (w - crop_w) * ease
        y0 = (h - crop_h) * (0.3 + 0.4 * ease)
        m = np.float32([[out_w / crop_w, 0, -x0 * out_w / crop_w], [0, out_h / crop_h, -y0 * out_h / crop_h]])
        frame = cv2.warpAffine(image, m, (out_w, out_h), flags=cv2.INTER_AREA)
        writer.send(np.ascontiguousarray(frame))
    writer.close()
    print(f"Made {args.out} ({n_frames} frames, {args.seconds:.0f} s) from {image_path.name}")


if __name__ == "__main__":
    main()
