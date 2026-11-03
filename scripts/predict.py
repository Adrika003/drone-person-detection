"""Find people in images, videos, a webcam or a live stream.

Examples (from the project folder):
    Image or folder of images:
        .venv\\Scripts\\python scripts\\predict.py --source samples\\photo.jpg
        .venv\\Scripts\\python scripts\\predict.py --source data\\visdrone_person\\images\\test
    Video file (shows a window while it works; press Q to stop):
        .venv\\Scripts\\python scripts\\predict.py --source samples\\demo_pan.mp4
    Video file played like a live drone camera (real speed, frames skipped if we fall behind):
        .venv\\Scripts\\python scripts\\predict.py --source samples\\demo_pan.mp4 --live
    Laptop webcam (0 = first camera):
        .venv\\Scripts\\python scripts\\predict.py --source 0
    Network stream from a drone or IP camera:
        .venv\\Scripts\\python scripts\\predict.py --source rtsp://192.168.1.10:8554/live
    Give each person an ID across frames (slower):
        .venv\\Scripts\\python scripts\\predict.py --source samples\\demo_pan.mp4 --track

Results are saved under runs\\predict\\<name>\\: images with boxes, or an .mp4 plus a .csv log
(people count for every frame).
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import cv2  # noqa: E402

from human_detect import (  # noqa: E402
    IMAGE_EXTS,
    VIDEO_EXTS,
    PersonDetector,
    annotate_image,
    is_live_source,
    list_images,
    parse_source,
    run_video,
)
from human_detect.config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_MODEL, RUNS_DIR  # noqa: E402


def predict_images(paths: list[Path], detector: PersonDetector, out_dir: Path, show: bool, show_conf: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    total, with_people = 0, 0
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"  skipped (can't read): {path.name}")
            continue
        start = time.perf_counter()
        annotated, dets = annotate_image(detector, image, show_conf)
        ms = (time.perf_counter() - start) * 1000
        cv2.imwrite(str(out_dir / path.name), annotated)
        total += 1
        with_people += len(dets) > 0
        print(f"  {path.name}: {len(dets)} people  ({ms:.0f} ms)")
        if show:
            cv2.imshow("Drone person detection  (any key = next, Q = quit)", annotated)
            if cv2.waitKey(0) & 0xFF in (ord("q"), ord("Q"), 27):
                break
    if show:
        cv2.destroyAllWindows()
    print(f"\n{total} images, {with_people} with people. Saved to: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="image, folder, video file, webcam number (0) or stream URL")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="detection size in pixels (960 = faster)")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF, help="minimum confidence, 0-1")
    parser.add_argument("--track", action="store_true",
                        help="videos: give each person an ID across frames (slower; IDs are unreliable on tiny people)")
    parser.add_argument("--no-show", action="store_true", help="don't open a window, just save the results")
    parser.add_argument("--show-conf", action="store_true", help="write each detection's confidence (0-1) above its box")
    parser.add_argument("--no-save", action="store_true", help="videos: show only, don't save")
    parser.add_argument("--live", action="store_true", help="play a video file like a live camera (real speed)")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after this many frames (for quick tests)")
    parser.add_argument("--name", default=None, help="output folder name under runs\\predict (default: date and time)")
    args = parser.parse_args()

    detector = PersonDetector(args.model, imgsz=args.imgsz, conf=args.conf)
    out_dir = RUNS_DIR / "predict" / (args.name or time.strftime("%Y%m%d_%H%M%S"))
    print(f"Model: {Path(args.model).name} | device: {detector.device_name} | size: {args.imgsz} px | conf >= {args.conf}")

    source = parse_source(args.source)
    path = None if is_live_source(source) else Path(source)

    if path is not None and (path.is_dir() or path.suffix.lower() in IMAGE_EXTS):
        if not path.exists():
            raise SystemExit(f"Not found: {path}")
        images = list_images(path)
        if not images:
            raise SystemExit(f"No images found in {path}")
        predict_images(images, detector, out_dir, show=not args.no_show, show_conf=args.show_conf)
        return

    if path is not None and (not path.exists() or path.suffix.lower() not in VIDEO_EXTS):
        raise SystemExit(f"Not found or not a supported image/video: {path}")

    what = "webcam" if isinstance(source, int) else ("stream" if path is None else path.name)
    print(f"Processing {what}" + (" as a live feed" if args.live or path is None else "") + "...")
    stats = run_video(
        source,
        detector,
        track=args.track,
        show=not args.no_show,
        show_conf=args.show_conf,
        out_dir=None if args.no_save else out_dir,
        simulate_live=args.live,
        max_frames=args.max_frames,
    )

    print("\n=== Summary ===")
    print(f"Frames processed:    {stats.frames_processed}" + (f"  (skipped to stay live: {stats.frames_skipped})" if stats.frames_skipped else ""))
    print(f"Average speed:       {stats.avg_fps:.1f} FPS")
    if stats.frames_processed:
        print(f"Frames with people:  {stats.frames_with_people} ({stats.frames_with_people / stats.frames_processed:.0%})")
    print(f"Most people at once: {stats.max_people_in_frame}")
    if stats.unique_people is not None:
        print(f"Track IDs created:   {stats.unique_people}  (overcounts: tiny people often get a new ID after being missed)")
    if stats.output_video:
        print(f"Saved video:         {stats.output_video}")
        print(f"Per-frame log:       {stats.log_csv}")
        print(f"All boxes + conf:    {stats.boxes_csv}")


if __name__ == "__main__":
    main()
