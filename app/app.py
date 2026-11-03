"""Web page for the person detector: upload a photo or video, or watch a live feed with detection.

Start it from the project folder (or double-click app\\start_app.bat):
    .venv\\Scripts\\python -I app\\app.py

Then open http://127.0.0.1:7860 in a browser. Everything runs on this computer.
This page is separate from the model: it only uses the shared code in src\\human_detect.
"""

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Must be set before Gradio is imported: no usage statistics sent anywhere, and Gradio's
# temporary copies of uploads and results go inside the project instead of drive C:.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
_cache = PROJECT_ROOT / "runs" / "app" / "gradio_cache"
# Gradio saves each upload as <cache>\<64-letter code>\<file name>, and Windows can't open paths longer than
# 260 letters. If the project is deep inside other folders, use Gradio's normal (short) temp folder instead.
if len(str(_cache)) <= 110:
    os.environ.setdefault("GRADIO_TEMP_DIR", str(_cache))

import cv2  # noqa: E402
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Response  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402

import live  # noqa: E402
from human_detect import VIDEO_EXTS, PersonDetector, annotate_image, run_video  # noqa: E402
from human_detect.config import (  # noqa: E402
    DEFAULT_CONF,
    DEFAULT_IMGSZ,
    DEFAULT_MODEL,
    DRONE_ONLY_MODEL,
    MODELS_DIR,
    RUNS_DIR,
)
from human_detect.video_infer import STREAM_PREFIXES  # noqa: E402

ROOT = PROJECT_ROOT
APP_RUNS = RUNS_DIR / "app"
LIVE_RUNS = RUNS_DIR / "live"

MODELS = {
    "Our model v2 (drone + ground photos)": DEFAULT_MODEL,
    "Our model v1 (drone photos only)": DRONE_ONLY_MODEL,
    "General model (yolo26n by Ultralytics, not ours)": MODELS_DIR / "yolo26n.pt",
}
MODELS = {label: path for label, path in MODELS.items() if path.exists()}

CAMERA, STREAM, FILE = "Camera on this computer", "Stream address (drone, phone, IP camera)", "Video file played as live (test)"
GALLERY_SIZE = 12

# One detector per tab, so a long video and a photo can be processed at the same time.
# Gradio runs each button's work one request at a time, so a detector is never used by two threads at once.
_detectors: dict[tuple[str, Path], PersonDetector] = {}


def get_detector(tab: str, model_label: str, imgsz: int, conf: float) -> PersonDetector:
    path = MODELS[model_label]
    detector = _detectors.get((tab, path))
    if detector is None:
        detector = _detectors[(tab, path)] = PersonDetector(path)
    detector.imgsz, detector.conf = int(imgsz), float(conf)
    return detector


def rel(path: Path) -> str:
    """Path relative to the project folder, for display."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def input_error(message: str) -> gr.Error:
    """A message shown on the page, without a traceback in the console (it's not a bug)."""
    return gr.Error(message, print_exception=False)


# ---- photo and video uploads -------------------------------------------------------------------------


def detect_image(image: np.ndarray | None, model_label: str, conf: float, imgsz: int, show_conf: bool):
    if image is None:
        raise input_error("Upload a photo first.")
    detector = get_detector("image", model_label, imgsz, conf)
    start = time.perf_counter()
    annotated, dets = annotate_image(detector, cv2.cvtColor(image, cv2.COLOR_RGB2BGR), show_conf)
    ms = (time.perf_counter() - start) * 1000
    summary = f"**{len(dets)} {'person' if len(dets) == 1 else 'people'} found** in {ms:.0f} ms."
    if len(dets):
        summary += f" Confidence {dets.scores.min():.2f} to {dets.scores.max():.2f}."
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), summary


def detect_video(video: str | None, model_label: str, conf: float, imgsz: int, show_conf: bool,
                 progress=gr.Progress()):
    if not video:
        raise input_error("Upload a video first.")
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    detector = get_detector("video", model_label, imgsz, conf)
    out_dir = APP_RUNS / "videos" / f"{stamp()}_{Path(video).stem}"

    def on_frame(index: int, _frame, _dets) -> None:
        if total and index % 10 == 0:
            progress((index + 1, total), desc="Finding people", unit="frames")

    try:
        stats = run_video(video, detector, show=False, show_conf=show_conf, out_dir=out_dir,
                          on_frame=on_frame, progress=False)
    except RuntimeError as exc:
        raise input_error(f"Could not read this video: {exc}") from exc
    if not stats.frames_processed:
        raise input_error("Could not read any frames from this video.")
    share = stats.frames_with_people / stats.frames_processed
    summary = (
        f"**People found in {stats.frames_with_people} of {stats.frames_processed} frames ({share:.0%}).** "
        f"Most at once: {stats.max_people_in_frame}. Speed: {stats.avg_fps:.1f} frames per second.\n\n"
        f"Saved to `{rel(out_dir)}`"
    )
    return str(stats.output_video), summary, [str(stats.log_csv), str(stats.boxes_csv)]


# ---- live view -------------------------------------------------------------------------------------


def find_test_videos() -> list[str]:
    """Videos in samples\\ and data\\footage\\, for the 'played as live' option."""
    found = []
    for folder in (ROOT / "samples", ROOT / "data" / "footage"):
        if folder.exists():
            found += sorted(rel(p) for p in folder.rglob("*") if p.suffix.lower() in VIDEO_EXTS)
    return found


def live_view_html(session: live.LiveSession | None) -> str:
    if session is None:
        return '<div class="live-placeholder">Not running. Choose a source and press Start.</div>'
    # The session number makes the browser open a fresh connection for each new session.
    return f'<img class="live-view" src="/live/stream.mjpg?s={session.id}" alt="Live view with detected people">'


def live_status_html(status: live.LiveStatus | None) -> str:
    if status is None:
        return '<div class="live-status"><span class="badge idle">Not running</span></div>'

    if status.state == "connecting":
        badge, line = '<span class="badge idle">Connecting…</span>', f"Opening {status.source}"
    elif status.state == "error":
        badge, line = '<span class="badge idle">Error</span>', f"{status.source}: {status.error}"
    else:
        if status.state == "live" and status.alert:
            # The alert stays on briefly after a missed frame, when the count can be 0: then show no count.
            count = f" · {status.people_now} {'person' if status.people_now == 1 else 'people'} in view" if status.people_now else ""
            badge = f'<span class="badge alert">HUMAN DETECTED{count}</span>'
        elif status.state == "live":
            badge = '<span class="badge clear">No humans in view</span>'
        else:
            badge = f'<span class="badge idle">{"Video ended" if status.state == "ended" else "Stopped"}</span>'
        share = status.frames_with_people / status.frames if status.frames else 0
        line = (
            f"{status.source} · {status.fps:.0f} FPS · {status.frames:,} frames, "
            f"{share:.0%} with people · most at once: {status.max_people}"
        )
        if status.state != "live":
            line = line.replace(f" · {status.fps:.0f} FPS", "")

    rows = [badge, f"<div>{line}</div>"]
    if status.saved:
        rows.append(f"<div>{len(status.saved)} frames saved in <code>{rel(status.saved[0].parent)}</code></div>")
    if status.recording is not None:
        rows.append(f"<div>Recording saved: <code>{rel(status.recording)}</code></div>")
    elif status.out_dir is not None and status.state in ("connecting", "live"):
        rows.append(f"<div>Saving to <code>{rel(status.out_dir)}</code></div>")
    return '<div class="live-status">' + "".join(rows) + "</div>"


def gallery_items(status: live.LiveStatus | None) -> list[str]:
    return [str(p) for p in reversed(status.saved[-GALLERY_SIZE:])] if status else []


def start_live(kind, cam_index, url, file_path, save_frames, save_every, record,
               model_label, conf, imgsz, show_conf):
    simulate = False
    if kind == CAMERA:
        if cam_index is None or cam_index < 0:
            raise input_error("Camera number must be 0 or more (0 is usually the built-in camera).")
        source = int(cam_index)
    elif kind == STREAM:
        source = (url or "").strip()
        if not source.lower().startswith(STREAM_PREFIXES):
            raise input_error("Enter a stream address starting with rtsp://, rtmp://, http://, https://, udp:// or tcp://")
    else:
        path = Path((file_path or "").strip().strip('"'))
        path = path if path.is_absolute() else ROOT / path
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTS:
            raise input_error(f"Video file not found: {file_path}")
        source, simulate = str(path), True

    detector = PersonDetector(MODELS[model_label], imgsz=int(imgsz), conf=float(conf))
    out_dir = LIVE_RUNS / stamp() if (save_frames or record) else None
    session = live.start_session(
        source, detector, out_dir=out_dir, save_people_frames=save_frames, save_every_s=float(save_every),
        record=record, simulate_live=simulate, show_conf=show_conf,
    )
    return live_view_html(session), live_status_html(session.status()), [], 0, gr.Timer(active=True)


def stop_live():
    live.stop_session()
    session = live.current_session()
    status = session.status() if session else None
    return live_status_html(status), gallery_items(status), len(status.saved) if status else 0


def snapshot_live():
    session = live.current_session()
    if session is None or session.status().state != "live":
        raise input_error("Start a live view first.")
    if session.out_dir is None:
        raise input_error("Turn on 'Save frames with people' or 'Record video' before starting, so there is a folder to save to.")
    path = session.snapshot()
    if path is None:
        raise input_error("No frame to save yet.")
    gr.Info(f"Saved {path.name}")


def refresh_live(shown: int):
    """Runs twice a second while a session is active: updates the status and the saved-frames gallery."""
    session = live.current_session()
    status = session.status() if session else None
    saved = len(status.saved) if status else 0
    gallery = gallery_items(status) if saved != shown else gr.skip()
    finished = status is None or status.state in live.FINISHED
    return live_status_html(status), gallery, saved, gr.Timer(active=not finished)


def restore_live():
    """When the page is opened or reloaded, show a session that is already running."""
    session = live.current_session()
    status = session.status() if session else None
    running = status is not None and status.state not in live.FINISHED
    return (live_view_html(session if running else None), live_status_html(status),
            gallery_items(status), len(status.saved) if status else 0, gr.Timer(active=running))


# ---- page layout -----------------------------------------------------------------------------------

CSS = """
.live-view { width: 100%; max-height: 72vh; object-fit: contain; background: #000; border-radius: 8px; display: block; }
.live-placeholder { aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center;
  border: 1px dashed var(--border-color-primary); border-radius: 8px; color: var(--body-text-color-subdued); }
.live-status { display: flex; flex-direction: column; gap: 6px; font-size: 0.95em; }
.live-status code { font-size: 0.9em; }
.badge { align-self: flex-start; padding: 6px 12px; border-radius: 6px; font-weight: 700; color: #fff; }
.badge.alert { background: #c62828; }
.badge.clear { background: #2e7d32; }
.badge.idle { background: #757575; }
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Drone person detection", analytics_enabled=False, delete_cache=(1800, 3600)) as demo:
        gr.Markdown("# Drone person detection\nFinds people in photos, videos and live feeds. Runs on this computer only.")

        with gr.Accordion("Model settings", open=False):
            with gr.Row():
                model = gr.Dropdown(list(MODELS), value=next(iter(MODELS)), label="Model",
                                    info="v2 finds people from above and from the ground. "
                                         "v1 misses most people seen from the ground.")
                conf = gr.Slider(0.05, 0.9, value=DEFAULT_CONF, step=0.05, label="Minimum confidence",
                                 info="Lower finds more people but gives more false alarms.")
                imgsz = gr.Radio([960, 1280], value=DEFAULT_IMGSZ, label="Detection size (pixels)",
                                 info="1280 finds more small people. 960 is faster.")
                show_conf = gr.Checkbox(False, label="Show confidence on each box")
        settings = [model, conf, imgsz, show_conf]

        with gr.Tab("Live view"):
            with gr.Row():
                with gr.Column(scale=1, min_width=300):
                    kind = gr.Radio([CAMERA, STREAM, FILE], value=CAMERA, label="Source")
                    cam_index = gr.Number(0, precision=0, label="Camera number",
                                          info="0 is usually the built-in camera, 1 a USB camera.")
                    url = gr.Textbox(label="Stream address", visible=False,
                                     placeholder="rtsp://192.168.1.10:8554/live",
                                     info="Drone or IP camera: rtsp://… · Android 'IP Webcam' app: http://PHONE-IP:8080/video")
                    tests = find_test_videos()
                    file_path = gr.Dropdown(tests, value=tests[0] if tests else None, allow_custom_value=True,
                                            label="Video file", info="Plays at real speed, like a live camera.",
                                            visible=False)
                    save_frames = gr.Checkbox(True, label="Save frames with people")
                    save_every = gr.Slider(0.5, 10, value=2, step=0.5, label="Save at most one frame every … seconds")
                    record = gr.Checkbox(False, label="Record the whole session as video")
                    with gr.Row():
                        start_btn = gr.Button("Start", variant="primary")
                        stop_btn = gr.Button("Stop", variant="stop")
                    snap_btn = gr.Button("Save this frame now")
                with gr.Column(scale=3):
                    view = gr.HTML(live_view_html(None))
                    status = gr.HTML(live_status_html(None))
                    gallery = gr.Gallery(label="Saved frames (newest first)", columns=6, height=220,
                                         object_fit="contain", fit_columns=False)
            gr.Markdown("The live view keeps running if you close this tab. Press **Stop** to end it.")

        with gr.Tab("Photo"):
            with gr.Row():
                image_in = gr.Image(label="Photo (upload, or use the camera button below to take one)", type="numpy",
                                    image_mode="RGB", sources=["upload", "webcam", "clipboard"])
                image_out = gr.Image(label="Result", type="numpy", format="jpeg")
            image_btn = gr.Button("Find people", variant="primary")
            image_summary = gr.Markdown()

        with gr.Tab("Video file"):
            with gr.Row():
                video_in = gr.Video(label="Video", sources=["upload"])
                video_out = gr.Video(label="Result")
            video_btn = gr.Button("Find people", variant="primary")
            video_summary = gr.Markdown()
            video_files = gr.File(label="Logs: people per frame, and every box with its confidence",
                                  file_count="multiple")

        shown = gr.State(0)
        timer = gr.Timer(0.5, active=False)

        kind.change(
            lambda k: (gr.update(visible=k == CAMERA), gr.update(visible=k == STREAM), gr.update(visible=k == FILE)),
            kind, [cam_index, url, file_path],
        )
        start_btn.click(start_live, [kind, cam_index, url, file_path, save_frames, save_every, record, *settings],
                        [view, status, gallery, shown, timer])
        stop_btn.click(stop_live, None, [status, gallery, shown])
        snap_btn.click(snapshot_live)
        timer.tick(refresh_live, shown, [status, gallery, shown, timer], show_progress="hidden")
        demo.load(restore_live, None, [view, status, gallery, shown, timer])

        image_btn.click(detect_image, [image_in, *settings], [image_out, image_summary])
        video_btn.click(detect_video, [video_in, *settings], [video_out, video_summary, video_files])
    return demo


def build_server() -> FastAPI:
    server = FastAPI()

    @server.get("/live/stream.mjpg")
    async def live_stream():
        session = live.current_session()
        if session is None:
            return Response(status_code=404)
        return StreamingResponse(session.mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    return gr.mount_gradio_app(server, build_ui(), path="/", css=CSS, allowed_paths=[str(RUNS_DIR)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Web page for the drone person detector.")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", default="127.0.0.1",
                        help="127.0.0.1 = this computer only (default). 0.0.0.0 also lets other devices on your network open it.")
    parser.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    args = parser.parse_args()

    if not MODELS:
        raise SystemExit(f"No model found in {MODELS_DIR}")
    print("Loading the model...", flush=True)
    get_detector("image", next(iter(MODELS)), DEFAULT_IMGSZ, DEFAULT_CONF)

    url = f"http://127.0.0.1:{args.port}"
    print(f"\nOpen {url} in your browser. Press Ctrl+C here to stop.\n", flush=True)
    if not args.no_browser:
        threading.Timer(2.0, webbrowser.open, [url]).start()
    try:
        uvicorn.run(build_server(), host=args.host, port=args.port, log_level="warning")
    finally:
        live.stop_session()


if __name__ == "__main__":
    main()
