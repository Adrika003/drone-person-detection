"""Run person detection on video files, webcams and live streams."""

import csv
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from .config import ALERT_HOLD_SECONDS
from .detector import Detections, PersonDetector
from .draw import draw_detections, draw_status

WINDOW_NAME = "Drone person detection  (press Q to quit)"
STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://")
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}
STREAM_TIMEOUT_MS = 10_000  # give up on a stream that can't be reached or stops sending (OpenCV's default is 30 s)


def parse_source(source: str | int) -> str | int:
    """'0', '1', ... means a webcam number. Anything else is a file path or stream address."""
    return int(source) if isinstance(source, str) and source.isdigit() else source


def is_live_source(source: str | int) -> bool:
    return isinstance(source, int) or str(source).lower().startswith(STREAM_PREFIXES)


def source_label(source: str | int) -> str:
    if isinstance(source, int):
        return f"webcam{source}"
    if str(source).lower().startswith(STREAM_PREFIXES):
        return "stream"
    return Path(source).stem


def open_capture(source: str | int) -> cv2.VideoCapture:
    if isinstance(source, int):
        # DirectShow opens webcams faster on Windows.
        return cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
    if is_live_source(source):
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT_MS,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_TIMEOUT_MS,
        ])
    return cv2.VideoCapture(source)


class LatestFrameReader:
    """Reads frames in a background thread and keeps only the newest one.

    With a live camera, if detection is slower than the camera, older frames are skipped,
    so the picture always shows what's happening *now* instead of falling further behind.
    With simulate_fps set, a video file is read at its real speed to imitate a live camera.
    """

    def __init__(self, cap: cv2.VideoCapture, simulate_fps: float | None = None):
        self.cap = cap
        self.simulate_fps = simulate_fps
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.index = -1
        self.frames_read = 0
        self.ended = False
        self.stopped = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        start = time.perf_counter()
        try:
            while not self.stopped:
                ok, frame = self.cap.read()
                if not ok:
                    return
                if self.simulate_fps:
                    wait = start + self.frames_read / self.simulate_fps - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                with self.lock:
                    self.frame, self.index = frame, self.frames_read
                self.frames_read += 1
        finally:
            self.ended = True
            # Released here, by the thread that reads, so the camera is never closed in the middle of a read.
            self.cap.release()

    def get(
        self, last_index: int, should_stop: Callable[[], bool] | None = None
    ) -> tuple[int | None, np.ndarray | None]:
        """Wait for a frame newer than last_index. Returns (None, None) when the source has ended
        or should_stop() returns True."""
        while True:
            with self.lock:
                if self.index > last_index:
                    return self.index, self.frame
            if self.ended or (should_stop is not None and should_stop()):
                return None, None
            time.sleep(0.002)

    def stop(self) -> None:
        self.stopped = True


class Mp4Writer:
    """Saves frames as an H.264 .mp4 (plays in browsers, Windows and phones), using the bundled ffmpeg."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self._gen = imageio_ffmpeg.write_frames(
            str(path), size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
            quality=7, macro_block_size=2, ffmpeg_log_level="error",
        )
        self._gen.send(None)  # start ffmpeg

    def write(self, frame: np.ndarray) -> None:
        self._gen.send(np.ascontiguousarray(frame))

    def close(self) -> None:
        self._gen.close()


@dataclass
class VideoStats:
    frames_processed: int = 0
    frames_skipped: int = 0  # live sources only: frames dropped to stay current
    frames_with_people: int = 0
    max_people_in_frame: int = 0
    unique_people: int | None = None  # only when tracking
    avg_fps: float = 0.0
    output_video: Path | None = None
    log_csv: Path | None = None
    boxes_csv: Path | None = None


def run_video(
    source: str | int,
    detector: PersonDetector,
    *,
    track: bool = False,
    show: bool = True,
    show_conf: bool = False,
    out_dir: Path | None = None,
    simulate_live: bool = False,
    max_frames: int | None = None,
    on_frame: Callable[[int, np.ndarray, Detections], None] | None = None,
    progress: bool = True,
    stop_event: threading.Event | None = None,
) -> VideoStats:
    """Detect (and optionally track) people in every frame of a video, webcam or stream.

    track:         give each person an ID across frames. Off by default: on an RTX 3050 it drops speed
                   from ~37 to ~22 FPS, and on tiny drone-view people the IDs often change
                   (one person can get several IDs), so ID counts overstate the number of people.
    show_conf:     write each detection's confidence above its box.
    out_dir:       save the annotated video (.mp4), a per-frame log (_log.csv) and every box with its
                   confidence (_boxes.csv) here. None = don't save.
    simulate_live: play a video file at real speed and skip frames like a live camera would.
    on_frame:      optional function called with (frame_index, annotated_frame, detections) for each frame.
    stop_event:    set it from another thread to stop early (the web page's Stop button uses this).
    """
    source = parse_source(source)
    cap = open_capture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if src_fps and 1 <= src_fps <= 240 else 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_live_source(source) else 0
    live = is_live_source(source) or simulate_live
    reader = None
    if live:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        reader = LatestFrameReader(cap, simulate_fps=src_fps if not is_live_source(source) else None)

    stats = VideoStats()
    label = source_label(source)
    writer, csv_file, csv_writer, boxes_file, boxes_writer = None, None, None, None, None
    pending: list[np.ndarray] = []  # live: first frames, kept until the real FPS is known
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        stats.output_video = out_dir / f"{label}_detected.mp4"
        stats.log_csv = out_dir / f"{label}_log.csv"
        stats.boxes_csv = out_dir / f"{label}_boxes.csv"
        csv_file = open(stats.log_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["frame", "time_s", "people_in_view", "unique_so_far", "alert", "fps"])
        boxes_file = open(stats.boxes_csv, "w", newline="", encoding="utf-8")
        boxes_writer = csv.writer(boxes_file)
        boxes_writer.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "confidence", "track_id"])

    if show:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    detector.reset_tracker()
    unique_ids: set[int] = set()
    last_seen_t: float | None = None
    fps_ema, prev_t, start_t, last_print = 0.0, None, time.perf_counter(), 0.0
    first_done_t = None  # speed is measured from here, so start-up time doesn't count
    last_index = -1

    try:
        while True:
            if reader is not None:
                index, frame = reader.get(last_index, stop_event.is_set if stop_event is not None else None)
                if frame is None:
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                index = last_index + 1
            last_index = index

            dets = detector.track(frame) if track else detector.detect(frame)
            now = time.perf_counter()
            people = len(dets)

            # Alert stays on briefly after the last detection, so it doesn't flicker.
            # Files use video time; live sources use real time.
            t = (now - start_t) if live else index / src_fps
            if people:
                last_seen_t = t
            alert = last_seen_t is not None and (t - last_seen_t) <= ALERT_HOLD_SECONDS

            if track:
                unique_ids.update(int(i) for i in dets.ids if i >= 0)
            if prev_t is not None:
                inst = 1.0 / max(now - prev_t, 1e-6)
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            prev_t = now
            if first_done_t is None:
                first_done_t = now

            annotated = draw_status(draw_detections(frame, dets, show_conf), people, alert, fps=fps_ema or None)

            stats.frames_processed += 1
            stats.frames_with_people += bool(people)
            stats.max_people_in_frame = max(stats.max_people_in_frame, people)

            if out_dir is not None:
                csv_writer.writerow([index, f"{t:.3f}", people, len(unique_ids) if track else "", int(alert), f"{fps_ema:.1f}"])
                for j, (x1, y1, x2, y2) in enumerate(dets.boxes):
                    tid = int(dets.ids[j]) if dets.ids is not None else ""
                    boxes_writer.writerow([index, f"{t:.3f}", f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}",
                                           f"{dets.scores[j]:.3f}", tid])
                if writer is None:
                    if not live:
                        writer = Mp4Writer(stats.output_video, src_fps, (frame.shape[1], frame.shape[0]))
                    else:
                        pending.append(annotated)
                        if len(pending) >= 30:  # now we know how fast we really process frames
                            fps_out = max(1.0, min(src_fps, stats.frames_processed / (now - start_t)))
                            writer = Mp4Writer(stats.output_video, fps_out, (frame.shape[1], frame.shape[0]))
                            for f in pending:
                                writer.write(f)
                            pending.clear()
                if writer is not None:
                    writer.write(annotated)

            if on_frame is not None:
                on_frame(index, annotated, dets)

            if show:
                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if progress and not show and now - last_print > 3:
                done = f"{index + 1}/{total_frames}" if total_frames else f"{index + 1}"
                print(f"  frame {done}  people now: {people}  {fps_ema:.0f} FPS", flush=True)
                last_print = now

            if max_frames is not None and stats.frames_processed >= max_frames:
                break
            if stop_event is not None and stop_event.is_set():
                break
    finally:
        if reader is not None:
            reader.stop()
            reader.thread.join(timeout=2)  # the reader thread releases the camera or stream itself
            stats.frames_skipped = max(0, reader.frames_read - stats.frames_processed)
        else:
            cap.release()
        if out_dir is not None:
            if writer is None and pending:  # short live run: fewer than 30 frames
                fps_out = max(1.0, min(src_fps, stats.frames_processed / max(time.perf_counter() - start_t, 1e-6)))
                writer = Mp4Writer(stats.output_video, fps_out, (pending[0].shape[1], pending[0].shape[0]))
                for f in pending:
                    writer.write(f)
            if writer is not None:
                writer.close()
            csv_file.close()
            boxes_file.close()
        if show:
            cv2.destroyAllWindows()

    if first_done_t is not None and stats.frames_processed > 1 and prev_t > first_done_t:
        stats.avg_fps = (stats.frames_processed - 1) / (prev_t - first_done_t)
    stats.unique_people = len(unique_ids) if track else None
    return stats
