"""Live view for the web page: runs detection on a camera, stream or video file in a background thread.

The page shows the newest frame as an MJPEG stream (a series of JPEG pictures over one connection),
which browsers play like a video with very little delay.
Only one live session runs at a time: there is one GPU and usually one camera.
"""

import asyncio
import itertools
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from human_detect import Detections, PersonDetector, run_video
from human_detect.config import ALERT_HOLD_SECONDS
from human_detect.video_infer import STREAM_PREFIXES

DISPLAY_MAX_WIDTH = 1280  # frames sent to the browser are shrunk to this width; saved files keep full size
JPEG_QUALITY = 80
FINISHED = ("ended", "stopped", "error")

_ids = itertools.count(1)


def describe_source(source: str | int) -> str:
    """Short name for the status line. Hides any user name or password in a stream address."""
    if isinstance(source, int):
        return f"camera {source}"
    if str(source).lower().startswith(STREAM_PREFIXES):
        parts = urlsplit(str(source))
        host = parts.hostname or ""
        if parts.port:
            host += f":{parts.port}"
        return urlunsplit((parts.scheme, host, parts.path, "", ""))
    return Path(source).name


@dataclass
class LiveStatus:
    """A copy of the session's numbers, safe to read from the page while detection keeps running."""

    session_id: int
    source: str
    state: str  # connecting, live, ended (the video finished), stopped (Stop pressed), error
    error: str | None
    people_now: int
    alert: bool
    fps: float
    frames: int
    frames_with_people: int
    max_people: int
    saved: list[Path]
    out_dir: Path | None
    recording: Path | None


class LiveSession:
    def __init__(
        self,
        source: str | int,
        detector: PersonDetector,
        *,
        out_dir: Path | None,
        save_people_frames: bool,
        save_every_s: float,
        record: bool,
        simulate_live: bool,
        show_conf: bool,
    ):
        self.id = next(_ids)
        self.source = source
        self.detector = detector
        self.out_dir = out_dir
        self.save_people_frames = save_people_frames and out_dir is not None
        self.save_every_s = save_every_s
        self.record = record and out_dir is not None
        self.simulate_live = simulate_live
        self.show_conf = show_conf

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._state = "connecting"
        self._error: str | None = None
        self._jpeg: bytes | None = None  # newest frame for the browser
        self._jpeg_seq = 0
        self._latest: tuple[int, np.ndarray] | None = None  # newest full-size annotated frame
        self._people_now = 0
        self._last_seen: float | None = None
        self._alert = False
        self._fps = 0.0
        self._prev_t: float | None = None
        self._frames = 0
        self._frames_with_people = 0
        self._max_people = 0
        self._saved: list[Path] = []
        self._last_auto_save: float | None = None
        self._recording: Path | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"live-{self.id}")

    # ---- running ---------------------------------------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    def _run(self) -> None:
        try:
            stats = run_video(
                self.source,
                self.detector,
                show=False,
                show_conf=self.show_conf,
                out_dir=self.out_dir if self.record else None,
                simulate_live=self.simulate_live,
                on_frame=self._on_frame,
                progress=False,
                stop_event=self._stop,
            )
            state, error = ("stopped" if self._stop.is_set() else "ended"), None
            if stats.output_video is not None and stats.frames_processed:
                self._recording = stats.output_video
        except Exception as exc:  # shown on the page instead of crashing the server
            state, error = "error", str(exc)
        with self._lock:
            if state != "error" and self._frames == 0 and not self._stop.is_set():
                state, error = "error", "The source opened but sent no pictures."
            self._state, self._error = state, error

    def _on_frame(self, index: int, annotated: np.ndarray, dets: Detections) -> None:
        now = time.perf_counter()
        people = len(dets)

        h, w = annotated.shape[:2]
        view = annotated
        if w > DISPLAY_MAX_WIDTH:
            view = cv2.resize(annotated, (DISPLAY_MAX_WIDTH, round(h * DISPLAY_MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

        with self._lock:
            self._state = "live"
            if ok:
                self._jpeg, self._jpeg_seq = buf.tobytes(), self._jpeg_seq + 1
            self._latest = (index, annotated)
            self._people_now = people
            if people:
                self._last_seen = now
            self._alert = self._last_seen is not None and now - self._last_seen <= ALERT_HOLD_SECONDS
            if self._prev_t is not None:
                inst = 1.0 / max(now - self._prev_t, 1e-6)
                self._fps = inst if self._fps == 0 else 0.9 * self._fps + 0.1 * inst
            self._prev_t = now
            self._frames += 1
            self._frames_with_people += bool(people)
            self._max_people = max(self._max_people, people)

        if people and self.save_people_frames and (
            self._last_auto_save is None or now - self._last_auto_save >= self.save_every_s
        ):
            self._last_auto_save = now
            self._save(annotated, f"frame{index:06d}_{people}{'person' if people == 1 else 'people'}")

    # ---- saving ----------------------------------------------------------------------------------

    def _save(self, frame: np.ndarray, name: str) -> Path | None:
        folder = self.out_dir / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{time.strftime('%H%M%S')}_{name}.jpg"
        if not cv2.imwrite(str(path), frame):
            return None
        with self._lock:
            self._saved.append(path)
        return path

    def snapshot(self) -> Path | None:
        """Save the newest frame now, with or without people in it."""
        with self._lock:
            latest = self._latest
        if latest is None or self.out_dir is None:
            return None
        index, frame = latest
        return self._save(frame, f"frame{index:06d}_snapshot")

    # ---- reading, for the page -------------------------------------------------------------------

    def status(self) -> LiveStatus:
        with self._lock:
            return LiveStatus(
                session_id=self.id,
                source=describe_source(self.source),
                state=self._state,
                error=self._error,
                people_now=self._people_now if self._state == "live" else 0,
                alert=self._alert and self._state == "live",
                fps=self._fps,
                frames=self._frames,
                frames_with_people=self._frames_with_people,
                max_people=self._max_people,
                saved=list(self._saved),
                out_dir=self.out_dir,
                recording=self._recording,
            )

    async def mjpeg(self):
        """Yield each new frame as one part of an MJPEG stream, until the session finishes."""
        sent = 0
        while True:
            with self._lock:
                seq, jpeg, state = self._jpeg_seq, self._jpeg, self._state
            if jpeg is not None and seq != sent:
                sent = seq
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            elif state in FINISHED:
                return
            else:
                await asyncio.sleep(0.01)


# ---- the one running session ---------------------------------------------------------------------

_current: LiveSession | None = None
_manager_lock = threading.Lock()


def start_session(source: str | int, detector: PersonDetector, **options) -> LiveSession:
    """Stop any running session, then start a new one."""
    global _current
    with _manager_lock:
        if _current is not None:
            _current.stop()
        _current = LiveSession(source, detector, **options)
        _current.start()
        return _current


def current_session() -> LiveSession | None:
    return _current


def stop_session() -> None:
    with _manager_lock:
        if _current is not None:
            _current.stop()
