"""Draw boxes and a status bar (people count, FPS, alert) on frames."""

import cv2
import numpy as np

from .detector import Detections

BOX_COLOR = (0, 230, 0)  # green (OpenCV uses BGR order)
ALERT_COLOR = (0, 0, 220)  # red
CLEAR_COLOR = (90, 90, 90)  # grey
MIN_BOX_HEIGHT_FOR_LABEL = 28  # skip ID labels on tiny boxes so the image stays readable


def _scale(frame: np.ndarray) -> float:
    """Text and line size relative to the image, so it looks the same on small and large frames."""
    return max(frame.shape[:2]) / 1280


def _label(img: np.ndarray, text: str, x: int, y: int, s: float) -> None:
    """Small green text with a dark outline, so it stays readable on bright and dark backgrounds."""
    y = max(round(14 * s), y - round(4 * s))
    t = max(1, round(s))
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (0, 0, 0), t + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, BOX_COLOR, t, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, dets: Detections, show_conf: bool = False) -> np.ndarray:
    """Return a copy of the frame with a box around each person.

    show_conf: write the model's confidence (0-1) above each box.
    Track IDs (when tracking) are shown on boxes big enough to fit them.
    """
    out = frame.copy()
    s = _scale(frame)
    thickness = max(1, round(2 * s))
    for i, (x1, y1, x2, y2) in enumerate(dets.boxes.astype(int)):
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, thickness)
        parts = []
        if dets.ids is not None and dets.ids[i] >= 0 and (y2 - y1) >= MIN_BOX_HEIGHT_FOR_LABEL * s:
            parts.append(f"#{dets.ids[i]}")
        if show_conf:
            parts.append(f"{dets.scores[i]:.2f}")
        if parts:
            _label(out, " ".join(parts), x1, y1, s)
    return out


def draw_status(
    frame: np.ndarray,
    people_now: int,
    alert: bool,
    fps: float | None = None,
    unique_people: int | None = None,
) -> np.ndarray:
    """Draw a bar at the top: people in view, unique people so far, FPS, and the alert box."""
    s = _scale(frame)
    h_bar = max(28, round(44 * s))
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.75 * s, max(1, round(2 * s))

    # Dark, slightly see-through bar.
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], h_bar), (25, 25, 25), -1)
    frame = cv2.addWeighted(overlay, 0.75, frame, 0.25, 0)

    parts = [f"People in view: {people_now}"]
    if unique_people is not None:
        parts.append(f"Unique so far: {unique_people}")
    if fps is not None:
        parts.append(f"{fps:.0f} FPS")
    y_text = round(h_bar * 0.68)
    cv2.putText(frame, "   |   ".join(parts), (round(12 * s), y_text), font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    # Alert box on the right.
    label = "HUMAN DETECTED" if alert else "No humans"
    (tw, _), _ = cv2.getTextSize(label, font, scale, thick)
    pad = round(10 * s)
    x2 = frame.shape[1] - pad
    x1 = x2 - tw - 2 * pad
    cv2.rectangle(frame, (x1, round(5 * s)), (x2, h_bar - round(5 * s)), ALERT_COLOR if alert else CLEAR_COLOR, -1)
    cv2.putText(frame, label, (x1 + pad, y_text), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return frame
