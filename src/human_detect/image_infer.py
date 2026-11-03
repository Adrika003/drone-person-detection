"""Run person detection on photos."""

from pathlib import Path

import numpy as np

from .detector import Detections, PersonDetector
from .draw import draw_detections, draw_status

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def annotate_image(detector: PersonDetector, image: np.ndarray, show_conf: bool = False) -> tuple[np.ndarray, Detections]:
    """Find people in one BGR image. Returns (image with boxes and status bar, detections)."""
    dets = detector.detect(image)
    return draw_status(draw_detections(image, dets, show_conf), len(dets), alert=len(dets) > 0), dets


def list_images(path: Path) -> list[Path]:
    """A single image file, or all images directly inside a folder."""
    if path.is_file():
        return [path] if path.suffix.lower() in IMAGE_EXTS else []
    return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
