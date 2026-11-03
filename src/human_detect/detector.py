"""Load the YOLO model once and find people in single frames."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from .config import DEFAULT_CONF, DEFAULT_IMGSZ, DEFAULT_MODEL, TRACKER

PERSON_CLASS_ID = 0  # "person" in our model and in COCO-pretrained models


@dataclass
class Detections:
    """People found in one frame."""

    boxes: np.ndarray  # shape (N, 4): x1, y1, x2, y2 in pixels
    scores: np.ndarray  # shape (N,): confidence 0-1
    ids: np.ndarray | None = None  # shape (N,): track IDs, or None when not tracking

    def __len__(self) -> int:
        return len(self.boxes)


class PersonDetector:
    """Wraps a YOLO model. Use detect() for photos, track() for consecutive video frames."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        imgsz: int = DEFAULT_IMGSZ,
        conf: float = DEFAULT_CONF,
        device: int | str | None = None,
    ):
        self.model = YOLO(str(model_path))
        self.imgsz = imgsz
        self.conf = conf
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
        # The first run is slow (several seconds on the GPU while CUDA starts up). Do it now on a blank
        # picture, so a live feed doesn't skip its first seconds while the model gets ready.
        self.detect(np.zeros((720, 1280, 3), np.uint8))

    @property
    def device_name(self) -> str:
        return torch.cuda.get_device_name(0) if self.device == 0 else "CPU"

    def detect(self, frame: np.ndarray) -> Detections:
        """Find people in one image (BGR, as read by OpenCV). Each call is independent."""
        result = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, classes=[PERSON_CLASS_ID], device=self.device, verbose=False
        )[0]
        return self._to_detections(result, with_ids=False)

    def track(self, frame: np.ndarray) -> Detections:
        """Find people in the next video frame and keep the same ID on each person across frames.

        The tracker gets detections down to 10% confidence so it can keep following a person whose
        score dips for a moment, but a *new* person must reach 25% (bytetrack.yaml: new_track_thresh).
        """
        result = self.model.track(
            frame,
            imgsz=self.imgsz,
            conf=min(self.conf, 0.1),
            classes=[PERSON_CLASS_ID],
            device=self.device,
            tracker=TRACKER,
            persist=True,
            verbose=False,
        )[0]
        return self._to_detections(result, with_ids=True)

    def reset_tracker(self) -> None:
        """Forget all tracked people. Call this before starting a new, unrelated video."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            predictor.trackers = []

    def _to_detections(self, result, with_ids: bool) -> Detections:
        boxes = result.boxes
        xyxy, scores = boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()
        if not with_ids:
            return Detections(xyxy, scores)
        if boxes.id is None:
            # No confirmed tracks this frame (e.g. the very first frame): Ultralytics returns the raw
            # detections instead. Keep the confident ones, with ID -1 meaning "not tracked yet".
            keep = scores >= self.conf
            return Detections(xyxy[keep], scores[keep], np.full(int(keep.sum()), -1))
        return Detections(xyxy, scores, boxes.id.int().cpu().numpy())
