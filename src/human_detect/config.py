"""Paths and default settings shared by every script and app in the project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
RUNS_DIR = PROJECT_ROOT / "runs"

# Our model, version 2: trained on drone photos (VisDrone) AND ground-level photos (COCO), people only.
# Finds people from above about as well as version 1 (VisDrone test mAP50 0.443 vs 0.452) and much better
# from the ground (COCO photos: finds 62% of people instead of 17%).
DEFAULT_MODEL = MODELS_DIR / "yolo26n_person_v2.pt"
# Version 1, trained on drone photos only. Kept for comparison.
DRONE_ONLY_MODEL = MODELS_DIR / "yolo26n_drone_person.pt"

# Trained at 960 px, but detecting at 1280 px finds more people in drone images
# (version 1: mAP50 0.452 vs 0.392), because small people get more pixels. Use 960 if speed matters more.
DEFAULT_IMGSZ = 1280

# Ignore detections the model is less than 25% sure about.
# Lower it to find more people (but get more false alarms); raise it for fewer false alarms.
DEFAULT_CONF = 0.25

# ByteTrack: a fast tracker that links detections across frames using position and movement only.
TRACKER = "bytetrack.yaml"

# Keep the "HUMAN DETECTED" alert on this many seconds after the last detection,
# so it doesn't flicker when a person is missed for a frame or two.
ALERT_HOLD_SECONDS = 0.5
