"""First test: run pretrained YOLO models and keep only the 'person' class.

The models were trained on COCO, a public dataset of everyday photos, and they
already know what a person looks like. This test shows the setup works and
compares the speed of the two nano models.

Run from the project folder:
    .venv\\Scripts\\python scripts\\baseline_test.py
"""

import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils import ASSETS  # sample images that come with Ultralytics

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "baseline"

MODEL_NAMES = ["yolo26n.pt", "yolo11n.pt"]
PERSON_CLASS_ID = 0  # in COCO, class 0 is "person"
CONFIDENCE = 0.25  # ignore detections the model is less than 25% sure about
SPEED_RUNS = 20  # repeat each image this many times to get a stable speed number


def main() -> None:
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Running on: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}\n")

    MODELS_DIR.mkdir(exist_ok=True)
    images = sorted(ASSETS.glob("*.jpg"))

    for model_name in MODEL_NAMES:
        # If the file isn't in models/ yet, Ultralytics downloads it there (about 5 MB).
        model = YOLO(str(MODELS_DIR / model_name))
        stem = Path(model_name).stem

        # Warm-up: the first run is always slow while the GPU gets ready.
        model.predict(images[0], device=device, verbose=False)

        print(f"--- {stem} ---")
        timings_ms = []
        for image in images:
            results = model.predict(
                image,
                device=device,
                classes=[PERSON_CLASS_ID],
                conf=CONFIDENCE,
                save=True,
                project=str(OUTPUT_DIR),
                name=stem,
                exist_ok=True,
                verbose=False,
            )
            people = len(results[0].boxes)
            print(f"{image.name:<12} people found: {people}")

            for _ in range(SPEED_RUNS):
                start = time.perf_counter()
                model.predict(image, device=device, classes=[PERSON_CLASS_ID], verbose=False)
                timings_ms.append((time.perf_counter() - start) * 1000)

        avg_ms = sum(timings_ms) / len(timings_ms)
        print(f"Average time per image: {avg_ms:.1f} ms (about {1000 / avg_ms:.0f} FPS)")
        print(f"Images with boxes saved to: {OUTPUT_DIR / stem}\n")


if __name__ == "__main__":
    main()
