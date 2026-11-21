"""Extra training augmentation: turn some training photos black-and-white.

The drone camera may give black-and-white footage. If the model only ever sees colour photos while training,
it does a little worse on black-and-white ones (tested: recall 0.391 vs 0.413 on drone photos).
Showing it a share of grey copies during training teaches it not to rely on colour.
"""

import random

import cv2


class RandomGray:
    """Turn the training image grey with probability p (it keeps 3 channels, so the model input is unchanged)."""

    def __init__(self, p: float = 0.25) -> None:
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if random.random() < self.p:
            gray = cv2.cvtColor(labels["img"], cv2.COLOR_BGR2GRAY)
            labels["img"] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return labels


def add_gray_to_training(p: float) -> None:
    """Make every Ultralytics training dataset built after this call include RandomGray(p).

    It goes just before the final step that turns the image into a tensor. Validation photos are not changed,
    so scores stay comparable with earlier runs.
    """
    from ultralytics.data.dataset import YOLODataset

    original = YOLODataset.build_transforms
    if getattr(original, "_adds_gray", False):
        return

    def build_transforms(self, hyp=None):
        transforms = original(self, hyp)
        if self.augment and p > 0:
            transforms.insert(len(transforms.transforms) - 1, RandomGray(p))
        return transforms

    build_transforms._adds_gray = True
    YOLODataset.build_transforms = build_transforms
