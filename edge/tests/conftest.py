import sys
from pathlib import Path

import numpy as np
import pytest

# Make edge/src importable no matter which folder pytest is started from
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import Frame, Obj  # noqa: E402


class FakeRecognizer:
    """Stands in for Recognize so tests don't need the YOLO model or a GPU.
    Returns every frame with one fixed box and records which ids it was asked about."""

    def __init__(self):
        self.seen_ids = []

    def run_async(self, frames):
        self.seen_ids.extend(f.id for f in frames)
        return [Frame(f.id, f.image, [Obj(1, 1, 5, 5, 0)]) for f in frames]


@pytest.fixture
def recognizer():
    return FakeRecognizer()


def make_image(value=0, h=48, w=64):
    """Solid-colour BGR image."""
    return np.full((h, w, 3), value, dtype=np.uint8)
