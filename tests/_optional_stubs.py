"""Lightweight stubs for optional video dependencies when absent in test envs."""

import importlib.util
import sys
import types
from unittest import mock

import numpy as np


def ensure_optional_deps():
    """Install minimal stubs for cv2, progressbar, and vidgear if not installed."""
    if "progressbar" not in sys.modules and importlib.util.find_spec("progressbar") is None:
        pb = types.ModuleType("progressbar")

        def progressbar_iter(it):
            return it

        class ProgressBar:
            def __init__(self, max_value=1, redirect_stdout=True):
                self.max_value = max_value
                self.finished = False

            def update(self, val):
                if val > self.max_value:
                    raise ValueError(f"val {val} > max_value {self.max_value}")

            def finish(self):
                self.finished = True

        pb.progressbar = progressbar_iter
        pb.ProgressBar = ProgressBar
        sys.modules["progressbar"] = pb

    if "cv2" not in sys.modules and importlib.util.find_spec("cv2") is None:
        cv2 = types.ModuleType("cv2")
        cv2.CAP_PROP_POS_MSEC = 0
        cv2.CAP_PROP_FRAME_WIDTH = 3
        cv2.CAP_PROP_FRAME_HEIGHT = 4
        cv2.CAP_PROP_FPS = 5
        cv2.CAP_PROP_FRAME_COUNT = 7
        cv2.FONT_HERSHEY_COMPLEX = 3
        cv2.LINE_AA = 16
        cv2.VideoWriter_fourcc = lambda *args: 0

        def fake_resize(img, dsize):
            w, h = dsize
            if img.ndim == 3:
                return np.zeros((h, w, img.shape[2]), dtype=img.dtype)
            return np.zeros((h, w), dtype=img.dtype)

        cv2.resize = fake_resize
        cv2.filter2D = lambda img, ddepth, kernel: img
        cv2.putText = lambda img, *args, **kwargs: img
        cv2.VideoCapture = mock.MagicMock()
        cv2.VideoWriter = mock.MagicMock()
        sys.modules["cv2"] = cv2

    if "vidgear" not in sys.modules and importlib.util.find_spec("vidgear") is None:
        vidgear = types.ModuleType("vidgear")
        gears = types.ModuleType("vidgear.gears")
        stabilizer = types.ModuleType("vidgear.gears.stabilizer")

        class FakeStabilizer:
            def __init__(self, **kwargs):
                pass

            def stabilize(self, frame):
                return frame

        class FakeVideoGear:
            def __init__(self, source=None, stabilize=False, **kwargs):
                self.frames = []

            def start(self):
                return self

            def read(self):
                return self.frames.pop(0) if self.frames else None

            def stop(self):
                pass

        stabilizer.Stabilizer = FakeStabilizer
        gears.VideoGear = FakeVideoGear
        gears.stabilizer = stabilizer
        vidgear.gears = gears
        sys.modules["vidgear"] = vidgear
        sys.modules["vidgear.gears"] = gears
        sys.modules["vidgear.gears.stabilizer"] = stabilizer
