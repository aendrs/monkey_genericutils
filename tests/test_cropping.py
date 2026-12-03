import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests._optional_stubs import ensure_optional_deps

ensure_optional_deps()

from monkey_genericutils import cropping


class TestCropping(unittest.TestCase):
    def test_find_latest_yolo_labels_dir_natural_sort(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "unrelated"))
            os.makedirs(os.path.join(tmp, "exp2", "labels"))
            os.makedirs(os.path.join(tmp, "exp10", "labels"))
            os.makedirs(os.path.join(tmp, "exp9", "labels"))
            self.assertEqual(
                cropping._find_latest_yolo_labels_dir(tmp),
                os.path.join(tmp, "exp10", "labels"),
            )

        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                cropping._find_latest_yolo_labels_dir(empty)

    def test_smooth_coords_filters(self):
        coords = np.linspace(0.2, 0.8, 60).reshape(10, 6)
        for ft in ("median", "gaussian", "uniform", "mean", None):
            out = cropping._smooth_coords(coords, ft, 3)
            self.assertEqual(out.shape, coords.shape)
        with self.assertRaises(ValueError):
            cropping._smooth_coords(coords, "invalid", 3)

    def test_crop_frame_edge_cases(self):
        odd_frame = np.zeros((201, 101, 3), dtype=np.uint8)
        self.assertEqual(
            cropping.crop_frame(odd_frame, np.array([0.2, 0.4, 0.8, 0.6, 0.5, 0.5])).shape,
            (101, 101, 3),
        )
        self.assertEqual(
            cropping.crop_frame(odd_frame, np.array([-0.1, -0.2, 1.1, 1.2, 0.5, 1.3])).shape,
            (101, 101, 3),
        )
        landscape = np.zeros((100, 160, 3), dtype=np.uint8)
        self.assertEqual(
            cropping.crop_frame(landscape, np.array([0.2, 0.2, 0.8, 0.8, 0.5, 0.5])).shape,
            (160, 160, 3),
        )

    def test_crop_transformed_video_loops(self):
        with tempfile.TemporaryDirectory() as tmp:
            labels = os.path.join(tmp, "exp1", "labels")
            os.makedirs(labels)
            with open(os.path.join(labels, "vid_1.txt"), "w") as f:
                f.write("0 0.5 0.5 0.2 0.2\n")
            src = os.path.join(tmp, "vid.mp4")
            open(src, "wb").close()

            frames = [np.zeros((200, 100, 3), dtype=np.uint8) for _ in range(4)]

            class FakeCap:
                def __init__(self, path):
                    self.idx = 0
                    self.released = False
                    self.reads = 0

                def isOpened(self):
                    return True

                def get(self, prop):
                    if prop == cropping.cv2.CAP_PROP_FRAME_COUNT:
                        return 3
                    if prop == cropping.cv2.CAP_PROP_FRAME_WIDTH:
                        return 100
                    if prop == cropping.cv2.CAP_PROP_FRAME_HEIGHT:
                        return 200
                    if prop == cropping.cv2.CAP_PROP_FPS:
                        return 30.0
                    return self.idx * 33.3

                def read(self):
                    self.reads += 1
                    if self.idx < len(frames):
                        f = frames[self.idx]
                        self.idx += 1
                        return True, f
                    return False, None

                def release(self):
                    self.released = True

            writer_fps = []

            class FakeWriter:
                def __init__(self, path, fourcc, fps, size):
                    writer_fps.append(fps)

                def write(self, frame):
                    pass

                def release(self):
                    pass

            class FakeGear:
                def __init__(self, source=None, stabilize=False, **kwargs):
                    self.idx = 0

                def start(self):
                    return self

                def read(self):
                    if self.idx < len(frames):
                        f = frames[self.idx]
                        self.idx += 1
                        return f
                    return None

                def stop(self):
                    pass

            caps = []

            def cap_factory(path):
                c = FakeCap(path)
                caps.append(c)
                return c

            with mock.patch.object(cropping.cv2, "VideoCapture", side_effect=cap_factory), \
                 mock.patch.object(cropping.cv2, "VideoWriter", side_effect=FakeWriter), \
                 mock.patch.object(cropping, "VideoGear", side_effect=FakeGear):
                out1 = cropping.crop_transformed_video(
                    tmp, src, stride=1, filter_type="median", filter_windoworsigma=5, overwrite=True
                )
                self.assertTrue(out1.endswith("vid_CROP.mp4"))
                self.assertEqual(writer_fps[-1], 30.0)

                out2 = cropping.crop_transformed_video_stabilize(
                    tmp, src, stride=1, filter_type="uniform", filter_windoworsigma=3, overwrite=True
                )
                self.assertTrue(out2.endswith("vid_CROP.mp4"))
                self.assertEqual(caps[-1].reads, 0)
                self.assertTrue(caps[-1].released)


if __name__ == "__main__":
    unittest.main()
