import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from tests._optional_stubs import ensure_optional_deps

ensure_optional_deps()

from monkey_genericutils import detection


class TestDetection(unittest.TestCase):
    def test_get_model_weights(self):
        macaque = detection.get_model_weights("macaque")
        face = detection.get_model_weights("face")
        self.assertTrue(os.path.isfile(macaque))
        self.assertTrue(os.path.isfile(face))
        self.assertNotEqual(macaque, face)
        with self.assertRaises(ValueError):
            detection.get_model_weights("unknown_model")

    def test_detected_list_stride_and_empty_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, ".DS_Store"), "w").close()
            open(os.path.join(tmp, "notes.txt"), "w").close()
            with open(os.path.join(tmp, "vid_1.txt"), "w") as f:
                f.write("0 0.5 0.4 0.2 0.2\n")
            open(os.path.join(tmp, "vid_2.txt"), "w").close()

            self.assertEqual(detection.get_detected_list(tmp), [1, 2])
            self.assertEqual(detection.fix_detected_filenames_stride(tmp, 1, "vid.mp4"), tmp)

            fixed = detection.fix_detected_filenames_stride(tmp, 3, "vid.mp4")
            self.assertEqual(detection.get_detected_list(fixed), [1, 4])

            coords = detection.get_crop_coord_list(tmp, "vid.mp4", 4)
            np.testing.assert_allclose(coords[0], coords[1])
            np.testing.assert_allclose(coords[0], coords[3])
            self.assertAlmostEqual(coords[0, 4], 0.5)
            self.assertAlmostEqual(coords[0, 5], 0.4)

    def test_macaquedetector3000_command_and_bundled_weights(self):
        with mock.patch("subprocess.run") as mrun:
            detection.macaquedetector3000("dir with spaces/detect.py", "face", 3, "out dir", "in vid.mp4")
            mrun.assert_called_once()
            cmd = mrun.call_args[0][0]
            self.assertIsInstance(cmd, list)
            self.assertEqual(cmd[0], sys.executable)
            self.assertIn(detection.get_model_weights("face"), cmd)
            self.assertIn("in vid.mp4", cmd)
            self.assertTrue(mrun.call_args[1]["check"])


if __name__ == "__main__":
    unittest.main()
