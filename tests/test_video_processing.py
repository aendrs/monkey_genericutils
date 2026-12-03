import os
import tempfile
import unittest
from unittest import mock

from tests._optional_stubs import ensure_optional_deps

ensure_optional_deps()

from monkey_genericutils import video_processing


class TestVideoProcessing(unittest.TestCase):
    def test_cut_video_clip_ffmpeg_args_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            vid = os.path.join(tmp, "my video.mp4")
            open(vid, "wb").close()
            out_clip = os.path.join(tmp, "my clip.mp4")

            with mock.patch("subprocess.run") as mrun:
                video_processing.cut_video_clip(vid, out_clip, "00:00:01.000", "00:00:05.000", overwrite=True)
                cmd = mrun.call_args[0][0]
                self.assertIsInstance(cmd, list)
                self.assertIn("-y", cmd)
                self.assertIn(vid, cmd)
                self.assertIn(out_clip, cmd)
                self.assertTrue(mrun.call_args[1]["check"])

            with self.assertRaises(FileNotFoundError):
                video_processing.cut_video_clip(
                    os.path.join(tmp, "missing.mp4"), out_clip, "00:00:00.000", "00:00:01.000"
                )

    def test_generate_video_dataset_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "Feeding"))
            os.makedirs(os.path.join(tmp, "Unrelated"))
            open(os.path.join(tmp, "Feeding", "a.mp4"), "wb").close()
            open(os.path.join(tmp, "Feeding", ".DS_Store"), "wb").close()
            open(os.path.join(tmp, "Unrelated", "b.mp4"), "wb").close()
            ds_out = os.path.join(tmp, "dataset.txt")

            video_processing.generate_video_dataset_file(tmp, ds_out, classdir={"Feeding": 0})
            with open(ds_out) as f:
                lines = f.read().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertTrue(lines[0].endswith("a.mp4 0"))


if __name__ == "__main__":
    unittest.main()
