import datetime
import unittest
import numpy as np

from tests._optional_stubs import ensure_optional_deps

ensure_optional_deps()

from monkey_genericutils import utils


class TestUtils(unittest.TestCase):
    def test_time_conversions(self):
        self.assertEqual(utils.convert_from_ms(3661500), (0, 1, 1, 1.5))
        self.assertEqual(utils.convert_hhmmss_to_seconds("01:01:01.500"), 3661.5)
        self.assertEqual(utils.format_seconds_to_hhmmss(3661.5), "01:01:01.500")
        dt = datetime.datetime(2024, 1, 1, 0, 2, 3, 500000)
        self.assertAlmostEqual(utils.convert_datetime_format_to_seconds(dt), 123.5)

    def test_create_clip_cut_table_exact_bout(self):
        self.assertEqual(utils.create_clip_cut_table(2.0, 8.0, basetime=10), [(2.0, 8.0)])
        self.assertEqual(utils.create_clip_cut_table(10.0, 20.0, basetime=10), [(10.0, 20.0)])
        self.assertEqual(utils.create_clip_cut_table(0.0, 14.0, basetime=10), [(0.0, 14.0)])
        self.assertEqual(utils.create_clip_cut_table(0.0, 15.0, basetime=10), [(0.0, 7.5), (7.5, 15.0)])
        self.assertEqual(utils.create_clip_cut_table(0.0, 24.0, basetime=10), [(0.0, 10.0), (10.0, 24.0)])
        self.assertEqual(utils.create_clip_cut_table(0.0, 26.0, basetime=10), [(0.0, 10.0), (10.0, 18.0), (18.0, 26.0)])
        self.assertEqual(utils.create_clip_cut_table(0.0, 30.0, basetime=10), [(0.0, 10.0), (10.0, 20.0), (20.0, 30.0)])
        self.assertEqual(
            utils.create_clip_cut_table(0.0, 15.0, basetime=10, as_strings=True),
            [("00:00:00.000", "00:00:07.500"), ("00:00:07.500", "00:00:15.000")],
        )

    def test_create_clip_cut_table_grid_and_validation(self):
        self.assertEqual(utils.create_clip_cut_table(10.0, 20.0, basetime=10, align_to_grid=True), [(10, 20)])
        self.assertEqual(utils.create_clip_cut_table(12.3, 20.0, basetime=10, align_to_grid=True), [(10, 20)])
        self.assertEqual(utils.create_clip_cut_table(12.3, 20.1, basetime=10, align_to_grid=True), [(10, 20), (20, 30)])
        self.assertEqual(utils.create_clip_cut_table(20.0, 20.0, basetime=10), [])
        with self.assertRaises(ValueError):
            utils.create_clip_cut_table(0, 10, basetime=0)

    def test_pad_img_to_square(self):
        img3 = np.ones((20, 10, 3), dtype=np.uint8)
        sq3 = utils.pad_img_to_square(img3)
        self.assertEqual(sq3.shape, (20, 20, 3))
        self.assertEqual(sq3.dtype, np.uint8)

        img2 = np.ones((10, 15), dtype=np.float32)
        sq2 = utils.pad_img_to_square(img2)
        self.assertEqual(sq2.shape, (15, 15))
        self.assertEqual(sq2.dtype, np.float32)

    def test_rolling_median_and_roi(self):
        arr = np.arange(18, dtype=float).reshape(3, 6)
        out = utils.rolling_median_by_column(arr, window_size=20, output_equal_length=True)
        self.assertEqual(out.shape, (3, 6))
        np.testing.assert_allclose(out[0], np.median(arr, axis=0))

        rois = np.array([[0.3, 0.4, 0.2, 0.2], [0.7, 0.6, 0.2, 0.2]])
        x1, y1, x2, y2, center = utils.get_XY_coords_from_roi(rois)
        self.assertAlmostEqual(x1, 0.2)
        self.assertAlmostEqual(y1, 0.3)
        self.assertAlmostEqual(x2, 0.8)
        self.assertAlmostEqual(y2, 0.7)
        np.testing.assert_allclose(center, [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
