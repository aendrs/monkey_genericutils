import os
import tempfile
import unittest

from tests._optional_stubs import ensure_optional_deps

ensure_optional_deps()

from monkey_genericutils import annotations


class TestAnnotations(unittest.TestCase):
    def test_parse_boris_sources(self):
        self.assertEqual(
            annotations.parse_boris_sources("player #1: /data/a.mp4; player #2: /data/b.mp4;"),
            ["/data/a.mp4", "/data/b.mp4"],
        )
        self.assertEqual(
            annotations.parse_boris_sources(r"player #1: C:\videos\cam0.mp4"),
            [r"C:\videos\cam0.mp4"],
        )
        self.assertEqual(annotations.parse_boris_sources(None), [])
        self.assertEqual(annotations.parse_boris_sources(float("nan")), [])

    def test_read_boris_csv_full_and_simplified(self):
        with tempfile.TemporaryDirectory() as tmp:
            full_csv = os.path.join(tmp, "boris_full.csv")
            with open(full_csv, "w") as f:
                f.write(
                    "Behavior,Behavior type,Start (s),Stop (s),Duration (s),Source\n"
                    "Feeding,STATE,10.0,25.0,15.0,player #1: /v/cam0.mp4;player #2: /v/cam1.mp4;\n"
                    "Feeding,STATE,30.0,30.5,0.5,player #1: /v/cam0.mp4\n"
                    "Vocalize,POINT,40.0,40.0,0.0,player #1: /v/cam0.mp4\n"
                    "Resting,STATE,50.0,70.0,20.0,player #1: /v/cam0.mp4\n"
                )

            df = annotations.read_boris_csv(
                full_csv, behaviors=["Feeding", "Vocalize"], state_only=True, min_duration=1.0
            )
            self.assertEqual(list(df.columns), ["behavior", "start", "stop", "duration", "sources"])
            self.assertEqual(len(df), 1)
            self.assertEqual(df.iloc[0]["behavior"], "Feeding")
            self.assertAlmostEqual(df.iloc[0]["start"], 10.0)
            self.assertAlmostEqual(df.iloc[0]["stop"], 25.0)
            self.assertAlmostEqual(df.iloc[0]["duration"], 15.0)
            self.assertEqual(df.iloc[0]["sources"], ["/v/cam0.mp4", "/v/cam1.mp4"])

            simple_csv = os.path.join(tmp, "simple.csv")
            with open(simple_csv, "w") as f:
                f.write("Behavior,Start time,Stop time\nGrooming,00:00:05.000,00:00:20.000\n")
            df_simple = annotations.read_boris_csv(simple_csv)
            self.assertEqual(len(df_simple), 1)
            self.assertAlmostEqual(df_simple.iloc[0]["duration"], 15.0)
            self.assertEqual(df_simple.iloc[0]["sources"], [])

            df_empty = annotations.read_boris_csv(full_csv, behaviors=["NonExistent"])
            self.assertTrue(df_empty.empty)
            self.assertEqual(list(df_empty.columns), ["behavior", "start", "stop", "duration", "sources"])

            bad_csv = os.path.join(tmp, "bad.csv")
            with open(bad_csv, "w") as f:
                f.write("Behavior,Foo\nFeeding,1\n")
            with self.assertRaises(ValueError):
                annotations.read_boris_csv(bad_csv)


if __name__ == "__main__":
    unittest.main()
