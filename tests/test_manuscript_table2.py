"""Checks that the current-manuscript Table 2 numbers reproduce.

Run with:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import reproduce_inkjet_results as r  # noqa: E402


class ManuscriptTable2(unittest.TestCase):
    def setUp(self):
        self.rows = {row["layout"]: row for row in r.load_table(r.DATA / "inkjet-table2-plate-localization.csv")}

    def _geom(self, name):
        row = self.rows[name]
        src = (float(row["source_x_mm"]), float(row["source_y_mm"]))
        m1 = (float(row["sensor1_x_mm"]), float(row["sensor1_y_mm"]))
        m2 = (float(row["sensor2_x_mm"]), float(row["sensor2_y_mm"]))
        rec = (
            float(row["recorded_dtS_us"]),
            float(row["recorded_dt1_us"]),
            float(row["recorded_dt2_us"]),
        )
        return src, m1, m2, rec, row

    def test_predicted_delays_match_table(self):
        for name in ("A", "1", "2", "3"):
            src, m1, m2, rec, row = self._geom(name)
            pred = r.predicted_delays(src, [m1, m2])
            stated = (
                float(row["predicted_dtS_us"]),
                float(row["predicted_dt1_us"]),
                float(row["predicted_dt2_us"]),
            )
            for a, b in zip(pred, stated):
                self.assertAlmostEqual(a, b, delta=0.015)

    def test_layout_A_fit(self):
        src, m1, m2, rec, row = self._geom("A")
        D, _, rms = r.fit(src, [m1, m2], rec[1:], rec[0], (0.0, -101.6))
        dist = float(np.linalg.norm(D - r.NOMINAL))
        self.assertEqual(round(D[0], 2), -1.00)
        self.assertEqual(round(D[1], 2), -100.75)
        self.assertEqual(round(dist, 2), 1.31)
        self.assertEqual(round(rms, 2), 0.10)

    def test_layout_1_fit(self):
        src, m1, m2, rec, row = self._geom("1")
        D, _, rms = r.fit(src, [m1, m2], rec[1:], rec[0], (0.0, -101.6))
        dist = float(np.linalg.norm(D - r.NOMINAL))
        self.assertEqual(round(D[0], 2), 0.50)
        self.assertEqual(round(D[1], 2), -100.25)
        self.assertEqual(round(dist, 2), 1.44)
        self.assertEqual(round(rms, 2), 0.07)

    def test_relative_error_is_approximately_one_percent(self):
        for name in ("A", "1"):
            src, m1, m2, rec, _ = self._geom(name)
            D, _, _ = r.fit(src, [m1, m2], rec[1:], rec[0], (0.0, -101.6))
            rel = float(np.linalg.norm(D - r.NOMINAL)) / 101.6 * 100
            self.assertGreaterEqual(rel, 0.5)
            self.assertLessEqual(rel, 1.5)

    def test_layouts_2_and_3_sensor2_discrepancy(self):
        for name in ("2", "3"):
            src, m1, m2, rec, _ = self._geom(name)
            pred = r.predicted_delays(src, [m1, m2])
            self.assertAlmostEqual(abs(rec[2] - pred[2]), 21.0, delta=1.0)
