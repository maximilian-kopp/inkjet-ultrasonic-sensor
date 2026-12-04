"""Checks that the helper scripts reproduce the arithmetic quoted in the
published blog posts. Run with:  python -m unittest discover -s tests
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import tof_geometry as tg  # noqa: E402
import printed_element_model as pem  # noqa: E402


class TofGeometry(unittest.TestCase):
    def test_worked_example_delays(self):
        t = tg.paths(tg.D_TRUE) / tg.U_MM_PER_US
        self.assertAlmostEqual(t[0], 50.7, delta=0.05)
        self.assertAlmostEqual(t[1], 28.3, delta=0.05)
        self.assertAlmostEqual(t[2], 8.7, delta=0.05)

    def test_solver_recovers_position(self):
        pos, ok, _ = tg.solve(tg.paths(tg.D_TRUE), guess=np.array([150.0, 100.0]))
        self.assertTrue(ok)
        self.assertLess(np.linalg.norm(pos - tg.D_TRUE), 1e-6)

    def test_geometry_factor_at_defect(self):
        self.assertAlmostEqual(tg.geometry_factor(tg.D_TRUE), 0.87, delta=0.01)

    def test_jitter(self):
        self.assertAlmostEqual(tg.timing_jitter_us(50, 1), 3.18, delta=0.01)
        self.assertAlmostEqual(tg.timing_jitter_us(50, 16), 0.2, delta=0.01)


class PrintedElement(unittest.TestCase):
    def test_capacitor_and_divider(self):
        cs = pem.capacitance(pem.SIDE)
        self.assertAlmostEqual(cs * 1e12, 380, delta=1)
        self.assertAlmostEqual(pem.divider(cs), 0.77, delta=0.005)
        self.assertAlmostEqual(pem.corner_hz(cs), 320, delta=3)
        self.assertAlmostEqual(pem.divider(pem.capacitance(5e-3)), 0.45, delta=0.005)

    def test_open_circuit_voltage_order(self):
        # Blog post quotes "about 1.1 mV"; the unrounded value of the same inputs is 1.16 mV.
        v = pem.open_circuit_voltage() * 1e3
        self.assertTrue(1.1 <= v <= 1.2)

    def test_aperture_and_acceleration(self):
        self.assertAlmostEqual(pem.aperture_factor(10e-3), 0.98, delta=0.005)
        self.assertAlmostEqual(pem.surface_acceleration() / 9.81, 10.0, delta=0.2)


if __name__ == "__main__":
    unittest.main()
