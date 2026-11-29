"""Run from the aerolab folder:  python -m unittest -v"""
import math
import unittest

import numpy as np

from core.aero import G0, best_glide, compute_flight_state, isa_atmosphere
from core.flight import level_flight
from core.performance import (performance_sweep, service_ceiling,
                              thrust_available, vn_envelope)
from data.aircraft import AIRCRAFT


class Atmosphere(unittest.TestCase):
    def check(self, h, t, p, rho):
        """Compare with U.S. Standard Atmosphere 1976 table values."""
        a = isa_atmosphere(h)
        self.assertAlmostEqual(a.temperature_k, t, delta=0.2)
        self.assertAlmostEqual(a.pressure_pa / p, 1, delta=0.005)
        self.assertAlmostEqual(a.density / rho, 1, delta=0.005)

    def test_sea_level(self):
        self.check(0, 288.15, 101325, 1.2250)

    def test_5km(self):
        # table values at 5 km geopotential altitude
        self.check(5000, 255.65, 54020, 0.7361)

    def test_11km(self):
        self.check(11000, 216.65, 22632, 0.3639)

    def test_15km(self):
        self.check(15000, 216.65, 12045, 0.1937)


class Aerodynamics(unittest.TestCase):
    def test_forces_scale_with_speed_squared(self):
        ac = AIRCRAFT["F-16 Fighting Falcon"]
        a = compute_flight_state(ac, 100, 0, 5, 27.9)
        b = compute_flight_state(ac, 200, 0, 5, 27.9)
        self.assertAlmostEqual(b.lift_n / a.lift_n, 4)
        self.assertAlmostEqual(b.drag_n / a.drag_n, 4)

    def test_hand_calculation(self):
        # F-16 entry at 5 deg: CL = 0.10 + 0.06*5 = 0.40
        ac = AIRCRAFT["F-16 Fighting Falcon"]
        r = compute_flight_state(ac, 100, 0, 5, 27.9)
        self.assertAlmostEqual(r.cl, 0.40)
        self.assertAlmostEqual(r.lift_n, 0.5 * 1.225 * 100**2 * 27.9 * 0.40, delta=5)

    def test_level_flight_lift_equals_weight(self):
        ac = AIRCRAFT["F-15 Eagle"]
        lf = level_flight(ac, 20000, 200, 3000, 56.5)
        r = compute_flight_state(ac, 200, 3000, lf.alpha_required_deg, 56.5)
        self.assertAlmostEqual(r.lift_n, 20000 * G0, delta=1)

    def test_best_glide_is_the_maximum(self):
        for ac in AIRCRAFT.values():
            cl, ld = best_glide(ac)
            grid = np.linspace(0.05, 1.5, 2000)
            self.assertAlmostEqual((grid / (ac.cd0 + ac.k * grid**2)).max(), ld, places=3)


class Performance(unittest.TestCase):
    def setUp(self):
        self.ac = AIRCRAFT["F-16 Fighting Falcon"]

    def test_thrust(self):
        self.assertAlmostEqual(thrust_available(self.ac, 0), self.ac.thrust_mil_kn * 1000)
        self.assertLess(thrust_available(self.ac, 10000), thrust_available(self.ac, 0))
        self.assertGreater(thrust_available(self.ac, 0, True), thrust_available(self.ac, 0))

    def test_sustained_turn_balances_thrust_and_drag(self):
        s = performance_sweep(self.ac, 12000, 3000, 27.9)
        a = isa_atmosphere(3000)
        free = (s["n_sust"] > 1) & (s["n_sust"] < self.ac.n_max - 0.01)
        q = 0.5 * a.density * s["v"]**2
        cl = s["n_sust"] * 12000 * G0 / (q * 27.9)
        drag = q * 27.9 * (self.ac.cd0 + self.ac.k * cl**2)
        lift_free = free & (cl < 1.599)
        self.assertTrue(lift_free.any())
        np.testing.assert_allclose(drag[lift_free], s["thrust"][lift_free])

    def test_corner_speed(self):
        e = vn_envelope(self.ac, 12000, 0, 27.9)
        self.assertAlmostEqual(e["v_corner"] / e["v_stall"], math.sqrt(self.ac.n_max))

    def test_afterburner_raises_ceiling(self):
        dry = service_ceiling(self.ac, 12000, 27.9)[0]
        wet = service_ceiling(self.ac, 12000, 27.9, True)[0]
        self.assertGreaterEqual(wet, dry)


if __name__ == "__main__":
    unittest.main()
