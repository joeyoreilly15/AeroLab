"""Checks for the airfoil, boundary-layer and wing solvers."""
import unittest

import numpy as np

from core.airfoil import naca4, parse_dat, properties, repanel, to_dat
from core.analysis2d import analyse, flow_field
from core.boundary_layer import march, squire_young
from core.fluids import fluid_properties
from core.inverse import design, pressure_at_stations
from core.supersonic import (SHAPES as SECTIONS, Detached, bow_shock, flow_field as shock_field, linear_theory, mach_from_nu,
                             max_deflection, normal_shock, prandtl_meyer, shock_angle, solve_airfoil)
from core.turncircles import circle_centres, relative_history, summary, telemetry
from core.turnfight import MAXIMUM, best_speed, cruise, turn_state, two_circle
from core.vlm import Wing
from core.wing_geometry import planform, surface
from data.aircraft import AIRCRAFT
from data.combat import FEATURES, FUEL_KG
from core.mesh3d import SourcePanels3D, load_mesh, prepare
from core.panel2d import PanelSolver
from core.vlm import VortexLattice, Wing
from data.aircraft import AIRCRAFT
from data.shapes import SHAPES


class Geometry(unittest.TestCase):
    def test_naca_dimensions(self):
        p = properties(repanel(naca4("2412")))
        self.assertAlmostEqual(p["thickness"], 0.12, delta=0.002)
        self.assertAlmostEqual(p["camber"], 0.02, delta=0.001)
        self.assertAlmostEqual(p["camber_x"], 0.4, delta=0.05)

    def test_bad_codes(self):
        for code in ("12", "abcd", "2400", "2012", "24123"):
            with self.assertRaises(ValueError):
                naca4(code)

    def test_dat_round_trip(self):
        pts = repanel(naca4("4415"))
        _, back = parse_dat(to_dat("x", pts))
        self.assertAlmostEqual(properties(back)["thickness"], 0.15, delta=0.002)

    def test_every_aircraft_has_a_shape(self):
        self.assertEqual(set(AIRCRAFT), set(SHAPES))


class Panel(unittest.TestCase):
    def test_symmetric_section_has_no_lift_at_zero(self):
        self.assertAlmostEqual(PanelSolver(repanel(naca4("0012"))).solve(0)["cl"], 0, places=3)

    def test_inviscid_lift(self):
        s = PanelSolver(repanel(naca4("0012"))).solve(5)
        self.assertAlmostEqual(s["cl"], 0.60, delta=0.01)       # established panel-code value
        self.assertAlmostEqual(s["cdp"], 0, delta=0.001)        # d'Alembert
        self.assertAlmostEqual(2 * s["gamma"] * s["length"].sum(), s["cl"], delta=0.01)


class BoundaryLayer(unittest.TestCase):
    def setUp(self):
        self.s = np.linspace(1e-4, 1, 400)
        self.ue = np.ones_like(self.s)

    def test_laminar_flat_plate_matches_blasius(self):
        out = march(self.s, self.ue, self.s, 1e5, 2)
        self.assertAlmostEqual(out["theta"][-1] / (0.664 / 1e5**0.5), 1, delta=0.03)

    def test_turbulent_flat_plate(self):
        out = march(self.s, self.ue, self.s, 1e7, 1e-4)
        self.assertAlmostEqual(squire_young(out, 1) / (0.074 * 1e7**-0.2), 1, delta=0.08)


class Viscous(unittest.TestCase):
    def test_naca0012_against_tunnel_data(self):
        solver = PanelSolver(repanel(naca4("0012")))
        self.assertAlmostEqual(analyse(solver, 0, 6e6)["cd"], 0.0060, delta=0.001)
        self.assertAlmostEqual(analyse(solver, 8, 6e6)["cl"], 0.87, delta=0.05)

    def test_compressibility_raises_lift(self):
        solver = PanelSolver(repanel(naca4("0012")))
        self.assertGreater(analyse(solver, 4, 6e6, 0.5)["cl"], analyse(solver, 4, 6e6)["cl"] * 1.1)


class WingTheory(unittest.TestCase):
    def test_rectangular_wing_lift_slope(self):
        # lifting-surface theory, aspect ratio 4: about 3.6 per radian
        s = VortexLattice(Wing(4, 1, 1, airfoil="0012")).solve(5)
        self.assertAlmostEqual(s["CL"] / np.radians(5), 3.6, delta=0.1)

    def test_span_efficiency(self):
        s = VortexLattice(Wing(8, 1.3, 0.55, airfoil="0012")).solve(5)
        self.assertTrue(0.95 < s["e"] <= 1.005)

    def test_symmetry(self):
        s = VortexLattice(Wing(10, 2, 1, 25, 5, -3)).solve(4)
        np.testing.assert_allclose(s["cl_local"], s["cl_local"][::-1])


class Mesh3D(unittest.TestCase):
    CUBE = "\n".join(["v 0 0 0", "v 1 0 0", "v 1 1 0", "v 0 1 0", "v 0 0 1", "v 1 0 1", "v 1 1 1", "v 0 1 1",
                      "f 1 4 3 2", "f 5 6 7 8", "f 1 2 6 5", "f 2 3 7 6", "f 3 4 8 7", "f 4 1 5 8"]).encode()

    def test_load_and_prepare(self):
        tris, info = prepare(load_mesh("cube.obj", self.CUBE))
        self.assertTrue(info["closed"])
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        self.assertAlmostEqual(np.sum(a * np.cross(b, c)) / 6, 1000, places=5)   # outward, volume kept

    def test_no_flow_through_surface(self):
        tris, _ = prepare(load_mesh("cube.obj", self.CUBE))
        solver = SourcePanels3D(tris, 5)
        leak = np.sum(solver.surface_velocity() * solver.normal, axis=1)
        self.assertLess(np.abs(leak).max(), 1e-8)

    def test_far_field_is_free_stream(self):
        tris, _ = prepare(load_mesh("cube.obj", self.CUBE))
        v, inside = SourcePanels3D(tris, 0).velocity(np.array([[-500.0, 0, 0], [0.0, 0, 0]]))
        np.testing.assert_allclose(v[0], [1, 0, 0], atol=1e-3)
        self.assertEqual(list(inside), [False, True])

    def test_bad_files_are_rejected(self):
        for name, data in (("a.stl", b"junk"), ("a.step", b""), ("a.obj", b"v 0 0 0\nf 1 2 3")):
            with self.assertRaises(ValueError):
                load_mesh(name, data)


class FlowView(unittest.TestCase):
    def test_airfoil_tilts_with_angle(self):
        pts = repanel(naca4("0012"))
        i = int(np.argmin(pts[:, 0]))
        for alpha in (-8, 0, 12):
            body = flow_field(pts, alpha, 10, 8, 3)[4]
            drop = body[i, 1] - body[0, 1]
            self.assertAlmostEqual(drop, np.sin(np.radians(alpha)), places=3)


class Fluids(unittest.TestCase):
    def test_air_at_sea_level(self):
        f = fluid_properties("Air", 101325, 288.15)
        self.assertAlmostEqual(f.density, 1.225, delta=0.001)
        self.assertAlmostEqual(f.viscosity, 1.789e-5, delta=2e-8)
        self.assertAlmostEqual(f.reynolds(50, 1) / 3.42e6, 1, delta=0.01)

    def test_water_at_20c(self):
        f = fluid_properties("Water", 101325, 293.15)
        self.assertAlmostEqual(f.density, 998.2, delta=0.3)
        self.assertAlmostEqual(f.viscosity / 1.002e-3, 1, delta=0.02)
        self.assertAlmostEqual(f.speed_of_sound, 1482, delta=2)

    def test_helium(self):
        f = fluid_properties("Helium", 101325, 273.15)
        self.assertAlmostEqual(f.density, 0.1786, delta=0.001)
        self.assertAlmostEqual(f.speed_of_sound, 972, delta=4)

    def test_impossible_states(self):
        for args in (("Water", 1000, 330), ("Water", 101325, 250), ("Air", -1, 300)):
            with self.assertRaises(ValueError):
                fluid_properties(*args)


class Inverse(unittest.TestCase):
    def test_recovers_a_known_airfoil(self):
        goal = repanel(naca4("2414"))
        upper, lower = pressure_at_stations(goal, 3)
        out = design(repanel(naca4("0012")), 3, upper, lower)
        self.assertLess(out["rms"], 0.02)
        shape = properties(repanel(out["points"]))
        self.assertAlmostEqual(shape["thickness"], 0.14, delta=0.005)
        self.assertAlmostEqual(shape["camber"], 0.02, delta=0.003)

    def test_unchanged_target_keeps_the_shape(self):
        start = repanel(naca4("2412"))
        out = design(start, 4, *pressure_at_stations(start, 4))
        self.assertLess(out["worst"], 0.05)


class Supersonic(unittest.TestCase):
    """Reference values: standard compressible-flow tables."""

    def test_oblique_shock(self):
        beta = shock_angle(2.0, np.radians(10))
        self.assertAlmostEqual(np.degrees(beta), 39.31, delta=0.02)
        self.assertAlmostEqual(normal_shock(2 * np.sin(beta))[1], 1.707, delta=0.002)
        self.assertAlmostEqual(np.degrees(max_deflection(2.0)[0]), 22.97, delta=0.02)

    def test_normal_shock(self):
        m2, p, rho = normal_shock(2.0)
        self.assertAlmostEqual(m2, 0.5774, delta=1e-3)
        self.assertAlmostEqual(p, 4.5, delta=1e-6)
        self.assertAlmostEqual(rho, 2.6667, delta=1e-3)

    def test_prandtl_meyer(self):
        self.assertAlmostEqual(np.degrees(prandtl_meyer(2.0)), 26.38, delta=0.01)
        self.assertAlmostEqual(mach_from_nu(prandtl_meyer(3.0)), 3.0, delta=1e-4)

    def test_flat_plate_near_linear_theory(self):
        r = solve_airfoil("Flat plate", 3.0, 5.0)
        cl, cd = linear_theory("Flat plate", 3.0, 5.0)
        self.assertAlmostEqual(r["cl"] / cl, 1, delta=0.03)
        self.assertAlmostEqual(r["cd"] / cd, 1, delta=0.03)

    def test_symmetry(self):
        for shape in SECTIONS:
            zero = solve_airfoil(shape, 2.5, 0.0, 0.08)
            self.assertAlmostEqual(zero["cl"], 0, delta=1e-8)
            a, b = solve_airfoil(shape, 2.5, 4.0, 0.08), solve_airfoil(shape, 2.5, -4.0, 0.08)
            self.assertAlmostEqual(a["cl"], -b["cl"], delta=1e-6)
            self.assertAlmostEqual(a["cd"], b["cd"], delta=1e-6)

    def test_detaches(self):
        with self.assertRaises(Detached):
            solve_airfoil("Diamond wedge", 1.4, 15.0, 0.2)

    def test_field(self):
        r = solve_airfoil("Diamond wedge", 2.0, 0.0, 0.1)
        f = shock_field(r, 120, 90)
        self.assertAlmostEqual(f["p"][0, 0], 1.0)
        self.assertGreater(np.nanmax(f["p"]), 1.2)
        self.assertTrue(np.allclose(f["p"], f["p"][::-1], equal_nan=True))

    def test_bow_shock(self):
        r = bow_shock(3.0)
        self.assertAlmostEqual(r["stagnation_p"], 12.06, delta=0.02)
        self.assertGreater(bow_shock(2.0)["standoff"], r["standoff"])


class TurnFight(unittest.TestCase):
    def setUp(self):
        self.jet = AIRCRAFT["F-16 Fighting Falcon"]

    def test_turn_equations(self):
        s = turn_state(self.jet, 12000, 4000, 180.0)
        self.assertTrue(s["ok"])
        omega = 9.80665 * np.sqrt(s["n"]**2 - 1) / 180
        self.assertAlmostEqual(s["rate"], np.degrees(omega), places=6)
        self.assertAlmostEqual(s["radius"] * s["omega"], 180.0, places=6)
        self.assertGreaterEqual(s["ps"], -0.5)                 # sustained: no energy lost

    def test_maximum_turn_is_tighter_and_loses_energy(self):
        v = best_speed(self.jet, 12000, 4000, MAXIMUM)
        hard = turn_state(self.jet, 12000, 4000, v, MAXIMUM)
        held = turn_state(self.jet, 12000, 4000, v)
        self.assertGreaterEqual(hard["rate"], held["rate"])
        self.assertLess(hard["ps"], 0)

    def test_circles_close(self):
        s = turn_state(self.jet, 12000, 4000, 180.0)
        f = two_circle(s, s, duration=s["circle_time"], dt=s["circle_time"] / 200)
        self.assertTrue(np.allclose(f["a"][-1], 0, atol=1e-6))
        self.assertTrue(np.allclose(f["a"], -f["b"], atol=1e-6))     # equal jets mirror each other
        self.assertEqual(f["nose_a"], f["nose_b"])

    def test_cruise_fuel(self):
        full, half = cruise(self.jet, 12000, 10000, 220, 3000), cruise(self.jet, 12000, 10000, 220, 1500)
        self.assertAlmostEqual(full["hours"], 2 * half["hours"], places=8)
        self.assertAlmostEqual(full["range_km"], full["hours"] * 220 * 3.6, places=6)
        self.assertFalse(cruise(self.jet, 12000, 10000, 60, 3000)["ok"])

    def test_every_aircraft_has_data(self):
        for name in AIRCRAFT:
            self.assertIn(name, FUEL_KG)
            self.assertIn(name, FEATURES)


class WingDrawing(unittest.TestCase):
    def test_planform_area_and_surface(self):
        wing = Wing(10, 2.0, 1.0, 20, 5, -3, "2412")
        outline = planform(wing)["outline"]
        x, y = outline[:, 0], outline[:, 1]
        area = 0.5 * abs(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
        self.assertAlmostEqual(area, wing.area, places=8)
        X, Y, Z = surface(wing, repanel(naca4("2412")))
        self.assertAlmostEqual(Y.min(), -5)
        self.assertTrue(np.allclose(X, X[::-1]) and np.allclose(Z, Z[::-1]))
        middle = X[X.shape[0] // 2]
        self.assertAlmostEqual(middle.max() - middle.min(), 2.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()


class TurnCircles3D(unittest.TestCase):
    def setUp(self):
        self.jet = AIRCRAFT["F-16 Fighting Falcon"]
        self.a = turn_state(self.jet, 12000, 4000, 180.0)
        self.b = turn_state(AIRCRAFT["F-15 Eagle"], 20000, 4000, 200.0)
        self.fight = two_circle(self.a, self.b, dt=0.1)

    def test_aircraft_stay_on_their_circle(self):
        ca, cb = circle_centres(self.fight, self.a, self.b)
        ra = np.linalg.norm(self.fight["a"] - ca, axis=1)
        rb = np.linalg.norm(self.fight["b"] - cb, axis=1)
        self.assertTrue(np.allclose(ra, self.a["radius"], rtol=1e-9))
        self.assertTrue(np.allclose(rb, self.b["radius"], rtol=1e-9))

    def test_circles_touch_after_head_on_merge(self):
        info = summary(self.fight, self.a, self.b)
        self.assertAlmostEqual(info["centre_gap"], self.a["radius"] + self.b["radius"], places=6)
        self.assertAlmostEqual(info["overlap"], 0.0, places=6)

    def test_relative_geometry_at_merge(self):
        rel = relative_history(self.fight)
        self.assertAlmostEqual(rel["range"][0], 0.0, places=6)
        self.assertAlmostEqual(rel["crossing"][0], 180.0, places=6)
        self.assertTrue(np.all((rel["angle_off_a"] >= 0) & (rel["angle_off_a"] <= 180)))

    def test_telemetry_matches_turn_state(self):
        tel = telemetry(self.jet, 12000, 4000, self.a)
        self.assertAlmostEqual(tel["radius"], self.a["radius"])
        self.assertAlmostEqual(tel["diameter"], 2 * self.a["radius"])
        self.assertAlmostEqual(tel["energy_height"], 4000 + 180.0**2 / (2 * 9.80665), places=6)
        cl_limit = self.jet.cl0 + self.jet.cl_alpha_per_deg * self.jet.alpha_stall_deg
        self.assertLessEqual(tel["cl"], cl_limit + 1e-9)
