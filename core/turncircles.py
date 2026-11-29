"""
AeroLab - 3D turn circles and relative geometry between two aircraft

Builds on core.turnfight. Each aircraft flies a steady level turn, so its path is
a circle and the "turn cylinder" is that circle extended downward.

    radius R = V / w          centre = position + R * (left-hand normal)
    Es = h + V^2 / (2 g)      specific energy height (m)
    AOA from the app's linear lift curve:  CL = n W / (q S)

Relative numbers (range, closure, aspect and angle-off) come from the two paths
returned by two_circle(). Heading is the maths angle from +x, counter-clockwise,
as in turnfight.two_circle.
"""
import numpy as np

from core.aero import G0, alpha_for_cl, dynamic_pressure, isa_atmosphere


def telemetry(ac, mass, altitude, state) -> dict:
    """Steady-turn readout for one aircraft (state comes from turnfight.turn_state)."""
    atm = isa_atmosphere(altitude)
    q = float(dynamic_pressure(atm.density, state["speed"]))
    cl = state["n"] * mass * G0 / (q * ac.wing_area_m2)
    return dict(
        tas=state["speed"], mach=state["mach"], n=state["n"], rate=state["rate"],
        radius=state["radius"], circle_time=state["circle_time"], cl=float(cl),
        aoa=float(alpha_for_cl(cl, ac)), ps=state["ps"], limit=state["limit"],
        energy_height=float(altitude + state["speed"] ** 2 / (2 * G0)),
        diameter=2 * state["radius"],
    )


def circle_centres(fight, a, b) -> tuple:
    """Centres of the two turn circles in the horizontal plane (from the first sample)."""
    out = []
    for key, state in (("a", a), ("b", b)):
        p, h = fight[key][0], fight[f"heading_{key}"][0]
        out.append(p + state["radius"] * np.array([-np.sin(h), np.cos(h)]))
    return out[0], out[1]


def relative_history(fight) -> dict:
    """
    Range, closure rate, angle-off and heading crossing angle for every time step.

    * angle off of X = angle between X's nose and the line to the opponent (0 = nose on).
      Aspect angle (opponent seen from X's tail) is simply 180 minus this.
    * closure = rate at which the range shrinks (negative = separating)
    * heading crossing angle = difference of the two headings, 0-180 deg
    """
    t, pa, pb = fight["t"], fight["a"], fight["b"]
    ha, hb = fight["heading_a"], fight["heading_b"]
    los = pb - pa
    rng = np.linalg.norm(los, axis=1)
    safe = np.maximum(rng, 1e-9)

    def off(h, line):
        cos = (np.cos(h) * line[:, 0] + np.sin(h) * line[:, 1]) / safe
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    angle_off_a, angle_off_b = off(ha, los), off(hb, -los)
    diff = np.abs((np.degrees(hb - ha) + 180) % 360 - 180)
    dt = t[1] - t[0] if len(t) > 1 else 1.0
    closure = -np.gradient(rng, dt)
    return dict(t=t, range=rng, closure=closure, angle_off_a=angle_off_a, angle_off_b=angle_off_b,
                crossing=diff)


def summary(fight, a, b) -> dict:
    """Headline numbers: circle separation, closest approach, first nose-on time."""
    ca, cb = circle_centres(fight, a, b)
    rel = relative_history(fight)
    i = int(np.argmin(np.where(rel["t"] > 2.0, rel["range"], np.inf)))
    return dict(
        centre_gap=float(np.linalg.norm(cb - ca)),
        radius_sum=float(a["radius"] + b["radius"]),
        overlap=float(a["radius"] + b["radius"] - np.linalg.norm(cb - ca)),
        min_range=float(rel["range"][i]), min_range_t=float(rel["t"][i]),
        turn_rate_gap=float(a["rate"] - b["rate"]),
        radius_gap=float(a["radius"] - b["radius"]),
    )


def cylinder_mesh(centre, radius, z_top, depth, n_theta=72, n_z=2):
    """Vertical cylinder surface: arrays X, Y, Z and a 0 (bottom) to 1 (top) fade value."""
    theta = np.linspace(0, 2 * np.pi, n_theta)
    z = np.linspace(z_top - depth, z_top, n_z)
    T, Z = np.meshgrid(theta, z)
    X = centre[0] + radius * np.cos(T)
    Y = centre[1] + radius * np.sin(T)
    fade = (Z - (z_top - depth)) / depth
    return X, Y, Z, fade


def ring(centre, radius, z, n=181):
    theta = np.linspace(0, 2 * np.pi, n)
    return centre[0] + radius * np.cos(theta), centre[1] + radius * np.sin(theta), np.full(n, float(z))
