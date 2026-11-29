"""
AeroLab - level turns, two-circle fight geometry, fuel and flight time

    turn rate   w = g sqrt(n^2 - 1) / V          radius  R = V / w
    fuel flow   = TSFC * thrust

Everything uses the app's illustrative aircraft and thrust numbers.
"""
import numpy as np

from core.aero import G0, cl_max, dynamic_pressure, isa_atmosphere
from core.performance import performance_sweep, thrust_available
from data.combat import TSFC_AB, TSFC_MIL

SUSTAINED = "Sustained (holds speed)"
MAXIMUM = "Maximum (loses energy)"


def _drag(ac, mass, atm, area, v, n):
    q = dynamic_pressure(atm.density, v)
    cl = n * mass * G0 / (q * area)
    return q * area * (ac.cd0 + ac.k * cl**2)


def turn_state(ac, mass, altitude, speed, mode=SUSTAINED, afterburner=True) -> dict:
    """One aircraft in a level turn at the given speed, or ok=False with a reason."""
    atm = isa_atmosphere(altitude)
    area, weight = ac.wing_area_m2, mass * G0
    q = dynamic_pressure(atm.density, speed)
    n_lift = q * area * cl_max(ac) / weight
    thrust = thrust_available(ac, altitude, afterburner)
    margin = thrust / (q * area) - ac.cd0
    n_thrust = q * area / weight * np.sqrt(max(margin, 0) / ac.k)
    limits = {"lift": n_lift, "structure": ac.n_max}
    if mode == SUSTAINED:
        limits["thrust"] = n_thrust
    limit = min(limits, key=limits.get)
    n = float(limits[limit])
    if n <= 1.01:
        why = "below stall speed" if limit == "lift" else "not enough thrust to turn without slowing"
        return dict(ok=False, reason=why)
    omega = G0 * np.sqrt(n**2 - 1) / speed
    ps = (thrust - _drag(ac, mass, atm, area, speed, n)) * speed / weight
    flow = (TSFC_AB if afterburner else TSFC_MIL) / 3600 / G0 * thrust
    return dict(ok=True, n=n, limit=limit, speed=float(speed), rate=float(np.degrees(omega)),
                omega=float(omega), radius=float(speed / omega), circle_time=float(2 * np.pi / omega),
                ps=float(ps), fuel_flow=float(flow), mach=float(speed / atm.speed_of_sound))


def best_speed(ac, mass, altitude, mode=SUSTAINED, afterburner=True):
    """Speed giving the highest turn rate, or None."""
    sweep = performance_sweep(ac, mass, altitude, ac.wing_area_m2, afterburner)
    found = None
    for v in sweep["v"]:
        s = turn_state(ac, mass, altitude, float(v), mode, afterburner)
        if s["ok"] and (found is None or s["rate"] > found[0]):
            found = (s["rate"], float(v))
    return None if found is None else found[1]


def two_circle(a, b, duration=None, dt=0.1, cone=10.0) -> dict:
    """
    Two aircraft meet head-on at the origin and both turn left, so each flies its
    own circle. Returns paths and the first time each nose is within `cone`
    degrees of the opponent (None if never within the time simulated).
    """
    duration = duration or 2.0 * max(a["circle_time"], b["circle_time"])
    t = np.arange(0, duration + dt / 2, dt)
    paths, headings = [], []
    for s, start in ((a, 0.0), (b, np.pi)):
        h = start + s["omega"] * t
        x = s["radius"] * (np.sin(h) - np.sin(start))
        y = -s["radius"] * (np.cos(h) - np.cos(start))
        paths.append(np.column_stack([x, y]))
        headings.append(h)
    result = dict(t=t, a=paths[0], b=paths[1], heading_a=headings[0], heading_b=headings[1])
    for key, me, other, h in (("nose_a", 0, 1, headings[0]), ("nose_b", 1, 0, headings[1])):
        line = paths[other] - paths[me]
        distance = np.linalg.norm(line, axis=1)
        cos = (np.cos(h) * line[:, 0] + np.sin(h) * line[:, 1]) / np.maximum(distance, 1e-9)
        on = (np.degrees(np.arccos(np.clip(cos, -1, 1))) <= cone) & (t > 2.0) & (distance > 50)
        result[key] = float(t[np.argmax(on)]) if on.any() else None
    return result


def cruise(ac, mass, altitude, speed, fuel_kg, reserve=0.0) -> dict:
    """Level flight on dry thrust: fuel flow, flight time and still-air range."""
    atm = isa_atmosphere(altitude)
    drag = float(_drag(ac, mass, atm, ac.wing_area_m2, speed, 1.0))
    cl = mass * G0 / (dynamic_pressure(atm.density, speed) * ac.wing_area_m2)
    if cl > cl_max(ac):
        return dict(ok=False, reason="below stall speed")
    if drag > thrust_available(ac, altitude, False):
        return dict(ok=False, reason="too fast for dry thrust")
    flow = TSFC_MIL / 3600 / G0 * drag
    seconds = fuel_kg * (1 - reserve) / flow
    return dict(ok=True, fuel_flow=float(flow), hours=float(seconds / 3600),
                range_km=float(seconds * speed / 1000))
