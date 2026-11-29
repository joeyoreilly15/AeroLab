"""
AeroLab - thrust-limited performance and the V-n (maneuver) envelope

    T(h)      = T_sea_level * (rho / rho_sea_level) ^ 0.7     (illustrative lapse)
    Ps        = (T - D) * V / W                               specific excess power
    n_sust    = (q S / W) * sqrt( (T/(q S) - CD0) / k )       thrust-limited turn
    n_aero    = q S CLmax / W                                 lift-limited turn
    V_corner  = sqrt( 2 n_struct W / (rho S CLmax) )

Limits: subsonic only (up to Mach 0.8), thrust does not vary with Mach,
thrust is aligned with the flight path. All thrust values are illustrative.
"""
import math

import numpy as np

from core.aero import (G0, MACH_LIMIT, cl_max, dynamic_pressure,
                       isa_atmosphere)

THRUST_LAPSE_EXPONENT = 0.7      # illustrative
NEGATIVE_CL_FRACTION = 0.8       # assumed: |CLmin| = 0.8 * CLmax
CEILING_PS = 0.508               # m/s (100 ft/min), service-ceiling criterion
ISA_TOP_M = 20000.0


def thrust_available(aircraft, altitude_m, afterburner=False) -> float:
    """Total engine thrust in newtons."""
    sea_level = aircraft.thrust_ab_kn if afterburner else aircraft.thrust_mil_kn
    ratio = isa_atmosphere(altitude_m).density / isa_atmosphere(0).density
    return sea_level * 1000.0 * ratio ** THRUST_LAPSE_EXPONENT


def performance_sweep(aircraft, mass_kg, altitude_m, wing_area_m2,
                      afterburner=False, n=1.0, points=300) -> dict:
    """Arrays over speed, from the stall speed at load factor n up to Mach 0.8.
    Returns empty arrays if there is no flyable speed."""
    atm = isa_atmosphere(altitude_m)
    weight = mass_kg * G0
    clm = cl_max(aircraft)
    v_stall = math.sqrt(2.0 * n * weight / (atm.density * wing_area_m2 * clm))
    v_top = MACH_LIMIT * atm.speed_of_sound
    v = np.linspace(v_stall, v_top, points) if v_stall < v_top else np.array([])
    q = dynamic_pressure(atm.density, v)
    cl = n * weight / (q * wing_area_m2)
    drag = q * wing_area_m2 * (aircraft.cd0 + aircraft.k * cl ** 2)
    thrust = np.full_like(v, thrust_available(aircraft, altitude_m, afterburner))
    ps = (thrust - drag) * v / weight
    margin = thrust / (q * wing_area_m2) - aircraft.cd0
    n_thrust = q * wing_area_m2 / weight * np.sqrt(np.maximum(margin, 0.0) / aircraft.k)
    n_aero = q * wing_area_m2 * clm / weight
    n_sust = np.minimum(np.minimum(n_thrust, n_aero), aircraft.n_max)
    turn = np.degrees(G0 * np.sqrt(np.maximum(n_sust ** 2 - 1.0, 0.0)) / np.where(v > 0, v, 1))
    return dict(v=v, thrust=thrust, drag=drag, ps=ps, n_sust=n_sust,
                turn_rate=turn, v_stall=v_stall, v_top=v_top)


def summary(aircraft, mass_kg, altitude_m, wing_area_m2, afterburner=False):
    """Headline numbers at one altitude, or None if there is no flyable speed."""
    s = performance_sweep(aircraft, mass_kg, altitude_m, wing_area_m2, afterburner)
    if s["v"].size == 0:
        return None
    best = int(np.argmax(s["ps"]))
    ok = s["ps"] >= 0
    turning = s["n_sust"] > 1.0
    turn_i = int(np.argmax(s["turn_rate"]))
    return dict(
        max_ps=float(s["ps"][best]), v_max_ps=float(s["v"][best]),
        v_max=float(s["v"][ok].max()) if ok.any() else None,
        at_mach_limit=bool(ok[-1]),
        max_turn=float(s["turn_rate"][turn_i]) if turning.any() else 0.0,
        v_max_turn=float(s["v"][turn_i]) if turning.any() else None,
        thrust_to_weight=thrust_available(aircraft, altitude_m, afterburner) / (mass_kg * G0),
    )


def service_ceiling(aircraft, mass_kg, wing_area_m2, afterburner=False):
    """(altitude_m, capped). capped=True means still climbing at the 20 km ISA top.
    altitude_m is None if the aircraft cannot meet the criterion at sea level."""
    def can_climb(h):
        s = summary(aircraft, mass_kg, h, wing_area_m2, afterburner)
        return s is not None and s["max_ps"] >= CEILING_PS
    if not can_climb(0.0):
        return None, False
    if can_climb(ISA_TOP_M):
        return ISA_TOP_M, True
    lo, hi = 0.0, ISA_TOP_M
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if can_climb(mid) else (lo, mid)
    return lo, False


def vn_envelope(aircraft, mass_kg, altitude_m, wing_area_m2, points=300) -> dict:
    """Load-factor limits against true airspeed, up to Mach 0.8."""
    atm = isa_atmosphere(altitude_m)
    weight = mass_kg * G0
    clm = cl_max(aircraft)
    v_top = MACH_LIMIT * atm.speed_of_sound
    v = np.linspace(0.0, v_top, points)
    n_lift = dynamic_pressure(atm.density, v) * wing_area_m2 * clm / weight
    base = 2.0 * weight / (atm.density * wing_area_m2 * clm)
    return dict(
        v=v,
        n_pos=np.minimum(n_lift, aircraft.n_max),
        n_neg=np.maximum(-NEGATIVE_CL_FRACTION * n_lift, aircraft.n_min),
        v_stall=math.sqrt(base),
        v_corner=math.sqrt(base * aircraft.n_max),
        v_top=v_top,
    )
