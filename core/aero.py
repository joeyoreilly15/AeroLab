"""
AeroLab - aerodynamic calculation engine

All units are SI: metres, seconds, kilograms, newtons, kelvin, pascals.
Angles of attack are in DEGREES at the function interface.

Model (educational, simplified):
    q  = 1/2 * rho * V^2                  dynamic pressure
    CL = CL0 + CL_alpha * alpha           (linear up to stall, then falls off)
    CD = CD0 + k * CL^2                   parabolic drag polar
    L  = q * S * CL
    D  = q * S * CD
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ---- Physical constants (International Standard Atmosphere) --------------
G0 = 9.80665          # gravity, m/s^2
R_AIR = 287.05287     # specific gas constant of air, J/(kg*K)
GAMMA = 1.4           # ratio of specific heats for air
T_SL = 288.15         # sea-level temperature, K
P_SL = 101325.0       # sea-level pressure, Pa
LAPSE = 0.0065        # temperature lapse rate in troposphere, K/m
H_TROPOPAUSE = 11000.0
MACH_LIMIT = 0.8      # above this the incompressible model is not trustworthy
POST_STALL_DROP_PER_DEG = 0.04   # illustrative lift loss per degree past stall


@dataclass(frozen=True)
class Atmosphere:
    temperature_k: float
    pressure_pa: float
    density: float
    speed_of_sound: float


@dataclass(frozen=True)
class FlightResult:
    atmosphere: Atmosphere
    mach: float
    dynamic_pressure_pa: float
    cl: float
    cd: float
    lift_n: float
    drag_n: float
    l_over_d: float
    is_stalled: bool


def isa_atmosphere(altitude_m: float) -> Atmosphere:
    """International Standard Atmosphere, valid 0 - 20 km."""
    h = float(altitude_m)
    if h <= H_TROPOPAUSE:
        t = T_SL - LAPSE * h
        p = P_SL * (t / T_SL) ** (G0 / (LAPSE * R_AIR))
    else:
        t = T_SL - LAPSE * H_TROPOPAUSE            # constant 216.65 K
        p11 = P_SL * (t / T_SL) ** (G0 / (LAPSE * R_AIR))
        p = p11 * math.exp(-G0 * (h - H_TROPOPAUSE) / (R_AIR * t))
    rho = p / (R_AIR * t)
    a = math.sqrt(GAMMA * R_AIR * t)
    return Atmosphere(t, p, rho, a)


def dynamic_pressure(rho, v):
    """q = 1/2 * rho * V^2   (works with numbers or NumPy arrays)."""
    return 0.5 * rho * np.asarray(v, dtype=float) ** 2


def lift_coefficient(alpha_deg, aircraft):
    """Linear lift curve up to the illustrative stall angle, then decay."""
    alpha = np.asarray(alpha_deg, dtype=float)
    cl_linear = aircraft.cl0 + aircraft.cl_alpha_per_deg * alpha
    cl_peak = cl_max(aircraft)
    cl_post = np.maximum(
        cl_peak * (1.0 - POST_STALL_DROP_PER_DEG * (alpha - aircraft.alpha_stall_deg)),
        0.3 * cl_peak,
    )
    return np.where(alpha <= aircraft.alpha_stall_deg, cl_linear, cl_post)


def drag_coefficient(cl, aircraft):
    """Parabolic drag polar: CD = CD0 + k * CL^2."""
    return aircraft.cd0 + aircraft.k * np.asarray(cl, dtype=float) ** 2


def cl_max(aircraft) -> float:
    """Lift coefficient at the illustrative stall angle."""
    return aircraft.cl0 + aircraft.cl_alpha_per_deg * aircraft.alpha_stall_deg


def alpha_for_cl(cl, aircraft):
    """Invert the linear lift curve: angle of attack (deg) that gives this CL."""
    return (np.asarray(cl, dtype=float) - aircraft.cl0) / aircraft.cl_alpha_per_deg


def best_glide(aircraft):
    """Best lift-to-drag point of the parabolic polar: (CL*, (L/D)max)."""
    cl_star = math.sqrt(aircraft.cd0 / aircraft.k)
    return cl_star, cl_star / (2.0 * aircraft.cd0)


def mach_limit_speed(altitude_m: float, mach: float = MACH_LIMIT) -> float:
    """True airspeed (m/s) at which the flight Mach number equals `mach`."""
    return mach * isa_atmosphere(altitude_m).speed_of_sound


def compute_flight_state(aircraft, airspeed_mps, altitude_m, alpha_deg, wing_area_m2):
    """Full single-point calculation."""
    atm = isa_atmosphere(altitude_m)
    q = float(dynamic_pressure(atm.density, airspeed_mps))
    cl = float(lift_coefficient(alpha_deg, aircraft))
    cd = float(drag_coefficient(cl, aircraft))
    lift = q * wing_area_m2 * cl
    drag = q * wing_area_m2 * cd
    l_d = lift / drag if drag > 0 else float("nan")
    return FlightResult(
        atmosphere=atm,
        mach=airspeed_mps / atm.speed_of_sound,
        dynamic_pressure_pa=q,
        cl=cl, cd=cd,
        lift_n=lift, drag_n=drag,
        l_over_d=l_d,
        is_stalled=alpha_deg > aircraft.alpha_stall_deg,
    )


def sweep_airspeed(aircraft, altitude_m, alpha_deg, wing_area_m2,
                   v_min=50.0, v_max=350.0, points=200) -> pd.DataFrame:
    """Lift and drag over a range of airspeeds (altitude, AoA, area fixed)."""
    atm = isa_atmosphere(altitude_m)
    v = np.linspace(v_min, v_max, points)
    q = dynamic_pressure(atm.density, v)
    cl = float(lift_coefficient(alpha_deg, aircraft))
    cd = float(drag_coefficient(cl, aircraft))
    lift = q * wing_area_m2 * cl
    drag = q * wing_area_m2 * cd
    return pd.DataFrame({
        "Airspeed (m/s)": v,
        "Mach": v / atm.speed_of_sound,
        "Dynamic pressure (Pa)": q,
        "Lift (N)": lift,
        "Drag (N)": drag,
        "L/D": lift / drag,
    })


def sweep_alpha(aircraft, airspeed_mps, altitude_m, wing_area_m2,
                a_min=-5.0, a_max=35.0, points=161) -> pd.DataFrame:
    """Coefficients and L/D over a range of angles of attack."""
    atm = isa_atmosphere(altitude_m)
    q = float(dynamic_pressure(atm.density, airspeed_mps))
    alpha = np.linspace(a_min, a_max, points)
    cl = lift_coefficient(alpha, aircraft)
    cd = drag_coefficient(cl, aircraft)
    return pd.DataFrame({
        "Angle of attack (deg)": alpha,
        "CL": cl,
        "CD": cd,
        "L/D": cl / cd,
        "Lift (N)": q * wing_area_m2 * cl,
        "Drag (N)": q * wing_area_m2 * cd,
    })
