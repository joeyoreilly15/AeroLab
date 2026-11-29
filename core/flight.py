"""
AeroLab - steady level flight and level turns

Question answered here:  "To stay level at this speed and altitude, what lift
coefficient, angle of attack, drag (thrust) and power does the aircraft need?"

Equations (all SI):
    W   = m * g
    n   = 1 / cos(bank)                       load factor in a steady level turn
    L   = n * W                               lift must carry n times the weight
    CL  = L / (q * S)                         required lift coefficient
    a   = (CL - CL0) / CL_alpha               required angle of attack
    D   = q * S * (CD0 + k * CL^2)            drag = thrust required
    P   = D * V                               power required
    Vs  = sqrt( 2 L / (rho * S * CLmax) )     stall speed
Best lift-to-drag (parabolic polar):
    CL* = sqrt(CD0 / k),   (L/D)max = 1 / (2 sqrt(CD0 * k))
Minimum power (endurance):
    CL_mp = sqrt(3 * CD0 / k)
"""
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from core.aero import (G0, MACH_LIMIT, alpha_for_cl, best_glide, cl_max,
                       drag_coefficient, dynamic_pressure, isa_atmosphere)


@dataclass(frozen=True)
class LevelFlight:
    weight_n: float
    load_factor: float
    lift_required_n: float
    wing_loading_kg_m2: float
    cl_required: float
    alpha_required_deg: float
    drag_n: float
    power_w: float
    l_over_d: float
    mach: float
    dynamic_pressure_pa: float
    stall_speed: float
    stall_margin: float          # V / Vstall
    max_load_factor: float       # aerodynamic limit at this speed
    turn_rate_deg_s: float
    turn_radius_m: float
    attainable: bool             # CL required <= CLmax
    within_mach_limit: bool


@dataclass(frozen=True)
class CharacteristicSpeeds:
    stall: float
    best_ld: float
    best_power: float
    mach_limit: float
    ld_max: float
    cl_best_ld: float
    drag_min_n: float
    power_min_w: float
    envelope_exists: bool        # stall speed below the Mach limit speed


def load_factor_for_bank(bank_deg: float) -> float:
    bank = min(float(bank_deg), 85.0)
    return 1.0 / math.cos(math.radians(bank))


def level_flight(aircraft, mass_kg, speed_mps, altitude_m, wing_area_m2,
                 bank_deg=0.0) -> LevelFlight:
    atm = isa_atmosphere(altitude_m)
    weight = mass_kg * G0
    n = load_factor_for_bank(bank_deg)
    lift_req = n * weight
    q = float(dynamic_pressure(atm.density, speed_mps))
    cl_req = lift_req / (q * wing_area_m2)
    clm = cl_max(aircraft)
    attainable = cl_req <= clm
    alpha_req = float(alpha_for_cl(cl_req, aircraft))
    cd = float(drag_coefficient(cl_req, aircraft))
    drag = q * wing_area_m2 * cd
    v_stall = math.sqrt(2.0 * lift_req / (atm.density * wing_area_m2 * clm))
    n_max = q * wing_area_m2 * clm / weight
    if n > 1.0001:
        turn_rate = math.degrees(G0 * math.sqrt(n * n - 1.0) / speed_mps)
        turn_radius = speed_mps ** 2 / (G0 * math.sqrt(n * n - 1.0))
    else:
        turn_rate, turn_radius = 0.0, float("inf")
    return LevelFlight(
        weight_n=weight, load_factor=n, lift_required_n=lift_req,
        wing_loading_kg_m2=mass_kg / wing_area_m2,
        cl_required=cl_req, alpha_required_deg=alpha_req,
        drag_n=drag, power_w=drag * speed_mps, l_over_d=cl_req / cd,
        mach=speed_mps / atm.speed_of_sound, dynamic_pressure_pa=q,
        stall_speed=v_stall, stall_margin=speed_mps / v_stall,
        max_load_factor=n_max, turn_rate_deg_s=turn_rate, turn_radius_m=turn_radius,
        attainable=attainable,
        within_mach_limit=speed_mps / atm.speed_of_sound <= MACH_LIMIT,
    )


def characteristic_speeds(aircraft, mass_kg, altitude_m, wing_area_m2,
                          bank_deg=0.0) -> CharacteristicSpeeds:
    atm = isa_atmosphere(altitude_m)
    lift_req = load_factor_for_bank(bank_deg) * mass_kg * G0
    clm = cl_max(aircraft)
    cl_star, ld_max = best_glide(aircraft)
    cl_mp = math.sqrt(3.0 * aircraft.cd0 / aircraft.k)

    def speed_for(cl):
        return math.sqrt(2.0 * lift_req / (atm.density * wing_area_m2 * cl))

    v_stall = speed_for(clm)
    v_best = speed_for(cl_star)
    v_power = speed_for(cl_mp)
    v_mach = MACH_LIMIT * atm.speed_of_sound
    cd_mp = float(drag_coefficient(cl_mp, aircraft))
    return CharacteristicSpeeds(
        stall=v_stall, best_ld=v_best, best_power=v_power, mach_limit=v_mach,
        ld_max=ld_max, cl_best_ld=cl_star,
        drag_min_n=lift_req / ld_max,
        power_min_w=0.5 * atm.density * v_power ** 3 * wing_area_m2 * cd_mp,
        envelope_exists=v_stall < v_mach,
    )


def level_flight_sweep(aircraft, mass_kg, altitude_m, wing_area_m2, bank_deg=0.0,
                       v_min=60.0, v_max=350.0, points=240) -> pd.DataFrame:
    """Level-flight requirements across airspeed. Values below the stall speed
    are NaN so charts show a clean flyable range."""
    atm = isa_atmosphere(altitude_m)
    lift_req = load_factor_for_bank(bank_deg) * mass_kg * G0
    clm = cl_max(aircraft)
    v = np.linspace(v_min, v_max, points)
    q = dynamic_pressure(atm.density, v)
    cl = lift_req / (q * wing_area_m2)
    ok = cl <= clm
    cd_par = np.full_like(v, aircraft.cd0)
    cd_ind = aircraft.k * cl ** 2
    drag_par = q * wing_area_m2 * cd_par
    drag_ind = q * wing_area_m2 * cd_ind
    drag = drag_par + drag_ind

    def mask(a):
        return np.where(ok, a, np.nan)

    return pd.DataFrame({
        "Airspeed (m/s)": v,
        "Mach": v / atm.speed_of_sound,
        "CL required": cl,
        "AoA required (deg)": mask(alpha_for_cl(cl, aircraft)),
        "Parasite drag (kN)": mask(drag_par / 1000.0),
        "Induced drag (kN)": mask(drag_ind / 1000.0),
        "Total drag (kN)": mask(drag / 1000.0),
        "Power required (MW)": mask(drag * v / 1e6),
        "L/D": mask(cl / (cd_par + cd_ind)),
        "Attainable": ok,
    })
