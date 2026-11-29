"""
AeroLab - aircraft database

READ THIS BEFORE QUOTING ANY NUMBER FROM THE APP
------------------------------------------------
* wing_area_m2      Approximate, publicly documented reference value.
* ref_mass_kg       ROUND, ILLUSTRATIVE "typical loaded mass" used only as a
                    starting value for the weight slider. Not an official figure.
* cl0, cl_alpha_per_deg, alpha_stall_deg, cd0, k
                    ILLUSTRATIVE EDUCATIONAL NUMBERS chosen so the simulator
                    behaves sensibly. They are NOT real performance data.
* thrust_*, n_max, n_min
                    Also ILLUSTRATIVE round numbers, not official figures.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Aircraft:
    name: str
    short: str                 # short label for charts
    role: str
    wing_area_m2: float        # approximate public reference value
    ref_mass_kg: float         # illustrative starting mass for the weight slider
    cl0: float                 # illustrative: lift coefficient at 0 deg AoA
    cl_alpha_per_deg: float    # illustrative: lift-curve slope (per degree)
    alpha_stall_deg: float     # illustrative: AoA where the linear lift curve ends
    cd0: float                 # illustrative: zero-lift (parasite) drag coefficient
    k: float                   # illustrative: induced-drag factor
    note: str
    thrust_mil_kn: float       # illustrative: total sea-level thrust, no afterburner
    thrust_ab_kn: float        # illustrative: total sea-level thrust with afterburner
    n_max: float               # illustrative: positive structural load limit (g)
    n_min: float               # illustrative: negative structural load limit (g)


AIRCRAFT = {
    "F-16 Fighting Falcon": Aircraft(
        "F-16 Fighting Falcon", "F-16", "Single-engine multirole fighter",
        27.9, 12000, 0.10, 0.060, 25.0, 0.022, 0.15,
        "Compact wing with a blended wing-body; very agile.",
        75, 125, 9.0, -3.0),
    "F-15 Eagle": Aircraft(
        "F-15 Eagle", "F-15", "Twin-engine air-superiority fighter",
        56.5, 20000, 0.10, 0.065, 24.0, 0.026, 0.13,
        "Large wing area relative to weight gives good maneuverability.",
        130, 210, 9.0, -3.0),
    "F/A-18C Hornet": Aircraft(
        "F/A-18C Hornet", "F/A-18C", "Twin-engine carrier-capable multirole fighter",
        37.2, 16000, 0.12, 0.060, 30.0, 0.025, 0.14,
        "Leading-edge extensions help it fly at high angles of attack.",
        95, 155, 7.5, -3.0),
    "F-22 Raptor": Aircraft(
        "F-22 Raptor", "F-22", "Twin-engine stealth air-superiority fighter",
        78.0, 25000, 0.10, 0.058, 28.0, 0.020, 0.12,
        "Large wing and thrust-vectoring nozzles (not modeled).",
        210, 310, 9.0, -3.0),
    "F-35A Lightning II": Aircraft(
        "F-35A Lightning II", "F-35A", "Single-engine stealth multirole fighter",
        42.7, 20000, 0.10, 0.058, 26.0, 0.023, 0.14,
        "Conventional-takeoff variant of the F-35 family.",
        125, 190, 9.0, -3.0),
    "Su-27 Flanker": Aircraft(
        "Su-27 Flanker", "Su-27", "Twin-engine air-superiority fighter",
        62.0, 23000, 0.10, 0.062, 26.0, 0.024, 0.13,
        "Blended wing-body with a large lifting-surface area.",
        150, 245, 9.0, -3.0),
}
