"""
AeroLab - fluid properties from fluid type, pressure and temperature

Gases : ideal-gas density, Sutherland's law for viscosity.
Water : density and viscosity correlations in temperature (the effect of pressure
        on them is neglected), Antoine equation for vapour pressure.
Reynolds number  Re = density * speed * chord / viscosity
"""
from dataclasses import dataclass

import numpy as np

# gas constant J/(kg K), ratio of specific heats, Sutherland: mu0 (Pa s), T0 (K), S (K)
GASES = {
    "Air": (287.05287, 1.400, 1.716e-5, 273.15, 110.4),
    "Helium": (2077.1, 1.667, 1.870e-5, 273.15, 79.4),
    "Nitrogen": (296.8, 1.400, 1.663e-5, 273.15, 107.0),
    "Carbon dioxide": (188.92, 1.289, 1.370e-5, 273.15, 222.0),
    "Hydrogen": (4124.2, 1.405, 8.411e-6, 273.15, 97.0),
}
FLUIDS = ["Air", "Water", "Helium", "Nitrogen", "Carbon dioxide", "Hydrogen"]


@dataclass(frozen=True)
class Fluid:
    name: str
    pressure_pa: float
    temperature_k: float
    density: float
    viscosity: float
    speed_of_sound: float
    gamma: float                 # None for liquids
    vapour_pressure_pa: float    # None for gases

    def reynolds(self, speed, chord):
        return self.density * speed * chord / self.viscosity

    def mach(self, speed):
        return speed / self.speed_of_sound


def fluid_properties(name: str, pressure_pa: float, temperature_k: float) -> Fluid:
    if pressure_pa <= 0 or temperature_k <= 0:
        raise ValueError("Pressure and absolute temperature must be positive.")
    if name in GASES:
        if not 150 <= temperature_k <= 1500:
            raise ValueError("Gas properties are only valid from -123 to 1227 °C here.")
        r, gamma, mu0, t0, s = GASES[name]
        mu = mu0 * (temperature_k / t0) ** 1.5 * (t0 + s) / (temperature_k + s)
        return Fluid(name, pressure_pa, temperature_k, pressure_pa / (r * temperature_k), mu,
                     float(np.sqrt(gamma * r * temperature_k)), gamma, None)
    if name == "Water":
        t = temperature_k - 273.15
        if not 0 <= t <= 99:
            raise ValueError("Water must be between 0 and 99 °C.")
        vapour = 133.322 * 10 ** (8.07131 - 1730.63 / (233.426 + t))
        if pressure_pa <= vapour:
            raise ValueError("At this pressure and temperature the water boils.")
        density = 1000 * (1 - (t + 288.9414) / (508929.2 * (t + 68.12963)) * (t - 3.9863) ** 2)
        mu = 2.414e-5 * 10 ** (247.8 / (temperature_k - 140))
        sound = float(np.polyval([2.78786e-9, -1.398845e-6, 3.287156e-4, -5.799136e-2, 5.038813, 1402.385], t))
        return Fluid(name, pressure_pa, temperature_k, density, mu, sound, None, vapour)
    raise ValueError(f"Unknown fluid: {name}")
