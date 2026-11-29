"""Bubble hydrodynamics and gas bookkeeping. SI units unless a name says otherwise."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from scipy.optimize import brentq, minimize_scalar

G = 9.81  # m/s²
R_GAS = 8.314462618  # J/(mol·K)
M_CO2 = 0.0440095  # kg/mol
M_GLUCOSE = 0.180156  # kg/mol
# C6H12O6 -> 2 C2H5OH + 2 CO2: grams of fermented sugar per gram of CO2 released.
SUGAR_PER_CO2 = M_GLUCOSE / (2 * M_CO2)


@dataclass(frozen=True)
class Liquid:
    density: float  # kg/m³
    viscosity: float  # Pa·s
    surface_tension: float  # N/m
    gas_density: float = 1.8  # kg/m³ (CO2 near 20 °C, 1 atm)

    @property
    def delta_rho(self) -> float:
        return self.density - self.gas_density


def co2_density(temperature_c: float, pressure_kpa: float) -> float:
    """Ideal-gas CO2 density in kg/m³ (= g/L = mg/mL)."""
    return pressure_kpa * 1000.0 * M_CO2 / (R_GAS * (temperature_c + 273.15))


def reynolds(liquid: Liquid, d: float, v: float) -> float:
    return liquid.density * abs(v) * d / liquid.viscosity


def eotvos(liquid: Liquid, d: float) -> float:
    """Buoyancy vs surface tension. < ~0.5: spherical, 0.5-40: ellipsoidal/wobbling, > 40: cap."""
    return liquid.delta_rho * G * d * d / liquid.surface_tension


def weber(liquid: Liquid, d: float, v: float) -> float:
    return liquid.density * v * v * d / liquid.surface_tension


def morton(liquid: Liquid) -> float:
    return (
        G * liquid.viscosity**4 * liquid.delta_rho / (liquid.density**2 * liquid.surface_tension**3)
    )


def drag_coefficient(liquid: Liquid, d: float, v: float) -> float:
    """Drag coefficient implied by a bubble rising steadily at ``v`` (force balance)."""
    return 4.0 * liquid.delta_rho * G * d / (3.0 * liquid.density * v * v)


def tomiyama_drag(re: float, eo: float, system: str = "contaminated") -> float:
    """Tomiyama et al. (1998) drag correlation for single bubbles.

    ``contaminated``: surfactant-laden liquids (beer, wine, wort: proteins and
    polyphenols make the interface rigid). ``pure``: clean liquid, mobile interface.
    """
    re = max(re, 1e-12)
    viscous = 24.0 / re * (1.0 + 0.15 * re**0.687)
    shape = 8.0 / 3.0 * eo / (eo + 4.0)
    if system == "pure":
        return max(min(16.0 / re * (1.0 + 0.15 * re**0.687), 48.0 / re), shape)
    return max(viscous, shape)


def terminal_velocity(liquid: Liquid, d: float, system: str = "contaminated") -> float:
    """Terminal rise velocity (m/s) of a bubble of diameter ``d`` (m)."""
    if d <= 0:
        return 0.0
    eo = eotvos(liquid, d)
    rhs = 4.0 * G * d * liquid.delta_rho / (3.0 * liquid.density)

    def balance(v: float) -> float:
        return tomiyama_drag(reynolds(liquid, d, v), eo, system) * v * v - rhs

    return brentq(balance, 1e-9, 20.0, xtol=1e-9)


def regime(eo: float, re: float) -> str:
    """Coarse shape regime from the Clift-Grace-Weber diagram."""
    if eo < 0.5 or re < 1:
        return "spherical"
    if eo < 40:
        return "ellipsoidal"
    return "spherical-cap"


def fit_effective_viscosity(
    liquid: Liquid, diameters: Sequence[float], velocities: Sequence[float]
) -> float | None:
    """Liquid viscosity (Pa·s) that best explains measured rise velocities.

    Uses the contaminated Tomiyama model and only bubbles in its viscous branch:
    above that, the terminal velocity no longer depends on viscosity. Returns
    ``None`` when fewer than 5 bubbles are usable. Experimental.
    """
    pairs = [(d, v) for d, v in zip(diameters, velocities, strict=True) if d > 0 and v > 0]

    def viscous(d: float, v: float, mu: float) -> bool:
        trial = Liquid(liquid.density, mu, liquid.surface_tension, liquid.gas_density)
        re = reynolds(trial, d, v)
        return 24.0 / re * (1 + 0.15 * re**0.687) >= 8.0 / 3.0 * eotvos(trial, d) / (
            eotvos(trial, d) + 4.0
        )

    usable = [(d, v) for d, v in pairs if viscous(d, v, liquid.viscosity)]
    if len(usable) < 5:
        return None

    def loss(log_mu: float) -> float:
        trial = Liquid(liquid.density, 10**log_mu, liquid.surface_tension, liquid.gas_density)
        return sum(
            (math.log(v) - math.log(max(terminal_velocity(trial, d), 1e-9))) ** 2 for d, v in usable
        )

    best = minimize_scalar(loss, bounds=(math.log10(2e-4), math.log10(0.5)), method="bounded")
    return float(10**best.x) if best.success else None
