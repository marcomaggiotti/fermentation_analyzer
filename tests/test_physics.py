import math

import pytest

from fermentation_analyzer.physics import (
    SUGAR_PER_CO2,
    Liquid,
    co2_density,
    drag_coefficient,
    fit_effective_viscosity,
    reynolds,
    terminal_velocity,
)

WATER = Liquid(998.0, 1.0e-3, 0.072)


def test_co2_density_at_room_conditions():
    assert co2_density(20, 101.325) == pytest.approx(1.83, abs=0.01)
    assert SUGAR_PER_CO2 == pytest.approx(2.047, abs=0.001)


def test_small_bubbles_follow_stokes():
    d = 50e-6  # rigid sphere, Re << 1: v = Δρ g d² / (18 μ)
    stokes = WATER.delta_rho * 9.81 * d * d / (18 * WATER.viscosity)
    assert terminal_velocity(WATER, d) == pytest.approx(stokes, rel=0.03)
    assert reynolds(WATER, d, stokes) < 0.2


def test_millimetre_bubble_in_water():
    # Contaminated 1 mm air bubbles rise at roughly 10 cm/s, clean ones faster.
    v = terminal_velocity(WATER, 1e-3)
    assert 0.08 < v < 0.13
    assert terminal_velocity(WATER, 1e-3, "pure") > v


def test_force_balance_drag_is_consistent():
    d = 0.6e-3
    v = terminal_velocity(WATER, d)
    re = reynolds(WATER, d, v)
    implied = drag_coefficient(WATER, d, v)
    viscous = 24 / re * (1 + 0.15 * re**0.687)
    assert implied == pytest.approx(viscous, rel=1e-3)


def test_effective_viscosity_recovers_the_liquid():
    liquid = Liquid(1040.0, 2.0e-3, 0.045)
    diameters = [0.2e-3, 0.3e-3, 0.4e-3, 0.5e-3, 0.6e-3, 0.7e-3]
    velocities = [terminal_velocity(liquid, d) for d in diameters]
    guess = Liquid(1040.0, 1.0e-3, 0.045)
    mu = fit_effective_viscosity(guess, diameters, velocities)
    assert mu is not None and math.isclose(mu, 2.0e-3, rel_tol=0.05)
