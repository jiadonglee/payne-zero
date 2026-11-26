"""Solve an M-giant atmosphere until it meets the stability rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from payne_zero_atmosphere.runner import run_atmosphere_model
from payne_zero_atmosphere.synthesis_bridge import save_product_structured_atmosphere

from .start import seed_atmosphere, solver_config

# Every five iterations the atmosphere and its TiO spectrum are compared with the previous
# check. The solve is stable when two successive comparisons stay within these limits and
# every iteration in between is within the flux-error limits.
STABILITY_RULE = dict(segment_iterations=5, consecutive_segments=2, temperature_p95=1.0e-4, mass_dex_p95=1.0e-3,
                      spectral_change=5.0e-4, wavelength_nm=(665.0, 667.0), resolution=20000)
# Limits on the absolute flux error over the layers, in per cent.
FLUX_LIMITS = dict(median=0.23421537419224742, p95=9.557343255085982, maximum=23.151468755609834)


def tio_fluxes(path: Path):
    """Normalized, total and continuum flux of the TiO window, with the column mass and temperature."""
    from payne_zero_synthesis import build_structured_atmosphere, synthesize

    with np.load(path) as data:
        columns = build_structured_atmosphere(
            temperature=data["temperature"], column_mass=data["column_mass"], gas_pressure=data["gas_pressure"],
            electron_density=data["electron_density"], elemental_abundances=data["elemental_abundances"],
            microturbulence=data["microturbulence"], molecular_lines=True, device="cpu", dtype="float64")
        mass, temperature = data["column_mass"].copy(), data["temperature"].copy()
    spectrum = synthesize(columns, wavelength_start_nm=STABILITY_RULE["wavelength_nm"][0],
                          wavelength_end_nm=STABILITY_RULE["wavelength_nm"][1],
                          resolution=STABILITY_RULE["resolution"], molecular_lines=True, device="cpu", dtype="float64")
    fluxes = tuple(np.asarray(a) for a in (spectrum.normalized_flux, spectrum.flux_total, spectrum.flux_continuum))
    return fluxes, mass, temperature


def _spectral_change(a, b) -> float:
    return max(float(np.max(abs(a[0] - b[0]))), float(np.max(abs(a[1] - b[1]) / b[2])),
               float(np.max(abs(a[2] / b[2] - 1))))


def solve_stable(directory, start: np.ndarray, row: dict, cap: int = 90):
    """Iterate the solver from ``start`` until the stability rule holds.

    ``start`` holds the six starting profiles, shape (80, 6), and ``row`` the labels
    (``starting_atmosphere`` returns both). Returns the path of the stable atmosphere and
    the iteration at which the rule holds, or ``(None, None)`` if it does not hold within
    ``cap`` iterations. The atmospheres of the checks are kept in ``directory``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seed = seed_atmosphere(start, row)
    save_product_structured_atmosphere(seed, directory / "iter_0000.npz", device="cpu", dtype="float64")
    fluxes, mass, temperature = tio_fluxes(directory / "iter_0000.npz")
    state = dict(previous=(0, mass, temperature, fluxes), consecutive=0, flux={}, stable=None)

    def check(n, remapped):
        error = np.abs(remapped.finalization.temperature_correction_result.flux_error_percent)
        state["flux"][n] = dict(median=float(np.median(error)), p95=float(np.percentile(error, 95)),
                                maximum=float(np.max(error)))
        if n % STABILITY_RULE["segment_iterations"]:
            return False
        path = directory / f"iter_{n:04d}.npz"
        save_product_structured_atmosphere(remapped.atmosphere, path, device="cpu", dtype="float64")
        fluxes, mass, temperature = tio_fluxes(path)
        previous_n, previous_mass, previous_temperature, previous_fluxes = state["previous"]
        flux_pass = all(state["flux"][k][name] <= limit for k in range(previous_n + 1, n + 1)
                        for name, limit in FLUX_LIMITS.items())
        stable = (_spectral_change(fluxes, previous_fluxes) < STABILITY_RULE["spectral_change"]
                  and float(np.percentile(abs(temperature / previous_temperature - 1), 95)) < STABILITY_RULE["temperature_p95"]
                  and float(np.percentile(abs(np.log10(mass / previous_mass)), 95)) < STABILITY_RULE["mass_dex_p95"]
                  and flux_pass)
        state["consecutive"] = state["consecutive"] + 1 if stable else 0
        state["previous"] = (n, mass, temperature, fluxes)
        if state["consecutive"] >= STABILITY_RULE["consecutive_segments"]:
            state["stable"] = n
            return True
        return False

    run_atmosphere_model(solver_config(seed, cap, convergence_stop=False), after_iteration=check)
    if state["stable"] is None:
        return None, None
    return directory / f"iter_{state['stable']:04d}.npz", state["stable"]
