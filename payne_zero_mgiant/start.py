"""Starting atmospheres for M giants from a two-profile network and a rebuild."""

from __future__ import annotations

import dataclasses
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from payne_zero_atmosphere.atmosphere_io import ModelAtmosphere, parse_atmosphere_deck
from payne_zero_atmosphere.config import AtmosphereConfig, AtmosphereInput, AtmosphereOutput
from payne_zero_atmosphere.hydrostatic import integrate_hydrostatic_pressure
from payne_zero_atmosphere.run_setup import resolve_run_setup
from payne_zero_atmosphere.runner import (
    accumulate_transfer_state,
    finalize_transfer_state,
    prepare_opacity_state,
    prepare_population_state,
)
from payne_zero_atmosphere.source_catalogs import molecular_equilibrium_catalog_path, source_line_paths
from payne_zero_atmosphere.warm_start import INITIALIZER_OUTPUT_FIELDS, format_warm_start_deck

CHECKPOINT = Path(__file__).parent / "data" / "two_profile_checkpoint.pt"
# Inputs of the network, in order. Oxygen follows the alpha elements in the APOGEE fits.
LABEL_FIELDS = ("effective_temperature", "log_surface_gravity", "metallicity", "alpha_enhancement",
                "microturbulence_km_s", "carbon_enhancement", "nitrogen_enhancement", "oxygen_enhancement")
LAYERS = 80
MAXIMUM_PRESSURE_PASSES = 8
PRESSURE_TOLERANCE_DEX = 1.0e-3


def label_row(teff, logg, m_h, alpha_m, c_m, n_m, vmic_km_s, o_m=None) -> dict:
    """Labels of one atmosphere. [C/M], [N/M] and [O/M] are relative to the scaled-solar mixture."""
    row = dict(effective_temperature=float(teff), log_surface_gravity=float(logg), metallicity=float(m_h),
               alpha_enhancement=float(alpha_m), microturbulence_km_s=float(vmic_km_s),
               carbon_enhancement=float(c_m), nitrogen_enhancement=float(n_m),
               oxygen_enhancement=float(alpha_m if o_m is None else o_m))
    row["absolute_abundance_offsets"] = {z: row["metallicity"] + row[f] for z, f in zip((6, 7, 8), LABEL_FIELDS[-3:])}
    return row


@lru_cache(maxsize=1)
def _network():
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = checkpoint["model"]["config"]
    layers, dimension = [], config["input_dim"]
    for _ in range(config["hidden_layers"]):
        layers.extend((nn.Linear(dimension, config["width"]), nn.SiLU()))
        dimension = config["width"]
    layers.append(nn.Linear(dimension, config["output_dim"]))
    model = nn.Sequential(*layers)
    model.load_state_dict(checkpoint["model"]["state_dict"])
    return checkpoint, model.eval()


def predict_column_mass_temperature(row: dict) -> np.ndarray:
    """Column mass and temperature on the 80 standard layers, shape (80, 2)."""
    checkpoint, model = _network()
    labels = np.array([[row[f] for f in LABEL_FIELDS]], dtype=float)
    features = labels.copy()
    features[:, 0] = 5040.0 / features[:, 0]
    features = (features - checkpoint["labels"]["mean"]) / checkpoint["labels"]["std"]
    with torch.no_grad():
        output = model(torch.as_tensor(features, dtype=torch.float32)).numpy()
    pca = checkpoint["pca"]
    flat = ((output * pca["coefficient_std"] + pca["coefficient_mean"]) @ pca["basis"]) * pca["coordinate_std"] \
        + pca["coordinate_mean"]
    coordinates = flat.reshape(-1, LAYERS, 2)
    tau = checkpoint["coordinates"]["standard_rosseland_optical_depth"]
    profiles = np.empty_like(coordinates)
    profiles[:, :, 0] = np.cumsum(10.0 ** np.clip(coordinates[:, :, 0], -30.0, 30.0), axis=1)
    grey = labels[:, 0][:, None] * (0.75 * (tau[None, :] + 2.0 / 3.0)) ** 0.25
    profiles[:, :, 1] = grey * 10.0 ** np.clip(coordinates[:, :, 1], -3.0, 3.0)
    return profiles[0]


def seed_atmosphere(profile: np.ndarray, row: dict) -> ModelAtmosphere:
    """Solver input from two profiles (m, T) or the six initializer profiles, at the labels of ``row``."""
    mass, temperature = profile[:, 0], profile[:, 1]
    if profile.shape[1] == 2:
        pressure = 10.0 ** row["log_surface_gravity"] * mass
        profile = np.column_stack((mass, temperature, pressure, 1.0e-4 * pressure / (1.38054e-16 * temperature),
                                   np.full(LAYERS, 0.34), np.zeros(LAYERS)))
    table = np.zeros((LAYERS, 9))
    table[:, :6], table[:, 6] = profile, row["microturbulence_km_s"] * 1.0e5
    deck = format_warm_start_deck(**{field: float(row[field]) for field in LABEL_FIELDS[:4]}, layer_table=table,
                                  absolute_abundance_offsets=row.get("absolute_abundance_offsets"),
                                  title="Payne Zero M-giant start")
    seed = parse_atmosphere_deck(deck, source="<m-giant-start>")
    # The deck carries the composition; the profiles and labels keep their full precision.
    return dataclasses.replace(
        seed, **{field: profile[:, i].copy() for i, field in enumerate(INITIALIZER_OUTPUT_FIELDS)},
        metadata={**seed.metadata, "effective_temperature": str(row["effective_temperature"]),
                  "log_surface_gravity": str(row["log_surface_gravity"])})


def solver_config(atmosphere: ModelAtmosphere, iterations: int, *, convergence_stop: bool = True) -> AtmosphereConfig:
    """Solver configuration with molecules and convection, as used for the M-giant library."""
    return AtmosphereConfig(
        inputs=AtmosphereInput(initial_atmosphere=atmosphere, molecules_path=molecular_equilibrium_catalog_path(),
                               **source_line_paths()),
        outputs=AtmosphereOutput(structured_atmosphere_path=None, debug_state_path=None),
        iterations=iterations, enable_molecules=True, enable_convection=True,
        enable_convergence_stop=convergence_stop, minimum_iterations_before_convergence=3,
        required_consecutive_converged_iterations=1, maximum_deep_layer_relative_temperature_change=5.0e-4)


def rebuild(profile: np.ndarray, row: dict) -> np.ndarray:
    """Six initializer profiles from (m, T) at the composition of ``row``, shape (80, 6).

    The column mass and temperature stay fixed. Each pass computes the populations,
    opacity and radiation field at the current pressure and integrates hydrostatic
    equilibrium, until the pressure changes by less than 0.001 dex in every layer.
    """
    current = seed_atmosphere(profile[:, :2], row)
    config = solver_config(current, 1)
    change = np.inf
    for _ in range(MAXIMUM_PRESSURE_PASSES):
        pass_config = dataclasses.replace(config, inputs=dataclasses.replace(config.inputs, initial_atmosphere=current))
        setup = resolve_run_setup(pass_config)
        population = prepare_population_state(pass_config, temperature_iteration_index=1, setup=setup,
                                              molecular_thermal_energy_erg=setup.atmosphere.thermal_energy_erg)
        opacity = prepare_opacity_state(pass_config, population_state=population, temperature_iteration_index=1)
        finalization = finalize_transfer_state(
            accumulate_transfer_state(opacity), iteration_index=1, temperature_iteration_seed=10,
            convection_enabled=pass_config.enable_convection,
            molecular_convection_thermal_tracks_perturbation=pass_config.molecular_convection_thermal_tracks_perturbation)
        radiation = finalization.radiative_pressure_state
        pressure = np.asarray(current.gas_pressure, dtype=np.float64).copy()
        candidate = integrate_hydrostatic_pressure(
            current, surface_gravity_cgs=setup.surface_gravity_cgs,
            integrated_radiation_pressure=radiation.integrated_radiation_pressure,
            turbulent_pressure=np.zeros(current.layers, dtype=np.float64))
        change = float(np.max(np.abs(np.log10(np.maximum(candidate, 1.0e-300)) - np.log10(np.maximum(pressure, 1.0e-300)))))
        settled = change <= PRESSURE_TOLERANCE_DEX
        current = dataclasses.replace(
            current, gas_pressure=pressure if settled else candidate,
            electron_density=np.asarray(population.runtime_state.electron_density, dtype=np.float64).copy(),
            rosseland_opacity=np.asarray(finalization.rosseland_opacity, dtype=np.float64).copy(),
            radiative_acceleration=np.asarray(radiation.radiative_acceleration, dtype=np.float64).copy())
        if settled:
            return np.column_stack([getattr(current, field) for field in INITIALIZER_OUTPUT_FIELDS])
    raise RuntimeError(f"pressure did not settle within {MAXIMUM_PRESSURE_PASSES} passes; last change {change:.3e} dex")


def starting_atmosphere(teff, logg, m_h=0.0, alpha_m=0.0, c_m=0.0, n_m=0.0, vmic_km_s=2.0, o_m=None):
    """Rebuilt starting profiles (80, 6) and the label row at the given M-giant labels."""
    row = label_row(teff, logg, m_h, alpha_m, c_m, n_m, vmic_km_s, o_m)
    return rebuild(predict_column_mass_temperature(row), row), row
