"""Fits of APOGEE M-giant spectra with rebuilt and converged Payne Zero atmospheres.

The fit varies Teff, log g, [M/H], [alpha/M], [C/M], [N/M], the microturbulence, the
radial velocity, a Gaussian broadening and v sin i, with [O/M] = [alpha/M]. At each
trial set of labels the two-profile network gives (m, T), the rebuild gives the other
profiles at the composition, and the atmosphere is synthesized over 1510-1700 nm. At
the fitted labels the solver converges the atmosphere under the stability rule, and
the fit continues from the converged spectrum. The atomic lines carry the Sun and
Arcturus calibration of Payne Zero. The CN, CO, OH, C2 and FeH lines come from the
APOGEE DR17 line list (Smith et al. 2021), with the CN, CO and OH oscillator strengths
calibrated on APOGEE M giants.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import torch

from payne_zero_atmosphere.synthesis_bridge import save_product_structured_atmosphere

from .solve import solve_stable
from .start import label_row, predict_column_mass_temperature, rebuild, seed_atmosphere

MOLECULAR_LINES = Path(__file__).parent / "data" / "apogee_molecular_lines.npz"
ATOMIC_CALIBRATION = (Path(__file__).resolve().parents[1] / "linelist_calibration" / "data"
                      / "sun_arcturus_fts_hband_shared.npz")
WINDOW_NM = (1510.0, 1700.0)
SYNTHESIS_RESOLUTION = 120_000.0
INSTRUMENT_RESOLUTION = 22_500.0
CHIPS_NM = ((1510.0, 1581.0), (1589.0, 1635.0), (1648.0, 1695.0))
KNOT_SPACING_NM = 10.0
BROADENING_START_KM_S = 3.5
LIGHT_SPEED_NM_S = 2.99792458e17
# Payne Zero species codes of the molecules taken from the APOGEE list: OH, C2, CN, CO, FeH.
APOGEE_SPECIES = (258, 264, 270, 276, 444)
PARAMETERS = ("teff", "logg", "m_h", "alpha_m", "c_m", "n_m", "vmic_km_s", "rv_km_s", "sigma_extra_km_s",
              "vsini_km_s")
BOUNDS = dict(teff=(3000.0, 4000.0), logg=(0.5, 2.5), m_h=(-1.0, 0.5), alpha_m=(-0.2, 0.4), c_m=(-0.5, 0.3),
              n_m=(-0.3, 0.8), vmic_km_s=(1.0, 3.0), sigma_extra_km_s=(0.0, 10.0), vsini_km_s=(0.0, 15.0))
DEFAULT_START = dict(teff=3600.0, logg=1.0, m_h=-0.3, alpha_m=0.0, c_m=0.0, n_m=0.2, vmic_km_s=2.0)


class Observation:
    """An mwmStar APOGEE spectrum divided by its file continuum, with a cubic B-spline basis per detector."""

    def __init__(self, path):
        from astropy.io import fits
        from scipy.interpolate import BSpline

        self.path = Path(path)
        with fits.open(self.path) as hdu_list:
            hdu = hdu_list[3] if hdu_list[3].data.size else hdu_list[4]
            row = hdu.data[0]
            wave_A = np.asarray(row["wavelength"], np.float64)
            continuum = np.asarray(row["continuum"], np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                flux = np.asarray(row["flux"], np.float64) / continuum
                ivar = np.asarray(row["ivar"], np.float64) * continuum ** 2
        good = (ivar > 0) & np.isfinite(flux) & np.isfinite(ivar)
        self.wave_nm = wave_A / 10.0
        self.flux = np.where(good, flux, 1.0)
        self.weight = np.where(good, ivar, 0.0)
        columns, in_chip = [], np.zeros(self.wave_nm.size, bool)
        for lo, hi in CHIPS_NM:
            chip = (self.wave_nm >= lo) & (self.wave_nm <= hi)
            in_chip |= chip
            interior = np.linspace(lo, hi, max(1, int(round((hi - lo) / KNOT_SPACING_NM))) + 1)
            knots = np.concatenate([[lo] * 3, interior, [hi] * 3])
            design = BSpline.design_matrix(np.clip(self.wave_nm, lo, hi), knots, 3).toarray()
            columns.append(design * chip[:, None])
        self.basis = np.concatenate(columns, axis=1)
        self.mask = good & in_chip

    def chi2(self, model: np.ndarray) -> float:
        """Weighted squared residual with the continuum coefficients solved by linear least squares."""
        m = self.mask
        design = model[m, None] * self.basis[m]
        w = np.sqrt(self.weight[m])
        coefficients = np.linalg.lstsq(design * w[:, None], self.flux[m] * w, rcond=None)[0]
        return float(np.sum(self.weight[m] * (self.flux[m] - design @ coefficients) ** 2))


def molecular_lines() -> dict:
    """Compiled molecular lines of the window: Payne Zero's own, with the APOGEE list for five molecules."""
    from payne_zero_synthesis import pipeline as pz

    native = pz.SynthesisPipeline._compile_molecular(WINDOW_NM[0], WINDOW_NM[1], SYNTHESIS_RESOLUTION)
    ratio, origin = float(native["log_grid_ratio"]), int(native["grid_origin_index"])
    grid_wave = lambda index: np.exp((np.asarray(index, np.float64) - 1 + origin) * ratio)
    with np.load(MOLECULAR_LINES) as lines:
        wave, species = lines["wavelength_vacuum_nm"], lines["species_code"]
        keep = (wave > grid_wave(1)) & (wave < grid_wave(native["center_index_1based"].max()))
        if not keep.all():
            raise ValueError("the molecular line table does not match the synthesis grid")
        frequency = LIGHT_SPEED_NM_S / wave
        strength = (10.0 ** lines["log_gf"] * 0.01502 / frequency).astype(np.float32).astype(np.float64)
        strength *= 10.0 ** lines["line_correction_dex"]
        extra = {"center_index_1based": (np.rint(np.log(wave) / ratio) - origin + 1).astype(np.int32),
                 "classical_line_strength": strength.astype(np.float32),
                 "species_code": species.astype(np.int16),
                 "lower_excitation_cm": lines["lower_excitation_cm"].astype(np.float32),
                 "margin_class": np.full(wave.size, 7, np.int16)}
    # The APOGEE list has no damping constants; each line takes the median of Payne Zero's
    # lines of the same molecule, scaled with frequency.
    for key in ("radiative_damping", "stark_damping", "van_der_waals_damping"):
        extra[key] = np.empty(wave.size, np.float32)
        for code in APOGEE_SPECIES:
            reference = native["species_code"] == code
            reference_frequency = np.median(LIGHT_SPEED_NM_S / grid_wave(native["center_index_1based"][reference]))
            chosen = species == code
            extra[key][chosen] = (np.median(native[key][reference]) * reference_frequency
                                  / frequency[chosen]).astype(np.float32)
    kept = ~np.isin(native["species_code"], APOGEE_SPECIES)
    return {key: (np.concatenate([native[key][kept], extra[key]]) if np.ndim(native[key]) else native[key])
            for key in native}


def line_bundle(device: str = "cpu", dtype: str = "float64"):
    """Synthesis invariants of the H band with the calibrated atomic and molecular lines."""
    from fitter.apogee.atomic_calibration import calibrated_window_invariants
    from payne_zero_synthesis import line_opacity, molecular_lines as ml, pipeline as pz

    base = pz.window_invariants_for(
        wl_start_nm=WINDOW_NM[0], wl_end_nm=WINDOW_NM[1], resolution=SYNTHESIS_RESOLUTION, molecular_lines=True,
        runtime_device=torch.device(device), work_dtype=torch.float64 if dtype == "float64" else torch.float32)
    base, _ = calibrated_window_invariants(base, ATOMIC_CALIBRATION)
    tables = np.load(pz._SYNTHESIS_TABLE_DIR / "line_profile_tables.npz", allow_pickle=False)
    catalog = ml.build_catalog_from_arrays(molecular_lines())
    catalog.center_index = line_opacity.nearest_grid_indices(
        base.synthesis_wavelength_nm, catalog.wavelength_nm).astype(np.int32)
    invariants = ml.precompute_invariants(
        catalog=catalog, wavelength_grid_nm=base.synthesis_wavelength_nm,
        harris_profile_h0_table=tables["harris_profile_h0_table"],
        harris_profile_h1_table=tables["harris_profile_h1_table"],
        harris_profile_h2_table=tables["harris_profile_h2_table"], runtime_device=torch.device(device))
    return dataclasses.replace(base, molecular_invariants=invariants, n_molecular=len(catalog))


class RebuiltModel:
    """Spectrum of the rebuilt network atmosphere at trial labels, on the pixels of an observation."""

    def __init__(self, observation, bundle, directory, device="cpu", dtype="float64"):
        self.observation, self.bundle, self.device, self.dtype = observation, bundle, device, dtype
        self.atmospheres = Path(directory) / "atmospheres"
        self.atmospheres.mkdir(parents=True, exist_ok=True)
        self._native, self._operator, self._rotation = {}, None, None
        self.evaluations = self.syntheses = 0

    @staticmethod
    def key(parameters):
        teff, logg, m_h, alpha_m, c_m, n_m, vmic = parameters[:7]
        return (round(float(teff)), *(round(float(x), 4) for x in (logg, m_h, alpha_m, c_m, n_m)),
                round(float(vmic), 3))

    def start(self, key):
        """Rebuilt starting profiles and the label row at the rounded labels of ``key``."""
        row = label_row(*key)
        return rebuild(predict_column_mass_temperature(row), row), row

    def synthesize(self, path):
        from payne_zero_synthesis.api import _surface_flux_per_wavelength_nm
        from payne_zero_synthesis.atmosphere import load_atmosphere_npz
        from payne_zero_synthesis.synthesis import synthesize_structured_atmosphere

        result, _ = synthesize_structured_atmosphere(
            load_atmosphere_npz(path), wavelength_start_nm=WINDOW_NM[0], wavelength_end_nm=WINDOW_NM[1],
            resolution=SYNTHESIS_RESOLUTION, molecular_lines=True, device=torch.device(self.device),
            dtype=getattr(torch, self.dtype), window_invariants=self.bundle)
        wavelength = np.asarray(result.wavelength_nm, np.float64)
        self.syntheses += 1
        return (wavelength, _surface_flux_per_wavelength_nm(wavelength, result.eddington_flux_total_per_frequency),
                _surface_flux_per_wavelength_nm(wavelength, result.eddington_flux_continuum_per_frequency))

    def native(self, key):
        if key not in self._native:
            path = self.atmospheres / ("t{}_g{:+.4f}_m{:+.4f}_a{:+.4f}_c{:+.4f}_n{:+.4f}_v{:.3f}.npz".format(*key))
            if not path.is_file():
                profile, row = self.start(key)
                save_product_structured_atmosphere(seed_atmosphere(profile, row), path, device="cpu", dtype="float64")
            self._native[key] = self.synthesize(path)
        return self._native[key]

    def project(self, native, rv, sigma, vsini):
        from fitter import ObservedSpectrumOperator, RotationalBroadening

        wavelength, total, continuum = native
        if self._rotation is None or not np.array_equal(self._rotation.wavelength_nm, wavelength):
            self._rotation = RotationalBroadening(wavelength, maximum_vsini_km_s=20.0, device="cpu",
                                                  dtype=torch.float64)
            self._operator = ObservedSpectrumOperator(
                wavelength, self.observation.wave_nm, resolving_power=INSTRUMENT_RESOLUTION, device="cpu",
                dtype=torch.float64)
        vsini = max(float(vsini), 0.0)
        total = self._rotation(torch.as_tensor(total), vsini_km_s=vsini)
        continuum = self._rotation(torch.as_tensor(continuum), vsini_km_s=vsini)
        self._operator.set_parameters(radial_velocity_km_s=float(rv), broadening_sigma_km_s=float(abs(sigma)))
        _, _, normalized = self._operator.convolve_fluxes(total, continuum)
        return normalized.detach().cpu().numpy()

    def __call__(self, parameters):
        self.evaluations += 1
        return self.project(self.native(self.key(parameters)), *parameters[7:])


class ConvergedModel:
    """Spectrum of the atmosphere converged from the rebuilt start at trial labels."""

    def __init__(self, rebuilt: RebuiltModel, directory, cap: int = 90):
        self.rebuilt, self.directory, self.cap = rebuilt, Path(directory), cap
        self.records = []

    def __call__(self, parameters):
        started = time.time()
        profile, row = self.rebuilt.start(self.rebuilt.key(parameters))
        path, iteration = solve_stable(self.directory / f"solve_{len(self.records):02d}", profile, row, self.cap)
        record = dict(parameters=dict(zip(PARAMETERS, map(float, parameters))), stable_iteration=iteration,
                      seconds=time.time() - started)
        self.records.append(record)
        if path is None:
            raise RuntimeError(f"solve not stable within {self.cap} iterations at {record['parameters']}")
        return self.rebuilt.project(self.rebuilt.synthesize(path), *parameters[7:])


def _velocity_start(observation, model, labels) -> float:
    native = model.native(model.key(labels))
    chi2 = lambda v: observation.chi2(model.project(native, v, BROADENING_START_KM_S, 3.0))
    coarse = np.arange(-30.0, 30.01, 1.0)
    v0 = coarse[int(np.argmin([chi2(v) for v in coarse]))]
    fine = np.arange(v0 - 1.0, v0 + 1.01, 0.1)
    return float(fine[int(np.argmin([chi2(v) for v in fine]))])


def fit_giant(spectrum_path, directory, start=None, *, device="cpu", dtype="float64", solve_cap=90,
              maximum_iterations=12, maximum_solves=4) -> dict:
    """Fit one mwmStar APOGEE spectrum of an M giant and write ``summary.json`` in ``directory``.

    ``start`` gives the starting labels (keys ``teff``, ``logg``, ``m_h``, ``alpha_m``, ``c_m``,
    ``n_m``, ``vmic_km_s``); the default is 3600 K, log g = 1.0 and [M/H] = -0.3. The label
    search uses rebuilt atmospheres. The ``converged`` entry of the summary holds the labels
    after the fit has continued from converged atmospheres, or an error if a solve did not meet
    the stability rule within ``solve_cap`` iterations; the ``search`` labels then stand.
    One fit needs about 20 GB of memory and about 45 minutes on four CPU cores.
    """
    from fitter import (FitConfiguration, NormalizedSpectrum, PhysicalAtmosphereConfiguration,
                        fit_normalized_spectrum, refine_with_physical_atmosphere)

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    observation = Observation(spectrum_path)
    model = RebuiltModel(observation, line_bundle(device, dtype), directory, device, dtype)
    first = {**DEFAULT_START, **(start or {})}
    lower = np.array([BOUNDS[p][0] if p in BOUNDS else -np.inf for p in PARAMETERS])
    upper = np.array([BOUNDS[p][1] if p in BOUNDS else np.inf for p in PARAMETERS])
    labels = np.clip([first[p] for p in PARAMETERS[:7]], lower[:7], upper[:7])
    started = time.time()
    velocity = _velocity_start(observation, model, labels)
    initial = np.array([*labels, velocity, BROADENING_START_KM_S, 3.0])
    lower[7], upper[7] = velocity - 5.0, velocity + 5.0
    spectrum = NormalizedSpectrum(wavelength=observation.wave_nm, flux=observation.flux,
                                  inverse_variance=observation.weight, mask=observation.mask)
    configuration = FitConfiguration(
        names=PARAMETERS, initial=initial, lower=lower, upper=upper,
        derivative_steps=np.array([20.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.5]),
        trust_half_width=np.array([150.0, 0.4, 0.3, 0.2, 0.2, 0.3, 0.5, 1.0, 1.5, 3.0]),
        maximum_iterations=maximum_iterations)
    search = fit_normalized_spectrum(spectrum, configuration, model, continuum_basis=observation.basis)
    on_bound = lambda p: [n for n, v, lo, hi in zip(PARAMETERS, p, lower, upper) if v <= lo + 1e-6 or v >= hi - 1e-6]
    summary = dict(
        spectrum=observation.path.name, start=dict(zip(PARAMETERS, map(float, initial))),
        pixels=int(observation.mask.sum()), continuum_coefficients=int(observation.basis.shape[1]),
        search=dict(parameters=dict(zip(PARAMETERS, map(float, search.parameters))),
                    on_bound=on_bound(search.parameters), chi2_per_pixel=float(search.mean_weighted_squared_residual),
                    stop_reason=search.stop_reason, syntheses=model.syntheses, seconds=time.time() - started))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    converged = ConvergedModel(model, directory / "solves", solve_cap)
    started = time.time()
    try:
        refined = refine_with_physical_atmosphere(
            spectrum, configuration, search, model, converged,
            PhysicalAtmosphereConfiguration(maximum_discrepancy_rms=2.0e-3, maximum_objective_degradation=0.1,
                                            minimum_predicted_objective_improvement=1.0e-3,
                                            maximum_physical_evaluations=maximum_solves),
            continuum_basis=observation.basis)
    except RuntimeError as error:
        summary["converged"] = dict(error=str(error), solves=converged.records, seconds=time.time() - started)
    else:
        np.save(directory / "model_flux.npy", refined.model_flux)
        summary["converged"] = dict(
            parameters=dict(zip(PARAMETERS, map(float, refined.parameters))), on_bound=on_bound(refined.parameters),
            chi2_per_pixel=float(refined.mean_weighted_squared_residual), stop_reason=refined.stop_reason,
            solves=converged.records, seconds=time.time() - started)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary
