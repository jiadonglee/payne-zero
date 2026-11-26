# Payne Zero for M giants

Atmospheres and APOGEE fits of M giants at 3000–4000 K, as described in
J. Li & Y.-S. Ting, *The Payne Zero Project II: A robust atmosphere solver for
M giants*.

The package has three steps.

| step | function | what it does |
| --- | --- | --- |
| start | `starting_atmosphere` | A network predicts the column mass and temperature from eight labels. A rebuild computes the gas pressure, electron density, Rosseland opacity and radiative acceleration with Payne Zero physics at the full composition. |
| solve | `solve_stable` | The solver iterates from the start. Every five iterations it compares the atmosphere and its TiO spectrum at 665–667 nm with the previous check, and stops when two successive checks agree. |
| fit | `apogee.fit_giant` | A bounded Gauss–Newton fit of an `mwmStar` APOGEE spectrum. The label search uses rebuilt atmospheres, and the fit continues from converged atmospheres at the fitted labels. |

## Installation

Install Payne Zero as described in the repository README, then add the two
packages the fits need:

```bash
python -m pip install -e ".[mgiant]"
```

## Use

```python
import payne_zero_mgiant as mgiant

start, row = mgiant.starting_atmosphere(teff=3600, logg=1.0, m_h=-0.3, alpha_m=0.0,
                                        c_m=0.0, n_m=0.2, vmic_km_s=2.0)
path, iteration = mgiant.solve_stable("runs/example", start, row)
```

`start` holds the six starting profiles on the 80 standard layers. `path` is the
converged atmosphere in the format `payne_zero_synthesis` reads, and `iteration`
the iteration at which the stability rule holds. Both are `None` if the rule does
not hold within 90 iterations.

```python
from payne_zero_mgiant import apogee

summary = apogee.fit_giant("examples/data/mwmStar-0.6.0-125997576.fits", "runs/alf_tau")
```

The fit varies $T_{\rm eff}$, $\log g$, [M/H], [α/M], [C/M], [N/M], the
microturbulence, the radial velocity, a Gaussian broadening and $v\sin i$, with
[O/M] = [α/M]. One solve needs about 20 GB of memory. One fit takes about 45
minutes on four CPU cores. [`examples/mgiant_apogee_fit.ipynb`](../examples/mgiant_apogee_fit.ipynb)
walks through the fit of α Tau.

## Range

The network was trained on converged atmospheres at $T_{\rm eff}$ = 3000–4000 K,
$\log g$ = 0.5–2.5 and [M/H] = −1.0 to +0.5, with [α/M], [C/M], [N/M] and [O/M]
varied. The fit bounds are the same. Below 3300 K at $\log g$ > 1.5 the solver
often does not meet the stability rule within 90 iterations; the fit then keeps
the labels of the search with rebuilt atmospheres and reports the failed solve.

## Data

| file | contents |
| --- | --- |
| `data/two_profile_checkpoint.pt` | the network for column mass and temperature |
| `data/apogee_molecular_lines.npz` | CN, CO, OH, C₂ and FeH lines at 1510–1700 nm from the APOGEE DR17 line list (Smith et al. 2021, AJ 161, 254), in vacuum wavelengths, with the CN, CO and OH oscillator strengths calibrated on APOGEE M giants |

The atomic lines use the Sun and Arcturus calibration in
`linelist_calibration/data/sun_arcturus_fts_hband_shared.npz`.
