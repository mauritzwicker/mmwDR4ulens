# mmwDR4ulens examples

Notebooks that query Gaia DR4 and fit microlensing events with the joint photometric + astrometric model of `mmwDR4ulens`.

## Setup

Run the notebooks from this folder (`mmwDR4ulens/examples/`). The first cell adds the folder that contains `mmwDR4ulens` to the path:

```python
sys.path.insert(0, os.path.abspath('../..'))
```

If your working directory is not `examples/` (e.g. in VS Code), use the absolute path of that folder instead.

Packages: `numpy`, `pandas`, `scipy`, `matplotlib`, `astropy`, `astroquery`, `emcee`, `corner`, `pyarrow` (the example data are pandas pickles with Arrow-backed columns).

Network access:
- Gaia ESA Archive (`gea.esac.esa.int`): notebooks 01–03.
- JPL Horizons (Gaia orbit): every notebook that prepares an event (all except 01 and 02).

## Data and outputs

```
examples/
├── data/dr4_<source_id>/                         # written by 02 (and 03)
│   ├── gaia_source_Catalog_Xmatch_<source_id>.pkl
│   ├── epoch_astrometry_<source_id>.pkl
│   ├── epoch_photometry_<source_id>.pkl
│   └── bhtom_<source_id>.csv                     # your BHTOM export (10 only)
├── outputs/
│   ├── vari_microlensing_dr4.csv                 # 01
│   ├── vari_microlensing_selection.csv           # 01
│   ├── screening_catalogue_residuals.csv         # 03
│   └── <source_id>/<run>/                        # fits (JointFit.save) and comparisons
└── outputs_injection/<source_id>/<run>/          # 06: fits of simulated data
```

Keep the `dr4_<source_id>` folder name: `compare_event` and `compare_event_methods` look for `gaia_source` there. Use `user.path_data = 'data'` and `user.dir_data = 'dr4_<source_id>'`.

The notebooks use GaiaDR3-ULENS-001 (Gaia DR4 6059400613544951552), whose data are in `data/dr4_6059400613544951552/` (with a BHTOM export for notebook 10). Set `source_id` to any other DR4 source (e.g. one selected in 01) after downloading its data with 02.

## Notebooks

| Notebook | What it does | Needs |
|---|---|---|
| `01_find_events_in_vari_microlensing` | Query `gaiadr4.vari_microlensing`, sky map, t<sub>E</sub>–G<sub>0</sub>, select events | – |
| `02_download_event_data` | `gaia_source` row, epoch astrometry and photometry (DataLink) of one event, saved for the loader | 01 (or a `source_id`) |
| `03_screen_candidates_with_catalogue_residuals` | Download a batch of events, residuals of the catalogue 5p solution, θ<sub>E</sub> estimate, ranking | 01 |
| `04_epoch_astrometry_anatomy` | CCD-level vs AGIS-used vs per-transit astrometry, scan angles, catalogue 5p residuals | 02 |
| `05_parallax_frames_and_ephemeris` | t0par options, geocentric → heliocentric, Gaia vs Earth parallax, JPL Horizons vs L2 orbit | 02 |
| `00_quickstart` | One joint fit: starting point, MCMC, results | 02 |
| `06_injection_recovery` | Simulate an event on the real scan law, fit it, compare with the truth | 02 |
| `07_blend_vs_noblend` | Fits without blend and with lens light, `compare_event` | 02 |
| `08_starting_strategies` | DE vs TRF u0+ / u0− starts for both blend models, `compare_event_methods` | 02 |
| `09_astrometry_only_with_external_photometry` | Astrometry only, photometric parameters fixed or with priors on π<sub>E</sub> | 02 |
| `10_adding_followup_photometry` | Add BHTOM photometry (here WISE W1, W2), fit Gaia only vs Gaia + follow-up | 02, BHTOM export |
| `11_derived_parameters_and_zeropoint` | Lens mass, distances, effect of the parallax zero point | a blend fit from 00 or 07 |

Suggested order: 01 → 02 → 04 → 05 → 00 → 06 → 07 → 08 → 09 → 10 → 11 (03 any time after 01).

## Notes

- **Quick-look settings.** The fitting notebooks use `mcmc_nsteps = 2000` and `de_max_iteration = 300` (defaults 10000 and 20000), so the MCMC warns that the chains are shorter than 50 autocorrelation times. Use the defaults for results.
- **Starting point.** The fits start the MCMC from the photometric fit with parallax + the Gaia catalogue 5p (`user.mcmc_start = 'initial'`). 00 and 07 fit both signs of u0 and keep the higher log-probability: the sign preferred by the photometry alone (`initial_u0_sign = 'best'`) need not be the best joint solution. The DE start can stop in a local minimum (it stops when the population energies agree within `de_atol`); compare starts with 08, and check that no parameter sits at its bound.
- **Changing settings of a prepared event.** `JointFit(event, user)` prepares the event with `event.user`. After changing `phot_selected`, `t0par` or `photometric_parameters`, set `event.user = user` and call `event.prepare()` first (as in 09 and 10).
- **Plot formats.** The notebooks save PNG only (`user.plot_formats = ['png']`): PDF corner plots of long chains need several GB of memory.
- **Follow-up photometry.** Do not add `GSA(G)` together with the DR4 G band: it is the same Gaia data.
- Runs accumulate in `outputs/<source_id>/` (06 writes to `outputs_injection/`, so fits of simulated data are not mixed with the real ones). `compare_event` and `compare_event_methods` use the latest complete run of each kind unless `run_dirs` is given.
- The BHTOM export contains public survey photometry (2MASS, (NEO)WISE, ASAS-SN, ATLAS, Gaia, SkyMapper, DECaPS); acknowledge BHTOM and the surveys when using it.
