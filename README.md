# mmwDR4ulens

Joint modelling of Gaia DR4 photometric and astrometric microlensing events.

**Wicker et al. (in prep.)**

Fit the Gaia DR4 epoch photometry (G, BP, RP) and the along-scan epoch astrometry of a microlensing event.
PSPL model including annual parallax and, optionally, light from the lens. 
Ground-based follow-up photometry can be added. 
From the fit it derives the Einstein radius, the microlensing parallax, the lens mass and the distances to the lens and the source.

_The code was originally written and tested by a human (me). Once this was done it was formatted into a clean object oriented repository using Anthropic's Claude Opus 5.5 with more figures and more extensive outputs. This has also been extensively tested._

## Features

- Loading of the Gaia DR4 `gaia_source` row, epoch astrometry and epoch photometry of a source
- PSPL model with annual parallax for Gaia (space) and ground-based photometry
- Astrometric model of the centroid shift, with or without lens light (blend)
- Fits: differential evolution or a photometric initial fit, followed by MCMC (`emcee`)
- Astrometry-only fits with photometric parameters from another fit
- Derived parameters: θ<sub>E</sub>, π<sub>E</sub>, M<sub>L</sub>, D<sub>L</sub>, D<sub>S</sub> (with the Gaia DR4 parallax zero point)
- Comparison of fits (blend models, starting methods)

## Requirements

`numpy`, `scipy`, `pandas`, `matplotlib`, `astropy`, `astroquery`, `emcee`, `corner`, `pyarrow` (to read the example data)

## Usage

```python
from mmwDR4ulens import UserInputs, Event, JointFit

user = UserInputs()
user.source_id = 6059400613544951552
user.path_data = 'data'
user.dir_data = 'dr4_6059400613544951552'
user.blend_flux = 'fblend'          # or 'noblend'
user.mcmc_start = 'initial'         # or 'DE'

event = Event(user)
fit = JointFit(event)
fit.run_initial_fit()               # or fit.run_DE()
fit.run_MCMC()
fit.plot_MCMC()
fit.save()
```

The data can be downloaded with `mmwDR4ulens.data.query_DR4.download_event(source_id, 'data')`.

## Examples

See [`examples/`](examples/README.md) for notebooks: querying the Gaia DR4 microlensing catalogue, downloading event data, inspecting the epoch astrometry, fitting, injection and recovery, model comparison, follow-up photometry and derived parameters.

## References

- pyLIMA: Bachelet et al. 2017, AJ, 154, 203 — https://github.com/ebachelet/pyLIMA
- astromet: Penoyre & Everall — https://github.com/zpenoyre/astromet.py

## Citation

If you use this code, please cite Wicker et al. (in prep.).

## Contact

For questions contact mwicker@astrouw.edu.pl
