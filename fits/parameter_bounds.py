'''
Prepare Things for the fit
'''

from astropy.time import Time
import numpy as np

from mmwDR4ulens.magnification.band_fluxes import G_BAND

BOUNDS = {'t0': [Time(2014.0, format='decimalyear').jd, Time(2022.0, format='decimalyear').jd],
        #   't0': [Time(2014.56, format='decimalyear').jd, Time(2020.05, format='decimalyear').jd],
        #   'u0': [-3.0, 3.0],
        #   'u0': [-1.0, 1.0],
          'u0': [-2.5, 2.5],
          'tE': [5, 1000],
          'log10_tE': [np.log10(5), np.log10(1000)],
          'rho': [5 * 10 ** -5, 0.05],
          'log10_rho': [np.log10(5 * 10 ** -5,), np.log10(0.05)],
          'piEN': [-1.0, 1.0],
          'piEE': [-1.0, 1.0],
          'thetaE': [0.01, 10],
          'log10_thetaE': [np.log10(0.01), np.log10(10)],
          'pmdec': [-30, 30],
          'pmra': [-30, 30],
          'parallax': [0.01, 1.0],
          'drac': [-30.0, 30.0],
          'ddec': [-30.0, 30.0],
        #   'rG': [0.0, 2.0], # flux ratio (fblend / fsource)
          'rG': [0.0, 5.0], # flux ratio (fblend / fsource)
        #   'rG': [0.0, 100.0], # flux ratio (fblend / fsource)
          }

MODELPARMS_PHOTO = {'PSPL': ['t0', 'u0', 'tE', 'piEN', 'piEE'],
                    'FSPL': ['t0', 'u0', 'tE', 'piEN', 'piEE', 'rho'],}
MODELPARMS_ASTRO = {'PSPL': ['thetaE', 'pmdec', 'pmra', 'parallax', 'drac', 'ddec'],
                    'FSPL': ['thetaE', 'pmdec', 'pmra', 'parallax', 'drac', 'ddec'],}
MODELPARMS_PHOTO_LOG10 = {'PSPL': ['t0', 'u0', 'log10_tE', 'piEN', 'piEE'],
                          'FSPL': ['t0', 'u0', 'log10_tE', 'piEN', 'piEE', 'log10_rho'],}
MODELPARMS_ASTRO_LOG10 = {'PSPL': ['log10_thetaE', 'pmdec', 'pmra', 'parallax', 'drac', 'ddec'],
                          'FSPL': ['log10_thetaE', 'pmdec', 'pmra', 'parallax', 'drac', 'ddec'],}

PARAMETER_LABELS = {'t0': r'$t_0$',
                    'u0': r'$u_0$',
                    'tE': r'$t_E$',
                    'log10_tE': r'$log_{10}(t_E)$',
                    'rho': r'$\rho$',
                    'log10_rho': r'$log_{10}(\rho)$',
                    'piEN': r'$\pi_{E,N}$',
                    'piEE': r'$\pi_{E,E}$',
                    'thetaE': r'$\theta_E$',
                    'log10_thetaE': r'$log_{10}(\theta_E)$',
                    'pmdec': r'$\mu_{\delta,S}$',
                    'pmra': r'$\mu_{\alpha*,S}$',
                    'parallax': r'$\varpi_S$',
                    'drac': r'$\Delta\alpha^*_S$',
                    'ddec': r'$\Delta\delta_S$',
                    'rG': r'$r_G$',
                    }


def model_parameters(model, use_log10=False):
    if use_log10:
        photo_keys = MODELPARMS_PHOTO_LOG10
        astro_keys = MODELPARMS_ASTRO_LOG10
    else:
        photo_keys = MODELPARMS_PHOTO
        astro_keys = MODELPARMS_ASTRO
    if model not in photo_keys:
        raise ValueError(f"Unknown model: {model}")
    return(photo_keys[model], astro_keys[model])


def parameter_labels(names):
    labels = []
    for name in names:
        if name in PARAMETER_LABELS:
            labels.append(PARAMETER_LABELS[name])
        elif name.startswith('fsource_'):
            labels.append(r'$f_S$ ' + name[len('fsource_'):].split('_')[-1])
        elif name.startswith('fblend_'):
            labels.append(r'$f_B$ ' + name[len('fblend_'):].split('_')[-1])
        else:
            labels.append(name)
    return(labels)


def physical_names(names):
    return([name[len('log10_'):] if name.startswith('log10_') else name for name in names])


def prepare_bounds(model='PSPL', bounds_de=None, incl_flux=False, phot_data=None, incl_blend='noblend', use_log10=False, allow_negative_blend=True):
    if incl_blend not in ("noblend", "fblend"):
        raise ValueError("incl_blend must be 'noblend' or 'fblend'.")
    if bounds_de is None:
        bounds_de = BOUNDS

    photo_keys, astro_keys = model_parameters(model, use_log10)

    with_blend = incl_blend == "fblend"

    bounds = {
        "photo": {name: bounds_de[name] for name in photo_keys},
        "astro": {name: bounds_de[name] for name in astro_keys},
        "fratio": {"rG": bounds_de["rG"]} if with_blend else {},
        "flux": {},
    }
    if incl_flux:
        if not phot_data:
            raise ValueError("Explicit flux fitting requires photometric data.")
        for band, (_, flux, _) in phot_data.items():
            flux = np.asarray(flux, dtype=float)
            if flux.ndim != 1 or flux.size == 0 or not np.all(np.isfinite(flux)):
                raise ValueError(f"Invalid photometry for {band}.")
            upper = float(np.max(flux))
            if upper <= 0:
                raise ValueError(f"A positive flux bound is needed for {band}.")
            bounds["flux"][f"fsource_{band}"] = (0.0, upper)
            if with_blend and band != G_BAND:
                bounds["flux"][f"fblend_{band}"] = (-upper if allow_negative_blend else 0.0, upper)

    bounds_formatted = []
    bounds_cntr = {}
    for group in bounds.values():
        for name, limits in group.items():
            bounds_cntr[name] = len(bounds_formatted)
            bounds_formatted.append(limits)
    return(bounds, bounds_formatted, bounds_cntr)


# - Astrometry only: photometric parameters from another fit (pyLIMA, geocentric)
PHOTOMETRIC_INPUT_NAMES = ['t0', 'u0', 'tE', 'piEN', 'piEE']


def check_photometric_parameters(photometric_parameters, photometric_parameter_errors=None):
    missing = [name for name in PHOTOMETRIC_INPUT_NAMES + ['t0par'] if photometric_parameters.get(name) is None]
    if missing:
        raise ValueError('photometric_parameters is missing {0}.'.format(missing))
    values = np.array([float(photometric_parameters[name]) for name in PHOTOMETRIC_INPUT_NAMES])
    if not np.all(np.isfinite(values)) or values[2] <= 0 or np.hypot(values[3], values[4]) == 0:
        raise ValueError('photometric_parameters: tE must be positive and piE different from zero.')
    if ('fsource' in photometric_parameters) != ('fblend' in photometric_parameters):
        raise ValueError("photometric_parameters: give both 'fsource' and 'fblend' or neither.")
    if 'fsource' in photometric_parameters and not (photometric_parameters['fsource'] > 0 and photometric_parameters['fblend'] >= 0):
        raise ValueError('photometric_parameters: fsource must be positive and fblend not negative.')
    for name, sigma in (photometric_parameter_errors or {}).items():
        if name not in PHOTOMETRIC_INPUT_NAMES:
            raise ValueError('photometric_parameter_errors: unknown parameter {0}, use {1}.'.format(name, PHOTOMETRIC_INPUT_NAMES))
        if not sigma > 0:
            raise ValueError('photometric_parameter_errors: the error of {0} must be positive.'.format(name))
    return(values)


def prepare_bounds_astrometry(model='PSPL', bounds_de=None, use_log10=False, photometric_parameters=None, photometric_parameter_errors=None, n_sigma=10.0):
    '''
    Astrometry only: the astrometric parameters, plus the photometric parameters that have errors
    (fitted with Gaussian priors, within +- n_sigma). All other photometric parameters are fixed.
    '''
    if bounds_de is None:
        bounds_de = BOUNDS
    photo_keys, astro_keys = model_parameters(model, use_log10)
    errors = photometric_parameter_errors or {}

    bounds = {"photo": {}, "astro": {name: bounds_de[name] for name in astro_keys}}
    for name in photo_keys:
        name_phys = physical_names([name])[0]
        if name_phys not in errors:
            continue
        value, sigma = float(photometric_parameters[name_phys]), float(errors[name_phys])
        lower, upper = value - n_sigma * sigma, value + n_sigma * sigma
        if name_phys == 'tE':
            lower = max(lower, 0.01 * value)
        if name.startswith('log10_'):
            lower, upper = np.log10(lower), np.log10(upper)
        bounds["photo"][name] = [lower, upper]

    bounds_formatted = []
    bounds_cntr = {}
    for group in bounds.values():
        for name, limits in group.items():
            bounds_cntr[name] = len(bounds_formatted)
            bounds_formatted.append(limits)
    return(bounds, bounds_formatted, bounds_cntr)
