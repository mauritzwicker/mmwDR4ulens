import numpy as np

from mmwDR4ulens.toolbox.exceptions import InvalidMicrolensingModel
from mmwDR4ulens.magnification.magnification_PSPL import compute_mag_this_model
from mmwDR4ulens.magnification.band_fluxes import get_band_fluxes
from mmwDR4ulens.astrometry.astrometric_model import compute_1d_signal, PI_E_MIN


def gaussian_nll(observed, model, error):
    observed, model, error = [np.asarray(x, dtype=float) for x in (observed, model, error)]
    if (observed.ndim != 1 or observed.shape != model.shape
            or observed.shape != error.shape or observed.size == 0):
        raise ValueError("Data, model and error must have matching 1D shapes.")
    if (not np.all(np.isfinite(observed)) or not np.all(np.isfinite(error)) or np.any(error <= 0)):
        raise ValueError("Data must be finite; errors must be finite and positive.")
    if not np.all(np.isfinite(model)):
        return np.inf
    return 0.5 * np.sum( ((observed - model) / error)**2 + 2.0 * np.log(error) + np.log(2.0 * np.pi) )


def objective_function_likelihood_PSPL(fitparams, photometric_data, 
                                               delta_pos,
                                               x_astro, errx_astro,
                                               trefpllx_jd,
                                               scanangle_phi_rad, design,
                                               x_earth_perp, v_earth_perp,
                                               photokys, astrokys, rGkys, fluxkys, logkys=(),
                                               allow_negative_blend=True,):

    if len(photokys) != 5 or len(astrokys) != 6:
        raise ValueError("This function requires PSPL's 5 photo + 6 astro parameters.")
    if len(rGkys) not in (0, 1):
        raise ValueError("rGkys must contain zero or one index.")

    fitparams = np.asarray(fitparams, dtype=float)
    if not np.all(np.isfinite(fitparams)):
        return np.inf
    if len(logkys):
        fitparams = fitparams.copy()
        fitparams[list(logkys)] = 10.0 ** fitparams[list(logkys)]
    fitparams_photo = fitparams[photokys]
    fitparams_astro = fitparams[astrokys]
    fitparams_flux = {
        name: fitparams[index] for name, index in fluxkys.items()
    }
    fitparams_rG = fitparams[rGkys]
    fit_flux = bool(fitparams_flux)
    blend_flux = "fblend" if fitparams_rG.size else "noblend"
    if (np.hypot(fitparams_photo[3], fitparams_photo[4]) <= PI_E_MIN
            or fitparams_photo[2] <= 0 or fitparams_astro[0] <= 0):
        return np.inf
    rG = float(fitparams_rG[0]) if fitparams_rG.size else 0.0
    if rG < 0:
        return np.inf

    nll = 0.0
    try:
        for band, (times, flux, err_flux) in photometric_data.items():
            A = compute_mag_this_model(times, fitparams_photo, delta_pos[band])
            f_source, f_blend = get_band_fluxes(
                A, flux, err_flux, band,
                fitparams_flux, rG, fit_flux, blend_flux, allow_negative_blend,
            )
            nll += gaussian_nll(flux, f_source * A + f_blend, err_flux)

        x_al_model = compute_1d_signal(
            fitparams_photo, fitparams_astro, trefpllx_jd,
            scanangle_phi_rad, design, rG,
            x_earth_perp, v_earth_perp,
        )
        nll += gaussian_nll(x_astro, x_al_model, errx_astro)
    except InvalidMicrolensingModel:
        return np.inf
    return(float(nll) if np.isfinite(nll) else np.inf)


def photometric_parameters_with_fixed(fitparams, photokys, photometric_fixed):
    '''
    t0, u0, tE, piEN, piEE: from the fit parameters, or the fixed value where the index is None
    '''
    return(np.array([photometric_fixed[i] if index is None else fitparams[index] for i, index in enumerate(photokys)], dtype=float))


def objective_function_likelihood_astrometry_PSPL(fitparams,
                                                  x_astro, errx_astro,
                                                  trefpllx_jd,
                                                  scanangle_phi_rad, design,
                                                  x_earth_perp, v_earth_perp,
                                                  photometric_fixed, photokys, astrokys, rG, logkys=(),):
    '''
    Astrometry only: the photometric parameters come from another fit (photokys index None := fixed)
    rG := lens flux / source flux in G, fixed
    '''
    if len(photokys) != 5 or len(astrokys) != 6:
        raise ValueError("This function requires PSPL's 5 photo + 6 astro parameters.")

    fitparams = np.asarray(fitparams, dtype=float)
    if not np.all(np.isfinite(fitparams)):
        return np.inf
    if len(logkys):
        fitparams = fitparams.copy()
        fitparams[list(logkys)] = 10.0 ** fitparams[list(logkys)]
    fitparams_photo = photometric_parameters_with_fixed(fitparams, photokys, photometric_fixed)
    fitparams_astro = fitparams[astrokys]
    if (np.hypot(fitparams_photo[3], fitparams_photo[4]) <= PI_E_MIN
            or fitparams_photo[2] <= 0 or fitparams_astro[0] <= 0):
        return np.inf

    try:
        x_al_model = compute_1d_signal(
            fitparams_photo, fitparams_astro, trefpllx_jd,
            scanangle_phi_rad, design, rG,
            x_earth_perp, v_earth_perp,
        )
        nll = gaussian_nll(x_astro, x_al_model, errx_astro)
    except InvalidMicrolensingModel:
        return np.inf
    return(float(nll) if np.isfinite(nll) else np.inf)


def log_prior_photometric(theta, photometric_priors=None):
    '''
    Gaussian priors on photometric parameters from the photometric fit: {index: (mean, sigma, fitted as log10)}
    A parameter fitted as log10 gets the Jacobian, so that the prior is Gaussian in the parameter itself.
    '''
    lp = 0.0
    if photometric_priors:
        for index, (mean, sigma, is_log10) in photometric_priors.items():
            value = 10.0 ** theta[index] if is_log10 else theta[index]
            lp += -0.5 * ((value - mean) / sigma)**2
            if is_log10:
                lp += np.log(value)
    return lp


def log_prior(theta, bounds):
    """
    Uniform priors inside the DE bounds.
    """
    for value, (lower, upper) in zip(theta, bounds):
        if not (lower <= value <= upper):
            return -np.inf

    return 0.0


def log_probability_MCMC_PSPL(theta, bounds, 
                            photometric_data, delta_pos,
                            x_astro, errx_astro, trefpllx_jd,
                            scanangle_phi_rad, design,
                            x_earth_perp, v_earth_perp,
                            photokys, astrokys, rGkys, fluxkys, logkys=(),
                            allow_negative_blend=True,
                            ):
    # Prior
    lp = log_prior(theta, bounds)

    if not np.isfinite(lp):
        return -np.inf

    # Your existing DE objective
    nll = objective_function_likelihood_PSPL(
        theta,
        photometric_data, 
        delta_pos,
        x_astro, errx_astro, trefpllx_jd,
        scanangle_phi_rad, design,
        x_earth_perp, v_earth_perp,
        photokys, astrokys, rGkys, fluxkys, logkys,
        allow_negative_blend,
        )

    if not np.isfinite(nll):
        return -np.inf

    # objective_function_DE = negative log likelihood
    return lp - nll


def log_probability_MCMC_astrometry_PSPL(theta, bounds,
                                         x_astro, errx_astro, trefpllx_jd,
                                         scanangle_phi_rad, design,
                                         x_earth_perp, v_earth_perp,
                                         photometric_fixed, photokys, astrokys, rG, logkys=(),
                                         photometric_priors=None,
                                         ):
    # Prior
    lp = log_prior(theta, bounds)

    if not np.isfinite(lp):
        return -np.inf
    lp += log_prior_photometric(theta, photometric_priors)

    nll = objective_function_likelihood_astrometry_PSPL(
        theta,
        x_astro, errx_astro, trefpllx_jd,
        scanangle_phi_rad, design,
        x_earth_perp, v_earth_perp,
        photometric_fixed, photokys, astrokys, rG, logkys,
        )

    if not np.isfinite(nll):
        return -np.inf

    return lp - nll
