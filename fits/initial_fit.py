'''
Starting point for an MCMC without differential evolution:
- photometric fit (annual parallax, pyLIMA geocentric frame at t0par) with TRF or LM, for both signs of u0
- astrometric parameters from the Gaia catalogue 5p solution
- an assumed thetaE (from the catalogue along-scan residuals, from pi_rel / piE, or a user value)
- the starting walkers spread around this point
'''

import numpy as np
import scipy.optimize

from mmwDR4ulens.magnification.magnification_PSPL import compute_mag_this_model
from mmwDR4ulens.magnification.band_fluxes import G_BAND
from mmwDR4ulens.fits import initial_LM_fit
from mmwDR4ulens.fits.parameter_bounds import BOUNDS
from mmwDR4ulens.astrometry.astrometric_model import convert_geocentric_to_heliocentric, extract_source_lens_params

PHOTO_NAMES = ['t0', 'u0', 'tE', 'piEN', 'piEE']
ASTRO_NAMES = ['thetaE', 'pmdec', 'pmra', 'parallax', 'drac', 'ddec']
# catalogue_5p order (astrometric model): drac, ddec, parallax, pmra, pmdec
CATALOGUE_INDEX = {'drac': 0, 'ddec': 1, 'parallax': 2, 'pmra': 3, 'pmdec': 4}


# ------------------------------------------------------------------------------------------------
# Photometric fit with annual parallax
# ------------------------------------------------------------------------------------------------
def band_fluxes_linear(A, flux, err_flux, band, blend_flux, allow_negative_blend):
    '''Source and blend flux of one band (same rules as the joint fit; the G-band blend is lens light >= 0).'''
    if blend_flux == 'noblend':
        q = A / err_flux
        return(float(np.dot(q, flux / err_flux) / np.dot(q, q)), 0.0)
    X = np.column_stack((A, np.ones_like(A))) / err_flux[:, None]
    if band == G_BAND or not allow_negative_blend:
        f_source, f_blend = scipy.optimize.nnls(X, flux / err_flux)[0]
    else:
        f_source, f_blend = np.linalg.lstsq(X, flux / err_flux, rcond=None)[0]
    return(float(f_source), float(f_blend))


def photometric_residuals(x, bands_data, deltas, blend_flux, allow_negative_blend, return_fluxes=False):
    '''x = [t0, u0, log10(tE), piEN, piEE] -> normalised residuals of all bands.'''
    params = np.array([x[0], x[1], 10.0 ** x[2], x[3], x[4]])
    residuals, fluxes = [], {}
    for band, (times, flux, err_flux) in bands_data.items():
        A = compute_mag_this_model(times, params, deltas[band])
        if not np.all(np.isfinite(A)):
            residuals.append(np.full(len(flux), 1e6))
            continue
        f_source, f_blend = band_fluxes_linear(A, flux, err_flux, band, blend_flux, allow_negative_blend)
        residuals.append((flux - f_source * A - f_blend) / err_flux)
        fluxes[band] = (f_source, f_blend)
    residuals = np.concatenate(residuals)
    return((residuals, fluxes) if return_fluxes else residuals)


def photometric_starts(event, sign):
    '''Starting points: t0, |u0|, tE from the static PSPL (LM fit or its initial guess), a grid of piE.'''
    band = event.band_LM
    t, f, ef = event.epoch_photo[band]
    if event.fit_LM_results is not None:
        t0, u0, tE = event.fit_LM_results['t0'], event.fit_LM_results['u0'], event.fit_LM_results['tE']
    else:
        (t0, u0, tE), _ = initial_LM_fit.initial_guess_PSPL(np.asarray(t), np.asarray(f), np.asarray(ef))
    u0 = float(np.clip(abs(u0), 0.01, 0.95)) * sign
    tE = float(np.clip(tE, BOUNDS['tE'][0] * 1.01, BOUNDS['tE'][1] * 0.99))
    starts = [[t0, u0, np.log10(tE), 0.02, 0.02]]
    for radius in (0.1, 0.3):
        for angle in np.deg2rad([45, 135, 225, 315]):
            starts.append([t0, u0, np.log10(tE), radius * np.cos(angle), radius * np.sin(angle)])
    return(starts)


def fit_photometry(event, user, sign, bands=None, method='trf'):
    '''
    Least-squares fit of the selected photometry with the PSPL + annual-parallax model at t0par,
    for one sign of u0 (TRF: bounded; LM: unbounded, solutions that change sign are discarded).
    Returns the best solution with errors from the covariance pinv(J^T J) * chi2 / dof (as pyLIMA).
    '''
    bands = list(event.epoch_photo.keys()) if bands is None else bands
    bands_data = {band: [np.asarray(v, dtype=float) for v in event.epoch_photo[band]] for band in bands}
    args = (bands_data, event.deltas_positions, user.blend_flux, user.allow_negative_blend)

    eps = 1e-4
    u0_bounds = (eps, BOUNDS['u0'][1]) if sign > 0 else (BOUNDS['u0'][0], -eps)
    lower = [BOUNDS['t0'][0], u0_bounds[0], np.log10(BOUNDS['tE'][0]), BOUNDS['piEN'][0], BOUNDS['piEE'][0]]
    upper = [BOUNDS['t0'][1], u0_bounds[1], np.log10(BOUNDS['tE'][1]), BOUNDS['piEN'][1], BOUNDS['piEE'][1]]

    best = None
    for x0 in photometric_starts(event, sign):
        x0 = np.clip(x0, np.array(lower) + 1e-9, np.array(upper) - 1e-9)
        try:
            if method == 'trf':
                result = scipy.optimize.least_squares(photometric_residuals, x0, args=args, method='trf', bounds=(lower, upper),
                                                      x_scale='jac', max_nfev=20000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
            elif method == 'lm':
                result = scipy.optimize.least_squares(photometric_residuals, x0, args=args, method='lm',
                                                      max_nfev=20000, xtol=1e-10, ftol=1e-10, gtol=1e-10)
            else:
                raise ValueError("initial_fit_method must be 'trf' or 'lm'.")
        except (ValueError, np.linalg.LinAlgError) as error:
            if 'initial_fit_method' in str(error):
                raise
            continue
        if np.sign(result.x[1]) != sign or not np.all(np.isfinite(result.fun)):
            continue
        chi2 = float(np.sum(result.fun ** 2))
        if best is None or chi2 < best[0]:
            best = (chi2, result)
    if best is None:
        return(None)

    chi2, result = best
    _, fluxes = photometric_residuals(result.x, *args, return_fluxes=True)
    dof = max(len(result.fun) - 5 - 2 * len(bands), 1)
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * chi2 / dof
    errors = np.sqrt(np.clip(np.diag(covariance), 0, None))
    t0, u0, log_tE, piEN, piEE = result.x
    tE = 10 ** log_tE
    params = np.array([t0, u0, tE, piEN, piEE])
    params_err = np.array([errors[0], errors[1], tE * np.log(10) * errors[2], errors[3], errors[4]])
    rG = 0.0
    if G_BAND in fluxes and user.blend_flux == 'fblend':
        rG = max(fluxes[G_BAND][1], 0.0) / fluxes[G_BAND][0]
    fs_G = 1.0 / (1.0 + rG) if user.blend_flux == 'fblend' else 1.0
    return({'u0_sign': sign, 'method': method, 'bands': bands,
            'params': dict(zip(PHOTO_NAMES, params)), 'errors': dict(zip(PHOTO_NAMES, params_err)),
            'chi2': chi2, 'dof': dof, 'fluxes': fluxes, 'rG': rG, 'fs_G': fs_G,
            'success': bool(result.success), 'message': str(result.message)})


# ------------------------------------------------------------------------------------------------
# Starting thetaE
# ------------------------------------------------------------------------------------------------
def thetaE_from_catalogue_residuals(event, fs_G=1.0):
    '''
    Along-scan residuals of the data with respect to the Gaia catalogue 5p solution, binned per transit.
    The largest shift of a dark lens is thetaE / sqrt(8) (at u = sqrt(2)), diluted by blending by about fs.
    Returns (thetaE, amplitude, noise); thetaE = None if there is no signal above the noise.
    '''
    epoch_astro = event.epoch_astro
    phi = np.asarray(epoch_astro['phi_rad'], dtype=float)
    track = event.design_matrix @ event.catalogue_5p
    model = track[0] * np.sin(phi) + track[1] * np.cos(phi)
    x = np.asarray(epoch_astro['centroid_pos_al'], dtype=float)
    err = np.asarray(epoch_astro['centroid_pos_error_al'], dtype=float)
    transit = np.asarray(epoch_astro['transit_id'])
    times = np.asarray(epoch_astro['t_astro_JD'], dtype=float)
    res_t, err_t, t_t = [], [], []
    for tid in np.unique(transit):
        m = transit == tid
        w = 1.0 / err[m] ** 2
        res_t.append(np.sum(w * (x[m] - model[m])) / np.sum(w))
        err_t.append(1.0 / np.sqrt(np.sum(w)))
        t_t.append(np.mean(times[m]))
    order = np.argsort(t_t)
    res_t, err_t, t_t = np.array(res_t)[order], np.array(err_t)[order], np.array(t_t)[order]
    # noise per transit: from transits of the same visit (< 2 d apart), whose microlensing shift is the same;
    # this includes the attitude noise that the formal errors miss
    pairs = np.diff(t_t) < 2.0
    noise = np.median(err_t)
    if pairs.sum() >= 5:
        diffs = np.diff(res_t)[pairs]
        noise = max(noise, 1.4826 * np.median(np.abs(diffs - np.median(diffs))) / np.sqrt(2.0))
    res_t = np.abs(res_t)
    amplitude = np.percentile(res_t, 95)
    signal = np.sqrt(max(amplitude ** 2 - (2.0 * noise) ** 2, 0.0))
    if signal < 3.0 * noise:
        return(None, amplitude, noise)
    return(float(np.sqrt(8.0) * signal / max(fs_G, 0.1)), amplitude, noise)


def thetaE_from_pi_rel(event, piE, lens_distance_fraction=0.5, apply_zeropoint=True):
    '''
    thetaE = pi_rel / piE with pi_rel = varpi_S (D_S / D_L - 1) and D_L = lens_distance_fraction * D_S,
    varpi_S from the catalogue (zero point corrected if applied).
    '''
    varpi_S = event.catalogue_5p[2] - (event.parallax_zeropoint_value()[0] if apply_zeropoint else 0.0)
    if not np.isfinite(varpi_S) or varpi_S < 0.02:
        varpi_S = 0.1
    x = float(np.clip(lens_distance_fraction, 0.01, 0.99))
    pi_rel = varpi_S * (1.0 / x - 1.0)
    return(float(pi_rel / max(piE, 1e-3)), varpi_S, pi_rel)


def starting_thetaE(event, user, piE, fs_G):
    method = user.thetaE_init_method
    info = {'method': method}
    if method == 'value':
        if user.thetaE_init_value is None:
            raise ValueError("thetaE_init_method = 'value' needs thetaE_init_value.")
        thetaE = float(user.thetaE_init_value)
    elif method in ('residuals', 'pi_rel'):
        thetaE = None
        if method == 'residuals':
            thetaE, amplitude, noise = thetaE_from_catalogue_residuals(event, fs_G)
            info.update({'catalogue_residual_95pct_mas': amplitude, 'transit_noise_mas': noise})
            if thetaE is None:
                print('thetaE start: no astrometric signal above the noise in the catalogue residuals -> pi_rel method')
                info['method'] = 'pi_rel (fallback)'
        if thetaE is None:
            thetaE, varpi_S, pi_rel = thetaE_from_pi_rel(event, piE, user.lens_distance_fraction, user.apply_parallax_zeropoint)
            info.update({'varpi_S': varpi_S, 'pi_rel': pi_rel, 'lens_distance_fraction': user.lens_distance_fraction})
    else:
        raise ValueError("thetaE_init_method must be 'residuals', 'pi_rel' or 'value'.")
    low, high = BOUNDS['thetaE']
    thetaE_clipped = float(np.clip(thetaE, low * 1.05, high / 1.05))
    if thetaE_clipped != thetaE:
        print('thetaE start {0:.3f} mas clipped to the bounds -> {1:.3f} mas'.format(thetaE, thetaE_clipped))
    info['thetaE'] = thetaE_clipped
    return(thetaE_clipped, info)


# ------------------------------------------------------------------------------------------------
# Catalogue solution -> source 5p
# ------------------------------------------------------------------------------------------------
def source_5p_from_catalogue(event, photo_values, thetaE, rG):
    '''
    The Gaia catalogue 5p solution describes the light centroid. With lens light (rG = F_lens / F_source in G)
    the baseline centroid is (source + rG * lens) / (1 + rG) and lens = source + Delta, where Delta (offset at the
    reference epoch, pi_rel, mu_rel) follows from the microlensing parameters. Hence
        source_5p = catalogue_5p - rG / (1 + rG) * Delta
    (for rG = 0 the source 5p is the catalogue solution). Order: drac, ddec, parallax, pmra, pmdec.
    '''
    catalogue = np.array(event.catalogue_5p, dtype=float)
    if rG <= 0:
        return(catalogue)
    photo = [photo_values[name] for name in PHOTO_NAMES]
    helio = convert_geocentric_to_heliocentric(event.trefpllx, *photo, event.xperp_earth_parallax, event.vperp_earth_parallax)
    source0, lens0 = extract_source_lens_params(helio, thetaE, 0.0, 0.0, 0.0, 0.0, 0.0)
    delta = np.array(lens0) - np.array(source0)
    return(catalogue - rG / (1.0 + rG) * delta)


# ------------------------------------------------------------------------------------------------
# Starting point and walkers in the fit-parameter space
# ------------------------------------------------------------------------------------------------
def starting_point(fit, photo_values, photo_errors, thetaE, rG, fluxes):
    '''
    Starting vector and the 1-sigma spread of the walkers, in the fit-parameter space
    (log10 parameters as log10). thetaE gets a log-normal spread (user.thetaE_init_spread_dex).
    '''
    user, event = fit.user, fit.event
    inflation = user.init_catalogue_error_inflation
    if inflation is None:
        inflation = max(1.0, event.catalogue_ruwe if np.isfinite(event.catalogue_ruwe) else 1.0)
    source_5p = source_5p_from_catalogue(event, photo_values, thetaE, rG)
    x0, sigma = [], []
    for name, (lower, upper) in zip(fit.fit_parameter_names, fit.bounds_formatted):
        is_log = name.startswith('log10_')
        phys = name[len('log10_'):] if is_log else name
        width = upper - lower
        if phys in PHOTO_NAMES:
            value, err = photo_values[phys], photo_errors.get(phys, np.nan) * user.init_spread_photometry
            if is_log:
                value, err = np.log10(value), err / (value * np.log(10))
        elif phys == 'thetaE':
            value = np.log10(thetaE) if is_log else thetaE
            err = np.nan        # log-normal, drawn separately
        elif phys in CATALOGUE_INDEX:
            value = source_5p[CATALOGUE_INDEX[phys]]
            err = event.catalogue_5p_errors[CATALOGUE_INDEX[phys]] * inflation
        elif phys == 'rG':
            value, err = rG, max(0.05, 0.3 * rG)
        elif phys.startswith('fsource_'):
            value = fluxes[phys[len('fsource_'):]][0]
            err = 0.01 * abs(value)
        elif phys.startswith('fblend_'):
            value = fluxes[phys[len('fblend_'):]][1]
            err = 0.01 * max(abs(value), 0.01 * abs(fluxes[phys[len('fblend_'):]][0]))
        else:
            raise ValueError('No starting value for {0}'.format(name))
        if not np.isfinite(err) or err <= 0:
            err = 1e-3 * width
        x0.append(float(np.clip(value, lower + 1e-6 * width, upper - 1e-6 * width)))
        sigma.append(float(min(err, 0.1 * width)))
    return(np.array(x0), np.array(sigma))


def initial_walkers(fit, x0, sigma, nwalkers, log_probability, rng=None, max_tries=2000):
    '''Walkers around x0 (Gaussian with sigma, log-normal in thetaE), inside the bounds, with finite log-probability.'''
    rng = np.random.default_rng() if rng is None else rng
    lower = np.array([b[0] for b in fit.bounds_formatted])
    upper = np.array([b[1] for b in fit.bounds_formatted])
    i_theta = fit.astrokys[0]
    theta_is_log = fit.fit_parameter_names[i_theta].startswith('log10_')
    spread_dex = fit.user.thetaE_init_spread_dex
    p0 = np.empty((nwalkers, len(x0)))
    scale = 1.0
    for i in range(nwalkers):
        for attempt in range(max_tries):
            trial = x0 + scale * sigma * rng.standard_normal(len(x0))
            dex = scale * spread_dex * rng.standard_normal()
            trial[i_theta] = x0[i_theta] + dex if theta_is_log else x0[i_theta] * 10 ** dex
            if np.all(trial >= lower) and np.all(trial <= upper) and np.isfinite(log_probability(trial)):
                p0[i] = trial
                break
            if attempt % 200 == 199:
                scale *= 0.5
        else:
            raise RuntimeError('Could not place walker {0} at a finite log-probability around the starting point.'.format(i))
    return(p0)
