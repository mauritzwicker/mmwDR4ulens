'''
run the initial LM fit for t0_guess
'''

import numpy as np
import scipy.optimize
import scipy.signal

def pspl_magnification(time, t0, u0, tE):
    '''Paczynski magnification, static (no parallax).'''
    u2 = ((time - t0) / tE) ** 2 + u0 ** 2
    return((u2 + 2) / np.sqrt(u2 * (u2 + 4)))

def linear_fluxes(magnification, flux, err_flux):
    w = 1.0 / err_flux ** 2
    f_source = np.sum(w * magnification * flux) / np.sum(w * magnification ** 2)
    f_blend = 0.0
    return(f_source, f_blend)


def initial_guess_PSPL(time, flux, err_flux):
    '''[t0, u0, tE], f_source guess. Simplified from pyLIMA initial_guess_PSPL (no blend).'''
    # baseline / source flux
    fs_guess = np.median(flux)

    # t0: brightest point of the lightly smoothed curve (3 points, degree 1, as pyLIMA)
    flux_clean = scipy.signal.savgol_filter(flux, 3, 1) if len(flux) >= 3 else flux
    t0_guess = time[np.argmax(flux_clean)]

    # u0 from the peak magnification
    Amax = np.max(flux_clean) / fs_guess
    if (Amax <= 1.0) or np.isnan(Amax):
        Amax = 1.1
    u0_guess = np.sqrt(-2 + 2 * np.sqrt(1 - 1 / (1 - Amax ** 2)))

    # tE from the width at half amplification (pyLIMA "Method 1")
    half_magnification = 0.5 * (Amax + 1)
    below = flux < fs_guess * half_magnification
    after = np.where((time > t0_guess) & below)[0]
    before = np.where((time < t0_guess) & below)[0]
    u_half = np.sqrt(-2 + 2 * np.sqrt(1 + 1 / (half_magnification ** 2 - 1)) - u0_guess ** 2)
    if len(after) and len(before):
        tE_guess = (time[after[0]] - time[before[-1]]) / (2 * u_half)
    elif len(after):
        tE_guess = (time[after[0]] - t0_guess) / u_half
    elif len(before):
        tE_guess = (t0_guess - time[before[-1]]) / u_half
    else:
        tE_guess = 20.0
    if not np.isfinite(tE_guess) or tE_guess <= 0:
        tE_guess = 20.0
    return [float(t0_guess), float(u0_guess), float(tE_guess)], float(fs_guess)


def fit_PSPL_LM(time, flux, err_flux):
    time, flux, err_flux = [np.asarray(x, dtype=float) for x in (time, flux, err_flux)]
    good = np.isfinite(time) & np.isfinite(flux) & np.isfinite(err_flux) & (err_flux > 0)
    order = np.argsort(time[good])
    time, flux, err_flux = time[good][order], flux[good][order], err_flux[good][order]

    guess, _ = initial_guess_PSPL(time, flux, err_flux)

    # LM has no bounds: fit log10(tE) so that tE stays positive. u0 enters only as u0**2.
    def residuals(params):
        t0, u0, log_tE = params
        A = pspl_magnification(time, t0, u0, 10 ** log_tE)
        f_source, f_blend = linear_fluxes(A, flux, err_flux)
        return (flux - f_source * A - f_blend) / err_flux

    start = [guess[0], guess[1], np.log10(guess[2])]
    lm_fit = scipy.optimize.least_squares(residuals, start, method='lm', max_nfev=50000, xtol=10 ** -10, ftol=10 ** -10, gtol=10 ** -10)

    t0, u0, log_tE = lm_fit.x
    u0, tE = abs(u0), 10 ** log_tE
    A = pspl_magnification(time, t0, u0, tE)
    f_source, f_blend = linear_fluxes(A, flux, err_flux)

    chi2 = float(np.sum(lm_fit.fun ** 2))
    dof = len(time) - 3 - 1
    # pyLIMA: covariance = pinv(J^T J) * chi2 / dof
    covariance = np.linalg.pinv(lm_fit.jac.T @ lm_fit.jac) * chi2 / dof
    err_t0, err_u0, err_log_tE = np.sqrt(np.diag(covariance))
    return {
        't0': float(t0), 'err_t0': float(err_t0),
        'u0': float(u0), 'err_u0': float(err_u0),
        'tE': float(tE), 'err_tE': float(tE * np.log(10) * err_log_tE),
        'f_source': float(f_source), 'f_blend': float(f_blend),
        'chi2': chi2, 'dof': dof, 'guess': list(guess),
        'success': bool(lm_fit.success),
    }


def parallax_reference_time(time, flux, err_flux):
    ''' LM fit to determine tref for Parallax'''
    fit = fit_PSPL_LM(time, flux, err_flux)
    return float(np.round(fit['t0'])), fit
