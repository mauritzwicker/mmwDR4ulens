import numpy as np
import scipy.optimize

from mmwDR4ulens.toolbox.exceptions import InvalidMicrolensingModel

G_BAND = "gaiaG_G"


def get_band_fluxes(A, flux, err_flux, band,
                    fitparams_flux, rG, fit_flux, blend_flux, allow_negative_blend=True):
    '''
    Source and blend flux of one band for the magnification A.
    G band: f_blend = rG * f_source (lens light, rG >= 0), or 0 for noblend.
    Other bands (fblend): linear least squares; f_blend may be negative if allow_negative_blend
    (as in pyLIMA), otherwise non-negative least squares.
    '''
    A = np.asarray(A, dtype=float)
    flux = np.asarray(flux, dtype=float)
    err_flux = np.asarray(err_flux, dtype=float)
    if (A.ndim != 1 or A.shape != flux.shape or A.shape != err_flux.shape
            or A.size == 0):
        raise ValueError("Photometry must contain nonempty, matching 1D arrays.")
    if (not np.all(np.isfinite(flux)) or not np.all(np.isfinite(err_flux)) or np.any(err_flux <= 0)):
        raise ValueError("Clean photometry and use finite, positive errors.")
    if not np.all(np.isfinite(A)):
        raise InvalidMicrolensingModel("Invalid magnification.")

    with_blend = blend_flux == "fblend"
    if fit_flux:
        f_source = fitparams_flux[f"fsource_{band}"]
        if not with_blend:
            f_blend = 0.0
        elif band == G_BAND:
            f_blend = rG * f_source
        else:
            f_blend = fitparams_flux[f"fblend_{band}"]
    elif not with_blend or band == G_BAND:
        ratio = rG if with_blend else 0.0
        q = (A + ratio) / err_flux
        f_source = np.dot(q, flux / err_flux) / np.dot(q, q)
        f_blend = ratio * f_source
    else:
        X = np.column_stack((A, np.ones_like(A))) / err_flux[:, None]
        if allow_negative_blend:
            f_source, f_blend = np.linalg.lstsq(X, flux / err_flux, rcond=None)[0]
        else:
            f_source, f_blend = scipy.optimize.nnls(X, flux / err_flux)[0]

    negative_blend_allowed = allow_negative_blend and band != G_BAND
    if (not np.all(np.isfinite([f_source, f_blend]))
            or f_source <= 0 or (f_blend < 0 and not negative_blend_allowed)):
        raise InvalidMicrolensingModel("Invalid source or blend flux.")
    return float(f_source), float(f_blend)
