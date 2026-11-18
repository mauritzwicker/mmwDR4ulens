import numpy as np

def magnitude_to_flux(magnitude, ZERO_POINT=27.4):
    return(10 ** ((ZERO_POINT - magnitude) / 2.5))
def error_magnitude_to_error_flux(error_magnitude, flux):
    return(np.abs(error_magnitude * flux * np.log(10) / 2.5))
def flux_to_magnitude(flux, ZERO_POINT=27.4):
    return(ZERO_POINT - 2.5 * np.log10(flux))
def error_flux_to_error_magnitude(error_flux, flux):
    return(np.abs(2.5 * error_flux / (flux * np.log(10))))
