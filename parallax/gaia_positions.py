'''
JPL Horizons for Parallax Calaculations
'''

from astropy import constants
import astropy.units as u
from astropy.coordinates import get_body_barycentric

from mmwDR4ulens.parallax.jpl_horizons import horizons_barycentric_positions


def get_gaia_positions(time_tcb, use_ephem=False):
    # for t get Gaia positions
    if use_ephem:
        return horizons_barycentric_positions("Gaia", time_tcb)
    else:
        # - from astromet
        earth_sun_mass_ratio = (constants.M_earth/constants.M_sun).value

        earth_barycentric_astromet = get_body_barycentric('earth',time_tcb).xyz.to_value(u.au).T
        l2corr = 1 + (earth_sun_mass_ratio / 3)**(1 / 3)
        gaia_barycentric_astromet = (l2corr * earth_barycentric_astromet)
        # bs == gaia_barycentric_astromet in astromet
        return(gaia_barycentric_astromet)
