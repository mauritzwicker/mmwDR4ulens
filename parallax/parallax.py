import numpy as np

from astropy.coordinates import get_body_barycentric_posvel, spherical_to_cartesian
from astropy import constants as astronomical_constants
from astropy.time import Time

from mmwDR4ulens.parallax.jpl_horizons import horizons_barycentric_positions

AU = astronomical_constants.au.value
EARTH_RADIUS = astronomical_constants.R_earth.value


# - Define Eart and North Vectors
def construct_insky_vectors(ra_rad, dec_rad):
    '''
    Define East and West
    '''
    # East and West positions
    target_angles_in_the_sky = [ra_rad, dec_rad]
    target = np.array([np.cos(target_angles_in_the_sky[1]) * np.cos(target_angles_in_the_sky[0]),
                    np.cos(target_angles_in_the_sky[1]) * np.sin(target_angles_in_the_sky[0]),
                    np.sin(target_angles_in_the_sky[1])])
    east_pylima = np.array([-np.sin(target_angles_in_the_sky[0]), np.cos(target_angles_in_the_sky[0]), 0.0])
    north_pylima = np.cross(target, east_pylima)
    return(east_pylima, north_pylima)


# - Determine Earth Position and Speed at Parallax Reference Time
def calc_xv_earth_perp(tref_jd_g, north_dir, east_dir):
    '''
    removed from inside loop
    calculate x_earth_perp and v_earth_perp needed for geo->helio conversion
    '''
    # Get the Earth Position for these times!
    t0par_jd = Time(tref_jd_g, format='jd', scale='tcb')

    x_earth_3d, v_earth_3d = get_body_barycentric_posvel('earth', t0par_jd)
    #unpack from astropy CartesianRepresentation
    x_earth_3d = x_earth_3d.get_xyz().value
    v_earth_3d = v_earth_3d.get_xyz().value

    x_earth_n = np.dot(x_earth_3d, north_dir)
    x_earth_e = np.dot(x_earth_3d, east_dir)
    v_earth_n = np.dot(v_earth_3d, north_dir)
    v_earth_e = np.dot(v_earth_3d, east_dir)

    x_earth_perp = np.array([x_earth_n, x_earth_e])
    v_earth_perp = np.array([v_earth_n, v_earth_e])
    return(x_earth_perp, v_earth_perp)


# - Precomupte the Parallax Offset Values
def precompute_pllx_values(times_jd, t0_parallax_jd, north, east, space_tel=False, sat_name='Gaia', tel_position=None):
    '''
    times_jd := the time for photometry [JD]

    space_tel := if it is a space telescope or not
    '''
    time_jd_reference = Time(times_jd, format='jd', scale='tcb')
    # Earth position at observation times
    earth_position_speed = get_body_barycentric_posvel('earth', time_jd_reference)
    earth_positions = earth_position_speed[0].xyz.value.T

    if space_tel:
        spacecraft_barycentric = horizons_barycentric_positions(sat_name, time_jd_reference)
        # Earth -> spacecraft vector, in AU.
        earth_to_spacecraft = (spacecraft_barycentric - earth_positions)
        # Preserve your existing pyLIMA parallax convention.
        telescope_positions = -earth_to_spacecraft
    else:
        if tel_position is None:
            tel_position_default = [-EARTH_RADIUS, 0.57, 49.49]
            tel_position = tel_position_default
        # - Sidereal Time
        sidereal_type = 'mean'
        sidereal_times = time_jd_reference.sidereal_time(sidereal_type,'greenwich').value / 24 * 2 * np.pi
        # - Find earth Telescope Positions
        altitude, longitude, latitude = tel_position
        radius = (EARTH_RADIUS + altitude) / AU
        longitude_rad = longitude * np.pi / 180.0
        latitude_rad = latitude * np.pi / 180.0
        telescope_longitudes = longitude_rad - sidereal_times
        x, y, z = spherical_to_cartesian(r=radius, lat=latitude_rad, lon=telescope_longitudes)
        telescope_positions = -np.c_[x.value, y.value, z.value]

    delta_north = 0
    delta_east = 0

    # Earth position AND velocity at the SINGLE reference epoch
    time_ref = Time(t0_parallax_jd, format='jd', scale='tcb')
    earth_pos_ref, earth_vel_ref = get_body_barycentric_posvel('earth', time_ref)

    earth_position_ref = earth_pos_ref.xyz.value
    earth_velocity_ref = earth_vel_ref.xyz.value

    # pyLIMA annual-parallax convention
    sun_position = -earth_positions
    sun_position_ref = -earth_position_ref
    sun_velocity_ref = -earth_velocity_ref

    delta_sun = (
        sun_position
        - (times_jd - t0_parallax_jd)[:, None] * sun_velocity_ref
        - sun_position_ref
    )

    annual_positions = delta_sun

    delta_north += np.dot(annual_positions, north)
    delta_east += np.dot(annual_positions, east)

    delta_north += np.dot(telescope_positions, north)
    delta_east += np.dot(telescope_positions, east)

    deltas_positions = np.array([delta_north, delta_east])

    return(deltas_positions)
