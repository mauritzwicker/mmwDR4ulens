import numpy as np

from astropy.time import Time
import astropy.units as u

from mmwDR4ulens.toolbox.exceptions import InvalidMicrolensingModel

EPOCH = Time(2017.5, format='jyear', scale='tcb')
PI_E_MIN = 1e-12


# - Create the design matrix
def construct_design_matrix(ra_rad, dec_rad, bs, dt_year):
    p0 = np.array([-np.sin(ra_rad), np.cos(ra_rad), 0.0])
    q0 = np.array([
        -np.cos(ra_rad) * np.sin(dec_rad),
        -np.sin(ra_rad) * np.sin(dec_rad),
        np.cos(dec_rad),
    ])

    ts = np.asarray(dt_year, dtype=float)
    bs = np.asarray(bs, dtype=float)  # Barycentric spacecraft positions, AU

    design_matrix = np.zeros((2, ts.size, 5))

    # Position offsets
    design_matrix[0, :, 0] = 1.0
    design_matrix[1, :, 1] = 1.0

    # Parallax
    design_matrix[0, :, 2] = -(bs @ p0)
    design_matrix[1, :, 2] = -(bs @ q0)

    # Proper motion: barycentrically corrected years since reference epoch
    design_matrix[0, :, 3] = ts
    design_matrix[1, :, 4] = ts

    return design_matrix


def get_angle(vec1, vec2):
    cross = vec1[0] * vec2[1] - vec1[1] * vec2[0]
    return np.arctan2(cross, np.dot(vec1, vec2))


def convert_geocentric_to_heliocentric(t0par_jd, t0_jd_g, u0_g, tE_day_g, piEN_g, piEE_g, x_earth_perp, v_earth_perp):
    '''
    Convert the Geocentric Microlensign Parameters (pyLIMA) to heliocentric (astromet)
    
    t0par_jd := the parallax reference time in JD
    t0_jd_g := t0 in geocentric coordiantes
    tE_day_g := tE in geocentric coordiantes in days
    piEN_g := piEN in geocentric coordiantes
    piEE_g := piEE in geocentric coordiantes
    x_earth_perp, v_earth_perp := calculated 
    '''
    t0_rjd_g = t0_jd_g - 2450000
    t0par_rjd = t0par_jd - 2450000

    piE_g = np.array([piEN_g, piEE_g], dtype=float)
    piE = np.hypot(piEN_g, piEE_g)

    if not np.isfinite(piE) or piE <= PI_E_MIN:
        raise InvalidMicrolensingModel('Microlensing parallax is zero or invalid.')
    if not np.isfinite(tE_day_g) or tE_day_g <= 0:
        raise InvalidMicrolensingModel('tE must be finite and positive.')

    x_earth_perp = x_earth_perp*piE

    x_earth_perp_norm = np.linalg.norm(x_earth_perp)

    tE_day_helio_inverse = ((piE_g / piE) / tE_day_g + v_earth_perp * piE)
    helio_speed = np.hypot(*tE_day_helio_inverse)
    # Detect cancellation relative to the terms being added.
    speed_scale = (1.0 / tE_day_g + piE * np.hypot(*v_earth_perp))
    speed_tol = 64 * np.finfo(float).eps * speed_scale
    if not np.isfinite(helio_speed) or helio_speed <= speed_tol:
        raise InvalidMicrolensingModel('Heliocentric velocity is zero or invalid.')
    piE_helio = piE * (tE_day_helio_inverse / helio_speed)
    piEN_helio, piEE_helio = piE_helio
    tE_helio = 1.0 / helio_speed

    # direction of x_earth_perp in (tau, beta) coords
    phi = get_angle(piE_g, -x_earth_perp)
    # direction of helio motion in (tau, beta) coords
    delta_phi = get_angle(piE_g, piE_helio)

    # x_earth_perp expressed in (tau, beta) coords
    x_earth_perp_taub = np.array([x_earth_perp_norm*np.cos(phi) , x_earth_perp_norm*np.sin(phi)])

    # projected Sun, Earth positions at t0par
    vec_earth_t0par = [-(t0_rjd_g - t0par_rjd)/tE_day_g, u0_g]
    vec_sun_t0par = vec_earth_t0par - x_earth_perp_taub

    # projecting Sun position on the direction of helio source-lens motion
    l = -vec_sun_t0par
    v = np.array([np.cos(delta_phi), np.sin(delta_phi)])
    c = np.dot(l,v)/np.dot(v,v)

    t0_helio_rjd = t0par_rjd + c*tE_helio
    u_vec = l - c*v

    # final correction for u0 sign
    sgn_u = 1
    if((get_angle(v,u_vec) > 0 ) and (get_angle(v,u_vec) < np.pi)):
        sgn_u = -1
    u0_helio = np.linalg.norm(u_vec)*sgn_u
    
    return(t0_helio_rjd, tE_helio, u0_helio, piEN_helio, piEE_helio)


def extract_source_lens_params(helio_params, theta_E, pmdec_source, pmra_source, parallax_source, drac_source, ddec_source):
    '''
    Extract parameters of the microlensing event and the 5p of the source and lens
    '''
    t0_helio_rjd, tE_day_helio, u0_helio, piEN_helio, piEE_helio = helio_params
    t0_helio_jd = t0_helio_rjd+ 2450000

    # conversion to years
    y = (1.0*u.year).to(u.day).value
    t0_helio = Time(t0_helio_jd, format='jd')
    tE_yr_helio = tE_day_helio/y

    # relative motion
    piE_helio = np.sqrt(piEN_helio**2 + piEE_helio**2)
    pi_rel = piE_helio * theta_E

    mu_rel = theta_E / tE_yr_helio # mas/yr
    mu_rel_n = mu_rel * piEN_helio / piE_helio
    mu_rel_e = mu_rel * piEE_helio / piE_helio

    # lens motion
    pmdec_lens = mu_rel_n + pmdec_source
    pmra_lens = mu_rel_e + pmra_source

    # parallaxes
    parallax_lens = parallax_source + pi_rel

    # 5. Determine Offset
    # Need to determine the offset of the lens (ddrac and ddece)
    mu_source_minus_lens = np.array([pmra_source - pmra_lens, pmdec_source - pmdec_lens])
    offset_t0 = mu_source_minus_lens*(t0_helio.jyear-EPOCH.jyear)

    offset_u0_dir = [mu_source_minus_lens[1], -mu_source_minus_lens[0]]
    offset_u0 = offset_u0_dir/np.linalg.norm(offset_u0_dir) * u0_helio * theta_E  # separation at t0
    offset_mas = offset_t0 - offset_u0

    lens_minus_source_drac = offset_mas[0]
    lens_minus_source_ddec = offset_mas[1]
    drac_lens = drac_source + lens_minus_source_drac
    ddec_lens = ddec_source + lens_minus_source_ddec

    source_5p = [drac_source, ddec_source, parallax_source, pmra_source, pmdec_source]
    lens_5p = [drac_lens, ddec_lens, parallax_lens, pmra_lens, pmdec_lens]
    return(source_5p, lens_5p)


def onsky_2d_track_wblend_with_ml(source_inputs1, source_inputs2, lr, thetaE_inp, design):
    '''
    If we have define two objects, we can get the observed track here
    '''
    sourcedrac, sourceddec, sourceparallax, sourcepmra, sourcepmdec = source_inputs1
    blenddrac, blendddec, blendparallax, blendpmrac, blendpmdec = source_inputs2

    # p0, q0 sent here
    # design sent here
    xij = design
    r5d = np.array([sourcedrac, sourceddec, sourceparallax, sourcepmra, sourcepmdec])
    dracs, ddecs = xij@r5d

    # track of the blend
    r5d_blend = np.array([blenddrac, blendddec, blendparallax, blendpmrac, blendpmdec])
    dracs_blend, ddecs_blend = xij@r5d_blend  # all in mas

    # track & amplification of the light center
    ddec_ulens = dracs - dracs_blend
    drac_ulens = ddecs - ddecs_blend
    x = ddec_ulens/thetaE_inp
    y = drac_ulens/thetaE_inp
    u = np.sqrt(x**2+y**2)
    ampl = (u**2 + 2)/(u*np.sqrt(u**2+4))
    th_plus = 0.5 * (u + (u**2 + 4)**0.5)
    th_minus = 0.5 * (u - (u**2 + 4)**0.5)
    A_plus = (u**2+2)/(2*u*(u**2+4)**0.5) + 0.5

    A_minus = A_plus - 1
    ddec_plus, drac_plus = th_plus * ddec_ulens / u, th_plus * drac_ulens / u
    ddec_minus, drac_minus = th_minus * ddec_ulens / u, th_minus * drac_ulens / u
    ddec_centroid, drac_centroid = (ddec_plus*A_plus + ddec_minus*A_minus) / (A_plus + A_minus), (drac_plus*A_plus + drac_minus*A_minus)/(A_plus + A_minus)
    dracs_img_rel, ddecs_img_rel = ddec_centroid, drac_centroid

    dracs_img, ddecs_img = dracs_img_rel + dracs_blend, ddecs_img_rel + ddecs_blend
    mag_diff = -2.5*np.log10(ampl)

    # blending - if lens light is significant
    if lr > 0:
        light_ratio = lr/ampl # blend light / source light (amplified)
        dracs_blended = (dracs_img + light_ratio * dracs_blend) / (1 + light_ratio)
        ddecs_blended = (ddecs_img + light_ratio * ddecs_blend) / (1 + light_ratio)
        mag_diff = -2.5*np.log10(lr+ampl)
        dracs, ddecs = dracs_blended, ddecs_blended
    else:
        dracs, ddecs = dracs_img, ddecs_img
    return(dracs, ddecs, mag_diff)


def calculate_1d_ml_track(source_5p, lens_5p, blendl, theta_E, design, observation_phis_rad):
    # Microlensing
    ml_track_x, ml_track_y, ml_delta_mag = onsky_2d_track_wblend_with_ml(source_5p, lens_5p, blendl, theta_E, design)
    ml_track_obs = ml_track_x * np.sin(observation_phis_rad) + ml_track_y * np.cos(observation_phis_rad)

    return(ml_track_obs)


def compute_1d_signal(initial_params_photo, initial_params_astro,
                      trefpllx, observation_phis_rad, design,
                      rG, x_earth_perp, v_earth_perp):
    if not np.isfinite(rG) or rG < 0:
        raise InvalidMicrolensingModel("Invalid G-band flux ratio.")
    helio_params = convert_geocentric_to_heliocentric(trefpllx, *initial_params_photo, x_earth_perp, v_earth_perp,)
    source_5p, lens_5p = extract_source_lens_params(helio_params, *initial_params_astro,)
    return calculate_1d_ml_track(source_5p, lens_5p, rG, initial_params_astro[0], design, observation_phis_rad,)


def compute_2d_tracks(initial_params_photo, initial_params_astro,
                      trefpllx, design,
                      rG, x_earth_perp, v_earth_perp):
    helio_params = convert_geocentric_to_heliocentric(trefpllx, *initial_params_photo, x_earth_perp, v_earth_perp,)
    source_5p, lens_5p = extract_source_lens_params(helio_params, *initial_params_astro,)
    source_track = design@np.array(source_5p)
    lens_track = design@np.array(lens_5p)
    dracs, ddecs, mag_diff = onsky_2d_track_wblend_with_ml(source_5p, lens_5p, rG, initial_params_astro[0], design)

    # unlensed light center of source and lens: a 5p track
    baseline_5p = (np.array(source_5p) + rG * np.array(lens_5p)) / (1.0 + rG)

    tracks = {'helio_params': helio_params,
              'source_5p': source_5p, 'lens_5p': lens_5p, 'baseline_5p': list(baseline_5p),
              'source_track': source_track, 'lens_track': lens_track,
              'centroid_track': np.array([dracs, ddecs]),
              'baseline_track': design@baseline_5p,
              }
    return(tracks)
