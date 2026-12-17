'''
Load the DR4 data
'''
from astropy.time import Time
import astropy.units as u
import numpy as np
import os
import pandas as pd

T0_GAIA = Time('2010-01-01T00:00:00', format='isot', scale='tcb')
T_REF = Time('2017.5', format='jyear', scale='tcb')

def convert_gaia_times(row, ky_conv='obs_time_tcb'):
    # Preserve the input mask
    obs_ma = np.ma.asarray(row[ky_conv])
    obs_mask = np.ma.getmaskarray(obs_ma)

    # Temporary values are needed because Astropy Time cannot directly use
    # masked integer arrays here. The mask is reapplied to every output.
    obs_ns = np.asarray(obs_ma.filled(0), dtype=np.int64)

    sec, ns = np.divmod(obs_ns, 1_000_000_000)
    t_obs = T0_GAIA + sec * u.s + ns * u.ns

    jd_tcb = np.ma.array(np.asarray(t_obs.tcb.jd), mask=obs_mask.copy())

    decimalyear_tcb = np.ma.array(np.asarray(t_obs.tcb.decimalyear), mask=obs_mask.copy())

    bary_corr = row['obs_time_bary_corr']

    if pd.isna(bary_corr) or np.ma.is_masked(bary_corr):
        # No barycentric correction: mask every barycentric output
        full_mask = np.ones(obs_ns.shape, dtype=bool)
        bjd_tcb = np.ma.array(np.zeros(obs_ns.shape, dtype=float), mask=full_mask)
        decimalyear_bary_tcb = np.ma.array(np.zeros(obs_ns.shape, dtype=float), mask=full_mask)
        dt_year_from_2017_5 = np.ma.array(np.zeros(obs_ns.shape, dtype=float), mask=full_mask)
    else:
        bary_ns = obs_ns + np.int64(bary_corr)
        sec_bary, ns_bary = np.divmod(bary_ns, 1_000_000_000)
        t_bary = T0_GAIA + sec_bary * u.s + ns_bary * u.ns
        bjd_tcb = np.ma.array(np.asarray(t_bary.tcb.jd), mask=obs_mask.copy())
        decimalyear_bary_tcb = np.ma.array(np.asarray(t_bary.tcb.decimalyear), mask=obs_mask.copy())
        dt_year_from_2017_5 = np.ma.array(np.asarray((t_bary - T_REF).to_value(u.yr)), mask=obs_mask.copy())

    return pd.Series({
        'jd_tcb': jd_tcb,
        'decimalyear_tcb': decimalyear_tcb,
        'bjd_tcb': bjd_tcb,
        'decimalyear_bary_tcb': decimalyear_bary_tcb,
        'dt_year_from_2017_5': dt_year_from_2017_5,
    })

def flatten_masked(values):
    """Convert a numeric array or array of MaskedArrays into one 1D MaskedArray."""
    if hasattr(values, 'to_numpy'):
        values = values.to_numpy()
    # Already one numerical MaskedArray
    if np.ma.isMaskedArray(values) and values.dtype != object:
        return np.ma.asarray(values, dtype=float).ravel()
    values = np.asarray(values)
    # Ordinary numerical array
    if values.dtype != object:
        return np.ma.asarray(values, dtype=float).ravel()
    # Object array containing arrays or MaskedArrays
    parts = [np.ma.asarray(value, dtype=float).ravel() for value in values.ravel()]
    return np.ma.concatenate(parts)

def expand_row_scalar(row_values, template_values):
    """
    Repeat one scalar value per row so it matches the flattened per-row arrays.
    """
    if hasattr(row_values, 'to_numpy'):
        row_values = row_values.to_numpy()
    if hasattr(template_values, 'to_numpy'):
        template_values = template_values.to_numpy()
    row_values = np.asarray(row_values, dtype=object).ravel()
    template_values = np.asarray(template_values, dtype=object).ravel()
    if len(row_values) != len(template_values):
        raise ValueError(
            f'Number of rows differs: values={len(row_values)}, '
            f'template={len(template_values)}'
        )
    expanded = []
    for value, template in zip(row_values, template_values):
        template_ma = np.ma.asarray(template)
        n_measurements = template_ma.size

        value_ma = np.ma.asarray(value)
        if value_ma.size != 1:
            raise ValueError('Each parallax_factor_al entry must contain one scalar value.')
        value_data = float(np.asarray(np.ma.getdata(value_ma), dtype=float).ravel()[0])
        value_mask = bool(np.ma.getmaskarray(value_ma).ravel()[0])
        expanded.append(np.ma.array(np.full(n_measurements, value_data), mask=np.full(n_measurements, value_mask),))

    return np.ma.concatenate(expanded)


def load_epoch_astrometry(path_data, fn_data):
    '''
    Load the epoch astrometry
    '''
    full_load_path = os.path.join(path_data, fn_data)

    if not os.path.exists(full_load_path):
        print('Select a Real File [NOT {0}]'.format(fn_data))
        return(None)
    else:
        print('Loading selected file [{0}]'.format(fn_data))
        df = pd.read_pickle(full_load_path)
        print('File Loaded: {0} rows'.format(len(df)))
    return(df)

def format_epoch_astrometry(df):
    '''
    format the epoch astrometry data
    '''

    # - Scan Angle [degres]
    #   masked arrays
    phi_deg = df['scan_pos_angle'].to_numpy()

    # - Times (TCB)
    converted_times = df.apply(convert_gaia_times, axis=1)
    df = df.drop(columns=converted_times.columns, errors='ignore')
    df = pd.concat([df, converted_times], axis=1)
    t_obs = df['decimalyear_tcb'].to_numpy()
    dt_obs_ref = df['dt_year_from_2017_5'].to_numpy()

    # - Centroid Position AL
    #   masked arrays
    centroid_pos_al = df['centroid_pos_al'].to_numpy()
    # - Error Centroid Position AL
    #   masked arrays
    centroid_pos_error_al = df['centroid_pos_error_al'].to_numpy()

    # - Parallax Factors
    #   single value per row
    parallax_factor_al = df['parallax_factor_al'].to_numpy()
    parallax_factor_ac = df['parallax_factor_ac'].to_numpy()
    transit_id = df['transit_id'].to_numpy()

    # - Data used by AGIS AL
    #   masked arrays
    used_by_agis_al = df['used_by_agis_al'].to_numpy()

    # - Gates
    # 12 = that first ccd thing (AF?)
    # 0 = science data
    gates = df['gates'].to_numpy()

    # Since parallax_factor_al is not per CCD we want to expand it!
    parallax_factor_al_ma = expand_row_scalar(parallax_factor_al, centroid_pos_al)
    parallax_factor_ac_ma = expand_row_scalar(parallax_factor_ac, centroid_pos_al)
    transit_id_ma = expand_row_scalar(transit_id, centroid_pos_al)

    # Flatten them from shape (N, 10) to (10*N)
    t_ma = flatten_masked(t_obs)
    dt_ma = flatten_masked(dt_obs_ref)
    x_ma = flatten_masked(centroid_pos_al)
    xerr_ma = flatten_masked(centroid_pos_error_al)
    phi_deg_ma = flatten_masked(phi_deg)
    gates_ma = flatten_masked(gates)

    phi_rad_ma = np.ma.array(np.deg2rad(phi_deg_ma.data), mask=np.ma.getmaskarray(phi_deg_ma),)

    # Now we have all the flattened masks we should need
    # we want to sort them
    sort_id = np.argsort(t_ma)
    t_ma = t_ma[sort_id]
    dt_ma = dt_ma[sort_id]
    x_ma = x_ma[sort_id]
    xerr_ma = xerr_ma[sort_id]
    phi_deg_ma = phi_deg_ma[sort_id]
    phi_rad_ma = phi_rad_ma[sort_id]
    parallax_factor_al_ma = parallax_factor_al_ma[sort_id]
    parallax_factor_ac_ma = parallax_factor_ac_ma[sort_id]
    transit_id_ma = transit_id_ma[sort_id]
    gates_ma = gates_ma[sort_id]

    full_astro_data = {
        't_decimalyear_tcb': t_ma,
        't_astro_JD': Time(t_ma, format='decimalyear', scale='tcb').jd,
        'dt_obs_ref': dt_ma,
        'centroid_pos_al': x_ma,
        'centroid_pos_error_al': xerr_ma,
        'phi_deg': phi_deg_ma,
        'phi_rad': phi_rad_ma,
        'parallax_factor_al': parallax_factor_al_ma,
        'parallax_factor_ac': parallax_factor_ac_ma,
        'transit_id': transit_id_ma,
        'gates': gates_ma,
    }


    # Now get the mask for which are used by AGIS -> only take that data
    used_ma = flatten_masked(used_by_agis_al)
    used_ma = used_ma[sort_id]

    if not (
        t_ma.size
        == dt_ma.size
        == x_ma.size
        == xerr_ma.size
        == phi_rad_ma.size
        == parallax_factor_al_ma.size
        == parallax_factor_ac_ma.size
        == transit_id_ma.size
        == gates_ma.size
        == used_ma.size
    ):
        raise ValueError("The flattened arrays do not have matching sizes.")

    common_mask = (
        np.ma.getmaskarray(t_ma)
        | np.ma.getmaskarray(dt_ma)
        | np.ma.getmaskarray(x_ma)
        | np.ma.getmaskarray(xerr_ma)
        | np.ma.getmaskarray(phi_rad_ma)
        | np.ma.getmaskarray(parallax_factor_al_ma)
        | np.ma.getmaskarray(parallax_factor_ac_ma)
        | np.ma.getmaskarray(transit_id_ma)
        | np.ma.getmaskarray(gates_ma)
        | np.ma.getmaskarray(used_ma)
    )

    t_data = np.asarray(np.ma.getdata(t_ma), dtype=float)
    dt_data = np.asarray(np.ma.getdata(dt_ma), dtype=float)
    x_data = np.asarray(np.ma.getdata(x_ma), dtype=float)
    xerr_data = np.asarray(np.ma.getdata(xerr_ma), dtype=float)
    phi_data = np.asarray(np.ma.getdata(phi_rad_ma), dtype=float)
    parallax_al_data = np.asarray(np.ma.getdata(parallax_factor_al_ma), dtype=float)
    parallax_ac_data = np.asarray(np.ma.getdata(parallax_factor_ac_ma), dtype=float)
    transit_id_data = np.asarray(np.ma.getdata(transit_id_ma), dtype=float)
    gates_data = np.asarray(np.ma.getdata(gates_ma), dtype=float)
    used_data = np.asarray(np.ma.getdata(used_ma), dtype=bool)

    usable = (
        ~common_mask
        & np.isfinite(t_data)
        & np.isfinite(dt_data)
        & np.isfinite(x_data)
        & np.isfinite(xerr_data)
        & np.isfinite(phi_data)
        & np.isfinite(parallax_al_data)
        & np.isfinite(parallax_ac_data)
        & np.isfinite(transit_id_data)
        & np.isfinite(gates_data)
        & (xerr_data > 0)
    )
    valid = usable & used_data

    # all CCD observations (AGIS-used or not): same cleaning of masked / non-finite entries
    full_astro_data = {key: np.asarray(np.ma.getdata(values), dtype=float)[usable] for key, values in full_astro_data.items()}

    t_obs_astromet = t_data[valid]
    dt_data_lensea = dt_data[valid]
    x_obs_astromet = x_data[valid]
    al_error_astromet = xerr_data[valid]
    phi_obs_astromet_rad = phi_data[valid]
    parallax_factor_al_lensea = parallax_al_data[valid]
    parallax_factor_ac_lensea = parallax_ac_data[valid]
    transit_id_data_general = transit_id_data[valid]
    gates_data_general = gates_data[valid]

    print(f"Selected {valid.sum()} of {valid.size} CCD observations.")
    sort_id = np.argsort(t_obs_astromet)
    t_obs_astromet = t_obs_astromet[sort_id]
    dt_data_lensea = dt_data_lensea[sort_id]
    x_obs_astromet = x_obs_astromet[sort_id]
    al_error_astromet = al_error_astromet[sort_id]
    phi_obs_astromet_rad = phi_obs_astromet_rad[sort_id]
    phi_obs_astromet_deg = np.rad2deg(phi_obs_astromet_rad)
    parallax_factor_al_lensea = parallax_factor_al_lensea[sort_id]
    parallax_factor_ac_lensea = parallax_factor_ac_lensea[sort_id]
    transit_id_data_general = transit_id_data_general[sort_id]
    gates_data_general = gates_data_general[sort_id]

    valid_astro_data = {
        't_decimalyear_tcb': t_obs_astromet,
        't_astro_JD': Time(t_obs_astromet, format='decimalyear', scale='tcb').jd,
        'dt_obs_ref': dt_data_lensea,
        'centroid_pos_al': x_obs_astromet,
        'centroid_pos_error_al': al_error_astromet,
        'phi_deg': phi_obs_astromet_deg,
        'phi_rad': phi_obs_astromet_rad,
        'parallax_factor_al': parallax_factor_al_lensea,
        'parallax_factor_ac': parallax_factor_ac_lensea,
        'transit_id': transit_id_data_general,
        'gates': gates_data_general,
    }

    # - Reference position of the AL coordinates (centroid_pos_al is measured relative to (ra0, dec0))
    for key in ('ra0', 'dec0'):
        value = float(df[key].iloc[0]) if key in df else np.nan
        full_astro_data[key] = value
        valid_astro_data[key] = value

    return(full_astro_data, valid_astro_data)

def get_epoch_astrometry(source_id, glob_dir_data):
    '''
    Facilitate the epoch astrometry loading
    '''
    epoch_astro_fn = 'epoch_astrometry_{0}.pkl'.format(source_id)
    df_epochastrometry = load_epoch_astrometry(glob_dir_data, epoch_astro_fn)
    epoch_astro, agis_epoch_astro = format_epoch_astrometry(df_epochastrometry)
    return(epoch_astro, agis_epoch_astro)


def load_epoch_photometry(path_data, fn_data):
    '''
    Load the epoch photometry
    '''
    full_load_path = os.path.join(path_data, fn_data)

    if not os.path.exists(full_load_path):
        print('Select a Real File [NOT {0}]'.format(fn_data))
        return(None)
    else:
        print('Loading selected file [{0}]'.format(fn_data))
        df = pd.read_pickle(full_load_path)
        print('File Loaded: {0} rows'.format(len(df)))
    return(df)

def format_epoch_photometry(df):
    '''
    Format the epoch photometry
    '''

    # Index(['solution_id', 'source_id', 'transit_id', 'g_n_obs', 'g_obs_time',
    #    'g_flux', 'g_flux_error', 'g_flux_over_error', 'g_mag', 'bp_obs_time',
    #    'bp_flux', 'bp_flux_error', 'bp_flux_over_error', 'bp_mag',
    #    'rp_obs_time', 'rp_flux', 'rp_flux_error', 'rp_flux_over_error',
    #    'rp_mag', 'transit_acq_flags', 'transit_proc_flags',
    #    'phot_ccd_proc_flags', 'xp_ccd_info_flags'],
    #   dtype='object')
    data_photo = {}
    for filt, filt_nm_new in zip(['g', 'bp', 'rp'], ['G', 'BP', 'RP']):
        cols = [[filt+x, 'gaia'+filt_nm_new+'_'+filt_nm_new+x]  for x in ['_obs_time', '_flux', '_flux_error', '_mag']]
        for colnow in cols:
            col, colnew = colnow
            if 'obs_time' in col:
                dx = 2455197.5
            else:
                dx = 0.0
            data_photo[colnew] = df[col].to_numpy() + dx
    return(data_photo)

def get_epoch_photometry(source_id, glob_dir_data):
    '''
    Facilitate the epoch photometry loading
    '''
    epoch_photo_fn = 'epoch_photometry_{0}.pkl'.format(source_id)
    df_epochphotometry = load_epoch_photometry(glob_dir_data, epoch_photo_fn)
    dddata_epochphotometry_formatted = format_epoch_photometry(df_epochphotometry)
    return(dddata_epochphotometry_formatted)


def load_gaia_source(path_data, fn_data):
    '''
    Load the gaia source
    '''
    full_load_path = os.path.join(path_data, fn_data)

    if not os.path.exists(full_load_path):
        print('Select a Real File [NOT {0}]'.format(fn_data))
        return(None)
    else:
        print('Loading selected file [{0}]'.format(fn_data))
        df = pd.read_pickle(full_load_path)
        print('File Loaded: {0} rows'.format(len(df)))
    return(df)

def format_gaia_source(df):
    '''
    Format the gaia source
    '''
    return(df.iloc[0].to_dict())

def get_gaia_source(source_id, glob_dir_data):
    '''
    Facilitate the gaia source catalogue loading
    '''
    gaia_source_fn = 'gaia_source_Catalog_Xmatch_{0}.pkl'.format(source_id)
    df_dr4source = load_gaia_source(glob_dir_data, gaia_source_fn)
    ddata_dr4source_formatted = format_gaia_source(df_dr4source)
    return(ddata_dr4source_formatted)


def load_all_data_source(source_id, dir_glob, dir_event):
    ''' 
    Load all the data we need from Gaia DR4

    dir_glob := the global directory where I save data
    dir_event := this events directory (just the directory name)
    '''
    glob_dir_data = os.path.join(dir_glob, dir_event)
    if not os.path.exists(glob_dir_data):
        raise FileNotFoundError('No Directory for: {0}'.format(glob_dir_data))
    else:
        print('Found DR4 Source catalog')

    # Load Epoch Astrometry
    # agis_epoch_astro is the epoch astrometry of only the values used for the AGIS
    try:
        epoch_astro, agis_epoch_astro = get_epoch_astrometry(source_id, glob_dir_data)
    except Exception as error:
        print('Could not load the epoch astrometry of {0}: {1}: {2}'.format(source_id, type(error).__name__, error))
        epoch_astro = None
        agis_epoch_astro = None
    # Load Epoch Photometry
    try:
        epoch_photo = get_epoch_photometry(source_id, glob_dir_data)
    except Exception as error:
        print('Could not load the epoch photometry of {0}: {1}: {2}'.format(source_id, type(error).__name__, error))
        epoch_photo = None

    # Load Gaia Source Catalogue
    try:
        source_data = get_gaia_source(source_id, glob_dir_data)
    except Exception as error:
        print('Could not load the gaia_source of {0}: {1}: {2}'.format(source_id, type(error).__name__, error))
        source_data = None

    return(epoch_astro, agis_epoch_astro, epoch_photo, source_data)


def bin_epoch_astro_by_transit(epoch_astro, weighted_centroid=True, inflate_errors=True):
    '''
    Compress Gaia CCD-level epoch astrometry to one point per transit.
    Astrometric quantities are combined using inverse-variance weighting based on centroid_pos_error_al.
    '''
    required_keys = (
        "transit_id",
        "t_decimalyear_tcb",
        "t_astro_JD",
        "dt_obs_ref",
        "centroid_pos_al",
        "centroid_pos_error_al",
        "phi_rad",
        "parallax_factor_al",
        "parallax_factor_ac",
        "gates",
    )

    # AL reference position (ra0, dec0): the binned centroids are measured relative to it too
    reference_position = {key: epoch_astro[key] for key in ('ra0', 'dec0') if key in epoch_astro}

    # Preserve masks before extracting any underlying values.
    arrays = {
        key: np.ma.asarray(epoch_astro[key])
        for key in required_keys
    }

    shape = arrays["centroid_pos_al"].shape
    if len(shape) != 1:
        raise ValueError("Expected flattened 1-D CCD arrays.")

    valid_ccd = np.ones(shape, dtype=bool)

    for key, values in arrays.items():
        if values.shape != shape:
            raise ValueError(
                f"Shape mismatch for {key}: {values.shape} != {shape}"
            )

        valid_ccd &= (
            ~np.ma.getmaskarray(values)
            & np.isfinite(np.ma.getdata(values))
        )

    valid_ccd &= (
        np.ma.getdata(arrays["centroid_pos_error_al"]) > 0
    )

    # Apply exactly the same selection to every column.
    # This creates a local dictionary without modifying the input.
    epoch_astro = {
        key: np.asarray(np.ma.getdata(values))[valid_ccd]
        for key, values in arrays.items()
    }

    transit_ids = epoch_astro["transit_id"]

    # Preserve original transit ordering
    unique_ids, first_idx = np.unique(transit_ids, return_index=True)
    unique_ids = unique_ids[np.argsort(first_idx)]

    binned = {
        "transit_id": [],
        "t_decimalyear_tcb": [],
        "t_astro_JD": [],
        "dt_obs_ref": [],
        "centroid_pos_al": [],
        "centroid_pos_error_al": [],
        "phi_rad": [],
        "phi_deg": [],
        "parallax_factor_al": [],
        "parallax_factor_ac": [],
        "gates": [],

        # Diagnostics
        "n_ccd": [],
        "chi2_transit": [],
        "chi2_red_transit": [],
        "scatter_al": [],
    }

    x_all = np.asarray(
        epoch_astro["centroid_pos_al"],
        dtype=float
    )

    sx_all = np.asarray(
        epoch_astro["centroid_pos_error_al"],
        dtype=float
    )

    for tid in unique_ids:

        in_transit = (transit_ids == tid)

        x = x_all[in_transit]
        sx = sx_all[in_transit]

        # ---------------------------------------------------------
        # Valid CCD astrometry
        # ---------------------------------------------------------
        valid = (
            np.isfinite(x)
            & np.isfinite(sx)
            & (sx > 0)
        )

        x = x[valid]
        sx = sx[valid]

        if len(x) == 0:
            continue

        # ---------------------------------------------------------
        # Centroid + centroid error
        # ---------------------------------------------------------

        if weighted_centroid:

            # Inverse-variance weights
            weights = 1.0 / sx**2
            sumw = np.sum(weights)

            # Weighted centroid
            x_transit = np.sum(weights * x) / sumw

            # Formal weighted-mean uncertainty
            sigma_formal = 1.0 / np.sqrt(sumw)

            # Intra-transit residuals
            residuals = x - x_transit

            chi2 = np.sum((residuals / sx)**2)

            dof = len(x) - 1

            if dof > 0:
                chi2_red = chi2 / dof
            else:
                chi2_red = np.nan

            # Weighted RMS scatter
            scatter = np.sqrt(
                np.sum(weights * residuals**2) / sumw
            )

            # Optional error inflation
            if inflate_errors and dof > 0:
                scale = np.sqrt(max(1.0, chi2_red))
            else:
                scale = 1.0

            sigma_transit = sigma_formal * scale

        else:

            # Simple median binning
            x_transit = np.nanmedian(x)
            sigma_transit = np.nanmedian(sx)

            # Still calculate useful diagnostics relative to median
            residuals = x - x_transit

            chi2 = np.sum((residuals / sx)**2)

            dof = len(x) - 1

            if dof > 0:
                chi2_red = chi2 / dof
            else:
                chi2_red = np.nan

            # Simple RMS scatter
            scatter = np.sqrt(
                np.nanmean(residuals**2)
            )

        # ---------------------------------------------------------
        # Helper: median for everything else
        # ---------------------------------------------------------
        def transit_median(key):

            vals = np.asarray(
                epoch_astro[key],
                dtype=float
            )[in_transit]

            return np.nanmedian(vals)

        # ---------------------------------------------------------
        # All remaining quantities -> median
        # ---------------------------------------------------------
        t_decimal = transit_median("t_decimalyear_tcb")
        t_jd = transit_median("t_astro_JD")
        dt_ref = transit_median("dt_obs_ref")

        phis = np.asarray(epoch_astro["phi_rad"])[in_transit]
        phi_rad_transit = np.arctan2(
            np.mean(np.sin(phis)),
            np.mean(np.cos(phis))
        )

        # Derive degrees from binned radians so they are consistent
        phi_deg_transit = np.rad2deg(phi_rad_transit)

        pf_al = transit_median("parallax_factor_al")
        pf_ac = transit_median("parallax_factor_ac")

        gate_transit = transit_median("gates")

        # ---------------------------------------------------------
        # Save
        # ---------------------------------------------------------
        binned["transit_id"].append(tid)

        binned["t_decimalyear_tcb"].append(t_decimal)
        binned["t_astro_JD"].append(t_jd)
        binned["dt_obs_ref"].append(dt_ref)

        binned["centroid_pos_al"].append(x_transit)
        binned["centroid_pos_error_al"].append(sigma_transit)

        binned["phi_rad"].append(phi_rad_transit)
        binned["phi_deg"].append(phi_deg_transit)

        binned["parallax_factor_al"].append(pf_al)
        binned["parallax_factor_ac"].append(pf_ac)

        binned["gates"].append(gate_transit)

        # Diagnostics
        binned["n_ccd"].append(len(x))
        binned["chi2_transit"].append(chi2)
        binned["chi2_red_transit"].append(chi2_red)
        binned["scatter_al"].append(scatter)

    # Lists -> numpy arrays
    for key in binned:
        binned[key] = np.asarray(binned[key])

    binned.update(reference_position)
    return binned