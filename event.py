import numpy as np
from astropy.time import Time

from mmwDR4ulens.data import load_DR4data
from mmwDR4ulens.data import additional_photometry
from mmwDR4ulens.fits import initial_LM_fit
from mmwDR4ulens.parallax import parallax
from mmwDR4ulens.parallax.gaia_positions import get_gaia_positions
from mmwDR4ulens.astrometry.astrometric_model import construct_design_matrix, EPOCH
from mmwDR4ulens.magnification.band_fluxes import G_BAND


class Event:
    def __init__(self, user):
        self.user = user
        self.source_id = user.source_id
        self.photometry_info = {'gaiaG_G': ['Space', 'Gaia'], 'gaiaBP_BP': ['Space', 'Gaia'], 'gaiaRP_RP': ['Space', 'Gaia'],}
        self.followup_photo = {}
        self.prepared = False
        self.dense_geometry = None
        self.load_data()

    def load_data(self):
        user = self.user
        # - Load Data
        self.loaded_all_epoch_astro, self.loaded_agis_epoch_astro, self.loaded_epoch_photo, self.loaded_source_data = load_DR4data.load_all_data_source(user.source_id, user.path_data, user.dir_data)
        # - Bin epoch astro
        self.binned_all_epoch_astro = load_DR4data.bin_epoch_astro_by_transit(self.loaded_all_epoch_astro, weighted_centroid=True)
        self.binned_agis_epoch_astro = load_DR4data.bin_epoch_astro_by_transit(self.loaded_agis_epoch_astro, weighted_centroid=True)

    def add_followup_BHTOM(self, filts_to_use, path_followup, fn_data):
        photometry_info, followup_photo = additional_photometry.load_BHTOM_photometry(filts_to_use, path_followup, fn_data)
        self.photometry_info.update(photometry_info)
        self.followup_photo.update(followup_photo)
        self.prepared = False
        return(list(photometry_info.keys()))

    def add_followup_manfilt(self, path_followup, fn_data):
        photometry_info, followup_photo = additional_photometry.load_manfilt_photometry(path_followup, fn_data)
        self.photometry_info.update(photometry_info)
        self.followup_photo.update(followup_photo)
        self.prepared = False
        return(list(photometry_info.keys()))

    def select_data(self):
        user = self.user
        # Epoch Astrometry
        epoch_astro_options = {
            (True,  True):  self.binned_agis_epoch_astro,
            (True,  False): self.loaded_agis_epoch_astro,
            (False, True):  self.binned_all_epoch_astro,
            (False, False): self.loaded_all_epoch_astro,
        }
        self.epoch_astro = epoch_astro_options[(user.use_agis_valid, user.use_binned_astrometry)]
        # Epoch Photometry
        epoch_photo_unformatted = self.loaded_epoch_photo.copy()
        epoch_photo_unformatted.update(self.followup_photo)
        self.epoch_photo_unformatted = epoch_photo_unformatted

        print('Photometric Data Loaded: ')
        for ky, vals in self.photometry_info.items():
            print('- {0} : {1} datapoints'.format(ky, len(epoch_photo_unformatted['{0}_obs_time'.format(ky)])))
        print('---------------------\n')
        print(list(self.photometry_info.keys()))

        # Format photometry based on data selected
        self.epoch_photo = {}
        for ky in user.phot_selected:
            t = epoch_photo_unformatted['{0}_obs_time'.format(ky)]
            f = epoch_photo_unformatted['{0}_flux'.format(ky)]
            ef = epoch_photo_unformatted['{0}_flux_error'.format(ky)]
            valid_data = (np.isfinite(t) & ~np.isnan(t) & np.isfinite(f) & (ef > 0))
            print('{0} : Removed {1} datapoints in cleaning'.format(ky, len(t) - len(t[valid_data])))
            self.epoch_photo[ky] = [t[valid_data], f[valid_data], ef[valid_data]]

    def set_source_parameters(self):
        loaded_source_data = self.loaded_source_data
        # - Gaia Source Parameters
        if loaded_source_data is not None:
            self.ra_deg = loaded_source_data['ra']
            self.dec_deg = loaded_source_data['dec']
            print('Gaia DR4 {0}'.format(self.source_id))
            print('- RA: {0:.4f} deg'.format(self.ra_deg))
            print('- Dec: {0:.4f} deg'.format(self.dec_deg))
            # For finite source
            self.logg_source = loaded_source_data['logg']
            self.teff_source = loaded_source_data['teff']
            self.metallicity_source = loaded_source_data['mh']
            print('--------------------')
            print('- logg = {0:.2f}'.format(self.logg_source))
            print('- Teff = {0:.1f}'.format(self.teff_source))
            print('- M/H = {0:.3f}'.format(self.metallicity_source))
        else:
            raise ValueError('No Gaia Source Parameters???')

        self.ra_rad = np.deg2rad(self.ra_deg)
        self.dec_rad = np.deg2rad(self.dec_deg)

    def set_parallax_reference(self):
        """
        Parallax reference time t0par [JD] of the geocentric photometric parameters.
        - astrometry only (photometric_parameters given): t0par of that photometric fit (required)
        - user.t0par given: that value
        - otherwise: rounded t0 of the static LM fit of the G light curve
        The LM fit runs when it is needed for t0par, or when user.fitLM is True.
        """
        user = self.user
        self.band_LM = G_BAND if G_BAND in self.epoch_photo else list(self.epoch_photo.keys())[0]
        t_LM, f_LM, ferr_LM = self.epoch_photo[self.band_LM]

        source = parallax_reference_source(user)
        run_LM = user.fitLM or source == 'LM'
        if run_LM:
            t0_LM, self.fit_LM_results = initial_LM_fit.parallax_reference_time(t_LM, f_LM, ferr_LM)
            print('Static LM fit ({0}): t0 = {1:.2f}, tE = {2:.1f} d'.format(self.band_LM, self.fit_LM_results['t0'], self.fit_LM_results['tE']))
        else:
            t0_LM, self.fit_LM_results = None, None
        self.lmfitted = run_LM

        if source == 'LM':
            self.tref_jd_geo = float(t0_LM)
        elif source.startswith('photometric fit'):
            self.tref_jd_geo = float(user.photometric_parameters['t0par'])
        else:
            self.tref_jd_geo = float(user.t0par)
        self.trefpllx_source = source
        self.trefpllx = self.tref_jd_geo
        print('Reference Time for Parallax = {0:.2f} [JD] ({1})'.format(self.trefpllx, source))

    def set_catalogue_solution(self):
        """
        Gaia catalogue 5-parameter solution in the frame of the epoch astrometry
        (offsets relative to the AL reference position (ra0, dec0) at the reference epoch 2017.5),
        and the parallax zero point Z (tentative_parallax_bias, or the user value).
        """
        src = self.loaded_source_data
        ra0 = self.epoch_astro.get('ra0', np.nan)
        dec0 = self.epoch_astro.get('dec0', np.nan)
        if not np.isfinite(ra0) or not np.isfinite(dec0):
            ra0, dec0 = src['ra'], src['dec']
            print('No (ra0, dec0) in the epoch astrometry: catalogue position used as reference position.')
        mas = 3.6e6
        drac = (src['ra'] - ra0) * np.cos(np.deg2rad(dec0)) * mas
        ddec = (src['dec'] - dec0) * mas
        if src.get('ref_epoch') is not None and abs(float(src['ref_epoch']) - EPOCH.jyear) > 1e-6:
            print('WARNING: catalogue ref_epoch {0} differs from the model reference epoch {1}.'.format(src['ref_epoch'], EPOCH.jyear))

        def value(key, default=np.nan):
            v = src.get(key, default)
            try:
                v = float(v)
            except (TypeError, ValueError):
                return(default)
            return(v if np.isfinite(v) else default)

        # order as the astrometric model: drac, ddec, parallax, pmra, pmdec
        self.catalogue_5p = np.array([drac, ddec, value('parallax'), value('pmra'), value('pmdec')])
        self.catalogue_5p_errors = np.array([value('ra_error'), value('dec_error'), value('parallax_error'), value('pmra_error'), value('pmdec_error')])
        self.catalogue_ruwe = value('ruwe', 1.0)

        # - Parallax zero point (catalogue value; a user value overrides it, see parallax_zeropoint_value)
        self.parallax_zeropoint_catalogue = value('tentative_parallax_bias')
        self.parallax_zeropoint, self.parallax_zeropoint_origin = self.parallax_zeropoint_value(self.user)
        print('Gaia catalogue 5p: drac = {0:.4f} mas, ddec = {1:.4f} mas, parallax = {2:.4f} mas, pmra = {3:.4f}, pmdec = {4:.4f} mas/yr, RUWE = {5:.2f}'.format(*self.catalogue_5p, self.catalogue_ruwe))
        print('Parallax zero point Z = {0:+.4f} mas ({1}); applied to derived quantities: {2}'.format(self.parallax_zeropoint, self.parallax_zeropoint_origin, self.user.apply_parallax_zeropoint))

    def parallax_zeropoint_value(self, user=None):
        '''Z [mas] and its origin: user.parallax_zeropoint if given, else tentative_parallax_bias, else 0.'''
        user = self.user if user is None else user
        if user.parallax_zeropoint is not None:
            return(float(user.parallax_zeropoint), 'user value')
        if np.isfinite(self.parallax_zeropoint_catalogue):
            return(float(self.parallax_zeropoint_catalogue), 'tentative_parallax_bias')
        return(0.0, 'not available (0)')

    def precompute_geometry(self):
        # - Define Eart and North
        self.east, self.north = parallax.construct_insky_vectors(self.ra_rad, self.dec_rad)

        self.xperp_earth_parallax, self.vperp_earth_parallax = parallax.calc_xv_earth_perp(self.trefpllx, self.north, self.east)

        self.deltas_positions = {}
        for photo_ky, datavals in self.epoch_photo.items():
            print('Precomputing Delta Position for {0}'.format(photo_ky))
            info_phot_now = self.photometry_info[photo_ky]
            times_band = datavals[0]
            self.deltas_positions[photo_ky] = self.compute_deltas_positions(times_band, info_phot_now)

        # - Determine Barycentric position at each astrometric epoch t
        epochastro_timedata = Time(self.epoch_astro["t_astro_JD"], format="jd", scale="tcb")
        self.bs = get_gaia_positions(epochastro_timedata, use_ephem=True)

        # - Prepare the design matrix
        self.design_matrix = construct_design_matrix(self.ra_rad, self.dec_rad, self.bs, self.epoch_astro['dt_obs_ref'])

    def compute_deltas_positions(self, times_band, info_phot_now, verbose=True):
        # Earth Based:
        if info_phot_now[0] == 'Earth':
            if verbose:
                print('Earth Telescope')
            return(parallax.precompute_pllx_values(times_band, self.trefpllx, self.north, self.east, space_tel=False, tel_position=info_phot_now[1]))
        # Space Based:
        elif info_phot_now[0] == 'Space':
            if verbose:
                print('Space Telescope')
            return(parallax.precompute_pllx_values(times_band, self.trefpllx, self.north, self.east, space_tel=True, sat_name=info_phot_now[1]))

    def prepare(self):
        self.select_data()
        self.set_source_parameters()
        self.set_parallax_reference()
        self.set_catalogue_solution()
        self.precompute_geometry()
        self.dense_geometry = None
        self.prepared = True

    def compute_dense_geometry(self, n_points=300, tE=None):
        # time scale for the dense sampling around the event (model tE, else the LM tE, else 100 d)
        if tE is None:
            tE = self.fit_LM_results['tE'] if self.fit_LM_results is not None else 100.0
        tE_LM = float(tE)
        dense_photo = {}
        for photo_ky, datavals in self.epoch_photo.items():
            t_min, t_max = np.min(datavals[0]), np.max(datavals[0])
            times_dense = np.concatenate([np.linspace(t_min, t_max, n_points),
                                          np.linspace(self.trefpllx - 3 * tE_LM, self.trefpllx + 3 * tE_LM, n_points)])
            times_dense = np.unique(times_dense[(times_dense >= t_min) & (times_dense <= t_max)])
            deltas_dense = self.compute_deltas_positions(times_dense, self.photometry_info[photo_ky], verbose=False)
            dense_photo[photo_ky] = [times_dense, deltas_dense]

        t_astro = np.ma.asarray(self.epoch_astro['t_astro_JD'], dtype=float).compressed()
        t_min, t_max = np.min(t_astro), np.max(t_astro)
        times_dense = np.concatenate([np.linspace(t_min, t_max, n_points),
                                      np.linspace(self.trefpllx - 3 * tE_LM, self.trefpllx + 3 * tE_LM, n_points)])
        times_dense = np.unique(times_dense[(times_dense >= t_min) & (times_dense <= t_max)])
        bs_dense = get_gaia_positions(Time(times_dense, format="jd", scale="tcb"), use_ephem=True)
        dt_year_dense = (times_dense - EPOCH.jd) / 365.25
        design_matrix_dense = construct_design_matrix(self.ra_rad, self.dec_rad, bs_dense, dt_year_dense)

        self.dense_geometry = {'photo': dense_photo,
                               'astro': {'t_astro_JD': times_dense, 'design_matrix': design_matrix_dense}}
        return(self.dense_geometry)


def parallax_reference_source(user):
    """Label of where t0par comes from: 'photometric fit <t0par>', 'manual <t0par>' or 'LM'."""
    if user.photometric_parameters is not None:
        if user.photometric_parameters.get('t0par') is None:
            raise ValueError("photometric_parameters needs 't0par', the parallax reference time of the photometric fit.")
        return('photometric fit {0}'.format(float(user.photometric_parameters['t0par'])))
    if user.t0par is not None:
        return('manual {0}'.format(float(user.t0par)))
    return('LM')
