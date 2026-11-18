import numpy as np
import scipy.optimize
import emcee

from mmwDR4ulens.fits import objective_functions
from mmwDR4ulens.fits.parameter_bounds import prepare_bounds, prepare_bounds_astrometry, check_photometric_parameters, model_parameters, parameter_labels, physical_names
from mmwDR4ulens.magnification.limb_darkening import prepare_limbdark
from mmwDR4ulens.magnification.magnification_PSPL import compute_mag_this_model
from mmwDR4ulens.magnification.band_fluxes import get_band_fluxes, G_BAND
from mmwDR4ulens.astrometry.astrometric_model import compute_1d_signal, compute_2d_tracks
from mmwDR4ulens.outputs import file_outputs
from mmwDR4ulens.outputs import plots
from mmwDR4ulens.fits import initial_fit
from mmwDR4ulens.event import parallax_reference_source

KAPPA = 8.144


class JointFit:
    def __init__(self, event, user=None):
        self.event = event
        self.user = event.user if user is None else user
        user = self.user

        # - Astrometry only: photometric parameters from another fit
        self.astrometry_only = user.photometric_parameters is not None
        if self.astrometry_only:
            self.photometric_fixed = check_photometric_parameters(user.photometric_parameters, user.photometric_parameter_errors)
        else:
            self.photometric_fixed = None

        # - the parallax reference time has to match the photometric parameters (LM / manual t0par / photometric fit)
        #   and the event geometry depends on it: prepare again only if it changed
        if not event.prepared or event.trefpllx_source != parallax_reference_source(user):
            event.prepare()

        # - Prepare Parameters Bounds
        if self.astrometry_only:
            self.bounds, self.bounds_formatted, self.bounds_cntr = prepare_bounds_astrometry(user.model_name, None, use_log10=user.use_log10, photometric_parameters=user.photometric_parameters, photometric_parameter_errors=user.photometric_parameter_errors, n_sigma=user.photometric_prior_n_sigma)
        else:
            self.bounds, self.bounds_formatted, self.bounds_cntr = prepare_bounds(user.model_name, None, incl_flux=user.fit_flux, phot_data=event.epoch_photo, incl_blend=user.blend_flux, use_log10=user.use_log10, allow_negative_blend=user.allow_negative_blend)

        # - Limb Darkening Coefficients
        source_params = [event.logg_source, event.teff_source, event.metallicity_source]
        self.gammavalues, self.yootable = prepare_limbdark(event.epoch_photo.keys(), model=user.model_name, source_params=source_params, path_claret_table=user.path_claret_tables, path_yoo_table=user.path_yoo_table, fn_yoo_table=user.fn_yoo_table)

        modelparms_photo, modelparms_astro = model_parameters(user.model_name, user.use_log10)
        # - index of each photometric parameter in the fit (None := fixed, astrometry only)
        self.photokys = [self.bounds_cntr.get(k) for k in modelparms_photo]
        self.astrokys = [self.bounds_cntr[k] for k in modelparms_astro]
        self.rGkys = [self.bounds_cntr['rG']] if 'rG' in self.bounds_cntr else []
        self.fluxkys = {name: index for name, index in self.bounds_cntr.items() if name.startswith(('fsource_', 'fblend_'))}
        self.logkys = [index for name, index in self.bounds_cntr.items() if name.startswith('log10_')]

        # - Likelihood and fixed values
        self.rG_fixed, self.rG_origin = 0.0, ''
        self.photometric_priors = {}
        if self.astrometry_only:
            self.likelihood_function = objective_functions.objective_function_likelihood_astrometry_PSPL
            self.log_probability_function = objective_functions.log_probability_MCMC_astrometry_PSPL
            errors = user.photometric_parameter_errors or {}
            self.photometric_priors = {self.bounds_cntr[name]: (float(user.photometric_parameters[physical_names([name])[0]]), float(errors[physical_names([name])[0]]), name.startswith('log10_'))
                                       for name in modelparms_photo if name in self.bounds_cntr}
            self.rG_fixed, self.rG_origin = self.lens_light_ratio()
            print('Astrometry only: t0 = {0:.4f}, u0 = {1:.4f}, tE = {2:.3f}, piEN = {3:.4f}, piEE = {4:.4f} (t0par = {5:.4f})'.format(*self.photometric_fixed, event.trefpllx))
            print('- fitted with Gaussian priors: {0}'.format([name for name in modelparms_photo if name in self.bounds_cntr]))
            print('- lens light: rG = {0:.4f} ({1})'.format(self.rG_fixed, self.rG_origin))
            photometry, chi2_photometry = self.compute_photometry(self.photometric_fixed, self.rG_fixed, {})
            for ky, band_model in photometry.items():
                print('- fixed photometric model against {0}: chi2 = {1:.1f} for {2} points'.format(ky, np.sum(band_model['residuals']**2), len(band_model['times'])))
        else:
            self.likelihood_function = objective_functions.objective_function_likelihood_PSPL
            self.log_probability_function = objective_functions.log_probability_MCMC_PSPL

        self.fit_parameter_names = list(self.bounds_cntr.keys())
        self.phys_parameter_names = physical_names(self.fit_parameter_names)
        self.parameter_names = parameter_labels(self.fit_parameter_names)
        self.parameter_names_phys = parameter_labels(self.phys_parameter_names)

        self.DE_parameter_history, self.DE_nll_history = [], []
        self.de_fit = None
        self.initial_fit_results = None
        self.initial_parameters = None
        self.model_INIT = None
        self.start_parameters, self.start_label = None, None
        self.best_parameters = None
        self.model_DE = None
        self.sampler = None
        self.model_MCMC = None

        self.output_dir = file_outputs.create_run_directory(user)
        if user.save_outputs:
            file_outputs.save_user_inputs(self)
            file_outputs.save_event_info(self)

        self.predata_plotted = False
        if user.plot_predata:
            self.plot_predata()

    def lens_light_ratio(self):
        '''
        Astrometry only: G-band lens flux / source flux, fixed during the fit
        '''
        event = self.event
        photometric_parameters = self.user.photometric_parameters
        if self.user.blend_flux == 'noblend':
            return(0.0, 'noblend: all light from the source')
        if 'fsource' in photometric_parameters:
            return(float(photometric_parameters['fblend']) / float(photometric_parameters['fsource']), 'fblend / fsource of the photometric fit')
        if G_BAND not in event.epoch_photo:
            raise ValueError("Without 'fsource' and 'fblend' the lens light is solved from the Gaia G photometry: add '{0}' to phot_selected.".format(G_BAND))
        times, flux, err_flux = event.epoch_photo[G_BAND]
        magnification = compute_mag_this_model(times, self.photometric_fixed, event.deltas_positions[G_BAND])
        X = np.column_stack((magnification, np.ones_like(magnification))) / err_flux[:, None]
        f_source, f_blend = scipy.optimize.nnls(X, flux / err_flux)[0]
        if not f_source > 0:
            raise ValueError('The Gaia G photometry gives no positive source flux for the fixed photometric parameters.')
        return(f_blend / f_source, 'linear fit of the Gaia G photometry with the fixed magnification')

    def photometric_values(self, parameters_phys):
        '''
        t0, u0, tE, piEN, piEE for parameters (or samples) in physical units, including the fixed ones
        '''
        parameters_phys = np.asarray(parameters_phys, dtype=float)
        if not self.astrometry_only:
            return(parameters_phys[..., self.photokys])
        columns = [np.full(parameters_phys.shape[:-1], value) if index is None else parameters_phys[..., index]
                   for index, value in zip(self.photokys, self.photometric_fixed)]
        return(np.stack(columns, axis=-1))

    def likelihood_args(self):
        event = self.event
        if self.astrometry_only:
            return((event.epoch_astro['centroid_pos_al'], event.epoch_astro['centroid_pos_error_al'],
                    event.trefpllx,
                    event.epoch_astro['phi_rad'], event.design_matrix,
                    event.xperp_earth_parallax, event.vperp_earth_parallax,
                    self.photometric_fixed, self.photokys, self.astrokys, self.rG_fixed, self.logkys,
                    ))
        return((event.epoch_photo,
                event.deltas_positions,
                event.epoch_astro['centroid_pos_al'], event.epoch_astro['centroid_pos_error_al'],
                event.trefpllx,
                event.epoch_astro['phi_rad'], event.design_matrix,
                event.xperp_earth_parallax, event.vperp_earth_parallax,
                self.photokys, self.astrokys, self.rGkys, self.fluxkys, self.logkys,
                self.user.allow_negative_blend,
                ))

    def to_physical(self, parameters):
        parameters_phys = np.array(parameters, dtype=float, copy=True)
        parameters_phys[..., self.logkys] = 10.0 ** parameters_phys[..., self.logkys]
        return(parameters_phys)

    def objective_function_DE_PSPL(self, fitparams, *args):
        nll = self.likelihood_function(fitparams, *args)
        nll = nll - objective_functions.log_prior_photometric(fitparams, self.photometric_priors)
        self.DE_parameter_history.append(np.asarray(fitparams, dtype=float).copy())
        self.DE_nll_history.append(nll)
        return nll

    def compute_normalization(self):
        event = self.event
        normalization = 0.0
        if not self.astrometry_only:
            normalization = sum(
                np.sum(2*np.log(err) + np.log(2*np.pi))
                for _, _, err in event.epoch_photo.values()
            )

        normalization += np.sum(
            2*np.log(event.epoch_astro['centroid_pos_error_al'])
            + np.log(2*np.pi)
        )
        return(normalization)

    def compute_photometry(self, fitparams_photo, fitparams_rG, fitparams_flux):
        event = self.event
        fit_flux_mode = bool(self.fluxkys)
        blend_mode = 'fblend' if (self.rGkys or fitparams_rG > 0) else 'noblend'

        chi2_photometry = 0.0
        photometry = {}
        for ky, photval in event.epoch_photo.items():
            times_band = photval[0]
            flux = photval[1]
            err_flux = photval[2]

            # Photometry
            magnification = compute_mag_this_model(times_band, fitparams_photo, event.deltas_positions[ky])

            f_source, f_blend = get_band_fluxes(
                magnification, flux, err_flux, ky,
                fitparams_flux, fitparams_rG,
                fit_flux_mode, blend_mode, self.user.allow_negative_blend,
            )
            model = (f_source * magnification + f_blend)
            residuals_photometry = (flux - model) / err_flux
            chi2_photometry += np.sum(residuals_photometry**2)

            photometry[ky] = {'times': times_band, 'flux': flux, 'err_flux': err_flux,
                              'magnification': magnification, 'f_source': f_source, 'f_blend': f_blend,
                              'model': model, 'residuals': residuals_photometry}
        return(photometry, chi2_photometry)

    def compute_model(self, parameters_phys):
        event = self.event
        fitparams_photo = self.photometric_values(parameters_phys)
        fitparams_astro = parameters_phys[self.astrokys]
        fitparams_rG = float(parameters_phys[self.rGkys][0]) if len(self.rGkys) else self.rG_fixed
        fitparams_flux = {name: parameters_phys[index] for name, index in self.fluxkys.items()}

        # - Compute Final Chi2
        photometry, chi2_photometry = self.compute_photometry(fitparams_photo, fitparams_rG, fitparams_flux)

        x_al_model = compute_1d_signal(fitparams_photo, fitparams_astro, event.trefpllx, event.epoch_astro['phi_rad'], event.design_matrix, fitparams_rG, event.xperp_earth_parallax, event.vperp_earth_parallax,)

        x_astro = event.epoch_astro['centroid_pos_al']
        errx_astro = event.epoch_astro['centroid_pos_error_al']
        x_astro = np.asarray(x_astro)
        errx_astro = np.asarray(errx_astro)
        x_al_model = np.asarray(x_al_model)
        residuals_astrometry = (x_astro - x_al_model) / errx_astro
        chi2_astrometry = np.sum(residuals_astrometry**2)

        tracks = compute_2d_tracks(fitparams_photo, fitparams_astro, event.trefpllx, event.design_matrix, fitparams_rG, event.xperp_earth_parallax, event.vperp_earth_parallax,)
        phi_rad = np.asarray(event.epoch_astro['phi_rad'])
        x_al_source = tracks['source_track'][0] * np.sin(phi_rad) + tracks['source_track'][1] * np.cos(phi_rad)
        x_al_baseline = tracks['baseline_track'][0] * np.sin(phi_rad) + tracks['baseline_track'][1] * np.cos(phi_rad)

        # - Gaia catalogue 5p solution (no microlensing) at the same epochs, for comparison
        catalogue_track = event.design_matrix @ event.catalogue_5p
        x_al_catalogue = catalogue_track[0] * np.sin(phi_rad) + catalogue_track[1] * np.cos(phi_rad)
        residuals_catalogue = (x_astro - x_al_catalogue) / errx_astro

        model = {'parameters_phys': parameters_phys,
                 'fitparams_photo': fitparams_photo, 'fitparams_astro': fitparams_astro,
                 'fitparams_rG': fitparams_rG, 'fitparams_flux': fitparams_flux,
                 'photometry': photometry,
                 't_astro_JD': np.asarray(event.epoch_astro['t_astro_JD']),
                 'x_astro': x_astro, 'errx_astro': errx_astro,
                 'x_al_model': x_al_model, 'x_al_source': x_al_source, 'x_al_baseline': x_al_baseline,
                 'residuals_astrometry': residuals_astrometry,
                 'catalogue_track': catalogue_track, 'x_al_catalogue': x_al_catalogue,
                 'residuals_catalogue': residuals_catalogue, 'chi2_catalogue': float(np.sum(residuals_catalogue**2)),
                 'chi2_photometry': float(chi2_photometry), 'chi2_astrometry': float(chi2_astrometry),
                 # astrometry only: the photometry is not fitted, its chi2 is only for comparison
                 'chi2': float(chi2_astrometry if self.astrometry_only else chi2_photometry + chi2_astrometry),
                 'photometry_fitted': not self.astrometry_only,
                 }
        model.update(tracks)
        return(model)

    def compute_dense_model(self, model):
        event = self.event
        user = self.user
        if not user.plot_dense_model:
            return(None)
        if event.dense_geometry is None:
            try:
                event.compute_dense_geometry(user.plot_n_dense, tE=model['fitparams_photo'][2])
            except Exception as error:
                print('No dense model for the plots: {0}'.format(error))
                return(None)

        dense_photometry = {}
        for ky, (times_dense, deltas_dense) in event.dense_geometry['photo'].items():
            magnification = compute_mag_this_model(times_dense, model['fitparams_photo'], deltas_dense)
            dense_photometry[ky] = {'times': times_dense,
                                    'model': model['photometry'][ky]['f_source'] * magnification + model['photometry'][ky]['f_blend']}

        design_matrix_dense = event.dense_geometry['astro']['design_matrix']
        tracks = compute_2d_tracks(model['fitparams_photo'], model['fitparams_astro'], event.trefpllx, design_matrix_dense, model['fitparams_rG'], event.xperp_earth_parallax, event.vperp_earth_parallax,)
        dense_model = {'photometry': dense_photometry,
                       't_astro_JD': event.dense_geometry['astro']['t_astro_JD'],
                       'catalogue_track': design_matrix_dense @ event.catalogue_5p,
                       }
        dense_model.update(tracks)
        return(dense_model)

    def compute_derived_parameters(self, samples_phys):
        """
        Derived physical parameters.
        The fitted source parallax is on the scale of the Gaia measurements, which carries the parallax zero point Z
        (varpi_measured = varpi_true + Z). Z is common to source and lens, so it cancels in the relative quantities
        (thetaE, piE, pi_rel, mass) and in the fit itself; it only enters the absolute parallaxes and distances:
            varpi_S = varpi_S,fit - Z,   varpi_L = varpi_S + pi_rel,   D = 1 / varpi.
        """
        samples_phys = np.atleast_2d(samples_phys)
        thetaE_s = samples_phys[:, self.astrokys[0]]
        photo_s = self.photometric_values(samples_phys)
        piE_s = np.hypot(photo_s[:, 3], photo_s[:, 4])
        mL_s = thetaE_s / (KAPPA * piE_s)
        pi_rel_s = thetaE_s * piE_s
        zeropoint = self.event.parallax_zeropoint_value(self.user)[0] if self.user.apply_parallax_zeropoint else 0.0
        parallax_source_fit_s = samples_phys[:, self.astrokys[3]]
        parallax_source_s = parallax_source_fit_s - zeropoint
        parallax_lens_s = parallax_source_s + pi_rel_s
        derived = {'mL': mL_s,
                   'piE': piE_s,
                   'pi_rel': pi_rel_s,
                   'parallax_source_fit': parallax_source_fit_s,
                   'parallax_source': parallax_source_s,
                   'distance_source': 1.0 / parallax_source_s,
                   'parallax_lens': parallax_lens_s,
                   'distance_lens': 1.0 / parallax_lens_s,
                   }
        return(derived)

    def start_parameters(self, start_fit):
        start_phys = dict(zip(start_fit.phys_parameter_names, start_fit.best_parameters_phys))
        x0 = np.empty(len(self.fit_parameter_names))
        for index, (name, name_phys) in enumerate(zip(self.fit_parameter_names, self.phys_parameter_names)):
            lower, upper = self.bounds_formatted[index]
            if name_phys in start_phys:
                value = start_phys[name_phys]
                if name.startswith('log10_'):
                    value = np.log10(value)
            elif name.startswith(('fsource_', 'fblend_')):
                value = 0.5 * (lower + upper)
            else:
                # parameters that the starting fit did not have (rG): no lens light
                value = 0.0
            x0[index] = np.clip(value, lower, upper)
        return(x0)

    def run_DE(self, start_fit=None):
        user = self.user

        # DE-FIT
        self.DE_parameter_history, self.DE_nll_history = [], []
        x0 = None if start_fit is None else self.start_parameters(start_fit)

        self.de_fit = scipy.optimize.differential_evolution(
            self.objective_function_DE_PSPL,
            bounds=self.bounds_formatted,
            args=self.likelihood_args(),
            strategy=user.de_strategy,
            mutation=user.de_mutation,
            recombination=user.de_recombination,
            popsize=user.de_population_size,
            maxiter=user.de_max_iteration,
            tol=user.de_tol,
            atol=user.de_atol,
            polish=user.de_polish,
            init=user.de_init,
            disp=user.de_display_progress,
            workers=user.de_workers,
            x0=x0,
        )
        de_fit = self.de_fit

        self.best_parameters = de_fit.x
        self.best_objective = de_fit.fun

        self.best_parameters_phys = self.to_physical(self.best_parameters)

        print('DE converge to objective function: f(x) =', self.best_objective)
        print('DE converge to parameters:', self.best_parameters)
        print('Success:', de_fit.success)
        print('Message:', de_fit.message)

        self.DE_parameter_history_array = np.asarray(self.DE_parameter_history)
        self.DE_nll_history_array = np.asarray(self.DE_nll_history)

        energies = de_fit.population_energies
        finite = np.isfinite(energies)

        print("Finite population members:", finite.sum(), energies.size)
        if finite.all():
            print("Likelihood standard deviation:", np.std(energies))

        assert len(self.best_parameters) == len(self.bounds_formatted)
        self.model_DE = self.compute_model(self.best_parameters_phys)
        print(self.model_DE['chi2'])

        self.chi2_from_fit = 2*(de_fit.fun + objective_functions.log_prior_photometric(self.best_parameters, self.photometric_priors)) - self.compute_normalization()
        print(self.chi2_from_fit)

        for pn, pv in zip(self.parameter_names, self.best_parameters):
            print('{0} = {1:.3f}'.format(pn, pv))
        print('chi2 = {0:.2f}'.format(self.chi2_from_fit))

        for ky, band_model in self.model_DE['photometry'].items():
            print('- band {0}'.format(ky))
            print('\t source flux = {0}'.format(band_model['f_source']))
            print('\t blend flux = {0}'.format(band_model['f_blend']))

        if user.save_outputs:
            file_outputs.save_DE_fit(self)

    def run_initial_fit(self):
        '''
        Starting point without DE (user.mcmc_start = 'initial'):
        photometric fit with parallax (TRF or LM, both signs of u0), Gaia catalogue 5p, assumed thetaE.
        '''
        user, event = self.user, self.event
        results = {}
        if self.astrometry_only:
            photo_values = dict(zip(initial_fit.PHOTO_NAMES, self.photometric_fixed))
            errors = user.photometric_parameter_errors or {}
            photo_errors = {name: float(errors.get(name, np.nan)) for name in initial_fit.PHOTO_NAMES}
            chosen = {'u0_sign': int(np.sign(photo_values['u0'])), 'params': photo_values, 'errors': photo_errors,
                      'rG': self.rG_fixed, 'fs_G': 1.0 / (1.0 + self.rG_fixed), 'fluxes': {}, 'chi2': np.nan,
                      'method': 'photometric_parameters (astrometry only)'}
        else:
            for sign in (+1, -1):
                result = initial_fit.fit_photometry(event, user, sign, bands=user.initial_fit_bands, method=user.initial_fit_method)
                results[sign] = result
                if result is None:
                    print('Initial photometric fit ({0}), u0 {1:+d}: no solution'.format(user.initial_fit_method, sign))
                    continue
                pv = result['params']
                print('Initial photometric fit ({0}), u0 {1:+d}: chi2 = {2:.1f} (dof {3}), t0 = {4:.3f}, u0 = {5:.4f}, tE = {6:.2f}, piEN = {7:.4f}, piEE = {8:.4f}, rG = {9:.3f}'.format(
                    user.initial_fit_method, sign, result['chi2'], result['dof'], pv['t0'], pv['u0'], pv['tE'], pv['piEN'], pv['piEE'], result['rG']))
            valid = {sign: r for sign, r in results.items() if r is not None}
            if not valid:
                raise RuntimeError('The initial photometric fit failed for both signs of u0.')
            if user.initial_u0_sign == 'best':
                sign = min(valid, key=lambda k: valid[k]['chi2'])
            else:
                sign = int(np.sign(user.initial_u0_sign))
                if sign not in valid:
                    raise RuntimeError('No initial photometric solution with u0 sign {0:+d}.'.format(sign))
            chosen = valid[sign]
            if len(valid) == 2:
                print('- chi2(u0 -) - chi2(u0 +) = {0:.2f}; starting from u0 {1:+d}'.format(valid[-1]['chi2'] - valid[1]['chi2'], sign))
            photo_values, photo_errors = chosen['params'], chosen['errors']

        piE = np.hypot(photo_values['piEN'], photo_values['piEE'])
        thetaE, thetaE_info = initial_fit.starting_thetaE(event, user, piE, chosen['fs_G'])
        print('Starting thetaE = {0:.3f} mas ({1})'.format(thetaE, thetaE_info['method']))

        self.initial_parameters, self.initial_spread = initial_fit.starting_point(self, photo_values, photo_errors, thetaE, chosen['rG'], chosen['fluxes'])
        self.initial_fit_results = {'photometric_fits': results, 'chosen': chosen, 'thetaE': thetaE_info,
                                    'catalogue_5p': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], event.catalogue_5p)),
                                    'source_5p_start': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'],
                                                                initial_fit.source_5p_from_catalogue(event, photo_values, thetaE, chosen['rG']))),
                                    'start_parameters': dict(zip(self.fit_parameter_names, self.initial_parameters)),
                                    'start_spread': dict(zip(self.fit_parameter_names, self.initial_spread))}
        self.initial_parameters_phys = self.to_physical(self.initial_parameters)
        self.model_INIT = self.compute_model(self.initial_parameters_phys)
        print('Starting point: chi2 = {0:.1f} (photometry {1:.1f}, astrometry {2:.1f}; catalogue 5p astrometry {3:.1f})'.format(
            self.model_INIT['chi2'], self.model_INIT['chi2_photometry'], self.model_INIT['chi2_astrometry'], self.model_INIT['chi2_catalogue']))
        for index, (name, value, spread) in enumerate(zip(self.parameter_names, self.initial_parameters, self.initial_spread)):
            spread_text = '{0:.2f} dex'.format(user.thetaE_init_spread_dex) if index == self.astrokys[0] else '{0:.4f}'.format(spread)
            print('{0} = {1:.4f} (walker spread {2})'.format(name, value, spread_text))
        if user.save_outputs:
            file_outputs.save_initial_fit(self)

    def run_MCMC(self):
        user = self.user
        nsteps = user.mcmc_nsteps
        mcmc_args = (self.bounds_formatted,) + self.likelihood_args()
        if self.astrometry_only:
            mcmc_args = mcmc_args + (self.photometric_priors,)
        ndim = len(self.bounds_formatted)
        nwalkers = user.mcmc_nwalkers_per_dim * ndim
        nwalkers += nwalkers % 2

        if user.mcmc_start == 'DE':
            if self.best_parameters is None:
                raise ValueError("Run the DE fit first (mcmc_start = 'DE'): the MCMC walkers start around the DE solution.")
            best_guess_parameters = self.best_parameters
            lower_bounds = np.array([b[0] for b in self.bounds_formatted])
            upper_bounds = np.array([b[1] for b in self.bounds_formatted])
            # Scale perturbations according to parameter ranges
            parameter_widths = upper_bounds - lower_bounds
            p0 = np.empty((nwalkers, ndim))
            for i in range(nwalkers):
                while True:
                    trial = (best_guess_parameters + user.mcmc_walker_scale * parameter_widths * np.random.randn(ndim))
                    if np.all(trial >= lower_bounds) and np.all(trial <= upper_bounds):
                        p0[i] = trial
                        break
            self.start_parameters, self.start_label = best_guess_parameters, 'DE solution'
        elif user.mcmc_start == 'initial':
            if self.initial_parameters is None:
                self.run_initial_fit()
            log_probability = lambda theta: self.log_probability_function(theta, *mcmc_args)
            p0 = initial_fit.initial_walkers(self, self.initial_parameters, self.initial_spread, nwalkers, log_probability)
            self.start_parameters, self.start_label = self.initial_parameters, 'initial fit + catalogue 5p'
        else:
            raise ValueError("mcmc_start must be 'DE' or 'initial'.")
        self.p0 = p0
        self.sampler = emcee.EnsembleSampler(
            nwalkers,
            ndim,
            self.log_probability_function,
            args=mcmc_args,
            )
        sampler = self.sampler

        sampler.run_mcmc(p0, nsteps, progress=True,)

        self.chain = sampler.get_chain()
        self.log_prob = sampler.get_log_prob()

        burnin = int(nsteps/2)

        flat_samples = sampler.get_chain(discard=burnin, flat=True)
        flat_log_prob = sampler.get_log_prob(discard=burnin, flat=True)
        flat_log_prob = np.where(np.isfinite(flat_log_prob), flat_log_prob, -np.inf)

        best_index = np.nanargmax(flat_log_prob)
        self.best_mcmc_parameters = flat_samples[best_index]
        self.best_mcmc_log_prob = flat_log_prob[best_index]

        self.best_mcmc_parameters_phys = self.to_physical(self.best_mcmc_parameters)

        # - Compute Final Chi2
        assert len(self.best_mcmc_parameters) == len(self.bounds_formatted)
        self.model_MCMC = self.compute_model(self.best_mcmc_parameters_phys)
        self.chi2_mcmc = self.model_MCMC['chi2']
        print(self.chi2_mcmc)

        self.autocorr_time = sampler.get_autocorr_time(tol=0)
        print('Autocorrelation times:')
        for name, value in zip(self.parameter_names, self.autocorr_time):
            print(f'{name}: {value:.1f}')

        if np.isfinite(np.max(self.autocorr_time)) and nsteps < 50 * np.max(self.autocorr_time):
            print('WARNING: the chain is shorter than 50 autocorrelation times ({0:.0f} steps): the posterior may not be converged; increase mcmc_nsteps.'.format(np.max(self.autocorr_time)))
        burnin = 3 * np.max(self.autocorr_time)
        if not np.isfinite(burnin) or burnin >= nsteps:
            burnin = nsteps/2
        self.burnin = int(burnin)
        print('Burn-in:', self.burnin)

        # - Stuck walkers: walkers that stay at a much lower log-probability than the ensemble after the burn-in
        #   (left behind at the start) are not used for the posterior
        median_log_prob = np.median(self.log_prob[self.burnin:], axis=0)
        threshold = np.median(median_log_prob) - user.mcmc_stuck_walker_dlogp
        self.good_walkers = median_log_prob >= threshold
        n_bad = int(np.sum(~self.good_walkers))
        if n_bad:
            print('Removed {0} of {1} walkers stuck at log-prob more than {2} below the ensemble median.'.format(n_bad, nwalkers, user.mcmc_stuck_walker_dlogp))
        self.flat_samples = self.chain[self.burnin:, self.good_walkers, :].reshape(-1, ndim)

        self.flat_samples_phys = self.to_physical(self.flat_samples)

        percentiles = np.percentile(self.flat_samples, [16, 50, 84], axis=0,)
        q16 = percentiles[0]
        q50 = percentiles[1]
        q84 = percentiles[2]

        err_minus = q50 - q16
        err_plus = q84 - q50

        self.mcmc_results = []
        for name, value, low, high in zip(self.parameter_names, q50, err_minus, err_plus,):
            print(
                f'{name}: '
                f'{value:.6f} '
                f'-{low:.6f} '
                f'+{high:.6f}'
            )
            self.mcmc_results.append([name, value, low, high])

        for ky, band_model in self.model_MCMC['photometry'].items():
            print('- band {0}'.format(ky))
            print('\t source flux = {0}'.format(band_model['f_source']))
            print('\t blend flux = {0}'.format(band_model['f_blend']))

        for pn, pv in zip(self.parameter_names, self.best_mcmc_parameters):
            print('{0} = {1:.3f}'.format(pn, pv))
        print('chi2 = {0:.2f}'.format(self.chi2_mcmc))

        self.derived_samples = self.compute_derived_parameters(self.flat_samples_phys)
        for name in ['mL', 'pi_rel', 'parallax_source', 'distance_source', 'distance_lens']:
            q16, q50, q84 = np.percentile(self.derived_samples[name], [16, 50, 84])
            print('{0} = {1:.3f} -{2:.3f} +{3:.3f}'.format(name, q50, q50 - q16, q84 - q50))
        print('(parallax zero point {0:+.4f} mas {1})'.format(self.event.parallax_zeropoint_value(user)[0], 'applied' if user.apply_parallax_zeropoint else 'NOT applied'))

        if user.save_outputs:
            file_outputs.save_MCMC_fit(self)

    def save(self):
        file_outputs.save_user_inputs(self)
        file_outputs.save_event_info(self)
        if self.de_fit is not None:
            file_outputs.save_DE_fit(self)
        if self.initial_fit_results is not None:
            file_outputs.save_initial_fit(self)
        if self.sampler is not None:
            file_outputs.save_MCMC_fit(self)
        print('Outputs saved in {0}'.format(self.output_dir))

    def plot_predata(self):
        plots.plot_predata(self, lmFitted=self.event.lmfitted)
        self.predata_plotted = True

    def plot_DE(self):
        plots.plot_DE(self)

    def plot_MCMC(self):
        plots.plot_MCMC(self)

    def plot_initial(self):
        if self.model_INIT is None:
            raise ValueError('Run run_initial_fit first.')
        plots.plot_model(self, self.model_INIT, 'INIT')

    def plot_all(self):
        if not self.predata_plotted:
            self.plot_predata()
        if self.de_fit is not None:
            self.plot_DE()
        if self.model_INIT is not None:
            self.plot_initial()
        if self.sampler is not None:
            self.plot_MCMC()
