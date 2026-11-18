class UserInputs:
    def __init__(self, ):
        self.source_id = None
        self.path_data = None
        self.dir_data = None

        self.use_agis_valid = True
        self.use_binned_astrometry = False

        self.phot_selected = ['gaiaG_G', 'gaiaBP_BP', 'gaiaRP_RP']

        self.model_name = 'PSPL'

        # self.blend_flux = 'noblend'
        self.blend_flux = 'fblend'

        # - Parallax reference time t0par [JD] (geocentric frame of the photometric parameters)
        #   t0par = None           -> t0par from the static LM fit of the G light curve (LM always runs)
        #   t0par = value, fitLM = True  -> t0par = value; the LM fit is still run (plots, starting values)
        #   t0par = value, fitLM = False -> t0par = value; no LM fit
        #   (astrometry only: t0par is always photometric_parameters['t0par'])
        self.t0par = None
        self.fitLM = True

        # - Blend flux in the non-G bands (G-band blend = lens light, rG >= 0, or zero for noblend)
        #   True  := unconstrained linear fit, the blend flux may be negative (as in pyLIMA)
        #   False := non-negative least squares (blend flux >= 0)
        self.allow_negative_blend = True

        # - Gaia parallax zero point (applied to the derived quantities after the fit, see derived parameters)
        #   apply_parallax_zeropoint: correct the fitted source parallax, varpi_S,true = varpi_S,fit - Z
        #   parallax_zeropoint: Z [mas]; None := 'tentative_parallax_bias' of the Gaia DR4 source file
        self.apply_parallax_zeropoint = True
        self.parallax_zeropoint = None

        # - How the MCMC is started
        #   'DE'      := differential evolution first, walkers around the DE solution (run_DE, then run_MCMC)
        #   'initial' := no DE: walkers around an initial fit of the photometry (initial_fit_method) and the
        #                Gaia catalogue 5p solution, with an assumed thetaE (run_initial_fit, then run_MCMC)
        self.mcmc_start = 'DE'
        #   photometric fit with annual parallax (same model and t0par as the joint fit): 'trf' (bounded) or 'lm'
        self.initial_fit_method = 'trf'
        #   bands used in the initial photometric fit; None := all selected bands (phot_selected)
        self.initial_fit_bands = None
        #   sign of u0 of the starting point: 'best' (lowest chi2 of the two) or +1 / -1
        self.initial_u0_sign = 'best'
        #   starting thetaE [mas]:
        #   'residuals' := from the along-scan residuals of the Gaia catalogue 5p solution, thetaE ~ sqrt(8) * shift / fs
        #   'pi_rel'    := thetaE = pi_rel / piE with pi_rel = varpi_S (D_S / D_L - 1), D_L = lens_distance_fraction * D_S
        #   'value'     := thetaE_init_value
        #   ('residuals' falls back to 'pi_rel' when the residuals show no signal above the noise)
        self.thetaE_init_method = 'residuals'
        self.thetaE_init_value = None
        self.lens_distance_fraction = 0.5
        #   spread of the starting walkers: thetaE log-normal (dex), photometric parameters in units of the
        #   initial-fit errors, astrometric parameters in units of the catalogue errors x inflation
        #   (None := the catalogue RUWE, at least 1)
        self.thetaE_init_spread_dex = 0.3
        self.init_spread_photometry = 1.0
        self.init_catalogue_error_inflation = None

        # - Astrometry only: fit the astrometry with the photometric parameters of a photometric fit (pyLIMA, geocentric)
        #   None := joint fit of the photometry and the astrometry
        #   {'t0': , 'u0': , 'tE': , 'piEN': , 'piEE': , 't0par': } := these are kept fixed and only the astrometry is fitted
        #       t0par: parallax reference time of the photometric fit [JD], required
        #       optional 'fsource' and 'fblend' (G band, any flux unit): fix the lens light to fblend / fsource,
        #       otherwise it is solved from the Gaia G light curve with the fixed magnification (blend_flux = 'fblend')
        self.photometric_parameters = None
        #   1 sigma errors of the photometric fit, e.g. {'piEN': , 'piEE': }: these parameters are fitted with
        #   Gaussian priors instead of being fixed (still astrometry only). None := all fixed
        self.photometric_parameter_errors = None
        #   range of these parameters in the fit: +- this many sigma
        self.photometric_prior_n_sigma = 10.0

        # - Whether to fit flux or polyfit
        self.fit_flux = False

        # - Whether to use logarithmic or not parameters (tE, rho, thetaE)
        self.use_log10 = False

        # - Limb Darkening Coefficients
        self.path_claret_tables = None
        self.path_yoo_table = None
        self.fn_yoo_table = 'Yoo_B0B1.dat'

        # DE-FIT
        self.de_max_iteration = 20000
        self.de_population_size = 10
        self.de_display_progress = True
        self.de_strategy = 'best1bin'
        self.de_workers = 1
        self.de_init = 'sobol'
        self.de_mutation = (0.5, 1.5)
        self.de_recombination = 0.7
        self.de_polish = False
        self.de_tol = 0.0
        self.de_atol = 1.0

        # MCMC
        self.mcmc_nsteps = 10000
        self.mcmc_nwalkers_per_dim = 4
        self.mcmc_walker_scale = 1e-3 # Start walkers close to DE solution
        # walkers whose median log-prob after the burn-in is this much below the ensemble median are dropped
        self.mcmc_stuck_walker_dlogp = 25.0

        # Outputs
        self.path_outputs = 'outputs'
        self.save_outputs = True
        self.plot_predata = True
        self.show_plots = True
        self.plot_formats = ['png', 'pdf']
        self.plot_dense_model = True
        self.plot_n_dense = 200
