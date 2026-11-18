import json
import os
from datetime import datetime

import numpy as np
import pandas as pd


def create_run_directory(user):
    fit_type = '_astrometry' if user.photometric_parameters is not None else ''
    start = ''
    if getattr(user, 'mcmc_start', 'DE') == 'initial':
        sign = user.initial_u0_sign
        start = '_start-initial-u0{0}'.format('best' if sign == 'best' else ('pos' if int(sign) > 0 else 'neg'))
    run_name = '{0}_{1}{2}{3}_{4}'.format(user.model_name, user.blend_flux, fit_type, start, datetime.now().strftime('%Y%m%d-%H%M%S'))
    base_dir = os.path.join(user.path_outputs, str(user.source_id), run_name)
    # unique directory, also for runs started in the same second (e.g. in parallel)
    output_dir, counter = base_dir, 1
    while True:
        try:
            os.makedirs(output_dir)
            break
        except FileExistsError:
            counter += 1
            output_dir = '{0}_{1}'.format(base_dir, counter)
    os.makedirs(os.path.join(output_dir, 'plots'), exist_ok=True)
    return(output_dir)


def to_serializable(value):
    if isinstance(value, dict):
        return({str(key): to_serializable(val) for key, val in value.items()})
    if isinstance(value, (list, tuple)):
        return([to_serializable(val) for val in value])
    if isinstance(value, np.ndarray):
        return(value.tolist())
    if isinstance(value, np.generic):
        return(value.item())
    return(value)


def save_json(data, output_dir, fn):
    with open(os.path.join(output_dir, fn), 'w') as file:
        json.dump(to_serializable(data), file, indent=4, default=str)


def save_user_inputs(fit):
    save_json(vars(fit.user), fit.output_dir, 'user_inputs.json')


def save_event_info(fit):
    event = fit.event
    event_info = {'source_id': event.source_id,
                  'ra_deg': event.ra_deg,
                  'dec_deg': event.dec_deg,
                  'trefpllx': event.trefpllx,
                  'trefpllx_source': event.trefpllx_source,
                  'fit_LM_results': event.fit_LM_results,
                  'catalogue_5p': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], event.catalogue_5p)),
                  'catalogue_5p_errors': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], event.catalogue_5p_errors)),
                  'catalogue_ruwe': event.catalogue_ruwe,
                  'parallax_zeropoint': event.parallax_zeropoint_value(fit.user)[0],
                  'parallax_zeropoint_origin': event.parallax_zeropoint_value(fit.user)[1],
                  'apply_parallax_zeropoint': fit.user.apply_parallax_zeropoint,
                  'allow_negative_blend': fit.user.allow_negative_blend,
                  'mcmc_start': fit.user.mcmc_start,
                  'n_astrometry': len(event.epoch_astro['centroid_pos_al']),
                  'n_photometry': {ky: len(vals[0]) for ky, vals in event.epoch_photo.items()},
                  'photometry_info': {ky: event.photometry_info[ky] for ky in event.epoch_photo.keys()},
                  'fit_parameter_names': fit.fit_parameter_names,
                  'bounds': dict(zip(fit.fit_parameter_names, fit.bounds_formatted)),
                  'astrometry_only': fit.astrometry_only,
                  }
    if fit.astrometry_only:
        event_info['photometric_parameters'] = fit.user.photometric_parameters
        event_info['photometric_parameters_fixed'] = [name for name, index in zip(['t0', 'u0', 'tE', 'piEN', 'piEE'], fit.photokys) if index is None]
        event_info['photometric_priors'] = {fit.phys_parameter_names[index]: {'mean': mean, 'sigma': sigma} for index, (mean, sigma, is_log10) in fit.photometric_priors.items()}
        event_info['rG_fixed'] = fit.rG_fixed
        event_info['rG_origin'] = fit.rG_origin
    save_json(event_info, fit.output_dir, 'event_info.json')


def save_dense_model(fit, model, prefix):
    # smooth model light curves (for plots of saved runs, e.g. compare_fits); skipped if not available
    try:
        dense_model = fit.compute_dense_model(model)
    except Exception as error:
        print('Dense model not saved: {0}'.format(error))
        return
    if dense_model is None:
        return
    for ky, band_dense in dense_model['photometry'].items():
        pd.DataFrame({'time_JD': band_dense['times'], 'model_flux': band_dense['model']}).to_csv(
            os.path.join(fit.output_dir, '{0}_dense_model_photometry_{1}.csv'.format(prefix, ky)), index=False)


def save_model(model, output_dir, prefix):
    for ky, band_model in model['photometry'].items():
        df_band = pd.DataFrame({'time_JD': band_model['times'],
                                'flux': band_model['flux'],
                                'flux_error': band_model['err_flux'],
                                'magnification': band_model['magnification'],
                                'model_flux': band_model['model'],
                                'residual_sigma': band_model['residuals'],
                                })
        df_band.to_csv(os.path.join(output_dir, '{0}_model_photometry_{1}.csv'.format(prefix, ky)), index=False)

    df_astro = pd.DataFrame({'time_JD': model['t_astro_JD'],
                             'centroid_pos_al': model['x_astro'],
                             'centroid_pos_error_al': model['errx_astro'],
                             'model_al': model['x_al_model'],
                             'source_only_al': model['x_al_source'],
                             'baseline_al': model['x_al_baseline'],
                             'residual_sigma': model['residuals_astrometry'],
                             })
    df_astro['catalogue_5p_al'] = model['x_al_catalogue']
    df_astro['residual_catalogue_sigma'] = model['residuals_catalogue']
    df_astro.to_csv(os.path.join(output_dir, '{0}_model_astrometry.csv'.format(prefix)), index=False)


def model_summary(model):
    summary = {'chi2': model['chi2'],
               'chi2_catalogue_5p_astrometry': model['chi2_catalogue'],
               'photometry_fitted': model['photometry_fitted'],
               'chi2_photometry': model['chi2_photometry'],
               'chi2_astrometry': model['chi2_astrometry'],
               'fluxes': {ky: {'f_source': band_model['f_source'], 'f_blend': band_model['f_blend']}
                          for ky, band_model in model['photometry'].items()},
               'helio_params': dict(zip(['t0_helio_rjd', 'tE_helio', 'u0_helio', 'piEN_helio', 'piEE_helio'], model['helio_params'])),
               'source_5p': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], model['source_5p'])),
               'lens_5p': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], model['lens_5p'])),
               'baseline_5p': dict(zip(['drac', 'ddec', 'parallax', 'pmra', 'pmdec'], model['baseline_5p'])),
               'fitparams_photo': dict(zip(['t0', 'u0', 'tE', 'piEN', 'piEE'], model['fitparams_photo'])),
               'rG': model['fitparams_rG'],
               }
    return(summary)


def save_DE_fit(fit):
    de_fit = fit.de_fit
    derived = fit.compute_derived_parameters(fit.best_parameters_phys)
    results = {'best_parameters': dict(zip(fit.fit_parameter_names, fit.best_parameters)),
               'best_parameters_phys': dict(zip(fit.phys_parameter_names, fit.best_parameters_phys)),
               'derived_parameters': {name: values[0] for name, values in derived.items()},
               'best_objective': fit.best_objective,
               'chi2_from_fit': fit.chi2_from_fit,
               'success': de_fit.success,
               'message': de_fit.message,
               'nit': de_fit.nit,
               'nfev': de_fit.nfev,
               'model': model_summary(fit.model_DE),
               }
    save_json(results, fit.output_dir, 'DE_fit_results.json')
    np.save(os.path.join(fit.output_dir, 'DE_parameter_history.npy'), fit.DE_parameter_history_array)
    np.save(os.path.join(fit.output_dir, 'DE_nll_history.npy'), fit.DE_nll_history_array)
    save_model(fit.model_DE, fit.output_dir, 'DE')
    save_dense_model(fit, fit.model_DE, 'DE')


def percentile_table(names, samples):
    q16, q50, q84 = np.percentile(samples, [16, 50, 84], axis=0)
    return(pd.DataFrame({'parameter': names, 'median': q50, 'err_minus': q50 - q16, 'err_plus': q84 - q50}))


def save_MCMC_fit(fit):
    np.save(os.path.join(fit.output_dir, 'MCMC_chain.npy'), fit.chain)
    np.save(os.path.join(fit.output_dir, 'MCMC_log_prob.npy'), fit.log_prob)

    df_fit = percentile_table(fit.fit_parameter_names, fit.flat_samples)
    df_fit.insert(0, 'space', 'fit')
    df_phys = percentile_table(fit.phys_parameter_names, fit.flat_samples_phys)
    df_phys.insert(0, 'space', 'physical')
    derived_names = list(fit.derived_samples.keys())
    df_derived = percentile_table(derived_names, np.column_stack([fit.derived_samples[name] for name in derived_names]))
    df_derived.insert(0, 'space', 'derived')
    pd.concat([df_fit, df_phys, df_derived], ignore_index=True).to_csv(os.path.join(fit.output_dir, 'MCMC_results.csv'), index=False)

    results = {'best_mcmc_parameters': dict(zip(fit.fit_parameter_names, fit.best_mcmc_parameters)),
               'best_mcmc_parameters_phys': dict(zip(fit.phys_parameter_names, fit.best_mcmc_parameters_phys)),
               'best_mcmc_log_prob': fit.best_mcmc_log_prob,
               'chi2_mcmc': fit.chi2_mcmc,
               'nsteps': fit.chain.shape[0],
               'nwalkers': fit.chain.shape[1],
               'burnin': fit.burnin,
               'n_walkers_removed_stuck': int(np.sum(~fit.good_walkers)),
               'autocorr_time': dict(zip(fit.fit_parameter_names, fit.autocorr_time)),
               'model': model_summary(fit.model_MCMC),
               }
    save_json(results, fit.output_dir, 'MCMC_fit_results.json')
    save_model(fit.model_MCMC, fit.output_dir, 'MCMC')
    save_dense_model(fit, fit.model_MCMC, 'MCMC')


def save_initial_fit(fit):
    results = dict(fit.initial_fit_results)
    results['start_parameters_phys'] = dict(zip(fit.phys_parameter_names, fit.initial_parameters_phys))
    derived = fit.compute_derived_parameters(fit.initial_parameters_phys)
    results['derived_parameters'] = {name: values[0] for name, values in derived.items()}
    results['model'] = model_summary(fit.model_INIT)
    results['photometric_fits'] = {str(sign): value for sign, value in results['photometric_fits'].items()}
    save_json(results, fit.output_dir, 'INIT_fit_results.json')
    save_model(fit.model_INIT, fit.output_dir, 'INIT')
    save_dense_model(fit, fit.model_INIT, 'INIT')
