'''
One event, several fitting methods: Gaia DR4 catalogue 5p solution (no microlensing) and the joint
microlensing fits of the no-blend and blend (lens light) models, each started

    DE              DE -> MCMC
    TRF_u0pos       TRF photometric fit (u0 > 0) + catalogue 5p + assumed thetaE -> MCMC
    TRF_u0neg       TRF photometric fit (u0 < 0) + catalogue 5p + assumed thetaE -> MCMC
    (LM_u0pos, LM_u0neg, TRF_u0best, ... are also understood)

and the comparison of all of them: convergence, which solution each run reached, photometric chi2 and residuals,
astrometric chi2 against the Gaia catalogue 5p solution, BIC, time.

Steps:
    catalogue = catalogue_astrometry(event)                   # 1. Gaia 5p model and residuals
    save_catalogue_astrometry(catalogue, path_outputs, source_id)
    run_fit(event, user, method)                              # 2.-4. one fit (DE or initial-fit start) + MCMC
    result = compare_event_methods(event_name, path_data, path_outputs)   # 5. comparison (reads the saved files)

The comparison only reads saved files, so it can be rerun at any time without refitting.
'''

import glob
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from mmwDR4ulens.outputs import compare_fits as cf

BLENDS = ('noblend', 'fblend')
METHODS = ('DE', 'TRF_u0pos', 'TRF_u0neg')
CATALOGUE_DIR = 'catalogue_5p'
COMPARISON_PREFIX = 'comparison_methods'

BLEND_LABELS = cf.MODEL_LABELS
# no blend: blues, blend: oranges; one shade / marker / line style per method
RUN_COLORS = {('noblend', 0): '#1c5aa6', ('noblend', 1): '#2a78d6', ('noblend', 2): '#7fb2ee',
              ('fblend', 0): '#b3471b', ('fblend', 1): '#eb6834', ('fblend', 2): '#f4a77f'}
METHOD_MARKERS = ['o', '^', 'v', 's', 'D', 'P']
METHOD_LINESTYLES = ['-', '--', ':', '-.', (0, (5, 1)), (0, (1, 1))]
COLOR_DATA, COLOR_NEUTRAL, COLOR_CATALOGUE = '#52514e', '#52514e', '#8a8984'
CORE_PARAMETERS = ['t0', 'u0', 'tE', 'piEN', 'piEE', 'thetaE', 'rG', 'parallax', 'pmra', 'pmdec', 'drac', 'ddec']


# ------------------------------------------------------------------------------------------------
# Methods and run labels
# ------------------------------------------------------------------------------------------------
def method_options(method):
    '''UserInputs options of a method key: 'DE' or '<TRF|LM>_u0<pos|neg|best>'.'''
    if method == 'DE':
        return({'mcmc_start': 'DE'})
    try:
        fit_method, sign = method.split('_u0')
        sign = {'pos': 1, 'neg': -1, 'best': 'best'}[sign]
        assert fit_method.lower() in ('trf', 'lm')
    except (ValueError, KeyError, AssertionError):
        raise ValueError("Unknown method '{0}': use 'DE' or '<TRF|LM>_u0<pos|neg|best>'.".format(method))
    return({'mcmc_start': 'initial', 'initial_fit_method': fit_method.lower(), 'initial_u0_sign': sign})


def method_of_run(user):
    '''Method key of a saved run from its user_inputs.json (older runs without mcmc_start: DE).'''
    if user.get('mcmc_start', 'DE') != 'initial':
        return('DE')
    sign = user.get('initial_u0_sign', 'best')
    sign = 'best' if sign in ('best', None) else ('pos' if int(sign) > 0 else 'neg')
    return('{0}_u0{1}'.format(str(user.get('initial_fit_method', 'trf')).upper(), sign))


def method_label(method):
    if method == 'DE':
        return('DE -> MCMC')
    fit_method, sign = method.split('_u0')
    return('{0} u0{1} -> MCMC'.format(fit_method, {'pos': '+', 'neg': '-', 'best': ' best'}[sign]))


def run_key(blend, method):
    return('{0} | {1}'.format(blend, method))


def run_label(blend, method):
    return('{0} | {1}'.format(BLEND_LABELS.get(blend, blend), method_label(method)))


def _style(blend, method, methods):
    i = list(methods).index(method) if method in methods else 0
    return({'color': RUN_COLORS.get((blend, i % 3), '#777777'), 'marker': METHOD_MARKERS[i % 6], 'ls': METHOD_LINESTYLES[i % 6]})


# ------------------------------------------------------------------------------------------------
# 1. Gaia catalogue 5p solution (no microlensing)
# ------------------------------------------------------------------------------------------------
def catalogue_astrometry(event):
    '''
    Along-scan model of the Gaia DR4 catalogue 5p solution at the epochs of the epoch astrometry, its residuals and chi2,
    and (for reference) the 5p solution refitted to these epochs by weighted least squares (still no microlensing).
    The event must be prepared (event.prepare(), or any JointFit of it).
    '''
    if not event.prepared:
        event.prepare()
    ast = event.epoch_astro
    phi = np.asarray(ast['phi_rad'], dtype=float)
    t = np.asarray(ast['t_astro_JD'], dtype=float)
    x = np.asarray(ast['centroid_pos_al'], dtype=float)
    err = np.asarray(ast['centroid_pos_error_al'], dtype=float)
    design_al = np.sin(phi)[:, None] * event.design_matrix[0] + np.cos(phi)[:, None] * event.design_matrix[1]   # N x 5

    p_cat = np.asarray(event.catalogue_5p, dtype=float)
    x_cat = design_al @ p_cat
    p_no_plx = p_cat.copy()
    p_no_plx[2] = 0.0
    x_offset_pm = design_al @ p_no_plx                      # offset + proper motion (no parallax)
    res_cat = (x - x_cat) / err

    w = 1.0 / err
    p_refit, *_ = np.linalg.lstsq(design_al * w[:, None], x * w, rcond=None)
    cov_refit = np.linalg.inv((design_al * w[:, None]).T @ (design_al * w[:, None]))
    x_refit = design_al @ p_refit
    res_refit = (x - x_refit) / err

    src = event.loaded_source_data
    names = ['drac', 'ddec', 'parallax', 'pmra', 'pmdec']
    table = pd.DataFrame({'time_JD': t, 'transit_id': np.asarray(ast['transit_id']) if 'transit_id' in ast else np.arange(len(t)),
                          'phi_rad': phi, 'centroid_pos_al': x, 'centroid_pos_error_al': err,
                          'catalogue_5p_al': x_cat, 'catalogue_offset_pm_al': x_offset_pm,
                          'residual_catalogue': x - x_cat, 'residual_catalogue_sigma': res_cat,
                          'refit_5p_al': x_refit, 'residual_refit_sigma': res_refit})

    def source_value(key):
        try:
            return(float(src.get(key)))
        except (TypeError, ValueError):
            return(None)

    info = {'source_id': int(event.source_id), 'n_astrometry': int(len(x)),
            'catalogue_5p': dict(zip(names, p_cat)), 'catalogue_5p_errors': dict(zip(names, event.catalogue_5p_errors)),
            'ruwe': event.catalogue_ruwe, 'parallax_zeropoint_catalogue': getattr(event, 'parallax_zeropoint_catalogue', None),
            'chi2_catalogue': float(np.sum(res_cat ** 2)), 'chi2_catalogue_per_point': float(np.mean(res_cat ** 2)),
            'refit_5p': dict(zip(names, p_refit)), 'refit_5p_errors': dict(zip(names, np.sqrt(np.diag(cov_refit)))),
            'chi2_refit': float(np.sum(res_refit ** 2)), 'chi2_refit_per_point': float(np.mean(res_refit ** 2)),
            'astrometric_chi2_al (catalogue)': source_value('astrometric_chi2_al'),
            'astrometric_n_good_obs_al (catalogue)': source_value('astrometric_n_good_obs_al'),
            'astrometric_excess_noise (catalogue)': source_value('astrometric_excess_noise')}
    return({'table': table, 'info': info})


def save_catalogue_astrometry(catalogue, path_outputs, source_id, formats=('png', 'pdf'), show=False):
    out = os.path.join(path_outputs, str(source_id), CATALOGUE_DIR)
    os.makedirs(out, exist_ok=True)
    catalogue['table'].to_csv(os.path.join(out, 'catalogue_astrometry.csv'), index=False)
    with open(os.path.join(out, 'catalogue_astrometry.json'), 'w') as file:
        json.dump(catalogue['info'], file, indent=2, default=_json_default)
    fig = plot_catalogue_astrometry(catalogue)
    for fmt in formats:
        fig.savefig(os.path.join(out, 'catalogue_astrometry_1d.{0}'.format(fmt)), dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    else:
        plt.close(fig)
    return(out)


def load_catalogue_astrometry(path_outputs, source_id):
    out = os.path.join(path_outputs, str(source_id), CATALOGUE_DIR)
    path_csv, path_json = os.path.join(out, 'catalogue_astrometry.csv'), os.path.join(out, 'catalogue_astrometry.json')
    if not (os.path.exists(path_csv) and os.path.exists(path_json)):
        return(None)
    with open(path_json) as file:
        info = json.load(file)
    return({'table': pd.read_csv(path_csv), 'info': info})


def plot_catalogue_astrometry(catalogue):
    '''Top: AL position minus the catalogue offset and proper motion (parallax + any microlensing), with the catalogue
    parallax signal. Bottom: residuals of the catalogue 5p solution (per transit) = the signal the 5p model does not explain.'''
    tab, info = catalogue['table'], catalogue['info']
    t = tab['time_JD'].values - 2450000
    tb, (y_data, y_cat, r_cat, r_refit), eb = cf._bin_transits(
        t, tab['centroid_pos_error_al'].values, tab['centroid_pos_al'] - tab['catalogue_offset_pm_al'],
        tab['catalogue_5p_al'] - tab['catalogue_offset_pm_al'], tab['residual_catalogue'],
        tab['centroid_pos_al'] - tab['refit_5p_al'])
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1.3]})
    ax = axs[0]
    ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
    ax.errorbar(tb, y_data, yerr=eb, fmt='o', ms=3, lw=0.7, color=COLOR_DATA, label='Data - catalogue offset & p.m. (per transit)')
    ax.scatter(tb, y_cat, s=26, marker='s', facecolors='none', edgecolors=COLOR_CATALOGUE, zorder=5, label='Gaia catalogue 5p: parallax signal')
    ax.set_ylabel('AL signal [mas]')
    ax.legend(fontsize=8)
    ax.set_title('Gaia DR4 {0}: catalogue 5p solution (no microlensing)'.format(info['source_id']), fontsize=10)
    ax = axs[1]
    ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
    ax.errorbar(tb, r_cat, yerr=eb, fmt='s', ms=3, lw=0.7, color=COLOR_CATALOGUE,
                label='catalogue 5p: chi2 = {0:.1f} (chi2/N = {1:.2f})'.format(info['chi2_catalogue'], info['chi2_catalogue_per_point']))
    ax.scatter(tb, r_refit, s=10, color='#000000', zorder=5,
               label='5p refitted to these epochs: chi2 = {0:.1f} (chi2/N = {1:.2f})'.format(info['chi2_refit'], info['chi2_refit_per_point']))
    ax.set_ylabel('Residual [mas]')
    ax.set_xlabel('JD - 2450000')
    ax.legend(fontsize=8)
    ax.set_title('Residuals of the unlensed 5p model ({0} observations; RUWE = {1:.2f})'.format(info['n_astrometry'], info['ruwe'] or np.nan), fontsize=10)
    fig.tight_layout()
    return(fig)


# ------------------------------------------------------------------------------------------------
# 2.-4. One fit
# ------------------------------------------------------------------------------------------------
def run_fit(event, user, method, plot=True, verbose=True):
    '''
    Joint fit of one blend model (user.blend_flux) with one method, then MCMC; saves everything (JointFit.save())
    and the timing (timing.json) in the run directory. Returns the JointFit.
    '''
    from mmwDR4ulens.fits.joint_fit import JointFit
    for key, value in method_options(method).items():
        setattr(user, key, value)
    event.user = user
    t_start = time.time()
    fit = JointFit(event, user)
    timing = {'method': method, 'blend_flux': user.blend_flux}
    if method == 'DE':
        t = time.time()
        fit.run_DE()
        timing['start_fit_s'] = time.time() - t
        if plot:
            fit.plot_DE()
    else:
        t = time.time()
        fit.run_initial_fit()
        timing['start_fit_s'] = time.time() - t
        if plot:
            fit.plot_initial()
    t = time.time()
    fit.run_MCMC()
    timing['MCMC_s'] = time.time() - t
    timing['total_fit_s'] = timing['start_fit_s'] + timing['MCMC_s']
    timing['wall_clock_incl_setup_s'] = time.time() - t_start
    if plot:
        fit.plot_MCMC()
    fit.save()
    with open(os.path.join(fit.output_dir, 'timing.json'), 'w') as file:
        json.dump(timing, file, indent=2)
    if verbose:
        print('{0}: start fit {1:.0f} s, MCMC {2:.0f} s -> {3}'.format(run_label(user.blend_flux, method), timing['start_fit_s'], timing['MCMC_s'], fit.output_dir))
    return(fit)


# ------------------------------------------------------------------------------------------------
# Finding and loading the runs
# ------------------------------------------------------------------------------------------------
def list_method_runs(path_outputs, source_id):
    runs = cf.list_runs(path_outputs, source_id)
    if not len(runs):
        return(runs)
    runs = runs[runs['blend_flux'].notna()].copy()
    runs['method'] = [method_of_run(cf._read_json(os.path.join(d, 'user_inputs.json')) or {}) for d in runs['run_dir']]
    return(runs)


def find_runs(path_outputs, source_id, blends=BLENDS, methods=METHODS):
    '''Latest complete (MCMC) joint run for every blend model and method: {run_key: run_dir}.'''
    runs = list_method_runs(path_outputs, source_id)
    found = {}
    if not len(runs):
        return(found)
    runs = runs[runs['has_MCMC'] & ~runs['astrometry_only']]
    for blend in blends:
        for method in methods:
            candidates = runs[(runs['blend_flux'] == blend) & (runs['method'] == method)]
            if len(candidates):
                found[run_key(blend, method)] = candidates.sort_values('modified').iloc[-1]['run_dir']
    return(found)


def load_runs(run_dirs):
    runs = {}
    for key, run_dir in run_dirs.items():
        run = cf.load_run(run_dir)
        run['method'] = method_of_run(run['user'])
        run['key'] = key
        run['label'] = run_label(run['blend_flux'], run['method'])
        run['INIT'] = cf._read_json(os.path.join(run_dir, 'INIT_fit_results.json'))
        run['timing'] = cf._read_json(os.path.join(run_dir, 'timing.json')) or {}
        runs[key] = run
    return(runs)


# ------------------------------------------------------------------------------------------------
# 5. Comparison
# ------------------------------------------------------------------------------------------------
def photometry_statistics(run, stage='MCMC'):
    '''chi2, N, chi2/N and rms of the normalised residuals per band.'''
    rows = {}
    for band, df in run['models'][stage][0].items():
        r = df['residual_sigma'].values
        rows[band] = {'chi2': float(np.sum(r ** 2)), 'N': int(len(r)), 'chi2/N': float(np.mean(r ** 2)),
                      'rms [sigma]': float(np.sqrt(np.mean(r ** 2))), 'median |res| [sigma]': float(np.median(np.abs(r)))}
    return(pd.DataFrame(rows).T)


def _timing(run):
    timing = dict(run['timing'])
    if not timing:
        return({'start fit [s]': np.nan, 'MCMC [s]': np.nan})
    return({'start fit [s]': timing.get('start_fit_s', np.nan), 'MCMC [s]': timing.get('MCMC_s', np.nan)})


def methods_table(runs, samples, infos, catalogue_info=None):
    '''One column per run: likelihood, BIC, convergence, chi2 (photometry per band, astrometry vs catalogue), time, parameters.'''
    best_lp = max((run['MCMC']['best_mcmc_log_prob'] for run in runs.values() if run['MCMC']), default=np.nan)
    columns = {}
    for key, run in runs.items():
        mc = run['MCMC']
        if mc is None:
            continue
        n, k = cf.n_data(run), cf.n_free_parameters(run)
        conv = cf.convergence(run, infos[key])
        astro = run['models']['MCMC'][1]
        chi2_astro = mc['model'].get('chi2_astrometry')
        chi2_cat = mc['model'].get('chi2_catalogue_5p_astrometry')
        if chi2_cat is None and astro is not None and 'residual_catalogue_sigma' in astro:
            chi2_cat = float(np.sum(astro['residual_catalogue_sigma'] ** 2))
        if chi2_cat is None and catalogue_info:
            chi2_cat = catalogue_info['chi2_catalogue']
        n_astro = run['event'].get('n_astrometry', len(astro) if astro is not None else np.nan)
        row = {'blend': BLEND_LABELS.get(run['blend_flux'], run['blend_flux']), 'method': method_label(run['method']), 'run': run['run'],
               'max log-prob': mc['best_mcmc_log_prob'], '-2 Delta lnL to best run': 2 * (best_lp - mc['best_mcmc_log_prob'])}
        row.update(cf.information(-mc['best_mcmc_log_prob'], k, n))
        row.update({'n_steps': conv.get('n_steps'), 'tau_max': conv.get('tau_max'), 'n_steps / tau_max': conv.get('n_steps / tau_max'),
                    'split-half drift [sigma]': conv.get('max split-half drift [sigma]'), 'acceptance': conv.get('acceptance'),
                    'walkers removed': conv.get('n_walkers_removed'), 'converged': conv.get('converged')})
        row.update(_timing(run))
        if run['method'] == 'DE' and run['DE']:
            row['start: chi2'] = run['DE']['model'].get('chi2')        # chi2 of the MCMC starting point
            row['start: function evaluations'] = run['DE'].get('nfev')
        elif run['INIT']:
            row['start: chi2'] = run['INIT']['model'].get('chi2')
            chosen = run['INIT'].get('chosen', {})
            row['start: function evaluations'] = np.nan
            row['start: photometric chi2 (TRF/LM)'] = chosen.get('chi2')
            fits = run['INIT'].get('photometric_fits', {})
            chi2_signs = {s: (f or {}).get('chi2') for s, f in fits.items()}
            if '1' in chi2_signs and '-1' in chi2_signs and chi2_signs['1'] is not None and chi2_signs['-1'] is not None:
                row['start: photometric chi2(u0-) - chi2(u0+)'] = chi2_signs['-1'] - chi2_signs['1']
        row['chi2 (best)'] = mc.get('chi2_mcmc')
        row['chi2 photometry'] = mc['model'].get('chi2_photometry')
        for band, stats in photometry_statistics(run).iterrows():
            row['chi2/N {0}'.format(band)] = '{0:.2f} ({1:d})'.format(stats['chi2/N'], int(stats['N']))
        row['chi2 astrometry'] = chi2_astro
        row['chi2/N astrometry'] = chi2_astro / n_astro if chi2_astro is not None and n_astro else np.nan
        row['chi2 astrometry catalogue 5p'] = chi2_cat
        row['Delta chi2 astrometry (catalogue 5p - model)'] = chi2_cat - chi2_astro if chi2_cat is not None and chi2_astro is not None else np.nan
        if catalogue_info:
            row['Delta chi2 astrometry (refit 5p - model)'] = catalogue_info['chi2_refit'] - chi2_astro if chi2_astro is not None else np.nan
        df = samples[key]
        for name in cf.PARAMETERS + cf.DERIVED:
            if df is not None and name in df:
                m, lo, hi = cf.summarise(df[name])
                row[name] = '{0:.4f} -{1:.4f} +{2:.4f}'.format(m, lo, hi)
            else:
                row[name] = '--'
        columns[run['label']] = row
    return(pd.DataFrame(columns))


def _pull(a, b, name):
    ma, la, ha = cf.summarise(a[name])
    mb, lb, hb = cf.summarise(b[name])
    sigma = np.hypot(0.5 * (la + ha), 0.5 * (lb + hb))
    return((ma - mb) / sigma if sigma > 0 else np.nan)


def solution_table(runs, samples, max_pull=3.0, max_dchi2=10.0):
    '''
    For each blend model: the run with the highest max log-prob is the reference; every run is compared with it
    (-2 Delta lnL, largest parameter pull with the combined posterior sigma, sign of u0). A run reached the same solution
    if -2 Delta lnL < max_dchi2 and the largest pull < max_pull.
    '''
    rows = []
    for blend in BLENDS:
        keys = [k for k, r in runs.items() if r['blend_flux'] == blend and r['MCMC'] and samples[k] is not None]
        if not keys:
            continue
        ref = max(keys, key=lambda k: runs[k]['MCMC']['best_mcmc_log_prob'])
        for key in keys:
            run = runs[key]
            dchi2 = 2 * (runs[ref]['MCMC']['best_mcmc_log_prob'] - run['MCMC']['best_mcmc_log_prob'])
            names = [n for n in CORE_PARAMETERS if n in samples[key] and n in samples[ref]]
            pulls = {n: _pull(samples[key], samples[ref], n) for n in names} if key != ref else {n: 0.0 for n in names}
            worst = max(pulls, key=lambda n: abs(pulls[n])) if pulls else None
            u0 = float(np.median(samples[key]['u0']))
            same = key == ref or (dchi2 < max_dchi2 and (worst is None or abs(pulls[worst]) < max_pull))
            rows.append({'blend': BLEND_LABELS[blend], 'run': run['label'], 'reference (best run)': runs[ref]['label'],
                         'u0 sign': '+' if u0 > 0 else '-', '-2 Delta lnL to reference': dchi2,
                         'largest pull [sigma]': pulls[worst] if worst else np.nan, 'parameter': worst,
                         'same solution as reference': bool(same)})
    return(pd.DataFrame(rows))


# ------------------------------------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------------------------------------
def _methods_in(runs):
    methods = []
    for run in runs.values():
        if run['method'] not in methods:
            methods.append(run['method'])
    return(methods)


def plot_photometric_residuals(runs, zoom=None):
    '''Normalised photometric residuals per band (rows) and blend model (columns), all methods overlaid.'''
    methods = _methods_in(runs)
    bands = []
    for run in runs.values():
        bands += [b for b in run['models']['MCMC'][0] if b not in bands]
    blends = [b for b in BLENDS if any(r['blend_flux'] == b for r in runs.values())]
    if not bands or not blends:
        return(None)
    fig, axs = plt.subplots(len(bands), len(blends), figsize=(7.5 * len(blends), 2.4 * len(bands)), sharex=True, squeeze=False)
    for j, blend in enumerate(blends):
        for i, band in enumerate(bands):
            ax = axs[i, j]
            ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
            visible = []
            for run in runs.values():
                if run['blend_flux'] != blend or band not in run['models']['MCMC'][0]:
                    continue
                df = run['models']['MCMC'][0][band]
                st = _style(blend, run['method'], methods)
                chi2 = np.sum(df['residual_sigma'] ** 2)
                ax.scatter(df['time_JD'] - 2450000, df['residual_sigma'], s=9, marker=st['marker'], color=st['color'], alpha=0.8,
                           label='{0}: chi2 = {1:.1f}{2}'.format(method_label(run['method']), chi2, ' (all epochs)' if zoom is not None else ''))
                inside = np.ones(len(df), dtype=bool) if zoom is None else ((df['time_JD'] >= zoom[0]) & (df['time_JD'] <= zoom[1])).values
                visible += list(df['residual_sigma'].values[inside])
            if zoom is not None:
                ax.set_xlim(zoom[0] - 2450000, zoom[1] - 2450000)
            if visible:
                r = 1.15 * np.max(np.abs(visible))
                if r > 0:
                    ax.set_ylim(-r, r)
            ax.set_ylabel('{0}\nres. [sigma]'.format(band), fontsize=8)
            ax.legend(fontsize=7, loc='upper right')
            if i == 0:
                ax.set_title(BLEND_LABELS[blend], fontsize=10)
        axs[-1, j].set_xlabel('JD - 2450000')
    fig.suptitle('MCMC best fits: photometric residuals{0}'.format(' (around the peak)' if zoom is not None else ''))
    fig.tight_layout()
    return(fig)


def plot_lightcurves(runs, zoom=None):
    '''Light curves per band with the best model of each run (smooth model if saved, else at the data epochs).'''
    methods = _methods_in(runs)
    bands = []
    for run in runs.values():
        bands += [b for b in run['models']['MCMC'][0] if b not in bands]
    if not bands:
        return(None)
    fig, axs = plt.subplots(len(bands), 1, figsize=(11, 3.2 * len(bands)), sharex=True, squeeze=False)
    for i, band in enumerate(bands):
        ax = axs[i, 0]
        drawn = False
        for run in runs.values():
            df = run['models']['MCMC'][0].get(band)
            if df is None:
                continue
            if not drawn:
                ax.errorbar(df['time_JD'] - 2450000, df['flux'], yerr=df['flux_error'], fmt='o', ms=2.5, lw=0.6, color=COLOR_DATA, label='Data', zorder=1)
                drawn = True
            st = _style(run['blend_flux'], run['method'], methods)
            dense = run.get('dense_models', {}).get('MCMC', {}).get(band)
            if dense is not None and len(dense) > 1:
                ax.plot(dense['time_JD'] - 2450000, dense['model_flux'], color=st['color'], ls=st['ls'], lw=1.2, label=run['label'])
            else:
                order = np.argsort(df['time_JD'].values)
                ax.plot(df['time_JD'].values[order] - 2450000, df['model_flux'].values[order], color=st['color'], ls=st['ls'], lw=1.0,
                        label=run['label'] + ' (at data epochs)')
        ax.set_ylabel('Flux [{0}]'.format(band))
        if zoom is not None:
            ax.set_xlim(zoom[0] - 2450000, zoom[1] - 2450000)
            _ylim_to_window(ax, runs, band, zoom)
        if i == 0:
            ax.legend(fontsize=7, ncol=2)
    axs[-1, 0].set_xlabel('JD - 2450000')
    fig.suptitle('MCMC best fits: light curves')
    fig.tight_layout()
    return(fig)


def _ylim_to_window(ax, runs, band, window):
    values = []
    for run in runs.values():
        df = run['models']['MCMC'][0].get(band)
        if df is not None:
            inside = (df['time_JD'] >= window[0]) & (df['time_JD'] <= window[1])
            values += list((df['flux'] - df['flux_error'])[inside]) + list((df['flux'] + df['flux_error'])[inside])
        dense = run.get('dense_models', {}).get('MCMC', {}).get(band)
        if dense is not None:
            inside = (dense['time_JD'] >= window[0]) & (dense['time_JD'] <= window[1])
            values += list(dense['model_flux'][inside])
    if values:
        pad = 0.05 * (max(values) - min(values))
        ax.set_ylim(min(values) - pad, max(values) + pad)


def plot_astrometric_residuals(runs, catalogue=None):
    '''Along-scan residuals per transit: Gaia catalogue 5p (no microlensing), then each blend model with all methods.'''
    methods = _methods_in(runs)
    blends = [b for b in BLENDS if any(r['blend_flux'] == b and r['models']['MCMC'][1] is not None for r in runs.values())]
    if not blends:
        return(None)
    fig, axs = plt.subplots(1 + len(blends), 1, figsize=(11, 3.0 * (1 + len(blends))), sharex=True, squeeze=False)
    axs = axs[:, 0]
    # catalogue
    ref = next(r for r in runs.values() if r['models']['MCMC'][1] is not None)['models']['MCMC'][1]
    if catalogue is not None:
        tab = catalogue['table']
        t, err, r_cat = tab['time_JD'].values, tab['centroid_pos_error_al'].values, tab['residual_catalogue'].values
        chi2_cat, chi2_refit = catalogue['info']['chi2_catalogue'], catalogue['info']['chi2_refit']
    elif 'catalogue_5p_al' in ref:
        t, err, r_cat = ref['time_JD'].values, ref['centroid_pos_error_al'].values, (ref['centroid_pos_al'] - ref['catalogue_5p_al']).values
        chi2_cat, chi2_refit = float(np.sum(ref['residual_catalogue_sigma'] ** 2)), None
    else:
        t = None
    ax = axs[0]
    ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
    if t is not None:
        tb, (rb,), eb = cf._bin_transits(t - 2450000, err, r_cat)
        ax.errorbar(tb, rb, yerr=eb, fmt='s', ms=3, lw=0.7, color=COLOR_CATALOGUE)
        ax.set_title('Gaia catalogue 5p (no microlensing): chi2 = {0:.1f}{1}'.format(
            chi2_cat, '' if chi2_refit is None else '; refitted 5p: chi2 = {0:.1f}'.format(chi2_refit)), fontsize=10)
        lim = 1.1 * np.nanmax(np.abs(rb) + eb)
    else:
        ax.set_title('Gaia catalogue 5p: not available (run step 1)', fontsize=10)
        lim = None
    ax.set_ylabel('Residual [mas]')
    for ax, blend in zip(axs[1:], blends):
        ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
        titles = []
        for run in runs.values():
            astro = run['models']['MCMC'][1]
            if run['blend_flux'] != blend or astro is None:
                continue
            st = _style(blend, run['method'], methods)
            tb, (rb,), eb = cf._bin_transits(astro['time_JD'].values - 2450000, astro['centroid_pos_error_al'].values,
                                             astro['centroid_pos_al'] - astro['model_al'])
            chi2 = float(np.sum(astro['residual_sigma'] ** 2))
            ax.errorbar(tb, rb, yerr=eb, fmt=st['marker'], ms=3.5, lw=0.6, color=st['color'], alpha=0.85,
                        label='{0}: chi2 = {1:.1f}'.format(method_label(run['method']), chi2))
        ax.set_title('{0}: data - microlensing model'.format(BLEND_LABELS[blend]), fontsize=10)
        ax.set_ylabel('Residual [mas]')
        ax.legend(fontsize=7, loc='upper right')
    if lim is not None and np.isfinite(lim):
        for ax in axs:
            ax.set_ylim(-lim, lim)
    axs[-1].set_xlabel('JD - 2450000')
    fig.suptitle('Along-scan residuals per transit: Gaia 5p solution vs microlensing models')
    fig.tight_layout()
    return(fig)


def plot_chi2_overview(table, catalogue_info=None):
    '''Bars: photometric and astrometric chi2 of every run, with the Gaia catalogue (and refitted) 5p chi2.'''
    labels = list(table.columns)
    if not labels:
        return(None)
    fig, axs = plt.subplots(1, 3, figsize=(16, 0.5 * len(labels) + 2.5), sharey=True)
    y = np.arange(len(labels))
    colors = []
    for label in labels:
        blend = 'fblend' if table.loc['blend', label] == BLEND_LABELS['fblend'] else 'noblend'
        colors.append('#eb6834' if blend == 'fblend' else '#2a78d6')
    for ax, row, title in [(axs[0], '-2 Delta lnL to best run', '-2 Delta lnL to the best run'),
                           (axs[1], 'chi2 photometry', 'Photometric chi2'), (axs[2], 'chi2 astrometry', 'Astrometric chi2')]:
        values = pd.to_numeric(table.loc[row], errors='coerce').values.astype(float)
        ax.barh(y, values, color=colors)
        for yi, v in zip(y, values):
            if np.isfinite(v):
                ax.text(v, yi, ' {0:.1f}'.format(v), va='center', fontsize=8)
        finite = values[np.isfinite(values)]
        vmax = np.max(finite) if len(finite) else 1.0
        vmin = np.min(finite[finite > 0]) if np.any(finite > 0) else 1.0
        if row == '-2 Delta lnL to best run':
            # one failed run can be orders of magnitude worse: symmetric log scale (linear below 1)
            ax.set_xscale('symlog', linthresh=1.0)
            ax.set_xlim(0, max(vmax, 10) * 8)
        elif vmax / vmin > 20:
            ax.set_xscale('log')
            ax.set_xlim(vmin / 2, vmax * 8)
        else:
            ax.set_xlim(0, vmax * 1.18)
        ax.set_title(title + (' (log scale)' if ax.get_xscale() != 'linear' else ''), fontsize=10)
    cat = pd.to_numeric(table.loc['chi2 astrometry catalogue 5p'], errors='coerce').values
    if np.any(np.isfinite(cat)):
        axs[2].axvline(np.nanmax(cat), color=COLOR_CATALOGUE, ls='--', lw=1.2, label='Gaia catalogue 5p')
    if catalogue_info:
        axs[2].axvline(catalogue_info['chi2_refit'], color='#000000', ls=':', lw=1.2, label='5p refitted (no microlensing)')
    limits = [v for v in [np.nanmax(cat) if np.any(np.isfinite(cat)) else np.nan,
                          catalogue_info['chi2_refit'] if catalogue_info else np.nan] if np.isfinite(v)]
    if limits and axs[2].get_xscale() == 'linear':
        axs[2].set_xlim(0, max(axs[2].get_xlim()[1], 1.18 * max(limits)))
    axs[2].legend(fontsize=8, loc='lower right')
    axs[0].set_yticks(y)
    axs[0].set_yticklabels(labels, fontsize=8)
    axs[0].invert_yaxis()
    fig.tight_layout()
    return(fig)


def plot_posteriors(runs, samples, names=('t0', 'u0', 'tE', 'piEN', 'piEE', 'thetaE', 'rG', 'parallax', 'pmra', 'pmdec',
                                          'mL', 'distance_lens', 'distance_source')):
    methods = _methods_in(runs)
    names = [n for n in names if any(df is not None and n in df for df in samples.values())]
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for ax, name in zip(axs.ravel(), names):
        for key, df in samples.items():
            if df is None or name not in df:
                continue
            run = runs[key]
            st = _style(run['blend_flux'], run['method'], methods)
            lo, hi = np.percentile(df[name], [0.5, 99.5])
            counts, edges = np.histogram(df[name], bins=60, range=(lo, hi) if hi > lo else None)
            if counts.max() > 0:
                ax.stairs(counts / counts.max(), edges, color=st['color'], ls=st['ls'], lw=1.3, label=run['label'])
        ax.set_ylim(0, 1.08)
        ax.set_xlabel(name)
        ax.set_yticks([])
    for ax in axs.ravel()[len(names):]:
        ax.axis('off')
    handles, labels = axs.ravel()[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower right', fontsize=8)
    fig.suptitle('MCMC posteriors of all runs (each scaled to its peak)')
    fig.tight_layout()
    return(fig)


def plot_log_prob(runs):
    """Distance of the ensemble-maximum log-prob from the best value of all runs, per step (log scale, so that
    runs stuck far below are visible too)."""
    methods = _methods_in(runs)
    best = max((np.max(r['log_prob']) for r in runs.values() if r['log_prob'] is not None), default=np.nan)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for run in runs.values():
        if run['log_prob'] is None:
            continue
        st = _style(run['blend_flux'], run['method'], methods)
        ax.plot(best - np.max(run['log_prob'], axis=1) + 1.0, color=st['color'], ls=st['ls'], lw=1.2, label=run['label'])
        if run['MCMC'] and run['MCMC'].get('burnin'):
            ax.axvline(run['MCMC']['burnin'], color=st['color'], lw=0.6, alpha=0.5)
    ax.set_yscale('log')
    ax.set_xlabel('MCMC step')
    ax.set_ylabel('best log-prob - ensemble max + 1')
    ax.legend(fontsize=8, loc='upper right')
    ax.set_title('MCMC log-probability relative to the best run (vertical lines: burn-in)')
    fig.tight_layout()
    return(fig)


# ------------------------------------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------------------------------------
def summary_lines(runs, table, solutions, conv, catalogue_info=None, lens_check=None):
    lines = []
    if not len(table.columns):
        return(['No MCMC results.'])
    lp = {label: float(table.loc['max log-prob', label]) for label in table.columns}
    key_of = {run['label']: key for key, run in runs.items()}

    # per blend model: which runs reached the best solution
    best_of_blend = {}
    for blend in BLENDS:
        sol = solutions[solutions['blend'] == BLEND_LABELS[blend]] if len(solutions) else solutions
        if not len(sol):
            continue
        ref = sol['reference (best run)'].iloc[0]
        best_of_blend[blend] = ref
        same = sol[sol['same solution as reference']]
        other = sol[~sol['same solution as reference']]
        text = '{0}: best solution (max log-prob = {1:.1f}, u0 {2}) reached by {3}'.format(
            BLEND_LABELS[blend], lp[ref], sol.loc[sol['run'] == ref, 'u0 sign'].iloc[0],
            ', '.join(method_label(runs[key_of[r]]['method']) for r in same['run']))
        if len(other):
            text += '; different solution for ' + ', '.join(
                '{0} (u0 {1}, -2 Delta lnL = {2:.1f}, largest pull {3:.1f} sigma in {4})'.format(
                    method_label(runs[key_of[r['run']]]['method']), r['u0 sign'], r['-2 Delta lnL to reference'],
                    r['largest pull [sigma]'], r['parameter']) for _, r in other.iterrows())
        lines.append(text + '.')
        # agreement of the methods that reached the same solution
        if len(same) > 1:
            pulls = same['largest pull [sigma]'].abs().max()
            lines.append('  {0}: the runs at the best solution agree within {1:.1f} sigma (largest parameter pull).'.format(BLEND_LABELS[blend], pulls))

    # convergence
    for label in table.columns:
        c = conv[key_of[label]]
        state = 'converged' if c.get('converged') else 'NOT converged'
        lines.append('{0}: {1} (n_steps / tau_max = {2:.1f}, split-half drift = {3:.2f} sigma, {4} walkers removed).'.format(
            label, state, c.get('n_steps / tau_max', np.nan), c.get('max split-half drift [sigma]', np.nan), c.get('n_walkers_removed', 0)))

    # time
    times = []
    for label in table.columns:
        t_start, t_mcmc = table.loc['start fit [s]', label], table.loc['MCMC [s]', label]
        if np.isfinite(pd.to_numeric(t_start, errors='coerce')):
            times.append('{0}: start {1:.0f} s + MCMC {2:.0f} s'.format(label, float(t_start), float(t_mcmc)))
    if times:
        lines.append('Time: ' + '; '.join(times) + '.')

    # model comparison between the best run of each blend model
    if 'noblend' in best_of_blend and 'fblend' in best_of_blend:
        nb, fb = best_of_blend['noblend'], best_of_blend['fblend']
        bic_nb, bic_fb = float(table.loc['BIC', nb]), float(table.loc['BIC', fb])
        m2_nb, m2_fb = float(table.loc['-2lnL', nb]), float(table.loc['-2lnL', fb])
        preferred = BLEND_LABELS['noblend'] if bic_nb < bic_fb else BLEND_LABELS['fblend']
        d_bic = abs(bic_nb - bic_fb)
        text = 'Preferred model (best runs, BIC): {0} (Delta BIC = {1:.1f}, {2}; -2lnL = {3:.1f} no blend vs {4:.1f} blend).'.format(
            preferred, d_bic, cf.bic_strength(d_bic), m2_nb, m2_fb)
        if m2_fb > m2_nb + 1.0:
            text += (' NOT RELIABLE: the best blend run has a lower likelihood than the best no-blend run, although the no-blend '
                     'model is the blend model with rG = 0 - no blend run reached the optimum.')
        lines.append(text)

    # astrometry vs the Gaia catalogue 5p solution
    for blend, ref in best_of_blend.items():
        chi2 = pd.to_numeric(table.loc['chi2 astrometry', ref], errors='coerce')
        chi2_cat = pd.to_numeric(table.loc['chi2 astrometry catalogue 5p', ref], errors='coerce')
        text = 'Astrometry, {0} (best run): chi2 = {1:.1f} vs Gaia catalogue 5p {2:.1f} (Delta chi2 = {3:.1f}, chi2/N {4:.2f} vs {5:.2f})'.format(
            BLEND_LABELS[blend], chi2, chi2_cat, chi2_cat - chi2, chi2 / runs[key_of[ref]]['event'].get('n_astrometry', np.nan),
            chi2_cat / runs[key_of[ref]]['event'].get('n_astrometry', np.nan))
        if catalogue_info:
            text += '; refitted 5p {0:.1f} (Delta chi2 = {1:.1f})'.format(catalogue_info['chi2_refit'], catalogue_info['chi2_refit'] - chi2)
        lines.append(text + '.')

    # photometry: same data in all runs?
    n_phot = {json.dumps(run['event'].get('n_photometry'), sort_keys=True) for run in runs.values()}
    if len(n_phot) > 1:
        lines.insert(0, 'WARNING: the runs use different photometric data: the likelihoods are not comparable.')
    trefs = {run['event'].get('trefpllx') for run in runs.values()}
    if len(trefs) > 1:
        lines.insert(0, 'WARNING: different parallax reference times {0}: geocentric parameters are not directly comparable.'.format(sorted(trefs)))
    for key, run in runs.items():
        at_bound = cf.parameters_at_bounds(run, 'MCMC')
        if at_bound:
            lines.append('WARNING {0}: best solution at the parameter bounds: {1}.'.format(run['label'], ', '.join(at_bound)))
    if lens_check and 'required_minus_MS' in lens_check:
        m = lens_check['required_minus_MS'][0]
        lines.append('Blend model (best run) lens light: G_lens = {0:.2f}, needs M_G = {1:.2f}; main-sequence star of the lens mass: '
                     'M_G = {2:.2f} (difference {3:+.2f} mag) -> {4}.'.format(
                         lens_check['G_lens'][0], lens_check['M_G_required'][0], lens_check['M_G_main_sequence'][0], m,
                         'consistent with a main-sequence lens' if lens_check['plausible_main_sequence']
                         else 'NOT consistent with a single main-sequence lens'))
    return(lines)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return(int(value))
    if isinstance(value, (np.floating,)):
        return(float(value))
    if isinstance(value, (np.bool_,)):
        return(bool(value))
    if isinstance(value, np.ndarray):
        return(value.tolist())
    return(str(value))


def compare_event_methods(event_name=None, path_data=None, path_outputs='outputs', source_id=None, run_dirs=None,
                          blends=BLENDS, methods=METHODS, catalogue=None, apply_zeropoint=True,
                          max_pull=3.0, max_dchi2=10.0, save=True, show=True, formats=('png', 'pdf')):
    '''
    Compare all runs (blend models x methods) of one event and write
    <path_outputs>/<source_id>/comparison_methods_<timestamp>/ (tables, figures, summary).
    run_dirs: optional {label: run_dir}; default: latest complete run of every blend model and method.
    catalogue: output of catalogue_astrometry(); default: loaded from <path_outputs>/<source_id>/catalogue_5p/.
    '''
    if source_id is None:
        source_id = cf.find_source_id(event_name, path_data)
    if run_dirs is None:
        run_dirs = find_runs(path_outputs, source_id, blends, methods)
    if not run_dirs:
        raise FileNotFoundError('No complete runs for {0} in {1}'.format(source_id, os.path.join(path_outputs, str(source_id))))
    runs = load_runs(run_dirs)
    if catalogue is None:
        catalogue = load_catalogue_astrometry(path_outputs, source_id)
    catalogue_info = catalogue['info'] if catalogue else None

    gaia_source = cf.load_gaia_source(event_name, path_data, source_id) if (event_name and path_data) else {}
    zeropoint = None
    if gaia_source and np.isfinite(gaia_source.get('tentative_parallax_bias', np.nan)):
        zeropoint = float(gaia_source['tentative_parallax_bias'])

    samples, infos, conv = {}, {}, {}
    for key, run in runs.items():
        samples[key], infos[key] = cf.posterior_samples(run, apply_zeropoint=apply_zeropoint, zeropoint=zeropoint)
        conv[key] = cf.convergence(run, infos[key]) if run['chain'] is not None else {}

    table = methods_table(runs, samples, infos, catalogue_info)
    solutions = solution_table(runs, samples, max_pull=max_pull, max_dchi2=max_dchi2)
    photometry = {run['label']: photometry_statistics(run) for run in runs.values()}

    lens_check = None
    fb = [k for k, r in runs.items() if r['blend_flux'] == 'fblend' and r['MCMC']]
    if fb:
        best_fb = max(fb, key=lambda k: runs[k]['MCMC']['best_mcmc_log_prob'])
        lens_check = cf.lens_light_check(runs[best_fb], samples[best_fb], gaia_source)
    lines = summary_lines(runs, table, solutions, conv, catalogue_info, lens_check)

    # peak window for the zoomed plots: t0 and tE of the best run
    best_key = max((k for k in runs if runs[k]['MCMC']), key=lambda k: runs[k]['MCMC']['best_mcmc_log_prob'])
    best_phys = runs[best_key]['MCMC']['best_mcmc_parameters_phys']
    zoom = (best_phys['t0'] - 4 * best_phys['tE'], best_phys['t0'] + 4 * best_phys['tE']) if 't0' in best_phys and 'tE' in best_phys else None

    figures = {'catalogue_astrometry': plot_catalogue_astrometry(catalogue) if catalogue else None,
               'chi2_overview': plot_chi2_overview(table, catalogue_info),
               'astrometric_residuals': plot_astrometric_residuals(runs, catalogue),
               'photometric_residuals': plot_photometric_residuals(runs),
               'photometric_residuals_zoom': plot_photometric_residuals(runs, zoom) if zoom else None,
               'lightcurves_zoom': plot_lightcurves(runs, zoom) if zoom else plot_lightcurves(runs),
               'posteriors': plot_posteriors(runs, samples),
               'log_prob': plot_log_prob(runs)}

    event_label = event_name or str(source_id)
    result = {'event_name': event_name, 'source_id': source_id, 'runs': runs, 'run_dirs': run_dirs, 'catalogue': catalogue,
              'table': table, 'solutions': solutions, 'photometry': photometry, 'convergence': conv,
              'lens_light_check': lens_check, 'summary': lines, 'samples': samples, 'figures': figures, 'output_dir': None}

    if save:
        out = os.path.join(path_outputs, str(source_id), '{0}_{1}'.format(COMPARISON_PREFIX, datetime.now().strftime('%Y%m%d-%H%M%S')))
        os.makedirs(out, exist_ok=True)
        table.to_csv(os.path.join(out, 'comparison_runs.csv'))
        solutions.to_csv(os.path.join(out, 'comparison_solutions.csv'), index=False)
        pd.concat(photometry, names=['run', 'band']).to_csv(os.path.join(out, 'comparison_photometry.csv'))
        for name, fig in figures.items():
            if fig is None:
                continue
            for fmt in formats:
                fig.savefig(os.path.join(out, '{0}.{1}'.format(name, fmt)), dpi=150, bbox_inches='tight')
        with open(os.path.join(out, 'comparison_summary.json'), 'w') as file:
            json.dump({'event_name': event_name, 'source_id': source_id, 'run_dirs': run_dirs, 'summary': lines,
                       'catalogue': catalogue_info, 'convergence': {runs[k]['label']: v for k, v in conv.items()},
                       'lens_light_check': lens_check}, file, indent=2, default=_json_default)
        with open(os.path.join(out, 'comparison_summary.md'), 'w') as file:
            file.write('# {0} (Gaia DR4 {1}): fitting methods and blend models\n\n'.format(event_label, source_id))
            file.write('\n'.join('- ' + line if not line.startswith('  ') else '  - ' + line.strip() for line in lines) + '\n\n')
            file.write('## Runs\n\n' + cf._table_text(table) + '\n\n')
            file.write('## Solutions\n\n' + cf._table_text(solutions.set_index('run')) + '\n\n')
            for label, df in photometry.items():
                file.write('## Photometry: {0}\n\n'.format(label) + cf._table_text(df) + '\n\n')
        result['output_dir'] = out
        print('Comparison saved in {0}'.format(out))
    if show:
        plt.show()
    else:
        for fig in figures.values():
            if fig is not None:
                plt.close(fig)
    return(result)
