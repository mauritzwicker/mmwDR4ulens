'''
Compare saved fits of one event: the no-blend and the blend (lens light) model, DE and MCMC.

Reads only the files written by JointFit.save() (works with outputs of the older and the current code):
    <path_outputs>/<source_id>/<run>/user_inputs.json, event_info.json, DE_fit_results.json, MCMC_fit_results.json,
    MCMC_results.csv, MCMC_chain.npy, MCMC_log_prob.npy, {DE,MCMC}_model_photometry_<band>.csv, {DE,MCMC}_model_astrometry.csv

Main entry point:  compare_event(event_name, path_data, path_outputs)
'''

import glob
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

KAPPA = 8.144
GAIA_G_ZEROPOINT = 25.6874
MODEL_LABELS = {'noblend': 'no blend', 'fblend': 'blend = lens light'}
MODEL_COLORS = {'noblend': '#2a78d6', 'fblend': '#eb6834'}
COLOR_DATA, COLOR_NEUTRAL, COLOR_LIGHT = '#52514e', '#52514e', '#b9b8b1'

# Main-sequence mass -> absolute G (approximate; Pecaut & Mamajek 2013 dwarf sequence)
MS_MASS_MG = np.array([[0.10, 14.5], [0.16, 12.6], [0.23, 11.2], [0.37, 9.9], [0.44, 9.0], [0.57, 8.0], [0.64, 7.4],
                       [0.69, 6.83], [0.82, 6.12], [0.88, 5.70], [0.98, 4.84], [1.02, 4.55], [1.10, 4.24],
                       [1.33, 3.40], [1.61, 2.51], [2.0, 1.7], [2.5, 0.9]])


# ------------------------------------------------------------------------------------------------
# Finding and loading runs
# ------------------------------------------------------------------------------------------------
def find_source_id(event_name, path_data):
    '''Gaia DR4 source_id from the data directory <path_data>/dr4_<event_name>/*_<source_id>.pkl'''
    dir_data = os.path.join(path_data, 'dr4_{0}'.format(event_name))
    files = [fn for fn in os.listdir(dir_data) if fn.endswith('.pkl')]
    if not files:
        raise FileNotFoundError('No .pkl files in {0}'.format(dir_data))
    return(int(files[0].split('_')[-1][:-4]))


def _read_json(path):
    if not os.path.exists(path):
        return(None)
    with open(path) as file:
        return(json.load(file))


def list_runs(path_outputs, source_id):
    '''All run directories of a source with their settings.'''
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(path_outputs, str(source_id), '*'))):
        if not os.path.isdir(run_dir) or os.path.basename(run_dir).startswith('comparison'):
            continue
        if not os.path.exists(os.path.join(run_dir, 'user_inputs.json')):      # e.g. catalogue_5p/
            continue
        user = _read_json(os.path.join(run_dir, 'user_inputs.json')) or {}
        rows.append({'run_dir': run_dir, 'run': os.path.basename(run_dir),
                     'blend_flux': user.get('blend_flux'),
                     'astrometry_only': user.get('photometric_parameters') is not None,
                     'mcmc_start': user.get('mcmc_start', 'DE'),
                     'has_DE': os.path.exists(os.path.join(run_dir, 'DE_fit_results.json')),
                     'has_MCMC': os.path.exists(os.path.join(run_dir, 'MCMC_fit_results.json')),
                     'modified': datetime.fromtimestamp(os.path.getmtime(run_dir))})
    return(pd.DataFrame(rows))


def select_runs(runs, joint_only=True, require_MCMC=True, mcmc_start='DE'):
    '''Latest complete run for each blend model; mcmc_start = 'DE' / 'initial' prefers runs started that way
    (falls back to any start if there is none), None takes any.'''
    selected = {}
    for blend in ('noblend', 'fblend'):
        candidates = runs[runs['blend_flux'] == blend] if len(runs) else runs
        if joint_only and len(candidates):
            candidates = candidates[~candidates['astrometry_only']]
        if require_MCMC and len(candidates):
            candidates = candidates[candidates['has_MCMC']]
        if mcmc_start is not None and len(candidates) and np.any(candidates['mcmc_start'] == mcmc_start):
            candidates = candidates[candidates['mcmc_start'] == mcmc_start]
        if len(candidates):
            selected[blend] = candidates.sort_values('modified').iloc[-1]['run_dir']
    return(selected)


def _load_models(run_dir, stage):
    photometry = {}
    for path in sorted(glob.glob(os.path.join(run_dir, '{0}_model_photometry_*.csv'.format(stage)))):
        band = os.path.basename(path)[len('{0}_model_photometry_'.format(stage)):-4]
        photometry[band] = pd.read_csv(path)
    path_astro = os.path.join(run_dir, '{0}_model_astrometry.csv'.format(stage))
    astrometry = pd.read_csv(path_astro) if os.path.exists(path_astro) else None
    return(photometry, astrometry)


def _load_dense_models(run_dir, stage):
    # smooth model light curves, only saved by the current code version
    dense = {}
    for path in sorted(glob.glob(os.path.join(run_dir, '{0}_dense_model_photometry_*.csv'.format(stage)))):
        dense[os.path.basename(path)[len('{0}_dense_model_photometry_'.format(stage)):-4]] = pd.read_csv(path)
    return(dense)


def load_run(run_dir):
    run = {'run_dir': run_dir, 'run': os.path.basename(run_dir),
           'user': _read_json(os.path.join(run_dir, 'user_inputs.json')) or {},
           'event': _read_json(os.path.join(run_dir, 'event_info.json')) or {},
           'DE': _read_json(os.path.join(run_dir, 'DE_fit_results.json')),
           'MCMC': _read_json(os.path.join(run_dir, 'MCMC_fit_results.json'))}
    run['blend_flux'] = run['user'].get('blend_flux')
    path_chain = os.path.join(run_dir, 'MCMC_chain.npy')
    run['chain'] = np.load(path_chain) if os.path.exists(path_chain) else None
    path_lp = os.path.join(run_dir, 'MCMC_log_prob.npy')
    run['log_prob'] = np.load(path_lp) if os.path.exists(path_lp) else None
    path_table = os.path.join(run_dir, 'MCMC_results.csv')
    run['MCMC_table'] = pd.read_csv(path_table) if os.path.exists(path_table) else None
    run['models'] = {stage: _load_models(run_dir, stage) for stage in ('DE', 'MCMC', 'INIT')}
    run['dense_models'] = {stage: _load_dense_models(run_dir, stage) for stage in ('DE', 'MCMC', 'INIT')}
    run['fit_parameter_names'] = run['event'].get('fit_parameter_names')
    return(run)


def load_gaia_source(event_name, path_data, source_id):
    path = os.path.join(path_data, 'dr4_{0}'.format(event_name), 'gaia_source_Catalog_Xmatch_{0}.pkl'.format(source_id))
    if not os.path.exists(path):
        return({})
    return(pd.read_pickle(path).iloc[0].to_dict())


# ------------------------------------------------------------------------------------------------
# Numbers: data size, number of parameters, information criteria
# ------------------------------------------------------------------------------------------------
def n_data(run):
    event = run['event']
    return(int(sum(event.get('n_photometry', {}).values()) + event.get('n_astrometry', 0)))


def n_free_parameters(run):
    '''Sampled parameters + linear fluxes solved at each step
    (noblend: f_source per band; fblend: f_source in G (f_blend = rG f_source) and f_source, f_blend in every other band).'''
    names = run['fit_parameter_names'] or []
    k = len(names)
    if run['user'].get('fit_flux'):
        return(k)
    bands = list(run['event'].get('n_photometry', {}).keys())
    if run['blend_flux'] == 'fblend':
        return(k + sum(1 if band == 'gaiaG_G' else 2 for band in bands))
    return(k + len(bands))


def information(nll, k, n):
    return({'-2lnL': 2 * nll, 'k': k, 'n': n, 'AIC': 2 * nll + 2 * k, 'BIC': 2 * nll + k * np.log(n)})


def bic_strength(delta_bic):
    '''Kass & Raftery (1995) scale for the evidence against the model with the higher BIC.'''
    d = abs(delta_bic)
    if d < 2:
        return('not significant')
    if d < 6:
        return('positive')
    if d < 10:
        return('strong')
    return('very strong')


# ------------------------------------------------------------------------------------------------
# Posterior samples
# ------------------------------------------------------------------------------------------------
def posterior_samples(run, apply_zeropoint=True, zeropoint=None, stuck_dlogp=25.0, max_samples=200000):
    '''Physical parameters and derived quantities from the saved chain (after burn-in, without stuck walkers).'''
    chain, log_prob, names = run['chain'], run['log_prob'], run['fit_parameter_names']
    if chain is None or names is None:
        return(None, {})
    burnin = int(run['MCMC'].get('burnin', chain.shape[0] // 2)) if run['MCMC'] else chain.shape[0] // 2
    good = np.ones(chain.shape[1], dtype=bool)
    if log_prob is not None:
        median_lp = np.median(log_prob[burnin:], axis=0)
        good = median_lp >= np.median(median_lp) - stuck_dlogp
    samples = chain[burnin:, good, :].reshape(-1, chain.shape[2])
    if len(samples) > max_samples:
        samples = samples[np.random.default_rng(0).choice(len(samples), max_samples, replace=False)]
    df = pd.DataFrame(samples, columns=names)
    for name in names:
        if name.startswith('log10_'):
            df[name[len('log10_'):]] = 10.0 ** df[name]
    if zeropoint is None:
        zeropoint = run['event'].get('parallax_zeropoint', 0.0) or 0.0
    z = zeropoint if apply_zeropoint else 0.0
    df['piE'] = np.hypot(df['piEN'], df['piEE'])
    df['mL'] = df['thetaE'] / (KAPPA * df['piE'])
    df['pi_rel'] = df['thetaE'] * df['piE']
    df['parallax_source'] = df['parallax'] - z
    df['distance_source'] = 1.0 / df['parallax_source']
    df['parallax_lens'] = df['parallax_source'] + df['pi_rel']
    df['distance_lens'] = 1.0 / df['parallax_lens']
    info = {'burnin': burnin, 'n_walkers': int(chain.shape[1]), 'n_walkers_removed': int(np.sum(~good)),
            'n_steps': int(chain.shape[0]), 'zeropoint': z}
    return(df, info)


def convergence(run, info):
    '''Chain length in autocorrelation times, split-half drift (in posterior sigma), acceptance fraction.'''
    out = {'n_steps': info.get('n_steps'), 'burnin': info.get('burnin'), 'n_walkers_removed': info.get('n_walkers_removed')}
    tau = run['MCMC'].get('autocorr_time') if run['MCMC'] else None
    if tau:
        tau_max = float(np.nanmax(list(tau.values())))
        out['tau_max'] = tau_max
        out['n_steps / tau_max'] = info['n_steps'] / tau_max if tau_max > 0 else np.nan
    chain = run['chain']
    if chain is not None:
        post = chain[info['burnin']:]
        half = len(post) // 2
        sd = post.reshape(-1, post.shape[2]).std(0)
        drift = np.abs(np.median(post[:half].reshape(-1, post.shape[2]), 0) - np.median(post[half:].reshape(-1, post.shape[2]), 0)) / np.where(sd > 0, sd, 1)
        out['max split-half drift [sigma]'] = float(np.max(drift))
        moved = np.any(np.diff(chain, axis=0) != 0, axis=2)
        out['acceptance'] = float(np.mean(moved))
    out['converged'] = bool(out.get('n_steps / tau_max', 0) >= 50 and out.get('max split-half drift [sigma]', 9) < 0.2)
    return(out)


def summarise(series):
    q16, q50, q84 = np.percentile(series, [16, 50, 84])
    return(q50, q50 - q16, q84 - q50)


# ------------------------------------------------------------------------------------------------
# Lens light: is the fblend lens flux plausible for a main-sequence lens?
# ------------------------------------------------------------------------------------------------
def lens_light_check(run, samples, gaia_source, scale_height_kpc=0.125):
    '''
    fblend: G-band lens flux = rG * f_source(G). Compare the lens absolute magnitude this needs with a main-sequence
    star of the lens mass, extinction scaled from the source A_G (GSP-Phot) with an exponential dust layer.
    Indicative only (approximate mass-luminosity relation and dust model).
    '''
    if run['blend_flux'] != 'fblend' or samples is None or 'rG' not in samples or run['MCMC'] is None:
        return(None)
    fluxes = run['MCMC']['model'].get('fluxes', {})
    if 'gaiaG_G' not in fluxes:
        return(None)
    f_source = fluxes['gaiaG_G']['f_source']
    G_source = GAIA_G_ZEROPOINT - 2.5 * np.log10(f_source)
    rG = samples['rG'].clip(lower=1e-6)
    G_lens = G_source - 2.5 * np.log10(rG)
    D_L, D_S = samples['distance_lens'], samples['distance_source']
    AG_S, b = gaia_source.get('ag', np.nan), gaia_source.get('b', np.nan)
    out = {'G_source': G_source, 'G_lens': summarise(G_lens)}
    if np.isfinite(AG_S) and np.isfinite(b):
        sinb = abs(np.sin(np.deg2rad(b)))
        layer = lambda d: 1 - np.exp(-np.clip(d, 1e-3, 50) * sinb / scale_height_kpc)
        AG_L = AG_S * layer(D_L) / layer(D_S.clip(lower=1e-3))
        MG_required = G_lens - 5 * np.log10(100 * D_L.clip(lower=1e-3)) - AG_L
        MG_ms = np.interp(np.log10(samples['mL'].clip(0.1, 2.5)), np.log10(MS_MASS_MG[:, 0]), MS_MASS_MG[:, 1])
        diff = MG_required - MG_ms
        out['lens_mass_below_0.1_Msun_fraction'] = float(np.mean(samples['mL'] < 0.1))
        out.update({'A_G_lens': summarise(AG_L), 'M_G_required': summarise(MG_required), 'M_G_main_sequence': summarise(MG_ms),
                    'required_minus_MS': summarise(diff),
                    'plausible_main_sequence': bool(abs(np.median(diff)) < 1.0 + np.std(diff))})
    return(out)


# ------------------------------------------------------------------------------------------------
# Tables
# ------------------------------------------------------------------------------------------------
PARAMETERS = ['t0', 'u0', 'tE', 'piEN', 'piEE', 'thetaE', 'rG', 'parallax', 'pmra', 'pmdec', 'drac', 'ddec']
DERIVED = ['piE', 'mL', 'pi_rel', 'parallax_source', 'distance_source', 'distance_lens']


def compare_DE(runs):
    rows = {}
    for blend, run in runs.items():
        de = run['DE']
        if de is None:
            continue
        n, k = n_data(run), n_free_parameters(run)
        row = {'run': run['run'], 'success': de.get('success'), 'nfev': de.get('nfev'),
               'chi2': de['model'].get('chi2'), 'chi2 photometry': de['model'].get('chi2_photometry'),
               'chi2 astrometry': de['model'].get('chi2_astrometry')}
        row.update(information(de['best_objective'], k, n))
        for name in PARAMETERS:
            row[name] = de['best_parameters_phys'].get(name, np.nan)
        for name in DERIVED:
            row[name] = de.get('derived_parameters', {}).get(name, np.nan)
        rows[MODEL_LABELS.get(blend, blend)] = row
    return(pd.DataFrame(rows))


def compare_MCMC(runs, samples, infos):
    rows = {}
    for blend, run in runs.items():
        mc = run['MCMC']
        if mc is None:
            continue
        n, k = n_data(run), n_free_parameters(run)
        row = {'run': run['run'], 'chi2 (best)': mc.get('chi2_mcmc'),
               'chi2 photometry': mc['model'].get('chi2_photometry'), 'chi2 astrometry': mc['model'].get('chi2_astrometry')}
        row.update(information(-mc['best_mcmc_log_prob'], k, n))
        conv = convergence(run, infos[blend])
        row.update({'n_steps / tau_max': conv.get('n_steps / tau_max'), 'split-half drift': conv.get('max split-half drift [sigma]'),
                    'acceptance': conv.get('acceptance'), 'walkers removed': conv.get('n_walkers_removed'), 'converged': conv.get('converged')})
        df = samples[blend]
        for name in PARAMETERS + DERIVED:
            if df is not None and name in df:
                m, lo, hi = summarise(df[name])
                row[name] = '{0:.4f} -{1:.4f} +{2:.4f}'.format(m, lo, hi)
            else:
                row[name] = '--'
        rows[MODEL_LABELS.get(blend, blend)] = row
    return(pd.DataFrame(rows))


def compare_DE_MCMC(run, samples):
    '''For one model: DE best fit vs MCMC median, and the pull (DE - median) / sigma.'''
    if run['DE'] is None or samples is None:
        return(None)
    rows = []
    for name in PARAMETERS:
        if name not in samples:
            continue
        de_value = run['DE']['best_parameters_phys'].get(name, np.nan)
        m, lo, hi = summarise(samples[name])
        sigma = 0.5 * (lo + hi)
        rows.append({'parameter': name, 'DE': de_value, 'MCMC median': m, 'MCMC sigma': sigma,
                     'MCMC best': run['MCMC']['best_mcmc_parameters_phys'].get(name, np.nan) if run['MCMC'] else np.nan,
                     'pull (DE - median)/sigma': (de_value - m) / sigma if sigma > 0 else np.nan})
    df = pd.DataFrame(rows).set_index('parameter')
    df.attrs['delta_nll (DE - MCMC best)'] = run['DE']['best_objective'] + run['MCMC']['best_mcmc_log_prob'] if run['MCMC'] else np.nan
    return(df)


# ------------------------------------------------------------------------------------------------
# Plots
# ------------------------------------------------------------------------------------------------
def _bin_transits(t, err, *columns, gap=0.02):
    """Inverse-variance mean per transit (CCD observations of one transit are < gap days apart)."""
    order = np.argsort(t)
    t, err = np.asarray(t, float)[order], np.asarray(err, float)[order]
    cols = [np.asarray(c, float)[order] for c in columns]
    groups = np.concatenate([[0], np.cumsum(np.diff(t) > gap)])
    w = 1.0 / err ** 2
    sw = np.bincount(groups, w)
    tb = np.bincount(groups, w * t) / sw
    out = [np.bincount(groups, w * c) / sw for c in cols]
    return(tb, out, 1.0 / np.sqrt(sw))


def plot_lightcurves(runs, stage='MCMC', zoom_tE=None):
    bands = []
    for run in runs.values():
        bands += [b for b in run['models'][stage][0] if b not in bands]
    if not bands:
        return(None)
    fig, axs = plt.subplots(2 * len(bands), 1, figsize=(11, 3.6 * len(bands)), sharex=True,
                            gridspec_kw={'height_ratios': [3, 1.2] * len(bands)})
    for i, band in enumerate(bands):
        ax, ax_res = axs[2 * i], axs[2 * i + 1]
        data_drawn = False
        for blend, run in runs.items():
            phot = run['models'][stage][0].get(band)
            if phot is None:
                continue
            t = phot['time_JD'].values - 2450000
            order = np.argsort(t)
            if not data_drawn:
                ax.errorbar(t, phot['flux'], yerr=phot['flux_error'], fmt='o', ms=2.5, lw=0.6, color=COLOR_DATA, label='Data')
                data_drawn = True
            chi2 = np.sum(phot['residual_sigma'] ** 2)
            label = '{0} (chi2 = {1:.1f})'.format(MODEL_LABELS[blend], chi2)
            dense = run.get('dense_models', {}).get(stage, {}).get(band)
            if dense is not None and len(dense) > 1:
                ax.plot(dense['time_JD'].values - 2450000, dense['model_flux'].values, color=MODEL_COLORS[blend], lw=1.3, label=label)
            else:
                # older runs: no smooth model saved -> model at the data epochs
                ax.scatter(t[order], phot['model_flux'].values[order], s=18, facecolors='none', edgecolors=MODEL_COLORS[blend],
                           zorder=5, label=label + ', at data epochs')
            ax_res.scatter(t, phot['residual_sigma'], s=8, color=MODEL_COLORS[blend], label=MODEL_LABELS[blend])
        ax.set_ylabel('Flux [{0}]'.format(band))
        ax.legend(fontsize=8)
        ax_res.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
        ax_res.set_ylabel('Res. [σ]')
        if zoom_tE is not None:
            t0, tE = zoom_tE
            t_lo, t_hi = t0 - 2450000 - 4 * tE, t0 - 2450000 + 4 * tE
            ax.set_xlim(t_lo, t_hi)
            # y ranges from the points inside the zoom window
            flux_in, res_in = [], []
            for run in runs.values():
                phot = run['models'][stage][0].get(band)
                if phot is None:
                    continue
                inside = (phot['time_JD'].values - 2450000 >= t_lo) & (phot['time_JD'].values - 2450000 <= t_hi)
                flux_in += list((phot['flux'] - phot['flux_error'])[inside]) + list((phot['flux'] + phot['flux_error'])[inside])
                res_in += list(phot['residual_sigma'][inside])
                dense = run.get('dense_models', {}).get(stage, {}).get(band)
                if dense is not None and len(dense) > 1:
                    t_dense = dense['time_JD'].values - 2450000
                    flux_in += list(dense['model_flux'].values[(t_dense >= t_lo) & (t_dense <= t_hi)])
            if flux_in:
                pad = 0.05 * (max(flux_in) - min(flux_in))
                ax.set_ylim(min(flux_in) - pad, max(flux_in) + pad)
            if res_in:
                r = 1.1 * np.max(np.abs(res_in))
                ax_res.set_ylim(-r, r)
    axs[-1].set_xlabel('JD - 2450000')
    fig.suptitle('{0} light curves: no blend vs blend'.format(stage))
    fig.tight_layout()
    return(fig)


def plot_astrometry(runs, stage='MCMC'):
    """Along-scan microlensing signal (data and model minus each model's unlensed light centroid) and residuals,
    per transit; the Gaia catalogue 5p residuals are added when they are in the saved files (current code)."""
    available = {b: r['models'][stage][1] for b, r in runs.items() if r['models'][stage][1] is not None}
    if not available:
        return(None)
    n = len(available)
    fig, axs = plt.subplots(n + 1, 1, figsize=(11, 3.3 * (n + 1)), sharex=True)
    ax_res = axs[-1]
    ax_res.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
    catalogue_drawn = False
    for i, (blend, astro) in enumerate(available.items()):
        t = astro['time_JD'].values - 2450000
        err = astro['centroid_pos_error_al'].values
        tb, (y_data, y_model, res), eb = _bin_transits(t, err, astro['centroid_pos_al'] - astro['baseline_al'],
                                                       astro['model_al'] - astro['baseline_al'],
                                                       astro['centroid_pos_al'] - astro['model_al'])
        chi2 = np.sum(astro['residual_sigma'] ** 2)
        ax = axs[i]
        ax.axhline(0, color=COLOR_NEUTRAL, lw=0.8)
        ax.errorbar(tb, y_data, yerr=eb, fmt='o', ms=3, lw=0.7, color=COLOR_DATA, label='Data - unlensed light centroid')
        ax.scatter(tb, y_model, s=24, facecolors='none', edgecolors=MODEL_COLORS[blend], zorder=5, label='Model - unlensed light centroid')
        ax.set_title('{0}: chi2 = {1:.1f} ({2} points)'.format(MODEL_LABELS[blend], chi2, len(t)), fontsize=10)
        ax.set_ylabel('AL signal [mas]')
        ax.legend(fontsize=8)
        ax_res.errorbar(tb, res, yerr=eb, fmt='o', ms=3, lw=0.7, color=MODEL_COLORS[blend], alpha=0.85,
                        label='{0} (chi2 = {1:.1f})'.format(MODEL_LABELS[blend], chi2))
        if 'catalogue_5p_al' in astro and not catalogue_drawn:
            tb_c, (res_c,), _ = _bin_transits(t, err, astro['centroid_pos_al'] - astro['catalogue_5p_al'])
            chi2_cat = np.sum(astro['residual_catalogue_sigma'] ** 2)
            ax_res.scatter(tb_c, res_c, s=16, marker='s', facecolors='none', edgecolors=COLOR_LIGHT,
                           label='Gaia catalogue 5p (chi2 = {0:.1f})'.format(chi2_cat))
            catalogue_drawn = True
    ax_res.set_ylabel('Residual [mas]')
    ax_res.set_xlabel('JD - 2450000')
    ax_res.legend(fontsize=8)
    ax_res.set_title('Along-scan residuals (per transit)', fontsize=10)
    fig.suptitle('{0} astrometry: no blend vs blend'.format(stage))
    fig.tight_layout()
    return(fig)


def plot_posteriors(samples, names=('t0', 'u0', 'tE', 'piEN', 'piEE', 'thetaE', 'rG', 'parallax', 'pmra', 'pmdec',
                                    'mL', 'distance_lens', 'distance_source')):
    names = [n for n in names if any(df is not None and n in df for df in samples.values())]
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
    for ax, name in zip(axs.ravel(), names):
        for blend, df in samples.items():
            if df is None or name not in df:
                continue
            lo, hi = np.percentile(df[name], [0.5, 99.5])
            # each histogram scaled to a peak of 1, so a narrow and a broad posterior are both visible
            counts, edges = np.histogram(df[name], bins=60, range=(lo, hi) if hi > lo else None)
            if counts.max() > 0:
                ax.stairs(counts / counts.max(), edges, color=MODEL_COLORS[blend], lw=1.4, label=MODEL_LABELS[blend])
        ax.set_ylim(0, 1.08)
        ax.set_xlabel(name)
        ax.set_yticks([])
    for ax in axs.ravel()[len(names):]:
        ax.axis('off')
    axs.ravel()[0].legend(fontsize=8)
    fig.suptitle('MCMC posteriors: no blend vs blend (each scaled to its peak)')
    fig.tight_layout()
    return(fig)


def plot_log_prob(runs):
    fig, ax = plt.subplots(figsize=(10, 4))
    best = -np.inf
    for blend, run in runs.items():
        if run['log_prob'] is None:
            continue
        lp = run['log_prob']
        ax.plot(np.max(lp, axis=1), color=MODEL_COLORS[blend], lw=1.2, label='{0}: ensemble maximum'.format(MODEL_LABELS[blend]))
        ax.plot(np.median(lp, axis=1), color=MODEL_COLORS[blend], lw=0.8, ls='--', label='{0}: ensemble median'.format(MODEL_LABELS[blend]))
        if run['DE'] is not None:
            ax.axhline(-run['DE']['best_objective'], color=MODEL_COLORS[blend], lw=0.8, ls=':', label='{0}: DE'.format(MODEL_LABELS[blend]))
        if run['MCMC']:
            ax.axvline(run['MCMC'].get('burnin', 0), color=MODEL_COLORS[blend], lw=0.6, alpha=0.5)
        best = max(best, np.max(lp))
    ax.set_ylim(best - 100, best + 10)
    ax.set_xlabel('MCMC step')
    ax.set_ylabel('log-probability')
    ax.legend(fontsize=8)
    ax.set_title('Log-probability of the chains (vertical lines: burn-in)')
    fig.tight_layout()
    return(fig)


# ------------------------------------------------------------------------------------------------
# Verdict and full comparison
# ------------------------------------------------------------------------------------------------
def parameters_at_bounds(run, stage='MCMC', tolerance=1e-3):
    '''Fit parameters of the best DE / MCMC solution within tolerance x (bound range) of a bound.'''
    bounds = run['event'].get('bounds') or {}
    result = run.get(stage)
    if not result:
        return([])
    best = result.get('best_mcmc_parameters' if stage == 'MCMC' else 'best_parameters') or {}
    at_bound = []
    for name, value in best.items():
        if name not in bounds or bounds[name] is None or len(bounds[name]) != 2:
            continue
        lo, hi = float(bounds[name][0]), float(bounds[name][1])
        if np.isfinite(value) and hi > lo and min(value - lo, hi - value) < tolerance * (hi - lo):
            at_bound.append('{0} = {1:.4g} (bounds {2:g}, {3:g})'.format(name, value, lo, hi))
    return(at_bound)


def _first_number(value):
    # table cells are numbers or 'median -err +err' strings
    try:
        return(float(value))
    except (TypeError, ValueError):
        try:
            return(float(str(value).split()[0]))
        except (ValueError, IndexError):
            return(np.nan)


def verdict(table_MCMC, table_DE, convergence_info, lens_check):
    lines = []
    preferred = None
    if table_MCMC is not None and table_MCMC.shape[1] == 2:
        labels = list(table_MCMC.columns)
        bic = {lab: float(table_MCMC.loc['BIC', lab]) for lab in labels}
        lnl = {lab: -0.5 * float(table_MCMC.loc['-2lnL', lab]) for lab in labels}
        preferred = min(bic, key=bic.get)
        other = [lab for lab in labels if lab != preferred][0]
        d_bic = bic[other] - bic[preferred]
        d_chi2 = 2 * (lnl[preferred] - lnl[other])
        lines.append('MCMC: preferred model = {0} (Delta BIC = {1:.1f}, {2}; -2 Delta lnL = {3:.1f} in its favour, with {4} vs {5} free parameters).'.format(
            preferred, d_bic, bic_strength(d_bic), d_chi2, int(table_MCMC.loc['k', preferred]), int(table_MCMC.loc['k', other])))
        if table_DE is not None and table_DE.shape[1] == 2:
            bic_de = {lab: float(table_DE.loc['BIC', lab]) for lab in table_DE.columns}
            pref_de = min(bic_de, key=bic_de.get)
            lines.append('DE: preferred model = {0} (Delta BIC = {1:.1f}); {2} the MCMC.'.format(
                pref_de, max(bic_de.values()) - min(bic_de.values()), 'agrees with' if pref_de == preferred else 'DISAGREES with'))
    elif table_MCMC is not None and table_MCMC.shape[1] == 1:
        preferred = table_MCMC.columns[0]
        lines.append('Only one model available: {0}.'.format(preferred))
    # nested models: the blend model with rG = 0 is the no-blend model (its other-band blend fluxes are free),
    # so at the optimum its likelihood cannot be lower
    for table, stage in ((table_MCMC, 'MCMC'), (table_DE, 'DE')):
        if table is not None and table.shape[1] == 2 and all(l in table.columns for l in MODEL_LABELS.values()):
            m2lnl_nb = float(table.loc['-2lnL', MODEL_LABELS['noblend']])
            m2lnl_fb = float(table.loc['-2lnL', MODEL_LABELS['fblend']])
            if m2lnl_fb > m2lnl_nb + 1.0:
                lines.append('WARNING {0}: the blend fit has a LOWER likelihood than the no-blend fit (-2 Delta lnL = {1:.1f}), although the '
                             'no-blend model is the special case rG = 0 of the blend model: the blend fit did not reach its optimum '
                             '(local solution or not converged); rerun it before comparing the models.'.format(stage, m2lnl_fb - m2lnl_nb))
    # both models describe the same light curve, so they should find the same peak (t0) and a similar tE;
    # very different values mean one of the fits is in a local minimum
    different_solution = False
    for table, stage in ((table_MCMC, 'MCMC'), (table_DE, 'DE')):
        if table is None or table.shape[1] != 2 or not all(r in table.index for r in ('t0', 'tE', 'chi2 photometry')):
            continue
        labels = list(table.columns)
        t0 = [_first_number(table.loc['t0', lab]) for lab in labels]
        tE = [_first_number(table.loc['tE', lab]) for lab in labels]
        chi2_phot = [_first_number(table.loc['chi2 photometry', lab]) for lab in labels]
        if not np.all(np.isfinite(t0 + tE)):
            continue
        if abs(t0[0] - t0[1]) > 0.5 * min(tE) or max(tE) / min(tE) > 2.0:
            worse = labels[int(np.argmax(chi2_phot))]
            lines.append('WARNING {0}: the two models found DIFFERENT solutions (t0 = {1:.1f} vs {2:.1f}, tE = {3:.1f} vs {4:.1f} d; '
                         'photometric chi2 = {5:.1f} vs {6:.1f}). The fit with the higher photometric chi2 ({7}) is probably in a local '
                         'minimum: rerun it (more DE iterations or popsize, or the initial-fit start).'.format(
                             stage, t0[0], t0[1], tE[0], tE[1], chi2_phot[0], chi2_phot[1], worse))
            different_solution = different_solution or stage == 'MCMC'
    if preferred is not None and any('LOWER likelihood' in line and line.startswith('WARNING MCMC') for line in lines):
        lines[0] = lines[0] + ' NOT RELIABLE: the blend fit is not at its optimum (see warning).'
    elif preferred is not None and different_solution:
        lines[0] = lines[0] + ' NOT RELIABLE: the two fits found different solutions (see warning).'
    for label, conv in convergence_info.items():
        if not conv.get('converged'):
            lines.append('WARNING {0}: chain not converged (n_steps / tau_max = {1:.1f}, split-half drift = {2:.2f} sigma) - treat the errors as indicative.'.format(
                label, conv.get('n_steps / tau_max', np.nan), conv.get('max split-half drift [sigma]', np.nan)))
    if lens_check and 'required_minus_MS' in lens_check:
        m, lo, hi = lens_check['required_minus_MS']
        lines.append('Blend model lens light: G_lens = {0:.2f}, needs M_G = {1:.2f}; a main-sequence star of the lens mass has M_G = {2:.2f} '
                     '(difference {3:+.2f} mag) -> {4}.'.format(lens_check['G_lens'][0], lens_check['M_G_required'][0],
                                                               lens_check['M_G_main_sequence'][0], m,
                                                               'consistent with a main-sequence lens' if lens_check['plausible_main_sequence']
                                                               else 'NOT consistent with a single main-sequence lens (lens light likely from a different blend)'))
    return(preferred, lines)


def compare_event(event_name=None, path_data=None, path_outputs='outputs', source_id=None, run_dirs=None,
                  apply_zeropoint=True, save=True, show=True, mcmc_start='DE'):
    '''
    Load the noblend and fblend fits of one event, compare DE and MCMC, and write
    <path_outputs>/<source_id>/comparison_<timestamp>/ (tables, figures, summary).
    run_dirs: optional {'noblend': dir, 'fblend': dir} to choose runs (default: latest complete joint fit of each).
    '''
    if source_id is None:
        source_id = find_source_id(event_name, path_data)
    all_runs = list_runs(path_outputs, source_id)
    if run_dirs is None:
        run_dirs = select_runs(all_runs, mcmc_start=mcmc_start)
    if not run_dirs:
        raise FileNotFoundError('No complete runs for {0} in {1}'.format(source_id, os.path.join(path_outputs, str(source_id))))
    runs = {blend: load_run(d) for blend, d in run_dirs.items()}

    # same data in both fits?
    sizes = {blend: (run['event'].get('n_photometry'), run['event'].get('n_astrometry')) for blend, run in runs.items()}
    same_data = len({json.dumps(v, sort_keys=True) for v in sizes.values()}) == 1
    trefs = {blend: run['event'].get('trefpllx') for blend, run in runs.items()}

    gaia_source = load_gaia_source(event_name, path_data, source_id) if (event_name and path_data) else {}
    zeropoint = None
    if gaia_source and np.isfinite(gaia_source.get('tentative_parallax_bias', np.nan)):
        zeropoint = float(gaia_source['tentative_parallax_bias'])

    samples, infos, conv = {}, {}, {}
    for blend, run in runs.items():
        samples[blend], infos[blend] = posterior_samples(run, apply_zeropoint=apply_zeropoint, zeropoint=zeropoint)
        conv[MODEL_LABELS[blend]] = convergence(run, infos[blend]) if run['chain'] is not None else {}

    table_DE = compare_DE(runs)
    table_MCMC = compare_MCMC(runs, samples, infos)
    de_vs_mcmc = {blend: compare_DE_MCMC(run, samples[blend]) for blend, run in runs.items()}
    lens_check = lens_light_check(runs['fblend'], samples['fblend'], gaia_source) if 'fblend' in runs else None
    preferred, lines = verdict(table_MCMC, table_DE, conv, lens_check)
    for blend, run in runs.items():
        for stage in ('DE', 'MCMC'):
            at_bound = parameters_at_bounds(run, stage)
            if at_bound:
                lines.append('WARNING {0} {1}: best solution at the parameter bounds: {2} - the fit is limited by the bounds '
                             '(widen them, or a local minimum).'.format(MODEL_LABELS[blend], stage, ', '.join(at_bound)))
    if not same_data:
        lines.insert(0, 'WARNING: the two fits use different data {0}: the likelihoods are not comparable.'.format(sizes))
    if len(set(trefs.values())) > 1:
        lines.insert(0, 'WARNING: different parallax reference times {0}: geocentric parameters are not directly comparable.'.format(trefs))
    for blend, df in de_vs_mcmc.items():
        if df is not None:
            worst = df['pull (DE - median)/sigma'].abs().max()
            dnll = df.attrs.get('delta_nll (DE - MCMC best)', np.nan)
            lines.append('{0}: DE vs MCMC: largest pull {1:.1f} sigma; -lnL(DE) - (-lnL(MCMC best)) = {2:+.2f}{3}'.format(
                MODEL_LABELS[blend], worst, dnll, ' (MCMC found a better solution than DE)' if dnll > 1 else ''))

    figures = {'lightcurves_MCMC': plot_lightcurves(runs, 'MCMC'),
               'astrometry_MCMC': plot_astrometry(runs, 'MCMC'),
               'astrometry_DE': plot_astrometry(runs, 'DE'),
               'posteriors': plot_posteriors(samples),
               'log_prob': plot_log_prob(runs)}
    best_run = runs.get('fblend' if preferred == MODEL_LABELS['fblend'] else 'noblend')
    if best_run is not None and best_run['MCMC']:
        p = best_run['MCMC']['best_mcmc_parameters_phys']
        figures['lightcurves_MCMC_zoom'] = plot_lightcurves(runs, 'MCMC', zoom_tE=(p['t0'], p['tE']))

    result = {'event_name': event_name, 'source_id': source_id, 'runs': {b: r['run_dir'] for b, r in runs.items()},
              'all_runs': all_runs, 'table_DE': table_DE, 'table_MCMC': table_MCMC, 'DE_vs_MCMC': de_vs_mcmc,
              'convergence': conv, 'lens_light_check': lens_check, 'preferred_model': preferred, 'summary': lines,
              'samples': samples, 'figures': figures}

    if save:
        out_dir = os.path.join(path_outputs, str(source_id), 'comparison_{0}'.format(datetime.now().strftime('%Y%m%d-%H%M%S')))
        os.makedirs(out_dir, exist_ok=True)
        table_DE.to_csv(os.path.join(out_dir, 'comparison_DE.csv'))
        table_MCMC.to_csv(os.path.join(out_dir, 'comparison_MCMC.csv'))
        for blend, df in de_vs_mcmc.items():
            if df is not None:
                df.to_csv(os.path.join(out_dir, 'DE_vs_MCMC_{0}.csv'.format(blend)))
        for name, fig in figures.items():
            if fig is not None:
                fig.savefig(os.path.join(out_dir, '{0}.png'.format(name)), dpi=150, bbox_inches='tight')
                fig.savefig(os.path.join(out_dir, '{0}.pdf'.format(name)), bbox_inches='tight')
        summary = {'event_name': event_name, 'source_id': source_id, 'preferred_model': preferred, 'summary': lines,
                   'runs': result['runs'], 'convergence': conv, 'lens_light_check': lens_check}
        with open(os.path.join(out_dir, 'comparison_summary.json'), 'w') as file:
            json.dump(summary, file, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
        with open(os.path.join(out_dir, 'comparison_summary.md'), 'w') as file:
            file.write('# {0} (Gaia DR4 {1}): no blend vs blend\n\n'.format(event_name, source_id))
            file.write('\n'.join('- ' + line for line in lines) + '\n\n')
            file.write('## MCMC\n\n' + _table_text(table_MCMC) + '\n\n## DE\n\n' + _table_text(table_DE) + '\n')
        result['output_dir'] = out_dir
    if not show:
        for fig in figures.values():
            if fig is not None:
                plt.close(fig)
    return(result)


def _table_text(df):
    try:
        return(df.to_markdown())
    except ImportError:          # 'tabulate' not installed
        return('```\n' + df.to_string() + '\n```')


def summary_row(result):
    '''One line per event for a summary table over many events.'''
    row = {'event_name': result['event_name'], 'source_id': result['source_id'], 'preferred_model': result['preferred_model']}
    t = result['table_MCMC']
    if t is not None and t.shape[1] == 2 and 'BIC' in t.index:
        labels = list(t.columns)
        row['delta_BIC (blend - no blend)'] = float(t.loc['BIC', MODEL_LABELS['fblend']] - t.loc['BIC', MODEL_LABELS['noblend']]) \
            if all(l in labels for l in MODEL_LABELS.values()) else np.nan
    for blend, df in result['samples'].items():
        if df is None:
            continue
        for name in ('thetaE', 'piE', 'mL', 'distance_lens'):
            m, lo, hi = summarise(df[name])
            row['{0} {1}'.format(name, blend)] = m
            row['{0} {1} err'.format(name, blend)] = 0.5 * (lo + hi)
    row['converged'] = all(c.get('converged', False) for c in result['convergence'].values())
    if result['lens_light_check'] and 'plausible_main_sequence' in result['lens_light_check']:
        row['blend lens light plausible (MS)'] = result['lens_light_check']['plausible_main_sequence']
    return(row)
