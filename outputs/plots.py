import os
from functools import wraps

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import corner

from mmwDR4ulens.fits import initial_LM_fit
from mmwDR4ulens.toolbox.brightness_transformation import flux_to_magnitude

TIME_OFFSET = 2450000
TIME_LABEL = 'JD - {0}'.format(TIME_OFFSET)

COLOR_DATA = '#2a78d6'
COLOR_MODEL = '#eb6834'
COLOR_EXTRA = '#1baf7a'
COLOR_NEUTRAL = '#52514e'
COLOR_LIGHT = '#b9b8b1'

BAND_COLORS = {'gaiaG_G': '#008300',
               'gaiaBP_BP': '#2a78d6',
               'gaiaRP_RP': '#e34948',
               'ztfZG_gprime': '#1baf7a',
               'ztfZR_rprime': '#eb6834',
               'wiseW1_W1': '#4a3aa7',
               'hubbleH_H': '#e87ba4',
               }
BAND_MARKERS = {'gaiaG_G': 'o',
                'gaiaBP_BP': 's',
                'gaiaRP_RP': 'D',
                'ztfZG_gprime': '^',
                'ztfZR_rprime': 'v',
                'wiseW1_W1': 'P',
                'hubbleH_H': 'X',
                }

PLOT_STYLE = {'figure.facecolor': 'white',
              'axes.facecolor': 'white',
              'savefig.facecolor': 'white',
              'font.size': 11,
              'axes.labelsize': 12,
              'axes.titlesize': 12,
              'figure.titlesize': 13,
              'legend.fontsize': 10,
              'legend.frameon': False,
              'axes.grid': True,
              'axes.axisbelow': True,
              'grid.color': '#e6e5e0',
              'grid.linewidth': 0.6,
              'axes.edgecolor': COLOR_NEUTRAL,
              'axes.linewidth': 0.8,
              'axes.labelcolor': '#0b0b0b',
              'text.color': '#0b0b0b',
              'xtick.color': COLOR_NEUTRAL,
              'ytick.color': COLOR_NEUTRAL,
              'xtick.direction': 'in',
              'ytick.direction': 'in',
              'xtick.top': True,
              'ytick.right': True,
              'lines.linewidth': 1.6,
              'lines.markersize': 4,
              'errorbar.capsize': 0,
              }


def styled(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        with plt.rc_context(PLOT_STYLE):
            return function(*args, **kwargs)
    return wrapper


def save_figure(fig, fit, name):
    user = fit.user
    if user.save_outputs:
        for plot_format in user.plot_formats:
            fig.savefig(os.path.join(fit.output_dir, 'plots', '{0}.{1}'.format(name, plot_format)), dpi=200, bbox_inches='tight')
    if user.show_plots:
        plt.show()
    plt.close(fig)


def band_color(ky):
    return(BAND_COLORS.get(ky, COLOR_NEUTRAL))


def band_zero_point(event, ky):
    photo = event.epoch_photo_unformatted
    if '{0}_mag'.format(ky) in photo:
        mag = np.asarray(photo['{0}_mag'.format(ky)], dtype=float)
        flux = np.asarray(photo['{0}_flux'.format(ky)], dtype=float)
        valid = np.isfinite(mag) & np.isfinite(flux) & (flux > 0)
        if valid.any():
            return(float(np.median(mag[valid] + 2.5 * np.log10(flux[valid]))))
    return(27.4)


def event_window(fit, model=None, n_tE=4):
    event = fit.event
    tE = event.fit_LM_results['tE'] if model is None else model['fitparams_photo'][2]
    return(event.trefpllx - n_tE * tE - TIME_OFFSET, event.trefpllx + n_tE * tE - TIME_OFFSET)


@styled
def plot_astrometry_selection(fit):
    event = fit.event
    loaded_all_epoch_astro = event.loaded_all_epoch_astro
    loaded_agis_epoch_astro = event.loaded_agis_epoch_astro

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax in axs:
        ax.scatter(loaded_all_epoch_astro['t_decimalyear_tcb'], loaded_all_epoch_astro['centroid_pos_al'], s=14, color=COLOR_LIGHT, label='All')
        ax.scatter(loaded_agis_epoch_astro['t_decimalyear_tcb'], loaded_agis_epoch_astro['centroid_pos_al'], s=14, marker='x', linewidths=0.8, color=COLOR_DATA, label='AGIS-used')
        ax.set_xlabel('Time [yr, TCB]')
    axs[0].legend()
    axs[0].set_ylabel('Centroid position AL [mas]')
    axs[0].set_title('Full')
    nstd=3
    ylims = [np.ma.median(loaded_agis_epoch_astro['centroid_pos_al']) - (nstd*np.ma.std(loaded_agis_epoch_astro['centroid_pos_al'])), np.ma.median(loaded_agis_epoch_astro['centroid_pos_al']) + (nstd*np.ma.std(loaded_agis_epoch_astro['centroid_pos_al']))]
    axs[1].set_ylim(ylims)
    axs[1].set_title('Zoomed')
    fig.suptitle('DR4 {0} - epoch astrometry selection'.format(event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'predata_astrometry_selection')


@styled
def plot_astrometry_binning(fit):
    event = fit.event
    loaded_agis_epoch_astro = event.loaded_agis_epoch_astro
    binned_agis_epoch_astro = event.binned_agis_epoch_astro

    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax in axs:
        ax.scatter(loaded_agis_epoch_astro['t_decimalyear_tcb'], loaded_agis_epoch_astro['centroid_pos_al'], s=14, color=COLOR_LIGHT, label='AGIS {0}'.format(np.shape(loaded_agis_epoch_astro['centroid_pos_al'])))
        ax.errorbar(binned_agis_epoch_astro['t_decimalyear_tcb'], binned_agis_epoch_astro['centroid_pos_al'], yerr=binned_agis_epoch_astro['centroid_pos_error_al'], fmt='o', ms=3, color=COLOR_MODEL, label='Binned {0}'.format(np.shape(binned_agis_epoch_astro['centroid_pos_al'])))
        ax.set_xlabel('Time [yr, TCB]')
    axs[0].legend(loc='upper center')
    axs[0].set_ylabel('Centroid position AL [mas]')
    axs[0].set_title('Full')
    nstd=3
    ylims = [np.ma.median(loaded_agis_epoch_astro['centroid_pos_al']) - (nstd*np.ma.std(loaded_agis_epoch_astro['centroid_pos_al'])), np.ma.median(loaded_agis_epoch_astro['centroid_pos_al']) + (nstd*np.ma.std(loaded_agis_epoch_astro['centroid_pos_al']))]
    axs[1].set_ylim(ylims)
    axs[1].set_title('Zoomed')
    fig.suptitle('DR4 {0} - binning by transit'.format(event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'predata_astrometry_binning')


@styled
def plot_scan_angles(fit):
    event = fit.event
    epoch_astro = event.epoch_astro

    # Times and Scan Angles
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={'width_ratios': [1.5, 1]})
    ax = axs[0]
    ax.scatter(np.asarray(epoch_astro['t_astro_JD']) - TIME_OFFSET, np.rad2deg(epoch_astro['phi_rad']), s=12, color=COLOR_DATA)
    ax.axvline(event.trefpllx - TIME_OFFSET, color=COLOR_MODEL, lw=1, ls='--', label='Parallax reference time')
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel('Scan Angle phi [deg]')
    ax.legend()
    ax = axs[1]
    ax.hist(np.rad2deg(np.ma.asarray(epoch_astro['phi_rad']).compressed()), bins=36, range=(-180, 180), color=COLOR_DATA)
    ax.set_xlabel('Scan Angle phi [deg]')
    ax.set_ylabel('Number of observations')
    fig.suptitle('DR4 {0} - scan angles'.format(event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'predata_scan_angles')


@styled
def plot_raw_data(fit, scale='mag'):
    event = fit.event
    epoch_astro = event.epoch_astro
    epoch_photo = event.epoch_photo
    band_LM = event.band_LM

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    ax = axs[0]
    ax.errorbar(epoch_photo[band_LM][0] - TIME_OFFSET, epoch_photo[band_LM][1], yerr=epoch_photo[band_LM][2], fmt='o', ms=3, lw=0.8, color=band_color(band_LM))
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel('Flux [{0}]'.format(band_LM))
    ax.set_title('Photometry ({0})'.format(band_LM))
    ax = axs[1]
    ax.errorbar(np.asarray(epoch_astro['t_astro_JD']) - TIME_OFFSET, epoch_astro['centroid_pos_al'], yerr=epoch_astro['centroid_pos_error_al'], fmt='o', ms=3, lw=0.8, color=COLOR_DATA)
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel('Centroid position AL [mas]')
    ax.set_title('Astrometry')
    ax = axs[2]
    for ky in epoch_photo.keys():
        if scale == 'mag':
            ax.scatter(epoch_photo[ky][0] - TIME_OFFSET, flux_to_magnitude(epoch_photo[ky][1], band_zero_point(event, ky)), color=band_color(ky), marker=BAND_MARKERS.get(ky, 'o'), s=10, label=ky)
        else:
            ax.scatter(epoch_photo[ky][0] - TIME_OFFSET, epoch_photo[ky][1], color=band_color(ky), marker=BAND_MARKERS.get(ky, 'o'), s=10, label=ky)
    ax.set_xlabel(TIME_LABEL)
    if scale == 'mag':
        ax.set_ylabel('Magnitude')
        ax.invert_yaxis()
    else:
        ax.set_ylabel('Flux')
    ax.set_title('All selected bands')
    ax.legend()
    fig.suptitle('Raw DR4 Data - DR4 {0}'.format(event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'predata_raw_data')


@styled
def plot_LM_fit(fit):
    event = fit.event
    band_LM = event.band_LM
    time, flux, err_flux = event.epoch_photo[band_LM]
    fit_LM = event.fit_LM_results

    time_model = np.linspace(np.min(time), np.max(time), 2000)
    model = fit_LM['f_source'] * initial_LM_fit.pspl_magnification(time_model, fit_LM['t0'], fit_LM['u0'], fit_LM['tE']) + fit_LM['f_blend']

    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    for ax in axs:
        ax.errorbar(time - TIME_OFFSET, flux, yerr=err_flux, fmt='o', ms=3, lw=0.8, color=band_color(band_LM), label='Data ({0})'.format(band_LM))
        ax.plot(time_model - TIME_OFFSET, model, color=COLOR_MODEL, label='Static PSPL (LM)')
        ax.axvline(event.trefpllx - TIME_OFFSET, color=COLOR_NEUTRAL, lw=1, ls='--', label='Parallax reference time')
        ax.set_xlabel(TIME_LABEL)
    axs[0].set_ylabel('Flux [{0}]'.format(band_LM))
    axs[0].legend()
    axs[0].set_title('Full')
    axs[1].set_xlim(event_window(fit))
    axs[1].set_title('Zoomed')
    fig.suptitle('DR4 {0} - LM fit: t0 = {1:.2f}, u0 = {2:.3f}, tE = {3:.1f} d'.format(event.source_id, fit_LM['t0'], fit_LM['u0'], fit_LM['tE']))
    fig.tight_layout()
    save_figure(fig, fit, 'predata_LM_fit')


@styled
def plot_lightcurves(fit, model, dense_model=None, label='DE', zoom=False):
    event = fit.event
    bands = list(model['photometry'].keys())

    fig = plt.figure(figsize=(10, 4.6 * len(bands)), constrained_layout=True)
    grid = fig.add_gridspec(len(bands), 1)
    for iband, ky in enumerate(bands):
        band_model = model['photometry'][ky]
        times = band_model['times'] - TIME_OFFSET
        order = np.argsort(times)

        grid_band = grid[iband].subgridspec(2, 1, height_ratios=[3, 1.2], hspace=0.05)
        ax = fig.add_subplot(grid_band[0])
        ax_res = fig.add_subplot(grid_band[1], sharex=ax)
        ax.errorbar(times, band_model['flux'], yerr=band_model['err_flux'], fmt='o', ms=3, lw=0.8, color=band_color(ky), label='Data')
        if dense_model is not None:
            ax.plot(dense_model['photometry'][ky]['times'] - TIME_OFFSET, dense_model['photometry'][ky]['model'], color=COLOR_NEUTRAL, lw=1.4, label='Model')
        else:
            ax.plot(times[order], band_model['model'][order], color=COLOR_NEUTRAL, lw=1.4, label='Model')
        ax.set_ylabel('Flux [{0}]'.format(ky))
        ax.set_title('{0}: source flux = {1:.1f}, blend flux = {2:.1f}, chi2 = {3:.1f} ({4} points)'.format(ky, band_model['f_source'], band_model['f_blend'], np.sum(band_model['residuals'] ** 2), len(times)))
        ax.legend()
        ax.tick_params(labelbottom=False)

        ax_res.axhline(0.0, color=COLOR_NEUTRAL, lw=1)
        ax_res.scatter(times, band_model['residuals'], s=10, color=band_color(ky))
        ax_res.set_ylabel('Res. [sigma]')
        ax_res.set_xlabel(TIME_LABEL)
        if zoom:
            ax.set_xlim(event_window(fit, model))

    fig.suptitle('DR4 {0} - {1} photometric model{2}'.format(event.source_id, label, ' (photometric parameters from the input, not fitted to these data)' if fit.astrometry_only else ''))
    save_figure(fig, fit, '{0}_lightcurves{1}'.format(label, '_zoom' if zoom else ''))


@styled
def plot_astrometry_1d(fit, model, label='DE'):
    event = fit.event
    times = model['t_astro_JD'] - TIME_OFFSET

    fig, (ax, ax_res) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1.2], 'hspace': 0.05}, constrained_layout=True)
    ax.errorbar(times, model['x_astro'], yerr=model['errx_astro'], fmt='o', ms=3, lw=0.8, color=COLOR_DATA, label='Data')
    ax.scatter(times, model['x_al_model'], s=22, facecolors='none', edgecolors=COLOR_MODEL, linewidths=1.0, zorder=10, label='Model')
    ax.set_ylabel('Centroid position AL [mas]')
    ax.set_title('chi2 = {0:.1f} ({1} points)'.format(model['chi2_astrometry'], len(times)))
    ax.legend()

    ax_res.axhline(0.0, color=COLOR_NEUTRAL, lw=1)
    ax_res.scatter(times, model['residuals_astrometry'], s=10, color=COLOR_DATA)
    ax_res.set_ylabel('Res. [sigma]')
    ax_res.set_xlabel(TIME_LABEL)
    fig.suptitle('DR4 {0} - {1} astrometric model (along scan)'.format(event.source_id, label))
    save_figure(fig, fit, '{0}_astrometry_1d'.format(label))


@styled
def plot_astrometry_signal(fit, model, label='DE'):
    event = fit.event
    times = model['t_astro_JD'] - TIME_OFFSET

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax in axs:
        ax.axhline(0.0, color=COLOR_NEUTRAL, lw=1)
        ax.errorbar(times, model['x_astro'] - model['x_al_baseline'], yerr=model['errx_astro'], fmt='o', ms=3, lw=0.8, color=COLOR_DATA, label='Data - baseline 5p')
        ax.scatter(times, model['x_al_model'] - model['x_al_baseline'], s=22, facecolors='none', edgecolors=COLOR_MODEL, linewidths=1.0, zorder=10, label='Model - baseline 5p')
        ax.set_xlabel(TIME_LABEL)
    axs[0].set_ylabel('Along-scan deviation [mas]')
    axs[0].legend()
    axs[0].set_title('Full')
    axs[1].set_xlim(event_window(fit, model, n_tE=8))
    axs[1].set_title('Zoomed')
    fig.suptitle('DR4 {0} - {1} astrometric microlensing signal (unlensed light center removed)'.format(event.source_id, label))
    fig.tight_layout()
    save_figure(fig, fit, '{0}_astrometry_signal'.format(label))


def sky_tracks(model, dense_model):
    if dense_model is not None:
        return(dense_model)
    order = np.argsort(model['t_astro_JD'])
    tracks = {'t_astro_JD': model['t_astro_JD'][order]}
    for name in ['source_track', 'lens_track', 'centroid_track', 'baseline_track', 'catalogue_track']:
        tracks[name] = model[name][:, order]
    return(tracks)


@styled
def plot_sky_track(fit, model, dense_model=None, label='DE'):
    event = fit.event
    tracks = sky_tracks(model, dense_model)
    source_track, lens_track, centroid_track = tracks['source_track'], tracks['lens_track'], tracks['centroid_track']
    thetaE = model['fitparams_astro'][0]
    i_closest = np.argmin(np.hypot(source_track[0] - lens_track[0], source_track[1] - lens_track[1]))

    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    for ax in axs:
        ax.plot(source_track[0], source_track[1], color=COLOR_DATA, label='Source (unlensed)')
        ax.plot(lens_track[0], lens_track[1], color=COLOR_EXTRA, label='Lens')
        ax.plot(centroid_track[0], centroid_track[1], color=COLOR_MODEL, label='Light centroid')
        ax.scatter(model['centroid_track'][0], model['centroid_track'][1], s=10, color=COLOR_NEUTRAL, zorder=10, label='Centroid at Gaia epochs')
        ax.set_xlabel(r'$\Delta\alpha^*$ [mas]')
        ax.set_aspect('equal', adjustable='datalim')
    axs[0].set_ylabel(r'$\Delta\delta$ [mas]')
    axs[0].set_title('Full')
    axs[0].invert_xaxis()
    axs[0].legend()
    half_width = 6 * thetaE
    axs[1].set_aspect('equal', adjustable='box')
    axs[1].set_xlim(source_track[0][i_closest] + half_width, source_track[0][i_closest] - half_width)
    axs[1].set_ylim(source_track[1][i_closest] - half_width, source_track[1][i_closest] + half_width)
    axs[1].set_title('Zoomed (closest approach, +- 6 thetaE)')
    fig.suptitle('DR4 {0} - {1} sky tracks relative to the reference position'.format(event.source_id, label))
    fig.tight_layout()
    save_figure(fig, fit, '{0}_sky_track'.format(label))


@styled
def plot_centroid_shift(fit, model, dense_model=None, label='DE'):
    event = fit.event
    tracks = sky_tracks(model, dense_model)
    times = tracks['t_astro_JD']
    shift = tracks['centroid_track'] - tracks['baseline_track']
    shift_data_epochs = model['centroid_track'] - model['baseline_track']

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    ax.plot(shift[0], shift[1], color=COLOR_MODEL, label='Model')
    ax.scatter(shift_data_epochs[0], shift_data_epochs[1], s=10, color=COLOR_NEUTRAL, zorder=10, label='Gaia epochs')
    ax.set_xlabel(r'Centroid - baseline in $\alpha^*$ [mas]')
    ax.set_ylabel(r'Centroid - baseline in $\delta$ [mas]')
    ax.set_aspect('equal', adjustable='datalim')
    ax.invert_xaxis()
    ax.legend()
    ax = axs[1]
    ax.plot(times - TIME_OFFSET, shift[0], color=COLOR_DATA, label=r'$\alpha^*$')
    ax.plot(times - TIME_OFFSET, shift[1], color=COLOR_MODEL, label=r'$\delta$')
    ax.plot(times - TIME_OFFSET, np.hypot(shift[0], shift[1]), color=COLOR_NEUTRAL, ls='--', label='Total')
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel('Centroid - baseline [mas]')
    ax.legend()
    fig.suptitle('DR4 {0} - {1} centroid shift relative to the unlensed light center'.format(event.source_id, label))
    fig.tight_layout()
    save_figure(fig, fit, '{0}_centroid_shift'.format(label))


def _bin_by_transit(transit_id, err, *columns):
    """Inverse-variance mean per transit of each column (columns that are constant within a transit stay so)."""
    transit_id = np.asarray(transit_id)
    err = np.asarray(err, dtype=float)
    out = [[] for _ in columns]
    out_err = []
    for tid in np.unique(transit_id):
        m = transit_id == tid
        w = 1.0 / err[m] ** 2
        for i, col in enumerate(columns):
            out[i].append(np.sum(w * np.asarray(col, dtype=float)[m]) / np.sum(w))
        out_err.append(1.0 / np.sqrt(np.sum(w)))
    return([np.array(o) for o in out], np.array(out_err))


@styled
def plot_astrometry_catalogue_1d(fit, model, label='DE'):
    """
    Along-scan astrometry: Gaia catalogue 5p solution (no microlensing) versus the microlensing model.
    Top: AL positions minus the catalogue offset and proper motion (= parallax + microlensing signal),
         with the catalogue parallax-only signal and the microlensing model.
    Middle / bottom: residuals of the data with respect to the catalogue 5p solution and to the microlensing model.
    Points are binned per transit when the fit uses CCD-level data.
    """
    event = fit.event
    phi = np.asarray(event.epoch_astro['phi_rad'], dtype=float)
    to_al = lambda track: track[0] * np.sin(phi) + track[1] * np.cos(phi)
    cat_no_parallax = np.array(event.catalogue_5p, dtype=float)
    cat_no_parallax[2] = 0.0
    al_offset_pm = to_al(event.design_matrix @ cat_no_parallax)

    x, err = model['x_astro'], model['errx_astro']
    columns = [model['t_astro_JD'] - TIME_OFFSET,
               x - al_offset_pm,                        # data: parallax + microlensing (+ noise)
               model['x_al_catalogue'] - al_offset_pm,  # catalogue parallax signal
               model['x_al_model'] - al_offset_pm,      # microlensing model
               x - model['x_al_catalogue'], x - model['x_al_model']]
    (t, y_data, y_cat, y_ml, r_cat, r_ml), e_bin = _bin_by_transit(event.epoch_astro['transit_id'], err, *columns)
    binned = len(t) < len(x)
    chi2_cat, chi2_ml, n = model['chi2_catalogue'], model['chi2_astrometry'], len(x)

    fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, gridspec_kw={'height_ratios': [2.2, 1, 1], 'hspace': 0.06}, constrained_layout=True)
    ax = axs[0]
    ax.errorbar(t, y_data, yerr=e_bin, fmt='o', ms=3, lw=0.8, color=COLOR_DATA, label='Data{0}'.format(' (per transit)' if binned else ''))
    ax.scatter(t, y_cat, s=26, marker='s', facecolors='none', edgecolors=COLOR_NEUTRAL, linewidths=1.0, zorder=9, label='Gaia catalogue 5p (parallax signal)')
    ax.scatter(t, y_ml, s=26, facecolors='none', edgecolors=COLOR_MODEL, linewidths=1.0, zorder=10, label='{0} microlensing model'.format(label))
    ax.set_ylabel('AL - catalogue offset & p.m. [mas]')
    ax.legend(loc='best')
    ax.set_title('Along-scan signal (parallax + microlensing)')
    for ax, r, chi2, name, color in [(axs[1], r_cat, chi2_cat, 'Gaia catalogue 5p', COLOR_NEUTRAL), (axs[2], r_ml, chi2_ml, '{0} microlensing model'.format(label), COLOR_MODEL)]:
        ax.axhline(0.0, color=COLOR_NEUTRAL, lw=1)
        ax.errorbar(t, r, yerr=e_bin, fmt='o', ms=3, lw=0.8, color=color)
        ax.set_ylabel('Residual [mas]')
        ax.set_title('Data - {0}: chi2 = {1:.1f} ({2} points, chi2/N = {3:.2f})'.format(name, chi2, n, chi2 / n), fontsize=10)
    lim = 1.1 * np.nanmax(np.abs(np.concatenate([r_cat, r_ml]) ) + np.nanmax(e_bin))
    axs[1].set_ylim(-lim, lim)
    axs[2].set_ylim(-lim, lim)
    axs[2].set_xlabel(TIME_LABEL)
    fig.suptitle('DR4 {0} - astrometry: catalogue 5p vs {1} microlensing model (delta chi2 = {2:.1f})'.format(event.source_id, label, chi2_cat - chi2_ml))
    save_figure(fig, fit, '{0}_astrometry_catalogue_1d'.format(label))


@styled
def plot_astrometry_catalogue_2d(fit, model, dense_model=None, label='DE'):
    """
    Sky-plane (2D) comparison of the Gaia catalogue 5p track and the microlensing model.
    Left: tracks relative to the reference position.
    Right: everything relative to the catalogue 5p track. The data constrain only the along-scan direction:
    each transit is drawn at the model position plus its along-scan residual, with its error bar along the scan.
    """
    event = fit.event
    tracks = sky_tracks(model, dense_model)
    cat_dense = tracks['catalogue_track'] if 'catalogue_track' in tracks else model['catalogue_track']
    phi = np.asarray(event.epoch_astro['phi_rad'], dtype=float)
    x, err = model['x_astro'], model['errx_astro']
    r_ml = x - model['x_al_model']
    d_epoch = model['centroid_track'] - model['catalogue_track']
    (t, dE, dN, r, sphi, cphi), e_bin = _bin_by_transit(event.epoch_astro['transit_id'], err, model['t_astro_JD'] - TIME_OFFSET,
                                                         d_epoch[0], d_epoch[1], r_ml, np.sin(phi), np.cos(phi))
    norm = np.hypot(sphi, cphi)
    sphi, cphi = sphi / norm, cphi / norm
    pE, pN = dE + r * sphi, dN + r * cphi

    fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
    ax = axs[0]
    ax.plot(cat_dense[0], cat_dense[1], color=COLOR_NEUTRAL, lw=1.2, label='Gaia catalogue 5p')
    ax.plot(tracks['source_track'][0], tracks['source_track'][1], color=COLOR_DATA, lw=1.0, ls='--', label='Source (unlensed)')
    ax.plot(tracks['centroid_track'][0], tracks['centroid_track'][1], color=COLOR_MODEL, lw=1.2, label='{0} light centroid'.format(label))
    ax.set_xlabel(r'$\Delta\alpha^*$ [mas]')
    ax.set_ylabel(r'$\Delta\delta$ [mas]')
    ax.set_aspect('equal', adjustable='datalim')
    ax.invert_xaxis()
    ax.legend()
    ax.set_title('Sky tracks relative to the reference position')

    ax = axs[1]
    ax.plot(tracks['centroid_track'][0] - cat_dense[0], tracks['centroid_track'][1] - cat_dense[1], color=COLOR_MODEL, lw=1.4, label='Light centroid - catalogue 5p')
    for xe, xn, se, sn, e in zip(pE, pN, sphi, cphi, e_bin):
        ax.plot([xe - e * se, xe + e * se], [xn - e * sn, xn + e * sn], color=COLOR_LIGHT, lw=0.9, zorder=1)
    sc = ax.scatter(pE, pN, c=t, s=16, cmap='viridis', zorder=5, label='Data (model + AL residual)')
    ax.scatter([0], [0], marker='+', s=80, color=COLOR_NEUTRAL, zorder=6)
    fig.colorbar(sc, ax=ax, label=TIME_LABEL)
    half = 1.15 * max(np.nanmax(np.abs(pE) + e_bin), np.nanmax(np.abs(pN) + e_bin), 0.1)
    ax.set_xlim(half, -half)
    ax.set_ylim(-half, half)
    ax.set_xlabel(r'$\Delta\alpha^*$ relative to catalogue 5p [mas]')
    ax.set_ylabel(r'$\Delta\delta$ relative to catalogue 5p [mas]')
    ax.set_aspect('equal', adjustable='box')
    ax.legend(loc='best', fontsize=8)
    ax.set_title('Relative to the catalogue 5p solution (error bars along scan)')
    fig.suptitle('DR4 {0} - 2D astrometry: catalogue 5p vs {1} microlensing model'.format(event.source_id, label))
    fig.tight_layout()
    save_figure(fig, fit, '{0}_astrometry_catalogue_2d'.format(label))


@styled
def plot_residual_distributions(fit, model, label='DE'):
    event = fit.event
    datasets = {ky: band_model['residuals'] for ky, band_model in model['photometry'].items()}
    datasets['astrometry'] = model['residuals_astrometry']

    fig, axs = plt.subplots(1, len(datasets), figsize=(4.2 * len(datasets), 3.8), squeeze=False)
    x_normal = np.linspace(-6, 6, 300)
    for ax, (name, residuals) in zip(axs[0], datasets.items()):
        residuals = np.asarray(residuals, dtype=float)
        ax.hist(np.clip(residuals, -6, 6), bins=30, range=(-6, 6), density=True, color=band_color(name) if name in model['photometry'] else COLOR_DATA, label='Residuals')
        ax.plot(x_normal, np.exp(-0.5 * x_normal ** 2) / np.sqrt(2 * np.pi), color=COLOR_NEUTRAL, lw=1.4, label='Unit normal')
        ax.set_xlabel('Residuals [sigma], clipped at +-6')
        ax.set_title('{0}: std = {1:.2f}'.format(name, np.std(residuals)))
    axs[0][0].set_ylabel('Density')
    axs[0][0].legend()
    fig.suptitle('DR4 {0} - {1} normalised residuals'.format(event.source_id, label))
    fig.tight_layout()
    save_figure(fig, fit, '{0}_residual_distributions'.format(label))


@styled
def plot_DE_history(fit):
    parameter_names = fit.parameter_names
    bounds_formatted = fit.bounds_formatted
    n_params = len(parameter_names)
    n_bins = 30

    de_hist_arr = fit.DE_parameter_history_array
    fig, axs = plt.subplots(n_params, n_params, figsize=(22, 22))
    for i in range(n_params):
        for j in range(n_params):
            ax = axs[i, j]
            ax.grid(False)
            if i <= j:
                ax.axis('off')
                continue

            x = de_hist_arr[:, j]
            y = de_hist_arr[:, i]

            ax.hist2d(x, y, bins=n_bins, range=[bounds_formatted[j], bounds_formatted[i]], norm=LogNorm())
            ax.plot(fit.best_parameters[j], fit.best_parameters[i], marker='+', ms=10, mew=1.5, color=COLOR_MODEL)

            if i == n_params - 1:
                ax.set_xlabel(parameter_names[j])
            else:
                ax.set_xticklabels([])

            if j == 0:
                ax.set_ylabel(parameter_names[i])
            else:
                ax.set_yticklabels([])

    fig.suptitle('Differential Evolution - Number of evaluations per bin')
    fig.tight_layout()
    save_figure(fig, fit, 'DE_history')


@styled
def plot_DE_convergence(fit):
    nll = np.asarray(fit.DE_nll_history_array, dtype=float)
    nll = np.where(np.isfinite(nll), nll, np.nan)
    best_so_far = np.fmin.accumulate(nll)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(nll) + 1), best_so_far - fit.best_objective + 1.0, color=COLOR_DATA)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Number of evaluations')
    ax.set_ylabel('Best negative log-likelihood - final value + 1')
    ax.set_title('DR4 {0} - Differential Evolution convergence'.format(fit.event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'DE_convergence')


@styled
def plot_MCMC_chains(fit):
    chain = fit.chain
    ndim = chain.shape[2]

    fig, axes = plt.subplots(ndim, 1, figsize=(12, 2*ndim), sharex=True)
    for i in range(ndim):
        good = getattr(fit, 'good_walkers', np.ones(chain.shape[1], dtype=bool))
        axes[i].plot(chain[:, good, i], alpha=0.3, lw=0.6, color=COLOR_DATA)
        if np.any(~good):
            axes[i].plot(chain[:, ~good, i], alpha=0.6, lw=0.6, color=COLOR_LIGHT)
        if fit.start_parameters is not None:
            axes[i].axhline(fit.start_parameters[i], color=COLOR_MODEL, linestyle='--', lw=1.2)
        axes[i].axvline(fit.burnin, color=COLOR_NEUTRAL, linestyle=':', lw=1.2)
        axes[i].set_ylabel(fit.parameter_names[i])
    axes[-1].set_xlabel('MCMC step')
    fig.suptitle('DR4 {0} - MCMC chains (dashed: start = {1}, dotted: burn-in, grey: removed stuck walkers)'.format(fit.event.source_id, fit.start_label))
    fig.tight_layout()
    save_figure(fig, fit, 'MCMC_chains')


@styled
def plot_MCMC_log_prob(fit):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(fit.log_prob, alpha=0.3, lw=0.6, color=COLOR_DATA)
    ax.axvline(fit.burnin, color=COLOR_NEUTRAL, linestyle=':', lw=1.2)
    finite = fit.log_prob[np.isfinite(fit.log_prob)]
    ax.set_ylim(np.percentile(finite, 1), np.max(finite) + 0.05 * (np.max(finite) - np.percentile(finite, 1)))
    ax.set_xlabel('MCMC step')
    ax.set_ylabel('Log probability')
    ax.set_title('DR4 {0} - MCMC log probability (dotted: burn-in)'.format(fit.event.source_id))
    fig.tight_layout()
    save_figure(fig, fit, 'MCMC_log_prob')


@styled
def plot_MCMC_corner(fit, physical=False):
    with plt.rc_context({'axes.grid': False}):
        if physical:
            fig = corner.corner(
                fit.flat_samples_phys,
                labels=fit.parameter_names_phys,
                truths=fit.best_parameters_phys if fit.best_parameters is not None else fit.best_mcmc_parameters_phys,
                quantiles=[0.16, 0.50, 0.84],
                show_titles=True,
                title_fmt='.4f',
            )
        else:
            fig = corner.corner(
                fit.flat_samples,
                labels=fit.parameter_names,
                truths=fit.best_parameters if fit.best_parameters is not None else fit.best_mcmc_parameters,
                quantiles=[0.16, 0.50, 0.84],
                show_titles=True,
                title_fmt='.4f',
            )
    save_figure(fig, fit, 'MCMC_corner{0}'.format('_physical' if physical else ''))


@styled
def plot_derived_posteriors(fit):
    derived_labels = {'mL': r'Lens mass $M_L$ [$M_\odot$]',
                      'piE': r'$\pi_E$',
                      'pi_rel': r'$\pi_{rel}$ [mas]',
                      'parallax_lens': r'Lens parallax $\varpi_L$ [mas]',
                      'distance_lens': r'Lens distance $D_L$ [kpc]',
                      'parallax_source': r'Source parallax $\varpi_S$ [mas]',
                      'distance_source': r'Source distance $D_S$ [kpc]',
                      }
    samples = dict(fit.derived_samples)
    samples['thetaE'] = fit.flat_samples_phys[:, fit.astrokys[0]]
    derived_labels['thetaE'] = r'$\theta_E$ [mas]'
    names = ['mL', 'thetaE', 'piE', 'pi_rel', 'parallax_lens', 'distance_lens', 'parallax_source', 'distance_source']

    fig, axs = plt.subplots(2, 4, figsize=(18, 7.5))
    for ax, name in zip(axs.ravel(), names):
        q16, q50, q84 = np.percentile(samples[name], [16, 50, 84])
        low, high = np.percentile(samples[name], [0.5, 99.5])
        if high <= low:
            # fixed (astrometry only with fixed photometric parameters)
            ax.axvline(q50, color=COLOR_NEUTRAL, lw=1.4)
            ax.set_xlabel(derived_labels[name])
            ax.set_title('{0:.3f} (fixed)'.format(q50))
            ax.set_yticklabels([])
            continue
        ax.hist(samples[name], bins=50, range=(low, high), color=COLOR_DATA)
        ax.axvline(q50, color=COLOR_NEUTRAL, lw=1.4)
        ax.axvline(q16, color=COLOR_NEUTRAL, lw=1, ls='--')
        ax.axvline(q84, color=COLOR_NEUTRAL, lw=1, ls='--')
        ax.set_xlabel(derived_labels[name])
        ax.set_title('{0:.3f} -{1:.3f} +{2:.3f}'.format(q50, q50 - q16, q84 - q50))
        ax.set_yticklabels([])
    zp_text = 'parallax zero point {0:+.4f} mas applied'.format(fit.event.parallax_zeropoint_value(fit.user)[0]) if fit.user.apply_parallax_zeropoint else 'no parallax zero-point correction'
    fig.suptitle('DR4 {0} - MCMC derived parameters (median, 16th and 84th percentiles; {1})'.format(fit.event.source_id, zp_text))
    fig.tight_layout()
    save_figure(fig, fit, 'MCMC_derived_posteriors')


def plot_predata(fit, lmFitted=True):
    plot_astrometry_selection(fit)
    plot_astrometry_binning(fit)
    plot_scan_angles(fit)
    plot_raw_data(fit)
    if lmFitted:
        plot_LM_fit(fit)


def plot_model(fit, model, label):
    dense_model = fit.compute_dense_model(model)
    plot_lightcurves(fit, model, dense_model, label)
    plot_lightcurves(fit, model, dense_model, label, zoom=True)
    plot_astrometry_1d(fit, model, label)
    plot_astrometry_signal(fit, model, label)
    plot_sky_track(fit, model, dense_model, label)
    plot_centroid_shift(fit, model, dense_model, label)
    plot_astrometry_catalogue_1d(fit, model, label)
    plot_astrometry_catalogue_2d(fit, model, dense_model, label)
    plot_residual_distributions(fit, model, label)


def plot_DE(fit):
    plot_model(fit, fit.model_DE, 'DE')
    plot_DE_history(fit)
    plot_DE_convergence(fit)


def plot_MCMC(fit):
    plot_model(fit, fit.model_MCMC, 'MCMC')
    plot_MCMC_chains(fit)
    plot_MCMC_log_prob(fit)
    plot_MCMC_corner(fit)
    plot_MCMC_corner(fit, physical=True)
    plot_derived_posteriors(fit)
