'''
Load and format additional Photometry
'''

import numpy as np
import pandas as pd
import os

from mmwDR4ulens.toolbox.brightness_transformation import magnitude_to_flux, error_magnitude_to_error_flux


def load_BHTOM_photometry(filts_to_use, path_followup, fn_data):
    photometry_info = {'gaiaG_G': ['Space', 'Gaia'], 'gaiaBP_BP': ['Space', 'Gaia'], 'gaiaRP_RP': ['Space', 'Gaia'],}
    followup_photo = {}
    followup_database = {'WISE(W1)': ['wiseW1', 'W1', 'Earth', None],
                         'WISE(W2)': ['wiseW2', 'W2', 'Earth', None],
                        'ZTF(zg)': ['ztfZG', 'gprime', 'Earth', None],
                        'ZTF(zr)': ['ztfZR', 'rprime', 'Earth', None],
                        'GSA(G)': ['gsaG', 'G', 'Earth', None],
                        'Hubble': ['hubbleH', 'H', 'Space', 'Hubble'],
                        'I(GaiaSP)': ['gaiaI', 'I', 'Earth', None],
                        'V(GaiaSP)': ['gaiaV', 'V', 'Earth', None],
                        'R(GaiaSP)': ['gaiaR', 'R', 'Earth', None],
                        'B(GaiaSP)': ['gaiaB', 'B', 'Earth', None],
                        'U(GaiaSP)': ['gaiaU', 'U', 'Earth', None],
                        'u(GaiaSP)': ['gaiau', 'uprime', 'Earth', None],
                        'g(GaiaSP)': ['gaiag', 'gprime', 'Earth', None],
                        'i(GaiaSP)': ['gaiai', 'iprime', 'Earth', None],
                        'r(GaiaSP)': ['gaiar', 'rprime', 'Earth', None],
                        'z(GaiaSP)': ['gaiaz', 'zprime', 'Earth', None],
                        }

    df_followup = pd.read_csv(os.path.join(path_followup, fn_data), sep=';')
    df_followup['JD'] = df_followup['MJD'] + 2400000.5

    for filt_sel in filts_to_use:
        if filt_sel not in followup_database.keys():
            print('No Info for this filter -> continue')
            continue
        save_nm, filt_nm, loc, spacecraft = followup_database[filt_sel]
        prefix_filt = '{0}_{1}'.format(save_nm, filt_nm)
        df_followup_this_filt = df_followup[df_followup['Filter'] == filt_sel].reset_index(drop=True)
        # Add data information to dict
        photometry_info[prefix_filt] = [loc, spacecraft]
        df_followup_this_filt = df_followup_this_filt[df_followup_this_filt['Error']> 0.0].reset_index(drop=True)
        # Add data to photometry dict
        followup_photo['{0}_obs_time'.format(prefix_filt)] = np.array(df_followup_this_filt['JD'])
        followup_photo['{0}_flux'.format(prefix_filt)] = np.array(magnitude_to_flux(df_followup_this_filt['Magnitude']))
        followup_photo['{0}_flux_error'.format(prefix_filt)] = np.array(error_magnitude_to_error_flux(df_followup_this_filt['Error'], magnitude_to_flux(df_followup_this_filt['Magnitude'])))
        followup_photo['{0}_mag'.format(prefix_filt)] = np.array(df_followup_this_filt['Magnitude'])
        followup_photo['{0}_mag_error'.format(prefix_filt)] = np.array(df_followup_this_filt['Error'])

    return(photometry_info, followup_photo)


def load_manfilt_photometry(path_followup, fn_data):
    photometry_info = {}
    followup_photo = {}

    df_followup = pd.read_csv(os.path.join(path_followup, fn_data))
    for filt_sel in df_followup['filt'].unique():
        if filt_sel == 'GSA(G)':
            continue
        # print('Adding {0}'.format(filt_sel))
        df_followup_this_filt = df_followup[df_followup['filt'] == filt_sel].reset_index(drop=True)
        prefix_filt = '{0}_{1}'.format(df_followup_this_filt['filtnm'][0], df_followup_this_filt['filtcam'][0])
        # Gaia Science Alerts photometry is taken by Gaia, everything else from the ground
        if filt_sel.startswith('GSA'):
            photometry_info[prefix_filt] = ['Space', 'Gaia']
        else:
            photometry_info[prefix_filt] = ['Earth', None]
        # Add data to photometry dict
        followup_photo['{0}_obs_time'.format(prefix_filt)] = np.array(df_followup_this_filt['JD'])
        followup_photo['{0}_flux'.format(prefix_filt)] = np.array(magnitude_to_flux(df_followup_this_filt['Magnitude']))
        followup_photo['{0}_flux_error'.format(prefix_filt)] = np.array(error_magnitude_to_error_flux(df_followup_this_filt['Error'], magnitude_to_flux(df_followup_this_filt['Magnitude'])))
        followup_photo['{0}_mag'.format(prefix_filt)] = np.array(df_followup_this_filt['Magnitude'])
        followup_photo['{0}_mag_error'.format(prefix_filt)] = np.array(df_followup_this_filt['Error'])

    return(photometry_info, followup_photo)
