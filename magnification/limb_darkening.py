'''
Prepare Things for the fit
'''

import numpy as np
import pandas as pd
import os

import warnings
from astroquery.vizier import Vizier
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy import interpolate

from functools import lru_cache # Save a max of X in cache for quicker calls if calling the same values

FILTER_CODES = {
    "Gaia": {"BP": "u1", "G":  "u2", "RP": "u3",},
    "SDSS": {"u": "u'", "g": "g'", "r": "r'", "i": "i'", "z": "z'",},
    "JC": {"U": "U", "B": "B", "V": "V", "R": "R", "I": "I", "J": "J", "H": "H", "K": "K",},
    }

# SDSS and JC Claret Tables
GROUND_FILTER_CODES = {
    "SDSS": {"u": "u'", "g": "g'", "r": "r'", "i": "i'", "z": "z'",},
    "JC": {"U": "U", "B": "B", "V": "V", "R": "R", "I": "I", "J": "J", "H": "H", "K": "K",},}

DEFAULT_LD_TABLE = {'G': 0.5,
            'BP': 0.5,
            'RP': 0.5,
            'I': 0.5,
            'B': 0.5,
            'R': 0.5,
            'V': 0.5,
            'iprime': 0.5,
            'gprime': 0.5,
            'rprime': 0.5,
            'zprime': 0.5,
            }

# Gaia Claret Tables
@lru_cache(maxsize=1)
def load_claret_gaia(path_data_claret, fn_save_claret_gaia="claret_2019_gaia_linear_atlas.csv"):
    """Load Claret (2019) linear Gaia ATLAS coefficients."""
    if not os.path.exists(os.path.join(path_data_claret, fn_save_claret_gaia)):
        print('Getting Gaia Claret Table from Vizier and Saving')
        vizier = Vizier(columns=["logg", "Teff", "Z", "Vel", "u1", "u2", "u3"], row_limit=-1,)
        tables = vizier.get_catalogs("VI/154/table6")
        if len(tables) == 0:
            raise RuntimeError("Could not retrieve Claret Gaia table.")
        claret_gaia = tables[0]
        claret_gaia.write(os.path.join(path_data_claret, fn_save_claret_gaia), format="ascii.csv", overwrite=True,)
        df_claret = claret_gaia.to_pandas()
    else:
        df_claret = pd.read_csv(os.path.join(path_data_claret, fn_save_claret_gaia))
    return(df_claret)

def load_yoo_table(path_yoo_table, fn_yoo_table="Yoo_B0B1.dat"):
    '''
    Load the Table for finite source effects
    '''
    template = os.path.join(path_yoo_table, fn_yoo_table)
    try:
        yoo_table = np.loadtxt(template)
    except (OSError, ValueError):
        print('ERROR : No Yoo_B0B1.dat file found, please check!')
        raise

    b0b1 = yoo_table
    zz = b0b1[:, 0]
    b0 = b0b1[:, 1]
    b1 = b0b1[:, 2]

    interpol_b0 = interpolate.interp1d(zz, b0, kind='linear')
    interpol_b1 = interpolate.interp1d(zz, b1, kind='linear')
    epsilon = 10**-6
    dB0 = (interpol_b0(zz[1:-1]+epsilon)-interpol_b0(zz[1:-1]-epsilon))/epsilon/2
    dB1 = (interpol_b1(zz[1:-1]+epsilon)-interpol_b1(zz[1:-1]-epsilon))/epsilon/2
    dB0 = np.append(2.0, dB0)
    dB0 = np.concatenate([dB0, [dB0[-1]]])
    dB1 = np.append((2.0 - 3 * np.pi / 4), dB1)
    dB1 = np.concatenate([dB1, [dB1[-1]]])
    interpol_db0 = interpolate.interp1d(zz, dB0, kind='linear')
    interpol_db1 = interpolate.interp1d(zz, dB1, kind='linear')
    yoo_table_computed = [zz, interpol_b0, interpol_b1, interpol_db0, interpol_db1]
    return(yoo_table_computed)

def clean_vizier_text(value):
    """Decode byte strings returned by some VizieR mirrors."""
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode( "ascii", errors="replace",).strip()
    return str(value).strip()

@lru_cache(maxsize=None)
def load_claret_2011(path_data_claret, system, filt, microturbulence=2.0):
    """Load Claret & Bloemen (2011) linear ATLAS coefficients."""
    fn_save_claret_atlas = "claret_2019_atlas_{0}_{1}.csv".format(system, filt)
    vizier_filter = GROUND_FILTER_CODES[system][filt]
    if not os.path.exists(os.path.join(path_data_claret, fn_save_claret_atlas)):
        print('Getting 2011 Claret Table from Vizier and Saving')
        vizier = Vizier(columns=["logg", "Teff", "Z", "xi", "u", "Filt", "Met", "Mod",], row_limit=-1, timeout=180, vizier_server="vizier.cfa.harvard.edu",)
        tables = vizier.query_constraints(catalog="J/A+A/529/A75/tableu", Filt=vizier_filter, Met="L", Mod="A", xi=f"{microturbulence:g}", cache=False,)
        if len(tables) == 0:
            tables = vizier.query_constraints( catalog="J/A+A/529/A75/tableu", xi=f"{microturbulence:g}", cache=False,)
        if len(tables) == 0:
            raise RuntimeError("VizieR returned no data from " "J/A+A/529/A75/tableu, including from the " "Harvard mirror.")

        df = tables[0].to_pandas()
        for column in ["Filt", "Met", "Mod"]:
            df[column] = df[column].map(clean_vizier_text)

        mask_xi = np.isclose(df["xi"].astype(float), microturbulence,)
        mask_filter = df["Filt"].eq(vizier_filter)
        mask_method = (df["Met"].str.upper().eq("L"))
        # startswith also accommodates a possible value such as ATLAS9
        mask_model = (df["Mod"].str.upper().str.startswith("A"))
        df_claret = df[mask_xi & mask_filter & mask_method & mask_model].copy()
        df_claret.to_csv(os.path.join(path_data_claret, fn_save_claret_atlas), index=False)
    else:
        df_claret = pd.read_csv(os.path.join(path_data_claret, fn_save_claret_atlas))
    return(df_claret)

def interpolate_linear_limb_darkening(path_data_claret, system, filt, teff, logg, metallicity, microturbulence=2.0,):
    """
    Interpolate the linear limb-darkening coefficient u.

    * Inputs
    - system := Photometric System
        {"Gaia", "SDSS", "JC"}
    - filt := Filter
        Gaia: BP, G, RP
        SDSS: u, g, r, i, z
        JC: U, B, V, R, I, J, H, K
    - teff, logg, metallicity, microturbulence
        
    * Returns
    u := Standard linear limb-darkening coefficient.
    gamma := Microlensing linear limb-darkening coefficient.
    """
    # Check that I have data for this
    if system not in FILTER_CODES:
        raise ValueError(f"Unknown system {system!r}. "f"Choose from {list(FILTER_CODES)}.")
    if filt not in FILTER_CODES[system]:
        raise ValueError(f"Unknown {system} filter {filt!r}. "f"Choose from {list(FILTER_CODES[system])}.")

    if system == "Gaia":
        df = load_claret_gaia(path_data_claret)
        coefficient_column = FILTER_CODES["Gaia"][filt]
        grid = df[np.isclose( df["Vel"].astype(float), microturbulence,)][["Teff", "logg", "Z", coefficient_column]].copy()
        grid = (grid.dropna().drop_duplicates(["Teff", "logg", "Z"]))
        values = grid[coefficient_column].to_numpy(float)

    else:
        df = load_claret_2011(path_data_claret, system, filt, microturbulence=microturbulence)
        vizier_filter = FILTER_CODES[system][filt]
        grid = df[np.isclose(df["xi"].astype(float),microturbulence,) & (df["Filt"] == vizier_filter) & (df["Met"] == "L") & (df["Mod"] == "A")][["Teff", "logg", "Z", "u"]].copy()
        grid = (grid.dropna().drop_duplicates(["Teff", "logg", "Z"]))
        values = grid["u"].to_numpy(float)

    if grid.empty:
        raise ValueError(f"No coefficients found for " f"{system} {filt}, " f"microturbulence={microturbulence} km/s.")

    points = grid[["Teff", "logg", "Z"]].to_numpy(float)

    source_point = np.array([[teff, logg, metallicity]], dtype=float,)

    linear = LinearNDInterpolator(points, values)
    nearest = NearestNDInterpolator(points, values)

    u = float(linear(source_point)[0])

    if not np.isfinite(u):
        warnings.warn(f"Source parameters are outside the convex " f"Claret grid for {system} {filt}. " f"Using the nearest grid point instead.", RuntimeWarning,)
        u = float(nearest(source_point)[0])

    gamma = 2.0 * u / (3.0 - u)

    return u, gamma

def compute_LD_coefficients(photometric_keys, source_params=None, path_claret_table='', microturbulence=2.0):
    '''
    Comptue the Limb Darkening Coefficients for each datasets
    
    source_params = [logg, Teff, mh]
    '''
    ld_gammas = {}
    for ky in photometric_keys:
        ky_filter = ky.split('_')[1]

        if source_params is not None:
            logg_source, teff_source, metallicity_source = source_params
            # claret tables
            if 'prime' in ky_filter:
                sys_val = 'SDSS'
                ky_claret = ky_filter.replace('prime', '')
            elif ky_filter in list(FILTER_CODES['JC'].keys()):
                sys_val = 'JC'
                ky_claret = ky_filter
            elif ky_filter in list(FILTER_CODES['Gaia'].keys()):
                sys_val = 'Gaia'
                ky_claret = ky_filter
            else:
                print('Value not in defined Filters -> 0.5')
                sys_val = None
                ky_claret = None
            filt_val = ky_claret
            try:
                u_val, gamma_val = interpolate_linear_limb_darkening(path_claret_table, system=sys_val, filt=filt_val, teff=teff_source, logg=logg_source, metallicity=metallicity_source, microturbulence=microturbulence,)
                ld_val = gamma_val
            except:
                print('Unable to run claret table for {0} -> 0.5'.format(ky))
                ld_val = 0.5
        else:
            # default parameters
            if ky_filter in DEFAULT_LD_TABLE.keys():
                ld_val = DEFAULT_LD_TABLE[ky_filter]
            else:
                ld_val = 0.5
        ld_gammas[ky] = ld_val
    print('Gamma values (Finite Source): ', ld_gammas)
    return(ld_gammas)

def prepare_limbdark(photometric_keys, model='FSPL', source_params=None, path_claret_table=None, path_yoo_table=None, fn_yoo_table=None):
    if model == 'PSPL':
        print('PSPL -> No limb darkening')
        gammavalues = None
        yoo_table_fspl = None
    elif model == 'FSPL':
        print('FSPL -> Now preparing Limb Darkening')
        gammavalues = compute_LD_coefficients(photometric_keys, source_params, path_claret_table)
        yoo_table_fspl = load_yoo_table(path_yoo_table, fn_yoo_table)
    return(gammavalues, yoo_table_fspl)
