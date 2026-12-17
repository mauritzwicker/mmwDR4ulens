'''
Query the Gaia DR4 archive (ADQL + DataLink) and save the files that load_DR4data reads:

    <path_data>/<dir_event>/gaia_source_Catalog_Xmatch_<source_id>.pkl      (dir_event default: dr4_<source_id>)
    <path_data>/<dir_event>/epoch_astrometry_<source_id>.pkl
    <path_data>/<dir_event>/epoch_photometry_<source_id>.pkl
'''

import os

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astroquery.gaia import Gaia

SCHEMA = 'gaiadr4'
DATA_RELEASE = 'Gaia DR4'
DATA_STRUCTURE = 'DATAMODEL_GAIA'

FILE_NAMES = {'gaia_source': 'gaia_source_Catalog_Xmatch_{0}.pkl',
              'epoch_astrometry': 'epoch_astrometry_{0}.pkl',
              'epoch_photometry': 'epoch_photometry_{0}.pkl'}


def table_to_dataframe(table):
    '''astropy Table -> DataFrame; array columns (per CCD) are kept as one array per row.'''
    try:
        return(table.to_pandas())
    except ValueError:
        scalar = [c for c in table.colnames if table[c].ndim == 1]
        df = table[scalar].to_pandas()
        for c in table.colnames:
            if table[c].ndim > 1:
                rows = np.empty(len(table), dtype=object)
                rows[:] = [np.ma.asarray(row) for row in table[c]]
                df[c] = rows
        return(df[table.colnames])


def run_query(adql):
    return(table_to_dataframe(Gaia.launch_job_async(adql, verbose=False).get_results()))


def query_vari_microlensing():
    '''All events of gaiadr4.vari_microlensing with ra, dec (all_source_astrometry) and l, b.'''
    events = run_query('SELECT * FROM {0}.vari_microlensing'.format(SCHEMA))
    positions = run_query('SELECT vm.source_id, a.ra, a.dec FROM {0}.vari_microlensing AS vm '
                          'JOIN {0}.all_source_astrometry AS a ON a.source_id = vm.source_id'.format(SCHEMA))
    events = events.drop(columns=['ra', 'dec'], errors='ignore').merge(positions, on='source_id', how='left')
    galactic = SkyCoord(events['ra'].values * u.deg, events['dec'].values * u.deg).galactic
    events['l'], events['b'] = galactic.l.deg, galactic.b.deg
    return(events)


def query_gaia_source(source_id):
    '''The gaia_source row of one source (all columns).'''
    df = run_query('SELECT * FROM {0}.gaia_source WHERE source_id = {1}'.format(SCHEMA, int(source_id)))
    if len(df) == 0:
        raise ValueError('{0} is not in {1}.gaia_source'.format(source_id, SCHEMA))
    return(df)


def load_datalink(source_id, retrieval_type):
    '''One DataLink product (e.g. EPOCH_ASTROMETRY, EPOCH_PHOTOMETRY) of one source as a DataFrame.'''
    products = Gaia.load_data(ids=[int(source_id)], data_release=DATA_RELEASE, retrieval_type=retrieval_type,
                              data_structure=DATA_STRUCTURE, verbose=False)
    if len(products) == 0:
        raise ValueError('No {0} for {1}'.format(retrieval_type, source_id))
    key = next(iter(products))
    return(table_to_dataframe(products[key][0].to_table()))


def event_directory(source_id, path_data, dir_event=None):
    return(os.path.join(path_data, 'dr4_{0}'.format(source_id) if dir_event is None else dir_event))


def save_event_data(source_id, gaia_source, epoch_astrometry, epoch_photometry, path_data, dir_event=None):
    out = event_directory(source_id, path_data, dir_event)
    os.makedirs(out, exist_ok=True)
    paths = {}
    for name, df in zip(FILE_NAMES, (gaia_source, epoch_astrometry, epoch_photometry)):
        paths[name] = os.path.join(out, FILE_NAMES[name].format(source_id))
        df.to_pickle(paths[name])
    return(paths)


def download_event(source_id, path_data, dir_event=None, overwrite=False):
    '''gaia_source row, epoch astrometry and epoch photometry of one source, saved for load_DR4data.'''
    out = event_directory(source_id, path_data, dir_event)
    if not overwrite and all(os.path.exists(os.path.join(out, fn.format(source_id))) for fn in FILE_NAMES.values()):
        return({name: os.path.join(out, fn.format(source_id)) for name, fn in FILE_NAMES.items()})
    gaia_source = query_gaia_source(source_id)
    epoch_astrometry = load_datalink(source_id, 'EPOCH_ASTROMETRY')
    epoch_photometry = load_datalink(source_id, 'EPOCH_PHOTOMETRY')
    return(save_event_data(source_id, gaia_source, epoch_astrometry, epoch_photometry, path_data, dir_event))
