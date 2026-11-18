'''
JPL Horizons for Parallax Calaculations
'''

import numpy as np
from astroquery.jplhorizons import Horizons


def horizons_barycentric_positions(body, time_tcb):
    """
    Geometric equatorial position vectors relative to the
    Solar System barycentre.

    time_tcb: Astropy Time containing actual observing instants.
    Returns: array with shape (N, 3), in AU, in input order.
    """
    body_id = {"Gaia": "-139479"}.get(body, body)

    # Convert the observing instants to the scale required by vectors().
    epochs_tdb = np.atleast_1d(np.asarray(time_tcb.tdb.jd, dtype=float))

    # Query sorted unique epochs, then restore duplicates and input order.
    unique_epochs, inverse = np.unique(epochs_tdb, return_inverse=True)

    chunks = []

    for start in range(0, len(unique_epochs), 50):
        epochs = unique_epochs[start:start + 50]

        table = Horizons(
            id=body_id,
            location="@0",  # Solar System barycentre
            epochs=epochs,
            ).vectors(refplane="earth", aberrations="geometric",)

        chunks.append(np.column_stack([np.asarray(table[name], dtype=float) for name in ("x", "y", "z")]))

    positions = (np.vstack(chunks) if chunks else np.empty((0, 3)))

    return positions[inverse]
