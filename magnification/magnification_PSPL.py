import numpy as np


def compute_mag_this_model(all_times, input_params, deltas_positions):
    '''
    For a specific ML model (so for these parameters) compute the magnification
    '''
    t0, u0, tE, piEN, piEE = input_params

    tau = (all_times - t0) / tE
    beta = np.array([u0] * len(tau))
    piE = np.array([piEN, piEE])
    delta_tau = piE[0]*deltas_positions[0]+piE[1]*deltas_positions[1]
    delta_beta = piE[0]*deltas_positions[1]-piE[1]*deltas_positions[0]
    parallax_delta_tau, parallax_delta_beta = delta_tau, delta_beta

    tau += parallax_delta_tau
    beta += parallax_delta_beta

    alpha = 0
    source1_delta_tau, source1_delta_beta = 0, 0

    tau1 = tau + source1_delta_tau
    beta1 = beta + source1_delta_beta

    # Lens and source trajectory
    lens_trajectory_x1 = tau1 * np.cos(alpha) - beta1 * np.sin(alpha)
    lens_trajectory_y1 = tau1 * np.sin(alpha) + beta1 * np.cos(alpha)

    source1_trajectory_x = -lens_trajectory_x1
    source1_trajectory_y = -lens_trajectory_y1

    # -> magnification
    tau_phot = source1_trajectory_x
    beta_phot = source1_trajectory_y
    impact_parameter = (tau_phot ** 2 + beta_phot ** 2) ** 0.5  # u(t)
    impact_parameter_square = impact_parameter ** 2  # u(t)^2
    magnification_pspl = (impact_parameter_square + 2) / (impact_parameter * (impact_parameter_square + 4) ** 0.5)
    magnification = magnification_pspl
    return(magnification)
