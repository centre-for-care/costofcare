"""Donor-weight optimisation for Daniel Valdenegro's individual synthetic controls.

The two objectives and solver settings follow Stiofán Fordham's pysyncon 1.7.0.
Its MIT notice accompanies this module in LICENSE-pysyncon.
"""

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def _scale_predictors(donor_means, treated_means):
    # Each predictor uses the sample SD of the donors and carer together.
    # Contiguous predictor rows preserve the reduction order of the original fit.
    means = np.ascontiguousarray(np.column_stack((donor_means, treated_means)), dtype=float)
    scale = means.std(axis=1, ddof=1, keepdims=True)
    if np.any(scale == 0):
        # A zero sample SD leaves the historical solver at its equal-weight start.
        return None
    means = means / scale
    return np.asfortranarray(means[:, :-1]), np.ascontiguousarray(means[:, -1])


def _solve(donors, treated, metric, penalty):
    gram = donors.T @ metric @ donors
    linear = -treated @ metric @ donors
    if penalty:
        distances = donors - treated[:, None]
        linear += (penalty / 2) * np.diag(distances.T @ metric @ distances)

    def objective(weights):
        return linear @ weights + 0.5 * weights @ gram @ weights

    count = donors.shape[1]
    fit = minimize(objective, np.full(count, 1 / count), method="SLSQP",
                   bounds=Bounds(0, 1), constraints=LinearConstraint(np.ones(count), 1, 1),
                   options={"maxiter": 1000})
    return fit.x


def penalized_weights(donor_means, treated_means, penalty=0.01):
    """Fit simplex weights with equal predictor importance and a donor-distance penalty."""
    scaled = _scale_predictors(donor_means, treated_means)
    if scaled is None:
        return np.full(donor_means.shape[1], 1 / donor_means.shape[1])
    donors, treated = scaled
    return _solve(donors, treated, np.eye(len(treated)), penalty)


def unpenalized_weights(donor_means, treated_means, donor_outcomes, treated_outcomes):
    """Choose predictor importance to minimise mean squared pre-care income error."""
    scaled = _scale_predictors(donor_means, treated_means)
    if scaled is None:
        return np.full(donor_means.shape[1], 1 / donor_means.shape[1])
    donors, treated = scaled

    def donor_weights(importance):
        magnitudes = np.abs(importance)
        metric = np.diag(magnitudes) / magnitudes.sum()
        return _solve(donors, treated, metric, 0)

    def prediction_error(importance):
        residuals = treated_outcomes - donor_outcomes @ donor_weights(importance)
        return residuals @ residuals / len(residuals)

    count = len(treated)
    fit = minimize(prediction_error, np.full(count, 1 / count), method="Nelder-Mead",
                   options={"maxiter": 1000})
    return donor_weights(fit.x)
