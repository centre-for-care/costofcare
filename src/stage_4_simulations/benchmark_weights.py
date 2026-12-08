"""Simplex-constrained least squares for the empirical and random-walk donor benchmarks."""
import numpy as np
from scipy.optimize import minimize


def simplex_weights(x, target, penalty=0.0):
    """Fit nonnegative weights summing to one, optionally penalising donor distance.

    With hundreds of candidate donors, solve over a growing set of donors.
    The minimum gradient over the entire pool supplies an optimality check even
    for candidates outside the current set.
    """
    z = np.asarray(x, dtype=float) - np.asarray(target, dtype=float)[:, None]
    squared = np.einsum("ij,ij->j", z, z)
    scale = squared.max()
    n = len(squared)
    if scale == 0:
        return np.full(n, 1 / n)
    z = z / np.sqrt(scale)
    linear = 0.5 * penalty * squared / scale
    active = [int(np.argmin(squared))]
    weights = np.ones(1)

    for _ in range(3 * n + 20):
        residual = z[:, active] @ weights
        gradient = z.T @ residual + linear
        entering = int(gradient.argmin())
        if weights @ gradient[active] - gradient[entering] <= 1e-10:
            result = np.zeros(n)
            result[active] = weights
            return result
        if entering in active:
            break
        active.append(entering)
        weights = np.r_[weights, 0.0]

        while len(active) > 1:
            # Express the equality-constrained minimum relative to the first donor.
            anchor, *others = active
            delta = z[:, others] - z[:, [anchor]]
            hessian = delta.T @ delta
            c = delta.T @ z[:, anchor] + linear[others] - linear[anchor]
            v = np.linalg.lstsq(hessian, -c, rcond=1e-13)[0]
            null_gradient = hessian @ v + c
            if np.linalg.norm(null_gradient, ord=np.inf) > 1e-10:
                # A linear descent direction in a flat part of the quadratic.
                step = np.r_[null_gradient.sum(), -null_gradient]
            else:
                candidate = np.r_[1.0 - v.sum(), v]
                if candidate.min() >= -1e-12:
                    weights = np.maximum(candidate, 0)
                    weights /= weights.sum()
                    break
                step = candidate - weights
            negative = step < -1e-15
            if not negative.any():
                break
            weights += np.min(-weights[negative] / step[negative]) * step
            keep = weights > 1e-12
            active = [index for index, retained in zip(active, keep) if retained]
            weights = weights[keep]
            weights /= weights.sum()
    # Degenerate predictor configurations can cause a donor to re-enter at zero
    # weight. Use the full simplex and check feasibility and the global gradient.
    def objective(w):
        residual = z @ w
        return 0.5 * (residual @ residual) + linear @ w, z.T @ residual + linear

    start = np.zeros(n)
    start[active] = weights
    fit = minimize(objective, start, jac=True, method="SLSQP",
                   bounds=[(0.0, 1.0)] * n, options={"ftol": 1e-13, "maxiter": 1000},
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                 "jac": lambda w: np.ones(n)}])
    w = np.maximum(0, fit.x)
    w /= w.sum()
    gradient = objective(w)[1]
    if not np.isfinite(w).all() or w @ gradient - gradient.min() > 1e-6:
        raise RuntimeError(f"Donor benchmark fit did not converge: {fit.message}")
    return w
