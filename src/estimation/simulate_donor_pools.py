"""Simulate donor-pool sizes for the synthetic-control profiling figures."""

import argparse
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.neighbors import KDTree
from tqdm import tqdm

source_dir = str(Path(__file__).resolve().parents[1])
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

from shared.paths import output_dir


def argmin_w(W, Y_i, Y_0):
    """
    Minimize the expression for synthetic control weights.

    Args:
        W (array): Array of weights.
        Y_i (array): Matrix of control unit outcomes.
        Y_0 (array): Vector of treated unit outcomes.

    Returns:
        float: The minimized value of the synthetic control expression.
    """
    return np.sqrt(np.sum((Y_0 - Y_i.dot(W)) ** 2))


def get_w(Y_i, Y_0):
    """
    Get the synthetic control weights.

    Args:
        Y_i (array): Matrix of control unit outcomes.
        Y_0 (array): Vector of treated unit outcomes.

    Returns:
        array: Optimal weights for the synthetic control.
    """
    w_start = [1 / Y_i.shape[1]] * Y_i.shape[1]
    weights = minimize(
        partial(argmin_w, Y_i=Y_i, Y_0=Y_0),
        np.array(w_start),
        method="SLSQP",
        constraints=({"type": "eq", "fun": lambda x: np.sum(x) - 1}),  # constraint to sum to 1
        bounds=[(0.0, 1.0)] * len(w_start),
    )
    return weights.x


def gen_treated(mu, gamma, alpha, beta, steps, treat_time):
    """
    Generate data for treated units.

    Args:
        mu (float): Mean of the normal distribution.
        gamma (float): Standard deviation of the normal distribution.
        alpha (float): Alpha parameter for the gamma distribution.
        beta (float): Beta parameter for the gamma distribution.
        steps (int): Number of time steps.
        treat_time (int): Time step at which treatment begins.

    Returns:
        list: Generated data for the treated unit.
    """
    t = []
    py = random.gauss(mu, gamma)
    for i in range(1, steps):
        if i <= treat_time:
            yi = py + random.gauss(0, gamma)
            py = yi
        else:
            yi = py - random.gammavariate(alpha, beta)
            py = yi
        t.append(yi)
    return t


def gen_data_mix(
    steps=100,
    cases=1000,
    pop_n=25,
    range_treat_alpha=2,
    range_treat_beta=5,
    n_treat=100,
    treat_time=50,
    range_gamma_pop=500,
    range_gamma_pop_step=10,
    range_mu_pop=10,
    range_mu_pop_step=1,
):
    """
    Generate a mixture of control and treated data.

    Args:
        steps (int): Number of time steps.
        cases (int): Number of control cases.
        pop_n (int): Number of subpopulations.
        range_treat_alpha (int): Range for alpha parameter in gamma distribution.
        range_treat_beta (int): Range for beta parameter in gamma distribution.
        n_treat (int): Number of treated cases.
        treat_time (int): Time step at which treatment begins.
        range_gamma_pop (int): Range for gamma parameter in normal distribution.
        range_gamma_pop_step (int): Step size for gamma parameter in normal distribution.
        range_mu_pop (int): Range for mu parameter in normal distribution.
        range_mu_pop_step (int): Step size for mu parameter in normal distribution.

    Returns:
        DataFrame: Generated data for control and treated units.
    """
    X = list(range(1, steps))
    c = []
    # Parameter of the subpopulations
    mu_list = random.choices(range(0, range_gamma_pop, range_gamma_pop_step), k=pop_n)
    gamma_list = random.choices(range(0, range_mu_pop, range_mu_pop_step), k=pop_n)
    # Loop generating cases in each subpopulation
    for i in range(0, cases):
        y = []
        mu = random.choice(mu_list)
        gamma = random.choice(gamma_list)
        py = random.gauss(mu, gamma)
        for x in X:
            yi = py + random.gauss(0, gamma)
            py = yi
            y.append(yi)
        c.append(y)
    df = pd.DataFrame(c).T
    df.columns = [f"c{x}" for x in range(1, cases + 1)]
    # Loop generating data for the treated case/cases
    alpha_list = random.choices(range(1, range_treat_alpha), k=n_treat)
    beta_list = random.choices(range(1, range_treat_beta), k=n_treat)
    new_columns = {}
    for i in range(0, n_treat):
        mu = random.choice(mu_list)
        gamma = random.choice(gamma_list)
        alpha = random.choice(alpha_list)
        beta = random.choice(beta_list)
        t = gen_treated(mu=mu, gamma=gamma, alpha=alpha, beta=beta, steps=steps, treat_time=treat_time)
        new_columns[f"t{i}"] = t
    new_columns_df = pd.DataFrame(new_columns)
    df = pd.concat([df, new_columns_df], axis=1)
    return df


def simple_isc(data, n, t_0, seed, destination):
    """
    Perform simple synthetic control analysis.

    Args:
        data (DataFrame): Data containing control and treated units.
        n (int): Number of nearest neighbors to consider.
        t_0 (int): Time step at which treatment begins.

    Returns:
        float: Average root mean square prediction error (RMSPE).
    """
    control_cols = [col for col in data.columns if col.startswith("c")]
    treated_cols = [col for col in data.columns if col.startswith("t")]
    controls = data[control_cols]
    treated = data[treated_cols]
    pre_controls = controls.loc[:t_0]
    pre_treated = treated.loc[:t_0]
    tree = KDTree(pre_controls.T, leaf_size=30, metric="euclidean")
    # A control tied with a treated trajectory is still an eligible, distinct donor.
    ids = tree.query(pre_treated.T, k=n, return_distance=False)
    errors = []
    for column, idx in zip(treated_cols, ids):
        Y_0 = pre_treated[column].values
        Y_i = pre_controls.iloc[:, idx]
        weights = get_w(Y_i, Y_0)
        synth = controls.iloc[:, idx].dot(weights)
        rmspe = np.sqrt(np.mean((Y_0[:t_0] - synth[:t_0]) ** 2))
        errors.append(rmspe)
    pd.DataFrame({"treated_id": treated_cols, "pool_ids": list(ids)}).to_csv(
        destination / f"ids_{n}_{seed}_sim.csv"
    )
    return np.mean(errors)


def process_single_task(args):
    n_treat, n, seed, destination = args
    random.seed(seed)
    sim_df = gen_data_mix(n_treat=n_treat, range_gamma_pop_step=100)
    start = time.time()
    av_rmspe = simple_isc(sim_df, n, 50, seed, destination)
    end = time.time()
    calc_time = end - start
    return n_treat, n, av_rmspe, calc_time, seed


def test_fit(end_point, num_points, destination, seed=None):
    """
    Test the fit of the synthetic control model in parallel.

    Args:
        endpoint (int): The stopping number for our logarithmic range.
        num_points (int): The number of points in our list.

    Returns:
        DataFrame: Results of the fit tests including RMSPE, computation time, and seed used.
    """
    start_val = 3
    end_val = end_point
    log_space = np.logspace(np.log2(start_val), np.log2(end_val), num=num_points, base=2)
    log_sequence = sorted(set(map(int, log_space)))

    seeds = random.Random(seed).sample(range(10000, 100001), 10)
    tasks = [(25, n, trial_seed, destination) for trial_seed in seeds for n in log_sequence]

    results = []
    with tqdm(total=len(tasks)) as pbar:
        with Pool(cpu_count()) as pool:
            for result in pool.imap_unordered(process_single_task, tasks):
                results.append(result)
                pbar.update()

    df_results = pd.DataFrame(results, columns=["pop_size", "n", "rmse", "time", "seed"])
    return df_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, help="Reproduce the same ten simulation trials.")
    args = parser.parse_args()
    destination = output_dir("refit/profiles/simulation/longsim")
    fit_df = test_fit(300, 20, destination, seed=args.seed)
    fit_df.to_csv(destination / "fit_data.csv")


if __name__ == "__main__":
    main()
