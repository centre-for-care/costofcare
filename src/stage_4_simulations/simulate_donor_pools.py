"""Benchmark donor-pool sizes on ten seeded populations of simulated random walks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_4_simulations.benchmark_weights import simplex_weights
from shared.paths import OUTPUTS_DIR


POOL_SIZES = (3, 4, 6, 7, 10, 12, 16, 20, 26, 33, 43, 54, 70, 89, 113, 144, 184, 235, 300)
PRE_PERIODS = 50
TREATED = 25
DONORS = 1000


def simulated_population(seed):
    """Original random-walk design: 50 pre-onset steps then 49 post-onset steps."""
    rng = random.Random(seed)
    starts = rng.choices(range(0, 500, 100), k=25)
    scales = rng.choices(range(10), k=25)
    controls = np.empty((DONORS, 99))
    for walk in controls:
        start, scale = rng.choice(starts), rng.choice(scales)
        value = rng.gauss(start, scale)
        for t in range(len(walk)):
            value += rng.gauss(0, scale)
            walk[t] = value

    # Generate the whole population in its original sequence. The fit uses only
    # the first 50 observations, before negative increments begin for the treated.
    shapes = rng.choices(range(1, 2), k=TREATED)
    sizes = rng.choices(range(1, 5), k=TREATED)
    cases = np.empty((TREATED, 99))
    for walk in cases:
        start, scale = rng.choice(starts), rng.choice(scales)
        shape, size = rng.choice(shapes), rng.choice(sizes)
        value = rng.gauss(start, scale)
        for t in range(len(walk)):
            if t < PRE_PERIODS:
                value += rng.gauss(0, scale)
            else:
                value -= rng.gammavariate(shape, size)
            walk[t] = value
    return controls[:, :PRE_PERIODS], cases[:, :PRE_PERIODS]


def benchmark_trial(seed, destination):
    controls, cases = simulated_population(seed)
    # A stable sort makes lower donor IDs break exact distance ties. Use nested
    # pools from the same simulated trajectories across all 19 values of K.
    nearest = np.stack([np.argsort(np.sum((controls - case) ** 2, axis=1), kind="stable")
                        for case in cases])
    summaries = []
    for k in POOL_SIZES:
        errors, effective = [], []
        pools = nearest[:, :k]
        for case, ids in zip(cases, pools, strict=True):
            donors = controls[ids].T
            weights = simplex_weights(donors, case)
            errors.append(np.sqrt(np.mean((case - donors @ weights)**2)))
            effective.append(1 / np.sum(weights**2))
        summaries.append({"pop_size": TREATED, "n": k, "rmse": np.mean(errors),
                          "effective_donors": np.mean(effective), "seed": seed})
        if k in (10, 300):
            pd.DataFrame({"treated_id": [f"t{i}" for i in range(TREATED)],
                          "pool_ids": pools.tolist()}).to_csv(destination / f"ids_{k}_{seed}_sim.csv", index=False)
    return summaries


def run(destination, seed=2021, workers=1):
    seeds = random.Random(seed).sample(range(10000, 100001), 10)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as scratch:
        stage = Path(scratch)
        trial = partial(benchmark_trial, destination=stage)
        if workers == 1:
            results = [trial(s) for s in seeds]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(trial, seeds))
        frame = pd.DataFrame([row for result in results for row in result]).sort_values(["n", "seed"])
        frame.to_csv(stage / "fit_data.csv", index=False)
        for source in sorted(stage.glob("ids_*_sim.csv")):
            source.replace(destination / source.name)
        (stage / "fit_data.csv").replace(destination / "fit_data.csv")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2021, help="Select the ten reproducible trial seeds.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "refit/data/profiles/simulation/longsim")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    results = run(args.output_dir, args.seed, args.workers)
    print(f"Generated {len(results)} benchmark results from {results.seed.nunique()} simulated populations.")


if __name__ == "__main__":
    main()
