"""Profile empirical synthetic-control fit and runtime as the donor pool grows."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

source_dir = str(Path(__file__).resolve().parents[1])
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

from shared.paths import baseline_cohort_paths, output_dir
from shared.survey import load_cohort_samples
from shared.synthetic_control import isc


def profile_outcome(prefix, target, seed, pool_sizes, destination):
    treated, controls = baseline_cohort_paths(prefix, "hi")
    samples = load_cohort_samples(treated, controls, target)
    rows = []
    for k in pool_sizes:
        start = perf_counter()
        result = isc(samples, penalized=True, reduction=True, k_n=k, seed=seed,
                     include_donors=True, k_counts_donors=True)
        elapsed = perf_counter() - start
        if not result["rmses"]:
            raise ValueError(f"No estimable carers in {treated} at K={k}")
        rows.append({"n": k, "rmse": np.mean(result["rmses"]), "time": elapsed})
        donor_ids = pd.DataFrame({"ids": result["donor_ids"]})
        donor_ids.to_csv(destination / f"ids_freq_{prefix}_{k}_{seed}.csv")
    pd.DataFrame(rows).to_csv(destination / f"logsearch_out_{prefix}_{max(pool_sizes)}_{seed}.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outcome", choices=["ii", "hhi"], help="Defaults to both income outcomes.")
    parser.add_argument("--seed", type=int, help="Override the published seed for each outcome.")
    args = parser.parse_args()
    settings = {"ii": ("ind_inc_deflated", 65018), "hhi": ("hh_inc_deflated", 32943)}
    pool_sizes = sorted({int(n) for n in np.logspace(np.log2(3), np.log2(300), 20, base=2)})
    destination = output_dir("refit/profiles/baseline")
    for prefix in [args.outcome] if args.outcome else settings:
        target, default_seed = settings[prefix]
        seed = default_seed if args.seed is None else args.seed
        profile_outcome(prefix, target, seed, pool_sizes, destination)


if __name__ == "__main__":
    main()
