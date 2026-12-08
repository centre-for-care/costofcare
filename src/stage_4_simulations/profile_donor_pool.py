"""Fit the Figure S1 donor-size benchmarks on a common cohort from the UKHLS waves."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_4_simulations.benchmark_weights import simplex_weights
from stage_3_synthetic_controls.fit_effects import DonorPanel, HOUSEHOLD, INDIVIDUAL, Model, PREDICTORS, select_panel
from shared.paths import PROJECT_ROOT


POOL_SIZES = np.unique(np.logspace(np.log2(3), np.log2(300), 20, base=2).astype(int))


def profile_outcome(data, code, outcome, output):
    model = Model("baseline", outcome, "")
    treated, controls, bands = select_panel(data, model)
    treated = treated.loc[treated.pidp.isin(bands.index[bands.eq("hi")])]
    features = sorted([outcome, *PREDICTORS])
    target = features.index(outcome)
    pool = DonorPanel(controls, features)
    fits = []
    rosters = {10: [], 300: []}
    for _, case in treated.groupby("pidp", sort=True):
        case = case.dropna(subset=["year"]).sort_values("year")
        years = tuple(case.year.astype(int))
        onset = int(case.year_treated.iloc[0])
        pre = tuple(year for year in years if onset - 8 <= year < onset)
        if len(years) < 5 or not pre or not np.isfinite(case[features].to_numpy(dtype=float)).all():
            continue
        ids = pool.available(years)
        if len(ids) < POOL_SIZES[-1]:
            continue
        before = case.loc[case.year.isin(pre), features].to_numpy(dtype=float).T
        diff = pool.predictors(years, pre) - before.ravel()
        # Choose donors only. Equal distances are resolved by numeric respondent ID.
        order = np.lexsort((pool.ids[ids], np.einsum("ij,ij->i", diff, diff)))
        ranked = ids[order[:POOL_SIZES[-1]]]
        values = pool.data[ranked][:, :, pool.year_index.get_indexer(pre)]
        donor_means = values.mean(axis=2).T
        carer_means = before.mean(axis=1)
        for k in POOL_SIZES:
            means = donor_means[:, :k]
            scale = np.column_stack([means, carer_means]).std(axis=1, ddof=1)
            # Match the empirical estimator's equal-weight rule for a constant predictor.
            if np.any(np.ptp(np.column_stack([means, carer_means]), axis=1) == 0):
                w = np.full(k, 1 / k)
            else:
                w = simplex_weights(means / scale[:, None], carer_means / scale, penalty=0.01)
            gap = before[target] - w @ values[:k, target, :]
            fits.append((k, np.sqrt(np.mean(gap**2)), 1.0 / (w @ w)))
            if k in rosters:
                rosters[k].append(pool.ids[ranked[:k]].astype(int).tolist())
    if not fits:
        raise ValueError(f"No high-intensity {outcome} cases with 300 eligible donors.")
    table = pd.DataFrame(fits, columns=["n", "rmse", "effective_donors"]).groupby("n")
    summary = table.mean().assign(carers=table.size())
    summary.to_csv(output / f"{code}.csv")
    for k, ids in rosters.items():
        pd.DataFrame({"ids": ids}).to_csv(output / f"{code}_donors_{k}.csv", index=False)
    pool.available.cache_clear()
    pool.predictors.cache_clear()
    print(f"Profiled {len(rosters[300])} {code} cases at each of {len(summary)} pool sizes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=PROJECT_ROOT / "outputs/refit/data/prepared/interviews.parquet")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/refit/data/profiles/baseline")
    parser.add_argument("--outcome", choices=["ii", "hhi"])
    args = parser.parse_args()
    columns = ["pidp", "year", "year_treated", "year_treat_reindex", "ever_treated", "aidhrs_recoded_4",
               *PREDICTORS, INDIVIDUAL, HOUSEHOLD]
    data = pd.read_parquet(args.panel, columns=columns)
    data["pidp"] = pd.to_numeric(data.pidp, errors="raise")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for code, outcome in (("ii", INDIVIDUAL), ("hhi", HOUSEHOLD)):
        if args.outcome is None or args.outcome == code:
            profile_outcome(data, code, outcome, args.output_dir)


if __name__ == "__main__":
    main()
