"""Simulate high-intensity placebo care on UKHLS never-carer histories (S18).

Each draw resamples whole respondents with replacement. Within the resample,
assign a different eligible respondent to each fitted 50+ hour carer's observed
interview schedule and onset year, with probability proportional to bootstrap
multiplicity. Remove all copies of those respondents from the donor pool.
Match the nine closest remaining donor records in each assigned schedule
using the baseline predictors. Duplicate bootstrap copies represent repeated
donor records. Apply the baseline synthetic weights and the placebo carer's
interview survey weight to the individual-income gap.

The output retains anonymous case-slot gap matrices and a private respondent
assignment roster. The seed and draw index also regenerate the exact bootstrap
multiplicities. The resulting pointwise envelopes condition on the observed
carers' calendar years and length of follow-up.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_3_synthetic_controls.fit_effects import DonorPanel, INDIVIDUAL, Model, PREDICTORS, select_panel
from stage_3_synthetic_controls.isc_lib import fitted_weights
from shared import NEIGHBOUR_RECORDS


YEARS = np.arange(-8, 7)
FEATURES = sorted([INDIVIDUAL, *PREDICTORS])
INCOME = FEATURES.index(INDIVIDUAL)
DONORS = np.arange(1, NEIGHBOUR_RECORDS)


def survey_inputs(panel):
    fields = {"pidp", "year", "ever_treated", "year_treat_reindex", "year_treated",
              "aidhrs_recoded_4", "weight_yearx", *FEATURES}
    frame = pd.read_parquet(panel, columns=sorted(fields))
    frame["pidp"] = pd.to_numeric(frame.pidp, errors="raise")
    treated, controls, bands = select_panel(frame, Model("baseline", INDIVIDUAL, ""))
    donor = DonorPanel(controls, FEATURES)
    weights = controls.dropna(subset=["year"]).pivot(index="pidp", columns="year", values="weight_yearx")
    weights = weights.reindex(index=donor.ids, columns=donor.year_index).to_numpy(dtype=float)
    # Each fitted carer contributes one template. The same survey model eligibility
    # and pre-care window as the observed baseline select the schedules.
    schedules = defaultdict(list)
    slot = 0
    high = treated.loc[treated.pidp.isin(bands.index[bands.eq("hi")])]
    for _, case in high.groupby("pidp", sort=True):
        case = case.dropna(subset=["year"]).sort_values("year")
        if len(case) < 5:
            continue
        onset = int(case.year_treated.iloc[0])
        if donor.nearest(case, onset, 8, NEIGHBOUR_RECORDS) is not None:
            years = tuple(case.year.astype(int))
            schedules[(years, onset)].append(slot)
            slot += 1
    if not slot:
        raise ValueError("No high-intensity individual-income carers in the prepared panel.")
    return donor, weights, schedules, slot


def assign_draws(pool, weights, schedules, slots, draws, seed):
    """Resample respondent histories, then assign distinct placebo-treated respondents."""
    eligible = {}
    for years, onset in schedules:
        rows = pool.available(years)
        pos = pool.year_index.get_indexer(years)
        eligible[(years, onset)] = rows[np.isfinite(weights[np.ix_(rows, pos)]).all(axis=1)]
    # Fill restrictive schedules first to avoid using their only eligible
    # respondents in a less restrictive schedule earlier in the draw.
    order = sorted(schedules, key=lambda key: (len(eligible[key]), key))
    population = len(pool.ids)
    multiplicity = np.zeros((draws, population), dtype=np.uint16)
    assignments = np.empty((draws, slots), dtype=np.int32)
    for draw in range(draws):
        rng = np.random.default_rng(np.random.SeedSequence([seed, draw]))
        sampled = rng.integers(population, size=population)
        counts = np.bincount(sampled, minlength=population)
        for key in order:
            rows = eligible[key]
            probabilities = counts[rows].astype(float)
            n = len(schedules[key])
            if np.count_nonzero(probabilities) < n:
                raise ValueError(f"Insufficient eligible placebo respondents at onset {key[1]} in draw {draw}.")
            participants = rng.choice(rows, n, replace=False, p=probabilities / probabilities.sum())
            assignments[draw, schedules[key]] = participants
            # All copies of a placebo-treated respondent leave the donor pool.
            counts[participants] = 0
        if counts.max() > np.iinfo(multiplicity.dtype).max:
            raise OverflowError("Bootstrap multiplicity exceeds storage width.")
        multiplicity[draw] = counts
    return assignments, multiplicity


def select_neighbours(pool, eligible, predictors, targets, draw_ids, multiplicity):
    """Nearest bootstrap donor copies, with ties resolved by survey respondent ID."""
    tree = cKDTree(predictors)
    local = np.searchsorted(eligible, targets)
    unique, inverse = np.unique(local, return_inverse=True)
    # Search a short prefix for most respondents. Expand to the whole pool if
    # a draw runs out of eligible copies or a distance tie crosses the prefix.
    width = min(32, len(eligible))
    distances, neighbours = tree.query(predictors[unique], k=width)
    order = np.lexsort((neighbours, distances), axis=1)
    neighbours = np.take_along_axis(neighbours, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    result = np.empty((len(targets), len(DONORS)), dtype=np.int32)
    for start in range(0, len(targets), 2048):
        part = slice(start, start + 2048)
        lookup = inverse[part]
        ranked = eligible[neighbours[lookup]]
        copies = multiplicity[draw_ids[part, None], ranked]
        cumulative = np.cumsum(copies, axis=1)
        endpoints = np.argmax(cumulative >= len(DONORS), axis=1)
        expand = cumulative[:, -1] < len(DONORS)
        if width < len(eligible):
            expand |= np.isclose(distances[lookup, endpoints], distances[lookup, -1], rtol=1e-12, atol=1e-12)
        for j, number in enumerate(DONORS):
            index = np.argmax(cumulative >= number, axis=1)
            result[part, j] = ranked[np.arange(len(ranked)), index]
        for row in np.flatnonzero(expand):
            position = start + row
            delta = predictors - predictors[local[position]]
            squared = np.einsum("ij,ij->i", delta, delta)
            ordered = eligible[np.lexsort((pool.ids[eligible], squared))]
            cum = np.cumsum(multiplicity[draw_ids[position], ordered])
            if cum[-1] < len(DONORS):
                raise ValueError("Fewer than nine available bootstrap donor records.")
            result[position] = ordered[np.searchsorted(cum, DONORS)]
    return result


def fit_draws(pool, weights, schedules, assignments, multiplicity):
    draws, slots = assignments.shape
    gaps = np.full((draws, slots, len(YEARS)), np.nan)
    for (years, onset), cases in schedules.items():
        events = np.asarray(years) - onset
        pre = np.asarray(years)[(events < 0) & (events >= -8)]
        eligible = pool.available(years)
        targets = assignments[:, cases].ravel()
        draw_ids = np.repeat(np.arange(draws), len(cases))
        predictors = pool.predictors(years, tuple(pre))
        neighbours = select_neighbours(pool, eligible, predictors, targets, draw_ids, multiplicity)
        pre_means = predictors.reshape(len(eligible), len(FEATURES), len(pre)).mean(axis=2)
        used = (events >= YEARS[0]) & (events <= YEARS[-1])
        year_idx = pool.year_index.get_indexer(np.asarray(years)[used])
        relative = events[used] - YEARS[0]
        for start in range(0, len(targets), 2048):
            part = slice(start, start + 2048)
            members = np.column_stack([targets[part], neighbours[part]])
            means = pre_means[np.searchsorted(eligible, members)]
            w = np.full((len(members), len(DONORS)), 1 / len(DONORS))
            # A shared zero or one gives the baseline solver a predictor with
            # exactly zero sample SD. Fit all other sets with the same solver.
            constant_indicator = (means == 0).all(axis=1) | (means == 1).all(axis=1)
            for i in np.flatnonzero(~constant_indicator.any(axis=1)):
                w[i] = fitted_weights(means[i].T, DONORS, 0)
            data = pool.data[members[:, :, None], INCOME, year_idx]
            synthetic = (w[:, None, :] @ data[:, 1:, :])[:, 0, :]
            out = (data[:, 0, :] - synthetic) * weights[np.ix_(targets[part], year_idx)]
            case_ids = np.asarray(cases)[np.arange(start, start + len(members)) % len(cases)]
            gaps[draw_ids[part, None], case_ids[:, None], relative] = out
    counts = np.isfinite(gaps).sum(axis=1)
    if not counts.min() or not (counts == counts[0]).all():
        raise ValueError("Bootstrap event-year availability is inconsistent with the schedules.")
    return gaps, counts[0]


def simulate(panel, destination, *, seed=2021, draws=500):
    destination = destination.resolve()
    if draws < 1 or seed < 0:
        raise ValueError("Draws must be positive and seed nonnegative.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"Choose a new or empty directory for the simulation: {destination}")
    pool, weights, schedules, slots = survey_inputs(panel)
    print(f"Simulating {draws} draws for {slots} carer schedules from {len(pool.ids)} respondents.", flush=True)
    assignments, multiplicity = assign_draws(pool, weights, schedules, slots, draws, seed)
    gaps, counts = fit_draws(pool, weights, schedules, assignments, multiplicity)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "draws"
        stage.mkdir()
        for i, outcomes in enumerate(gaps):
            values = pd.DataFrame(outcomes.T, index=pd.Index(YEARS, name="year"))
            values.to_csv(stage / f"w_diffs_ind_inc_deflated_hi_{i:03d}_mc.csv")
        years = np.empty(slots, dtype=int)
        mask = np.empty(slots, dtype=int)
        for (observed, onset), cases in schedules.items():
            years[cases] = onset
            mask[cases] = sum(1 << j for j in pool.year_index.get_indexer(observed))
        assignments_frame = pd.DataFrame({
            "draw": np.repeat(np.arange(draws), slots), "carer_slot": np.tile(np.arange(slots), draws),
            "respondent": pool.ids[assignments.ravel()], "assigned_onset": np.tile(years, draws),
            "survey_year_mask": np.tile(mask, draws),
        })
        assignments_frame.to_csv(stage / "assignments.csv.gz", index=False,
                                 compression={"method": "gzip", "mtime": 0})
        summary = {"seed": seed, "draws": draws, "templates": slots, "respondents": len(pool.ids),
                   "calendar_years": list(map(int, pool.year_index)), "event_year_counts": counts.tolist()}
        (stage / "simulation.json").write_text(json.dumps(summary, indent=2) + "\n")
        stage.replace(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="Fresh interviews.parquet from prepare_panel.py")
    parser.add_argument("--output-dir", type=Path, required=True, help="New private directory for the draws and assignments")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--draws", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(simulate(args.panel, args.output_dir, seed=args.seed, draws=args.draws)))


if __name__ == "__main__":
    main()
