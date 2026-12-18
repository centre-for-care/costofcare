"""Fit individual synthetic controls from the prepared UKHLS interview panel.

Run all tasks with --family all, or select one family at a time. The reference
build uses 50 within-carer donor draws for the baseline variances. Each carer's
random stream is determined by their survey identifier and --seed.
Every model ranks donors and fits weights using observed event years -8 to -1.
For S3, S4 and S8 the household outcome is gross income and eligibility requires
complete equivalised income histories. S5 and S6 use gross labour income and gross
unequivalised household income. S19 and S20 group carers using their three
latest pre-care interviews. Donors must qualify in those same survey years.
S19 fits gross labour income. S20 fits gross unequivalised household income.
Both omit employment and long-term illness from the distance calculation
and use baseline penalised weights with up to nine donors.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
from typing import ClassVar

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import NEIGHBOUR_RECORDS
from shared.paths import PROJECT_ROOT
from stage_3_synthetic_controls.isc_lib import SERIES, fit_case, fitted_weights, nearest_controls


INDIVIDUAL = "ind_inc_deflated"
HOUSEHOLD = "hh_inc_deflated_raw"
EQUIVALISED = "hh_inc_deflated"
SHARE = "inc_share"
NET_HOUSEHOLD = "hh_inc_net_deflated"
NET_EQUIVALISED = "hh_inc_net_oecd_deflated"
# Diagnostic names distinguish these files from the fitted outcome matrices.
HOUSEHOLD_VARIANTS = {
    "gross": (HOUSEHOLD, "hh_inc_gross_deflated"),
    "net": (NET_HOUSEHOLD, NET_HOUSEHOLD),
    "gross-oecd": (HOUSEHOLD, "hh_inc_gross_oecd_deflated"),
    "net-oecd": (NET_HOUSEHOLD, NET_EQUIVALISED),
}
PREDICTORS = ("dvage", "mastat_recoded", "sex_recoded", "employed_num", "hhsize",
              "asian", "black", "mixed", "other", "low", "middle")
FOUR_BANDS = {"0-4": "li", "5-19": "mli", "20-49": "mhi", "50+": "hi"}
EMPLOYMENT_LABELS = {"emp": "employed", "unemp": "unemployed", "semp": "self-employed"}
FAMILIES = ("baseline", "sex", "ethnicity", "age", "pooled", "upper_hours",
            "setting", "employment", "health", "equivalised")


@dataclass(frozen=True)
class Model:
    family: str
    outcome: str
    subgroup: str
    window: ClassVar[int] = 8

    @property
    def primary(self):
        return self.family in ("baseline", "sex", "ethnicity", "age")

    @property
    def household_employment(self):
        # Diagnostic household variants use their own outcome names but the same S20 matching rule.
        return self.family == "employment" and self.outcome != INDIVIDUAL

    @property
    def labour_employment(self):
        return self.family == "employment" and self.outcome == INDIVIDUAL

    @property
    def source_outcome(self):
        return self.outcome

    @property
    def household_eligibility_field(self):
        if self.outcome == HOUSEHOLD:
            if self.family in ("pooled", "upper_hours", "health"):
                return EQUIVALISED
            if self.family == "setting":
                return "ieqmoecd_dv"
        return None

    @property
    def outcome_label(self):
        if self.outcome == HOUSEHOLD and (self.primary or self.household_employment):
            return EQUIVALISED
        return self.outcome


def models():
    groups = {"baseline": [""], "sex": ["f", "m"], "ethnicity": ["w", "nw"],
              "age": ["25", "25-64", "65"], "pooled": [""], "upper_hours": [""],
              "setting": ["hhc", "xhhc"], "employment": ["emp", "semp", "unemp"],
              "health": [""], "equivalised": [""]}
    for family, labels in groups.items():
        outcomes = (INDIVIDUAL, HOUSEHOLD, SHARE) if family == "baseline" else (INDIVIDUAL, HOUSEHOLD)
        if family == "equivalised":
            outcomes = (EQUIVALISED,)
        for outcome in outcomes:
            for label in labels:
                yield Model(family, outcome, label)


def employment_cohorts(treated, controls, group, *, by_interview=False):
    """Classify carers here. Donor eligibility depends on each carer's interview years."""
    label = EMPLOYMENT_LABELS[group]
    if by_interview:
        return treated.loc[treated.employed_3.eq(label)], controls.loc[controls.employed_3.eq(label)]
    pre = treated.loc[treated.reindex_year.lt(0)].sort_values(
        ["pidp", "reindex_year"], ascending=[True, False]
    ).groupby("pidp", sort=False).head(3)
    grouped = pre.groupby("pidp", sort=False)
    # Earlier missing statuses are allowed when recorded statuses agree and
    # the latest pre-care interview supplies the classification below.
    stable = grouped.size().eq(3) & grouped.employed_3.nunique().eq(1)
    pre = pre.loc[pre.pidp.isin(stable.index[stable])]
    last_pre = pre.drop_duplicates("pidp")
    ids = last_pre.loc[last_pre.employed_3.eq(label), "pidp"]
    return treated.loc[treated.pidp.isin(ids)], controls


def select_panel(data, model):
    observed = data[model.source_outcome].notna()
    eligibility_field = model.household_eligibility_field
    if eligibility_field == "ieqmoecd_dv":
        observed &= data[eligibility_field].gt(0).fillna(False)
    elif eligibility_field is not None:
        observed &= data[eligibility_field].notna()
    present = observed.groupby(data.pidp).all()
    eligible = data.loc[data.pidp.isin(present.index[present])]
    treated = eligible.loc[eligible.ever_treated.eq(1) & eligible.year_treat_reindex.ge(3)]
    controls = eligible.loc[eligible.ever_treated.eq(0)]
    onset = treated.loc[treated.year.eq(treated.year_treated)].drop_duplicates("pidp").set_index("pidp")
    band = onset.aidhrs_recoded_4.map(FOUR_BANDS)
    if model.family == "upper_hours":
        band = onset.aidhrs_recoded_5.map({"50-99": "50_99", "100+": "100_plus"})
    elif model.family in ("baseline", "health", "equivalised"):
        if model.family == "health":
            band = band + "_h"
        elif model.family == "equivalised":
            band = band + "_eq"
    else:
        band = band.map({"li": "low", "mli": "low", "mhi": "high", "hi": "high"})
    treated = treated.loc[treated.pidp.isin(band.dropna().index)]
    if model.family in ("sex", "ethnicity", "age"):
        def select(frame):
            group = model.subgroup
            if model.family == "sex":
                keep = frame.sex_recoded.eq(int(group == "m"))
            elif model.family == "ethnicity":
                keep = frame.ethn_5.eq("white") if group == "w" else frame.ethn_5.ne("white").fillna(True)
            elif group == "25":
                keep = frame.dvage.lt(25)
            elif group == "65":
                keep = frame.dvage.gt(65)
            else:
                keep = frame.dvage.between(25, 65)
            return frame.loc[keep]
        treated, controls = select(treated), select(controls)
    if model.family == "setting":
        inside, outside = onset.aidhh_recoded.eq("yes"), onset.aidxhh_recoded.eq("yes")
        keep = inside & onset.aidxhh_recoded.eq("no") if model.subgroup == "hhc" else outside & onset.aidhh_recoded.eq("no")
        treated = treated.loc[treated.pidp.isin(onset.index[keep])]
    return treated, controls, band


class DonorPanel:
    """Calendar-year donor matrices reused by carers observed in the same waves."""

    def __init__(self, controls, features, *, employment_group=None):
        self.features = features
        interviews = controls.dropna(subset=["year"]).set_index(["pidp", "year"])
        wide = interviews[features].unstack("year")
        years = sorted(wide.columns.get_level_values("year").unique())
        self.year_index = pd.Index(years)
        self.ids = wide.index.to_numpy()
        self.data = wide.reindex(columns=pd.MultiIndex.from_product([features, years])).to_numpy(
            dtype=float).reshape(len(wide), len(features), len(years))
        self.complete = np.isfinite(self.data).all(axis=1)
        self.status_matches = None
        if employment_group is not None:
            status = interviews.employed_3.unstack("year").reindex(index=wide.index, columns=self.year_index)
            self.status_matches = status.eq(EMPLOYMENT_LABELS[employment_group]).fillna(False).to_numpy(dtype=bool)
            self.status_compatible = self.status_matches | status.isna().to_numpy()

    @lru_cache(maxsize=64)
    def available(self, calendar_years, employment_years=()):
        years = self.year_index.get_indexer(calendar_years)
        if (years < 0).any():
            return np.array([], dtype=int)
        eligible = self.complete[:, years].all(axis=1)
        if self.status_matches is not None:
            # As for carers, the latest status must match. Earlier missing statuses are allowed.
            if len(employment_years) != 3 or not set(employment_years).issubset(calendar_years):
                raise ValueError("Employment matching requires three of the carer's interview years")
            first, second, last = self.year_index.get_indexer(employment_years)
            eligible &= (self.status_matches[:, last] & self.status_compatible[:, first]
                         & self.status_compatible[:, second])
        return np.flatnonzero(eligible)

    @lru_cache(maxsize=24)
    def predictors(self, calendar_years, pre_years, employment_years=()):
        ids = self.available(calendar_years, employment_years)
        pos = self.year_index.get_indexer(pre_years)
        return self.data[ids[:, None, None], np.arange(len(self.features))[None, :, None],
                         pos[None, None, :]].reshape(len(ids), -1)

    def nearest(self, case, onset, window, limit):
        years = case.year.to_numpy(dtype=int)
        # Classify both sides on the same three interviews, before applying the fitting window.
        employment_years = ()
        if self.status_matches is not None:
            employment_years = tuple(years[years < onset][-3:])
            if len(employment_years) < 3:
                return None
        ids = self.available(tuple(years), employment_years)
        if len(ids) < 2:
            return None
        # Check donor coverage over the full history, then restrict matching and fitting.
        eligible_years = abs(years - onset) <= window
        pre = eligible_years & (years < onset)
        if not pre.any():
            return None
        data = case[self.features].to_numpy(dtype=float).T
        if not np.isfinite(data).all():
            return None
        calendar = self.year_index.get_indexer(years)
        x = self.predictors(tuple(years), tuple(years[pre]), employment_years)
        target = data[:, pre].ravel()
        nearby = nearest_controls(x, target, limit)
        if nearby is None:
            return None
        selected = self.data[ids[nearby]][:, :, calendar]
        values = np.concatenate([data[None, :, :], selected])
        return values[:, :, eligible_years], years[eligible_years] - onset


def write_fits(destination, outcome, suffix, records, *, weight_totals=None):
    if not records:
        raise ValueError(f"No estimable cases for {outcome} {suffix}")
    destination.mkdir(parents=True, exist_ok=True)
    for key in records[0][2]:
        items = {pid: pd.Series(values[key], index=event) for pid, event, values in records}
        frame = pd.DataFrame(items).sort_index().rename_axis("year")
        # Keep the raw case histories, including zero-weight interviews. A weighted
        # group-year is unavailable only when its total survey weight is not positive.
        if weight_totals is not None and key in ("w_treats", "w_synths", "w_diffs"):
            supported = pd.Series(weight_totals).reindex(frame.index).gt(0)
            frame.loc[~supported] = np.nan
        if key not in ("treats", "w_treats"):
            frame.columns = range(frame.shape[1])
        if key == "boots_vars":
            frame = frame.mean(axis=1).to_frame(0)
        frame.to_csv(destination / f"{key}_{outcome}_{suffix}.csv")


def robustness_samples(case, onset, events):
    """Count fitted pre-care time points separately from care reports at and after onset."""
    # The fit has one event per usable interview in the estimation window.
    # All observed negative event times count, including those separated by gaps.
    pre_count = np.count_nonzero(events < 0)
    care = case.loc[case.year.ge(onset), "treated"]
    for n in (3, 5):
        if pre_count >= n:
            yield f"_pre{n}", ("treats", "w_diffs")
        # S21/S22 require successive positive reports starting with onset.
        if len(care) >= n and care.iloc[:n].eq(1).all():
            yield f"{n}pt", SERIES


def fit_model(data, model, output, seed, draws, *, employment_by_interview=False):
    treated, controls, bands = select_panel(data, model)
    if treated.empty or controls.empty:
        raise ValueError(f"No eligible carer/donor cohort for {model.family}, {model.source_outcome}."
                         " Check complete outcome histories and care-onset and donor eligibility.")
    omit = {"sex": {"sex_recoded"}, "ethnicity": {"asian", "black", "mixed", "other"}}.get(model.family, set())
    # Employment defines the strata. A redundant constant predictor would
    # force the solver to return uniform weights in otherwise variable groups.
    if model.family == "employment":
        omit = {"employed_num"}
    predictors = [p for p in PREDICTORS if p not in omit]
    # Only S8 and the historical interview-level diagnostic match on illness.
    if model.family == "health" or employment_by_interview:
        predictors.append("health")
    features = sorted([model.source_outcome, *predictors])
    target_index = features.index(model.source_outcome)
    records = {}
    weight_totals = {}

    def add_case(group, pid, events, series, survey_weights=None):
        records.setdefault(group, []).append((pid, events, series))
        if survey_weights is not None:
            totals = weight_totals.setdefault(group, Counter())
            totals.update({t: w for t, w in zip(events, survey_weights, strict=True) if np.isfinite(w)})

    employment_group = None
    if model.family == "employment":
        treated, controls = employment_cohorts(treated, controls, model.subgroup, by_interview=employment_by_interview)
        if not employment_by_interview:
            employment_group = model.subgroup
    pool = DonorPanel(controls, features, employment_group=employment_group)
    for pid, case in treated.groupby("pidp", sort=False):
        case = case.dropna(subset=["year"]).sort_values("year")
        if len(case) < 5:
            continue
        onset = int(case.year_treated.iloc[0])
        selection = pool.nearest(case, onset, model.window, NEIGHBOUR_RECORDS)
        if selection is None:
            continue
        values, events = selection
        weight = case.set_index("year").weight_yearx.reindex(events+onset).to_numpy(dtype=float)
        baseline = model.family == "baseline"
        out = fit_case(values, events, weight, target_index, baseline and model.outcome != SHARE,
                       draws if baseline or model.labour_employment else 0,
                       np.random.default_rng(np.random.SeedSequence([seed, int(pid)])))
        if baseline and draws:
            # Figures 3–4 use w_diffs for both components. The interview weight
            # is fixed across donor draws, so Var(w * gap) = w² * Var(gap).
            out["boots_vars"] = np.square(weight) * out["boots_vars"]
        suffix = bands.loc[pid] + ("_" + model.subgroup if model.subgroup else "")
        add_case(suffix, pid, events, out, weight if model.family == "age" else None)
        if baseline and model.outcome != SHARE:
            for restriction, keys in robustness_samples(case, onset, events):
                # Duration groups can lose all positive weight at an early event year (S22b).
                add_case(suffix + restriction, pid, events, {k: out[k] for k in keys}, weight)
    pool.available.cache_clear()
    pool.predictors.cache_clear()
    if not records:
        raise ValueError(f"No estimable {model.family} cases for {model.source_outcome} {model.subgroup}."
                         " Check the source outcome and cohort coverage.")
    dest = output / ("primary" if model.primary else "additional")
    for suffix, cases in records.items():
        write_fits(dest, model.outcome_label, suffix, cases, weight_totals=weight_totals.get(suffix))
    return {key: len(v) for key,v in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--panel", type=Path, help="Defaults to data/prepared/interviews.parquet under --root")
    parser.add_argument("--output-dir", type=Path, help="Defaults to outputs/refit/estimates under --root")
    parser.add_argument("--family", choices=(*FAMILIES, "all"), default="all")
    parser.add_argument("--outcome", choices=(INDIVIDUAL, HOUSEHOLD, SHARE, EQUIVALISED))
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--household-variant", choices=HOUSEHOLD_VARIANTS,
                        help="Diagnostic household refit for --family setting (S5/S6) or employment (S20). "
                             "Gross/net use separately CPIH-deflated and trimmed fihhmngrs_dv/fihhmnnet1_dv. "
                             "The OECD variants divide afterwards by positive ieqmoecd_dv without a second trim. "
                             "Writes under household-variants/FAMILY/VARIANT/ within the output directory.")
    parser.add_argument("--employment-by-interview", action="store_true",
                        help="For a household employment variant, group carer and donor interviews by their "
                             "current employment status, include health and fit within eight years of onset. "
                             "Writes to a separate by-interview subdirectory.")
    parser.add_argument("--donor-draws", type=int, choices=(0,50), default=50,
                        help="Use 0 for point estimates and placebos only, or 50 for newly seeded donor variance estimates")
    args = parser.parse_args()
    panel = args.panel or args.root / "data/prepared/interviews.parquet"
    selected = [m for m in models() if args.family in ("all", m.family) and args.outcome in (None, m.outcome)]
    if not selected:
        parser.error("No such family/outcome combination")
    variant = args.household_variant
    if args.employment_by_interview and (args.family != "employment" or not variant):
        parser.error("--employment-by-interview requires --family employment and --household-variant.")
    transformed_outcome = None
    if variant:
        if args.family not in ("setting", "employment") or args.outcome not in (None, HOUSEHOLD):
            parser.error("--household-variant requires --family setting or employment and selects household income.")
        base_outcome, transformed_outcome = HOUSEHOLD_VARIANTS[variant]
        equivalise = variant.endswith("-oecd")
        selected = [Model(m.family, transformed_outcome, m.subgroup) for m in selected if m.outcome == HOUSEHOLD]
    outcomes = {m.source_outcome for m in selected}
    input_outcomes = outcomes.copy()
    if transformed_outcome:
        import pyarrow.parquet as pq

        ingredients = {base_outcome, "ieqmoecd_dv"} if equivalise else {base_outcome}
        input_outcomes.discard(transformed_outcome)
        input_outcomes.update(ingredients)
        absent = ingredients.difference(pq.read_schema(panel).names)
        if absent:
            parser.error(f"{transformed_outcome} requires prepared panel fields {', '.join(sorted(absent))}. "
                         "Rebuild the panel with the matching gross/net survey income and OECD scale for an OECD variant.")
    eligibility_fields = {m.household_eligibility_field for m in selected if m.household_eligibility_field}
    columns = {"pidp", "year", "year_treated", "year_treat_reindex", "ever_treated", "treated",
               "reindex", "weight_yearx", "aidhrs_recoded_4", "aidhrs_recoded_5", "ethn_5",
               "aidhh_recoded", "aidxhh_recoded", "employed_3", *PREDICTORS, *input_outcomes,
               *eligibility_fields}
    if args.employment_by_interview or any(m.family == "health" for m in selected):
        columns.add("health")
    data = pd.read_parquet(panel, columns=sorted(columns)).rename(columns={"reindex": "reindex_year"})
    if transformed_outcome:
        nominal_field = "fihhmnnet1_dv" if base_outcome == NET_HOUSEHOLD else "fihhmngrs_dv"
        values = pd.to_numeric(data[base_outcome], errors="raise")
        if equivalise:
            scale = pd.to_numeric(data["ieqmoecd_dv"], errors="raise")
            values = values.div(scale.where(scale.gt(0)))
        if not values.notna().any():
            needed = nominal_field + (" and a positive ieqmoecd_dv in the same interview" if equivalise else "")
            parser.error(f"No observed values for {transformed_outcome} in {panel}; requires {needed}. No estimates were written.")
        data[transformed_outcome] = values
    unavailable = sorted(outcome for outcome in outcomes if not data[outcome].notna().any())
    if unavailable:
        message = f"No observed values for {', '.join(unavailable)} in {panel}."
        if EQUIVALISED in unavailable:
            message += (" OECD-equivalised household income requires the UKHLS household gross income"
                        " (fihhmngrs_dv) and modified OECD scale (ieqmoecd_dv) in the household waves"
                        " or in the supplied household extract.")
        parser.error(message + " No estimates were written.")
    data["pidp"] = pd.to_numeric(data.pidp, errors="raise")
    if data.dropna(subset=["year"]).duplicated(["pidp","year"]).any():
        raise ValueError("Each UKHLS participant must occur once per survey year")
    # The original CSVs were written in string-ID order and re-read as numeric IDs.
    data = data.assign(pid_order=data.pidp.astype(str)).sort_values(["pid_order","year"]).drop(columns="pid_order")
    destination = args.output_dir or args.root / "outputs/refit/estimates"
    if variant:
        destination = destination / "household-variants" / args.family / variant
        if args.employment_by_interview:
            destination = destination / "by-interview"
    for m in selected:
        print(m, fit_model(data, m, destination, args.seed, args.donor_draws,
                           employment_by_interview=args.employment_by_interview), flush=True)


if __name__ == "__main__":
    main()
