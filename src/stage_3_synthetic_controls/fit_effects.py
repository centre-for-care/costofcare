"""Fit individual synthetic controls from the prepared UKHLS interview panel.

Run all tasks with --family all, or select one family at a time. The reference
build uses 50 within-carer donor draws for the baseline variances. Each carer's
random stream is determined by their survey identifier and --seed.
For S3, S4 and S8 the household outcome is gross income and eligibility requires
complete equivalised income histories. S5 and S6 use net personal and net
unequivalised household incomes. S19 fits gross labour income by employment
status before care with unpenalized weights and the common ten-record neighbour search. S20 fits equivalised net household income by employment
status at interview, including health and using an eight-year window on each
side of onset.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pysyncon import PenalizedSynth, Synth
from sklearn.neighbors import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared import NEIGHBOUR_RECORDS
from shared.paths import PROJECT_ROOT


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
FAMILIES = ("baseline", "sex", "ethnicity", "age", "pooled", "upper_hours",
            "setting", "employment", "health", "equivalised")
SERIES = ("treats", "synths", "diffs", "w_treats", "w_synths", "w_diffs")


@dataclass(frozen=True)
class Model:
    family: str
    outcome: str
    subgroup: str

    @property
    def primary(self):
        return self.family in ("baseline", "sex", "ethnicity", "age")

    @property
    def household_employment(self):
        return self.family == "employment" and self.outcome == HOUSEHOLD

    @property
    def source_outcome(self):
        if self.family == "setting":
            if self.outcome == INDIVIDUAL:
                return "ind_inc_net_deflated"
            if self.outcome == HOUSEHOLD:
                return NET_HOUSEHOLD
        if self.household_employment:
            return NET_EQUIVALISED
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
        if self.household_employment or (self.primary and self.outcome == HOUSEHOLD):
            return EQUIVALISED
        return self.outcome

    @property
    def window(self):
        return 8 if self.primary or self.family in ("health", "equivalised") else None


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
    """Select stable pre-care groups, or stratify observations by interview status for S20."""
    label = {"emp": "employed", "unemp": "unemployed", "semp": "self-employed"}[group]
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
    windows = set(pre.groupby("pidp").year.agg(frozenset))
    union = set().union(*windows)
    considered = controls.loc[controls.year.isin(union)]
    grouped = considered.groupby("pidp")
    # The preparation notebook reads the first row even when its status is missing.
    stable = grouped.employed_3.nunique().eq(1) & grouped.employed_3.first(skipna=False).eq(label)
    donor_years = considered.loc[considered.pidp.isin(stable.index[stable])].groupby("pidp").year.agg(frozenset)
    donors = [pid for pid, years in donor_years.items() if any(w <= years for w in windows)]
    return treated.loc[treated.pidp.isin(ids)], controls.loc[controls.pidp.isin(donors)]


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

    def __init__(self, controls, features):
        self.features = features
        wide = controls.dropna(subset=["year"]).set_index(["pidp", "year"])[features].unstack("year")
        years = sorted(wide.columns.get_level_values("year").unique())
        self.year_index = pd.Index(years)
        self.ids = wide.index.to_numpy()
        self.data = wide.reindex(columns=pd.MultiIndex.from_product([features, years])).to_numpy(
            dtype=float).reshape(len(wide), len(features), len(years))
        self.complete = np.isfinite(self.data).all(axis=1)

    @lru_cache(maxsize=64)
    def available(self, calendar_years):
        years = self.year_index.get_indexer(calendar_years)
        if (years < 0).any():
            return np.array([], dtype=int)
        return np.flatnonzero(self.complete[:, years].all(axis=1))

    @lru_cache(maxsize=24)
    def predictors(self, calendar_years, pre_years):
        ids = self.available(calendar_years)
        pos = self.year_index.get_indexer(pre_years)
        return self.data[ids[:, None, None], np.arange(len(self.features))[None, :, None],
                         pos[None, None, :]].reshape(len(ids), -1)

    def nearest(self, case, onset, window, limit):
        years = case.year.to_numpy(dtype=int)
        ids = self.available(tuple(years))
        if len(ids) < 2:
            return None
        eligible_years = np.ones(len(years), dtype=bool) if window is None else abs(years - onset) <= window
        pre = eligible_years & (years < onset)
        if not pre.any():
            return None
        data = case[self.features].to_numpy(dtype=float).T
        if not np.isfinite(data).all():
            return None
        calendar = self.year_index.get_indexer(years)
        x = self.predictors(tuple(years), tuple(years[pre]))
        target = data[:, pre].ravel()
        # Pysyncon's original KDTree includes the carer. Thus k=10 ordinarily
        # selects the carer and nine donors. Around exact ties its ordering matters.
        k = min(limit, len(ids))
        diff = x - target
        distances = np.einsum("ij,ij->i", diff, diff)
        threshold = np.partition(np.r_[0., distances], k - 1)[k - 1]
        nearby = np.flatnonzero(distances <= threshold)
        if len(nearby) + 1 != k:
            tree = KDTree(np.vstack([target, x]), leaf_size=30, metric="euclidean")
            selection = tree.query(target[None, :], k=k, return_distance=False)[0]
            if 0 not in selection:
                return None
            nearby = np.sort(selection[selection != 0] - 1)
        selected = self.data[ids[nearby]][:, :, calendar]
        values = np.concatenate([data[None, :, :], selected])
        return values[:, :, eligible_years], years[eligible_years] - onset


def fitted_weights(means, donors, treated):
    x0 = means[:, donors]
    x1 = means[:, treated]
    # A constant predictor has zero sample deviation in pysyncon's scaling.
    # The SLSQP fit returns its initial uniform weights in that case.
    if np.any(np.ptp(np.column_stack([x0, x1]), axis=1) == 0):
        return np.full(len(donors), 1 / len(donors))
    model = PenalizedSynth()
    f = pd.DataFrame(x0, columns=range(len(donors)))
    model.fit(X0=f, X1=pd.Series(x1, name="treated"), lambda_=0.01)
    return model.W


def fit_case(values, events, weight, target_index, placebo, draws, rng, *, unpenalized=False):
    n = len(values)
    donors = np.arange(1, n)
    means = values[:, :, events < 0].mean(axis=2).T
    y = values[:, target_index, :]
    def synthetic(treated, donors):
        if not unpenalized:
            return y[donors].T @ fitted_weights(means, donors, treated)
        if np.any(np.ptp(means[:, np.r_[donors, treated]], axis=1) == 0):
            # The unpenalized helper also retains its initial equal weights when
            # scaling a constant predictor. This avoids redundant nested iterations.
            return y[donors].T @ np.full(len(donors), 1 / len(donors))
        # Choose predictor weights to minimize the pre-care outcome prediction error.
        # This is the coauthor's S19 Synth call with the same predictor and outcome matrices.
        model = Synth()
        cols = range(len(donors))
        model.fit(X0=pd.DataFrame(means[:, donors], columns=cols),
                  X1=pd.Series(means[:, treated], name="treated"),
                  Z0=pd.DataFrame(y[donors][:, events < 0].T, columns=cols),
                  Z1=pd.Series(y[treated, events < 0], name="treated"))
        return y[donors].T @ model.W

    synth = synthetic(0, donors)
    treated = y[0]
    diff = treated - synth
    out = dict(zip(SERIES, (treated, synth, diff, treated*weight, synth*weight, diff*weight), strict=True))
    if draws:
        resamples = rng.choice(donors, size=(draws, len(donors)), replace=True)
        if np.any(np.ptp(means, axis=1) == 0):
            # A predictor constant across this matched set stays constant in
            # every resample. fitted_weights therefore returns uniform weights.
            uniform = np.full(len(donors), 1 / len(donors))
            draws_y = y[resamples].transpose(0, 2, 1) @ uniform
        else:
            draws_y = [synthetic(0, sample) for sample in resamples]
        out["boots_vars"] = np.var(draws_y, axis=0, ddof=1)
    if placebo:
        gaps = [y[t] - synthetic(t, np.delete(np.arange(n), t)) for t in range(n)]
        out["placebo_avs"] = np.mean(gaps, axis=0) * weight
    return out


def write_fits(destination, outcome, suffix, records):
    if not records:
        raise ValueError(f"No estimable cases for {outcome} {suffix}")
    destination.mkdir(parents=True, exist_ok=True)
    for key in records[0][2]:
        items = {pid: pd.Series(values[key], index=event) for pid, event, values in records}
        frame = pd.DataFrame(items).sort_index().rename_axis("year")
        if key not in ("treats", "w_treats"):
            frame.columns = range(frame.shape[1])
        if key == "boots_vars":
            frame = frame.mean(axis=1).to_frame(0)
        frame.to_csv(destination / f"{key}_{outcome}_{suffix}.csv")


def fit_model(data, model, output, seed, draws, *, employment_by_interview=False):
    treated, controls, bands = select_panel(data, model)
    if treated.empty or controls.empty:
        raise ValueError(f"No eligible carer/donor cohort for {model.family}, {model.source_outcome}."
                         " Check complete outcome histories and care-onset and donor eligibility.")
    omit = {"sex": {"sex_recoded"}, "ethnicity": {"asian", "black", "mixed", "other"}}.get(model.family, set())
    individual_employment = model.family == "employment" and model.outcome == INDIVIDUAL
    if individual_employment:
        omit = {"employed_num"}
    employment_by_interview = employment_by_interview or model.household_employment
    predictors = [p for p in PREDICTORS if p not in omit]
    if model.family == "health" or employment_by_interview:
        predictors.append("health")
    window = 8 if employment_by_interview or individual_employment else model.window
    features = sorted([model.source_outcome, *predictors])
    target_index = features.index(model.source_outcome)
    records = {}
    by_employment_band = ("high", "low") if model.family == "employment" else (None,)
    for employment_band in by_employment_band:
        cases, donor_rows = treated, controls
        if employment_band:
            cases = cases.loc[cases.pidp.isin(bands.index[bands.eq(employment_band)])]
            cases, donor_rows = employment_cohorts(cases, controls, model.subgroup, by_interview=employment_by_interview)
        pool = DonorPanel(donor_rows, features)
        for i,(pid, case) in enumerate(cases.groupby("pidp", sort=False)):
            case = case.dropna(subset=["year"]).sort_values("year")
            if len(case) < 5:
                continue
            onset = int(case.year_treated.iloc[0])
            selection = pool.nearest(case, onset, window, NEIGHBOUR_RECORDS)
            if selection is None:
                continue
            values, events = selection
            weight = case.set_index("year").weight_yearx.reindex(events+onset).to_numpy(dtype=float)
            baseline = model.family == "baseline"
            out = fit_case(values, events, weight, target_index, baseline and model.outcome != SHARE,
                           draws if baseline or individual_employment else 0,
                           np.random.default_rng(np.random.SeedSequence([seed, int(pid)])),
                           unpenalized=individual_employment)
            suffix = bands.loc[pid] + ("_" + model.subgroup if model.subgroup else "")
            records.setdefault(suffix, []).append((pid, events, out))
            if baseline and model.outcome != SHARE:
                for n in (3, 5):
                    consecutive = case.loc[case.year >= onset, "treated"].head(n)
                    if len(consecutive)==n and consecutive.eq(1).all():
                        records.setdefault(suffix + f"{n}pt", []).append((pid, events, {k:out[k] for k in SERIES}))
        pool.available.cache_clear()
        pool.predictors.cache_clear()
    if not records:
        raise ValueError(f"No estimable {model.family} cases for {model.source_outcome} {model.subgroup}."
                         " Check the source outcome and cohort coverage.")
    dest = output / ("primary" if model.primary else "additional")
    for suffix, cases in records.items():
        write_fits(dest, model.outcome_label, suffix, cases)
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
                             "current employment status, include health and fit within eight years of onset "
                             "as in S20. Writes to a separate by-interview subdirectory.")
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
    elif any(m.household_employment for m in selected):
        base_outcome, transformed_outcome = NET_HOUSEHOLD, NET_EQUIVALISED
        equivalise = True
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
               "aidhh_recoded", "aidxhh_recoded", "employed_3", "health", *PREDICTORS, *input_outcomes,
               *eligibility_fields}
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
