"""Check numerical results from the survey, fitted models, simulations and summary tables."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import PROJECT_ROOT
from shared import NEIGHBOUR_RECORDS
from stage_3_synthetic_controls.fit_effects import DonorPanel, HOUSEHOLD, INDIVIDUAL, Model, PREDICTORS, select_panel
from stage_3_synthetic_controls.isc_weights import _scale_predictors


def table_stem(number):
    return f"si_table_{number[1:]}" if number.startswith("S") else f"table_{number}"


BANDS = ["low", "medium_low", "medium_high", "high"]
EMPLOYMENT_GROUPS = ["high_unemp", "low_unemp", "high_semp", "low_semp", "high_emp", "low_emp"]


def record(rows, source, claim, observed, supported=True):
    rows.append({"source": source, "claim": claim, "observed": str(observed),
                 "status": "supported" if supported else "contradicted"})


def event_checks(tables, rows):
    files = ["effect_estimates", "S5_estimates", "S6_estimates", "S8_estimates",
             "S9_estimates", "S11_estimates", "S19_estimates", "S20_estimates"]
    effects = pd.concat([pd.read_csv(tables / f"{name}.csv") for name in files])
    equi = pd.read_csv(tables / "equivalised_household_income_estimates.csv")
    equi = equi.rename(columns={"weekly_care_hours": "group", "carers": "n", "att_gbp_per_month": "estimate"})
    effects = pd.concat([effects, equi.assign(figure="S7", outcome="hh")])
    effects["outcome"] = effects.outcome.replace({"ind_inc_deflated": "ind", "hh_inc_deflated": "hh"})
    indexed = effects.set_index(["figure", "outcome", "group", "event_year"], verify_integrity=True)
    # Expected signed effects, with optional confidence limits and numbers of contributing carers.
    claims = {
        ("3", "ind", "hi"): {2: (-166,), 3: (-154,), 4: (-192,), 5: (-148,), 6: (-190,)},
        ("3", "ind", "li"): {2: (-33,), 4: (-33,)}, ("3", "ind", "mli"): {4: (-139,)},
        ("3", "hh", "hi"): {2: (-100,), 4: (-324,)},
        ("4", "inc_share", "hi"): {2: (-4.8,), 4: (-4.9,)},
        ("S7", "hh", "50+"): {3: (-105, -162, -45)}, ("S7", "hh", "20–49"): {3: (-54,)},
        ("S7", "hh", "5–19"): {3: (-37,)}, ("S7", "hh", "0–4"): {3: (-2,)},
        ("S8", "ind", "hi_h"): {3: (-159,)},
        ("S9", "ind", "high_m"): {3: (-146, -288, 6)}, ("S9", "ind", "high_f"): {3: (-105, -160, -52)},
        ("S11", "ind", "high_nw"): {3: (-77, -196, 15)}, ("S11", "ind", "low_nw"): {3: (-38, -85, 5)},
        ("S13", "ind", "high_25"): {2: (-502, -785, -246)},
        ("S13", "hh", "high_25"): {3: (-484,)}, ("S13", "ind", "high_25-64"): {5: (-170,)},
        ("S13", "hh", "high_25-64"): {5: (-297,)}, ("S13", "hh", "high_65"): {3: (-145, -253, -44)},
        ("S15", "ind", "hi_pre3"): {2: (-170, -273, -83, 275), 3: (-156, -261, -49, 226)},
        ("S16", "ind", "hi_pre5"): {2: (-124, -216, -24, 155), 3: (-101, -238, 56, 120)},
        ("S15", "hh", "hi_pre3"): {2: (-142, -300, 13, 278)},
        ("S16", "hh", "hi_pre5"): {2: (-65, -244, 124, 157)},
        ("S21", "ind", "hi3pt"): {2: (-224,)}, ("S21", "ind", "li3pt"): {2: (-123,)},
        ("S22", "ind", "hi5pt"): {2: (-372,)}, ("S22", "ind", "li5pt"): {2: (-179,)},
        ("S22", "hh", "li5pt"): {2: (-246, -419, -70)},
        ("S19", "ind", "high_unemp"): {6: (-220, -476, -28, 93)},
        ("S19", "ind", "low_unemp"): {6: (-63, -115, -14, 548)},
        ("S19", "ind", "high_emp"): {6: (-24, -285, 282, 60)},
        ("S19", "ind", "low_emp"): {6: (-211, -291, -130, 815)},
        ("S19", "ind", "high_semp"): {0: (-278, -617, -11, 17), 3: (-264, -512, -5, 8)},
        ("S19", "ind", "low_semp"): {-2: (77, 12, 152, 241), 6: (-123, -338, 120, 68)},
        ("S20", HOUSEHOLD, "high_emp"): {6: (-592, -1504, 51, 59)},
        ("S20", HOUSEHOLD, "low_emp"): {6: (-337, -474, -198, 812)},
    }
    for (fig, outcome, group), years in claims.items():
        for year, expected in years.items():
            row = indexed.loc[fig, outcome, group, year]
            values = tuple(pd.to_numeric(row[["estimate", "low_ci", "high_ci", "n"]].iloc[:len(expected)]).round(
                1 if outcome == "inc_share" else 0))
            record(rows, f"Figure {fig}", f"{outcome} {group}, year {year}: {expected}", values, values == expected)

    # Check selected seeded bounds to the penny.
    for figure, outcome, group, year, expected in [
        ("S19", "ind", "high_emp", 6, (-285.45, 281.84)),
        ("S19", "ind", "high_semp", 3, (-511.50, -5.43)),
        ("S19", "ind", "high_semp", 0, (-617.23, -11.13)),
        ("S19", "ind", "low_semp", 6, (-337.61, 119.93)),
        ("S19", "ind", "low_semp", -2, (11.63, 151.61)),
        ("S19", "ind", "low_unemp", -3, (1.62, 13.61)),
        ("S20", HOUSEHOLD, "high_unemp", 1, (-29.55, 174.30)),
    ]:
        bounds = indexed.loc[(figure, outcome, group, year), ["low_ci", "high_ci"]]
        actual = tuple(pd.to_numeric(bounds).round(2))
        record(rows, f"Figure {figure}", f"{group}, year {year}, seeded 95% interval",
               actual, actual == expected)
    low_unemp = effects.query("figure == 'S19' and group == 'low_unemp'").set_index("event_year").sort_index()
    below = low_unemp.index[low_unemp.high_ci.lt(0)].tolist()
    above = low_unemp.index[low_unemp.low_ci.gt(0)].tolist()
    record(rows, "Figure S19", "Previously non-employed, under 20 hours: intervals below and above zero",
           (below, above), below == [2, 3, 5, 6] and above == [-3, -2, -1])

    # Historical file names do not always identify the income measured. Check the
    # panel-level definitions that accompany the plotted estimates.
    for figure, outcome, timing in [
        ("S19", "ind", "last_three_pre_care_interviews"),
        ("S20", HOUSEHOLD, "last_three_pre_care_interviews"),
    ]:
        subset = effects.loc[effects.figure.eq(figure)]
        labels = subset[["outcome", "employment_timing"]].drop_duplicates()
        observed = list(labels.itertuples(index=False, name=None))
        record(rows, f"Figure {figure}", "Income definition and timing of employment classification",
               observed, observed == [(outcome, timing)])
        panels = subset.sort_values(["panel", "event_year"])
        expected = [(letter, group, year) for letter, group in zip("abcdef", EMPLOYMENT_GROUPS, strict=True)
                    for year in range(-3, 7)]
        actual = list(panels[["panel", "group", "event_year"]].itertuples(index=False, name=None))
        record(rows, f"Figure {figure}", "All six employment panels use the intended groups and years −3 through +6",
               panels.groupby(["panel", "group"]).size().to_dict(), actual == expected)

    def check(fig, label, expression, expected_hits, expected_rows):
        selection = effects.loc[effects.figure.eq(fig)].query(expression)
        hits = int(selection.low_ci.le(0).mul(selection.high_ci.ge(0)).sum())
        record(rows, f"Figure {fig}", label, f"{hits}/{len(selection)} intervals include zero",
               (hits, len(selection)) == (expected_hits, expected_rows))

    check("3", "Four pre-onset individual intervals include zero", "outcome == 'ind' and event_year == -1", 4, 4)
    check("3", "At onset the three higher groups exclude zero", "outcome == 'ind' and group != 'li' and event_year == 0", 0, 3)
    check("3", "All medium-high individual intervals exclude zero", "outcome == 'ind' and group == 'mhi' and event_year >= 0", 0, 7)
    check("3", "High household year two includes zero", "outcome == 'hh' and group == 'hi' and event_year == 2", 1, 1)
    check("3", "High household year four excludes zero", "outcome == 'hh' and group == 'hi' and event_year == 4", 0, 1)
    check("4", "High income-share year six includes zero", "group == 'hi' and event_year == 6", 1, 1)
    check("S7", "Three lower bands include zero", "group != '50+' and event_year == 3", 3, 3)
    check("S13", "Low intensity, age 25–65, both exclude zero", "group == 'low_25-64' and event_year == 3", 0, 2)
    check("S13", "Low intensity, youngest and oldest, both include zero", "group in ['low_25','low_65'] and event_year == 3", 4, 4)
    check("S13", "High intensity, oldest, all post-onset individual intervals include zero", "outcome == 'ind' and group == 'high_65' and event_year >= 0", 7, 7)
    check("S13", "High intensity, youngest, household year three includes zero", "outcome == 'hh' and group == 'high_25' and event_year == 3", 1, 1)
    check("S15", "50+ hours, year two household interval includes zero", "panel == 'e' and event_year == 2", 1, 1)
    check("S16", "50+ hours, year two household interval includes zero", "panel == 'e' and event_year == 2", 1, 1)
    check("S19", "Previously employed, 20+ hours: interval excludes zero at onset",
          "group == 'high_emp' and event_year == 0", 0, 1)
    check("S19", "Previously employed, 20+ hours: all six follow-up intervals include zero",
          "group == 'high_emp' and event_year > 0", 6, 6)
    check("S20", "Previously employed, 20+ hours: year six interval includes zero",
          "group == 'high_emp' and event_year == 6", 1, 1)
    check("S21", "Three-report household intervals all include zero in year two", "outcome == 'hh' and event_year == 2", 4, 4)
    check("S22", "Five-report household intervals include zero except the low group in year two", "outcome == 'hh' and group != 'li5pt' and event_year == 2", 3, 3)
    for figure, expected_count in [("3", 120), ("4", 60)]:
        baseline = effects.loc[effects.figure.eq(figure)]
        overlap = baseline.low_ci.le(baseline.vb_high_ci) & baseline.high_ci.ge(baseline.vb_low_ci)
        record(rows, f"Figure {figure}", "Across-carer intervals overlap the Vagni–Breen bands at each event year",
               f"{int(overlap.sum())}/{len(baseline)}", len(baseline) == expected_count and overlap.all())
        primary_zero = baseline.low_ci.le(0) & baseline.high_ci.ge(0)
        grey_zero = baseline.vb_low_ci.le(0) & baseline.vb_high_ci.ge(0)
        different = baseline.loc[primary_zero != grey_zero, ["panel", "event_year"]]
        observed = sorted(different.itertuples(index=False, name=None))
        expected = [("b", -3), ("b", 6)] if figure == "3" else [("b", 4), ("c", 1), ("d", -4)]
        record(rows, f"Figure {figure}", "Panel-years where only the grey interval includes zero",
               observed, observed == expected and not (primary_zero & ~grey_zero).any())
    for fig, label, query, direction, n in [
        ("3", "Onset gaps for 5+ hours are below zero", "outcome == 'ind' and group != 'li' and event_year == 0", "high_ci < 0", 3),
        ("3", "High-intensity individual gap below zero throughout", "outcome == 'ind' and group == 'hi' and event_year >= 0", "estimate < 0", 7),
        ("3", "Medium-high individual intervals below zero throughout", "outcome == 'ind' and group == 'mhi' and event_year >= 0", "high_ci < 0", 7),
        ("4", "Highest group's year-six income share lower", "group == 'hi' and event_year == 6", "estimate < 0", 1),
        ("S11", "All four individual ethnicity groups lower in year three", "outcome == 'ind' and event_year == 3", "estimate < 0", 4),
        ("S15", "50+ hours, labour income below synthetic from onset", "panel == 'a' and event_year >= 0", "estimate < 0", 7),
        ("S16", "50+ hours, labour income below synthetic from onset", "panel == 'a' and event_year >= 0", "estimate < 0", 7),
        ("S16", "Year six has 17 observations in each 20+ hour panel", "panel in ['a','b','e','f'] and event_year == 6", "n == 17", 4),
        ("S19", "Previously employed lower throughout", "group in ['high_emp','low_emp'] and event_year >= 0", "estimate < 0", 14),
        ("S19", "Previously non-employed, 20+ hours: intervals below zero from onset",
         "group == 'high_unemp' and event_year >= 0", "high_ci < 0", 7),
        ("S19", "Previously employed, under 20 hours: intervals below zero from onset",
         "group == 'low_emp' and event_year >= 0", "high_ci < 0", 7),
    ]:
        subset = effects.loc[effects.figure.eq(fig)].query(query)
        count = len(subset.query(direction))
        record(rows, f"Figure {fig}", label, f"{count}/{len(subset)}", count == len(subset) == n)
    a = effects.loc[effects.figure.eq("S17")]
    max_mean = a.estimate.abs().max()
    max_bound = a[["low_ci", "high_ci"]].abs().max().max()
    record(rows, "Figure S17", "120 placebo gaps within £0.25 and endpoints within £0.73",
           f"{len(a)} estimates; maximum |mean|={max_mean:.6f}, |endpoint|={max_bound:.6f}",
           len(a) == 120 and max_mean < .25 and max_bound < .73)


def table_checks(tables, estimates, panel, rows):
    def load(number):
        return pd.read_csv(tables / f"{table_stem(number)}.csv")

    counts = load("S2").set_index("event_year")
    for figure, setting in (("S3", "baseline"), ("S5", "inside_only"), ("S6", "outside_only")):
        panels = pd.read_csv(estimates / f"{figure}_estimates.csv")
        for letter, band in (("a", "high"), ("c", "low")):
            n = panels.loc[panels.panel.eq(letter)].set_index("event_year").n
            record(rows, "Table S2", f"{setting} {band} counts match Figure {figure}{letter}",
                   n.tolist(), n.equals(counts[f"{setting}_{band}"]))

    descriptors = load("1").set_index("measure")
    groups = ["0–4 hours", "5–19 hours", "20–49 hours", "50+ hours", "Never-carers"]
    participants = pd.read_stata(panel, columns=["pidp", "care_intensity_t", "treated_ok", "dvage", "ind_inc_deflated"],
                                 convert_categoricals=False)
    counts = participants.groupby("care_intensity_t").pidp.nunique().tolist()
    counts.append(participants.loc[participants.treated_ok.eq(0), "pidp"].nunique())
    record(rows, "Table 1", "Unique people per onset-intensity band and never-carers", counts,
           counts == descriptors.loc["Participants (unweighted)", groups].tolist())
    for field, indices, expected, multiplier, digits in [
        ("Employed", [0, 3, 4], [58, 25, 58], 100, 0),
        ("Individual income share (%)", [0, 3, 4], [27.52, 9.97, 27.92], 1, 2),
        ("Married or cohabiting", [0, 3], [68, 67], 100, 0),
        ("Lower education", range(5), [0.39, 0.44, 0.51, 0.53, 0.38], 1, 2),
        ("Intermediate education", range(5), [0.28, 0.30, 0.26, 0.28, 0.29], 1, 2),
        ("Advanced education", range(5), [0.33, 0.26, 0.23, 0.19, 0.34], 1, 2),
    ]:
        observed = (descriptors.loc[field, groups].iloc[indices] * multiplier).round(digits).tolist()
        record(rows, "Table 1", f"{field}, columns {indices}: {expected}", observed, observed == expected)
    female = round(100 * (1 - descriptors.loc["Male", groups[3]]))
    record(rows, "Table 1", "64% women in highest band", female, female == 64)
    freq = pd.read_csv(estimates / "weighted_frequency.csv").set_index("reindex").sort_index().loc[-8:6]
    for band in freq:
        peak = freq[band].idxmax()
        ordered = freq[band].loc[:0].is_monotonic_increasing and freq[band].loc[0:].is_monotonic_decreasing
        record(rows, "Figure 2a", f"{band}: interviews peak at onset and decline in both directions",
               f"peak {peak}, ordered={ordered}", peak == 0 and ordered)

    means = []
    for group in range(5):
        mask = participants.care_intensity_t.eq(group) if group < 4 else participants.treated_ok.eq(0)
        raw = participants.loc[mask].groupby("dvage").ind_inc_deflated.mean().dropna()
        smooth = lowess(raw, raw.index, frac=.3)
        means.append(np.interp([44, 45, 46], smooth[:, 0], smooth[:, 1]))
    ordered = (np.diff(means[:4], axis=0) < 0).all()
    record(rows, "Figure 2c", "Labour income decreases band by band in the mid-forties",
           f"At age 45, bands and control: {np.round(np.array(means)[:,1]).astype(int).tolist()}", ordered)

    for k, group, values in [
        ("S5", ("High","Individual"), {"baseline_income": 363, "loss": 162, "penalty_pct": 45}),
        ("S5", ("Low","Individual"), {"baseline_income": 1057, "loss": 44, "penalty_pct": 4}),
        ("S5", ("High","Household"), {"baseline_income": 1960, "loss": 233, "penalty_pct": 12}),
        ("S5", ("Medium High","Individual"), {"penalty_pct": 22}), ("S5", ("Medium Low","Individual"), {"penalty_pct": 12}),
        ("S11", "Female", {"loss_high": 121, "penalty_pct_high": 30, "penalty_pct_low": 5}),
        ("S11", "Male", {"loss_high": 137, "penalty_pct_high": 25, "penalty_pct_low": 6}),
        ("S13", "White", {"penalty_pct_high": 32, "penalty_pct_low": 5}),
        ("S13", "non-White", {"penalty_pct_high": 20, "penalty_pct_low": 4}),
        ("S14", "non-White", {"loss_low": -7}),
        ("S15", "Below 25", {"baseline_income_high": 247, "loss_low": 40, "penalty_pct_low": 13}),
        ("S15", "25--65", {"penalty_pct_high": 26}),
        ("S16", "Below 25", {"baseline_income_high": 1843, "loss_low": -35, "penalty_pct_low": -1}),
    ]:
        index = ["intensity","outcome"] if k == "S5" else "group"
        result = load(k).set_index(index).loc[group]
        actual = {col: round(result[col]) for col in values}
        record(rows, f"Table {k}", f"{group}, {values}", actual, actual == values)

    for number, panel_letter, amount, percent in [("S15", "a", 537, 218), ("S16", "g", 421, 23)]:
        age = load(number).set_index("group")
        paths = pd.read_parquet(estimates / f"si_figure_14/panel_{panel_letter}.parquet").set_index("event_year")
        reference = paths.loc[-8:0, "observed_income"].mean()
        loss = -paths.loc[1:5, "observed_minus_synthetic"].mean(skipna=False)
        actual = age.loc["Below 25", ["loss_high", "penalty_pct_high"]]
        record(rows, f"Table {number}", "Under-25 high-intensity loss and penalty use years +1 through +5",
               actual.to_dict(), age.notna().all().all() and 6 not in paths.index
               and np.allclose(actual, [loss, 100 * loss / reference], rtol=0, atol=1e-9))
        tex = (tables / f"{table_stem(number)}.tex").read_text()
        line = next(line for line in tex.splitlines() if line.startswith("Under 25 &"))
        marker = r"$^{\dagger}$"
        cells = [cell.strip() for cell in line.split("&")]
        record(rows, f"Table {number}", "Flag only the two five-year estimates and explain the exception",
               line, cells[3] == f"£{amount}{marker}" and cells[5] == rf"{percent}\%{marker}"
               and tex.count(marker) == 3 and "years 1 to 5" in tex)

    # The event tables report observed minus synthetic income; the penalty uses the reverse sign.
    losses = load("S5").set_index(["outcome", "intensity"]).loss
    for source, outcome in [("S3", "Individual"), ("S4", "Household")]:
        gap = load(source).pivot(index="event_year", columns="intensity", values="estimate")
        post = gap.loc[list(range(1, 7))]
        reported = losses.loc[outcome].reindex(post.columns)
        record(rows, "Table S5", f"{outcome} losses average years +1 through +6, excluding onset",
               -post.mean(), post.notna().all().all() and np.allclose(-post.mean(), reported))

    for number, baseline, significant, larger_loss in [("S6", "S3", 25, 23), ("S7", "S4", 20, 24)]:
        psm = load(number)
        isc = load(baseline)
        isc["group"] = isc.intensity.str.lower().str.replace(" ", "_")
        paired = psm.merge(isc[["group", "event_year", "estimate"]], on=["group", "event_year"],
                           suffixes=("_psm", "_isc"), validate="one_to_one")
        counts = (len(paired), int(paired.estimate_psm.lt(0).sum()), int(paired.p_value.lt(.05).sum()),
                  int(paired.estimate_psm.lt(paired.estimate_isc).sum()))
        record(rows, f"Table {number}", f"All estimates negative, {significant} significant at 5%, "
               f"{larger_loss} more negative than Table {baseline}", counts, counts == (28, 28, significant, larger_loss))
    low = load("S7").query("group == 'low'").set_index("event_year")
    event = low.loc[5]
    significant = low.index[low.p_value.lt(.05)].tolist()
    record(rows, "Table S7", "Low-intensity household year-five ATT −£102.82, SE £61.88, 4,072 matched treated interviews",
           f"{event.estimate:.2f}, SE {event.standard_error:.2f}, treated {int(event.N_treated)}, significant years {significant}",
           round(event.estimate, 2) == -102.82 and round(event.standard_error, 2) == 61.88
           and event.N_treated == 4072 and not significant)
    for number, printed in [("S8", [24.7, 49.5, 82.6, 82.6]), ("S9", [81.2, 158.4, 137.7, 149.6])]:
        pre_effects = load(number).query("event_year < 0").pivot(index="event_year", columns="group", values="estimate")
        rms = pre_effects[BANDS].pow(2).mean().pow(.5).round(1).tolist()
        record(rows, f"Table {number}", "Root mean square of the eight pre-onset effects by intensity",
               rms, pre_effects.index.tolist() == list(range(-8, 0)) and rms == printed)
    pre = load("S10")
    counts = pre.groupby("outcome").p_value.apply(lambda col: int(col.lt(.05).sum())).to_dict()
    p = pre.set_index(["outcome","group"]).loc[("ind","medium_low"),"p_value"]
    record(rows, "Table S10", "Joint pretrend rejects 3 individual and 4 household models; remaining p=.185",
           f"{counts}, p={p:.6f}", counts == {"ind":3,"hh":4} and round(p,3) == .185)
    # Sparse cohort-year comparisons affect these event estimates and joint tests.
    for number, group, year, estimate, se in [
        ("S8", "high", -8, 31.64, 120.99),
        ("S9", "high", -7, -41.24, 312.71),
        ("S9", "medium_high", -3, 35.84, 102.46),
    ]:
        cell = load(number).set_index(["group", "event_year"]).loc[(group, year)]
        observed = (round(cell.estimate, 2), round(cell.standard_error, 2))
        record(rows, f"Table {number}", f"{group} care, year {year}: ATT £{estimate:.2f}, SE £{se:.2f}",
               observed, observed == (estimate, se) and cell.low_ci < 0 < cell.high_ci)
    diagnostics = pre.set_index(["outcome", "group"])
    for outcome, group, df, chi2 in [
        ("ind", "high", 63, 138.66), ("hh", "high", 63, 341.82), ("hh", "medium_high", 64, 140.43),
    ]:
        test = diagnostics.loc[(outcome, group)]
        observed = (int(test.df), round(test.chi2, 2))
        record(rows, "Table S10", f"{outcome}, {group} care: joint pretrend χ²({df})={chi2:.2f}",
               observed, observed == (df, chi2))


def matching_checks(tables, models, rows):
    """Check the balance and hidden-bias statements against newly exported matched pairs."""
    results = pd.read_csv(models / "matching_diagnostics.csv")
    keys = ["outcome", "group", "event_year"]
    expected = pd.MultiIndex.from_product([["hh", "ind"], range(5), range(7)], names=keys)
    actual = results.set_index(keys, verify_integrity=True).index.sort_values()
    record(rows, "PSM diagnostics", "Two outcomes, five cohorts and seven event years",
           len(results), actual.equals(expected))
    bands = results.loc[results.group.gt(0)].copy()
    bands["group"] = bands.group.map(dict(enumerate(BANDS, 1)))
    for outcome, number in [("ind", "S6"), ("hh", "S7")]:
        table = pd.read_csv(tables / f"{table_stem(number)}.csv")
        paired = bands.loc[bands.outcome.eq(outcome)].merge(
            table, on=["group", "event_year"], validate="one_to_one", suffixes=("_diagnostic", "_table"))
        agree = (np.allclose(paired.estimate_diagnostic, paired.estimate_table, rtol=0, atol=1e-9)
                 and np.allclose(paired.standard_error_diagnostic, paired.standard_error_table, rtol=0, atol=1e-9)
                 and paired.matched_pairs.eq(paired.N_treated).all())
        record(rows, f"Table {number}", "Diagnostic and main fits agree on the ATT, standard error and matched-treated count",
               f"{len(paired)} comparisons, agreement={agree}", len(paired) == 28 and agree)
    covariates = int(bands.balance_tests_below_05.gt(0).sum())
    joint = int(bands.p_balance_joint.lt(.05).sum())
    record(rows, "PSM diagnostics", "35 of 56 comparisons show covariate imbalance, 13 fail the joint test",
           (len(bands), covariates, joint), (len(bands), covariates, joint) == (56, 35, 13))
    significant = bands.loc[bands.p_gamma1.lt(.05)]
    crosses = int(significant.p_gamma11_max.ge(.05).sum())
    retained = int(significant.p_gamma11_max.lt(.05).sum())
    record(rows, "PSM diagnostics", "At Γ=1, 54 signed-rank p-values are below .05. At Γ=1.1, 15 cross .05 and 39 remain below",
           (len(significant), crosses, retained), (len(significant), crosses, retained) == (54, 15, 39))
    example = bands.set_index(keys).loc[("hh", "low", 5), ["p_gamma1", "p_gamma11_max"]]
    probabilities = tuple(example.round(3))
    record(rows, "PSM diagnostics", "Low-intensity household year-five signed-rank p-values at Γ=1 and upper Γ=1.1",
           probabilities, probabilities == (0.007, 0.565))


def baseline_weight_checks(panel, primary, rows):
    """Reconstruct the matched sets to count fits using the zero-variance rule."""
    for outcome, expected in [(INDIVIDUAL, (511, 512)), (HOUSEHOLD, (516, 516))]:
        model = Model("baseline", outcome, "")
        treated, controls, bands = select_panel(panel, model)
        roster = pd.read_csv(primary / f"treats_{model.outcome_label}_hi.csv", index_col=0, nrows=0).columns.astype(int)
        high = treated.loc[treated.pidp.isin(bands.index[bands.eq("hi")].intersection(roster))]
        pool = DonorPanel(controls, sorted([outcome, *PREDICTORS]))
        equal, total = 0, 0
        for _, case in high.groupby("pidp"):
            case = case.dropna(subset=["year"]).sort_values("year")
            onset = int(case.year_treated.iloc[0])
            selected = pool.nearest(case, onset, model.window, NEIGHBOUR_RECORDS)
            if selected is None:
                continue
            values, events = selected
            means = values[:, :, events < 0].mean(axis=2).T
            equal += _scale_predictors(means[:, 1:], means[:, 0]) is None
            total += 1
        pool.available.cache_clear()
        pool.predictors.cache_clear()
        record(rows, "Baseline synthetic controls", f"{outcome}, 50+ hours: equal-weight rule / fitted carers",
               f"{equal}/{total}", (equal, total) == expected and total == len(roster))


def robustness_checks(panel, primary, estimates, rows):
    """Reconstruct the two samples independently and compare their plotted gaps."""
    dated = panel.loc[panel.ever_treated.eq(1) & panel.year.notna()].sort_values(["pidp", "year"])
    event_years = dated.year - dated.year_treated
    survey = dated.set_index(["pidp", event_years]).weight_yearx
    in_fit = event_years.between(-8, -1)
    pre_counts = dated.loc[in_fit].groupby("pidp").year.nunique()
    post = dated.loc[dated.year.ge(dated.year_treated)]
    repeated = post.groupby("pidp").treated.cummin().groupby(post.pidp).sum()
    effects = pd.read_csv(estimates / "effect_estimates.csv").set_index(["figure", "panel", "event_year"]).sort_index()
    for n, before, after, expected in [(3, "S15", "S21", (6678, 6678)), (5, "S16", "S22", (3882, 3895))]:
        for outcome, letters, total in zip(("ind", "hh"), ("abcd", "efgh"), expected, strict=True):
            counts = []
            for band, letter in zip(("hi", "mhi", "mli", "li"), letters, strict=True):
                name = f"{outcome}_inc_deflated_{band}"
                base = pd.read_csv(primary / f"treats_{name}.csv", index_col=0, nrows=0).columns.astype(int)
                gaps = pd.read_csv(primary / f"w_diffs_{name}.csv", index_col=0).loc[-8:6]
                gaps.columns = base
                for fig, suffix, eligible in [(before, f"_pre{n}", pre_counts.ge(n)), (after, f"{n}pt", repeated.ge(n))]:
                    ids = base[base.isin(eligible.index[eligible])]
                    actual = pd.read_csv(primary / f"treats_{name}{suffix}.csv", index_col=0, nrows=0).columns.astype(int)
                    subset = gaps[ids].dropna(how="all")
                    # Reconstruct support from the restricted sample, independently of its fitted files.
                    totals = survey.reindex(subset.T.stack().index).groupby(level=1).sum()
                    subset = subset.loc[totals.reindex(subset.index).gt(0)]
                    summary = effects.loc[(fig, letter), :].sort_index()
                    valid = (actual.equals(ids) and summary.index.equals(subset.index)
                             and np.array_equal(summary.n, subset.count(axis=1))
                             and np.allclose(summary.estimate, subset.mean(axis=1), rtol=0, atol=1e-10))
                    if fig == before:
                        counts.append(len(ids))
                    else:
                        paths = pd.read_parquet(estimates / f"si_figure_{fig[1:]}/panel_{letter}.parquet")
                        valid = (valid and np.array_equal(paths.event_year, summary.index)
                                 and np.allclose(paths.observed_minus_synthetic, summary.estimate, atol=1e-10, rtol=0))
                    record(rows, f"Figure {fig}", f"Panel {letter} uses the required interviews and baseline gaps",
                           f"{len(actual)} carers", valid)
            record(rows, f"Figure {before}", f"{outcome} carers with at least {n} observations in years −8 to −1",
                   sum(counts), sum(counts) == total)


def intensity_and_setting_checks(panel, additional, estimates, rows):
    """Detect older full-history or net-income fits even when the plot starts at year -8."""
    dated = panel.loc[panel.ever_treated.eq(1) & panel.year.notna()]
    gross = dated.set_index(["pidp", dated.year - dated.year_treated])
    for figure, groups in (("S3", ("high", "low")), ("S4", ("50_99", "100_plus")),
                           ("S5", ("high_hhc", "low_hhc")), ("S6", ("high_xhhc", "low_xhhc"))):
        exported = pd.read_csv(estimates / f"{figure}_estimates.csv")
        for letter, outcome, group in (("a", INDIVIDUAL, groups[0]), ("b", HOUSEHOLD, groups[0]),
                                       ("c", INDIVIDUAL, groups[1]), ("d", HOUSEHOLD, groups[1])):
            treated = pd.read_csv(additional / f"treats_{outcome}_{group}.csv", index_col=0).T
            treated.index = treated.index.astype(int)
            pre = treated.loc[:, treated.columns < 0]
            record(rows, f"Figure {figure}{letter}", "All fitted pre-care histories lie within years −8 to −1",
                   f"{pre.shape[1]} pre-care years, {len(pre)} carers",
                   pre.columns.min() >= -8 and pre.notna().any(axis=1).all())
            values = treated.stack()
            observed = gross[outcome].reindex(values.index)
            plotted = exported.loc[exported.panel.eq(letter)].sort_values("event_year")
            valid = (len(values) > 0 and np.allclose(values, observed, rtol=0, atol=1e-8)
                     and plotted.figure.eq(figure).all() and plotted.event_year.tolist() == list(range(-8, 7))
                     and plotted.outcome.eq(outcome).all() and plotted.group.eq(group).all())
            record(rows, f"Figure {figure}{letter}", f"Observed incomes and panel definition match {outcome}",
                   f"{len(values)} interview values", valid)


def age_support_checks(panel, primary, estimates, rows):
    """Reconstruct support from the fitted interviews and the original survey weights."""
    carers = panel.loc[panel.ever_treated.eq(1) & panel.year.notna()]
    weights = carers.set_index(["pidp", carers.year - carers.year_treated]).weight_yearx
    effects = pd.read_csv(estimates / "effect_estimates.csv").query("figure == 'S13'")
    for outcome, letter in (("ind", "a"), ("hh", "g")):
        suffix = f"{outcome}_inc_deflated_high_25.csv"
        raw = pd.read_csv(primary / f"treats_{suffix}", index_col=0).loc[-8:6].T.rename(index=int)
        survey = weights.reindex(raw.stack().index)
        totals = survey.groupby(level=1).sum()
        years = totals.index[totals.gt(0)].tolist()
        gaps = effects.loc[effects.panel.eq(letter)].sort_values("event_year")
        points = pd.read_parquet(estimates / f"si_figure_13/panel_{letter}.parquet")
        draws = pd.read_parquet(estimates / f"si_figure_13/panel_{letter}_bootstrap.parquet")
        paths = pd.read_parquet(estimates / f"si_figure_14/panel_{letter}.parquet")
        valid = (raw[6].count() == 1 and totals.loc[6] == 0 and years == list(range(-8, 6))
                 and all(x.event_year.tolist() == years for x in (gaps, points, paths))
                 and draws.groupby("event_year").size().to_dict() == dict.fromkeys(years, 1000)
                 and np.allclose(gaps.estimate, paths.observed_minus_synthetic, rtol=0, atol=1e-10)
                 and np.allclose(gaps[["estimate", "low_ci", "high_ci"]], points[["estimate", "low_ci", "high_ci"]]))
        record(rows, f"Figures S13{letter} and S14{letter}", "Estimates, draws and paths end at the last supported year",
               f"{len(years)} supported years, year-six total weight {totals.loc[6]}", valid)


def cohort_checks(data, tables, rows):
    columns = ["pidp", "date", "year", "wave", "weight_yearx", "year_treated", "year_treat_reindex", "ever_treated",
               INDIVIDUAL, HOUSEHOLD, "aidhrs_recoded_4", "ethn_5", "treated", "reindex", "employed_3", *PREDICTORS]
    panel = pd.read_parquet(data / "prepared/interviews.parquet", columns=columns)
    panel["pidp"] = pd.to_numeric(panel.pidp, errors="raise")
    dates = tuple(panel.date.agg(["min", "max"]).dt.strftime("%Y-%m"))
    survey_years = sorted(panel.year.dropna().unique())
    record(rows, "Survey dates", "Twelve waves, interviews January 2009 to May 2022, assigned survey years 2009–2021",
           dates, dates == ("2009-01", "2022-05") and survey_years == list(range(2009, 2022))
           and set(panel.wave) == set(range(1, 13)))
    additional = data / "estimates/additional"
    primary = data / "estimates/primary"
    baseline_weight_checks(panel, primary, rows)
    robustness_checks(panel, primary, tables, rows)
    intensity_and_setting_checks(panel, additional, tables, rows)
    age_support_checks(panel, primary, tables, rows)

    def respondents(path):
        return pd.read_csv(path, nrows=0, index_col=0).columns.astype(int)

    # Reconstruct each carer's fixed group from the three latest observed pre-care interviews.
    pre = (panel.loc[panel["reindex"].lt(0), ["pidp", "reindex", "employed_3"]]
           .sort_values(["pidp", "reindex"], ascending=[True, False]).groupby("pidp").head(3))
    grouped = pre.groupby("pidp")
    stable = grouped.size().eq(3) & grouped.employed_3.nunique().eq(1)
    status = pre.drop_duplicates("pidp").set_index("pidp").employed_3.where(stable)
    labels = {"emp": "employed", "semp": "self-employed", "unemp": "unemployed"}
    # S20 retains the historical matrix filenames. Verify the fitted values against gross income.
    carers = panel.loc[panel.ever_treated.eq(1) & panel.year.notna()]
    household_income = carers.set_index(["pidp", carers.year - carers.year_treated])[HOUSEHOLD]
    for figure, outcome, expected in [("S19", "ind", (5555, 0, 0)), ("S20", "hh", (5538, 0, 0))]:
        classified = 0
        members = []
        early = 0
        for group in EMPLOYMENT_GROUPS:
            incomes = pd.read_csv(additional / f"treats_{outcome}_inc_deflated_{group}.csv", index_col=0)
            if figure == "S20":
                values = incomes.T.rename(index=int).stack()
                gross = household_income.reindex(values.index)
                record(rows, f"Figure {figure}", f"{group} observed incomes match gross household income",
                       f"{len(values)} interview values",
                       len(values) > 0 and np.allclose(values, gross, rtol=0, atol=1e-8))
            members.extend(incomes.columns)
            label = labels[group.split("_")[1]]
            classified += int(status.reindex(incomes.columns.astype(int)).eq(label).sum())
            early += int(incomes.loc[incomes.index < -8].notna().any().sum())
        record(rows, f"Figure {figure}", "Carers in their pre-care employment group",
               classified, classified == len(members))
        counts = pd.Series(members).value_counts()
        observed = (len(counts), int(counts.eq(2).sum()), early)
        record(rows, f"Figure {figure}", "Carers, carers in two groups, and fitted histories extending before year −8",
               observed, observed == expected and counts.max() == 1)

    onset = panel.loc[panel.year.eq(panel.year_treated)].drop_duplicates("pidp").set_index("pidp")
    intensity = {"high": {"20-49", "50+"}, "low": {"0-4", "5-19"}}
    subgroup_panels = {
        figure: pd.read_csv(tables / f"{figure}_estimates.csv").set_index(["panel", "event_year"])
        for figure in ("S9", "S11")
    }
    for outcome in ("ind", "hh"):
        for band, hours in intensity.items():
            groups = {g: respondents(primary / f"treats_{outcome}_inc_deflated_{band}_{g}.csv")
                      for g in ("m", "f", "w", "nw")}
            correct = all(onset.loc[ids, "aidhrs_recoded_4"].isin(hours).all() for ids in groups.values())
            record(rows, "Figures S9–S12", f"{outcome}, {band}: sex and ethnicity rosters match care hours at onset",
                   {g: len(ids) for g, ids in groups.items()}, correct)
            ethnicities = onset.loc[groups["nw"], "ethn_5"]
            missing = int(ethnicities.isna().sum())
            recorded = {"asian", "black", "mixed", "other"}
            record(rows, "Figure S11", f"{outcome}, {band}: composition of non-White group, including missing ethnicity",
                   missing, missing == (1 if band == "high" else 3) and ethnicities.dropna().isin(recorded).all()
                   and onset.loc[groups["w"], "ethn_5"].isin(["white"]).all())
            overlap = len(groups["f"].intersection(groups["m"]))
            record(rows, "Figure S9", f"{outcome}, {band}: contributors to both sex groups", overlap,
                   overlap == (0 if band == "high" else 1))
            letters = {"ind": {"high": "ab", "low": "cd"}, "hh": {"high": "ef", "low": "gh"}}[outcome][band]
            for figure, labels in (("S9", ("f", "m")), ("S11", ("w", "nw"))):
                good = []
                for letter, label in zip(letters, labels, strict=True):
                    suffix = f"{outcome}_inc_deflated_{band}_{label}.csv"
                    treated = pd.read_csv(primary / f"w_treats_{suffix}", index_col=0).loc[-8:6]
                    synthetic = pd.read_csv(primary / f"w_synths_{suffix}", index_col=0).loc[-8:6]
                    # Synthetic columns are anonymous. Their order follows the identified treated columns.
                    synthetic.columns = treated.columns
                    gap = treated - synthetic
                    plotted = subgroup_panels[figure].loc[letter].sort_index()
                    good.append(plotted.index.equals(gap.index) and
                                np.allclose(plotted.estimate, gap.mean(axis=1), rtol=0, atol=1e-10)
                                and np.array_equal(plotted.n, gap.count(axis=1)))
                record(rows, f"Figure {figure}", f"Panels {' and '.join(letters)} use the {band}-intensity {outcome} cases",
                       f"{sum(good)} of 2 panels match respondent-level treated minus synthetic outcomes", all(good))

    controls = panel.loc[panel.ever_treated.eq(0)]
    complete_income = controls.ind_inc_deflated.notna().groupby(controls.pidp).transform("all")
    frame_ids = controls.loc[complete_income & controls.year.notna(), "pidp"].unique()
    roster = pd.read_csv(data / "draws/assignments.csv.gz")
    # Placebo slots are assigned in numeric respondent-ID order.
    schedule = respondents(primary / "treats_ind_inc_deflated_hi.csv").sort_values()
    cases = onset.loc[schedule]
    summary = json.loads((data / "draws/simulation.json").read_text())
    record(rows, "Figure S18", "57,337 complete-income never-carers in the survey resampling frame",
           (len(frame_ids), summary["respondents"]),
           len(frame_ids) == summary["respondents"] == 57337 and roster.respondent.isin(frame_ids).all())
    assigned = roster.groupby("draw").agg(slots=("carer_slot", "nunique"), people=("respondent", "nunique"))
    record(rows, "Figure S18", "512 distinct never-carers assigned to the 512 observed 50+ hour schedules in each draw",
           (len(cases), len(assigned), len(roster)),
           len(cases) == summary["templates"] == 512 and cases.aidhrs_recoded_4.eq("50+").all()
           and len(roster) == 512 * 500 and set(assigned.index) == set(range(500))
           and assigned.eq(512).all().all() and summary["seed"] == 2021)
    observed_years = panel.loc[panel.pidp.isin(schedule) & panel.year.notna(), ["pidp", "year"]].drop_duplicates()
    observed_years["bit"] = 1 << (observed_years.year.to_numpy(dtype=int) - int(survey_years[0]))
    masks = observed_years.groupby("pidp").bit.sum().reindex(schedule).to_numpy()
    schedule_lookup = pd.DataFrame({"observed_onset": cases.year_treated.to_numpy(), "observed_mask": masks})
    matched = roster.join(schedule_lookup, on="carer_slot", validate="many_to_one")
    record(rows, "Figure S18", "Each placebo is assigned its observed carer's onset and interview years",
           f"{len(matched)} assignments", matched.assigned_onset.eq(matched.observed_onset).all()
           and matched.survey_year_mask.eq(matched.observed_mask).all())
    never_years = controls.loc[complete_income & controls.year.notna(), ["pidp", "year"]].drop_duplicates()
    never_years["bit"] = 1 << (never_years.year.to_numpy(dtype=int) - int(survey_years[0]))
    available = roster.respondent.map(never_years.groupby("pidp").bit.sum())
    record(rows, "Figure S18", "Each assigned never-carer was interviewed in every year of the assigned schedule",
           f"{len(roster)} assignments", available.notna().all()
           and (available.fillna(0).astype(int) & roster.survey_year_mask).eq(roster.survey_year_mask).all())


def simulation_checks(profiles, draws, primary, rows):
    from ast import literal_eval

    for code, expected_rmspe in [("ii", [47, 54]), ("hhi", [177, 189])]:
        grid = pd.read_csv(profiles / "baseline" / f"{code}.csv").sort_values("n")
        best = int(grid.loc[grid.rmse.idxmin(), "n"])
        record(rows, "Figure S1", f"{code}: lowest observed RMSPE at K=3",
               f"K={best}, RMSPE={grid.rmse.min():.4f}", best == 3)
        record(rows, "Figure S1", f"{code}: empirical RMSPE increases with K", len(grid),
               grid.rmse.diff().dropna().gt(0).all())
        amounts = grid.set_index("n").rmse.loc[[3, 10]].round().tolist()
        record(rows, "Figure S1", f"{code}: empirical RMSPE at K=3 and K=10 (pounds)",
               amounts, amounts == expected_rmspe)
        for k, expected_pct in [(10, 67 if code == "ii" else 68), (300, 22 if code == "ii" else 21)]:
            source = profiles / "baseline" / f"{code}_donors_{k}.csv"
            rosters = pd.read_csv(source, usecols=["ids"]).ids.map(literal_eval)
            valid = rosters.map(lambda ids: len(ids) == len(set(ids)) == k)
            record(rows, "Figure S1", f"{code}: K={k} distinct donors in each recorded empirical pool",
                   f"{valid.sum()}/{len(rosters)}", len(rosters) > 0 and valid.all())
            times_selected = rosters.explode().value_counts()
            once = times_selected.eq(1).mean()
            record(rows, "Figure S1", f"{code}: {expected_pct}% of donors selected once at K={k}",
                   f"{times_selected.eq(1).sum()}/{len(times_selected)} ({once:.1%})",
                   round(100 * once) == expected_pct)
    sim = profiles / "simulation/longsim"
    grid = pd.read_csv(sim / "fit_data.csv")
    per_seed = grid.groupby("seed").n.nunique()
    treated_counts = {
        pd.read_csv(sim / f"ids_{k}_{seed}_sim.csv", usecols=["treated_id"]).treated_id.nunique()
        for seed in per_seed.index for k in (10, 300)
    }
    record(rows, "Figure S1", "25 treated units per simulation", sorted(treated_counts),
           treated_counts == {25} and grid.pop_size.eq(25).all())
    record(rows, "Figure S1", "19 donor pool sizes fitted in each simulation run",
           sorted(set(per_seed)), per_seed.eq(19).all() and not grid.duplicated(["seed", "n"]).any())
    record(rows, "Figure S1", "10 simulation runs at each donor pool size",
           sorted(set(grid.groupby("n").seed.nunique())),
           len(per_seed) == 10 and grid.groupby("n").seed.nunique().eq(10).all())
    for code, expected in [("ii", [10.0, 107.1]), ("hhi", [10.0, 57.4])]:
        profile = pd.read_csv(profiles / "baseline" / f"{code}.csv").set_index("n")
        counts = profile.effective_donors.loc[[10, 300]].round(1).tolist()
        record(rows, "Figure S1", f"{code}: mean effective donors at K=10 and K=300", counts, counts == expected)
    observed = grid.groupby("n").effective_donors.mean().loc[[10, 300]].round(1).tolist()
    record(rows, "Figure S1", "Mean effective donors in simulations at K=10 and K=300", observed, observed == [3.6, 9.8])
    mean_rmse = grid.groupby("n").rmse.mean()
    record(rows, "Figure S1", "Simulated RMSPE falls at each increase in K within each seeded population",
           f"{len(mean_rmse)} donor sizes", grid.sort_values("n").groupby("seed").rmse.diff().dropna().lt(0).all())
    for k, expected in [(10, 80.8), (300, 0.6)]:
        shares = []
        for seed in per_seed.index:
            pool = pd.read_csv(sim / f"ids_{k}_{seed}_sim.csv").pool_ids.map(literal_eval)
            shares.append(100 * pool.explode().value_counts().eq(1).mean())
        actual = round(np.mean(shares), 1)
        record(rows, "Figure S1", f"Percentage of simulated donors selected once at K={k}", actual, actual == expected)
    rmspe = mean_rmse.loc[[3, 10, 300]].round(2).tolist()
    record(rows, "Figure S1", "Simulated mean RMSPE at K=3, 10 and 300", rmspe, rmspe == [7.42, 6.51, 3.91])

    def gaps(file):
        return pd.read_csv(file, index_col=0).sort_index().loc[-8:6]
    observed = gaps(primary / "w_diffs_ind_inc_deflated_hi.csv")
    actual = observed.mean(axis=1)
    # Baseline gap columns follow the roster order of the treated-income matrix.
    case_ids = pd.read_csv(primary / "treats_ind_inc_deflated_hi.csv", index_col=0, nrows=0).columns.astype(int)
    observed_interviews = observed.iloc[:, np.argsort(case_ids)].notna().to_numpy()
    draws_mean = []
    same_interviews = []
    for file in sorted(draws.glob("w_diffs_ind_inc_deflated*.csv")):
        draw = gaps(file)
        draws_mean.append(draw.mean(axis=1))
        same_interviews.append(draw.index.equals(observed.index) and
                               np.array_equal(draw.notna().to_numpy(), observed_interviews))
    d = pd.concat(draws_mean, axis=1)
    years = pd.Index(range(-8, 7))
    complete = (d.shape == (15, 500) and d.index.equals(years) and actual.index.equals(years)
                and np.isfinite(d).all().all() and np.isfinite(actual).all())
    record(rows, "Figure S18", "500 draws across event years −8 through +6", d.shape, complete)
    record(rows, "Figure S18", "All 500 draws preserve each carer’s observed event-year schedule",
           observed.count(axis=1).tolist(), len(same_interviews) == 500 and all(same_interviews))
    for tail, expected, below_years, claim in [
        (.025, 244, list(range(7)), "Observed gap below the 95% envelope in years 0 through +6, inside before onset"),
        (.005, 425, list(range(4)), "Observed gap below the 99% envelope in years 0 through +3, inside otherwise"),
    ]:
        lower, upper = d.quantile(tail, axis=1), d.quantile(1-tail, axis=1)
        inside = int((d.ge(lower,axis=0) & d.le(upper,axis=0)).all().sum())
        record(rows, "Figure S18", f"{expected} draws entirely inside {100*(1-2*tail):.0f}% pointwise envelope",
               inside, inside == expected)
        below = actual.index[actual.lt(lower)].tolist()
        above = actual.index[actual.gt(upper)].tolist()
        record(rows, "Figure S18", claim, f"Years below {below}, years above {above}",
               complete and below == below_years and not above)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "outputs/refit", help="Work directory from the raw-data build")
    parser.add_argument("--tables", type=Path, help="Built table directory (default: outputs/tables in the checkout)")
    parser.add_argument("--estimates", type=Path, help="Numerical exports used to draw and check the figures")
    parser.add_argument("--report", type=Path, help="Write the result of every implemented claim check as JSON")
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "data"
    tables = args.tables or PROJECT_ROOT / "outputs/tables"
    estimates = args.estimates or tables.parent / "estimates"
    rows = []
    cohort_checks(data, estimates, rows)
    event_checks(estimates, rows)
    table_checks(tables, estimates, data / "cleaned/generated_new.dta", rows)
    matching_checks(tables, data / "models", rows)
    simulation_checks(data / "profiles", data / "draws", data / "estimates/primary", rows)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    unsupported = [r for r in rows if r["status"] != "supported"]
    for row in unsupported:
        print(f"{row['source']}: {row['claim']} — observed {row['observed']}")
    print(f"{len(rows) - len(unsupported)} of {len(rows)} numerical claim checks passed.")
    return bool(unsupported)


if __name__ == "__main__":
    raise SystemExit(main())
