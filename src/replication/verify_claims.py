"""Check numerical statements in manuscript prose using the figure and table build's data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BANDS = ["low", "medium_low", "medium_high", "high"]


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
    # Replicated amounts in prose are signed. Tuples optionally add the printed interval and case count.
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
        ("S15", "ind", "hi3pt"): {2: (-224,)}, ("S15", "ind", "li3pt"): {2: (-123,)},
        ("S16", "ind", "hi5pt"): {2: (-372,)}, ("S16", "ind", "li5pt"): {2: (-179,)},
        ("S16", "hh", "li5pt"): {2: (-246, -419, -70)},
        ("S19", "ind", "high_emp"): {6: (-259, -534, -4, 60)},
        ("S19", "ind", "low_emp"): {6: (-512, -603, -430, 815)},
        ("S19", "ind", "high_semp"): {3: (-336, -690, 26, 8)},
        ("S19", "ind", "low_semp"): {-2: (97, 16, 186, 241), 6: (-239, -428, -19, 68)},
        ("S20", "hh_inc_net_oecd_deflated", "high_emp"): {6: (-16, -165, 128, 71)},
        ("S20", "hh_inc_net_oecd_deflated", "low_emp"): {6: (-36, -83, 15, 1060)},
    }
    for (fig, outcome, group), years in claims.items():
        for year, expected in years.items():
            row = indexed.loc[fig, outcome, group, year]
            values = tuple(pd.to_numeric(row[["estimate", "low_ci", "high_ci", "n"]].iloc[:len(expected)]).round(
                1 if outcome == "inc_share" else 0))
            record(rows, f"Figure {fig}", f"{outcome} {group}, year {year}: {expected}", values, values == expected)

    # These five intervals changed their inclusion of zero when the six employment
    # panels were fitted from the survey. Compare before rounding to whole pounds.
    for group, year, expected in [
        ("high_emp", 6, (-534.07, -3.98)), ("high_semp", 3, (-689.58, 25.55)),
        ("low_semp", 6, (-427.82, -19.05)), ("low_semp", -2, (15.86, 185.80)),
        ("low_unemp", -3, (-0.39, 12.60)),
    ]:
        bounds = indexed.loc[("S19", "ind", group, year), ["low_ci", "high_ci"]]
        actual = tuple(pd.to_numeric(bounds).round(2))
        record(rows, "Figure S19", f"{group}, year {year}, survey-refit 95% interval",
               actual, actual == expected)

    # Historical file names do not always identify the income measured. Check the
    # panel-level definitions that accompany the plotted estimates.
    setting_outcomes = {"a": "ind_inc_net_deflated", "b": "hh_inc_net_deflated",
                        "c": "ind_inc_net_deflated", "d": "hh_inc_net_deflated"}
    for figure in ["S5", "S6"]:
        panel_outcomes = effects.loc[effects.figure.eq(figure), ["panel", "outcome"]].drop_duplicates()
        observed = list(panel_outcomes.itertuples(index=False, name=None))
        record(rows, f"Figure {figure}", "Net personal or net unequivalised household income in each panel",
               observed, sorted(observed) == sorted(setting_outcomes.items()))
    for figure, outcome, timing in [
        ("S19", "ind", "last_three_pre_care_interviews"),
        ("S20", "hh_inc_net_oecd_deflated", "current_interview"),
    ]:
        subset = effects.loc[effects.figure.eq(figure)]
        labels = subset[["outcome", "employment_timing"]].drop_duplicates()
        observed = list(labels.itertuples(index=False, name=None))
        record(rows, f"Figure {figure}", "Income definition and timing of employment classification",
               observed, observed == [(outcome, timing)] and set(subset.panel) == set("abcdef"))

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
    check("S15", "Three-report household intervals all include zero in year two", "outcome == 'hh' and event_year == 2", 4, 4)
    check("S16", "Five-report household intervals include zero except the low group in year two", "outcome == 'hh' and group != 'li5pt' and event_year == 2", 3, 3)
    for figure, expected_count in [("3", 120), ("4", 60)]:
        baseline = effects.loc[effects.figure.eq(figure)]
        overlap = baseline.low_ci.le(baseline.vb_high_ci) & baseline.high_ci.ge(baseline.vb_low_ci)
        record(rows, f"Figure {figure}", "Across-carer intervals overlap the Vagni–Breen bands at each event year",
               f"{int(overlap.sum())}/{len(baseline)}", len(baseline) == expected_count and overlap.all())
    for fig, label, query, direction, n in [
        ("3", "Onset gaps for 5+ hours are below zero", "outcome == 'ind' and group != 'li' and event_year == 0", "high_ci < 0", 3),
        ("3", "High-intensity individual gap below zero throughout", "outcome == 'ind' and group == 'hi' and event_year >= 0", "estimate < 0", 7),
        ("3", "Medium-high individual intervals below zero throughout", "outcome == 'ind' and group == 'mhi' and event_year >= 0", "high_ci < 0", 7),
        ("4", "Highest group's year-six income share lower", "group == 'hi' and event_year == 6", "estimate < 0", 1),
        ("S11", "All four individual ethnicity groups lower in year three", "outcome == 'ind' and event_year == 3", "estimate < 0", 4),
        ("S13", "High-intensity under-25 at year six has one carer per outcome", "group == 'high_25' and event_year == 6", "n == 1", 2),
        ("S19", "Previously employed lower throughout", "group in ['high_emp','low_emp'] and event_year >= 0", "estimate < 0", 14),
        ("S19", "Previously non-employed higher throughout", "group in ['high_unemp','low_unemp'] and event_year >= 0", "estimate > 0", 14),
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


def table_checks(tables, panel, rows):
    def load(number):
        return pd.read_csv(tables / "manuscript" / f"table_{number}.csv")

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
    freq = pd.read_csv(tables / "weighted_frequency.csv").set_index("reindex").sort_index().loc[-8:6]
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
        ("S15", "Below 25", {"baseline_income_high": 247, "loss_high": 447, "penalty_pct_high": 181}),
        ("S15", "25--65", {"penalty_pct_high": 26}), ("S16", "Below 25", {"loss_low": -35}),
    ]:
        index = ["intensity","outcome"] if k == "S5" else "group"
        result = load(k).set_index(index).loc[group]
        actual = {col: round(result[col]) for col in values}
        record(rows, f"Table {k}", f"{group}, {values}", actual, actual == values)

    # The event tables report observed minus synthetic income; the penalty uses the reverse sign.
    losses = load("S5").set_index(["outcome", "intensity"]).loss
    for source, outcome in [("S3", "Individual"), ("S4", "Household")]:
        gap = load(source).pivot(index="event_year", columns="intensity", values="estimate")
        post = gap.loc[list(range(1, 7))]
        reported = losses.loc[outcome].reindex(post.columns)
        record(rows, "Table S5", f"{outcome} losses average years +1 through +6, excluding onset",
               -post.mean(), post.notna().all().all() and np.allclose(-post.mean(), reported))

    psm = load("S6")
    record(rows, "Table S6", "All 28 individual matching estimates are negative", int(psm.estimate.lt(0).sum()),
           len(psm) == 28 and psm.estimate.lt(0).all())
    low = load("S7").query("group == 'low'").set_index("event_year")
    event = low.loc[5]
    significant = low.index[low.p_value.lt(.05)].tolist()
    record(rows, "Table S7", "Low-intensity household ATT £−195, SE £99; only year five significant",
           f"{event.estimate:.2f}, SE {event.standard_error:.2f}, years {significant}",
           round(event.estimate) == -195 and round(event.standard_error) == 99 and significant == [5])
    pre = load("S10")
    counts = pre.groupby("outcome").p_value.apply(lambda col: int(col.lt(.05).sum())).to_dict()
    p = pre.set_index(["outcome","group"]).loc[("ind","medium_low"),"p_value"]
    record(rows, "Table S10", "Joint pretrend rejects 3 individual and 4 household models; remaining p=.185",
           f"{counts}, p={p:.6f}", counts == {"ind":3,"hh":4} and round(p,3) == .185)


def simulation_checks(profiles, draws, additional, rows):
    from ast import literal_eval

    for code, seed, expected_rmspe in [("ii", 65018, [47, 54]), ("hhi", 32943, [177, 189])]:
        grid = pd.read_csv(profiles / "baseline" / f"logsearch_out_{code}_300_{seed}.csv").sort_values("n")
        best = int(grid.loc[grid.rmse.idxmin(), "n"])
        record(rows, "Figure S1", f"{code}: lowest observed RMSPE at K=3",
               f"K={best}, RMSPE={grid.rmse.min():.4f}", best == 3)
        record(rows, "Figure S1", f"{code}: empirical RMSPE increases with K", len(grid),
               grid.rmse.diff().dropna().gt(0).all())
        amounts = grid.set_index("n").rmse.loc[[3, 10]].round().tolist()
        record(rows, "Figure S1", f"{code}: empirical RMSPE at K=3 and K=10 (pounds)",
               amounts, amounts == expected_rmspe)
        for k, expected_pct in [(10, 67 if code == "ii" else 68), (300, 22 if code == "ii" else 21)]:
            source = profiles / "baseline" / f"ids_freq_{code}_{k}_{seed}.csv"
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
    mean_rmse = grid.groupby("n").rmse.mean()
    record(rows, "Figure S1", "Mean simulated RMSPE is nonmonotonic across donor sizes",
           f"{len(mean_rmse)} donor sizes", not mean_rmse.is_monotonic_increasing and not mean_rmse.is_monotonic_decreasing)
    def trajectory(file):
        return pd.read_csv(file, index_col=0).sort_index().loc[-8:6].mean(axis=1)
    actual = trajectory(additional / "w_diffs_ind_inc_deflated_hi.csv")
    d = pd.concat([trajectory(f) for f in sorted(draws.glob("w_diffs_ind_inc_deflated*.csv"))], axis=1)
    years = pd.Index(range(-8, 7))
    complete = (d.shape == (15, 500) and d.index.equals(years) and actual.index.equals(years)
                and np.isfinite(d).all().all() and np.isfinite(actual).all())
    record(rows, "Figure S18", "500 draws across event years −8 through +6", d.shape, complete)
    for tail, expected, below_years, claim in [
        (.025, 248, [1, 2, 3, 4], "Observed gap below 95% envelope only in years +1 through +4, inside otherwise"),
        (.005, 420, [], "Observed gap inside the 99% envelope throughout"),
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
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project containing the private data directory")
    parser.add_argument("--tables", type=Path, help="Built table directory (default: outputs/tables under the project)")
    parser.add_argument("--report", type=Path, help="Write the result of every implemented claim check as JSON")
    args = parser.parse_args()
    root = args.root.resolve()
    data = root / "data"
    tables = args.tables or root / "outputs/tables"
    rows = []
    event_checks(tables, rows)
    table_checks(tables, data / "cleaned/generated_new.dta", rows)
    simulation_checks(data / "profiles", data / "draws", data / "estimates/additional", rows)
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
