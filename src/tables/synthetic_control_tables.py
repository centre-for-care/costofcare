"""Manuscript tables calculated from case-level synthetic-control estimation outputs.

The numerical CSVs contain event years in rows and carers in columns. The w_ files
carry the survey-weighted income trajectories used by the published figure code.
No table, plot, notebook output or original manuscript is read during calculation.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import stats

from estimation.refit_appendix import refit_appendix
from shared.plotting import event_year_estimates


OUTCOMES = {"Individual": "ind_inc_deflated", "Household": "hh_inc_deflated"}
FOUR_BANDS = {"High": "hi", "Medium High": "mhi", "Medium Low": "mli", "Low": "li"}
TWO_BANDS = {"High and Medium High": "high", "Low and Medium Low": "low"}
HOURS = {"High": "50+", "Medium High": "20--49", "Medium Low": "5--19", "Low": "0--4",
         "High and Medium High": "20+", "Low and Medium Low": "0--19"}
GROUPS = {
    "Sex": {"Female": "f", "Male": "m"},
    "Ethnicity": {"White": "w", "non-White": "nw"},
    "Age": {"Below 25": "25", "25--65": "25-64", "Over 65": "65"},
}
EVENT_YEARS = range(-8, 7)


def case_matrix(directory, prefix, outcome, group):
    path = directory / f"{prefix}_{outcome}_{group}.csv"
    matrix = pd.read_csv(path, index_col="year").sort_index().loc[-8:6]
    if matrix.index.tolist() != list(EVENT_YEARS):
        raise ValueError(f"Expected one row per event year from −8 to +6 in {path}")
    matrix.index = matrix.index.astype(int)
    return matrix


def year_three(directory):
    """Use the same panel-specific bootstrap streams as Figures 3, S9, S11 and S13."""
    rows = []
    for label in ("Household", "Individual"):
        outcome = OUTCOMES[label]
        panels = [(name, band, {}) for name, band in FOUR_BANDS.items()]
        for dimension, groups in GROUPS.items():
            order = reversed(list(groups.items())) if dimension == "Sex" else groups.items()
            for group_label, group in order:
                for name, band in TWO_BANDS.items():
                    panels.append((name, f"{band}_{group}", {dimension: group_label}))
        for name, suffix, attributes in panels:
            source = directory / f"w_diffs_{outcome}_{suffix}.csv"
            # Retain the preceding years when initialising the panel's bootstrap stream.
            estimate = event_year_estimates(source, end=3).loc[3]
            rows.append({"outcome": label, "care_intensity": name,
                         **{key.lower(): attributes.get(key, "All") for key in GROUPS},
                         "estimate": estimate.estimate, "lower_95": estimate.low_ci,
                         "upper_95": estimate.high_ci})
    return pd.DataFrame(rows)


def counts_by_band(directory, outcome, suffix):
    """Count cases contributing a gap in each event year for a given care setting."""
    columns = {}
    for band in ("high", "low"):
        path = directory / f"w_diffs_{outcome}_{band}{suffix}.csv"
        columns[band] = pd.read_csv(path, index_col="year").count(axis=1)
    return pd.DataFrame(columns).sort_index()


def sample_counts(baseline_directory, setting_directory):
    """Individual-income counts within the manuscript window for Figures S3, S5 and S6."""
    settings = (("baseline", "", baseline_directory), ("outside_only", "_xhhc", setting_directory),
                ("inside_only", "_hhc", setting_directory))
    blocks = [counts_by_band(directory, OUTCOMES["Individual"], suffix).add_prefix(f"{label}_")
              for label, suffix, directory in settings]
    counts = pd.concat(blocks, axis=1).loc[-8:6]
    if counts.index.tolist() != list(EVENT_YEARS):
        raise ValueError(f"Missing or duplicate event year in sample counts from {directory}")
    return counts.rename_axis("event_year").reset_index().astype(int)


def event_coefficients(matrix):
    """Row means and two-sided one-sample Student t tests with each row's observed n."""
    n = matrix.count(axis=1)
    means = matrix.mean(axis=1)
    se = matrix.std(axis=1, ddof=1) / np.sqrt(n)
    t = means.div(se).where((n >= 2) & (se > 0))
    return pd.DataFrame({"n": n, "estimate": means, "t_stat": t,
                         "p_value": 2 * stats.t.sf(t.abs(), n - 1)})


def event_table(directory, outcome):
    frames = []
    for name, suffix in reversed(list(FOUR_BANDS.items())):
        weighted = case_matrix(directory, "w_diffs", outcome, suffix)
        raw = case_matrix(directory, "diffs", outcome, suffix)
        # Equation (mrmspe): first take the RMS of each carer's observed pre-care
        # gaps in pounds, then average those person-specific RMS values.
        rmspe = np.sqrt(raw.loc[-8:-1].pow(2).mean(axis=0)).mean()
        frame = event_coefficients(weighted).rename_axis("event_year").reset_index()
        frame.insert(1, "intensity", name)
        frame["rmspe_gbp"] = rmspe
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def income_penalty(directory, outcome, suffix):
    """Average event years equally within the reference and established-care windows.

    Positive loss means lower observed income than synthetic income. Percentages
    use unrounded values. The reference includes the first report at year 0.
    The loss covers event years +1 through +6.
    """
    observed = case_matrix(directory, "w_treats", outcome, suffix).mean(axis=1)
    synthetic = case_matrix(directory, "w_synths", outcome, suffix).mean(axis=1)
    baseline_income = observed.loc[-8:0].mean()
    loss = (synthetic - observed).loc[1:6].mean()
    return {"baseline_income": baseline_income, "loss": loss, "penalty_pct": 100 * loss / baseline_income}


def penalty_table(directory, outcomes=OUTCOMES):
    """Table S5 for the four intensity bands and the specified income measures."""
    rows = [{"intensity": name, "outcome": label, **income_penalty(directory, outcome, band)}
            for name, band in FOUR_BANDS.items() for label, outcome in outcomes.items()]
    return pd.DataFrame(rows)


def build(root: Path, primary=None, additional=None, selected=None, survey_estimates=None, survey_root=None):
    estimates = additional or root / "data/estimates/additional"
    submission = primary or root / "data/estimates/primary"
    selected = set(selected) if selected is not None else {"2", "S2", "S3", "S4", "S5", *(f"S{i}" for i in range(11,17))}
    tables = {}
    if "2" in selected:
        tables["2"] = year_three(submission)
    if "S2" in selected:
        if survey_estimates is None:
            with TemporaryDirectory() as work:
                setting = refit_appendix(survey_root or root, Path(work), {"S5", "S6"})
                tables["S2"] = sample_counts(estimates, setting)
        else:
            tables["S2"] = sample_counts(estimates, survey_estimates)
    for key, outcome in zip(("S3", "S4"), OUTCOMES.values(), strict=True):
        if key in selected:
            tables[key] = event_table(submission, outcome)
    if "S5" in selected:
        tables["S5"] = penalty_table(submission)
    for index, groups in enumerate(GROUPS.values()):
        for offset, outcome in enumerate(OUTCOMES.values()):
            number = f"S{11 + 2 * index + offset}"
            if number not in selected:
                continue
            records = []
            for name, group in groups.items():
                row = {"group": name}
                for band in ("high", "low"):
                    values = income_penalty(submission, outcome, f"{band}_{group}")
                    row.update({f"{key}_{band}": value for key, value in values.items()})
                records.append(row)
            tables[number] = pd.DataFrame(records)
    return tables


def pounds(value):
    number = round(value)
    return f"{'-' if number < 0 else ''}£{abs(number):,}"


def significance(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def latex_row(cells):
    return " & ".join(str(c) for c in cells) + r" \\"


def render(number, frame):
    """Render only the table body; the manuscript templates supply headings and notes."""
    rows = []
    if number == "2":
        for r in frame.itertuples(index=False):
            rows.append(latex_row(["HH Income" if r.outcome == "Household" else "Ind. Income",
                                   HOURS[r.care_intensity], r.sex, r.ethnicity, r.age,
                                   pounds(r.estimate), pounds(r.lower_95), pounds(r.upper_95)]))
    elif number == "S2":
        for row in frame.itertuples(index=False, name=None):
            rows.append(latex_row([f"${row[0]}$", *row[1:]]))
    elif number in ("S3", "S4"):
        for year, records in frame.groupby("event_year", sort=True):
            label = f"${year:+d}$" if year else "$0$"
            rows.append(latex_row([label, *(f"{r.estimate:.2f}{significance(r.p_value)}"
                                            for r in records.itertuples())]))
            rows.append(latex_row(["", *(f"({x:.2f})" for x in records.t_stat)]))
        rows.append(r"\midrule")
        rows.append(latex_row(["Mean pre-care RMSPE (£)",
                               *(f"{r:.1f}" for r in frame.groupby("intensity", sort=False).rmspe_gbp.first())]))
    elif number == "S5":
        for name, records in frame.groupby("intensity", sort=False):
            if rows:
                rows.append(r"\midrule")
            rows.append(latex_row([HOURS[name], "Income through the first care report",
                                   *(pounds(x) for x in records.baseline_income)]))
            rows.append(latex_row(["", "Mean loss, years 1--6", *(pounds(x) for x in records.loss)]))
            rows.append(latex_row(["", "Penalty", *(f"{round(x)}\\%" for x in records.penalty_pct)]))
    else:
        group_names = {"Female": "Women", "Male": "Men", "non-White": "Non-White",
                       "Below 25": "Under 25", "25--65": "25--65", "Over 65": "Over 65"}
        for _, row in frame.iterrows():
            values = [group_names.get(row["group"], row["group"])]
            for field in ("baseline_income", "loss", "penalty_pct"):
                for band in ("high", "low"):
                    value = row[f"{field}_{band}"]
                    values.append(f"{round(value)}\\%" if field == "penalty_pct" else pounds(value))
            rows.append(latex_row(values))
    return "\n".join(rows)
