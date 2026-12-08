"""Generate the 18 main and supplementary tables from UKHLS inputs and model results."""
import argparse
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import PROJECT_ROOT
from tables import comparison_tables, descriptive_table, synthetic_control_tables, variable_dictionary


# Each layout holds the column headings and table environment. All results, including
# goodness-of-fit statistics and sample sizes, are supplied by the numerical builders.
TABLES = {
    "1": ("descriptive", "descr", "Descriptive Statistics."),
    "2": ("year_three", "ATT_year3", "Aggregated Results for Inflation-Adjusted Individual and Household Income."),
    "S1": ("dictionary", "table:variables", "Variable Descriptions."),
    "S2": ("counts", "care_type", "Sample Distribution by Caregiving Type and Intensity Relative to Event Time."),
    "S3": ("event", "tab:ind_ATT", "Individual Synthetic Control---Inflation-Adjusted Individual Income."),
    "S4": ("event", "tab:hh_ATT", "Individual Synthetic Control---Inflation-Adjusted Household Income."),
    "S5": ("penalty", "caregiving_penalty", "Income Through the First Care Report and the Income Penalty in Years 1--6."),
    "S6": ("event", "tab:psm_ii", "Propensity Score Matching---Inflation-Adjusted Individual Income."),
    "S7": ("event", "tab:psm_hh2", "Propensity Score Matching---Inflation-Adjusted Household Income."),
    "S8": ("event", "tab:diff-in-diff", "Difference-in-Differences---Inflation-Adjusted Individual Income."),
    "S9": ("event", "tab:diff-in-diff-household", "Difference-in-Differences---Inflation-Adjusted Household Income."),
    "S10": ("pretrends", "table:paralleltrend", "Difference-in-Differences---Tests of the Parallel Trends Assumption."),
    "S11": ("subgroups", "tab:caregiving_penalty_gender", "Relative Caring Penalty by Sex---Individual Income."),
    "S12": ("subgroups", "tab:caregiving_penalty_gender_hh", "Relative Caring Penalty by Sex---Household Income."),
    "S13": ("subgroups", "tab:caregiving_penalty_ethnicity", "Relative Caring Penalty by Ethnicity---Individual Income."),
    "S14": ("subgroups", "tab:caregiving_penalty_ethnicity_hh", "Relative Caring Penalty by Ethnicity---Household Income."),
    "S15": ("subgroups", "tab:caregiving_penalty_age", "Relative Caring Penalty by Age---Individual Income."),
    "S16": ("subgroups", "tab:caregiving_penalty_age_hh", "Relative Caring Penalty by Age---Household Income."),
}

PENALTY_NOTE = (
    "Each observed and synthetic trajectory averages the survey-weighted case values within an event year. "
    "Income through the first care report is observed income averaged over years $-8$ to 0. "
    "Mean monthly loss averages synthetic minus observed income over years 1 to 6 after the first report. "
    "The transition interview (year 0) contributes only to the reference. "
    "Each event year receives equal weight. The percentage is 100 times mean loss divided by mean "
    "reference income, calculated before rounding. A negative loss indicates a gain. "
    "Amounts are in 2015 pounds."
)
ISC_NOTE = (
    "Entries are mean case-level, survey-weighted income gaps in 2015 pounds per month. Parentheses give "
    "one-sample $t$ statistics using the carers observed in that event year. Stars denote two-sided tests "
    "with $^{*}p<0.05$, $^{**}p<0.01$ and $^{***}p<0.001$. Mean pre-care RMSPE is the average of "
    "each carer's root mean squared unweighted income gap over their observed years from $-8$ to $-1$ "
    r"(Equation~\ref{mrmspe})."
)
SOURCE = " Source: UKHLS waves 1--12, authors' calculations."


def note(number, frame):
    if number == "1":
        return ("Columns group carers by weekly hours of care at onset. Carers who reported variable hours "
                "at onset are excluded from these four bands. Means pool interviews across UKHLS "
                "waves 1--12, including interviews before and after onset, using the survey weight and the "
                "available responses for each measure. Binary characteristics are proportions. Education proportions "
                "exclude respondents without a classified qualification. The final row "
                "counts distinct participants in each group before weighting or exclusions for missing responses. "
                "Matching covariates are age, sex, partnership, ethnicity, education, employment and household size. "
                "The dependent-child measure describes family composition.")
    if number == "2":
        return ("Estimates are monthly income differences from the synthetic controls three years after "
                "care began. Limits are pointwise 95\\% percentile intervals from 1,000 within-year bootstrap "
                "resamples (seed 2021). Amounts are rounded to the nearest pound." + SOURCE)
    if number == "S1":
        return ""
    if number == "S2":
        return ("Counts are carers contributing an individual-income estimate in each event year. The baseline "
                "uses gross labour income. The care-setting columns use net personal income and group carers by "
                "whether they provided care only outside or only inside their household at onset. Weekly care hours refer to onset. "
                "The baseline also includes carers outside those two subsets." + SOURCE)
    if number in ("S3", "S4"):
        return ISC_NOTE + SOURCE
    if number in ("S6", "S7", "S8", "S9", "S10"):
        return comparison_tables.note(number, frame) + SOURCE
    pooled = ("HI denotes at least 20 hours of care per week at onset and LI denotes fewer than 20. "
              if number != "S5" else "")
    return pooled + PENALTY_NOTE + SOURCE


def layouts():
    template = Path(__file__).with_name("layouts.tex.in").read_text()
    parts = re.split(r"^%% layout (\w+)\n", template, flags=re.MULTILINE)
    return dict(zip(parts[1::2], (body.rstrip() for body in parts[2::2]), strict=True))


def render(number, frame, body, formats):
    layout, label, title = TABLES[number]
    return (formats[layout].replace("@@TITLE@@", title).replace("@@LABEL@@", label)
            .replace("@@NOTE@@", note(number, frame)).replace("@@ROWS@@", body))


ENVIRONMENT = re.compile(
    r"^[ \t]*\\begin\{(?P<env>table|longtable)\}.*?^[ \t]*\\end\{(?P=env)\}[ \t]*$",
    re.MULTILINE | re.DOTALL,
)


def insert_tables(source, fragments):
    by_label = {label: number for number, (_, label, _) in TABLES.items()}
    seen = set()

    def substitute(match):
        labels = re.findall(r"\\label\{([^}]+)\}", match.group())
        known = [by_label[label] for label in labels if label in by_label]
        if len(known) != 1 or known[0] in seen:
            raise ValueError(f"Expected one unique manuscript table label, found {labels}")
        number = known[0]
        seen.add(number)
        return fragments[number]

    updated = ENVIRONMENT.sub(substitute, source)
    if seen != fragments.keys():
        raise ValueError(f"Missing manuscript tables: {sorted(fragments.keys() - seen)}")
    return updated


def write_if_changed(path, contents):
    if path.exists() and path.read_bytes() == contents:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            temporary.write(contents)
        if path.exists():
            os.chmod(staged, path.stat().st_mode & 0o777)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project containing the data and estimation inputs")
    parser.add_argument("--output-dir", type=Path, help="Defaults to outputs/tables/manuscript under the project root")
    parser.add_argument("--primary-estimates", type=Path, help="Baseline and subgroup case-level matrices")
    parser.add_argument("--additional-estimates", type=Path, help="Care-setting and sensitivity matrices")
    parser.add_argument("--survey-estimates", type=Path, help="Freshly fitted care-setting matrices for S2 (default: fit from survey waves)")
    parser.add_argument("--tables", choices=TABLES, nargs="+", help="Build a subset of the manuscript tables")
    parser.add_argument("--survey-root", type=Path, help="Project containing original UKHLS files when separate from the panel")
    parser.add_argument("--model-inputs", type=Path, help="Directory of native Stata fit summaries")
    parser.add_argument("--refit-stata", action="store_true", help="Refit the matching and difference-in-differences models in Stata")
    parser.add_argument("--stata", help="Path to the Stata executable")
    parser.add_argument("--ado-dir", type=Path, help="Optional directory containing the required user-written Stata commands")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--check-manuscript", type=Path, help="Check all 18 inline table fragments in this main.tex")
    destination.add_argument("--update-manuscript", type=Path, help="Replace only the 18 labelled table environments in this main.tex")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output_dir or root / "outputs/tables/manuscript"
    model_inputs = args.model_inputs or (root / "outputs/refit/models" if args.refit_stata else root / "data/models")
    selected = set(args.tables or TABLES)
    if (args.update_manuscript or args.check_manuscript) and selected != set(TABLES):
        parser.error("Manuscript comparison or replacement requires the complete set of 18 tables.")
    if args.refit_stata:
        comparison_tables.refresh_inputs(root, model_inputs, args.stata, args.ado_dir)
    required_fits = ["psm_ind.csv", "psm_hh.csv", "did_ind.csv", "did_hh.csv"]
    required_fits += [f"did_{outcome}_g{group}_events.csv"
                      for outcome in ("ind", "hh") for group in range(1, 5)]
    missing = [name for name in required_fits if not (model_inputs / name).is_file()]
    comparisons = {"S6", "S7", "S8", "S9", "S10"}
    if missing and selected.intersection(comparisons):
        parser.error(f"Missing numerical fits in {model_inputs}: {', '.join(missing)}. "
                     "Use --refit-stata to calculate them, or --model-inputs to select saved model outputs.")
    frames = {}
    fragments = {}
    formats = layouts()
    survey_root = args.survey_root or root
    builders = [
        (descriptive_table, {"1"}, (root, survey_root)),
        (variable_dictionary, {"S1"}, (survey_root,)),
        (synthetic_control_tables, set(TABLES) - {"1", "S1"} - comparisons,
         (root, args.primary_estimates, args.additional_estimates, selected, args.survey_estimates, survey_root)),
        (comparison_tables, comparisons, (root, model_inputs)),
    ]
    for module, numbers, inputs in builders:
        if not selected.intersection(numbers):
            continue
        data = module.build(*inputs)
        for number, frame in data.items():
            if number not in selected:
                continue
            if number in frames or frame.empty:
                raise ValueError(f"Duplicate or empty manuscript table {number}")
            frames[number] = frame
            fragments[number] = render(number, frame, module.render(number, frame), formats)
    if frames.keys() != selected:
        raise ValueError(f"Table inventory differs from the manuscript: {set(frames) ^ selected}")
    target = args.check_manuscript or args.update_manuscript
    if target:
        original = target.read_text()
        revised = insert_tables(original, fragments)
        if args.check_manuscript and revised != original:
            raise SystemExit(f"Inline tables differ from the calculated results in {target}.")
    for number in frames:
        write_if_changed(output / f"table_{number}.csv", frames[number].to_csv(index=False).encode())
        write_if_changed(output / f"table_{number}.tex", (fragments[number] + "\n").encode())
    if args.update_manuscript and original != revised:
        if target.read_text() != original:
            raise RuntimeError(f"The manuscript changed during calculation: {target}")
        write_if_changed(target, revised.encode())
    print(f"Generated {len(frames)} manuscript tables in {output}")


if __name__ == "__main__":
    main()
