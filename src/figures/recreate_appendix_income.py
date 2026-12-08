"""Draw S3–S6, S8, S19 and S20 from the event-year differences for individual carers."""
import argparse
from pathlib import Path
from string import ascii_lowercase
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimation.refit_appendix import SURVEY_FIGURES, refit_appendix
from shared.figure_style import MANUSCRIPT_STYLE, add_shared_legend
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.plotting import event_year_estimates, plot_effect


INDIVIDUAL = "ind_inc_deflated"
HOUSEHOLD = "hh_inc_deflated"
HOUSEHOLD_RAW = "hh_inc_deflated_raw"
OUTCOMES = [(INDIVIDUAL, "Individual Income"), (HOUSEHOLD_RAW, "Household Income")]
INTENSITIES = [("high", "High"), ("low", "Low")]
CARE_HOURS = [("high", "20+"), ("low", "0–19")]
EMPLOYMENT_TIMING = {"S19": "last_three_pre_care_interviews", "S20": "current_interview"}
EMPLOYMENT_AXIS = {"S19": "Gross labour income gap (£/month)",
                   "S20": "OECD-equivalised net household income gap (£/month)"}
NET_INCOME = {INDIVIDUAL: "ind_inc_net_deflated", HOUSEHOLD_RAW: "hh_inc_net_deflated"}


def income_panels(groups):
    return [(outcome, group, f"{label}\n({description})")
            for group, description in groups for outcome, label in OUTCOMES]


def setting_panels(suffix, setting):
    outcomes = [(INDIVIDUAL, "Net personal income gap (£/month)"),
                (HOUSEHOLD_RAW, "Net household income gap (£/month)")]
    return [(outcome, f"{band}_{suffix}", f"{label}\n{setting} household only\n{hours} hours/week at onset")
            for band, hours in CARE_HOURS for outcome, label in outcomes]


def employment_panels(outcome, timing):
    employment = [("unemp", "Not employed"), ("semp", "Self-employed"), ("emp", "Employed")]
    return [(outcome, f"{band}_{job}", f"{status} {timing}\n{hours} hours/week at onset")
            for job, status in employment for band, hours in CARE_HOURS]


FIGURES = {
    "S3": ("baseline_20_.pdf", income_panels([(b, f"{name} Intensity") for b, name in INTENSITIES])),
    "S4": ("baseline_50_.pdf", income_panels([("50_99", "50 to 99 hours"), ("100_plus", "100 plus hours")])),
    "S5": ("insidehh.pdf", setting_panels("hhc", "Inside")),
    "S6": ("outsidehh.pdf", setting_panels("xhhc", "Outside")),
    "S8": ("health.pdf", [
        (outcome, f"{band}_h", f"{label}\n({name} Intensity)")
        for outcome, label in OUTCOMES
        for band, name in [("hi", "High"), ("mhi", "Medium-High"), ("mli", "Medium-Low"), ("li", "Low")]
    ]),
    "S19": ("ind_employment.pdf", employment_panels(INDIVIDUAL, "before care")),
    "S20": ("hh_employment.pdf", employment_panels(HOUSEHOLD, "at interview")),
}


def estimate_panels(figure, series, results_dir, *, seed, start=-8):
    """Keep each panel's coefficients, intervals and estimation inputs together."""
    panels = []
    for letter, (outcome, group, _) in zip(ascii_lowercase, series):
        path = results_dir / f"w_diffs_{outcome}_{group}.csv"
        panel = event_year_estimates(path, seed=seed, start=start)
        # Several historical filenames use the baseline variable name for a net-income fit.
        measure = NET_INCOME[outcome] if figure in ("S5", "S6") else outcome
        if figure == "S20":
            measure = "hh_inc_net_oecd_deflated"
        panel = panel.assign(figure=figure, panel=letter, outcome=measure, group=group)
        if figure in EMPLOYMENT_TIMING:
            panel["employment_timing"] = EMPLOYMENT_TIMING[figure]
        panels.append(panel)
    return panels


def export_estimates(figure, panels, tables_dir):
    columns = ["figure", "panel", "outcome", "group", "event_year", "n", "estimate", "low_ci", "high_ci"]
    if figure in EMPLOYMENT_TIMING:
        columns.append("employment_timing")
    tables_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(panels).reset_index().to_csv(tables_dir / f"{figure}_estimates.csv", columns=columns, index=False)


@plt.rc_context(MANUSCRIPT_STYLE)
def draw_appendix_figure(figure, filename, series, results_dir, figures_dir, tables_dir, *, seed):
    rows = len(series) // 2
    # The employment figures display three pre-onset years. Other figures display eight.
    first_year = -3 if figure in ("S19", "S20") else -8
    panels = estimate_panels(figure, series, results_dir, seed=seed, start=first_year)
    fig, axes = plt.subplots(rows, 2, figsize=(14, {2: 8, 3: 13.2, 4: 16.5}[rows]))
    for i, ((outcome, group, label), panel, ax) in enumerate(zip(series, panels, axes.flat, strict=True)):
        path = results_dir / f"w_diffs_{outcome}_{group}.csv"
        handles = plot_effect(path, ax, label, f"{ascii_lowercase[i]}.", intervals=panel, start_year=first_year)
    # Keep the original 10.8-point outer padding at the manuscript's 15-point base size.
    if figure in EMPLOYMENT_AXIS:
        fig.supylabel(EMPLOYMENT_AXIS[figure], x=0.008, fontsize=17)
    fig.tight_layout(pad=10.8 / MANUSCRIPT_STYLE["font.size"],
                     w_pad=1.3 if figure in SURVEY_FIGURES else None)
    if figure not in SURVEY_FIGURES:
        fig.subplots_adjust(wspace=0.25)
    if rows > 2:
        fig.subplots_adjust(hspace=0.45)
    if figure == "S8":
        middle = (axes[1, 0].get_position().y0 + axes[2, 0].get_position().y1) / 2
        for y in (middle - 0.004, middle + 0.004):
            fig.add_artist(plt.Line2D([0.08, 0.98], [y, y], transform=fig.transFigure,
                                     color="black", linewidth=1.5, alpha=0.3))
    add_shared_legend(fig, handles)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / filename, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    export_estimates(figure, panels, tables_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project containing the raw survey inputs")
    parser.add_argument("--data", "--results-dir", type=Path, help="Additional estimates for S3, S4 and S8")
    parser.add_argument("--survey-estimates", type=Path,
                        help="Already refitted UKHLS gap matrices for S5, S6, S19 and S20. "
                             "By default, fit these figures directly from the survey waves.")
    parser.add_argument("--output", "--output-dir", type=Path, default=OUTPUTS_DIR / "figures")
    parser.add_argument("--tables-dir", type=Path, default=OUTPUTS_DIR / "tables")
    parser.add_argument("--seed", type=int, default=2021)
    args = parser.parse_args()
    additional = args.data or args.root / "data/estimates/additional"
    with TemporaryDirectory() as scratch:
        survey_estimates = args.survey_estimates or refit_appendix(args.root, scratch, SURVEY_FIGURES)
        for figure, (name, series) in FIGURES.items():
            inputs = survey_estimates if figure in SURVEY_FIGURES else additional
            draw_appendix_figure(figure, name, series, inputs, args.output, args.tables_dir, seed=args.seed)


if __name__ == "__main__":
    main()
