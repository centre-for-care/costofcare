"""Draw S3–S6, S8, S19 and S20 from the event-year differences for individual carers."""
import argparse
from pathlib import Path
from string import ascii_lowercase
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.figure_style import MANUSCRIPT_STYLE, add_shared_legend
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.plotting import event_year_estimates, plot_effect


INDIVIDUAL = "ind_inc_deflated"
HOUSEHOLD = "hh_inc_deflated"
HOUSEHOLD_RAW = "hh_inc_deflated_raw"
OUTCOMES = [(INDIVIDUAL, "Individual Income"), (HOUSEHOLD_RAW, "Household Income")]
INTENSITIES = [("high", "High"), ("low", "Low")]


def income_panels(groups):
    return [(outcome, group, f"{label}\n({description})")
            for group, description in groups for outcome, label in OUTCOMES]


def employment_panels(outcome, label):
    employment = [("unemp", "Not Employed"), ("semp", "Self-Employed"), ("emp", "Employed")]
    return [(outcome, f"{band}_{job}", f"{label}\n({status}: {intensity} Intensity)")
            for job, status in employment for band, intensity in INTENSITIES]


FIGURES = {
    "S3": ("baseline_20_.pdf", income_panels([(b, f"{name} Intensity") for b, name in INTENSITIES])),
    "S4": ("baseline_50_.pdf", income_panels([("50_99", "50 to 99 hours"), ("100_plus", "100 plus hours")])),
    "S5": ("insidehh.pdf", income_panels([(f"{b}_hhc", f"{name} Int. Inside Care") for b, name in INTENSITIES])),
    "S6": ("outsidehh.pdf", income_panels([(f"{b}_xhhc", f"{name} Int. Outside Care") for b, name in INTENSITIES])),
    "S8": ("health.pdf", [
        (outcome, f"{band}_h", f"{label}\n({name} Intensity)")
        for outcome, label in OUTCOMES
        for band, name in [("hi", "High"), ("mhi", "Medium-High"), ("mli", "Medium-Low"), ("li", "Low")]
    ]),
    "S19": ("ind_employment.pdf", employment_panels(INDIVIDUAL, "Individual Income")),
    "S20": ("hh_employment.pdf", employment_panels(HOUSEHOLD, "Household Income")),
}


def estimate_panels(figure, series, results_dir, *, seed, start=-8):
    """Keep each panel's coefficients, intervals and estimation inputs together."""
    panels = []
    for letter, (outcome, group, _) in zip(ascii_lowercase, series):
        path = results_dir / f"w_diffs_{outcome}_{group}.csv"
        panel = event_year_estimates(path, seed=seed, start=start)
        panels.append(panel.assign(figure=figure, panel=letter, outcome=outcome, group=group))
    return panels


def export_estimates(figure, panels, tables_dir):
    columns = ["figure", "panel", "outcome", "group", "event_year", "n", "estimate", "low_ci", "high_ci"]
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
    fig.tight_layout(pad=10.8 / MANUSCRIPT_STYLE["font.size"])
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
    parser.add_argument("--data", "--results-dir", type=Path, default=PROJECT_ROOT / "data/estimates/additional")
    parser.add_argument("--output", "--output-dir", type=Path, default=OUTPUTS_DIR / "figures")
    parser.add_argument("--tables-dir", type=Path, default=OUTPUTS_DIR / "tables")
    parser.add_argument("--seed", type=int, default=2021)
    args = parser.parse_args()
    for figure, (name, series) in FIGURES.items():
        draw_appendix_figure(figure, name, series, args.data, args.output, args.tables_dir, seed=args.seed)


if __name__ == "__main__":
    main()
