"""Draw S9 and S11 from each subgroup's individual carer–synthetic differences."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.recreate_appendix_income import estimate_panels, export_estimates
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.result_figures import draw_result_grid


FIGURES = {
    "S9": ("w_diffs_ind_and_hh_inc_deflated_mf.pdf", (("f", "Female"), ("m", "Male"))),
    "S11": ("w_diffs_hh_and_ind_inc_deflated_wnw.pdf", (("w", "White"), ("nw", "Non-White"))),
}


def subgroup_panels(groups):
    outcomes = (("ind_inc_deflated", "Individual Income"), ("hh_inc_deflated", "Household Income"))
    return [
        (outcome, f"{band}_{group}", f"{label}\n({group_label}: {band.title()} Intensity)")
        for outcome, label in outcomes for band in ("high", "low") for group, group_label in groups
    ]


def draw_subgroups(results_dir, figures_dir, tables_dir, *, seed=2021, numbers=None):
    figures_dir.mkdir(parents=True, exist_ok=True)
    for figure, (filename, groups) in FIGURES.items():
        if numbers is not None and figure not in numbers:
            continue
        series = subgroup_panels(groups)
        panels = estimate_panels(figure, series, results_dir, seed=seed)
        draw_result_grid(results_dir, figures_dir, filename, series, intervals_by_panel=panels)
        export_estimates(figure, panels, tables_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "data/estimates/primary")
    parser.add_argument("--output-dir", "--output", type=Path, default=OUTPUTS_DIR / "figures")
    parser.add_argument("--tables-dir", type=Path, default=OUTPUTS_DIR / "tables")
    parser.add_argument("--seed", type=int, default=2021)
    args = parser.parse_args()
    draw_subgroups(args.results_dir, args.output_dir, args.tables_dir, seed=args.seed)


if __name__ == "__main__":
    main()
