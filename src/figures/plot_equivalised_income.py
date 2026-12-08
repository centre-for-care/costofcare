"""Draw Figure S7 and export its event-year estimates from the same seeded bootstrap."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.plotting import bootstrap_intervals
from shared.result_figures import draw_result_grid, inputs_present


FIGURE = "w_diffs_hh_inc_deflated_eq.pdf"
BANDS = (("hi", "50+"), ("mhi", "20–49"), ("mli", "5–19"), ("li", "0–4"))
SEED = 2021
DRAWS = 1000


def draw_equivalised_income(results_dir, figures_dir, tables_dir, *, seed=SEED):
    files = [results_dir / f"w_diffs_hh_inc_deflated_{band}_eq.csv" for band, _ in BANDS]
    if not inputs_present(files, FIGURE, results_dir):
        return False

    series, intervals, estimates = [], [], []
    for (band, hours), file in zip(BANDS, files):
        gaps = pd.read_csv(file, index_col="year").sort_index().loc[-8:6]
        if not gaps.index.equals(pd.Index(range(-8, 7))):
            raise ValueError(f"Expected one row per event year from −8 to 6 in {file}")
        gaps.index = gaps.index.astype(int)
        ci = bootstrap_intervals(gaps, iterations=DRAWS, seed=seed)
        intervals.append(ci)
        estimates.append(ci.assign(weekly_care_hours=hours, carers=gaps.count(axis=1),
                                   att_gbp_per_month=gaps.mean(axis=1)))
        series.append(("hh_inc_deflated", f"{band}_eq", f"Equivalised household income\n({hours} hours/week)"))

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    draw_result_grid(results_dir, figures_dir, FIGURE, series, intervals_by_panel=intervals, first_letter="e")
    columns = ["weekly_care_hours", "event_year", "carers", "att_gbp_per_month", "low_ci", "high_ci"]
    table = pd.concat(estimates).rename_axis("event_year").reset_index()
    table.to_csv(tables_dir / "equivalised_household_income_estimates.csv", columns=columns, index=False)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "data/estimates/additional")
    parser.add_argument("--output-root", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not draw_equivalised_income(args.results_dir, args.output_root / "figures",
                                   args.output_root / "tables", seed=args.seed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
