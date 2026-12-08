"""Draw Figures 3, 4, S13 and S15–S17 from their numerical estimation outputs."""
import argparse
from pathlib import Path
from string import ascii_lowercase
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.plotting import event_year_estimates, variance_band_estimates
from shared.result_figures import draw_result_grid


SUBMISSION_DIR = PROJECT_ROOT / "data/estimates/primary"
SEED = 2021
DRAWS = 1000
FIGURES = {
    "3": "w_diffs_hh_and_ind_inc_deflated_wVB.pdf",
    "4": "w_diffs_inc_share_deflated_wVB.pdf",
    "S13": "w_diffs_ind_and_hh_inc_deflated_256465.pdf",
    "S15": "w_diffs_hh_and_ind_inc_deflated_3pt.pdf",
    "S16": "w_diffs_hh_and_ind_inc_deflated_5pt.pdf",
    "S17": "placebo_avs_hh_and_ind_inc_deflated.pdf",
}


def panel_groups(number):
    outcomes = [("ind_inc_deflated", "Individual Income"), ("hh_inc_deflated", "Household Income")]
    if number == "4":
        outcomes = [("inc_share", "Income share gap (percentage points)")]
    if number == "S13":
        ages = [("25", "Under 25"), ("25-64", "Age 25–65"), ("65", "Over 65")]
        groups = [(f"{band}_{age}", f"{label}: {band.title()} Intensity")
                  for band in ("high", "low") for age, label in ages]
    else:
        window = {"S15": "3pt", "S16": "5pt"}.get(number, "")
        bands = [("hi", "High"), ("mhi", "Medium-High"), ("mli", "Medium-Low"), ("li", "Low")]
        groups = [(band + window, f"{label} Intensity") for band, label in bands]
    return [(outcome, group, f"{label}\n({group_label})")
            for outcome, label in outcomes for group, group_label in groups]


def draw_effects(results_dir, figures_dir, tables_dir, *, seed=SEED, numbers=None):
    """Resample the available case-level effects or matched-case placebo averages within each year."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for number, filename in FIGURES.items():
        if numbers is not None and number not in numbers:
            continue
        series = panel_groups(number)
        variance_band = number in ("3", "4")
        placebo = number == "S17"
        prefix = "placebo_avs" if placebo else "w_diffs"
        intervals = []
        for letter, (outcome, group, _) in zip(ascii_lowercase, series):
            suffix = f"{outcome}_{group}.csv"
            source = results_dir / f"{prefix}_{suffix}"
            estimates = event_year_estimates(source, seed=seed, iterations=DRAWS)
            if variance_band:
                band = variance_band_estimates(source, results_dir / f"boots_vars_{suffix}")
                estimates = estimates.join(band[["vb_low_ci", "vb_high_ci"]], validate="one_to_one")
            intervals.append(estimates[["low_ci", "high_ci"]])
            records.append(estimates.assign(figure=number, panel=letter, outcome=outcome, group=group))
        draw_result_grid(results_dir, figures_dir, filename, series, kind="placebo" if placebo else "effect",
                         variance_band=variance_band, columns=3 if number == "S13" else 2,
                         separator=number == "3", intervals_by_panel=intervals)

    table = pd.concat(records).rename_axis("event_year").reset_index()
    columns = ["figure", "panel", "outcome", "group", "event_year", "n", "estimate", "low_ci",
               "high_ci", "vb_low_ci", "vb_high_ci"]
    table.reindex(columns=columns).to_csv(tables_dir / "effect_estimates.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR / "figures")
    parser.add_argument("--tables-dir", type=Path, default=OUTPUTS_DIR / "tables")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    draw_effects(args.results_dir, args.output_dir, args.tables_dir, seed=args.seed)


if __name__ == "__main__":
    main()
