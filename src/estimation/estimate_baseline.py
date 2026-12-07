"""Estimate the baseline individual synthetic controls by outcome and care intensity."""

import argparse
from pathlib import Path
import sys

import pandas as pd

source_dir = str(Path(__file__).resolve().parents[1])
if source_dir not in sys.path:
    sys.path.insert(0, source_dir)

from costofcare.paths import baseline_cohort_paths, DATA_DIR, OUTPUTS_DIR
from costofcare.survey import load_cohort_samples
from costofcare.synthetic_control import isc


def run_isc(clean_t, clean_c, target_var, out_suffix, k_n=10, placebo=False):
    """Fit one cohort, save its result CSVs, and return the same frames for notebooks."""
    print(f"Estimating {target_var} ({out_suffix})")
    samples = load_cohort_samples(clean_t, clean_c, target_var)
    estimates = isc(samples, penalized=True, reduction=True, k_n=k_n, placebo=placebo)
    if not estimates["diffs"]:
        raise ValueError(f"No estimable carers in {clean_t} using {clean_c}")

    series_names = ["diffs", "w_diffs", "treats", "w_treats", "synths", "w_synths"]
    if placebo:
        series_names.append("placebo_avs")
    results = {name: pd.concat(estimates[name], axis=1).sort_index() for name in series_names}
    results["boots_vars"] = pd.concat(estimates["boots_vars"], axis=1).mean(axis=1).sort_index()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for name, values in results.items():
        values.to_csv(OUTPUTS_DIR / f"{name}_{target_var}_{out_suffix}.csv")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    outcomes = {
        "ii": "ind_inc_deflated",
        "hhi": "hh_inc_deflated",
        "hhiraw": "hh_inc_deflated_raw",
        "is": "inc_share",
    }
    parser.add_argument("--outcome", choices=outcomes, help="Estimate one prepared outcome.")
    parser.add_argument("--placebo", action="store_true", help="Also estimate the placebo paths.")
    args = parser.parse_args()
    selected = [args.outcome] if args.outcome else list(outcomes)
    if args.outcome is None and not any(
        path.is_file()
        for folder in ("strata", "byintensity")
        for path in (DATA_DIR / folder).glob("hhiraw_*.csv")
    ):
        selected.remove("hhiraw")
        print(
            "Raw household-income cohorts are absent. Rebuild the survey cohorts to include this outcome."
        )
    for prefix in selected:
        target = outcomes[prefix]
        for intensity in ("hi", "mhi", "mli", "li"):
            treated, controls = baseline_cohort_paths(prefix, intensity)
            run_isc(treated, controls, target, intensity, k_n=10, placebo=args.placebo)


if __name__ == "__main__":
    main()
