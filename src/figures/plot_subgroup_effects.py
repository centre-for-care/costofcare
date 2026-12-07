"""Rebuild Figures S9 and S11 from the submission estimates and the original interval artwork."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import OUTPUTS_DIR, PROJECT_ROOT
from shared.published_geometry import published_intervals, vector_panels
from shared.result_figures import draw_result_grid


FIGURES = {
    "w_diffs_ind_and_hh_inc_deflated_mf.pdf": (
        "2edcbebd86e3c13b4b01bf775efc61645dd69cad6c4a5819ca9349d7dc6ba8a4",
        (("f", "Female"), ("m", "Male")),
    ),
    "w_diffs_hh_and_ind_inc_deflated_wnw.pdf": (
        "fbe06fab45cc617fc1c63c604543e9c94ddb1df6ca3188afca46889fecfaafb5",
        (("w", "White"), ("nw", "Non-White")),
    ),
}
# These four panels had no correctly assigned interval artwork in the submission.
CORRECTED_INPUTS = {
    "ind_inc_deflated_low_m": "c38c5e53b34659fc63d2a5791d2f8e61733349854b455e011aee831469f549fc",
    "hh_inc_deflated_low_m": "8d3b7187366cfc9bbf31006a16e36204ddea13b5652dc77e876cee578622c7b7",
    "ind_inc_deflated_low_nw": "945f811e8869b5d3a96d6697936ce3db740f1c82a276fc6864c6bcbfae3b671c",
    "hh_inc_deflated_low_nw": "653d328ffa61e04db467f8a7c878a8c6cc292df13559041a0301b772ec8a6eb0",
}


def draw_subgroup_figure(filename, source_hash, groups, originals, results_dir, output_dir):
    source = originals / filename
    data = source.read_bytes()
    if sha256(data).hexdigest() != source_hash:
        raise ValueError(f"Expected the original submission PDF for {source}")
    with pymupdf.open(stream=data, filetype="pdf") as document:
        geometry = vector_panels(document[0])

    outcomes = (("ind_inc_deflated", "Individual Income"), ("hh_inc_deflated", "Household Income"))
    series = [
        (outcome, f"{band}_{group}", f"{label}\n({group_label}: {band.title()} Intensity)")
        for outcome, label in outcomes for band in ("high", "low") for group, group_label in groups
    ]
    intervals = []
    for (outcome, suffix, _), panel in zip(series, geometry, strict=True):
        key = f"{outcome}_{suffix}"
        estimates = results_dir / f"w_diffs_{key}.csv"
        if key in CORRECTED_INPUTS:
            if sha256(estimates.read_bytes()).hexdigest() != CORRECTED_INPUTS[key]:
                raise ValueError(f"Expected the low-intensity submission estimates for {estimates}")
            # plot_effect calculates these intervals from the low-intensity carer differences.
            intervals.append(None)
        else:
            means = pd.read_csv(estimates, index_col=0).sort_index().loc[-8:6].mean(axis=1)
            intervals.append(published_intervals(panel, means))
    draw_result_grid(results_dir, output_dir, filename, series, published_intervals=intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "new/outputs/original_he_submission")
    parser.add_argument("--originals", type=Path,
                        default=PROJECT_ROOT / "local/Cost_Of_Care_old_dropbox_backup/figures/charlie")
    parser.add_argument("--output-dir", "--output", type=Path, default=OUTPUTS_DIR / "figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, (source_hash, groups) in FIGURES.items():
        draw_subgroup_figure(name, source_hash, groups, args.originals, args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
