"""Summarise weighted interview frequencies by care intensity and year relative to onset."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import OUTPUTS_DIR


def weighted_interview_frequencies(panel_file):
    columns = ["reindex", "care_intensity_t", "weight_yearx"]
    panel = pd.read_stata(panel_file, columns=columns)
    interviews = panel.loc[panel["reindex"].between(-8, 8)]
    frequency = pd.crosstab(interviews["reindex"], interviews["care_intensity_t"],
                            values=interviews["weight_yearx"], aggfunc="sum")
    bands = ["0-4 hours", "5-19 hours", "20-49 hours", "50+hours"]
    return frequency.reindex(columns=bands).fillna(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=OUTPUTS_DIR / "refit/data/cleaned/generated_new.dta")
    parser.add_argument("--estimates-dir", type=Path, default=OUTPUTS_DIR / "estimates")
    args = parser.parse_args()
    args.estimates_dir.mkdir(parents=True, exist_ok=True)
    output = args.estimates_dir / "weighted_frequency.csv"
    weighted_interview_frequencies(args.panel).to_csv(output)
    print(f"Wrote weighted interview frequencies to {output}")
