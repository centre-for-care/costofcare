"""Prepare UKHLS interviews and fit the care-setting and employment models."""
import os
from pathlib import Path
import subprocess
import sys


SRC = Path(__file__).resolve().parents[1]
SURVEY_FIGURES = frozenset({"S5", "S6", "S19", "S20"})


def refit_appendix(root, work_dir, figures):
    """Return the directory of fresh case-level gaps for the requested figures."""
    selected = SURVEY_FIGURES.intersection(figures)
    if not selected:
        raise ValueError("Select S5, S6, S19 or S20 for a survey refit.")
    root, work_dir = Path(root).resolve(), Path(work_dir).resolve()
    if root == work_dir:
        raise ValueError("Choose a separate work directory for the derived survey fits.")
    estimates = work_dir / "data/estimates"
    # Keep the linear algebra in the same single-thread configuration as the release fit.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, SRC / "preprocessing/prepare_paper_panel.py",
                    "--root", root, "--work-dir", work_dir], env=env, check=True)
    fit = [sys.executable, SRC / "estimation/fit_manuscript_effects.py", "--root", work_dir,
           "--output-dir", estimates, "--donor-draws", "0"]
    if selected.intersection({"S5", "S6"}):
        subprocess.run([*fit, "--family", "setting"], env=env, check=True)
    employment = selected.intersection({"S19", "S20"})
    if employment:
        outcome = {"S19": "ind_inc_deflated", "S20": "hh_inc_deflated_raw"}
        arguments = ["--outcome", outcome[next(iter(employment))]] if len(employment) == 1 else []
        subprocess.run([*fit, "--family", "employment", *arguments], env=env, check=True)
    return estimates / "additional"
