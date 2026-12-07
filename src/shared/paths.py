from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def output_dir(name: str) -> Path:
    """Return a repository output directory, creating it when necessary."""
    directory = OUTPUTS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def baseline_cohort_paths(outcome_prefix, intensity):
    """Find a complete pair from the current preprocessing layout or a legacy run."""
    treated = f"{outcome_prefix}_t_{intensity}.csv"
    control = f"{outcome_prefix}_c_full.csv"
    for directory in (DATA_DIR / "strata", DATA_DIR / "byintensity"):
        if (directory / treated).is_file() and (directory / control).is_file():
            return directory / treated, directory / control
    raise FileNotFoundError(
        f"Expected {treated} and {control} together in {DATA_DIR / 'strata'} "
        f"or {DATA_DIR / 'byintensity'}. Run the survey preprocessing notebook first."
    )
