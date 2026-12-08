from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def output_dir(name: str) -> Path:
    """Return a repository output directory, creating it when necessary."""
    directory = OUTPUTS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory
