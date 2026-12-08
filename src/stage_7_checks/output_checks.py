"""Verify the figure data index and compare a completed analysis with the reference release."""
import csv
from hashlib import file_digest, sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def manifest(path):
    return {name: value for value, name in
            (line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())}


def check_files(directory, expected):
    differences = []
    for name, digest in expected.items():
        path = directory / name
        if not path.is_file():
            differences.append(f"Missing {name}")
        elif checksum(path) != digest:
            differences.append(f"Different {name}")
    if differences:
        raise ValueError("\n".join(differences))


def check_figure_data(output):
    """Check every figure's intermediate files against the index created by this run."""
    estimates = output / "estimates"
    directories = {p.stem for p in (output / "figures").glob("*.pdf")}
    expected = set()
    for name in directories:
        files = {p.relative_to(estimates).as_posix() for p in (estimates / name).glob("*") if p.is_file()}
        if not files:
            raise ValueError(f"No intermediate files for {name}")
        expected.update(files)
    with (estimates / "figure_data_index.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    digests = {row["path"]: row["sha256"] for row in rows}
    if len(rows) != len(digests) or digests.keys() != expected:
        raise ValueError("The figure data index does not list each intermediate file exactly once.")
    for row in rows:
        number = row["figure"]
        stem = f"si_figure_{number[1:]}" if number.startswith("S") else f"figure_{number}"
        path = estimates / row["path"]
        if path.parent.name != stem or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Incorrect figure number or size in the index for {row['path']}")
    check_files(estimates, digests)
    return len(rows)


def fitted_digests(data):
    patterns = {"estimates/primary": "estimates/primary/*.csv",
                "estimates/additional": "estimates/additional/*.csv",
                "models/did": "models/did_*.csv",
                "profiles/baseline": "profiles/baseline/*.csv",
                "profiles/simulation/longsim": "profiles/simulation/longsim/*.csv",
                "draws": "draws/*", "models/psm": "models/psm_*.csv",
                "models/diagnostics": "models/matching_diagnostics.csv"}
    result = {}
    for group, pattern in patterns.items():
        files = sorted(p for p in data.glob(pattern) if p.is_file())
        digest = sha256()
        for path in files:
            digest.update(f"{checksum(path)}  {path.name}\n".encode())
        result[group] = {"files": len(files), "sha256": digest.hexdigest()}
    return result


def check_outputs(output, data):
    check_figure_data(output)
    check_files(output / "figures", manifest(HERE / "figures.sha256"))
    check_files(output, manifest(HERE / "tables.sha256"))
    expected = json.loads((HERE / "fitted_results.json").read_text())
    actual = fitted_digests(data)
    if actual != expected:
        changed = [k for k in sorted(actual.keys() | expected.keys()) if actual.get(k) != expected.get(k)]
        raise ValueError("Numerical files differ in " + ", ".join(changed))
    return sum(group["files"] for group in actual.values())
