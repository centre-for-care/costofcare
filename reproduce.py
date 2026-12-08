"""Reproduce and verify the Cost of Care manuscript from a project checkout."""
import argparse
from hashlib import file_digest
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
REFERENCES = SRC / "replication"
SURVEY = Path("data/bhp_ukhls_data_stata/UKDA-6614-stata")


def hashes(path):
    return {name: checksum for checksum, name in
            (line.split(maxsplit=1) for line in path.read_text().splitlines() if line.strip())}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def discrepancies(directory, expected):
    failed = []
    for filename, expected_hash in expected.items():
        path = directory / filename
        if not path.is_file():
            failed.append(f"Missing {filename}")
        elif checksum(path) != expected_hash:
            failed.append(f"Different {filename}")
    return failed


def require_files(directory, manifest):
    failed = discrepancies(directory, manifest)
    if failed:
        raise ValueError("\n".join(failed) + f"\n{len(failed)} missing or different file(s) under {directory}")


def paper_outputs():
    result = hashes(REFERENCES / "published_tables.sha256")
    for name, value in hashes(SRC / "figures/manuscript_figures.sha256").items():
        result["figures/" + name] = value
    return result


def pack(args):
    manifest = hashes(REFERENCES / "published_inputs.sha256")
    destination = args.archive.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new private archive path. {destination} already exists.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        with staged.open("wb") as out, gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=3) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for name, expected in manifest.items():
                    source = args.source / name
                    if not source.is_file() or checksum(source) != expected:
                        raise ValueError(f"Original numerical input missing or changed: {source}")
                    header = tarfile.TarInfo(name)
                    header.size = source.stat().st_size
                    header.mode = 0o600
                    with source.open("rb") as stream:
                        archive.addfile(header, stream)
        # An interrupted pack never installs a partially written archive.
        os.link(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Packed {len(manifest)} private numerical and survey files in {destination}")


def run(script, *args):
    subprocess.run([sys.executable, str(SRC / script), *map(str, args)], check=True)


def build_published(args):
    source = args.inputs.resolve()
    destination = args.output.resolve()
    expected = paper_outputs()
    require_files(source, hashes(REFERENCES / "published_inputs.sha256"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".paper-build-") as staging:
        stage = Path(staging)
        product = stage / "results"
        product.mkdir()
        run("tables/build_manuscript_tables.py", "--root", source,
            "--output-dir", product / "tables/manuscript")
        run("figures/build_manuscript_figures.py", "--root", source,
            "--output-dir", product / "figures", "--tables-dir", product / "tables", "--check")
        require_files(product, expected)
        if destination.exists():
            # A checkout may already contain some completed manuscript outputs.
            # Publish only verified products, preserving other local files.
            for name, digest in expected.items():
                target = destination / name
                if target.is_file() and checksum(target) == digest:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                (product / name).replace(target)
        else:
            product.rename(destination)
        require_files(destination, expected)
    print(f"Verified 27 figures, 18 numerical tables, 18 typeset tables and 12 figure data exports in {destination}")


def inspect_inputs(args):
    source = args.inputs.resolve()
    if args.mode == "published":
        require_files(source, hashes(REFERENCES / "published_inputs.sha256"))
        print(f"Verified all inputs for the published results in {source}")
        return
    from src.preprocessing.prepare_paper_panel import HOUSEHOLD, WAVES
    import pandas as pd

    individual = [SURVEY / f"stata/ukhls/{letter}_indresp.dta" for letter in WAVES]
    household = [SURVEY / f"stata/ukhls/{letter}_hhresp.dta" for letter in WAVES]
    release = hashes(REFERENCES / "published_inputs.sha256")
    required = [*individual, Path("data/inflation/cpih_uk_88_23.csv")]
    if not (source / household[0]).is_file():
        required.append(SURVEY / "mrdoc/ukda_data_dictionaries/ukhls/a_hhresp_ukda_data_dictionary.rtf")
    failed = discrepancies(source, {p.as_posix(): release[p.as_posix()] for p in required})
    missing = [p.as_posix() for p in household if not (source / p).is_file()]
    for letter, path in zip(WAVES, household, strict=True):
        if (source / path).is_file():
            with pd.read_stata(source / path, iterator=True) as reader:
                absent = sorted({f"{letter}_{name}" for name in HOUSEHOLD} - reader.variable_labels().keys())
            if absent:
                failed.append(f"{path.as_posix()} missing columns {', '.join(absent)}")
    print(json.dumps({"individual_waves_present": sum((source / p).is_file() for p in individual),
                      "household_waves_present": len(WAVES) - len(missing), "missing_household_waves": missing,
                      "survey_or_CPIH_discrepancies": failed,
                      "historical_random_draws": "Original Monte Carlo assignments and donor-bootstrap RNG state unverified",
                      "historical_reference_fits": {
                          "S3/S4/S8": "Household alternative-run eligibility and donor pools unverified",
                          "S5/S6": "Original household outcome and exact care-setting fits unverified",
                          "S18": "Exact reference fit and random treatment assignments unverified",
                          "S19/S20": "Original employment cohort and donor selection unverified; household outcome also unresolved",
                      },
                      "historical_simulation": "S1 needs the historical simulated populations or Python random states",
                      "historical_timings": "S1 elapsed times are measurements of the original machine"}, indent=2))
    if missing or failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    p = actions.add_parser("check-inputs", help="Check raw survey coverage or the complete published numerical package")
    p.add_argument("--mode", choices=["raw", "published"], default="raw")
    p.add_argument("--inputs", type=Path, default=ROOT, help="Project containing data/ (defaults to this checkout)")
    p.set_defaults(function=inspect_inputs)
    p = actions.add_parser("pack", help="Package the verified private inputs from the project data directory")
    p.add_argument("--source", type=Path, default=ROOT, help="Project containing data/")
    p.add_argument("--archive", type=Path, required=True)
    p.set_defaults(function=pack)
    p = actions.add_parser("published", help="Build and verify the current paper from its private numerical inputs")
    p.add_argument("--inputs", type=Path, default=ROOT, help="Project containing data/ (defaults to this checkout)")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    p.set_defaults(function=build_published)
    p = actions.add_parser("verify", help="Check an existing build against the published figures and table values")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    p.set_defaults(function=lambda args: require_files(args.output, paper_outputs()))
    args = parser.parse_args()
    try:
        args.function(args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
