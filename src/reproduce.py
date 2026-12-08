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


SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
REFERENCES = SRC / "replication"
SURVEY = Path("data/bhp_ukhls_data_stata/UKDA-6614-stata")
if not __package__:
    sys.path.insert(0, str(ROOT))  # Direct invocation via python src/reproduce.py.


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
    from src.estimation.refit_appendix import SURVEY_FIGURES, refit_appendix

    source = args.inputs.resolve()
    destination = args.output.resolve()
    expected = paper_outputs()
    require_files(source, hashes(REFERENCES / "published_inputs.sha256"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(prefix="care-survey-") as survey,
        TemporaryDirectory(dir=destination.parent, prefix=".paper-build-") as staging,
    ):
        stage = Path(staging)
        product = stage / "results"
        product.mkdir()
        survey_estimates = refit_appendix(source, Path(survey), SURVEY_FIGURES)
        run("tables/build_manuscript_tables.py", "--root", source,
            "--survey-estimates", survey_estimates,
            "--output-dir", product / "tables/manuscript")
        run("figures/build_manuscript_figures.py", "--root", source,
            "--survey-estimates", survey_estimates,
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
        if args.household_dir:
            raise ValueError("--household-dir selects household waves for --mode raw.")
        require_files(source, hashes(REFERENCES / "published_inputs.sha256"))
        print(f"Verified all inputs for the published results in {source}")
        return
    from src.preprocessing.prepare_paper_panel import WAVES, household_wave_report

    individual = [SURVEY / f"stata/ukhls/{letter}_indresp.dta" for letter in WAVES]
    release = hashes(REFERENCES / "published_inputs.sha256")
    required = [*individual, Path("data/inflation/cpih_uk_88_23.csv")]
    failed = discrepancies(source, {p.as_posix(): release[p.as_posix()] for p in required})
    valid_individual = [p.name for p in individual if not any(item.endswith(p.as_posix()) for item in failed)]
    household_dir, household = household_wave_report(source, args.household_dir)
    household_release = {f"{wave}_hhresp.dta": release[(SURVEY / f"stata/ukhls/{wave}_hhresp.dta").as_posix()]
                         for wave in WAVES}
    household_differences = discrepancies(household_dir, household_release)
    print(json.dumps({"expected_individual_wave_release": "UKHLS 17th edition, DTA headers dated 15 November 2022",
                      "individual_waves_present": sum((source / p).is_file() for p in individual),
                      "individual_files_matching_2022_sha256": valid_individual,
                      "household_waves_present": household["waves_present"],
                      "missing_household_waves": household["missing_files"],
                      "household_wave_source": household,
                      "household_differences_from_publication_files": household_differences,
                      "individual_or_CPIH_discrepancies": failed,
                      "historical_random_draws": "Original Monte Carlo assignments and donor-bootstrap RNG state unverified",
                      "historical_reference_fits": {
                          "S3/S4/S8": "November 2022 household refits with complete equivalised income histories verified to the published penny",
                          "S5/S6": "Current release refits net personal and net household income directly from the survey",
                          "S18": "Exact reference fit and random treatment assignments unverified",
                          "S19": "Current release refits gross labour income using employment status before care",
                          "S20": "Current release refits equivalised net household income by employment status at each interview",
                      },
                      "historical_simulation": "S1 needs the simulated populations or Python random states for 190 pool-size/trial jobs (19 donor-pool sizes and ten trial labels)",
                      "historical_timings": "S1 elapsed times are measurements of the original machine"}, indent=2))
    canonical_households = household_dir == source / SURVEY / "stata/ukhls"
    if (household["missing_files"] or household["file_or_release_discrepancies"] or failed
            or (canonical_households and household_differences)):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    p = actions.add_parser("check-inputs", help="Check raw survey coverage or the complete published numerical package")
    p.add_argument("--mode", choices=["raw", "published"], default="raw")
    p.add_argument("--inputs", type=Path, default=ROOT, help="Project containing data/ (defaults to this checkout)")
    p.add_argument("--household-dir", type=Path, help="Directory containing the 12 raw household waves, relative to --inputs or absolute")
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
