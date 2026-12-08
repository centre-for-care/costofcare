"""Run the Cost of Care analysis from the raw UKHLS survey waves and CPIH."""
import argparse
from concurrent.futures import as_completed, CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import RLock, Thread
from time import monotonic, sleep

from tqdm import tqdm

from stage_2_comparisons.stata_environment import resolve_stata_environment, worker_count
from stage_7_checks.output_checks import check_files, check_figure_data, check_outputs, manifest


SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
STAGE_NAMES = (
    "Prepare survey panel", "Explore the survey", "Fit matching and DiD",
    "Fit synthetic controls", "Run simulations and donor benchmarks", "Draw figures",
    "Build tables", "Check numerical results",
)


def stage_programs(raw, work, product, stata, ado, workers, checks):
    data = work / "data"
    panel = data / "prepared/interviews.parquet"
    cleaned = data / "cleaned/generated_new.dta"
    fits = data / "estimates"
    models = data / "models"
    figures = product / "figures"
    estimates = product / "estimates"
    tables = product / "tables"
    stages = [
        [("stage_0_preprocess/prepare_panel.py", "--root", raw, "--work-dir", work)],
        [("stage_1_eda/survey_summary.py", "--panel", cleaned, "--estimates-dir", estimates)],
        [("stage_2_comparisons/fit_comparisons.py", "--root", work, "--output-dir", models,
          "--stata", stata, "--ado-dir", ado, "--workers", workers)],
        [("stage_3_synthetic_controls/fit_effects.py", "--root", work, "--output-dir", fits,
          "--seed", 2021, "--donor-draws", 50)],
        [("stage_4_simulations/profile_donor_pool.py", "--panel", panel, "--output-dir", data / "profiles/baseline"),
         ("stage_4_simulations/simulate_donor_pools.py", "--output-dir", data / "profiles/simulation/longsim", "--seed", 2021),
         ("stage_4_simulations/simulate_income_placebos.py", "--panel", panel, "--output-dir", data / "draws", "--seed", 2021)],
        [("stage_5_figures/make_figures.ipynb", "--root", work,
          "--output-dir", figures, "--estimates-dir", estimates)],
        [("stage_6_tables/make_tables.ipynb", "--root", work, "--survey-root", raw, "--model-inputs", models,
          "--survey-estimates", fits / "additional", "--output-dir", tables)],
    ]
    if checks:
        stages.append([("stage_7_checks/check_results.py", "--root", work, "--tables", tables,
                        "--estimates", estimates, "--report", product / "verification.json")])
    return stages


class Run:
    def __init__(self, stages, env, cwd, progress, log):
        self.stages = stages
        self.env = env
        self.cwd = cwd
        self.progress = progress
        self.log = log
        self.lock = RLock()
        self.active = set()
        self.children = set()
        self.failure = None
        self.completed_stages = 0
        self.completed_scripts = 0
        self.total_scripts = sum(map(len, stages))
        self.stage_bar = tqdm(total=len(stages), desc="Stages", unit="stage", position=0,
                              file=progress, disable=not progress.isatty(), dynamic_ncols=True)
        self.script_bar = tqdm(total=self.total_scripts, desc="Scripts/notebooks", unit="step", position=1,
                               file=progress, disable=not progress.isatty(), dynamic_ncols=True)

    def message(self, line):
        with self.lock:
            if self.log:
                stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                self.log.write(f"[{stamp}] {line}\n")
                self.log.flush()
            if sys.stdout.isatty() and self.progress.isatty():
                tqdm.write(line, file=self.progress)
            else:
                print(line, flush=True)

    def stop(self, cause):
        """Stop only process groups created by this run, including their Stata or simulation workers."""
        with self.lock:
            if self.failure is not None:
                return
            self.failure = cause
            groups = self.children.copy()

        def signal_groups(sig):
            remaining = set()
            for group in groups:
                try:
                    os.killpg(group, sig)
                except ProcessLookupError:
                    continue
                remaining.add(group)
            return remaining

        groups = signal_groups(signal.SIGTERM)
        deadline = monotonic() + 1
        while groups and monotonic() < deadline:
            sleep(0.05)
            groups = signal_groups(0)
        signal_groups(signal.SIGKILL)

    def run_script(self, command):
        with self.lock:
            if self.failure is not None:
                raise CancelledError()
            child = subprocess.Popen(command, cwd=self.cwd, env=self.env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
            self.children.add(child.pid)

        def read_output():
            try:
                for line in child.stdout:
                    self.message(line.rstrip("\n"))
            except Exception as error:
                self.stop(error)

        # Waiting on the leader independently also detects a failed script whose descendants
        # still have the output pipe open. Stopping its group releases that pipe.
        reader = Thread(target=read_output)
        reader.start()
        try:
            if child.wait():
                error = subprocess.CalledProcessError(child.returncode, command)
                self.stop(error)
                raise error
        finally:
            reader.join()
            child.stdout.close()
            with self.lock:
                self.children.discard(child.pid)
        if self.failure is not None:
            raise self.failure

    def stage(self, number, validate=None):
        name = STAGE_NAMES[number]
        with self.lock:
            if self.failure is not None:
                raise CancelledError()
            self.active.add(number)
            self.stage_bar.set_postfix_str("active " + ", ".join(map(str, sorted(self.active))))
            self.message(f"Stage {number}: {name}")
        for program, *arguments in self.stages[number]:
            self.message(f"Starting {program}")
            started = monotonic()
            notebook_runner = [str(SRC / "run_notebook.py")] if program.endswith(".ipynb") else []
            command = [sys.executable, "-u", *notebook_runner, str(SRC / program), *map(str, arguments)]
            self.run_script(command)
            with self.lock:
                self.completed_scripts += 1
                self.script_bar.update()
                self.message(f"Scripts/notebooks {self.completed_scripts}/{self.total_scripts}: finished {program} "
                             f"({(monotonic() - started) / 60:.1f} min)")
        if validate:
            validate()
        with self.lock:
            self.active.remove(number)
            self.completed_stages += 1
            self.stage_bar.update()
            self.stage_bar.set_postfix_str("active " + ", ".join(map(str, sorted(self.active))) if self.active else "")
            self.message(f"Stages {self.completed_stages}/{len(self.stages)}: completed {name}")

    def execute(self, product, data):
        notebooks = sum(program.endswith(".ipynb") for stage in self.stages for program, *_ in stage)
        self.message(f"Starting {len(self.stages)} stages and {self.total_scripts} analysis steps "
                     f"({self.total_scripts - notebooks} scripts, {notebooks} notebooks).")

        def controls_and_simulations():
            self.stage(3)
            self.stage(4)

        try:
            # The main thread observes interrupts while worker threads own all subprocesses.
            with ThreadPoolExecutor(max_workers=2) as executor:
                try:
                    for number in (0, 1):
                        executor.submit(self.stage, number).result()
                    branches = [executor.submit(self.stage, 2), executor.submit(controls_and_simulations)]
                    for branch in as_completed(branches):
                        branch.result()
                    executor.submit(self.stage, 5).result()
                    executor.submit(self.stage, 6, lambda: numbered_products(product)).result()
                    if len(self.stages) == 8:
                        def audit():
                            count = check_outputs(product, data)
                            self.message(f"Verified reference checksums for the outputs and {count:,} fitted numerical files.")
                        executor.submit(self.stage, 7, audit).result()
                except BaseException as error:
                    self.stop(error)
                    cause = self.failure
                    reason = "interrupted" if isinstance(cause, (KeyboardInterrupt, SystemExit)) else str(cause)
                    self.message(f"Analysis stopped after {self.completed_stages}/{len(self.stages)} stages "
                                 f"and {self.completed_scripts}/{self.total_scripts} analysis steps: {reason}")
                    if self.failure is not error:
                        raise self.failure from None
                    raise
        finally:
            self.script_bar.close()
            self.stage_bar.close()


def numbered_products(product):
    figures = {f"figure_{n}.pdf" for n in range(1, 5)} | {f"si_figure_{n}.pdf" for n in range(1, 24)}
    stems = ["table_1", "table_2", *(f"si_table_{n}" for n in range(1, 17))]
    tables = {f"{stem}.{ext}" for stem in stems for ext in ("csv", "tex")}
    for folder, expected in (("figures", figures), ("tables", tables)):
        actual = {p.relative_to(product / folder).as_posix() for p in (product / folder).rglob("*") if p.is_file()}
        if actual != expected:
            raise ValueError(f"{folder}: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    check_figure_data(product)
    for name in ("make_figures.ipynb", "make_tables.ipynb"):
        if not (product / "estimates/notebooks" / name).is_file():
            raise ValueError(f"Missing executed notebook {name}")


def install_products(product, destination):
    if not destination.exists():
        product.rename(destination)
        return
    # Preserve unrelated files at a custom destination. Reject unexpected numbered
    # products before replacing anything, then roll back all replacements on error.
    files = {path.relative_to(product) for path in product.rglob("*") if path.is_file()}
    for name in ("figures", "tables", "estimates"):
        folder = destination / name
        if folder.is_symlink():
            raise ValueError(f"Choose a real directory for {folder}.")
        if name != "estimates":
            extra = {p.relative_to(destination) for p in folder.rglob("*") if p.is_file()} - files
            if extra:
                raise ValueError(f"Unrecognised files in {folder}: {sorted(map(str, extra))}")
    backup = product.parent / "previous"
    # Retire the former CSV summary only when installing its Parquet replacement.
    old_panel_csvs = {name.with_suffix(".csv") for name in files if name.match("estimates/*/panel_[a-z].parquet")}
    replaced, installed = [], []
    interrupts = {signal.SIGHUP, signal.SIGTERM, signal.SIGINT}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, interrupts)
    try:
        for name in sorted(files | old_panel_csvs | {Path("verification.json")}):
            target = destination / name
            if target.exists() or target.is_symlink():
                if target.is_dir():
                    raise ValueError(f"Expected a file at {target}.")
                saved = backup / name
                saved.parent.mkdir(parents=True, exist_ok=True)
                target.replace(saved)
                replaced.append(name)
            if name in files:
                target.parent.mkdir(parents=True, exist_ok=True)
                (product / name).replace(target)
                installed.append(name)
        numbered_products(destination)
    except BaseException:
        for name in reversed(installed):
            (destination / name).replace(product / name)
        for name in reversed(replaced):
            (backup / name).replace(destination / name)
        raise
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)


def run_analysis(args):
    source, destination = args.inputs.resolve(), args.output.resolve()
    workers = worker_count(args.stata_workers)
    inventory = manifest(SRC / "stage_0_preprocess/inputs.sha256")
    missing = [name for name in inventory if not (source / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing raw input files:\n" + "\n".join(missing))
    if args.check:
        check_files(source, inventory)
    stata, ado = resolve_stata_environment(args.stata, args.ado_dir)
    if not shutil.which("pdflatex"):
        raise ValueError("Install pdfLaTeX with TikZ and Helvetica to draw Figure 1.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        if args.work_dir:
            work = args.work_dir.resolve()
            if work == destination or work in destination.parents:
                raise ValueError("The analysis output must be outside the private work directory.")
            work.mkdir(parents=True, exist_ok=True)
            if any(work.iterdir()):
                raise ValueError(f"Choose an empty work directory for a new analysis: {work}")
        else:
            work = Path(stack.enter_context(TemporaryDirectory(prefix="care-fits-")))
        scratch = Path(stack.enter_context(TemporaryDirectory(dir=destination.parent, prefix=".analysis-")))
        raw = scratch / "inputs"
        for name in inventory:
            link = raw / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to((source / name).resolve())
        product = scratch / "products"
        product.mkdir()
        env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "OPENBLAS_CORETYPE": "Haswell", "PYTHONHASHSEED": "0", "TZ": "UTC",
               "NPY_DISABLE_CPU_FEATURES": "X86_V4,AVX512_ICL,AVX512_SPR",
               "MPLCONFIGDIR": str(scratch / "matplotlib"), "MPLBACKEND": "Agg"}
        env.pop("MATPLOTLIBRC", None)
        bar_fd = os.environ.get("COSTOFCARE_PROGRESS_FD")
        progress = stack.enter_context(os.fdopen(os.dup(int(bar_fd)), "w")) if bar_fd else sys.stderr
        log = None
        if args.log_file and os.environ.get("COSTOFCARE_LOG_CAPTURED") != "1":
            args.log_file.parent.mkdir(parents=True, exist_ok=True)
            log = stack.enter_context(args.log_file.open("a", encoding="utf-8"))
        stages = stage_programs(raw, work, product, stata, ado, workers, args.check)
        run = Run(stages, env, scratch, progress, log)
        run.execute(product, work / "data")
        install_products(product, destination)
        run.message(f"Generated 27 figures, 18 tables and their supporting estimates in {destination}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT, help="Project containing the raw data/ tree")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--work-dir", type=Path, help="Keep private fits in this new or empty directory")
    parser.add_argument("--log-file", type=Path, help="Write timestamped analysis progress to this file")
    parser.add_argument("--stata", help="Path to a licensed Stata executable")
    parser.add_argument("--ado-dir", type=Path, help="Offline source of the required Stata packages")
    parser.add_argument("--stata-workers", type=int, help="Concurrent single-core native fits (by default up to four)")
    parser.add_argument("--check", action="store_true", help="Also check the published survey edition and numerical results")
    args = parser.parse_args()
    try:
        run_analysis(args)
    except KeyboardInterrupt:
        parser.exit(130, "Analysis interrupted.\n")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    def interrupted(signum, _frame):
        print(f"Analysis interrupted by {signal.Signals(signum).name}.", file=sys.stderr, flush=True)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    main()
