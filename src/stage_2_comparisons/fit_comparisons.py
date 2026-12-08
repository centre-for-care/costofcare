"""Estimate propensity-score matching, staggered difference-in-differences and matching diagnostics in Stata."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Lock
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_2_comparisons.stata_environment import stata_scratch


def refresh_inputs(root, model_inputs, stata=None, ado_dir=None, *, workers=1, diagnostics=False, did_only=False):
    """Refit the comparison tables and, when selected, the matching-sensitivity results."""
    if workers < 1:
        raise ValueError("Stata workers must be positive.")
    root = Path(root).resolve()
    model_inputs = Path(model_inputs)
    model_inputs.mkdir(parents=True, exist_ok=True)
    binary = stata or os.environ.get("STATA_BIN") or shutil.which("stata") or shutil.which("stata-se")
    if not binary:
        raise FileNotFoundError("Set STATA_BIN to a licensed Stata executable to refit the comparison tables.")
    if os.path.sep in str(binary):
        binary = Path(binary).expanduser().resolve()
    addon = ado_dir or os.environ.get("COSTOFCARE_ADO_DIR")
    addon = str(Path(addon).expanduser().resolve()) if addon else ""
    with TemporaryDirectory(dir=model_inputs) as temporary:
        stage = Path(temporary).resolve()
        script = stage / "estimate_comparisons.do"
        shutil.copyfile(Path(__file__).resolve().with_name(script.name), script)
        classifier = stage / "classify_education.do"
        shutil.copyfile(Path(__file__).resolve().parents[1] / "stage_0_preprocess" / classifier.name, classifier)
        jobs = [("did", outcome, str(group)) for group in (4, 3, 2, 1) for outcome in ("ind", "hh")]
        if not did_only:
            jobs.extend([("psm", "ind", ""), ("psm", "hh", "")])
        if diagnostics:
            diagnostic_script = stage / "matching_diagnostics.do"
            shutil.copyfile(Path(__file__).resolve().with_name(diagnostic_script.name),
                            diagnostic_script)
            jobs.append(("diagnostics", "", ""))

        output_lock = Lock()
        process_lock = Lock()
        stopping = Event()
        active = set()

        def report(message):
            with output_lock:
                print(message, flush=True)

        def fit(task):
            method, outcome, group = task
            if method == "diagnostics":
                name = "matching_diagnostics"
                args = [str(diagnostic_script), str(root), str(stage), addon, str(classifier)]
            else:
                name = f"{method}_{outcome}" + (f"_g{group}" if group else "")
                args = [str(script), str(root), str(stage), method, outcome, addon, group, str(classifier)]
            job = stage / name
            job.mkdir()
            wrapper = job / "rebuild.do"
            if any(any(c in a for c in ('"', '\n', chr(96), '$')) for a in args):
                raise ValueError("The Stata project and software paths contain unrepresentable characters.")
            wrapper.write_text("do " + " ".join(f'"{a}"' for a in args) + "\n", encoding="utf-8")
            with stata_scratch() as scratch:
                with process_lock:
                    if stopping.is_set():
                        return
                    report(f"Starting Stata {name}")
                    run = subprocess.Popen([str(binary), "-q", "-b", "do", wrapper.name], cwd=job,
                                           env={**os.environ, "STATATMP": scratch, "TMPDIR": scratch})
                    active.add(run)
                try:
                    run.wait()
                finally:
                    with process_lock:
                        active.discard(run)
            log = job / "rebuild.log"
            rows = log.read_text(errors="replace").splitlines() if log.is_file() else []
            failed = any(row.startswith("r(") and row.endswith(");") for row in rows)
            if run.returncode or failed or not (stage / f"{name}.csv").exists():
                tail = rows[-15:]
                raise RuntimeError(f"Stata failed to export {name}.csv\n" + "\n".join(tail))
            if method == "did":
                event_path = stage / f"{name}_events.csv"
                events = pd.read_csv(event_path)
                event_labels = {"Pre_avg", "Post_avg", *(f"Tm{year}" for year in range(1, 9)),
                                *(f"Tp{year}" for year in range(7))}
                if (len(events) != len(event_labels) or set(events.event) != event_labels
                        or not np.isfinite(events[["estimate", "standard_error"]]).all().all()
                        or not events.standard_error.gt(0).all()):
                    raise ValueError(f"Incomplete event-time estimates in {event_path}")
            report(f"Fitted {name}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fit, task) for task in jobs]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                with process_lock:
                    stopping.set()
                    siblings = list(active)
                for future in futures:
                    future.cancel()
                for process in siblings:
                    process.terminate()
                for process in siblings:
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                raise
        for outcome in ("ind", "hh"):
            files = [stage / f"did_{outcome}_g{group}.csv" for group in range(1, 5)]
            pd.concat([pd.read_csv(p, dtype=str) for p in files]).to_csv(stage / f"did_{outcome}.csv", index=False)
            for p in files:
                p.unlink()
        if diagnostics:
            check_matching_pairs(stage)
        for file in sorted(stage.glob("*.csv")):
            file.replace(model_inputs / file.name)
        (stage / "stata_versions.txt").replace(model_inputs / "stata_versions.txt")


def check_matching_pairs(directory):
    """Reject native sensitivity results based on different tied donor matches."""
    keys = ["outcome", "group", "event_year"]
    diagnostic = pd.read_csv(directory / "matching_diagnostics.csv").query("group > 0")
    diagnostic = diagnostic.set_index(keys, verify_integrity=True).sort_index()
    fits = pd.concat([pd.read_csv(directory / f"psm_{outcome}.csv").assign(outcome=outcome)
                      for outcome in ("ind", "hh")]).set_index(keys, verify_integrity=True).sort_index()
    if not diagnostic.index.equals(fits.index) or not diagnostic.matched_pairs.equals(fits.N_treated):
        raise ValueError("The sensitivity and primary matching samples differ.")
    columns = ["estimate", "standard_error"]
    if not np.allclose(diagnostic[columns], fits[columns], rtol=0, atol=1e-9):
        raise ValueError("The sensitivity and primary fits chose different propensity-score matches.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Stage 0 work directory containing data/cleaned/generated_new.dta")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stata", help="Licensed Stata executable")
    parser.add_argument("--ado-dir", type=Path, help="Directory with the pinned Stata commands")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    refresh_inputs(args.root, args.output_dir, args.stata, args.ado_dir, workers=args.workers, diagnostics=True)


if __name__ == "__main__":
    main()
