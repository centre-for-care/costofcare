#!/usr/bin/env bash
# Estimate the income effects of care from the survey waves and CPIH.
set -Eeuo pipefail
umask 077

usage() {
    cat <<'HELP'
Usage: ./run.sh [--inputs DIR] [--python EXECUTABLE] [--stata EXECUTABLE]
                [--ado-dir DIR] [--stata-workers N] [--check]

  --inputs DIR         Project containing the 25 raw inputs under data/ (default: this checkout).
  --python EXECUTABLE  Use an existing, pinned Python 3.12 environment.
  --stata EXECUTABLE   Licensed Stata 19+ (default: STATA_BIN or local installation).
  --ado-dir DIR        Offline source of pinned commands (default: COSTOFCARE_ADO_DIR).
  --stata-workers N    Concurrent one-core Stata jobs (default: COSTOFCARE_STATA_WORKERS
                       or up to four available CPU cores).
  --check              Compare the completed analysis with the reference outputs.
  --help               Show this message.

The default creates .venv/ with Python 3.12 and installs requirements.txt on first use.
For an offline install, set PIP_NO_INDEX=1 and PIP_FIND_LINKS=/path/to/wheels.
Stata packages are verified in outputs/stata-ado/; COSTOFCARE_STATA_OFFLINE=1 disables downloads.
Each run writes a private timestamped log under outputs/logs/. Successful runs replace
the figures/, tables/, estimates/ and private refit/ directories inside outputs/.
HELP
}

fail() { printf '%s\n' "$*" >&2; exit 1; }
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
inputs="$root"
audit=()
python=''
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --check) audit=(--check); shift ;;
        --inputs|--python|--stata|--ado-dir|--stata-workers)
            [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || fail "Missing value for $1. See --help."
            case "$1" in
                --inputs) inputs=$2 ;;
                --python) python=$2 ;;
                --stata) export STATA_BIN=$2 ;;
                --ado-dir) export COSTOFCARE_ADO_DIR=$2 ;;
                --stata-workers) export COSTOFCARE_STATA_WORKERS=$2 ;;
            esac
            shift 2 ;;
        *) fail "Unknown argument $1. See --help." ;;
    esac
done

output="$root/outputs"
[[ ! -L "$output" && ! -L "$output/logs" ]] || fail "Use real directories for outputs/ and outputs/logs/."
mkdir -p -m 700 -- "$output/logs"
log=$(mktemp "$output/logs/run-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")
export TZ=UTC PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME COSTOFCARE_PROGRESS_FD
export COSTOFCARE_LOG_CAPTURED=1
# Keep an interactive descriptor for tqdm while recording normal child output line by line.
if [[ -t 2 ]]; then
    exec 3>&2
    export COSTOFCARE_PROGRESS_FD=3
fi

workflow() {
    printf 'Run log: %s\n' "$log"
    command -v pdflatex >/dev/null || fail "Install pdfLaTeX with TikZ and Helvetica to build Figure 1."
    [[ -d "$inputs" ]] || fail "No input directory at $inputs. Supply the project containing data/."
    command -v flock >/dev/null || fail "Install flock (util-linux) to serialize concurrent builds."
    # Lock the directory itself. A stale or renamed lock file cannot admit two concurrent builds.
    exec 9< "$output"
    flock -n 9 || fail "Another run already owns $output. Its progress is in outputs/logs/."
    if [[ ! -e "$output/logs/latest.log" || -L "$output/logs/latest.log" ]]; then
        ln -sfn -- "${log##*/}" "$output/logs/latest.log"
    fi
    local missing=()
    while read -r digest relative; do
        [[ -f "$inputs/$relative" ]] || missing+=("$relative")
    done < "$root/src/stage_0_preprocess/inputs.sha256"
    if ((${#missing[@]})); then
        printf 'Missing %s raw input files under %s:\n' "${#missing[@]}" "$inputs" >&2
        printf '  %s\n' "${missing[@]}" >&2
        fail "See the input directories in README.md, or use --inputs to select the directory containing data/."
    fi
    if [[ -z "$python" ]]; then
        environment="$root/.venv"
        marker="$environment/.costofcare-install-pending"
        if [[ ! -e "$environment" && ! -L "$environment" ]]; then
            mkdir -- "$environment"
            touch -- "$marker"
        fi
        if [[ -f "$marker" && ! -L "$marker" && ! -L "$environment" ]]; then
            base_python=$(command -v python3.12 || command -v python3) || fail "Install Python 3.12 with venv support."
            "$base_python" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Install Python 3.12 with venv support.")'
            printf 'Preparing an isolated Python 3.12 environment at %s\n' "$environment"
            "$base_python" -m venv "$environment"
        fi
        python="$environment/bin/python"
        if [[ -x "$python" && ! -L "$environment" ]]; then
            printf 'Ensuring the project environment has the dependencies in requirements.txt\n'
            unset PIP_TARGET PIP_PREFIX PIP_USER
            "$python" -m pip --require-virtualenv --disable-pip-version-check install \
                --quiet --no-user --only-binary=:all: -r "$root/requirements.txt"
            if [[ -f "$marker" ]]; then rm -- "$marker"; fi
        fi
    fi
    python=$(command -v -- "$python") || fail "Cannot find Python. Supply --python /path/to/python."
    printf 'Checking pinned environment with %s\n' "$python"
    "$python" - "$root/requirements.txt" <<'PY'
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

if sys.version_info[:2] != (3, 12):
    sys.exit("Use Python 3.12 with the repository's requirements.txt; select it with --python.")
problems = []
for entry in Path(sys.argv[1]).read_text().splitlines():
    entry = entry.partition("#")[0].strip()
    if not entry:
        continue
    name, expected = entry.split("==")
    try:
        actual = version(name)
    except PackageNotFoundError:
        actual = "missing"
    if actual != expected:
        problems.append(f"{entry} (found {actual})")
if problems:
    print("\n".join(problems), file=sys.stderr)
    sys.exit("Install the pins with python -m pip install -r requirements.txt. "
             "For offline installation, add --no-index --find-links /path/to/wheels.")
PY
    staging=$(mktemp -d "$output/.run-XXXXXXXX")
    # Every recursive deletion is confined to the private directory created by mktemp above.
    trap 'if [[ -d "$staging/previous" ]]; then printf "Preserved recovery directory: %s\n" "$staging"; else rm -rf -- "$staging"; fi' EXIT
    "$python" "$root/src/stage_2_comparisons/stata_environment.py" > "$staging/stata-settings"
    mapfile -t settings < "$staging/stata-settings"
    export STATA_BIN=${settings[0]} COSTOFCARE_ADO_DIR=${settings[1]} COSTOFCARE_STATA_WORKERS=${settings[2]}
    printf 'Using %s concurrent single-core Stata jobs for the comparison models\n' "$COSTOFCARE_STATA_WORKERS"
    printf 'Estimating the models and producing figures and tables from raw inputs in %s\n' "$inputs"
    arguments=("$root/src/run_analysis.py" --inputs "$inputs" --output "$staging/products"
               --work-dir "$staging/refit" --log-file "$log" "${audit[@]}")
    if [[ -n ${COSTOFCARE_PROGRESS_FD:-} ]]; then
        # Let tqdm suspend/redraw both bars around messages. The driver appends those messages
        # directly to the same log; its error stream still goes through the shell logger.
        COSTOFCARE_LOG_CAPTURED=0 "$python" -u "${arguments[@]}" >&3
    else
        "$python" -u "${arguments[@]}"
    fi
    printf 'Installing numbered figures, tables, numerical estimates and private fits in %s\n' "$output"
    "$python" - "$staging" <<'PY'
import os
from pathlib import Path
import signal
import sys

stage = Path(sys.argv[1])
output = stage.parent
products = stage / "products"
names = ["figures", "tables", "estimates"]
if (products / "verification.json").is_file():
    names.append("verification.json")
sources = {name: products / name for name in names}
sources["refit"] = stage / "refit"
for source in sources.values():
    if not source.exists() or source.is_symlink():
        sys.exit(f"Missing analysis output: {source}")
os.chmod(sources["refit"], 0o700)

# A single filesystem hosts the fresh results and previous build. Each rename is atomic.
# Defer interruption during this short sequence so all output directories move together.
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGHUP})
previous = stage / "previous"
previous.mkdir()
displaced = []
installed = []
try:
    # An unchecked run also retires the previous run's report when replacing its results.
    for name in dict.fromkeys([*sources, "verification.json"]):
        dest = output / name
        if dest.exists() or dest.is_symlink():
            os.replace(dest, previous / name)
            displaced.append(name)
        if name in sources:
            os.replace(sources[name], dest)
            installed.append(name)
except BaseException:
    for name in reversed(installed):
        os.replace(output / name, sources[name])
    for name in reversed(displaced):
        os.replace(previous / name, output / name)
    previous.rmdir()
    raise
# Only a committed transaction makes the superseded private products eligible for cleanup.
previous.rename(stage / "superseded")
PY
    printf 'Complete. Figures, tables, estimates and fresh fits are in %s\n' "$output"
}

# Parse the exit together with the long-running command. A later edit to this
# file cannot make Bash resume from a different byte offset after the run.
{
    (
        set -e
        trap 'printf "Build failed (exit %s). See %s\n" "$?" "$log" >&2' ERR
        workflow
    ) 2>&1 | while IFS= read -r line || [[ -n "$line" ]]; do
        printf '[%(%Y-%m-%dT%H:%M:%SZ)T] %s\n' -1 "$line"
    done | tee -a -- "$log"
    exit
}
