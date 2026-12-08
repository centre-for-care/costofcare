"""Find licensed Stata and verify the bundled ado files for the comparison models."""
import argparse
from hashlib import sha256
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory, gettempdir
from urllib.error import URLError
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
BUNDLED_ADO = HERE / "ado"
STPACKAGES = "https://raw.githubusercontent.com/friosavila/stpackages/0178ff87d7c55eb12c61c38d26bbd1123e83b081"
MATCHING = "https://raw.githubusercontent.com/eleuven/psmatch2/5fb06d14a027789563d6796f3fdd521809b7a10c"
SOURCES = {"psmatch2": MATCHING, "csdid": f"{STPACKAGES}/csdid", "drdid": f"{STPACKAGES}/drdid",
           "ssc": "http://fmwww.bc.edu/repec/bocode/r"}


def candidates(stata):
    if stata:
        return [shutil.which(str(stata)) or str(Path(stata).expanduser())]
    names = ("stata", "stata-se", "stata-mp")
    paths = [shutil.which(name) for name in names]
    for root in (Path.home() / "stata", Path("/usr/local/stata19"), Path("/usr/local/stata"), Path("/opt/stata19"),
                 Path("/opt/stata")):
        paths.extend(str(root / name) for name in names)
    return list(dict.fromkeys(path for path in paths if path and os.access(path, os.X_OK)))


def stata_scratch():
    """Allocate a private path safe for ado commands that expand unquoted tempfiles."""
    for parent in dict.fromkeys((Path(gettempdir()).resolve(), Path("/tmp"), Path("/var/tmp"))):
        if re.fullmatch(r"[/a-zA-Z0-9_.-]+", str(parent)):
            try:
                return TemporaryDirectory(prefix="care-stata-", dir=parent)
            except OSError:
                continue
    raise OSError("Stata needs a writable, space-free temporary directory. Set TMPDIR before starting the analysis.")


def probe(binary, names, cache=None):
    """Start Stata and obtain the actual paths it would use, without exposing licence details."""
    with stata_scratch() as temporary:
        work = Path(temporary)
        script = """version 19
set more off
local cache : environment COSTOFCARE_ADO_PROBE
if `"`cache'"' != "" adopath ++ `"`cache'"'
file open report using "resolved.txt", write text replace
file write report "`c(stata_version)' `c(flavor)' (`c(born_date)')" _n
"""
        script += "foreach name in " + " ".join(names) + """ {
    capture findfile `name'
    if !_rc file write report `"`r(fn)'"' _n
}
file write report "COMPLETE" _n
file close report
"""
        (work / "check.do").write_text(script)
        job = subprocess.run([str(binary), "-q", "-b", "do", "check.do"], cwd=work,
                             env={**os.environ, "STATATMP": str(work), "TMPDIR": str(work),
                                  "COSTOFCARE_ADO_PROBE": str(cache or "")},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
        result = work / "resolved.txt"
        rows = result.read_text().splitlines() if result.exists() else []
        if job.returncode or len(rows) < 2 or rows[-1] != "COMPLETE":
            raise ValueError(f"{binary} did not complete the Stata 19 licence/version check.")
        return rows[0], {Path(row).name: Path(row) for row in rows[1:-1]}


def worker_count(value=None):
    if value is None:
        value = os.environ.get("COSTOFCARE_STATA_WORKERS")
    if value is None:
        cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        return min(4, cores or 1)
    number = int(value)
    if number < 1:
        raise ValueError("The number of Stata workers must be a positive integer.")
    return number


def resolve_stata_environment(stata=None, ado_dir=None, *, cache=None, offline=False):
    cache = Path(cache or BUNDLED_ADO).resolve()
    supplied = ado_dir or os.environ.get("COSTOFCARE_ADO_DIR")
    source = Path(supplied).expanduser().resolve() if supplied else None
    if source is not None and not source.is_dir():
        raise FileNotFoundError(f"No Stata ado source directory at {source}.")
    manifest = {}
    for line in (HERE / "stata_ado.sha256").read_text().splitlines():
        digest, relative = line.split()
        package, name = relative.split("/")
        manifest[name] = (package, digest)
    problems = []
    for candidate in candidates(stata or os.environ.get("STATA_BIN")):
        try:
            binary = Path(candidate).resolve()
            version, installed = probe(binary, manifest)
            break
        except (ValueError, OSError, subprocess.TimeoutExpired) as error:
            problems.append(str(error))
    else:
        raise ValueError("Install licensed Stata 19 or later, or set STATA_BIN to its executable. " + " ".join(problems))

    print(f"Licensed Stata {version}: {binary}", file=sys.stderr, flush=True)
    if not cache.is_dir():
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    unexpected = {path.name for path in cache.glob("*.ado")} - manifest.keys()
    if unexpected:
        raise ValueError(f"Unregistered ado commands in {cache}: {', '.join(sorted(unexpected))}")
    offline = offline or os.environ.get("COSTOFCARE_STATA_OFFLINE") == "1"
    for name, (package, digest) in manifest.items():
        dest = cache / name
        if dest.is_file() and not dest.is_symlink() and sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        if cache == BUNDLED_ADO and (dest.exists() or dest.is_symlink()):
            raise ValueError(f"Bundled Stata command differs from its pinned version: {dest}. "
                             "Review the change or restore the file from Git.")
        choices = [source / name, source / name[0] / name, source / package / name] if source else []
        if cache != BUNDLED_ADO:
            choices.append(BUNDLED_ADO / name)
        if name in installed:
            choices.append(installed[name])
        data = None
        for path in choices:
            if path.is_file():
                contents = path.read_bytes()
                if sha256(contents).hexdigest() == digest:
                    data = contents
                    break
        if data is None:
            if offline:
                raise ValueError(f"Missing exact {name} ({digest}). Supply COSTOFCARE_ADO_DIR or enable downloads.")
            url = f"{SOURCES[package]}/{name}"
            print(f"Fetching pinned {name} from {url}", file=sys.stderr, flush=True)
            try:
                with urlopen(url, timeout=25) as response:
                    data = response.read()
            except (URLError, OSError) as error:
                raise ValueError(f"Cannot download {name}: {error}. Supply COSTOFCARE_ADO_DIR for offline installation.") from error
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Upstream {name} differs from {digest}. Supply the pinned ado file.")
        with NamedTemporaryFile(dir=cache, delete=False) as staged:
            temp = Path(staged.name)
            try:
                staged.write(data)
                staged.flush()
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    _, loaded = probe(binary, manifest, cache)
    if any(loaded.get(name) != cache / name for name in manifest):
        raise ValueError(f"Stata did not resolve every pinned command from {cache}.")
    print(f"Verified {len(manifest)} Stata ado checksums and search paths in {cache}", file=sys.stderr, flush=True)
    return binary, cache


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stata")
    parser.add_argument("--ado-dir", type=Path)
    parser.add_argument("--cache", type=Path, help="Prepare a separate directory of verified ado files")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    try:
        workers = worker_count(args.workers)
        binary, cache = resolve_stata_environment(args.stata, args.ado_dir, cache=args.cache, offline=args.offline)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"{error}\n")
    print(binary, cache, workers, sep="\n")
