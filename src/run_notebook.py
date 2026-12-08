"""Execute an analysis notebook with the current Python environment."""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient
from traitlets.config import Config


ROOT = Path(__file__).resolve().parents[1]


def log_output(cell, **kwargs):
    for output in cell.get("outputs", ()):
        if output.output_type == "stream":
            print(output.text, end="", flush=True)


def execute(path, options, executed=None):
    notebook = nbformat.read(path, as_version=4)
    with TemporaryDirectory(prefix="care-kernel-") as scratch:
        # Use the current environment's native Python kernel, including when a
        # different Jupyter kernel is registered as "python3" on the machine.
        config = Config()
        config.KernelSpecManager.kernel_dirs = []
        config.ConnectionFileMixin.transport = "ipc"
        config.ConnectionFileMixin.ip = str(Path(scratch) / "socket")
        client = NotebookClient(notebook, kernel_name="python3", config=config,
                                on_cell_executed=log_output, record_timing=False, timeout=None)
        env = {**os.environ, "IPYTHONDIR": scratch, "JUPYTER_RUNTIME_DIR": scratch,
               "MPLBACKEND": "Agg", "COSTOFCARE_NOTEBOOK_CONFIG": json.dumps(options)}
        client.execute(cwd=str(ROOT), env=env)
    if executed is not None:
        executed.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=executed.parent) as temporary:
            saved = Path(temporary) / path.name
            nbformat.write(notebook, saved)
            saved.replace(executed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    for option in ("root", "output-dir", "estimates-dir", "survey-root", "model-inputs", "survey-estimates"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--figures", nargs="+", help="Selected figure numbers, e.g. 1 S7")
    parser.add_argument("--tables", nargs="+", help="Selected table numbers, e.g. 1 S7")
    parser.add_argument("--save-executed", type=Path, help="Save a notebook with populated outputs at this path")
    args = vars(parser.parse_args())
    path = args.pop("notebook").resolve()
    executed = args.pop("save_executed")
    if executed is None and path.name in ("make_figures.ipynb", "make_tables.ipynb") and not (args["figures"] or args["tables"]):
        estimates = args["estimates_dir"]
        if estimates is None:
            output_root = args["output_dir"].resolve().parent if args["output_dir"] else ROOT / "outputs"
            estimates = output_root / "estimates"
        executed = estimates / "notebooks" / path.name
    if executed is not None and executed.resolve() == path:
        parser.error("Choose an executed notebook path separate from its source.")
    options = {key: str(value.resolve()) if isinstance(value, Path) else value
               for key, value in args.items() if value is not None}
    execute(path, options, executed)
