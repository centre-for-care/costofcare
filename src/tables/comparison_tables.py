"""Rebuild S6–S10 from the cleaned Stata panel and the eight saved event-study exports.

S6/S7 reproduce the psmatch2 ATT (its approximate matching SE and common-support N).
S8/S9 and S10 use native event-time estimates, sample sizes and joint pre-treatment
tests from each fitted csdid model. S8/S9 also cross-check the numerical workbooks
used for Figure S23.

For a fresh Stata run install psmatch2, csdid and drdid. STATA_BIN can identify the
Stata executable and COSTOFCARE_ADO_DIR can identify an isolated ado directory.
The verified package revisions were eleuven/psmatch2 5fb06d14 (psmatch2.ado) and
friosavila/stpackages 0178ff87 (csdid and drdid). The resulting numerical Stata
exports in outputs/tables/model_inputs let the tables build without refitting.
"""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm


GROUPS = ("low", "medium_low", "medium_high", "high")
GROUP_LABELS = ("Low", "Medium-low", "Medium-high", "High")
WORKBOOK_SUFFIXES = ("li", "mli", "mhi", "hi")
YEAR_LABELS = {event: f"Tm{-event}" if event < 0 else f"Tp{event}" for event in range(-8, 7)}


def refresh_inputs(root, model_inputs, stata=None, ado_dir=None):
    """Re-fit the four outcome/method combinations in private, isolated Stata workspaces."""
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
        script = stage / "estimate_comparison_tables.do"
        shutil.copyfile(Path(__file__).resolve().with_name(script.name), script)
        for method in ("psm", "did"):
            for outcome in ("ind", "hh"):
                job = stage / f"{method}_{outcome}"
                job.mkdir()
                wrapper = job / "rebuild.do"
                args = [str(script), str(root), str(stage), method, outcome, addon]
                if any(any(c in a for c in ('"', '\n', chr(96), '$')) for a in args):
                    raise ValueError("The Stata project and software paths contain unrepresentable characters.")
                wrapper.write_text("do " + " ".join(f'"{a}"' for a in args) + "\n", encoding="utf-8")
                run = subprocess.run([str(binary), "-q", "-b", "do", wrapper.name], cwd=job,
                                     env={**os.environ, "STATATMP": str(job)})
                if run.returncode or not (stage / f"{method}_{outcome}.csv").exists():
                    log = job / "rebuild.log"
                    tail = log.read_text(errors="replace").splitlines()[-15:] if log.exists() else []
                    raise RuntimeError(f"Stata failed to export {method}_{outcome}.csv\n" + "\n".join(tail))
                stata_input(stage, method, outcome)
        # Check all event years, weights-derived fits and probabilities before publishing.
        build(root, stage)
        for file in sorted(stage.glob("*.csv")):
            file.replace(model_inputs / file.name)
        (stage / "stata_versions.txt").replace(model_inputs / "stata_versions.txt")


def stata_input(model_inputs, method, outcome):
    cache = Path(model_inputs) / f"{method}_{outcome}.csv"
    frame = pd.read_csv(cache)
    if method == "psm":
        expected = pd.MultiIndex.from_product([range(1, 5), range(7)])
        actual = pd.MultiIndex.from_frame(frame[["group", "event_year"]])
        if len(frame) != len(expected) or set(actual) != set(expected):
            raise ValueError(f"Incomplete PSM export in {cache}")
        if (frame.standard_error <= 0).any() or not ((frame.N >= frame.N_support) & (frame.N_support >= frame.N_treated)).all():
            raise ValueError(f"Invalid PSM standard errors or sample counts in {cache}")
    elif sorted(frame.group) != [1, 2, 3, 4] or (frame.df <= 0).any() or (frame.N <= 0).any():
        raise ValueError(f"Incomplete DiD export in {cache}")
    if frame.isna().any().any():
        raise ValueError(f"Missing numerical results in {cache}")
    frame["group"] = frame.group.map(dict(enumerate(GROUPS, start=1)))
    return frame


def event_workbook(path):
    """Read Stata's event rows from the small, single-sheet ODS exports used for S23."""
    ns = {"table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0"}
    value = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}value"
    with ZipFile(path) as ods:
        sheet, = ET.fromstring(ods.read("content.xml")).findall(".//table:table", ns)
    rows = sheet.findall("table:table-row", ns)
    headers = ["".join(c.itertext()) for c in rows[0].findall("table:table-cell", ns)]
    if headers[:7] != ["", "Coefficient", "Std. err.", "z", "P>z", "[95% conf.", "interval]"]:
        raise ValueError(f"Unexpected event-study columns in {path}")
    lookup = {label: year for year, label in YEAR_LABELS.items()}
    out = []
    for row in rows[1:]:
        cells = row.findall("table:table-cell", ns)
        key = "".join(cells[0].itertext()) if cells else ""
        if key in lookup:
            out.append((lookup[key], *(float(cell.attrib[value]) for cell in cells[1:7])))
    result = pd.DataFrame(out, columns=["event_year", "estimate", "standard_error", "z", "exported_p", "low_ci", "high_ci"])
    if result.event_year.tolist() != list(YEAR_LABELS):
        raise ValueError(f"Unexpected event years in {path}")
    ratio = result.estimate / result.standard_error
    np.testing.assert_allclose(result.z, ratio, rtol=0, atol=.0051)
    result["p_value"] = 2 * norm.sf(abs(ratio))
    np.testing.assert_allclose(result.exported_p, result.p_value, rtol=0, atol=.00051)
    return result


def build(root, model_inputs=None):
    root = Path(root)
    model_inputs = Path(model_inputs) if model_inputs is not None else root / "outputs/tables/model_inputs"
    tables = {}
    pretrends = []
    for outcome, psm_number, did_number, workbook_prefix in (("ind", "S6", "S8", "ii"), ("hh", "S7", "S9", "hi")):
        matching = stata_input(model_inputs, "psm", outcome)
        matching["p_value"] = 2 * norm.sf(abs(matching.estimate / matching.standard_error))
        tables[psm_number] = matching
        diagnostic = stata_input(model_inputs, "did", outcome)
        np.testing.assert_allclose(diagnostic.p_value, chi2.sf(diagnostic.chi2, diagnostic.df), rtol=1e-7, atol=1e-13)
        pretrends.append(diagnostic.assign(outcome=outcome))
        effects = []
        for index, (band, suffix) in enumerate(zip(GROUPS, WORKBOOK_SUFFIXES, strict=True), start=1):
            filename = root / f"data/dta/did/did_{workbook_prefix}_{suffix}.ods"
            archived = event_workbook(filename).set_index("event_year")
            native = pd.read_csv(model_inputs / f"did_{outcome}_g{index}_events.csv").set_index("event")
            rows = native.loc[list(YEAR_LABELS.values()), ["estimate", "standard_error"]].copy()
            if len(rows) != len(YEAR_LABELS) or not np.isfinite(rows).all().all() or (rows.standard_error <= 0).any():
                raise ValueError(f"Incomplete native DiD event study for {outcome}, {band}")
            rows.index = archived.index
            rows["z"] = rows.estimate / rows.standard_error
            rows["p_value"] = 2 * norm.sf(abs(rows.z))
            half_width = norm.ppf(.975) * rows.standard_error
            rows["low_ci"], rows["high_ci"] = rows.estimate - half_width, rows.estimate + half_width
            # The archived Stata workbooks report seven significant digits or fewer.
            for field in ("estimate", "standard_error", "low_ci", "high_ci"):
                np.testing.assert_allclose(rows[field], archived[field], rtol=0, atol=.001,
                                           err_msg=f"Saved DiD workbook differs: {filename.name}, {field}")
            count, = diagnostic.loc[diagnostic.group.eq(band), "N"]
            effects.append(rows.reset_index().assign(group=band, N=int(count)))
        tables[did_number] = pd.concat(effects, ignore_index=True)
    tables["S10"] = pd.concat(pretrends, ignore_index=True)
    return tables


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def tex_row(label, entries):
    return " & ".join([label, *entries]) + r" \\"


def render(number, frame):
    """Render the body below a value-free header; S10 includes its household subheading."""
    lines = []
    if number == "S10":
        for outcome in ("ind", "hh"):
            if outcome == "hh":
                lines += [r"\midrule", tex_row(r"\textbf{Household Income}", [r"\textbf{$\chi^2$}", r"\textbf{$p$-value}"]), r"\midrule"]
            rows = frame.loc[frame.outcome.eq(outcome)].set_index("group")
            for group, label in reversed(list(zip(GROUPS, GROUP_LABELS))):
                record = rows.loc[group]
                probability = r"$<0.001$" if record.p_value < .001 else f"{record.p_value:.3f}"
                lines.append(tex_row(label + " intensity", [rf"$\chi^2({int(record.df)})={record.chi2:.2f}$", probability]))
        return "\n".join(lines)
    matching = number in ("S6", "S7")
    for year in YEAR_LABELS:
        if matching and year < 0:
            continue
        label = f"${year:+d}$" if year else "$0$"
        rows = frame.loc[frame.event_year.eq(year)].set_index("group").loc[list(GROUPS)]
        lines.append(tex_row(label, [f"{r.estimate:.2f}{stars(r.p_value)}" for r in rows.itertuples()]))
        statistic = rows.standard_error if matching else rows.z
        lines.append(tex_row("", [f"({x:.2f})" for x in statistic]))
        if matching:
            lines.append(tex_row("N", [f"{int(n):,}" for n in rows.N_support]))
    if not matching:
        counts = frame.groupby("group").N.first().loc[list(GROUPS)]
        lines += [r"\midrule", tex_row("N", [f"{int(n):,}" for n in counts])]
    return "\n".join(lines)


def note(number, frame):
    """Notes for the comparison tables, including data-derived pre-onset fit diagnostics."""
    covariates = "age, sex, partnership, ethnicity, education, employment and household size"
    if number == "S10":
        return (r"The joint Wald test evaluates whether all available pre-treatment group-time effects equal zero. "
                r"The parentheses show degrees of freedom.")
    if number in ("S6", "S7"):
        return (r"Entries are average treatment effects on treated carers in pounds per month. Parentheses give "
                r"approximate matching standard errors conditional on the fitted scores. "
                f"Matching is unweighted. Probit scores use {covariates} and survey-year indicators. "
                r"Matching uses one nearest neighbour with replacement on common support and a propensity-score caliper of 0.01. "
                r"$N$ counts treated and control person-wave observations on common support. "
                r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$.")
    pre = frame.loc[frame.event_year.lt(0)]
    rms = pre.estimate.pow(2).groupby(pre.group).mean().pow(.5).loc[list(GROUPS)]
    return (r"Entries are doubly robust event-time average treatment effects on treated carers in pounds per month, "
            f"with $z$-statistics in parentheses. Models adjust for {covariates}, use interview weights "
            r"and compare each onset cohort with never-treated controls. $N$ counts person-wave observations "
            r"in the estimation sample. "
            r"$^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$. "
            r"The root mean square of the eight pre-onset estimates is "
            + ", ".join(f"£{v:.1f}" for v in rms)
            + r" for low, medium-low, medium-high and high intensity, respectively.")
