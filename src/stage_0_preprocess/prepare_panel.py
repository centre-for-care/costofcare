"""Build a longitudinal interview panel from UKHLS waves 1–12 and monthly CPIH."""
import argparse
from datetime import datetime
from hashlib import file_digest
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import PROJECT_ROOT
from shared.survey import load_data, load_data_h, recoding_and_cleaning, trimmer

WAVES = "abcdefghijkl"
RELEASE = Path("data/bhp_ukhls_data_stata/UKDA-6614-stata")
HOUSEHOLD_RELEASES = Path("data/household_responses")
INDIVIDUAL = [
    "hidp", "sex", "jbnssec_dv", "jbnssec8_dv", "fimngrs_dv", "fimnlabgrs_dv", "fimnnet_dv",
    "health", "jbstat", "jbhrs", "jbft_dv", "ethn_dv", "dvage", "mastat_dv",
    "country", "aidhh", "aidhrs", "aidxhh", "ndepchl_dv", "paygu_dv", "qfhigh",
    "qfhigh_dv", "istrtdatm", "istrtdaty", "month", "hhsize", "indscus_xw",
    "indinus_lw", "indinub_lw", "indinui_lw",
]
HOUSEHOLD = ["hidp", "fihhmngrs_dv", "ieqmoecd_dv", "fihhmnnet1_dv"]
BANDS = {0: "0-4 hours", 1: "5-19 hours", 2: "20-49 hours", 3: "50+hours"}
BAND_NAMES = ["low", "medium_low", "medium_high", "high"]


def household_wave_metadata(directory):
    """Read survey header dates and check the required fields, independently of filenames."""
    waves = {}
    for letter in WAVES:
        path = directory / f"{letter}_hhresp.dta"
        if not path.is_file():
            continue
        try:
            with pd.read_stata(path, iterator=True) as reader:
                available = reader.variable_labels()
                fields = [name for name in HOUSEHOLD if f"{letter}_{name}" in available]
                waves[letter] = {"stata_timestamp": str(reader.time_stamp), "fields": fields}
        except (OSError, ValueError, EOFError, IndexError, struct.error) as error:
            waves[letter] = {"read_error": str(error)}
    return waves


def verify_private_wave_hashes(directory, waves):
    manifest = directory / "SHA256SUMS"
    if not manifest.is_file():
        return []
    names = {f"{w}_hhresp.dta" for w in WAVES}
    required = {}
    errors = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split(maxsplit=1)
        if len(fields) != 2:
            errors.append(f"Malformed SHA256SUMS entry on line {number}")
            continue
        digest, name = fields
        name = name.removeprefix("*")
        if name not in names:
            continue  # Other files can share the directory's checksum record.
        if name in required or len(digest) != 64 or any(c not in "0123456789abcdefABCDEF" for c in digest):
            errors.append(f"Invalid or duplicate SHA256SUMS entry for {name}")
            continue
        required[name] = digest.lower()
    for name in sorted(names - required.keys()):
        errors.append(f"SHA256SUMS lacks a valid entry for {name}")
    for w, row in waves.items():
        path = directory / f"{w}_hhresp.dta"
        if path.name in required:
            with path.open("rb") as stream:
                matches = file_digest(stream, "sha256").hexdigest() == required[path.name]
            row["matches_private_sha256"] = matches
            if not matches:
                errors.append(f"{path.name} differs from its private SHA256SUMS entry")
    return errors


def household_wave_report(root, household_dir=None):
    """Select one release directory and report what can be established about it."""
    root = Path(root).resolve()
    original = root / RELEASE / "stata/ukhls"
    original_waves = household_wave_metadata(original)
    matching_dates = [w for w, row in original_waves.items() if
                      "Nov 2022" in row.get("stata_timestamp", "") and row.get("fields") == HOUSEHOLD]
    if household_dir is not None:
        directory = (root / household_dir).resolve()
    elif len(matching_dates) == len(WAVES):
        directory = original
    else:
        releases = root / HOUSEHOLD_RELEASES
        choices = sorted(p for p in releases.iterdir() if p.is_dir()) if releases.is_dir() else []
        if len(choices) > 1:
            options = ", ".join(str(p.relative_to(root)) for p in choices)
            raise ValueError(f"Several household release directories exist. Select one with --household-dir: {options}")
        directory = choices[0] if choices else original
    waves = original_waves if directory == original else household_wave_metadata(directory)
    missing = [f"{w}_hhresp.dta" for w in WAVES if w not in waves]
    errors = verify_private_wave_hashes(directory, waves)
    for w, row in waves.items():
        if "read_error" in row:
            errors.append(f"{w}_hhresp.dta: {row['read_error']}")
        elif len(row["fields"]) != len(HOUSEHOLD):
            absent = [f"{w}_{name}" for name in HOUSEHOLD if name not in row["fields"]]
            errors.append(f"{w}_hhresp.dta missing columns {', '.join(absent)}")
    stamps = [row["stata_timestamp"].split() for row in waves.values() if "stata_timestamp" in row]
    years = {parts[2] for parts in stamps if len(parts) >= 3}
    if len(years) > 1:
        errors.append("The DTA headers give different years. A single household vintage could not be established.")
    has_manifest = (directory / "SHA256SUMS").is_file()
    verified = has_manifest and not missing and not errors
    if missing or errors:
        identity = "Incomplete or inconsistent household wave set"
    elif directory == original and len(matching_dates) == len(WAVES):
        identity = "Paper-edition directory with November 2022 DTA headers. Release hashes identify the supplied waves."
    else:
        identity = "User-supplied household files. The release identity is unverified."
    return directory, {
        "directory": str(directory.relative_to(root)) if directory.is_relative_to(root) else str(directory),
        "source": identity,
        "waves_present": len(waves),
        "missing_files": missing,
        "file_or_release_discrepancies": errors,
        "private_sha256sums_present": has_manifest,
        "all_private_wave_hashes_verified": verified,
        "original_directory_files_with_2022_headers": matching_dates,
        "original_directory_files_absent_or_not_2022": [
            (RELEASE / "stata/ukhls" / f"{w}_hhresp.dta").as_posix() for w in WAVES if w not in matching_dates],
        "original_household_fingerprints_available": False,
        "waves": waves,
    }


def load_households(path, extract):
    if extract is None:
        households = load_data_h(path, HOUSEHOLD, waves=WAVES)
        households.attrs["field_sources"] = {name: "household waves" for name in HOUSEHOLD if name != "hidp"}
        return households
    if extract.suffix.lower() == ".dta":
        # A coauthor's merged person file can retain the original survey items.
        # Project them at read time and check that household members agree.
        with pd.read_stata(extract, iterator=True, convert_categoricals=False) as reader:
            available = reader.variable_labels()
            project = [col for col in ["wave", *HOUSEHOLD] if col in available]
            households = reader.read(columns=project).drop_duplicates()
    else:
        read = {".csv": pd.read_csv, ".parquet": pd.read_parquet}.get(extract.suffix.lower())
        if read is None:
            raise ValueError("The household extract must be a CSV, Parquet or Stata survey file.")
        households = read(extract)
    needed = {"wave", "hidp", "fihhmngrs_dv"}
    if not needed.issubset(households):
        raise ValueError(f"Household extract must include {sorted(needed)}.")
    if households.duplicated(["wave", "hidp"]).any():
        raise ValueError("Conflicting or duplicated survey inputs for a household and wave.")
    if set(households.wave.unique()) != set(range(1, 13)):
        raise ValueError("The household extract must cover all 12 survey waves.")
    keys = ["wave", "hidp"]
    outcomes = [name for name in HOUSEHOLD if name != "hidp"]
    if households[keys].isna().any().any():
        raise ValueError("Household extract has missing wave or household identifiers.")
    retained = [name for name in outcomes if name in households]
    sources = {name: "household extract" for name in retained}
    if path is not None:
        # Match the exact extract population. Add whole missing columns only:
        # existing values, including missing responses, belong to the extract.
        added = [name for name in outcomes if name not in retained]
        extra = load_data_h(path, ["hidp", *added], waves=WAVES)
        if extra[keys].isna().any().any() or extra.duplicated(keys).any():
            raise ValueError("Household wave files must contain unique, complete wave and household identifiers.")
        households = households.merge(extra, on=keys, how="left", validate="one_to_one", indicator=True)
        unmatched = int(households["_merge"].ne("both").sum())
        if unmatched:
            raise ValueError(f"{unmatched} household-wave keys in the extract have no matching survey household.")
        households = households.drop(columns="_merge")
        sources.update({name: "household waves" for name in added})
    # A retained nominal-income field supports all unequivalised outcomes.
    # A missing equivalence scale remains missing throughout the calculation.
    # UKHLS stores this field as a Stata float. Decimal text exports can round-trip
    # through double differently near the 100% income-share exclusion.
    for col in ("fihhmngrs_dv", "fihhmnnet1_dv", "ieqmoecd_dv"):
        if col in households:
            households[col] = households[col].astype("float32")
    households = households.reindex(columns=["wave", *HOUSEHOLD])
    households.attrs["field_sources"] = {name: sources.get(name, "unavailable") for name in outcomes}
    if path is not None:
        households.attrs["matched_household_keys"] = len(households)
    return households


def interview_panel(root, extract=None, household_dir=None):
    directory = root / RELEASE / "stata/ukhls"
    expected = [directory / f"{letter}_indresp.dta" for letter in WAVES]
    if missing := [p.name for p in expected if not p.is_file()]:
        raise FileNotFoundError(f"Missing required UKHLS survey files in {directory}: {', '.join(missing)}")
    if extract is None or household_dir is not None:
        household_dir, report = household_wave_report(root, household_dir)
        issues = [*report["missing_files"], *report["file_or_release_discrepancies"]]
        if issues:
            raise ValueError(f"Household inputs in {household_dir}: " + "; ".join(issues))
    else:
        report = {"source": "Household extract"}
    if extract is not None:
        extract = Path(extract)
        report["extract"] = str(extract)
        if household_dir is not None:
            report["source"] = "Household extract supplemented by " + report["source"]
    people = load_data(directory, INDIVIDUAL, waves=WAVES)
    households = load_households(household_dir, extract)
    report.update(households.attrs)
    raw = people.merge(households, on=["hidp", "wave"], validate="many_to_one")
    cpih = pd.read_csv(root / "data/inflation/cpih_uk_88_23.csv")
    if cpih.date.duplicated().any() or cpih.cpih.isna().any() or not cpih.cpih.gt(0).all():
        raise ValueError("Expected one positive CPIH per month.")
    data = recoding_and_cleaning(raw, cpih)
    for field, outcome in (("fimnnet_dv", "ind_inc_net_deflated"),
                           ("fihhmnnet1_dv", "hh_inc_net_deflated")):
        nominal = pd.to_numeric(data[field], errors="coerce")
        deflated = (nominal.where(nominal.ge(0)) / data.cpih) * 100
        data[outcome] = trimmer(deflated) if deflated.notna().any() else np.nan
    data["treated"] = data.aidhrs_recoded_3.notna()
    data["control"] = data.aidhrs.eq("inapplicable")
    data["edu_3"] = data.edu_3.replace({1: "low", 2: "middle", 3: "high"})
    data = pd.concat([data, pd.get_dummies(data.ethn_5), pd.get_dummies(data.edu_3)], axis=1)
    share = 100 * (data.ind_inc_deflated / data.hh_inc_deflated_raw)
    data["inc_share"] = share.where(share.le(100))
    data = data.sort_values(["pidp", "year", "wave"], kind="stable").reset_index(drop=True)
    groups = data.groupby("pidp", sort=False)
    data["year_reindex"] = groups.cumcount() + 1
    data["ever_treated"] = groups.treated.transform("any")
    first = data.loc[groups.treated.idxmax(), ["pidp", "year", "year_reindex"]].set_index("pidp")
    data["year_treated"] = data.pidp.map(first.year)
    data["year_treat_reindex"] = data.pidp.map(first.year_reindex)
    data["initial_year"] = groups.year.transform("min")
    data["reindex"] = data.year_reindex - data.year_treat_reindex
    data["years_treated"] = groups.treated.transform("sum")
    post = data.loc[data.year.ge(data.year_treated), ["pidp", "treated"]]
    uninterrupted = post.groupby("pidp", sort=False).treated.cummin()
    duration = uninterrupted.groupby(post.pidp, sort=False).sum()
    data["consecutive_treatments"] = data.pidp.map(duration).fillna(0).astype(int)
    data.attrs["household_wave_source"] = report
    return data


def write_interviews(data, file):
    # Some UKHLS columns mix valid numeric responses and strings such as 'missing'.
    # Preserve the source labels for later recoding while keeping model variables numeric.
    frame = data.copy(deep=False)
    for col in frame.select_dtypes(include=["object", "category"]):
        kind = pd.api.types.infer_dtype(frame[col].dropna(), skipna=True)
        if kind in {"integer", "floating", "mixed-integer-float"}:
            frame[col] = pd.to_numeric(frame[col])
        else:
            frame[col] = frame[col].astype("string")
    frame.to_parquet(file, index=False)


def stata_panel(data):
    # The Stata models use gross unequivalised household income.
    source = ["pidp", "hidp", "wave", "year", "dvage", "sex", "hhsize", "edu_6", "ethn_5",
              "asian", "black", "mixed", "white", "other", "weight_yearx", "control",
              "ind_inc_deflated", "inc_share", "reindex", "year_treated", "hh_inc", "cpih",
              "hh_inc_deflated_raw", "sex_recoded", "mastat_recoded", "employed_num", "ever_treated"]
    panel = data[source].rename(columns={"sex_recoded": "male", "mastat_recoded": "married",
                                        "employed_num": "employed_d", "ever_treated": "treated_ok"}).copy()
    panel["hh_inc_deflated"] = panel.hh_inc_deflated_raw
    # Stata's descriptive and DiD groups exclude variable hours at onset.
    hours = data.aidhrs.astype("string").str.strip().str.replace(" ", "", regex=False).str.lower()
    band = hours.str.extract(r"^(0-4|5-9|10-19|20-34|35-49|50-99|100ormore)hoursperweek", expand=False)
    intensity = band.map({"0-4": 0, "5-9": 1, "10-19": 1, "20-34": 2,
                          "35-49": 2, "50-99": 3, "100ormore": 3})
    first = data.year.eq(data.year_treated)
    panel["care_intensity_t"] = intensity.where(first).groupby(data.pidp).transform("max")
    for i, name in enumerate(BAND_NAMES):
        group = data.year_treated.where(panel.care_intensity_t.eq(i))
        panel[f"first_{name}_intensity_ok"] = group.mask(~data.ever_treated, 0)
    panel["first_treat"] = data.year_treated
    panel["pidp"] = pd.to_numeric(panel.pidp)
    numeric = panel.columns.difference(["sex", "ethn_5"])
    for col in numeric:
        panel[col] = pd.to_numeric(panel[col])
    for col in ("sex", "ethn_5"):
        panel[col] = panel[col].astype("string").fillna("").astype(object)
    return panel


def prepare(root, work_dir, household_extract=None, household_dir=None):
    output = Path(work_dir) / "data"
    built_panel = (output / "cleaned/generated_new.dta").resolve()
    retained_panel = (Path(root) / "data/cleaned/generated_new.dta").resolve()
    if ((built_panel == retained_panel and built_panel.exists())
            or (household_extract is not None and Path(household_extract).resolve() == built_panel)):
        raise ValueError("Choose a separate work directory to preserve the existing source panel.")
    data = interview_panel(Path(root), household_extract, household_dir)
    for subdirectory in ("prepared", "cleaned"):
        (output / subdirectory).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        write_interviews(data, stage / "interviews.parquet")
        panel = stata_panel(data)
        # Use the input release date for a stable DTA header on independent builds.
        panel.to_stata(stage / "generated_new.dta", write_index=False, version=118,
                       time_stamp=datetime(2022, 11, 15),
                       value_labels={"care_intensity_t": BANDS})
        info = {
            "waves": len(WAVES), "interviews": len(data),
            "household_source": data.attrs["household_wave_source"]["source"],
            "household_wave_source": data.attrs["household_wave_source"],
            "observed_equivalence_scales": int(data.ieqmoecd_dv.notna().sum()),
            "observed_household_incomes": int(panel.hh_inc_deflated.notna().sum()),
            "observed_net_personal_incomes": int(data.ind_inc_net_deflated.notna().sum()),
            "observed_net_household_incomes": int(data.hh_inc_net_deflated.notna().sum()),
        }
        (stage / "inputs.json").write_text(json.dumps(info, indent=2) + "\n")
        (stage / "interviews.parquet").replace(output / "prepared/interviews.parquet")
        (stage / "generated_new.dta").replace(output / "cleaned/generated_new.dta")
        (stage / "inputs.json").replace(output / "prepared/inputs.json")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project containing the raw survey and CPIH data")
    parser.add_argument("--work-dir", type=Path, required=True, help="Isolated project in which to build the intermediate data")
    parser.add_argument("--household-dir", type=Path, help="Directory containing a_hhresp.dta through l_hhresp.dta, relative to --root or absolute. Defaults to the complete November 2022 release directory, then a sole release directory under data/household_responses/.")
    parser.add_argument("--household-extract", type=Path, help="Extract with wave, hidp and fihhmngrs_dv. Supply --household-dir to add only absent fields from matching survey household waves. Without that option, use the extract alone.")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.work_dir, args.household_extract, args.household_dir), indent=2))


if __name__ == "__main__":
    main()
