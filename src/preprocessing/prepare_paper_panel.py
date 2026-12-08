"""Build the paper's interview panel from UKHLS waves 1–12 and monthly CPIH."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.paths import PROJECT_ROOT
from shared.survey import load_data, load_data_h, recoding_and_cleaning, trimmer

WAVES = "abcdefghijkl"
RELEASE = Path("data/bhp_ukhls_data_stata/UKDA-6614-stata")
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


def load_households(path, extract):
    if extract is None:
        for letter in WAVES:
            file = path / f"{letter}_hhresp.dta"
            with pd.read_stata(file, iterator=True) as reader:
                missing = {f"{letter}_{col}" for col in HOUSEHOLD} - reader.variable_labels().keys()
            if missing:
                raise ValueError(f"{file.name} lacks {sorted(missing)}")
        return load_data_h(path, HOUSEHOLD, waves=WAVES)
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
    # A retained nominal-income field supports all unequivalised outcomes.
    # A missing equivalence scale remains missing throughout the calculation.
    # UKHLS stores this field as a Stata float. Decimal text exports can round-trip
    # through double differently near the 100% income-share exclusion.
    for col in ("fihhmngrs_dv", "fihhmnnet1_dv", "ieqmoecd_dv"):
        if col in households:
            households[col] = households[col].astype("float32")
    return households.reindex(columns=["wave", *HOUSEHOLD])


def interview_panel(root, extract=None):
    directory = root / RELEASE / "stata/ukhls"
    expected = [directory / f"{letter}_indresp.dta" for letter in WAVES]
    if extract is None:
        expected += [directory / f"{letter}_hhresp.dta" for letter in WAVES]
    if missing := [p.name for p in expected if not p.is_file()]:
        raise FileNotFoundError(f"Missing required UKHLS survey files in {directory}: {', '.join(missing)}")
    people = load_data(directory, INDIVIDUAL, waves=WAVES)
    households = load_households(directory, extract)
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
    # The published Stata models use gross unequivalised household income.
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


def prepare(root, work_dir, household_extract=None):
    output = Path(work_dir) / "data"
    if household_extract is not None and Path(household_extract).resolve() == (output / "cleaned/generated_new.dta").resolve():
        raise ValueError("Choose a separate work directory so the household source is preserved.")
    data = interview_panel(Path(root), household_extract)
    for subdirectory in ("prepared", "cleaned"):
        (output / subdirectory).mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        write_interviews(data, stage / "interviews.parquet")
        panel = stata_panel(data)
        panel.to_stata(stage / "generated_new.dta", write_index=False, version=118,
                       value_labels={"care_intensity_t": BANDS})
        info = {
            "waves": len(WAVES), "interviews": len(data),
            "household_source": "UKHLS household response files" if household_extract is None else str(household_extract),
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
    parser.add_argument("--household-extract", type=Path, help="Optional direct survey extract with wave, hidp and fihhmngrs_dv. Include ieqmoecd_dv and fihhmnnet1_dv for equivalised and net household income")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.work_dir, args.household_extract), indent=2))


if __name__ == "__main__":
    main()
