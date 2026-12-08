"""Survey-weighted interview means and distinct participant counts for Table 1."""

from pathlib import Path
from string import ascii_lowercase

import pandas as pd


GROUPS = ["0–4 hours", "5–19 hours", "20–49 hours", "50+ hours", "Never-carers"]
ROWS = {
    "Individual labour income (£/month)": "ind_inc_deflated",
    "Household income (£/month)": "hh_inc_deflated",
    "Individual income share (%)": "inc_share",
    "Employed": "employed_d",
    "Age (years)": "dvage",
    "Male": "male",
    "Married or cohabiting": "married",
    "Household size": "hhsize",
    "Own dependent child in household": "dependent_child",
    "Asian": "asian",
    "Black": "black",
    "White": "white",
    "Mixed": "mixed",
    "Other": "other",
}
QUALIFICATION_LEVELS = {
    "Lower education": (1, 2),
    "Intermediate education": (3, 4),
    "Advanced education": (5, 6),
}
PARTICIPANTS = "Participants (unweighted)"
SECTIONS = {
    "Individual labour income (£/month)": "Income",
    "Employed": "Background characteristics",
    "Asian": "Ethnicity",
    "Lower education": "Education",
}


def _dependent_children(root: Path) -> pd.DataFrame:
    """Get the respondent's own dependent children from each UKHLS interview."""
    raw = root / "data/bhp_ukhls_data_stata/UKDA-6614-stata/stata/ukhls"
    frames = []
    for wave, letter in enumerate(ascii_lowercase[:12], start=1):
        variable = f"{letter}_ndepchl_dv"
        data = pd.read_stata(raw / f"{letter}_indresp.dta", columns=["pidp", variable],
                             convert_categoricals=False)
        counts = data.pop(variable)
        data["dependent_child"] = counts.gt(0).where(counts.ge(0)).astype(float)
        frames.append(data.assign(wave=wave))
    return pd.concat(frames, ignore_index=True)


def build(root: Path, survey_root=None) -> dict[str, pd.DataFrame]:
    """Calculate ratios of weighted sums using each row's observed interviews.

    Intensity at first care and never-carer membership come from the original
    Stata panel. Its education dummy names are historically permuted. The
    underlying qualification levels 1–2, 3–4 and 5–6 define the three strata.
    """
    background = ["employed_d", "dvage", "male", "married", "hhsize"]
    income = ["ind_inc_deflated", "hh_inc_deflated", "inc_share"]
    keys = ["pidp", "wave", "care_intensity_t", "treated_ok", "weight_yearx"]
    data = pd.read_stata(root / "data/cleaned/generated_new.dta",
                         columns=keys + background + income + ["ethn_5", "edu_6"],
                         convert_categoricals=False)
    data = data.merge(_dependent_children(survey_root or root), on=["pidp", "wave"], how="left",
                      validate="one_to_one", indicator=True)
    if data["_merge"].ne("both").any():
        raise ValueError("The UKHLS wave files are missing interviews used in the cleaned panel.")
    ethnicity = data["ethn_5"].replace("", pd.NA)
    for group in ("asian", "black", "white", "mixed", "other"):
        data[group] = ethnicity.eq(group).where(ethnicity.notna()).astype(float)

    qualifications = data["edu_6"]
    if not pd.api.types.is_numeric_dtype(qualifications):
        qualifications = qualifications.astype("string").str.strip().replace({"": pd.NA, ".": pd.NA})
    qualifications = pd.to_numeric(qualifications, errors="raise")
    if not qualifications.dropna().isin(range(1, 7)).all():
        raise ValueError("Unrecognised qualification level in edu_6.")
    for label, levels in QUALIFICATION_LEVELS.items():
        data[label] = qualifications.isin(levels).where(qualifications.notna()).astype(float)

    data["group"] = data["care_intensity_t"].mask(data["treated_ok"].eq(0), 4)
    variables = [*ROWS.values(), *QUALIFICATION_LEVELS]
    result = {"measure": [*ROWS, *QUALIFICATION_LEVELS, PARTICIPANTS]}
    for number, label in enumerate(GROUPS):
        cohort = data.loc[data["group"].eq(number)]
        weights = cohort["weight_yearx"].where(cohort["weight_yearx"].gt(0))
        values = cohort[variables]
        numerator = values.mul(weights, axis="index").sum(min_count=1)
        denominator = values.notna().mul(weights, axis="index").sum(min_count=1)
        result[label] = [*numerator.div(denominator), cohort["pidp"].nunique()]
    return {"1": pd.DataFrame(result)}


def render(number: str, frame: pd.DataFrame) -> str:
    """Typeset Table 1 body from full-precision survey estimates."""
    if number != "1":
        raise ValueError(f"Unexpected descriptive table {number}")
    lines = []
    for label, *cells in frame.itertuples(index=False, name=None):
        if label in SECTIONS:
            lines.extend([r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{SECTIONS[label]}}}}} \\"])
        if label == PARTICIPANTS:
            lines.append(r"\midrule")
            numbers = [f"{value:,.0f}" for value in cells]
        else:
            numbers = [f"{value:.2f}" for value in cells]
        lines.append(" & ".join([label.replace("%", r"\%"), *numbers]) + r" \\")
    return "\n".join(lines)
