"""Table S1. Definitions follow the UKHLS fields and the project's recoding rules.

The dictionary is a description of the analysis variables, not an estimated table.
Field names identify the UKHLS source for each definition. The wave 1 household
data dictionary supplies the gross-income label even in an individual-only extract.
"""
from pathlib import Path

import pandas as pd


DEFINITIONS = (
    ("Individual income", "fimnlabgrs_dv",
     "Gross monthly labour income from employment and self-employment, in 2015 pounds (CPIH). "
     "Negative amounts and values above the 99th percentile of deflated income are set to missing. Recorded zeros are retained."),
    ("Household income", "fihhmngrs_dv, ieqmoecd_dv",
     "Gross household income in the month before interview, in 2015 pounds (CPIH). "
     "Negative amounts and values above the 99th percentile of deflated household income are set to missing. "
     "The baseline uses unequivalised income. Figure~\\ref{hh_equi} uses income divided by the OECD-modified equivalence scale."),
    ("Net personal income", "fimnnet_dv",
     "Total net monthly personal income in 2015 pounds, used for the care-setting analyses in "
     "Figures~\\ref{insidehh} and~\\ref{outsidehh}."),
    ("Net household income", "fihhmnnet1_dv, ieqmoecd_dv",
     "Total net monthly household income in 2015 pounds. Figures~\\ref{insidehh} and~\\ref{outsidehh} "
     "use the household total. Figure~\\ref{employed_hh} divides it by the OECD-modified equivalence scale."),
    ("Income share", "fimnlabgrs_dv, fihhmngrs_dv",
     "Gross individual labour income as a percentage of gross, unequivalised household income. "
     "An undefined ratio or a share above 100 per cent is set to missing."),
    ("Low-intensity care", "aidhrs", "Reported 0--4 hours of informal care per week at the first report of care."),
    ("Medium-low-intensity care", "aidhrs", "Reported 5--19 hours of informal care per week at the first report of care."),
    ("Medium-high-intensity care", "aidhrs", "Reported 20--49 hours of informal care per week at the first report of care."),
    ("High-intensity care", "aidhrs", "Reported at least 50 hours of informal care per week at the first report of care, including continuous care."),
    ("Age", "dvage", "Age in years. Values above the 99th percentile are set to missing in preprocessing."),
    ("Male", "sex", "One for a male respondent and zero for a female respondent."),
    ("Married or partnered", "mastat_dv", "One if married, living as a couple or in a registered civil partnership, and zero for other recorded partnership statuses."),
    ("Asian", "ethn_dv", "Indian, Pakistani, Bangladeshi, Chinese or another Asian background."),
    ("Black", "ethn_dv", "African, Caribbean or another Black background."),
    ("White", "ethn_dv", "British, English, Scottish, Welsh, Northern Irish, Irish, Gypsy or Irish Traveller, or another White background."),
    ("Mixed", "ethn_dv", "White and Black Caribbean, White and Black African, White and Asian, or another mixed background."),
    ("Other ethnicity", "ethn_dv", "Arab or another ethnic group outside the four groups above."),
    ("Household size", "hhsize", "Number of people in the household."),
    ("Dependent child", "ndepchl_dv", "One if the respondent has at least one of their own dependent children in the household, and zero if they have none."),
    ("Employed", "jbstat", "One for paid employment, self-employment, maternity leave, apprenticeship or a government training scheme, and zero for other recorded statuses such as retirement, unemployment, full-time study and family care."),
    ("Lower education", "qfhigh_dv", "Highest qualification is CSE, another school certificate, GCSE, O level or Scottish Standard Grade or equivalent."),
    ("Intermediate education", "qfhigh_dv", "Highest qualification is A or AS level, Scottish Highers, a Certificate of Sixth Year Studies, International or Welsh Baccalaureate, a diploma in higher education, a nursing or medical qualification, or a teaching qualification other than a PGCE."),
    ("Advanced education", "qfhigh_dv", "First degree or equivalent, higher degree, or another higher degree."),
)


def build(root: Path):
    inputs = root / "data/bhp_ukhls_data_stata/UKDA-6614-stata"
    with pd.read_stata(inputs / "stata/ukhls/a_indresp.dta", iterator=True) as reader:
        individual = reader.variable_labels()
    household_file = inputs / "stata/ukhls/a_hhresp.dta"
    household_fields = set()
    household_dictionary = b""
    if household_file.exists():
        with pd.read_stata(household_file, iterator=True) as reader:
            household_fields.update(reader.variable_labels())
    else:
        # Individual-only archives can use the household dictionary shipped with the same release.
        dictionary = inputs / "mrdoc/ukda_data_dictionaries/ukhls/a_hhresp_ukda_data_dictionary.rtf"
        household_dictionary = dictionary.read_bytes()
    for _, fields, _ in DEFINITIONS:
        for field in fields.split(", "):
            key = f"a_{field}"
            if key not in individual and key not in household_fields and key.encode() not in household_dictionary:
                raise ValueError(f"Missing UKHLS source field for Table S1: {key}")
    return {"S1": pd.DataFrame(DEFINITIONS, columns=["variable", "ukhls_fields", "description"])}


def render(number, frame):
    return "\n".join(f"{row.variable} & {row.description} " + r"\\" + "\n" + r"\hline" for row in frame.itertuples())
