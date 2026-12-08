from pathlib import Path
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)


def _load_waves(path_to_files, file_type, columns, waves=None):
    """Read requested UKHLS variables and retain the wave encoded in each filename."""
    directory = Path(path_to_files)
    files = (sorted(directory.glob(f"[a-z]_{file_type}.dta")) if waves is None
             else [directory / f"{letter}_{file_type}.dta" for letter in waves])
    if not files:
        raise FileNotFoundError(f"No UKHLS wave files matching [a-z]_{file_type}.dta in {path_to_files}")
    individual = file_type == "indresp"
    frames = []
    for path in files:
        letter = path.name[0]
        names = {f"{letter}_{col}": col for col in columns}
        if individual:
            names = {"pidp": "pidp", **names}
        with pd.read_stata(path, iterator=True, convert_categoricals=individual) as reader:
            available = reader.variable_labels()
            identifier = "pidp" if individual else f"{letter}_hidp"
            if identifier not in available:
                raise ValueError(f"Missing UKHLS identifier {identifier} in {path}")
            wanted = [col for col in names if col in available]
            frame = reader.read(columns=wanted or [identifier])
        # Survey questions can be absent in some waves.
        frame = frame.reindex(columns=names).rename(columns=names)
        frame["wave"] = ord(letter) - ord("a") + 1
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def load_data(path_to_files: str, columns: list, *, waves=None):
    """Read individual interviews, including value labels and interview counts."""
    data = _load_waves(path_to_files, "indresp", columns, waves)
    data["max_waves"] = data.groupby("pidp")["wave"].transform("count")
    return data


def load_data_h(path_to_files: str, columns: list, *, waves=None):
    """Read numeric household variables by UKHLS wave."""
    return _load_waves(path_to_files, "hhresp", columns, waves)


def trimmer(x: pd.Series, lwb: float = 0.0, upb: float = 0.99):
    s = x.copy()
    lower_bound = s.quantile(lwb)
    upper_bound = s.quantile(upb)
    return s.apply(lambda x: x if lower_bound <= x <= upper_bound else np.nan)


def recoding_and_cleaning(in_data, cpih_data):
    """Recode interview variables, deflate incomes and construct survey weights."""
    data = in_data.copy()
    data = data[~(data.pidp == 1020477375)]  # Case with duplicate values
    data = data[~(data.pidp == 1156430447)]  # Case with duplicate values
    data["sex_recoded"] = data.sex.str.strip().replace(
        {"female": 0, "male": 1, "don't know": np.nan, "missing": np.nan, "refusal": np.nan}
    )
    data["mastat_recoded"] = data.mastat_dv.str.strip().replace(
        {
            "Married": 1,
            "Living as couple": 1,
            "In a registered same-sex civil partnership": 1,
            "Single and never married/in civil partnership": 0,
            "A former civil partner": 0,
            "Divorced": 0,
            "Separated but legally married": 0,
            "Widowed": 0,
            "Separated from civil partner": 0,
            "A surviving civil partner": 0,
            "don't know": np.nan,
            "missing": np.nan,
            "refusal": np.nan,
            "inapplicable": np.nan,
            "Child under 16": np.nan,
        }
    )
    data["ethn_8"] = data.ethn_dv.str.strip().replace(
        {
            "british/english/scottish/welsh/northern irish": "uk-white",
            "indian": "indian",
            "pakistani": "pakistani",
            "any other white background": "white",
            "african": "black",
            "bangladeshi": "asian",
            "caribbean": "black",
            "irish": "white",
            "any other asian background": "asian",
            "white and black caribbean": "mixed",
            "any other ethnic group": "other",
            "chinese": "asian",
            "any other mixed background": "mixed",
            "white and asian": "mixed",
            "arab": "other",
            "white and black african": "mixed",
            "any other black background": "black",
            "gypsy or irish traveller": "white",
            "missing": np.nan,
        }
    )
    data["ethn_5"] = data.ethn_8.str.strip().replace(
        {"uk-white": "white", "indian": "asian", "pakistani": "asian"}
    )
    data["edu"] = data.qfhigh_dv.str.strip().str.lower()
    data["edu_6"] = data.edu.str.strip().replace(
        {
            "cse": 1,
            "other school cert": 1,
            "gcse/o level": 2,
            "standard/o/lower": 2,
            "a level": 3,
            "as level": 3,
            "highers (scot)": 3,
            "cert 6th year studies": 3,
            "i'nationl baccalaureate": 3,
            "welsh baccalaureate": 3,
            "diploma in he": 4,
            "nursing/other med qual": 4,
            "teaching qual not pgce": 4,
            "1st degree or equivalent": 5,
            "higher degree": 6,
            "other higher degree": 6,
            "none of the above": np.nan,
            "missing": np.nan,
            "inapplicable": np.nan,
        }
    )
    data["edu_3"] = data.edu_6.replace({1: 1, 2: 1, 3: 2, 4: 2, 5: 3, 6: 3})
    data["month_recoded"] = data.month.str.strip().replace(
        {
            "jan yr1": 1,
            "feb yr1": 2,
            "mar yr1": 3,
            "apr yr1": 4,
            "may yr1": 5,
            "jun yr1": 6,
            "jul yr1": 7,
            "aug yr1": 8,
            "sep yr1": 9,
            "oct yr1": 10,
            "nov yr1": 11,
            "dec yr1": 12,
            "jan yr2": 13,
            "feb yr2": 14,
            "mar yr2": 15,
            "apr yr2": 16,
            "may yr2": 17,
            "jun yr2": 18,
            "jul yr2": 19,
            "aug yr2": 20,
            "sep yr2": 21,
            "oct yr2": 22,
            "nov yr2": 23,
            "dec yr2": 24,
            "Not available for IEMB": np.nan,
        }
    )
    data["month_for_date"] = data.month.str.strip().replace(
        {
            "jan yr1": 1,
            "feb yr1": 2,
            "mar yr1": 3,
            "apr yr1": 4,
            "may yr1": 5,
            "jun yr1": 6,
            "jul yr1": 7,
            "aug yr1": 8,
            "sep yr1": 9,
            "oct yr1": 10,
            "nov yr1": 11,
            "dec yr1": 12,
            "jan yr2": 1,
            "feb yr2": 2,
            "mar yr2": 3,
            "apr yr2": 4,
            "may yr2": 5,
            "jun yr2": 6,
            "jul yr2": 7,
            "aug yr2": 8,
            "sep yr2": 9,
            "oct yr2": 10,
            "nov yr2": 11,
            "dec yr2": 12,
            "Not available for IEMB": np.nan,
        }
    )
    data["year"] = np.nan
    data.loc[(data.month_recoded <= 12) & (data.wave == 1), "year"] = int(2009)
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 1), "year"] = int(
        2010
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 2), "year"] = int(
        2010
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 2), "year"] = int(
        2011
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 3), "year"] = int(
        2011
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 3), "year"] = int(
        2012
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 4), "year"] = int(
        2012
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 4), "year"] = int(
        2013
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 5), "year"] = int(
        2013
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 5), "year"] = int(
        2014
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 6), "year"] = int(
        2014
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 6), "year"] = int(
        2015
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 7), "year"] = int(
        2015
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 7), "year"] = int(
        2016
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 8), "year"] = int(
        2016
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 8), "year"] = int(
        2017
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 9), "year"] = int(
        2017
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 9), "year"] = int(
        2018
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 10), "year"] = int(
        2018
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 10), "year"] = int(
        2019
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 11), "year"] = int(
        2019
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 11), "year"] = int(
        2020
    )
    data.loc[(data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 12), "year"] = int(
        2020
    )
    data.loc[(data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 12), "year"] = int(
        2021
    )

    data["weight_yearx"] = np.nan
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 1), "weight_yearx"
    ] = data.indscus_xw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 1), "weight_yearx"
    ] = data.indscus_xw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 2), "weight_yearx"
    ] = data.indinus_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 2), "weight_yearx"
    ] = data.indinus_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 3), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 3), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 4), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 4), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 5), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 5), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 6), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 6), "weight_yearx"
    ] = data.indinub_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 7), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 7), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 8), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 8), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 9), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 9), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 10), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 10), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 11), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 11), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 1) & (data.month_recoded <= 12) & (data.wave == 12), "weight_yearx"
    ] = data.indinui_lw
    data.loc[
        (data.month_recoded >= 13) & (data.month_recoded <= 24) & (data.wave == 12), "weight_yearx"
    ] = data.indinui_lw

    data["aidhh_recoded"] = data.aidhh.replace(
        {
            "Yes": "yes",  # this variable encodes caring at home
            "No": "no",
            "no     ": "no",
            "yes    ": "yes",
            "Not available for IEMB": np.nan,
            "don't know": np.nan,
            "proxy": np.nan,
            "missing": np.nan,
            "refusal": np.nan,
            "inapplicable": np.nan,
        }
    )
    data["aidxhh_recoded"] = data.aidxhh.replace(
        {
            "Yes": "yes",  # this variable encodes caring outisde home
            "No": "no",
            "no     ": "no",
            "yes    ": "yes",
            "Not available for IEMB": np.nan,
            "don't know": np.nan,
            "proxy": np.nan,
            "missing": np.nan,
            "refusal": np.nan,
            "inapplicable": np.nan,
        }
    )
    data["aidhrs_recoded_3"] = data.aidhrs.str.strip().replace(
        {
            "inapplicable": np.nan,  # this variable encodes hours caring in 3 categories (this might change in the future)
            "0 - 4 hours per week": "0-19",
            "proxy": np.nan,
            "5 - 9 hours per week": "0-19",
            "10 - 19 hours per week": "0-19",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-49",
            "35 - 49 hours per week": "20-49",
            "varies 20 hours or more": "20-49",
            "0 - 4 hours per week": "0-19",
            "10-19 hours per week": "0-19",
            "Not available for IEMB": np.nan,
            "Varies 20 hours or more": "20-49",
            "varies under 20 hours": "0-19",
            "Varies under 20 hours": "0-19",
            "20-34 hours per week": "20-49",
            "5 - 9 hours per week": "0-19",
            "Other": np.nan,
            "10 - 19 hours per week": "0-19",
            "35-49 hours per week": "20-49",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-49",
            "50-99 hours per week": "50+",
            "other": np.nan,
            "don't know": np.nan,
            "35 - 49 hours per week": "20-49",
            "varies under 20 hours": "0-19",
            "Varies 20 hours or more": "20-49",
            "50 - 99 hours per week": "50+",
            "other": np.nan,
            "refusal": np.nan,
        }
    )
    data["aidhrs_recoded_6"] = data.aidhrs.str.strip().replace(
        {
            "inapplicable": np.nan,  # this variable encodes hours caring in 3 categories (this might change in the future)
            "0 - 4 hours per week": "0-4",
            "proxy": np.nan,
            "5 - 9 hours per week": "5-9",
            "10 - 19 hours per week": "10-19",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-34",
            "35 - 49 hours per week": "35-49",
            "varies 20 hours or more": np.nan,
            "0 - 4 hours per week": "0-4",
            "10-19 hours per week": "10-19",
            "Not available for IEMB": np.nan,
            "Varies 20 hours or more": np.nan,
            "varies under 20 hours": np.nan,
            "Varies under 20 hours": np.nan,
            "20-34 hours per week": "20-34",
            "5 - 9 hours per week": "5-9",
            "Other": np.nan,
            "10 - 19 hours per week": "10-19",
            "35-49 hours per week": "35-49",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-34",
            "50-99 hours per week": "50+",
            "other": np.nan,
            "don't know": np.nan,
            "35 - 49 hours per week": "35-49",
            "varies under 20 hours": np.nan,
            "Varies 20 hours or more": np.nan,
            "50 - 99 hours per week": "50+",
            "other": np.nan,
            "refusal": np.nan,
        }
    )
    data["aidhrs_recoded_4"] = data.aidhrs.str.strip().replace(
        {
            "inapplicable": np.nan,  # this variable encodes hours caring in 3 categories (this might change in the future)
            "0 - 4 hours per week": "0-4",
            "proxy": np.nan,
            "5 - 9 hours per week": "5-19",
            "10 - 19 hours per week": "5-19",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-49",
            "35 - 49 hours per week": "20-49",
            "varies 20 hours or more": np.nan,
            "0 - 4 hours per week": "0-4",
            "10-19 hours per week": "5-19",
            "Not available for IEMB": np.nan,
            "Varies 20 hours or more": np.nan,
            "varies under 20 hours": np.nan,
            "Varies under 20 hours": np.nan,
            "20-34 hours per week": "20-49",
            "5 - 9 hours per week": "5-19",
            "Other": np.nan,
            "10 - 19 hours per week": "5-19",
            "35-49 hours per week": "20-49",
            "100 or more hours per week/continuous care": "50+",
            "20 - 34 hours per week": "20-49",
            "50-99 hours per week": "50+",
            "other": np.nan,
            "don't know": np.nan,
            "35 - 49 hours per week": "20-49",
            "varies under 20 hours": np.nan,
            "Varies 20 hours or more": np.nan,
            "50 - 99 hours per week": "50+",
            "other": np.nan,
            "refusal": np.nan,
        }
    )

    data["aidhrs_recoded_5"] = (
        data["aidhrs"]
        .str.strip()
        .replace(
            {
                # low
                "0 - 4 hours per week": "0-4",
                # mid-low
                "5 - 9 hours per week": "5-19",
                "10 - 19 hours per week": "5-19",
                "10-19 hours per week": "5-19",
                # mid-high
                "20 - 34 hours per week": "20-49",
                "20-34 hours per week": "20-49",
                "35 - 49 hours per week": "20-49",
                "35-49 hours per week": "20-49",
                # split high properly
                "50 - 99 hours per week": "50-99",
                "50-99 hours per week": "50-99",
                "100 or more hours per week/continuous care": "100+",
                # junk → NaN
                "inapplicable": np.nan,
                "proxy": np.nan,
                "Not available for IEMB": np.nan,
                "varies 20 hours or more": np.nan,
                "Varies 20 hours or more": np.nan,
                "varies under 20 hours": np.nan,
                "Varies under 20 hours": np.nan,
                "Other": np.nan,
                "other": np.nan,
                "don't know": np.nan,
                "refusal": np.nan,
            }
        )
    )

    data["jbstat_clean"] = data.jbstat.str.strip().str.lower()
    data["employed"] = data.jbstat_clean.replace(
        {
            "paid employment(ft/pt)": "employed",  # This variable encodes employed/unemployed status
            "retired": "unemployed",
            "self employed": "employed",
            "family care or home": "unemployed",
            "unemployed": "unemployed",
            "full-time student": "unemployed",
            "lt sick or disabled": "unemployed",
            "on maternity leave": "employed",
            "doing something else": "unemployed",
            "on furlough": "unemployed",
            "on apprenticeship": "employed",
            "unpaid, family business": "unemployed",
            "govt training scheme": "employed",
            "refusal": np.nan,
            "temporarily laid off/short term working": "unemployed",
            "don't know": np.nan,
            "missing": np.nan,
        }
    )
    data["employed_num"] = data.employed.replace(
        {"inapplicable": np.nan, "employed": 1, "unemployed": 0}
    )
    data["employed_3"] = data.jbstat_clean.replace(
        {
            "paid employment(ft/pt)": "employed",  # This variable encodes employed/unemployed status
            "retired": "unemployed",
            "self employed": "self-employed",
            "family care or home": "unemployed",
            "unemployed": "unemployed",
            "full-time student": "unemployed",
            "lt sick or disabled": "unemployed",
            "on maternity leave": "employed",
            "doing something else": "unemployed",
            "on furlough": "unemployed",
            "on apprenticeship": "employed",
            "unpaid, family business": "unemployed",
            "govt training scheme": "employed",
            "refusal": np.nan,
            "temporarily laid off/short term working": "unemployed",
            "don't know": np.nan,
            "missing": np.nan,
        }
    )
    data["wage"] = data.paygu_dv.replace({"inapplicable": np.nan, "proxy": np.nan, "missing": np.nan})
    cpih_data["date"] = pd.to_datetime(cpih_data.date, format="%b-%y")
    data["istrtdaty"] = (
        data["istrtdaty"]
        .astype("str")
        .replace({"inapplicable": np.nan, "missing": np.nan, "don't know": np.nan})
    )
    data["istrtdatm"] = data["istrtdatm"].replace(
        {"inapplicable": np.nan, "missing": np.nan, "don't know": np.nan}
    )
    data["date"] = data["istrtdaty"].astype(str) + "/" + data["istrtdatm"].astype(str)
    data["date"] = data["date"].replace({"nan/nan": np.nan})
    data["date"] = pd.to_datetime(data["date"], format="%Y/%B")
    data = data.merge(cpih_data, on="date", how="left")
    data["jbhrs_clean"] = data.jbhrs.replace(
        {
            "inapplicable": np.nan,
            "proxy": np.nan,
            "missing": np.nan,
            "don't know": np.nan,
            "refusal": np.nan,
            0: np.nan,
        }
    )
    data.loc[data.jbhrs_clean < 1, "jbhrs_clean"] = np.nan
    data["month_jbhrs"] = data["jbhrs_clean"] * 4.33  # times the average amount of weeks
    data["wage_h"] = data["wage"] / data["month_jbhrs"]
    data["ind_inc"] = data.fimnlabgrs_dv.replace({"don't know": np.nan, "missing": np.nan})
    data["ind_inc_deflated"] = (data["ind_inc"] / data["cpih"]) * 100
    data["wage_h_deflated"] = (data["wage_h"] / data["cpih"]) * 100
    data["wage_h_deflated"] = pd.to_numeric(data["wage_h_deflated"], errors="coerce")
    data["hh_inc"] = data.fihhmngrs_dv.replace({-9: np.nan})
    data["hh_inc_deflated"] = (data["hh_inc"] / data["cpih"]) * 100
    data["log_wage_h_deflated"] = np.log(data["wage_h_deflated"])
    data.loc[data.hh_inc_deflated < 0, "hh_inc_deflated"] = np.nan
    data.loc[data.ind_inc_deflated < 0, "ind_inc_deflated"] = np.nan
    data["health"] = data["health"].str.strip().str.lower().map({"yes": 1, "no": 0})

    # trimming
    data["hh_inc_deflated"] = trimmer(data["hh_inc_deflated"])
    data["ieqmoecd_dv"] = data["ieqmoecd_dv"].replace({-9: np.nan})
    data["hh_inc_deflated_raw"] = data["hh_inc_deflated"].copy()
    data["hh_inc_deflated"] = data["hh_inc_deflated"] / data["ieqmoecd_dv"]
    data["ind_inc_deflated"] = trimmer(data["ind_inc_deflated"])
    data["wage_h_deflated"] = trimmer(data["wage_h_deflated"])
    data["log_wage_h_deflated"] = trimmer(data["log_wage_h_deflated"])
    data["dvage"] = data.dvage.replace(
        {"missing": np.nan, "don't know": np.nan, "refusal": np.nan, "inapplicable": np.nan}
    )
    data["dvage"] = trimmer(data["dvage"])
    data["pidp"] = data["pidp"].astype(str)
    return data


def isc_data_preparation(data, conditions: dict):
    out = data.copy()
    employed = conditions["employed"]
    dropna = conditions["dropna"]
    target_var = conditions["target_var"]
    min_treat_waves = conditions["min_treat_waves"]
    min_waves_pretreat = conditions["min_waves_pretreat"]
    if employed:
        out["unemployed_bool"] = ~(out["employed"] == "employed")
        ever_unemployed = out.groupby("pidp")["unemployed_bool"].transform("any")
        out = out.loc[~ever_unemployed].copy()
    if dropna:
        missing_outcome = out[target_var].isna().groupby(out["pidp"]).transform("any")
        out = out.loc[~missing_outcome].copy()
    out["ever_treated"] = out.groupby("pidp")["treated"].transform(any).values
    out["year_reindex"] = out.sort_values(by=["pidp", "year"]).groupby("pidp").cumcount() + 1
    out.reset_index(drop=True, inplace=True)
    out.sort_values(by=["pidp", "year_reindex"], inplace=True)
    out["year_treated"] = out.year[out.groupby("pidp")["treated"].transform("idxmax").values].values
    out["year_treat_reindex"] = out.year_reindex[
        out.groupby("pidp")["treated"].transform("idxmax").values
    ].values
    out["initial_year"] = out.groupby("pidp")["year"].transform("min").values
    out["reindex"] = out.groupby("pidp")["year_treat_reindex"].transform(create_index).values
    out["years_treated"] = out.groupby("pidp")["treated"].transform("sum").values
    treated = out[out.ever_treated].copy()
    control = out[~out.ever_treated].copy()
    control["ever_treated"] = control.groupby("pidp")["treated"].transform(any)
    treated = treated[~(treated.years_treated < min_treat_waves)]
    treated = treated.drop(treated[(treated.year_treat_reindex < min_waves_pretreat)].index)
    return treated, control


def create_index(x):
    y = np.arange(len(x)) + 1
    return y - x


def get_control_clean(c_data, t_data, features, target_var, weights=None):
    samples = []
    control = c_data.pivot(index="pidp", columns="year")[features].T
    for t_id, carer in t_data.groupby("pidp", sort=False):
        if len(carer) < 5:
            continue
        out = {}
        treat_time = carer["year_treated"].iloc[0]
        carer = carer.dropna(subset=["year"])
        treat = carer.pivot(index="pidp", columns="year")[features].T
        sub_sample = pd.concat([treat, control], axis=1, join="inner")
        out["data"] = sub_sample.dropna(axis=1).astype(np.float64)
        out["treat_time"] = treat_time
        out["treat_id"] = t_id
        out["target_var"] = target_var
        out["weight"] = carer[["year", weights]].set_index("year")
        samples.append(out)
    return samples


def max_consecutive_treatments(group):
    year_treated = group["year_treated"].iloc[0]
    to_count = group[group["year"] >= year_treated]
    to_count = to_count.sort_values(by="year")
    count = 0
    for row in to_count.treated:
        if row:
            count += 1
        else:
            break
    return [count] * len(group)


def load_cohort_samples(treated_file, control_file, target_var):
    """Build the estimator's per-carer samples from two prepared cohort CSVs."""
    features = [
        target_var,
        "dvage",
        "mastat_recoded",
        "sex_recoded",
        "employed_num",
        "hhsize",
        "asian",
        "black",
        "mixed",
        "other",
        "low",
        "middle",
    ]
    unit_columns = ["pidp", "year", *features]
    treated = pd.read_csv(treated_file, usecols=[*unit_columns, "year_treated", "weight_yearx"])
    controls = pd.read_csv(control_file, usecols=unit_columns)
    return get_control_clean(controls, treated, features, target_var, "weight_yearx")
