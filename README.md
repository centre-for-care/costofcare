<img src="assets/figure-1.png" width="760" alt="Figure 1. Survey waves are aligned to the first report of care. Up to nine eligible donors are selected and weighted to match the carer’s pre-care income. The post-onset gap compares the carer’s income with that of the weighted donors." />

# Cost of Care

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2411.10314-B31B1B)](https://arxiv.org/abs/2411.10314)
[![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](#software)
[![Stata](https://img.shields.io/badge/Language-Stata-1A476F)](#software)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue)](LICENSE)

This project extends the Individual Synthetic Control Method of [Vagni and Breen (2021)](https://academic.oup.com/esr/article/37/5/834/6325498) to estimate how providing informal care affects individual and household income using the UK Household Longitudinal Study (UKHLS). For each carer, we first select non-carers with similar income and characteristics before care begins, then fit synthetic control weights using those selected donors. [Original method implementation](https://github.com/giacomovagni/IndividualSyntheticControl)

## Reproduce the paper

Run these commands from the checkout root using Python 3.12. Supply the private files at the paths in the [input manifest](src/replication/published_inputs.sha256). It gives the SHA-256 and project-relative path of every file. The UKHLS release used here is UK Data Service study 6614, 17th edition (November 2022), waves 1–12. The release uses 777 private inputs, including all 12 pairs of individual and household response files, the CPIH series, and the case-level fits, benchmark profiles and Monte Carlo draws needed for the other analyses. Git ignores the entire `data/` and `outputs/` trees.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/reproduce.py check-inputs --mode published
python src/reproduce.py published
python src/replication/verify_claims.py
```

The build compiles Figure 1 from TikZ. It prepares the survey panel once and fits the care-setting and employment analyses for Figures S5, S6, S19 and S20 directly from the November 2022 waves. Table S2 uses the same care-setting fits for its sample counts. The other figures use the numerical inputs listed in the manifest. It writes the 27 PDFs to `outputs/figures/`, full-precision CSVs and LaTeX for Tables 1–2 and S1–S16 to `outputs/tables/manuscript/`, and 12 supporting CSVs to `outputs/tables/`. It checks all 75 products against their publication hashes. The claim checker checks the published estimates, interval limits, outcome definitions and simulation summaries. The README header is a PNG rendering of Figure 1.

| Project-relative path | Contents |
| --- | --- |
| `data/bhp_ukhls_data_stata/UKDA-6614-stata/` | Paired individual and household response waves, household dictionary and UK Data Service release record |
| `data/household_responses/<release>/` | Optional private household-wave set for a refit; one response file per wave |
| `data/inflation/`, `data/cleaned/` | Monthly CPIH and the authors’ cleaned panel |
| `data/estimates/primary/` | Case-level results for the four care-intensity bands, subgroups, duration sensitivities and placebos |
| `data/estimates/additional/` | Retained sensitivity estimates, including pooled care hours, health adjustment and the Monte Carlo reference |
| `data/profiles/`, `data/draws/` | Empirical and simulated donor-pool profiles for S1 and 500 Monte Carlo draws for S18 |
| `data/models/` | Stata matching, event-study and pre-trend exports and the software-version record |

For a private transfer between authorised users, `python src/reproduce.py pack --archive /secure/location/paper-inputs.tar.gz` packages the verified files with their project-relative paths. Extract that archive at the root of the receiving checkout. The package includes the household waves used for the publication. Alternative household releases can be supplied separately for sensitivity analyses. The same commands work with a separately stored input tree using `--inputs /path/to/project` for the checker and builder. To recheck an existing output tree, run `python src/reproduce.py verify --output outputs`.

## Refit the analysis

Use the November 2022 household and individual waves for survey refits. The [reproduction audit](docs/reproduction.md#files-and-run-records-still-needed-for-an-exact-historical-refit) lists the historical donor selections, simulation records and numerical settings still needed to recover every original estimate. To use separately obtained waves, place all twelve files in one private subfolder of `data/household_responses/`. Run the raw-input checker to see which directory, file dates and fields it finds. Supply `--household-dir` to select a specific release.

```bash
python src/reproduce.py check-inputs --mode raw
python src/preprocessing/prepare_paper_panel.py --work-dir outputs/refit
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates
python src/tables/build_manuscript_tables.py --refit-stata
```

The preparation command writes the interview-level panel in a separate directory. The estimation command fits individual synthetic controls by analysis family. Use `--family` to select a specification. The table command fits the matching and difference-in-differences models on the retained cleaned panel. New Stata fits go to `outputs/refit/models/`. To compare the resulting tables with an Overleaf checkout, pass `--check-manuscript /path/to/main.tex` to the table builder.

The published synthetic-control intervals use 1,000 within-event-year resamples of the available case-level estimates and seed 2021. The Vagni and Breen bands also use the saved within-carer donor-bootstrap variances. In S9 and S11, panels d and h use the low-intensity male and non-White estimates, respectively. The main income penalty averages years +1 through +6. Its denominator is observed income through the first care report, averaged over years −8 through 0.

## Software

The [requirements file](requirements.txt) pins the Python environment. The publication PDF check also uses pdfTeX with TikZ, Helvetica and the rendering versions in the [audit](docs/reproduction.md). Native comparison refits require licensed Stata, `psmatch2`, `csdid` and `drdid`. Set `STATA_BIN` or pass `--stata` for the executable, and use `--ado-dir` for a separate package directory. The supplementary matching diagnostics additionally use `pstest` and `rbounds`.

## License

The project's original code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).

Third-party survey data and documentation are subject to their providers' terms.
