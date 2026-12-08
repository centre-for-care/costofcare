# Cost of Care

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2411.10314-B31B1B)](https://arxiv.org/abs/2411.10314)
[![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](#software)
[![Stata](https://img.shields.io/badge/Language-Stata-1A476F)](#software)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue)](LICENSE)

This project extends the Individual Synthetic Control Method of [Vagni and Breen (2021)](https://academic.oup.com/esr/article/37/5/834/6325498) to estimate how providing informal care affects individual and household income using the UK Household Longitudinal Study (UKHLS). For each carer, we first select non-carers with similar income and characteristics before care begins, then fit synthetic control weights using those selected donors. [Original method implementation](https://github.com/giacomovagni/IndividualSyntheticControl)

<img src="assets/figure-1.png" width="760" alt="Figure 1. Survey waves are aligned to the first report of care. The ten closest donors are selected and weighted to match the carer’s pre-care income. The post-onset gap compares the carer’s income with that of the weighted donors." />

## Prepare the data

Start with [prepare_ukhls_panel.ipynb](src/preprocessing/prepare_ukhls_panel.ipynb). It reads the UKHLS individual- and household-response Stata files from `data/bhp_ukhls_data_stata/UKDA-6614-stata/stata/ukhls/` and the CPIH series from `data/inflation/cpih_uk_88_23.csv`. It writes outcome-specific treated and donor cohorts to `data/strata/`, subgroup files to `data/sub_strata/`, and treated and control extracts for Stata. Raw and OECD-equivalised household income have separate cohorts.

For the Stata analyses, run `do src/preprocessing/build_stata_panel.do` from the repository root. It reads `data/treated_cases.csv` and `data/control_cases.csv`, accepts the older XLSX extracts, and builds `data/cleaned/generated_new.dta`.

## Estimate effects

| Analysis | Entry point | Results |
| --- | --- | --- |
| Baseline individual synthetic controls | [estimate_baseline.py](src/estimation/estimate_baseline.py) | Event-year treatment effects, treated and synthetic trajectories, and bootstrap variances in `outputs/` |
| Subgroup and placebo estimates | [estimate_robustness.ipynb](src/estimation/estimate_robustness.ipynb) | Estimates from matched treated and donor files in `data/sub_strata/` |
| Donor-pool fit, runtime and reuse | [profile_donor_pool.py](src/estimation/profile_donor_pool.py) and [simulate_donor_pools.py](src/estimation/simulate_donor_pools.py) | Empirical and simulated diagnostics in `outputs/logsearch/` |
| Stata comparisons | [Staggered DiD](src/estimation/estimate_staggered_did.do), [synthetic DiD](src/estimation/estimate_synthetic_did.do) and [propensity-score matching](src/estimation/estimate_propensity_scores.do) | Estimates using the cleaned Stata panel |

Run `python src/estimation/estimate_baseline.py` from the repository root. Use `--outcome ii` for individual income only, or `--placebo` to generate the four-intensity placebo results. The baseline runner also accepts paired cohorts in the older `data/byintensity/` layout.

## Draw figures and export tables

| Entry point | Inputs and outputs |
| --- | --- |
| [plot_paper_results.ipynb](src/figures/plot_paper_results.ipynb) | Uses the CSVs in one estimation directory to draw baseline, subgroup and sensitivity figures and export coefficient, sample-count and income-penalty tables. Set `results_dir` to use an archived estimate directory. Each incomplete figure is skipped with the names of its missing inputs. |
| [plot_survey_and_did.ipynb](src/figures/plot_survey_and_did.ipynb) | Uses the cleaned panel for the survey figure and weighted frequency table, and the exported workbooks in `data/dta/did/` and `data/dta/sdid/` for the two event-study figures. |
| [plot_donor_pool_diagnostics.ipynb](src/figures/plot_donor_pool_diagnostics.ipynb) | Draws empirical and simulated diagnostics from the profiling results, with support for archived runs in `data/logsearch/`. |
| [plot_income_draws.ipynb](src/figures/plot_income_draws.ipynb) | Draws the Monte Carlo individual-income figure from the reference estimate and its corresponding draws. |
| [describe_stata_panel.do](src/figures/describe_stata_panel.do) | Generates income profiles and a descriptive summary from the cleaned panel. The full manuscript table also uses the raw wave files. |

The following commands rebuild the manuscript's synthetic-control effect figures from numerical analysis outputs. Run them from the repository root with the private estimate CSVs in the directories shown.

| Command | Figures | Input directory |
| --- | --- | --- |
| `python src/figures/reproduce_published_effects.py` | 3, 4, S13, S15–S17 | `new/outputs/original_he_submission/` |
| `python src/figures/recreate_appendix_income.py` | S3–S6, S8, S19, S20 | `new/outputs/` |
| `python src/figures/plot_subgroup_effects.py` | S9 and S11 | `new/outputs/original_he_submission/` |
| `python src/figures/plot_equivalised_income.py` | S7 | `new/outputs/` |

Each point is the mean of the available carer-level estimates for that panel and event year. The coloured bars show the 2.5th and 97.5th percentiles of 1,000 bootstrap means. Sampling uses replacement within each year, with a random number generator initialised to seed 2021 for each panel. For the placebo analysis (S17), the observations are the saved average placebo effects for each carer's matched set. The hatched Vagni and Breen intervals in Figures 3 and 4 combine the saved within-carer variance estimates with the between-carer variance. In S9 and S11, panels d and h use the low-intensity estimates for male carers and non-White carers, respectively.

The commands write PDFs to `outputs/figures/` and numerical estimates, sample counts and interval endpoints to `outputs/tables/`. The input directories contain several estimation runs. Keep the two directories in the table distinct to reproduce the samples used in the paper.

For the six manuscript figures showing observed and synthetic income trajectories (S2, S10, S12, S14, S21 and S22), set `results_dir = root / "new" / "outputs" / "original_he_submission"` in the synthetic-control plotting notebook. The archived treated and synthetic series in this directory reproduce the published lines.

Figures go to `outputs/figures/` and tables to `outputs/tables/`. Git ignores the project data and generated outputs. Shared survey, estimator, plotting and path code lives in [src/shared/](src/shared/).

## Rebuild the manuscript tables

Run the following command from the repository root to rebuild Tables 1–2 and S1–S16. A fresh fit requires a licensed Stata installation with `psmatch2`, `csdid` and `drdid`. Pass `--stata /path/to/stata` and `--ado-dir /path/to/ado` when these are outside the standard search paths.

```bash
python src/tables/build_manuscript_tables.py --refit-stata
```

The [table builder](src/tables/build_manuscript_tables.py) writes one full-precision CSV and one LaTeX table per table number to `outputs/tables/manuscript/`. Run the command without `--refit-stata` to reuse the numerical model exports in `outputs/tables/model_inputs/`. To compare the results with the 18 inline tables in a manuscript, add `--check-manuscript /path/to/main.tex`. To replace those tables in an up-to-date local manuscript, use `--update-manuscript /path/to/main.tex`.

| Tables | Numerical or documentary inputs |
| --- | --- |
| 1, S1 | Cleaned Stata panel, the 12 UKHLS individual-response files and the original household data dictionary. The dependent-child measure uses the respondent's own children. Education groups are derived from survey qualification codes. |
| 2, S3–S5, S11–S16 | Case-level income trajectories and gaps in `new/outputs/original_he_submission/`. Table 2 uses the seeded bootstrap from the figures. Average losses use years +1 through +6 after the first report of care. The percentage denominator, income through the first care report, averages observed income from year −8 through year 0. The transition interview (year 0) contributes only to this reference. |
| S2 | Available individual-income estimates in `new/outputs/` for each event year and care setting. |
| S6–S10 | Matching and staggered difference-in-differences models on `data/cleaned/generated_new.dta`. The eight event-study workbooks in `data/dta/did/` also supply the comparison series in Figure S23. |

## Software

The Python workflows use Jupyter, NumPy, pandas, SciPy, scikit-learn, pysyncon, tqdm, Matplotlib, seaborn and statsmodels. Reading the ODS workbooks also requires odfpy. The Stata do-files use community commands from `estout`, `distinct`, `csdid`, `grc1leg`, `sdid`, `psmatch2` and `rbounds`.

## License

The project's original code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).

Third-party survey data and documentation are subject to their providers' terms.
