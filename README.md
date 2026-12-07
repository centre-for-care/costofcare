# Cost of Care

This project estimates the income effects of providing informal care using the UK Household Longitudinal Study (UKHLS) and the Individual Synthetic Control Method. [Vagni and Breen (2021)](https://academic.oup.com/esr/article/37/5/834/6325498) · [Original method implementation](https://github.com/giacomovagni/IndividualSyntheticControl)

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
| [describe_stata_panel.do](src/figures/describe_stata_panel.do) | Generates income profiles and the descriptive statistics table from the cleaned panel. |

Run `python src/figures/plot_equivalised_income.py` to reproduce Figure S7 from the four OECD-equivalised household-income estimate files in `new/outputs/`. For each care-hours group and event year, the analysis averages the observed carer–synthetic income gaps and takes the 2.5th and 97.5th percentiles of 1,000 bootstrap means. The bootstrap resamples carers within each year and starts each group's random number generator at seed 2021. The command saves the figure in `outputs/figures/` and its 60 estimates, sample counts and interval bounds in `outputs/tables/equivalised_household_income_estimates.csv`.

Run `python src/figures/plot_subgroup_effects.py` to reproduce the corrected sex and ethnicity effects in Figures S9 and S11. Panels d and h use the archived low-intensity estimates for male carers (S9) and non-White carers (S11). Their pointwise 95% intervals use 1,000 within-year bootstrap samples of carers with seed 2021. The other panels retain the original interval endpoints after checking their plotted means against the submission estimates. Use `--results-dir` for the submission CSVs and `--originals` for the original submission PDFs.

Figures go to `outputs/figures/` and tables to `outputs/tables/`. Git ignores the project data and generated outputs. Shared survey, estimator, plotting and path code lives in [src/shared/](src/shared/).

## Software

The Python workflows use Jupyter, NumPy, pandas, SciPy, scikit-learn, pysyncon, tqdm, Matplotlib, seaborn and statsmodels. Reading the ODS workbooks also requires odfpy. Reproducing the submission intervals for S9 and S11 requires PyMuPDF. The Stata do-files use community commands from `estout`, `distinct`, `csdid`, `grc1leg`, `sdid`, `psmatch2` and `rbounds`.

## License

The project's original code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).

Third-party survey data and documentation are subject to their providers' terms.
