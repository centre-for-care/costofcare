# Analysis guide

The study estimates how individual labour income and household income change when someone begins providing informal care. We follow respondents over time, align their interviews to the first report of care, and fit a synthetic control for each carer. We also estimate two comparisons in Stata and examine how the synthetic-control results vary by care intensity, income measure and respondent characteristics. [Study](https://arxiv.org/abs/2411.10314) · [Vagni and Breen’s method](https://academic.oup.com/esr/article/37/5/834/6325498)

## Inputs

Use Understanding Society waves 1–12 from UK Data Service study 6614, 17th edition (November 2022). Each wave supplies an individual-response file and a household-response file, joined on household identifier within wave. The 24 wave files yield 500,757 person-wave interviews. The 25th input is a monthly CPIH series used to express income in 2015 pounds. The input manifest lists all paths and file checksums. [UK Data Service edition](https://doi.org/10.5255/UKDA-SN-6614-18) · [Input manifest](../src/stage_0_preprocess/inputs.sha256)

| Input | Location relative to the data project |
| --- | --- |
| Individual and household survey records | `data/bhp_ukhls_data_stata/UKDA-6614-stata/stata/ukhls/`; supply both `*_indresp.dta` and `*_hhresp.dta` for every wave from `a` to `l`. |
| Monthly CPIH | `data/inflation/cpih_uk_88_23.csv` |

The command `python3 src/stage_0_preprocess/prepare_cpih.py` creates the CPIH file from ONS series L522 (2015 = 100), using the vintage released on 15 February 2023. It retains 421 monthly observations from January 1988 through January 2023. The study uses the recorded value 114.682 for December 2021, where the public series displays 114.7. For offline preparation, use `--source /path/to/ons-download.csv`. [ONS vintage](https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/l522/mm23/previous/v90) · [CPIH preparation](../src/stage_0_preprocess/prepare_cpih.py)

## Run the pipeline

Run `./run.sh` from the checkout. To use a different input directory, run `./run.sh --inputs /path/to/project`. That directory should contain the `data/` structure above. The run prepares the survey, estimates the models and simulations, and writes figures and tables. Progress bars from `tqdm` show stages and completed scripts and notebooks. A private UTC-timestamped log in `outputs/logs/` records the individual commands and output.

| Stage | Entry point or directory | Work |
| --- | --- | --- |
| 0. Preprocessing | [prepare_panel.py](../src/stage_0_preprocess/prepare_panel.py) | Join the raw waves, derive event times and harmonise covariates, incomes and interview weights. |
| 1. Exploratory analysis | [survey_summary.py](../src/stage_1_eda/survey_summary.py) | Calculate survey-weighted interview frequencies by event year and weekly care hours. |
| 2. Comparison estimators | [fit_comparisons.py](../src/stage_2_comparisons/fit_comparisons.py) | Run the Stata do-files for propensity-score matching, group-time difference-in-differences, covariate balance and hidden-bias tests. |
| 3. Individual synthetic controls | [fit_effects.py](../src/stage_3_synthetic_controls/fit_effects.py) | Fit donor weights for each carer, estimate income gaps, and calculate the baseline and subgroup series. |
| 4. Simulations | [Simulation scripts](../src/stage_4_simulations/) | Benchmark empirical and simulated donor pools for S1, then fit the 500 placebo draws for S18. |
| 5. Figures | [make_figures.ipynb](../src/stage_5_figures/make_figures.ipynb) | Draw all 27 figures, including the design schematic, survey summaries, model estimates and simulations. |
| 6. Tables | [make_tables.ipynb](../src/stage_6_tables/make_tables.ipynb) | Produce all 18 descriptive, model and diagnostic tables in CSV and LaTeX. |
| 7. Optional checks | [check_results.py](../src/stage_7_checks/check_results.py) | Compare outputs and selected numerical results with the reference release when `--check` is requested. |

A standard run covers seven stages with seven scripts and two notebooks. Stage 4 runs three of those scripts. Adding `--check` gives eight stages with eight scripts and two notebooks. Stage 2 launches its Stata jobs separately, including eight outcome-by-intensity difference-in-differences models. [Pipeline driver](../src/run_analysis.py)

## Estimation

**Individual synthetic controls.** The baseline nearest-neighbour search includes the carer and up to nine eligible donors with similar pre-care income and covariates (`k_n=10`). Figures S19 and S20 use the baseline nine-donor limit, observed pre-care years −8 through −1 and donor-distance penalty (λ = 0.01). Smaller eligible pools can supply fewer donors. We fit weights to the selected donors and compare their weighted income with the carer’s observed income. The baseline income models require at least five usable interviews overall, with the first report of care at the third observed interview or later. Pre-care interviews may be separated by gaps. The baseline models select donors and fit weights using all available observations in event years −8 to −1. The baseline fits include 8,494 carers for individual income, 8,495 for household income and 8,061 for individual income share. [Synthetic-control stage](../src/stage_3_synthetic_controls/)

**Matching indicators.** The baseline models use indicators for lower and intermediate education. Both indicators are zero for advanced and unclassified qualifications. The four ethnicity indicators are all zero for White and unclassified ethnicity. Table 1 calculates education proportions only among interviews with classified qualifications.

**Interview weights.** For each event year, multiply each carer’s observed income and income gap by their interview weight. Divide each sum by the number of contributing carers. This gives the mean interview-weighted income and gap used in the penalty calculation. The annual means depend on the scale of the interview weights.

**Transition year and income penalty.** Year 0 is the interview at which caring is first reported. Income at that interview can reflect only part of a month spent caring. We give equal weight to the annual means from years +1 to +6 in the numerator and to mean observed income in years −8 to 0 in the denominator. For the 50+ hours group, the monthly individual loss of £162.42 is 44.80% of £362.54. The household loss of £232.87 is 11.88% of £1,959.59. For men providing at least 20 hours, the individual estimate at year +3 is −£146 (95% CI −£288 to +£6). Table S11 reports an average loss of £137 across years +1 to +6 for the same group.

**Intervals and placebos.** The pointwise percentile intervals use 1,000 bootstrap samples of carers observed at each event year, initialising the generator with seed 2021 in each panel. Figures 3 and 4 also show a Vagni–Breen band. Both components use interview-weighted gaps. For each carer and event year, multiply the sample variance of the gaps from 50 donor resamples by the squared interview weight. Average these variances across carers, add the sample variance of the interview-weighted gaps across carers and divide by the number of observed gaps. The grey limits are the estimated mean plus or minus 1.96 times the square root of this quantity. Donor resampling uses seed 2021 and the respondent identifier. S17 reassigns treatment within each matched set. In S18, respondent histories are sampled with replacement, so the nine donor records assigned to a placebo case can represent fewer than nine distinct people. [Simulation stage](../src/stage_4_simulations/)

**Stata comparisons.** For propensity-score matching, `psmatch2` estimates a probit model with survey-year indicators and selects one nearest control interview per treated interview, with replacement, common support and a 0.01 caliper. Control interviews must have inapplicable care hours and belong to people who never report classifiable care hours in the panel (`control == 1 & treated_ok == 0`). Carers remain in their onset group at the specified event year even if they have stopped caring. The do-files initialise the random and sort seeds to 2021. They use `pstest` to assess post-match balance and `rbounds` to examine sensitivity to hidden bias. For difference-in-differences, `csdid, method(drimp)` estimates cohort-by-year contrasts against never-treated respondents observed in both relevant periods. It uses interview weights, inverse probability tilting and weighted least squares. `estat event, window(-8 6)` gives the event-year estimates and analytical standard errors. `estat pretrend` tests the joint null of zero estimable pre-care contrasts. [Stata comparison estimator](../src/stage_2_comparisons/estimate_comparisons.do) · [Balance and hidden-bias tests](../src/stage_2_comparisons/matching_diagnostics.do)

## Outputs

| Location | Contents |
| --- | --- |
| `outputs/figures/` | Four main PDFs, `figure_1.pdf` through `figure_4.pdf`, and 23 supplementary PDFs, `si_figure_1.pdf` through `si_figure_23.pdf`. |
| `outputs/tables/` | Two main tables, `table_1` and `table_2`, and 16 supplementary tables, `si_table_1` through `si_table_16`, each in CSV and LaTeX. |
| `outputs/estimates/` | Numerical series, the `figure_data_index.csv` inventory and figure-specific folders. |
| `outputs/estimates/notebooks/` | Executed `make_figures.ipynb` and `make_tables.ipynb` with inline outputs from the full run. |
| `outputs/refit/` | Private survey panel, case-level fitted values, comparison-model exports and simulation draws. |
| `outputs/logs/` | Private progress logs, timestamped in UTC. |

### Figure data

Look up a figure in `outputs/estimates/figure_data_index.csv`. Its files sit in `outputs/estimates/figure_N/` for main figures and `outputs/estimates/si_figure_N/` for supplementary figures, where `N` is the figure number. Panel filenames use the lowercase letter shown in the figure. Case-level observed incomes, synthetic incomes, differences and variance inputs remain under `outputs/refit/data/estimates/`. The income-effect and trajectory panel summaries record the paths to their fitted inputs relative to `outputs/refit/`.

| Figure | Files to inspect within its folder |
| --- | --- |
| 1 | `schematic.tex` contains the TikZ source for the illustrated example. |
| 2 | `event_year_interviews.csv` includes weighted and unweighted interviews by care hours. `income_hexagons.csv` and `hexagon_vertices.csv` give bin centres, counts and geometry. `age_income.csv` pairs the observed age means with the LOWESS curve. `sex_interviews.csv` and `ethnicity_interviews.csv` contain the grouped bar values. |
| 3 and other income-effect figures | `panel_a.parquet` holds the point estimate, sample count and confidence limits by event year. Where a Vagni–Breen band is shown, the file also includes its limits and its within- and between-carer variance inputs. `panel_a_bootstrap.parquet` records each of the 1,000 draw means by `event_year` and `draw`. The other panel letters follow the same convention. |
| S2 and other income trajectories | `panel_a.parquet` gives observed income, synthetic income, the difference and the respective sample counts by event year. |
| S1 | `empirical_fit.csv` and `empirical_reuse.csv` give UKHLS model fit and donor reuse. The `simulated_fit_by_seed.csv` and `simulated_reuse_by_seed.csv` files give the corresponding simulations. Their `*_envelopes.csv` files contain the means and min–max limits. |
| S18 | `placebo_trajectories.csv` contains all 500 draws. `observed_effect_and_envelopes.csv` gives the observed effect and pointwise envelope limits. `envelope_membership.csv` records which complete trajectories fall inside each envelope. |
| S23 | `event_studies.csv` records the panel, outcome and event year, Stata’s estimate and standard error, full-precision confidence limits and the rounded values used for the markers and bars. |

### Figures and tables

Each notebook follows publication order, with an explanation and the corresponding figure or table under its numbered heading. Open the executed copies in `outputs/estimates/notebooks/` to read the results of a full run. To regenerate either set of outputs, open the corresponding source notebook and use **Run All** in Jupyter. The figure notebook contains the TikZ design schematic and the Matplotlib code for the survey, income effects, model comparisons and simulations. The table notebook contains the data selections, summaries and formatting for each numbered table. [Figure notebook](../src/stage_5_figures/make_figures.ipynb) · [Table notebook](../src/stage_6_tables/make_tables.ipynb)

To redraw particular figures or tables from the terminal, run the notebook with the project interpreter. The example draws Figures 2 and S7 and writes Tables 2 and S11. Use `--root` if your fitted data are outside `outputs/refit/`, and `--survey-root /path/to/project` for the table notebook if the raw survey inputs live outside this checkout. Omit `--figures` or `--tables` to produce the full set.

```bash
.venv/bin/python src/run_notebook.py src/stage_5_figures/make_figures.ipynb --figures 2 S7
.venv/bin/python src/run_notebook.py src/stage_6_tables/make_tables.ipynb --tables 2 S11
```

Refit S19 and S20 if donor employment was assessed outside the carer's three latest pre-care interview years. Refit S3–S6 if your existing estimates use interviews before year −8. Also refit any earlier models that used net income for S5, S6 or S20, or included long-term illness in S20. The intermediate filenames are unchanged. A full `./run.sh` run refits them automatically. To update these outputs from an existing prepared panel, run

```bash
for family in pooled upper_hours setting; do
    .venv/bin/python src/stage_3_synthetic_controls/fit_effects.py --family "$family" \
        --root outputs/refit --output-dir outputs/refit/data/estimates
done
.venv/bin/python src/stage_3_synthetic_controls/fit_effects.py --family employment \
    --root outputs/refit --output-dir outputs/refit/data/estimates
.venv/bin/python src/run_notebook.py src/stage_5_figures/make_figures.ipynb --figures S3 S4 S5 S6 S19 S20
.venv/bin/python src/run_notebook.py src/stage_6_tables/make_tables.ipynb --tables S1 S2
```

The release writes `si_figure_5.pdf` and `si_figure_6.pdf`. The manuscript uses the suffix `_gross.pdf` for these two files. Its original PDFs were rendered with Python 3.14.6, Matplotlib 3.11.0, NumPy 2.4.6, pandas 3.0.3 and SciPy 1.18.0. The pinned release environment reproduces the same counts and all 120 estimates and interval bounds to the penny. PDF font embedding and layout can differ between Matplotlib versions.

| Figure or table | Calculation |
| --- | --- |
| Figure 1 | Illustrate how the carer and donors are aligned over event time and how their income trajectories are compared. |
| Figure 2 and Table 1 | Calculate survey-weighted and unweighted interview summaries from the new panel. Table 1 uses the original qualification categories. |
| Figures 3, 4 and S2, Tables 2 and S3–S5 | Fit individual synthetic controls for gross labour income, gross unequivalised household income and individual income share. Produce the four-band event-year gaps, income trajectories, prediction errors and average penalties. Table 2 also uses the subgroup fits below. |
| S1 | Compare pre-care prediction error, effective donor counts and donor reuse for 19 pool sizes from 3 to 300. Fit the UKHLS benchmarks to the same 512 individual-income carers or 516 household-income carers at each size. Generate ten seeded random-walk populations, each with 25 treated cases and 1,000 candidate donors. |
| S3, S4, S7 and S8 | Fit pooled intensity, split the highest band into 50–99 and 100+ hours, apply OECD equivalisation, and add long-term illness as a matching covariate. The S3, S4 and S8 household models require complete equivalised gross income histories but fit unequivalised gross household income. |
| S5 and S6, Table S2 | Fit gross labour income and gross unequivalised household income for care provided only inside or only outside the household at onset. The household sample requires a positive OECD equivalence scale. Table S2 counts contributing gross labour income cases by event year, including the pooled comparison. |
| S9–S14, Tables S11–S16 | Refit by sex, ethnicity and age, using under 20 versus at least 20 hours at onset. Use age at each interview. Omit age-group years with no positive total survey weight from both gaps and trajectories. Average losses over years +1 to +6. For high-intensity carers under 25, Tables S15 and S16 mark the loss and percentage with † and use years +1 to +5 because year +6 has zero total survey weight. Panels d and h in S9 use low-intensity men and in S11 use low-intensity non-White carers. |
| S15 and S16 | Require at least three (S15) or five (S16) observations in the eight years before the first report of care. Gaps are allowed. Exclude year 0 from the count and retain every pre-care observation in the fitting window, regardless of subsequent care duration. Calculate monthly income gaps and pointwise bootstrap intervals. |
| S21 and S22 | Select carers reporting care at the first three or five successive observed interviews from onset, allowing missed waves between reports. Use baseline pre-care eligibility. Omit trajectories, gaps and intervals for group-years with no positive total survey weight. S22b starts at −6 because both interviews at −7 had zero weight. |
| S17 | Reassign treatment to each member of the original matched set in turn. Fit weights using the remaining members, then average placebo gaps within sets and across carers. |
| S18 | Resample never-carer respondent histories and assign placebo care on observed high-intensity carers’ interview schedules. Select nine donor records per placebo case, refit their weights and compare the 500 simulated event-year trajectories with the observed high-intensity individual-income series from Figure 3. |
| S19 | Group 5,555 carers by employment status in the three latest pre-care interviews, allowing gaps. Require donors to match the carer's group in those same survey years. For both, the latest status must be recorded and earlier recorded statuses must agree. Fit gross monthly labour income using the baseline window and weighting rule. |
| S20 | Group 5,538 carers by pre-care employment status using the same rule as S19. Each carer contributes to one group. Fit gross monthly household income without equivalisation, as in the household baseline. As in S19, omit employment and long-term illness from matching and fit penalised weights for up to nine donors using observed years −8 to −1. |
| S23 and Tables S6–S10 | Fit probit propensity scores, match interviews by nearest neighbour, and fit eight doubly robust difference-in-differences models in Stata. Export the effects, standard errors, sample sizes and joint pre-trend tests. Rerun post-match balance tests and Rosenbaum bounds for the matching claims in the supplement. |
| Table S1 | Build the variable dictionary after checking the variable labels in both wave-a files. |

## Software

The reference environment is x86-64 Linux with Python 3.12.7, licensed Stata 19.5 Basic (IC, 21 May 2025), Bash, `flock` and pdfLaTeX. Figure 1 uses the standalone class, PGF/TikZ and the PSNFSS Helvetica metrics. The reference TeX engine is pdfTeX 1.40.28 (TeX Live 2025). Matplotlib uses the regular and bold Liberation Sans fonts supplied with the project. The numerical libraries run with one thread per Python process. The reference NumPy and SciPy wheels use the Haswell OpenBLAS kernels on x86-64-v3 CPUs. [Python requirements](../requirements.txt) · [Fonts and licence](../assets/fonts/)

A first run creates `.venv/` with Python 3.12 and installs the packages pinned in `requirements.txt`. To use an existing environment, pass `--python /path/to/python`. For an offline Python installation, supply compatible wheels. The checkout includes all 19 Stata ado files.

```bash
COSTOFCARE_STATA_OFFLINE=1 PIP_NO_INDEX=1 PIP_FIND_LINKS=/path/to/wheels \
    ./run.sh --stata /path/to/stata
```

### Stata packages

The analysis requires licensed Stata 19 or later. The runner locates Stata on the search path or in standard installation directories. To select an executable, pass `--stata /path/to/stata` or set `STATA_BIN`. Stata loads its 19 user-written commands from `src/stage_2_comparisons/ado/`. The runner verifies their SHA-256 checksums and checks the paths Stata resolves. A fresh checkout includes the commands for offline use. [Bundled packages, authors and licences](../src/stage_2_comparisons/ado/) · [Ado checksums](../src/stage_2_comparisons/stata_ado.sha256)

The reference versions include `psmatch2` 4.0.12, `pstest` 4.2.2, `csdid` 1.73, `drdid` 1.71, `csdid_estat` 1.61 and `rbounds` 1.1.6. If a bundled file is missing, the helper can restore the pinned version from `--ado-dir DIR` (`COSTOFCARE_ADO_DIR`), installed packages or an upstream download. Set `COSTOFCARE_STATA_OFFLINE=1` to disable downloads. [Stata environment](../src/stage_2_comparisons/stata_environment.py)

The default uses up to four concurrent single-processor Stata jobs, subject to available CPU cores. To use one at a time, pass `--stata-workers 1` or set `COSTOFCARE_STATA_WORKERS=1`.
