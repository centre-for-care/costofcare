# Reproduction audit

## Files needed for a fresh analysis

**Rebuilding the current paper from the authors’ numerical inputs requires no additional local file.** A fresh GitHub checkout needs the private input package. The [input inventory](../src/replication/published_inputs.sha256) names all 785 files individually and gives the expected SHA-256 of each. Adding only the UKHLS income files to a checkout is insufficient for an exact historical replay.

**An exact-vintage survey refit requires the twelve original household-response files.** The release is UK Data Service study 6614, 17th edition, November 2022. Each name below belongs under `data/bhp_ukhls_data_stata/UKDA-6614-stata/stata/ukhls/`.

| Wave | Original file | Wave | Original file |
| --- | --- | --- | --- |
| 1 | `a_hhresp.dta` | 7 | `g_hhresp.dta` |
| 2 | `b_hhresp.dta` | 8 | `h_hhresp.dta` |
| 3 | `c_hhresp.dta` | 9 | `i_hhresp.dta` |
| 4 | `d_hhresp.dta` | 10 | `j_hhresp.dta` |
| 5 | `e_hhresp.dta` | 11 | `k_hhresp.dta` |
| 6 | `f_hhresp.dta` | 12 | `l_hhresp.dta` |

All 24 November 2022 wave files, the CPIH series and the household dictionary were present for the audit. Joining the individual and household interviews by wave and household ID produced 500,757 person-wave interviews. The raw checker compares the individual files and CPIH against the publication manifest. It also checks the private household checksums supplied with the waves when available.

```bash
python src/reproduce.py check-inputs --mode raw
python src/preprocessing/prepare_paper_panel.py --work-dir outputs/refit
```

### Using a separately obtained household release

Place the twelve household-response files in a release-specific subdirectory of the ignored `data/household_responses/` tree. The raw-input checker reports the files it finds, their Stata header dates and the survey fields available. Where a private `SHA256SUMS` record accompanies the release, the checker can compare each file with that record. The publication command continues to use the original paper input manifest.

The following example preserves the gross household income in a retained extract and adds fields absent from that extract by household ID and wave. Replace the example folder name with the release folder you supplied.

```bash
python src/preprocessing/prepare_paper_panel.py --household-extract data/cleaned/generated_new.dta --household-dir data/household_responses/my-release --work-dir outputs/refit
```

### Raw fits verified against the manuscript

The canonical household models for S3 (pooled care hours), S4 (50–99 and 100+ hours) and S8 (health adjustment) require complete equivalised gross household income histories for carers and potential donors. They fit gross, unequivalised household income. All 120 household panel/year means and 240 seeded interval endpoints matched to the penny. For S7 the paired November waves recovered all 8,449 carers, all 60 means and all 120 endpoints to the penny. The raw S7 figure also rendered identically at 150, 300 and 600 dpi.

The S5/S6 setting models fit net personal or unequivalised net household income. The household model requires a positive OECD scale in every interview. The November survey matched all 69,618 personal and 68,470 household observed income values. The refits recovered the published carer rosters and event-year coverage for all eight panels. High-intensity household means and confidence limits matched to the penny. Thirteen of 14,102 unweighted fitted synthetic income trajectories differed by more than one penny in any plotted year. Each of those trajectories could be formed using the nine currently selected donors and different weights. The original fitting inputs and weights would distinguish why. The largest mean discrepancies were £0.1043 (S5 household), £0.0662 (S6 household), £0.021 (S5 personal) and £0.302 (S6 personal).

The following examples use the panel prepared above. The employment refits and remaining discrepancies are recorded below.

```bash
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates --family pooled --outcome hh_inc_deflated_raw
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates --family setting --outcome hh_inc_deflated_raw
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates --family employment
```

### Files and run records still needed for an exact historical refit

All figures and tables rebuild from the 785 private numerical and survey inputs. The following gaps apply when independently generating those inputs from the original survey or simulations. The original filenames of the missing scripts and random-state records have not been established.

| Manuscript item | Material to request | What the checks established |
| --- | --- | --- |
| S19, individual income by employment | The executed employment fit and donor eligibility rules, or the original selected donor IDs/order and weights for each carer. The treated roster is recovered. | All 5,555 published carer/group memberships and every event-year observation are recovered with gross labour income and the three-pre-care-interview rule. The previous fit lost 12 carers through missing values of an employment covariate. Their inclusion is verified. Donor fits still differ, with the largest mean discrepancy around £162/month for high-intensity self-employed carers. Five of the 60 confidence intervals changed inclusion of zero. |
| S20, household income by employment | For exact sub-pound estimates, the original fit settings and donor weights for low-intensity employed carers. | All 66,853 observed incomes match net household income divided by the OECD scale and employment status at that interview. The fit including health and an eight-year window recovers all 7,807 published memberships and every event-year observation. Some carers contribute to multiple categories. Five of the six panels agreed to numerical precision. All 60 means and 120 confidence limits rounded to the same whole pound. All 60 intervals agreed on inclusion of zero. For low-intensity employed carers the largest discrepancy was £0.06 in a mean and £0.16 in a limit. |
| S5 and S6, care inside and outside the household | The original covariate inputs and estimator configuration, or the selected donors and their fitted weights for 13 differing cases. | The survey data, outcomes, carer rosters and event-year coverage have been recovered. The largest remaining panel/year mean discrepancies are reported above. |
| Figures 3 and 4, Vagni and Breen confidence bands | The 50 resampled donor sets for each carer's fit, or the original random-generator states with donor order and resampling routine. | The 12 publication variance CSVs have one aggregated within-carer variance per event year. These reproduce the bands. Seed 2021 reproduces the separate across-carer percentile intervals. |
| S18, Monte Carlo | The resampling, treatment-assignment and fitting script with random states, or the sample membership and multiplicities, survey IDs and assigned onset years for each draw. The separately fitted observed reference also needs its historical fit configuration for an exact replay. | All 500 fitted draw matrices and the observed reference exist. Columns in the unweighted historical files are numbered consecutively within each draw. |
| S1, donor-pool benchmarks | The simulated populations or the Python random states for the 190 pool-size/trial jobs (19 sizes × ten labels). For the additional sentence about other optimisers, the solver names, settings and comparison output remain unidentified. | All 190 simulated donor rosters and their recorded fit statistics and runtimes exist. Replaying the ten labels with Python's random generator recovered 0 of 4,750 donor sets. Timings are measurements from the original machine. |

The historical preparation notebook mentions `data/strata/`, `data/sub_strata/` and `data/full_strata/`. Its low-intensity household employment exports include `hhi_emp_lo.csv`, `hhi_emp_lo_unemp.csv` and `hhi_emp_lo_semp.csv`. These are search terms for the historical files. The available notebook has not been verified as the producer of the published S20 strata.

The supplementary employment discussion and S20 caption describe a fixed pre-care classification. The observed household series uses status at each interview. The S5/S6 and S20 outcomes also differ from the general gross-income definition in the manuscript's variable descriptions.

A fresh baseline point-estimate run fitted every available carer in the four bands for each outcome. The 8,494 individual-income, 8,495 household-income and 8,061 income-share cases and their event-year availability matched the published matrices (228,063 observed case-years in the plotted window). For individual and household income, the largest absolute differences in group/event mean gaps and matched-set placebo means were below £0.00000057 and £0.0000038 respectively. In Figure 4, two income-share case trajectories differed by more than 0.01 percentage point, with a maximum case-level difference of 5.0223 percentage points. The largest difference in the 60 plotted income-share means was 0.00131 percentage points. This run verified point estimates and matched-set placebos. Exact historical donor-bootstrap resamples remain unavailable.

Fresh sex-, ethnicity- and age-stratified fits recovered every published case and missing-value pattern. The largest absolute group/event mean difference was £0.00000080 by sex, £0.00229 by ethnicity and £0.00001082 by age. All group means rounded to the published penny. For S11, ten of the 240 seeded interval endpoints round to an adjacent penny, across panels c, e, g and h. At individual-case level, 693 ethnicity-specific synthetic trajectories differed by more than a penny, with a maximum difference of £2.772. All observed carer trajectories matched within £1.5 × 10⁻¹¹. The original numerical inputs keep the published endpoints reproducible.

The largest fresh-versus-published individual-income mean difference for S3, S4 and S8 was below £0.000001 per month. Some participant-level synthetic values in the pooled and health-adjusted fits differed even where all plotted estimates and limits rounded to the published penny. The original fitted donor order, weights and software versions would help identify the source of these differences and those in the baseline income-share and ethnicity fits above.

The partial raw rebuild reproduced the Figure 2 PDF and the typeset contents of Tables 1, 2, S1, S3–S5 and S11–S16. All 90 counts in Table S2 also agreed. The maximum difference in any unrounded Table 2 confidence limit was £0.00370.

### Check against the historical plotting bundle

The historical plotting notebook ran across all 49 nonempty code cells in two test replays after restoring its inputs, repairing a merged Python statement, selecting the four observed care-hour categories and providing its table output directory. The delivery contained 434 files. SHA-256 comparison found existing copies of all 431 numerical CSVs and the plotting helper. The notebook's only changed cell pointed to a relative output directory. All 17 items on its missing-files list were located, including the cleaned Stata panel, eight DiD spreadsheets and eight synthetic DiD spreadsheets. Synthetic DiD is omitted from the current manuscript. The publication build uses native Stata numerical exports for DiD.

A clean build used 127 byte-identical inputs directly from the delivery and the remaining 658 from the private publication inventory. All 75 products passed their expected hashes. The live manuscript matched the 26 external PDFs, the inline Figure 1 TikZ and all 18 typeset tables. All 98 coded numerical claims and diagnostics passed. The same outputs were verified again after the delivery was removed. The twenty fitted gap matrices used for S5, S6, S19 and S20 were identical to the current manuscript inputs. Six additional gross household employment matrices correspond to a different analysis. Using them would change the sample and estimates. The legacy notebook also used an earlier income baseline and duplicated high-intensity inputs in S9 and S11. The publication workflow uses the corrected subgroup inputs and the agreed year-zero convention.

## Matching and sensitivity analysis

Independent single-process Stata refits on the retained cleaned panel reproduced all 56 published rows behind Tables S6 and S7 byte-for-byte. The eight native event-study exports, models and pre-trend test results reconstruct Figure S23 and Tables S8–S10 exactly. An independent earlier refit on the retained cleaned panel covered all eight native models. Its 120 coefficients, 120 standard errors and 240 interval endpoints agreed with the historical spreadsheets to their rounding precision (maximum absolute difference below £0.00005).

The supplementary matching paragraph also makes a claim about hidden bias. Recomputing the 70 matching diagnostics supported the paper’s specific household-income example at year +5 for the 0–4-hour group. Among 1,416 matched pairs, the signed-rank p-value was .00265 at Γ = 1 and reached .108 under the worst-case bound at Γ = 1.1. Across the 56 published group/year comparisons, 37 were significant at Γ = 1. Of those, 12 lost significance at the worst-case Γ = 1.1 bound and 25 remained significant. At least one post-match background covariate differed at the 5% level in 25 of the 56 comparisons. The joint balance test rejected in two. The manuscript’s general statement that “the treatment effect loses its significance” should be limited to the affected comparisons. Γ = 1.1 allows a 10% difference in treatment odds within a matched pair. This sensitivity test measures how much hidden bias could affect the inference.

## Coverage of the numerical build

| Manuscript item | Inputs used |
| --- | --- |
| Figure 1 | Standalone TikZ, with the drawing body checked against the inline manuscript version |
| Figure 2 | Cleaned person-wave panel |
| Figures 3 and 4 | Primary four-band case-level gaps and within-carer variances for income and income share |
| S1 | Six empirical benchmark and donor-ID files and 21 simulated benchmark and ID files |
| S2, S10, S12, S14, S21 and S22 | Primary observed and synthetic income series for baseline, sex, ethnicity, age and the two care-duration rules |
| S3–S8 | Additional estimates for pooled care intensity, the upper hours split, care setting, equivalised household income and health adjustment |
| S9, S11 and S13 | Primary gap series by sex, ethnicity and age |
| S15 and S16 | Primary gaps restricted to three or five successive observed care reports. Across the income outcomes and intensity bands, all 3,107 three-report and 1,062 five-report case trajectories checked match the corresponding baseline subsets. |
| S17 | Primary case-level average placebo effects for each matched set |
| S18 | One additional reference fit and 500 fitted draws |
| S19 and S20 | Additional income fits by care intensity, separating pre-care employment for individual income from employment at each interview for household income |
| S23 | Eight native Stata event-study exports, for two outcomes and four care-intensity bands |
| Tables 1 and S1 | Cleaned panel, individual survey files and the household data dictionary |
| Tables 2, S3–S5 and S11–S16 | Primary case-level effects and trajectories |
| Table S2 | Additional event-year availability by care setting |
| Tables S6–S10 | Stata matching estimates, difference-in-differences event estimates and pre-trend diagnostics |

The full build opened 782 of the 785 files after input verification. The three others are the CPIH series used for raw preprocessing, the UK Data Service release record and the Stata version record. An independent rebuild started with empty output directories and no figure or table files. All 27 figure PDFs, all 18 table CSVs, all 18 LaTeX table fragments and all 12 figure-data CSVs matched their expected SHA-256. The 26 external figure PDFs and the 18 table fragments were also checked directly against the manuscript. Figure 1 is inline TikZ. All 101 current quantitative checks passed, including checks of the lower, intermediate and advanced education fractions in all five Table 1 columns. These comparisons use the current manuscript as the reference. [Figure hashes](../src/figures/manuscript_figures.sha256) · [Table and export hashes](../src/replication/published_tables.sha256)

## Software used for exact rendering and native fits

The release build passed in a clean Python 3.12.7 environment installed from the pinned public wheels. It used pdfTeX 1.40.28 (TeX Live 2025) with TikZ and the Helvetica TeX packages. The Matplotlib wheel uses FreeType 2.6.1. For byte-for-byte Python PDF comparisons, the original Helvetica regular font has SHA-256 `5f865ddf37549ae44630b13a501f813086e2ae974adc86b97337cd9ee4b1e4ff` and the bold font has SHA-256 `05291f9de00325c3a3f1acdf9a35a8ce4b4fd7d32394482ebb1699ba7ac73ed5`. Font substitution can change PDF bytes and text placement. [Python environment](../requirements.txt)

The retained model exports record Stata 19.5, `psmatch2` 4.0.12, `csdid` 1.73, `drdid` 1.71 and `csdid_estat` 1.61. The comparison-table runner identifies the package revisions. The separate balance and sensitivity checks use `pstest` and `rbounds`. [Table refit code](../src/tables/comparison_tables.py) · [Diagnostic do-file](../src/replication/verify_matching_diagnostics.do)
