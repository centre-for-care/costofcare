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

The twelve individual-response files, CPIH series and household dictionary are present. The preparation code joins on the household identifier and wave and reads the wave-prefixed values for nominal gross household income (`fihhmngrs_dv`), net household income (`fihhmnnet1_dv`) and the modified OECD equivalence scale (`ieqmoecd_dv`). The coauthor’s panel preserves the original gross field. A partial rebuild with that field produced 500,757 interviews, 494,555 observed gross household incomes and 494,383 net individual incomes. There were zero observed household equivalence scales or net household incomes in that partial rebuild.

To reproduce this partial check in a separate directory, run the following command from the checkout root.

```bash
python src/preprocessing/prepare_paper_panel.py \
  --household-extract data/cleaned/generated_new.dta --work-dir outputs/refit
```

### Using a separately obtained household release

Place the twelve household-response files in a release-specific subdirectory of the ignored `data/household_responses/` tree. The raw-input checker reports the files it finds, their Stata header dates and the survey fields available. Where a private `SHA256SUMS` record accompanies the release, the checker can compare each file with that record. The publication command continues to use the original paper input manifest.

The following example preserves the gross household income in a retained extract and adds fields absent from that extract by household ID and wave. Replace the example folder name with the release folder you supplied.

```bash
python src/preprocessing/prepare_paper_panel.py --household-extract data/cleaned/generated_new.dta --household-dir data/household_responses/my-release --work-dir outputs/refit
```

To compare a net household outcome for the setting models or an equivalised net outcome for the employment models, run a variant on this prepared panel. Variant results go under the specified output directory, separated by model family and outcome definition.

```bash
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates --family setting --household-variant net
python src/estimation/fit_manuscript_effects.py --root outputs/refit --output-dir outputs/refit/estimates --family employment --household-variant net-oecd
```

### Other requirements for an exact historical refit

| Affected analysis | What is available | What is missing or unverified |
| --- | --- | --- |
| Figures 3 and 4, Vagni and Breen bands | Saved within-carer variances and case-level gaps. These rebuild the bands exactly. | The original within-carer donor-bootstrap resamples or their random state. Seed 2021 reproduces the publication’s *across-carer* percentile intervals. A new seed for the earlier within-carer draw need not reproduce its variances. |
| S1, donor-pool diagnostics | The two empirical profiles, selected donor IDs and numerical profiles of the ten historical simulations. | The random state for the historical simulated populations. Some original code seeded NumPy while drawing from Python’s separate random generator. Elapsed times are measurements from the historical machine. A rerun produces new timings. |
| S3, S4 and S8, household income | The original case-level matrices reproduce the published effects. Fresh gross-household fits can be run with the coauthor’s nominal field. | The historical alternative-run eligibility and donor-pool rules. The S3 and S4 treated rosters agree with the archived S7 sample at the corresponding hours cutoffs. Restoring only those carer IDs is insufficient to reproduce the fits. |
| S5 and S6, care inside and outside the household | Case-level estimates for both outcomes and settings. The observed individual series match net personal income. | The original household-income transformation and associated sample construction have not been established for all historical cases. Supplying the household files permits testing alternatives. |
| S7, OECD-equivalised household income | The four case-level gap matrices and the seeded interval recipe. | The raw wave-specific OECD scales for a fresh construction of equivalised household income. |
| S18, Monte Carlo | The separate reference estimate `data/estimates/additional/w_diffs_ind_inc_deflated_hi.csv` and all 500 fitted draw matrices under `data/draws/`. | The original treatment assignments or generator and seed mapping, and the exact fitting configuration for the reference series. The reference is extremely close to the four-band baseline but has different bytes. |
| S19, individual income by employment | The original six numerical series and gross individual survey income. | The original employment sample and donor-selection specification. The fresh fit omitted twelve published cases across six panels. For both self-employed groups the cases matched and the synthetic series differed. |
| S20, household income by employment | The six matrices `data/estimates/additional/w_diffs_hh_inc_deflated_{high,low}_{emp,semp,unemp}.csv` (every combination). | The historical household-income definition and cohort rule. For example, the high-intensity employed series has 377 cases and the gross-income alternative has 289. Substituting the latter changes the analysis. |

The observed-input check linked 1,436,028 nonmissing case/event-year cells in 97 numerical series to their survey interview and reproduced their weighted treated outcomes at the tested tolerance (relative 10⁻⁶, absolute 10⁻⁷). All 69,618 observed individual incomes in S5 and S6 matched net personal income. Gross household income matched only 8,789 of 19,879 comparable observations in S5, 10,774 of 48,408 in S6 and 6,116 of 66,703 in S20. These three household series need their original definitions before they can be independently certified. For this participant-level audit, original unweighted treated-column headers in the pre-cleanup backup supplied IDs where weighted files repeated a column name. The verified figure and table builders do not need those headers.

A fresh baseline point-estimate run fitted every available carer in the four bands for each outcome. The 8,494 individual-income, 8,495 household-income and 8,061 income-share cases and their event-year availability matched the published matrices (228,063 observed case-years in the plotted window). For individual and household income, the largest absolute differences in group/event mean gaps and matched-set placebo means were below £0.00000057 and £0.0000038 respectively. In Figure 4, two income-share case trajectories differed by more than 0.01 percentage point, with a maximum case-level difference of 5.0223 percentage points. The largest difference in the 60 plotted income-share means was 0.00131 percentage points. This run verified point estimates and matched-set placebos. Exact historical donor-bootstrap resamples remain unavailable.

Fresh sex-, ethnicity- and age-stratified fits recovered every published case and missing-value pattern. The largest absolute group/event mean difference was £0.00000080 by sex, £0.00229 by ethnicity and £0.00001082 by age. All group means rounded to the published penny. For S11, ten of the 240 seeded interval endpoints round to an adjacent penny, across panels c, e, g and h. At individual-case level, 693 ethnicity-specific synthetic trajectories differed by more than a penny, with a maximum difference of £2.772. All observed carer trajectories matched within £1.5 × 10⁻¹¹. The original numerical inputs keep the published endpoints reproducible.

Across S3, S4 and S8, the largest fresh-versus-published individual-income mean difference was below £0.000001 per month. For the household panels the corresponding maxima were £29.33 (S3), £15.62 (S4) and £57.39 (S8). The fresh net individual-income fits for S5 and S6 recovered the same participants and missing-value patterns. The largest event-year mean differences were £0.021 and £0.302, respectively. S19 was more sensitive. The largest absolute difference in a panel/event mean was £162.00 per month for high-intensity self-employed carers. None of these trial fits replaced a paper estimate.

The partial raw rebuild reproduced the Figure 2 PDF and the typeset contents of Tables 1, 2, S1, S3–S5 and S11–S16. All 90 counts in Table S2 also agreed. The maximum difference in any unrounded Table 2 confidence limit was £0.00370.

The historical materials do not establish filenames for the missing generator, RNG states or model configurations. The known missing survey filenames above are explicit. Full agreement of the remaining raw fits across all participants, specifications and event years has not been established.

## Matching and sensitivity analysis

Independent single-process Stata refits on the retained cleaned panel reproduced all 56 published rows behind Tables S6 and S7 byte-for-byte. The eight native event-study exports, models and pre-trend test results reconstruct Figure S23 and Tables S8–S10 exactly. A fresh native difference-in-differences refit on all eight cohorts/outcomes was outside this audit run.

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
| S19 and S20 | Additional individual and household income fits by pre-care employment and care intensity |
| S23 | Eight native Stata event-study exports, for two outcomes and four care-intensity bands |
| Tables 1 and S1 | Cleaned panel, individual survey files and the household data dictionary |
| Tables 2, S3–S5 and S11–S16 | Primary case-level effects and trajectories |
| Table S2 | Additional event-year availability by care setting |
| Tables S6–S10 | Stata matching estimates, difference-in-differences event estimates and pre-trend diagnostics |

The full build opened 782 of the 785 files after input verification. The three others are the CPIH series used for raw preprocessing, the UK Data Service release record and the Stata version record. An independent rebuild started with empty output directories and no figure or table files. All 27 figure PDFs, all 18 table CSVs, all 18 LaTeX table fragments and all 12 figure-data CSVs matched their expected SHA-256. The 26 external figure PDFs and the 18 table fragments were also checked directly against the manuscript. Figure 1 is inline TikZ. All 98 coded quantitative claims and diagnostics passed. These comparisons use the current manuscript as the reference. [Figure hashes](../src/figures/manuscript_figures.sha256) · [Table and export hashes](../src/replication/published_tables.sha256)

## Software used for exact rendering and native fits

The release build passed in a clean Python 3.12.7 environment installed from the pinned public wheels. It used pdfTeX 1.40.28 (TeX Live 2025) with TikZ and the Helvetica TeX packages. The Matplotlib wheel uses FreeType 2.6.1. For byte-for-byte Python PDF comparisons, the original Helvetica regular font has SHA-256 `5f865ddf37549ae44630b13a501f813086e2ae974adc86b97337cd9ee4b1e4ff` and the bold font has SHA-256 `05291f9de00325c3a3f1acdf9a35a8ce4b4fd7d32394482ebb1699ba7ac73ed5`. Font substitution can change PDF bytes and text placement. [Python environment](../requirements.txt)

The retained model exports record Stata 19.5, `psmatch2` 4.0.12, `csdid` 1.73, `drdid` 1.71 and `csdid_estat` 1.61. The comparison-table runner identifies the package revisions. The separate balance and sensitivity checks use `pstest` and `rbounds`. [Table refit code](../src/tables/comparison_tables.py) · [Diagnostic do-file](../src/replication/verify_matching_diagnostics.do)
