# Changes to estimates

- **Number of pre-treatment observations.** Figures S15 and S16 now require at least three and five usable observations, respectively, in event years −8 to −1. Allowing gaps increases the individual income samples from 5,795 to 6,678 for S15 and from 3,241 to 3,882 for S16. The household income samples increase from 5,805 to 6,678 and from 3,253 to 3,895. At 50+ hours per week, the estimated monthly labour income shortfall in year two changes from £193 to £170 in S15 and from £122 to £124 in S16. The corresponding household shortfalls change from £149 to £142 and from £58 to £65. The baseline fits and the care-duration analyses in S21 and S22 are unchanged.

## Earlier changes

- **Survey fits and tables.** Outside S19, all 1,432 populated synthetic-control and placebo effect estimates retained their sample sizes, whole-unit means and rounded percentile limits. Every income-share mean and percentile limit also matched to the nearest 0.1 percentage point. Every percentile interval retained its inclusion or exclusion of zero. The largest differences in a monetary mean and a percentile endpoint were £0.00229 and £0.00370, both in S11. The bodies and printed values of the 13 descriptive and synthetic-control tables match the previous release. Notes in Tables 2 and S11–S16 explain subgroup classification.
- **Matching and sensitivity analysis.** Stata estimates 56 care-band and event-year contrasts for Tables S6 and S7. The diagnostic do-file also fits the 14 pooled contrasts. All primary fits use a probit model with survey-year indicators, common support and a 0.01 score caliper, matching one nearest control per treated interview with replacement. The diagnostic fits sort by subject and interview year before matching. The original post-match balance specification omits survey-year indicators for 50+ hour individual-income comparisons and the Asian ethnicity indicator for 20–49 hour household-income comparisons. Both enter the propensity-score fits for all groups. Across all 56 published cells the return to Stata preserves the previously printed estimates, standard errors and all three sample counts. Among the 56 published comparisons, at least one covariate differed after matching in 25, and the joint balance test rejected in two. Of 37 signed-rank tests below .05 at Γ = 1, 12 crossed .05 at the upper Γ = 1.1 bound. The year-five household example has 1,416 pairs and p-values of .00265 and .10787. [Matching and group-time fits](../src/stage_2_comparisons/estimate_comparisons.do) · [Balance tests and Rosenbaum bounds](../src/stage_2_comparisons/matching_diagnostics.do)
- **Individual trajectories and subgroup classification.** In the plotted years, two low-intensity income-share trajectories differ from the historical fits by more than 0.01 percentage points (maximum 5.0223). Across the eight ethnicity panels, 693 individual- or household-income trajectories differ by more than a penny (maximum £2.77). Historical donor identities and weights would be needed to attribute the discrepancies to particular fits. They have no effect on the printed results above. Sex, ethnicity and age use interview-level values. One carer contributes to both sex groups, and carers can move between age bands as they age. The historical non-White category also includes unclassified interviews, including three low-intensity and one high-intensity carer with no recorded classification. The table notes describe these group definitions.
- **Figures 3 and 4.** The analysis computes within-carer variances from the raw survey fits. Across 180 baseline event-year estimates, the largest change in either endpoint of the grey band was £0.8233 per month for individual income, £0.6650 for household income and 0.00485 percentage points for income share. Every grey band retained its previous inclusion or exclusion of zero, and each continued to overlap the corresponding across-carer interval.
- **Figure S1.** Panels c and d now report the effective number of donors. This statistic measures how concentrated the fitted weights are and can be checked on another machine. At a pool size of 300 the means are 107.1 for individual and 57.4 for household income. The simulated fit and reuse results use the same ten seeded populations at all 19 pool sizes.
- **Figure S18.** The simulation uses seed 2021, 57,337 eligible never-carer respondents and the observed schedules of 512 high-intensity carers. Of 500 simulated trajectories, 244 stay inside the 95% pointwise envelope in every plotted year, and 425 stay inside the 99% envelope (previously 248 and 420). The observed mean gap is below the lower 95% limit in years 0 through +6 and below the lower 99% limit in years 0 through +3. Pointwise envelopes describe each event year separately. [Placebo simulation](../src/stage_4_simulations/simulate_income_placebos.py)

## Employment and donor selection in Figure S19

Figure S19 uses the coauthor’s unpenalised synthetic-control weights for gross individual labour income, an eight-year window either side of onset and the paper’s common limit of ten records including the carer. There are six employment-by-intensity groups. The full build computes within-carer variance for each group using 50 seeded resamples per carer, drawn with replacement from that carer’s selected donors. The displayed 95% intervals use 1,000 draws across the carers observed in each event year. S20 uses a separate outcome, OECD-equivalised net household income, and defines employment at the current interview. The coauthor’s separate gross household-income tasks answer a different question.

All 60 reported sample sizes are identical across the following versions, covering 5,555 carers. Relative to the coauthor’s unpenalised 15-record specification, 53 means change when rounded to whole pounds and six intervals change whether they include zero. The largest movement is £162 in the mean for high-intensity self-employed carers at year +4 and £240 in their lower interval limit at year +3. Relative to the earlier penalised ten-record version, 21 whole-pound means change, the largest movement in a mean is £18 and just one interval changes whether it includes zero. An independent comparison with the earlier group-level numerical results gives 51 changed whole-pound means and the same six changes in zero inclusion as the 15-record refit.

| Employment before onset and weekly care hours | Event year | Earlier penalised 10, 95% CI in £ | Unpenalised 15, 95% CI in £ | Current unpenalised 10, 95% CI in £ |
| --- | ---: | ---: | ---: | ---: |
| Not employed, under 20 | −3 | −0.39 to +12.60 | +0.70 to +13.80 | −0.41 to +12.51 |
| Self-employed, 20+ | 0 | −521.63 to −3.22 | −576.53 to −49.98 | −515.11 to +8.28 |
| Self-employed, 20+ | +3 | −689.58 to +25.55 | −929.46 to −89.87 | −689.58 to +25.55 |
| Self-employed, under 20 | −2 | +15.86 to +185.80 | −13.05 to +176.88 | +21.57 to +193.34 |
| Self-employed, under 20 | +6 | −427.82 to −19.05 | −401.63 to +3.91 | −427.82 to −19.05 |
| Employed, 20+ | +6 | −534.07 to −3.98 | −527.59 to +26.79 | −534.07 to −3.98 |

For previously employed carers, the current estimates at year +6 are −£259 per month for 20+ hours and −£512 for under 20 hours. The intervals for both groups lie below zero. For high-intensity self-employed carers at year +3, eight interviews contribute. The estimated £336 loss has a 95% interval from a £690 loss to a £26 gain. An independent check ran the coauthor’s helper at the common ten-record limit on all 17 carers in that stratum. Across their 163 observed interview years, the largest difference from the analysis fitter was below £0.000000000001.

## Difference-in-differences and Figure S23

Stata’s `csdid, method(drimp)` compares each onset cohort with never-treated controls using interview weights. The do-file exports `estat event, window(-8 6)` estimates and their analytic standard errors for Figure S23 and Tables S8–S9. For Table S10 it exports `estat pretrend` and checks that the covariance rank equals the reported degrees of freedom. Sparse cohort–year contrasts contribute when Stata estimates them. The preceding Python implementation also admitted limiting inverse-tilt solutions for some sparse contrasts. [Stata comparison estimator](../src/stage_2_comparisons/estimate_comparisons.do)

| Outcome and weekly care hours | Event year | Previous Python ATT (SE), £ | Current Stata ATT (SE), £ |
| --- | ---: | ---: | ---: |
| Individual, 50+ | −8 | −24.38 (92.91) | +31.64 (120.99) |
| Household, 50+ | −7 | +34.45 (258.43) | −41.24 (312.71) |
| Household, 20–49 | −3 | +39.07 (95.12) | +35.84 (102.46) |


The three contrasts above account for all changes to the 120 event-year estimates and their z-statistics at two decimal places. The pointwise 95% intervals include zero in both versions for all three. Every significance category and all 56 estimates from onset through year +6 agree at the displayed precision.

| Outcome and weekly care hours | Previous person-wave N | Stata person-wave N | Previous pre-care RMS, £ | Stata pre-care RMS, £ |
| --- | ---: | ---: | ---: | ---: |
| Individual, 20–49 | 118,365 | 118,334 | 82.6 | 82.6 |
| Individual, 50+ | 117,287 | 117,278 | 82.3 | 82.6 |
| Household, 20–49 | 118,545 | 118,524 | 137.8 | 137.7 |
| Household, 50+ | 117,444 | 117,435 | 149.4 | 149.6 |

The pre-care root mean square (RMS) summarises the eight event-year means from −8 through −1. In Table S10, the 50+ individual pre-trend test moved from χ²(65) = 152.69 to χ²(63) = 138.66, the 50+ household test from χ²(65) = 375.20 to χ²(63) = 341.82, and the 20–49 household test from χ²(65) = 140.83 to χ²(64) = 140.43. All eight printed p-values agree. Three of four individual-income tests and all four household-income tests reject the joint null at 5%. For individual income at 5–19 hours the p-value is .185.
