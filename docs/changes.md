# Changes to estimates

- **Never-carer controls in Tables S6 and S7.** Matching now excludes all interviews with people who ever report classifiable care hours from the control pool. A carer who stops caring remains in the original onset group at follow-up. This removes 124,163 potential control interviews from 22,323 carers before exclusions for missing data and common support. Pooled diagnostics also require treated respondents to have reported care. All 56 estimates changed. All are negative, with 25 of 28 individual and 20 of 28 household estimates significant at 5% (previously 13 each). After matching, 35 comparisons show at least one background covariate difference at 5%. The joint test rejects balance in 13. Of 54 signed-rank tests below .05 at Γ = 1, 39 remain below .05 at the upper Γ = 1.1 bound. The ISC and difference-in-differences results are unchanged.

- **Grey confidence bands in Figures 3 and 4.** Both variance components now use interview-weighted gaps. The within-carer component previously used unweighted gaps. Two grey 95% intervals now include zero for carers providing 20–49 hours per week at onset. In Figure 3b at year +6 the interval changed from [−£300.67, −£5.43] to [−£306.53, +£0.44]. In Figure 4b at year +4 it changed from [−5.81, −0.05] to [−5.88, +0.02] percentage points. All 180 pairs of intervals overlap. In five cases the grey band includes zero and the coloured interval excludes it, up from three. Every point estimate and coloured interval is unchanged.

- **Pre-care window in Figures S3–S6.** These models now use the baseline window of observed years −8 to −1 for both donor selection and weight estimation. Earlier fits included observations as far back as −11. The same carers contribute in every plotted year, and Table S2 is unchanged. Of 240 estimates, 150 changed when rounded to the nearest pound. Nine pointwise 95% intervals changed whether they include zero, all before care onset. From onset through year six the largest change in a monthly gap was £16.35.

- **Age groups.** In Figures S13 and S14, panels a and g now end at year +5. For each outcome, the only high-intensity under-25 interview at +6 had zero survey weight. Tables S15 and S16 retain the reference incomes (£247 and £1,843) and report average monthly losses over years +1 to +5 of £537 (218%) for individual income and £421 (23%) for household income. A dagger marks these four cells. Age remains measured at each interview. Rerun the age fits before regenerating these figures and tables from an older build.

- **Care setting.** Figures S5 and S6 now use gross labour income and gross unequivalised household income. Table S1 describes these measures. In Table S2, 59 of the 60 care-setting counts change from the previous net-income fits. The pooled counts are unchanged.

- **Number of pre-treatment observations.** Figures S15 and S16 now require at least three and five usable observations, respectively, in event years −8 to −1. Allowing gaps increases the individual income samples from 5,795 to 6,678 for S15 and from 3,241 to 3,882 for S16. The household income samples increase from 5,805 to 6,678 and from 3,253 to 3,895. At 50+ hours per week, the estimated monthly labour income shortfall in year two changes from £193 to £170 in S15 and from £122 to £124 in S16. The corresponding household shortfalls change from £149 to £142 and from £58 to £65. The baseline fits and the care-duration analyses in S21 and S22 are unchanged.

## Earlier changes

- **Survey fits and tables.** Outside S19, all 1,432 populated synthetic-control and placebo effect estimates retained their sample sizes, whole-unit means and rounded percentile limits. Every income-share mean and percentile limit also matched to the nearest 0.1 percentage point. Every percentile interval retained its inclusion or exclusion of zero. The largest differences in a monetary mean and a percentile endpoint were £0.00229 and £0.00370, both in S11. The bodies and printed values of the 13 descriptive and synthetic-control tables match the previous release. Notes in Tables 2 and S11–S16 explain subgroup classification.
- **Matching and sensitivity analysis.** Stata estimates 56 care-band and event-year contrasts for Tables S6 and S7. The diagnostic do-file also fits the 14 pooled contrasts. All primary fits use a probit model with survey-year indicators, common support and a 0.01 score caliper, matching one nearest control per treated interview with replacement. The diagnostic fits sort by subject and interview year before matching. The original post-match balance specification omits survey-year indicators for 50+ hour individual-income comparisons and the Asian ethnicity indicator for 20–49 hour household-income comparisons. Both enter the propensity-score fits for all groups. Across all 56 published cells the return to Stata preserves the previously printed estimates, standard errors and all three sample counts. Among the 56 published comparisons, at least one covariate differed after matching in 25, and the joint balance test rejected in two. Of 37 signed-rank tests below .05 at Γ = 1, 12 crossed .05 at the upper Γ = 1.1 bound. The year-five household example has 1,416 pairs and p-values of .00265 and .10787. [Matching and group-time fits](../src/stage_2_comparisons/estimate_comparisons.do) · [Balance tests and Rosenbaum bounds](../src/stage_2_comparisons/matching_diagnostics.do)
- **Individual trajectories and subgroup classification.** In the plotted years, two low-intensity income-share trajectories differ from the historical fits by more than 0.01 percentage points (maximum 5.0223). Across the eight ethnicity panels, 693 individual- or household-income trajectories differ by more than a penny (maximum £2.77). Historical donor identities and weights would be needed to attribute the discrepancies to particular fits. They have no effect on the printed results above. Sex, ethnicity and age use interview-level values. One carer contributes to both sex groups, and carers can move between age bands as they age. The historical non-White category also includes unclassified interviews, including three low-intensity and one high-intensity carer with no recorded classification. The table notes describe these group definitions.
- **Figures 3 and 4.** The analysis computes within-carer variances from the raw survey fits. Across 180 baseline event-year estimates, the largest change in either endpoint of the grey band was £0.8233 per month for individual income, £0.6650 for household income and 0.00485 percentage points for income share. Every grey band retained its previous inclusion or exclusion of zero, and each continued to overlap the corresponding across-carer interval.
- **Figure S1.** Panels c and d now report the effective number of donors. This statistic measures how concentrated the fitted weights are and can be checked on another machine. At a pool size of 300 the means are 107.1 for individual and 57.4 for household income. The simulated fit and reuse results use the same ten seeded populations at all 19 pool sizes.
- **Figure S18.** The simulation uses seed 2021, 57,337 eligible never-carer respondents and the observed schedules of 512 high-intensity carers. Of 500 simulated trajectories, 244 stay inside the 95% pointwise envelope in every plotted year, and 425 stay inside the 99% envelope (previously 248 and 420). The observed mean gap is below the lower 95% limit in years 0 through +6 and below the lower 99% limit in years 0 through +3. Pointwise envelopes describe each event year separately. [Placebo simulation](../src/stage_4_simulations/simulate_income_placebos.py)

## Employment status in Figures S19 and S20

Each carer and their donors now qualify for the same employment group using the carer's three latest pre-care interview years. Previously, the code pooled interview years across carers, so a donor's later job change could affect eligibility. All 120 event-year sample sizes are unchanged. At whole-pound precision 57 of 60 estimates changed in S19 and all 60 changed in S20. Sixteen pointwise 95% intervals in S19 and nine in S20 changed whether they include zero.

At year six, previously non-employed carers providing at least 20 hours per week had an estimated monthly labour income gap of −£220 (previously +£67). For those providing fewer than 20 hours, it was −£63 (previously +£137). Both intervals exclude zero. For previously employed carers providing at least 20 hours, the year-six intervals now include zero for both labour and household income. The baseline fits and tables are unchanged by this correction.

Both figures use up to nine donors per fit. The search includes the carer as the tenth record (`k_n=10`). Both classify carers using the three latest observed pre-care interviews. S19 fits gross labour income. S20 fits gross unequivalised household income. Both omit the binary employment indicator and long-term illness from matching. [Model details](../src/stage_3_synthetic_controls/)

Removing long-term illness from S20 increased the sample from 5,488 to 5,538 carers. Of the 60 monthly gap estimates, 50 changed and 45 changed when rounded to the nearest pound. The largest change was £19.38 in panel d at year +6. All 60 pointwise 95% intervals retained their previous inclusion or exclusion of zero. S19 and the tables were unchanged.

The earlier switch from OECD-equivalised net household income to gross household income increased the S20 sample from 5,384 to 5,488 carers. Nine of the 60 pointwise intervals changed whether they included zero.

An earlier version classified each interview separately, so 208 of 7,599 carers contributed to two groups. The comparisons below describe that earlier version of S20.

### Earlier changes to the baseline fitting window and weighting rule

Both models now rank donors and fit weights using observed years −8 to −1. S19 previously used the full pre-care history and unpenalised weights. S20 already used the baseline window and weighting rule. The employment groups, outcomes, care hours, covariates and bootstrap seed are unchanged.

The baseline rule assigns equal weights when any predictor mean has zero variance across the carer and selected donors. This applies to 5,552 of 5,555 fits in S19 and 7,803 of 7,807 fits in S20. The remaining three and four fits, respectively, use the donor-distance penalty λ = 0.01. S20 includes 7,599 distinct carers, of whom 208 contribute to two groups.

Relative to the [nine-donor fit before aligning the window and weights](https://github.com/centre-for-care/costofcare/tree/ff6be3c6d085c0fb22025039ae3f4492b9694c85), 20 of the 60 S19 means change when rounded to the nearest pound. The largest change is £18. One more 95% interval includes zero. At onset in panel c (previously self-employed, 20+ hours), the monthly gap changes from −£231 (−£522 to −£3) to −£221 (−£515 to +£8), based on 17 carers.

Relative to the [original 14-donor S19 fit](https://github.com/centre-for-care/costofcare/tree/a5c5647a7987f5193b342341b023c3bd3cf78d5e), 51 of 60 S19 means change at whole-pound precision and six intervals change whether they include zero. The five other intervals are identified below. All sample sizes, all 18 tables and all 60 S20 estimates and intervals are unchanged.

### Earlier comparison changing only the donor limit

Reducing the S19 limit from 14 donors to nine preserves all 5,555 carers and all 60 event-year sample counts. The means change in 52 of 60 cases when rounded to pounds. The largest change is £162 for previously self-employed carers providing at least 20 hours per week in year +4. For previously employed carers in year +6, the monthly gap changes from −£243 to −£259 for 20+ hours and from −£507 to −£512 for under 20 hours. Both new intervals exclude zero.

Five S19 pointwise 95% intervals change whether they include zero. The sample definitions, fitting windows, weight specifications and bootstrap seed remain fixed.

| Panel and weekly hours at onset | Event year | 14 donors (£) | Nine donors (£) |
| --- | ---: | ---: | ---: |
| b. Not employed, under 20 | −3 | +0.65 to +13.79 | −0.39 to +12.60 |
| c. Self-employed, 20+ | +3 | −929.46 to −89.87 | −689.58 to +25.55 |
| d. Self-employed, under 20 | −2 | −13.41 to +178.68 | +15.86 to +185.80 |
| d. Self-employed, under 20 | +6 | −401.63 to +3.91 | −427.82 to −19.05 |
| e. Employed, 20+ | +6 | −527.59 to +26.79 | −534.07 to −3.98 |

S20 already used nine donors. Re-estimating it gives identical fitted incomes, gaps, bootstrap intervals and PDF. No table uses the S19 employment estimates.

### Earlier comparison with 20 November

The following two comparisons refer to the [earlier fit with up to 14 donors in S19](https://github.com/centre-for-care/costofcare/tree/a5c5647a7987f5193b342341b023c3bd3cf78d5e).

All 120 event-year sample sizes and all means rounded to the nearest pound match the November results. The largest absolute difference in a monthly mean is less than £0.007. Two means differ by a penny after rounding, S19e at year −3 and S19f at onset.

The original bootstrap draws are unavailable. Each panel now uses seed 2021 and 1,000 bootstrap samples of carers per year. Two pointwise 95% intervals change whether they include zero. Applying the same seed to the November income gaps produces both changes, so these borderline results are sensitive to the bootstrap draws.

| Panel | Weekly hours at onset | Event year | Monthly gap | New 95% interval | Included zero in November |
| --- | --- | ---: | ---: | ---: | --- |
| S19d, previously self-employed | Under 20 | +6 | −£215.20 | −£401.63 to +£3.91 | No |
| S20a, not employed at interview | 20+ | +1 | +£36.30 | +£0.15 to +£71.67 | Yes |

### Earlier comparison between the December builds

The previous S19 fit used a ten-record search and limited the fitting window to eight years on each side of onset. The revised fit retains all 5,555 carers. Of the 60 monthly means, 51 change when rounded to the nearest pound. The largest change is £162 for previously self-employed carers providing at least 20 hours per week in year +4. Six pointwise intervals change whether they include zero.

| Employment before onset and weekly care hours | Event year | Previous S19 interval (£) | Revised S19 interval (£) |
| --- | ---: | ---: | ---: |
| Not employed, under 20 | −3 | −0.41 to +12.51 | +0.65 to +13.79 |
| Self-employed, 20+ | 0 | −515.11 to +8.28 | −559.36 to −44.82 |
| Self-employed, 20+ | +3 | −689.58 to +25.55 | −929.46 to −89.87 |
| Self-employed, under 20 | −2 | +21.57 to +193.34 | −13.41 to +178.68 |
| Self-employed, under 20 | +6 | −427.82 to −19.05 | −401.63 to +3.91 |
| Employed, 20+ | +6 | −534.07 to −3.98 | −527.59 to +26.79 |

For previously employed carers, the estimated monthly labour-income gap in year +6 changes from −£259 to −£243 for 20+ hours and from −£512 to −£507 for under 20 hours. Only the interval for the latter group excludes zero.

For S20, removing the binary employment predictor changes the monthly means by less than £0.06. All 60 means agree to the nearest pound and each interval retains its previous inclusion or exclusion of zero.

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
