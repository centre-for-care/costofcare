* Check post-match covariate balance and sensitivity to hidden bias.
* Arguments: project root, existing output directory, optional ado directory and optional education do-file.
version 19
clear all
set more off
if c(MP) set processors 1
set seed 2021
set sortseed 2021
args root destination ado_dir classifier
if "`classifier'" == "" local classifier "`root'/src/stage_0_preprocess/classify_education.do"
if "`ado_dir'" == "" local ado_dir "`root'/src/stage_2_comparisons/ado"
adopath ++ "`ado_dir'"
foreach command in psmatch2 pstest rbounds {
    which `command'
}
use pidp year control treated_ok first_treat first_*_intensity_ok ind_inc_deflated hh_inc_deflated male dvage married asian black mixed white edu_6 employed_d hhsize using "`root'/data/cleaned/generated_new.dta", clear
include "`classifier'"
* Match the ordering of the primary PSM fits when eligible controls share a score.
sort pidp year
local covariates male dvage married asian black mixed white lower_education intermediate_education employed_d hhsize
local cohorts first_treat first_low_intensity_ok first_medium_low_intensity_ok first_medium_high_intensity_ok first_high_intensity_ok
tempfile fits
tempname handle
postfile `handle' str3 outcome byte(group event_year) double(estimate standard_error) long matched_pairs double(p_balance_joint p_balance_min p_gamma1 p_gamma11_min p_gamma11_max) int balance_tests_below_05 using "`fits'"
foreach outcome in ind hh {
    local income `outcome'_inc_deflated
    forvalues g=0/4 {
        local index = `g'+1
        local cohort : word `index' of `cohorts'
        forvalues t=0/6 {
            gen byte status = 1 if treated_ok == 1 & year - `cohort' == `t'
            replace status = 0 if control == 1 & treated_ok == 0
            assert status == treated_ok if !missing(status)
            quietly psmatch2 status `covariates' i.year, outcome(`income') common neighbor(1) ate caliper(.01)
            local estimate = r(att)
            local se = r(seatt)
            * Use the post-match covariates specified in the original diagnostic do-file.
            local checked `covariates'
            if "`outcome'" == "hh" & `g' == 3 {
                local excluded asian
                local checked : list checked - excluded
            }
            local year_controls i.year
            if "`outcome'" == "ind" & `g' == 4 local year_controls
            quietly pstest `checked' `year_controls'
            local joint = r(chiprob)
            * Reproduce pstest's individual post-match covariate t tests. The count
            * below concerns background variables; the joint test also includes the
            * year indicators wherever the original diagnostic specified them.
            gen double audit_weight = cond(_treated == 1, _support, _weight)
            local below = 0
            local min_p = 1
            foreach v of local checked {
                quietly regress `v' _treated [iw=audit_weight] if _support == 1
                local p = 2*ttail(e(df_r),abs(_b[_treated]/_se[_treated]))
                if `p' < .05 local below = `below'+1
                local min_p = min(`min_p',`p')
            }
            gen double delta = `income' - _`income' if _treated == 1 & _support == 1
            quietly rbounds delta, gamma(1.1) sigonly
            matrix sensitivity = r(outmat)
            local pairs = r(N)
            post `handle' ("`outcome'") (`g') (`t') (`estimate') (`se') (`pairs') (`joint') (`min_p') (sensitivity[1,2]) (min(sensitivity[2,2],sensitivity[2,3])) (max(sensitivity[2,2],sensitivity[2,3])) (`below')
            drop status audit_weight delta
        }
    }
}
postclose `handle'
use "`fits'", clear
isid outcome group event_year
assert _N == 70
assert inlist(outcome,"ind","hh") & inrange(group,0,4) & inrange(event_year,0,6)
assert !missing(estimate,standard_error,matched_pairs) & standard_error > 0 & matched_pairs > 0
assert inrange(p_balance_joint,0,1) & inrange(p_balance_min,0,1) & inrange(balance_tests_below_05,0,11)
assert inrange(p_gamma1,0,1) & inrange(p_gamma11_min,0,p_gamma1) & inrange(p_gamma11_max,p_gamma1,1)
format estimate standard_error p_balance_joint p_balance_min p_gamma* %21.15g
export delimited using "`destination'/matching_diagnostics.csv", datafmt replace
