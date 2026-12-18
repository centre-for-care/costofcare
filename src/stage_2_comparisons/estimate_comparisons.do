* Numerical inputs for S6-S7 (psmatch2) and S8-S10 (csdid).
* Pass the project root, output directory, method ("psm" or "did"), income
* ("ind" or "hh"), and optionally the directory containing the user-written ado files.
version 19
clear all
set more off
if c(MP) set processors 1
set seed 2021
set sortseed 2021
args project_root output_dir method income ado_dir group_only classifier
if "`classifier'" == "" local classifier "`project_root'/src/stage_0_preprocess/classify_education.do"
if !inlist("`method'", "psm", "did") | !inlist("`income'", "ind", "hh") exit 198
if "`ado_dir'" == "" local ado_dir "`project_root'/src/stage_2_comparisons/ado"
adopath ++ "`ado_dir'"
if "`method'" == "did" & "`income'" == "ind" & "`group_only'" == "4" {
    tempname versions
    file open `versions' using "`output_dir'/stata_versions.txt", write text replace
    file write `versions' "Stata `c(stata_version)' (`c(born_date)')" _n
    foreach command in psmatch2 csdid drdid csdid_estat {
        quietly findfile `command'.ado
        tempname source
        file open `source' using "`r(fn)'", read text
        file read `source' line
        while r(eof)==0 & substr(strtrim(`"`line'"'), 1, 2)!="*!" {
            file read `source' line
        }
        file write `versions' "`command': " `"`line'"' _n
        file close `source'
    }
    file close `versions'
}
local yvar "`income'_inc_deflated"
use pidp year control treated_ok first_*_intensity_ok `yvar' male dvage married asian black mixed white edu_6 employed_d hhsize weight_yearx using "`project_root'/data/cleaned/generated_new.dta", clear
* Use low and intermediate qualifications, with advanced qualifications as the reference.
include "`classifier'"
local covars male dvage married asian black mixed white lower_education intermediate_education employed_d hhsize
sort pidp year
if "`method'" == "did" xtset pidp year
local cohorts first_low_intensity_ok first_medium_low_intensity_ok first_medium_high_intensity_ok first_high_intensity_ok
* Check the covariance rank before reporting csdid's Wald test. Entries follow the
* same group-major, then period-major ordering as in csdid_estat's pretrend test.
mata:
real scalar pretrend_covariance_rank() {
    real rowvector groups, periods, b, idx, pre
    groups = strtoreal(tokens(st_global("e(glev)")))
    periods = strtoreal(tokens(st_global("e(tlev)")))
    pre = J(1, 0, .)
    real scalar i
    for (i=1; i<=cols(groups); i++) pre = (pre, periods :< groups[i])
    b = st_matrix("e(b_attgt)")
    idx = selectindex(pre :& (b[1, 1..cols(pre)] :!= 0))
    return(rank(st_matrix("e(V_attgt)")[idx, idx]))
}
end
tempname handle
tempfile results
if "`method'" == "psm" {
    postfile `handle' int(group event_year) double(estimate standard_error) long(N N_support N_treated) using "`results'"
}
else {
    postfile `handle' int(group df) double(chi2 p_value) long(N) using "`results'"
}
local first = cond("`group_only'" == "", 1, real("`group_only'"))
local last = cond("`group_only'" == "", 4, real("`group_only'"))
forvalues g=`first'/`last' {
    local cohort : word `g' of `cohorts'
    if "`method'" == "psm" {
        forvalues t=0/6 {
            generate byte status = 1 if treated_ok == 1 & year - `cohort' == `t'
            replace status = 0 if control == 1 & treated_ok == 0
            assert status == treated_ok if !missing(status)
            quietly psmatch2 status `covars' i.year, outcome(`yvar') common neighbor(1) ate caliper(0.01)
            local att = r(att)
            local se = r(seatt)
            local nprobit = e(N)
            quietly count if _support == 1
            local nsupport = r(N)
            quietly count if _support == 1 & _treated == 1
            local ntreated = r(N)
            post `handle' (`g') (`t') (`att') (`se') (`nprobit') (`nsupport') (`ntreated')
            display "PSM `income' band `g' year `t': " `att' "  SE " `se' "  probit N " `nprobit' "  on-support N " `nsupport'
            drop status
        }
    }
    else {
        csdid `yvar' `covars' [iw=weight_yearx], ivar(pidp) time(year) gvar(`cohort') method(drimp)
        local n = e(N)
        estat pretrend
        local df = r(df)
        local chi = r(chi2)
        local p = r(pchi2)
        mata: st_local("rank", strofreal(pretrend_covariance_rank()))
        display "Pre-treatment covariance rank: `rank'; reported degrees of freedom: `df'"
        if `rank' != `df' {
            display as error "Review this rank-deficient pre-treatment test before reporting it."
            exit 459
        }
        post `handle' (`g') (`df') (`chi') (`p') (`n')
        quietly estat event, window(-8 6)
        matrix event = r(table)
        local labels : colnames event
        tempname eventfile
        file open `eventfile' using "`output_dir'/did_`income'_g`g'_events.csv", write text replace
        file write `eventfile' "event,estimate,standard_error" _n
        local col = 0
        foreach label of local labels {
            local ++col
            file write `eventfile' "`label'," %21.15g (event[1,`col']) "," %21.15g (event[2,`col']) _n
        }
        file close `eventfile'
        display "DID `income' band `g': N " `n'
    }
}
postclose `handle'
use "`results'", clear
if "`method'" == "psm" format estimate standard_error %21.15g
else format chi2 p_value %21.15g
local tag = cond("`group_only'" == "", "", "_g`group_only'")
export delimited using "`output_dir'/`method'_`income'`tag'.csv", replace datafmt
