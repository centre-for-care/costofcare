clear all

* From outside the repository, pass the repository root as the first argument.
args project_root
if "`project_root'" == "" {
    local project_root "`c(pwd)'"
    if fileexists("stata_paths.do") local project_root "`c(pwd)'/.."
    if fileexists("../stata_paths.do") local project_root "`c(pwd)'/../.."
}
include "`project_root'/src/stata_paths.do"

use "`panel_file'", clear
* Derive the original low and intermediate predictors explicitly on either panel version.
include "`project_root'/src/stage_0_preprocess/classify_education.do"
format pidp %10.0f
duplicates tag pidp year, generate(duple)
xtset pidp year
*keep if reindex>=-5
*drop if reindex>5

 *****INDIVIDUAL INCOME
  *low_intensity *****************************************************************
 csdid ind_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_low_intensity_ok) method(drimp )
  estat event, wboot estore(event1)  window(-8 6)
 * Estimates the chi2 statistic of the null hypothesis that ALL pretreatment ATTGT's are statistically equal to zero.
estat pretrend
  * Estimates the chi2 statistic of the null hypothesis that ALL pretreatment ATTGT's within window are statistically equal to zero.
 *csdid_stats pretrend, window (#1 #2)
*medium low_intensity *****************************************************************
  csdid ind_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_medium_low_intensity_ok) method(drimp )
   estat event, wboot estore(event2) window(-8 6)
estat pretrend
*medium high_intensity *****************************************************************
  csdid ind_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_medium_high_intensity_ok) method(drimp )
   estat event, wboot estore(event3) window(-8 6)
estat pretrend
 *high intensity *****************************************************************
   csdid ind_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_high_intensity_ok) method(drimp )
    estat event, wboot estore(event4) window(-8 6)
estat pretrend


 ****HOUSEHOLD INCOME
   *low_intensity *****************************************************************
 csdid hh_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_low_intensity_ok) method(drimp )
  estat event, wboot estore(event5)  window(-8 6)
estat pretrend
*medium low_intensity *****************************************************************
  csdid hh_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_medium_low_intensity_ok) method(drimp )
   estat event, wboot estore(event6) window(-8 6)
estat pretrend
*medium high_intensity *****************************************************************
  csdid hh_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_medium_high_intensity_ok) method(drimp )
   estat event, wboot estore(event7) window(-8 6)
estat pretrend
 *high intensity *****************************************************************
   csdid hh_inc_deflated male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize [weight=weight_yearx], ivar(pidp) time(year) gvar(first_high_intensity_ok) method(drimp )
    estat event, wboot estore(event8) window(-8 6)
estat pretrend
