clear all

* From outside the repository, pass the repository root as the first argument.
args project_root
if "`project_root'" == "" {
    local project_root "`c(pwd)'"
    if fileexists("stata_paths.do") local project_root "`c(pwd)'/.."
    if fileexists("../stata_paths.do") local project_root "`c(pwd)'/../.."
}
include "`project_root'/src/stata_paths.do"

use "`data_dir'/generated_new.dta", clear
* Derive the original low and intermediate predictors explicitly on either panel version.
include "`project_root'/src/preprocessing/classify_education.do"

keep pidp year ind_inc_deflated male dvage married asian black mixed  white other lower_education intermediate_education advanced_education employed_d hhsize weight_yearx low_int1 medium_low_int1 medium_high_int1 high_int1 first_low_intensity_ok first_medium_low_intensity_ok first_medium_high_intensity_ok first_high_intensity_ok hh_inc_deflated year_reindex year_treat_reindex reindex year_treated year_treat_reindex initial_year years_treated year_reindex treated ever_treated year_treated year_treat_reindex

sort pidp year

*variable prep for sdid
 gen treated_sdid=1 if year>=year_treated
 replace treated_sdid=0 if year<year_treated
replace treated_sdid=0 if ever_treated==0
*low intensity
gen sdid_low = treated_sdid
replace sdid_low=. if medium_low_int1==1| medium_high_int1==1| high_int1==1
replace sdid_low=. if low_int1==. & ever_treated==1
*medium low intensity
gen sdid_mediumlow= treated_sdid
 replace sdid_mediumlow=. if low_int1==1| medium_high_int1==1| high_int1==1
replace sdid_mediumlow=. if medium_low_int1==. & ever_treated==1
* medium high intensity
 gen sdid_mediumhigh= treated_sdid
 replace sdid_mediumhigh=. if low_int1==1| medium_low_int1==1| high_int1==1
replace sdid_mediumhigh=. if medium_high_int1==. & ever_treated==1
 *  high intensity
 gen sdid_high= treated_sdid
 replace sdid_high=. if low_int1==1| medium_low_int1==1| medium_high_int1==1
replace sdid_high=. if high_int1==. & ever_treated==1

*reindex: generate a reindex taking value zero= year treated for treated units and equal to the middle wave for non treated
egen year_count = count(year), by(pidp)
 gen middle_year = .
replace middle_year= initial_year + (year_count/2)
gen middle_year2 = floor(middle_year)
drop middle_year
rename middle_year2 middle_year

gen reindex_year=.
replace reindex_year=year- middle_year

gen final_reindex=.
replace final_reindex= reindex_year if ever_treated==0
replace final_reindex= reindex if ever_treated==1
drop if final_reindex<-5 | final_reindex>=6

*drop all missing values for the covariates
drop if male==. | dvage==. | married==.| asian==.| black==.| mixed==.|  white==.|  lower_education==.| intermediate_education==.| employed_d==.| hhsize==.

 *****INDIVIDUAL INCOME
*low_intensity ****************************************************************
preserve
drop if ind_inc_deflated==.
drop if sdid_low==.
egen totalyear = count(year), by(pidp)
keep if totalyear== 11
xtset pidp final_reindex
sdid ind_inc_deflated pidp final_reindex sdid_low, vce(bootstrap) seed(1213) covariates(male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize)  graph g1on g2_opt(ylabel(0(25)150) ytitle("Individual Income") scheme(sj)) g1_opt(xtitle("") scheme(sj)) graph_export("`figures_dir'/sdid_li", .eps)
graph save "`figures_dir'/ii_li.gph", replace
restore
*medium low_intensity *****************************************************************
preserve
drop if ind_inc_deflated==.
drop if sdid_mediumlow==.
egen totalyear = count(year), by(pidp)
keep if totalyear== 11
xtset pidp final_reindex
sdid ind_inc_deflated pidp final_reindex sdid_mediumlow, vce(bootstrap) seed(1213) covariates(male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize)  graph g1on g2_opt(ylabel(0(25)150) ytitle("Individual Income") scheme(sj)) g1_opt(xtitle("") scheme(sj)) graph_export("`figures_dir'/sdid_mli", .eps)
graph save "`figures_dir'/ii_mli.gph", replace
restore
*medium high_intensity *****************************************************************
preserve
drop if ind_inc_deflated==.
drop if sdid_mediumhigh==.
egen totalyear = count(year), by(pidp)
keep if totalyear== 11
xtset pidp final_reindex
sdid ind_inc_deflated pidp final_reindex sdid_mediumhigh, vce(bootstrap) seed(1213) covariates(male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize)  graph g1on g2_opt(ylabel(0(25)150) ytitle("Individual Income") scheme(sj)) g1_opt(xtitle("") scheme(sj)) graph_export("`figures_dir'/sdid_mhi", .eps)
graph save "`figures_dir'/ii_mhi.gph", replace
restore
*high intensity *****************************************************************
 preserve
drop if ind_inc_deflated==.
drop if sdid_high==.
egen totalyear = count(year), by(pidp)
keep if totalyear== 11
xtset pidp final_reindex
sdid ind_inc_deflated pidp final_reindex sdid_high, vce(bootstrap) seed(1213) covariates(male dvage married asian black mixed  white  lower_education intermediate_education employed_d hhsize)  graph g1on g2_opt(ylabel(0(25)150) ytitle("Individual Income") scheme(sj)) g1_opt(xtitle("") scheme(sj)) graph_export("`figures_dir'/sdid_hi", .eps)
graph save "`figures_dir'/ii_hi.gph", replace
restore

graph use "`figures_dir'/ii_hi.gph", name(graph1)
graph use "`figures_dir'/ii_mhi.gph", name(graph2)
graph use "`figures_dir'/ii_mli.gph", name(graph3)
graph use "`figures_dir'/ii_li.gph", name(graph4)

 grc1leg  graph1 graph2 graph3 graph4, xcommon scale(0.8) legendfrom(graph1) graphregion(fcolor(white))
graph export "`figures_dir'/sdid_individual_income.pdf", replace
