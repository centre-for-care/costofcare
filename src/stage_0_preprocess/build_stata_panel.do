clear all

* From outside the repository, pass the repository root as the first argument.
args project_root cases_dir
if "`project_root'" == "" {
    local project_root "`c(pwd)'"
    if fileexists("stata_paths.do") local project_root "`c(pwd)'/.."
    if fileexists("../stata_paths.do") local project_root "`c(pwd)'/../.."
}
include "`project_root'/src/stata_paths.do"

if "`cases_dir'" == "" local cases_dir "`project_root'/data"
capture mkdir "`data_dir'"

* Python writes CSV; older coauthor extracts are Excel workbooks with named sheets.
tempname import_cases
program define `import_cases'
    args stem cases_dir
    if fileexists("`cases_dir'/`stem'.csv") {
        import delimited using "`cases_dir'/`stem'.csv", varnames(1) case(preserve) asdouble clear
        capture confirm variable v1, exact
        if !_rc drop v1
    }
    else {
        import excel using "`cases_dir'/`stem'.xlsx", sheet("`stem'") firstrow clear
        capture confirm variable A, exact
        if !_rc drop A
    }

    * Fresh Python extracts distinguish OECD-equivalised and gross household income.
    * Keep the historical Stata name for the gross outcome used in tables and Figure 2.
    capture confirm variable hh_inc_deflated_raw, exact
    if !_rc {
        rename hh_inc_deflated hh_inc_equiv_deflated
        clonevar hh_inc_deflated = hh_inc_deflated_raw
    }

    * pandas may write boolean indicators as True/False rather than 1/0.
    foreach v in treated ever_treated control asian black mixed white other low middle high {
        capture confirm string variable `v'
        if !_rc {
            assert inlist(lower(trim(`v')), "true", "false", "0", "1", "")
            replace `v' = "1" if lower(trim(`v')) == "true"
            replace `v' = "0" if lower(trim(`v')) == "false"
            destring `v', replace
        }
    }
end

`import_cases' control_cases "`cases_dir'"
save "`data_dir'/control_tr.dta", replace

*CLEANING CONTROL
*variable have to be recoded as missing in stata are different from those in python
*occupation
encode jbnssec8_dv, gen (job8)
replace job8=. if job8==9 | job8==10
tab job8, gen (s)
rename s1 higher_professional
rename s2 intermediate_occ
rename s3 large_employers
rename s4 lower_management
rename s5 lower_supervisory
rename s6 routine
rename s7 semi_routine
rename s8 small_employers

*education
tab edu_6, gen(x)
rename x1 level_1
rename x2 level_2
rename x3 level_3
rename x4 level_4
rename x5 level_5
rename x6 level_6
include "`project_root'/src/stage_0_preprocess/classify_education.do"

*sex
rename sex_recoded male
label define male 0"female"1"male"
label values male male

*married
label define married 0 "single" 1 "married"
label values  mastat_recoded married
rename mastat_recoded married

*ethnicity
gen other_mixed=other
replace other_mixed=1 if mixed==1

*employed
encode employed, gen(employed1)
replace employed1=. if employed1==2
gen employed2=0 if employed1==3
replace employed2=1 if employed1==1
label define employed 0 "unemployed" 1 "employed"
label values employed2 employed
drop employed1
rename employed2 employed1
tab employed1, gen(x)
rename x1 unemployed_d
rename x2 employed_d

foreach v in aidhrs_recoded_3 aidhrs_recoded_5 {
    capture confirm variable `v', exact
    if !_rc {
        quietly count if !missing(`v')
        if r(N) == 0 drop `v'
    }
}

save "`data_dir'/control_clean_tr.dta", replace

`import_cases' treated_cases "`cases_dir'"
save "`data_dir'/treatment_tr.dta", replace

drop aidhrs_recoded_6
*CLEANING TREATMENT
*occupation
encode jbnssec8_dv, gen (job8)
replace job8=. if job8==9 | job8==10
tab job8, gen (s)
rename s1 higher_professional
rename s2 intermediate_occ
rename s3 large_employers
rename s4 lower_management
rename s5 lower_supervisory
rename s6 routine
rename s7 semi_routine
rename s8 small_employers

*education
tab edu_6, gen(x)
rename x1 level_1
rename x2 level_2
rename x3 level_3
rename x4 level_4
rename x5 level_5
rename x6 level_6
include "`project_root'/src/stage_0_preprocess/classify_education.do"

*sex
rename sex_recoded male
label define male 0"female"1"male"
label values male male

*married
label define married 0 "single" 1 "married"
label values  mastat_recoded married
rename mastat_recoded married

*ethnicity
gen other_mixed=other
replace other_mixed=1 if mixed==1

*employed
encode employed, gen(employed1)
replace employed1=0 if employed1==2
label define employed 0 "unemployed" 1 "employed"
label values employed1 employed
tab employed1, gen(x)
rename x1 unemployed_d
rename x2 employed_d

*recode aidhrs_recoded_3
encode aidhrs_recoded_3, gen(aidhrs_recoded_3k)
drop aidhrs_recoded_3
rename aidhrs_recoded_3k aidhrs_recoded_3
drop aidhrs_recoded_4
save "`data_dir'/treatment_clean_tr.dta", replace

*APPEND CONTROL AND TREATMENT**************************************************

append using "`data_dir'/control_clean_tr"

save "`data_dir'/treatment_control_clean_tr_new.dta", replace

********************************************************************************

* cleaning variables - care

label variable ind_inc_deflated "Monthly income (deflated)"

*intensity of care
encode aidhrs, gen(hours)
gen care_intensity=.
*0-4
replace care_intensity=0 if hours==1|hours==2
*5-19
replace care_intensity=1 if hours==3| hours==4| hours==5| hours==14| hours==15
*20-49
replace care_intensity=2 if hours==8|hours==9|hours==10| hours==11| hours==12| hours==13
*50+
replace care_intensity=3 if hours==6|hours==7| hours==16| hours==17| hours==18

*low intensity from 0 to 4
*medium low intensity from 5 to 19
*medium high intensity from 20 to 49
*high intensity from 50+

gen first_treat=year_treated
bysort pidp: egen treated_ok=max(treated)
gen match=1 if year_treated==year

**** did sant'anna variables
*low_intensity
gen first_low_intensity=year_treated if care_intensity==0 & match==1
replace first_low_intensity=0 if treated_ok==0
 bysort pidp: egen first_low_intensity_ok=max(first_low_intensity)
*medium_low_intensity
gen first_medium_low_intensity=year_treated if care_intensity==1 & match==1
replace first_medium_low_intensity=0 if treated_ok==0
 bysort pidp: egen first_medium_low_intensity_ok=max(first_medium_low_intensity)
*medium_high_intensity
gen first_medium_high_intensity=year_treated if care_intensity==2 & match==1
replace first_medium_high_intensity=0 if treated_ok==0
 bysort pidp: egen first_medium_high_intensity_ok=max(first_medium_high_intensity)
*high_intensity
gen first_high_intensity=year_treated if care_intensity==3 & match==1
replace first_high_intensity=0 if treated_ok==0
 bysort pidp: egen first_high_intensity_ok=max(first_high_intensity)

drop first_low_intensity  first_medium_low_intensity  first_medium_high_intensity first_high_intensity

* care intensity defined as per year t
gen care_intensity_t=.
replace care_intensity_t=0 if care_intensity==0 & match==1
replace care_intensity_t=1 if care_intensity==1 & match==1
replace care_intensity_t=2 if care_intensity==2 & match==1
replace care_intensity_t=3 if care_intensity==3 & match==1
bysort pidp: egen care_intensity_tm= max(care_intensity_t)

drop care_intensity_t
rename care_intensity_tm care_intensity_t

label define intensity_t2 0 "0-4 hours" 1 "5-19 hours" 2 "20-49 hours" 3"50+hours"
label values   care_intensity_t intensity_t2

tab care_intensity_t, gen(intensity_group)
rename intensity_group1 low_int1
rename intensity_group2 medium_low_int1
rename intensity_group3 medium_high_int1
rename intensity_group4 high_int1

*label variable
la var ind_inc_deflated "Ind. Income"
la var  hh_inc_deflated "Household Income"
la var inc_share "Income share (%)"
la var employed_d "Employed"
la var dvage "Age"
la var male "Male"
la var married "Married"
la var asian "Asian"
la var black "Black"
la var white "White"
la var other_mixed "Mixed"
la var lower_education "Lower education"
la var intermediate_education "Intermediate education"
la var advanced_education "Advanced education"

 save "`data_dir'/generated_new.dta", replace
