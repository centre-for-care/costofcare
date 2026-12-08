* Derive qualification groups in the survey codebook order, including older extracts.
* Use numeric qualifications because the string labels sort in a different order.
tempvar qualification
capture confirm numeric variable edu_6
if _rc {
    generate double `qualification' = real(strtrim(edu_6))
    assert !missing(`qualification') if !inlist(strtrim(edu_6), "", ".")
}
else {
    clonevar `qualification' = edu_6
}
assert inlist(`qualification', 1, 2, 3, 4, 5, 6) if !missing(`qualification')

foreach variable in education3 lower_education intermediate_education advanced_education {
    capture drop `variable'
}
generate byte education3 = ceil(`qualification'/2)
label define education 1 "lower" 2 "intermediate" 3 "advanced", replace
label values education3 education
generate byte lower_education = education3 == 1 if !missing(education3)
generate byte intermediate_education = education3 == 2 if !missing(education3)
generate byte advanced_education = education3 == 3 if !missing(education3)
drop `qualification'
