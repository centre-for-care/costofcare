* Included by the optional Stata analyses after they identify the repository root.
local ado_dir "`project_root'/src/stage_2_comparisons/ado"
if fileexists("`ado_dir'/psmatch2.ado") adopath ++ "`ado_dir'"
local data_dir "$data"
if "`data_dir'" == "" local data_dir "`project_root'/data/cleaned"
local panel_file "`data_dir'/generated_new.dta"
if "$data" == "" & fileexists("`project_root'/outputs/refit/data/cleaned/generated_new.dta") {
    local panel_file "`project_root'/outputs/refit/data/cleaned/generated_new.dta"
}
local validation_dir "`project_root'/outputs/estimates/stata"
capture mkdir "`project_root'/outputs"
capture mkdir "`project_root'/outputs/estimates"
capture mkdir "`validation_dir'"
