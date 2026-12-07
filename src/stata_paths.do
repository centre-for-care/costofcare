* Included by the analysis do-files after they identify the repository root.
local data_dir "$data"
if "`data_dir'" == "" local data_dir "`project_root'/data/cleaned"
local figures_dir "`project_root'/outputs/figures"
local tables_dir "`project_root'/outputs/tables"
capture mkdir "`project_root'/outputs"
capture mkdir "`figures_dir'"
capture mkdir "`tables_dir'"
