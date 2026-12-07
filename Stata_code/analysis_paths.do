* The calling script sets project_root before including this file.
global graph "`project_root'/outputs/figures"
global table "`project_root'/outputs/tables"
capture mkdir "`project_root'/outputs"
capture mkdir "$graph"
capture mkdir "$table"

local data_dir "$data"
if "`data_dir'" == "" local data_dir "`project_root'/data/cleaned"
