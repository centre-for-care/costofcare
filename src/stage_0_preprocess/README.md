# Prepare the survey panel

Stage 0 reads the individual and household responses from UKHLS waves a–l and the monthly CPIH series. It links interviews, identifies care onset and care intensity, constructs income measures in 2015 pounds and attaches interview weights. It writes `data/prepared/interviews.parquet` for Python and `data/cleaned/generated_new.dta` for Stata in the working directory. [Panel preparation](prepare_panel.py) · [Interactive notebook](prepare_ukhls_panel.ipynb)

The CPIH helper prepares the inflation series from ONS data. The input inventory identifies the exact survey and CPIH files. [Prepare CPIH](prepare_cpih.py) · [Input checksums](inputs.sha256) · [Survey inputs](../../docs/analysis.md#inputs)
