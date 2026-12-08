# Analysis stages

Run `./run.sh` at the project root to execute the stages in order. The Python driver passes each stage its input and output directories. [Run instructions](../README.md) · [Pipeline driver](run_analysis.py)

| Stage | Analysis |
| --- | --- |
| [0. Prepare the survey](stage_0_preprocess/README.md) | Join the twelve survey waves and derive income, weights and care onset. |
| [1. Describe the sample](stage_1_eda/README.md) | Calculate survey-weighted interview frequencies by event year and weekly care hours. |
| [2. Fit comparison models](stage_2_comparisons/README.md) | Run propensity-score matching and staggered difference-in-differences in Stata. |
| [3. Fit synthetic controls](stage_3_synthetic_controls/README.md) | Estimate individual and household income effects and subgroup models. |
| [4. Run simulations](stage_4_simulations/README.md) | Compare donor-pool sizes and estimate placebo income paths. |
| [5. Draw figures](stage_5_figures/README.md) | Draw all 27 figures in the [figure notebook](stage_5_figures/make_figures.ipynb). |
| [6. Build tables](stage_6_tables/README.md) | Write all 18 tables in CSV and LaTeX from the [table notebook](stage_6_tables/make_tables.ipynb). |
| [7. Check results](stage_7_checks/README.md) | Verify output files, fitted values and numerical findings. |

The shared modules provide UKHLS readers, project paths and event-year estimates and intervals. [Shared code](shared/README.md)
