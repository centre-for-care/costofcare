# Stage 6. Income and caregiving tables

Each numbered heading introduces one table. The cell below it calculates the values, saves the files and displays the table. After a full run, open `outputs/estimates/notebooks/make_tables.ipynb` to browse all 18 populated sections.

[make_tables.ipynb](make_tables.ipynb) calculates all 18 tables and contains their captions, layouts and LaTeX formatting. Table 1 describes the survey sample. Table 2 reports year-three income effects. Tables S1–S16 cover variable definitions, event-year counts, income effects by subgroup, matching and difference-in-differences.

Run all cells after stages 0, 2 and 3. The notebook checks Table S1 against the raw wave 1 variable labels and reads the prepared panel and both sets of fitted models. It writes 18 full-precision CSVs and 18 LaTeX fragments under `outputs/tables/`. Set `requested_tables` in its first code cell to build a subset. [Survey preparation](../stage_0_preprocess/README.md) · [Comparison models](../stage_2_comparisons/README.md) · [Synthetic controls](../stage_3_synthetic_controls/README.md)
