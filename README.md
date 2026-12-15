<img src="assets/figure_1.png" width="760" alt="Figure 1. Survey waves are aligned to the first report of care. Up to nine eligible donors are selected and weighted to match the carer’s pre-care income. The post-onset gap compares the carer’s income with that of the weighted donors." />

# Cost of Care

[![Paper on arXiv](https://img.shields.io/badge/arXiv-2411.10314-B31B1B)](https://arxiv.org/abs/2411.10314)
[![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](#software)
[![Stata 19](https://img.shields.io/badge/Stata-19-1A5F91)](docs/analysis.md#stata-packages)
[![UKHLS waves 1–12](https://img.shields.io/badge/UKHLS-waves%201%E2%80%9312-245D80)](https://doi.org/10.5255/UKDA-SN-6614-18)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue)](LICENSE)

This project extends the Individual Synthetic Control Method of Vagni and Breen (2021) to estimate how providing informal care affects individual and household income using the UK Household Longitudinal Study (UKHLS). The baseline nearest-neighbour search includes the carer and up to nine non-carers with similar pre-care income and characteristics (`k_n=10`). The labour-income analysis by employment status in Figure S19 uses up to 14 donors (`k_n=15`). The paper uses Daniel Valdenegro’s individual synthetic-control code to fit the weights for these donors. Supplementary Figure S1 varies the number of donors to examine sensitivity to this choice. [Vagni and Breen (2021)](https://academic.oup.com/esr/article/37/5/834/6325498) · [Original method implementation](https://github.com/giacomovagni/IndividualSyntheticControl) · [The paper’s estimator](src/stage_3_synthetic_controls/isc_lib.py)

## Run the analysis

Clone the repository and enter the checkout.

```bash
git clone https://github.com/centre-for-care/costofcare.git
cd costofcare
```

The analysis uses 12 waves of Understanding Society, UK Data Service study 6614, 17th edition (November 2022). Put the 24 licensed Stata files and the monthly CPIH index in the following locations. To prepare the index from the public ONS release, run `python3 src/stage_0_preprocess/prepare_cpih.py`. [UK Data Service edition](https://doi.org/10.5255/UKDA-SN-6614-18) · [Input details](docs/analysis.md#inputs)

| Directory | Files |
| --- | --- |
| `data/bhp_ukhls_data_stata/UKDA-6614-stata/stata/ukhls/` | `a_indresp.dta` through `l_indresp.dta` and `a_hhresp.dta` through `l_hhresp.dta` |
| `data/inflation/` | `cpih_uk_88_23.csv` |

Run the analysis from the repository root.

```bash
./run.sh
```

The terminal tracks progress through seven stages, running seven scripts and two notebooks. To follow the same run from another terminal, use `tail -f outputs/logs/latest.log`. Each run keeps its own UTC-timestamped log.

If your inputs are elsewhere, pass `--inputs /path/to/project`, where that directory contains the same `data/` tree. To compare the finished analysis with the reference release, run `./run.sh --check`.

Each of the 27 figures and 18 tables has a numbered notebook section with its caption title and an explanation. To browse a finished run, open `outputs/estimates/notebooks/make_figures.ipynb` or `outputs/estimates/notebooks/make_tables.ipynb`. Each section displays its figure or table below the calculation. The notebooks also write the numbered PDFs to `outputs/figures/` and the tables in CSV and LaTeX to `outputs/tables/`. [Figure notebook](src/stage_5_figures/make_figures.ipynb) · [Table notebook](src/stage_6_tables/make_tables.ipynb)

To inspect plotted values, open `outputs/estimates/figure_data_index.csv` and look up the figure number. Each figure has its own directory, for example `outputs/estimates/figure_3/`, which holds the panel estimates and 1,000 bootstrap draw means per observed event year. Case-level fits stay in `outputs/refit/`. Git ignores survey data and generated outputs. [Guide to the figure data](docs/analysis.md#figure-data) · [Changes to estimates](docs/changes.md)

## Income effects

We define year 0 as the interview when care is first reported. The main income penalty averages years +1 through +6 and uses mean income from years −8 through 0 as its denominator. For carers who provide at least 50 hours a week at onset, monthly individual labour income averages £162 below that of their synthetic controls (45% of baseline income). Monthly household income averages £233 below (12%). [Study](https://arxiv.org/abs/2411.10314) · [Methods and uncertainty](docs/analysis.md#estimation)

## Software

Python 3.12 fits the individual synthetic controls, runs the simulations and produces the figures and tables. Licensed Stata 19 or later fits propensity-score matches and group-time difference-in-differences, assesses post-match covariate balance and calculates Rosenbaum bounds. The first run creates a project-local `.venv` and installs the pinned Python dependencies. Stata loads its 19 verified commands directly from the checkout. Figure 1 uses pdfLaTeX with TikZ, `standalone` and the Helvetica TeX packages. [Stata commands](src/stage_2_comparisons/ado/) · [Software setup and offline use](docs/analysis.md#software) · [Python requirements](requirements.txt)

## License

The project’s original code is licensed under the GNU General Public License, version 3 only (`GPL-3.0-only`). Third-party survey data and documentation are subject to their providers’ terms. [License](LICENSE)
