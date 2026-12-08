# Fit comparison models

The Python entry point runs Stata on the stage 0 panel. Propensity-score matching estimates income effects at event years 0 to +6. Staggered difference-in-differences estimates group-time effects, event-time aggregates and joint pre-trend tests. The sensitivity analysis checks post-match balance and Rosenbaum bounds. Each fit writes numerical CSVs under `data/models/` in the working directory. [Run the fits](fit_comparisons.py) · [Model specifications](estimate_comparisons.do) · [Matching diagnostics](matching_diagnostics.do)

The 19 user-written Stata commands live in `ado/`. The runner verifies their checksums and tells Stata to load them from that directory. [Commands, authors and licences](ado/) · [Stata environment](stata_environment.py) · [Ado checksums](stata_ado.sha256)
