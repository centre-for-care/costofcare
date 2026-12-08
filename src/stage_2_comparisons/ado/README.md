# Stata commands for the comparison models

Stata loads these 19 files when estimating propensity-score matches, difference-in-differences models, covariate balance and Rosenbaum bounds. The runner checks each file against the [SHA-256 manifest](../stata_ado.sha256) and confirms that Stata resolves the commands from this directory.

| Package | Authors | Source and licence |
| --- | --- | --- |
| `psmatch2` | Edwin Leuven and Barbara Sianesi | [Pinned source](https://github.com/eleuven/psmatch2/tree/5fb06d14a027789563d6796f3fdd521809b7a10c) · [SSC package record](https://ideas.repec.org/c/boc/bocode/s432001.html) · [GNU GPL v3](../../../LICENSE) |
| `csdid` | Fernando Rios-Avila, Pedro H. C. Sant’Anna and Brantly Callaway | [Pinned source](https://github.com/friosavila/stpackages/tree/0178ff87d7c55eb12c61c38d26bbd1123e83b081/csdid) · [Upstream MIT licence](LICENSE-stpackages) |
| `drdid` | Fernando Rios-Avila, Pedro H. C. Sant’Anna and Asjad Naqvi | [Pinned source](https://github.com/friosavila/stpackages/tree/0178ff87d7c55eb12c61c38d26bbd1123e83b081/drdid) · [Upstream MIT licence](LICENSE-stpackages) |
| `rbounds` | Markus Gangl | [SSC source and package record](https://ideas.repec.org/c/boc/bocode/s438301.html) · [GNU GPL v3](../../../LICENSE) |
