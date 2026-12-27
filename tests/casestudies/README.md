# Models from Permissive Stan Case Studies and Packages

Curated real-world Stan models from permissively licensed (`BSD-3-Clause`,
`MIT`, `CC0-1.0`) Stan case studies and open-source repositories. They fill
structural and feature gaps in the rest of the benchmark corpus: multi-compartment
pharmacometrics (`matrix_exp` + `ode_bdf`), recursive user-defined B-spline
functions, multi-component additive and periodic Hilbert-space GPs (HSGP),
simultaneous-equations instrumental-variables econometrics, spatial
capture-recapture with discrete activity-center marginalization, stationary
multivariate VAR(1) dynamic GAMs with `beta_proportion_lpdf`, and Archimedean
Gumbel copulas.

## License and Upstream Provenance

Every model in this directory comes from an explicitly permissively licensed
upstream source, with full license texts, copyright statements, conditions, and
disclaimers stored under `licenses/`:

- **`casestudies_birthdays_hsgp`**: `avehtari/casestudies` at commit
  `f664d70bf9f1514f8af033750bd7096859def555` (2026-04-02),
  `Birthdays/gpbf3.stan` + `Birthdays/gpbasisfun_functions.stan`. Explicit code
  license grant in `Birthdays/birthdays.R` ("Code (c) 2020--2023, Aki Vehtari,
  licensed under BSD-3"; only code and public US natality counts are used, no
  CC-BY-NC text):
  [`licenses/BSD-3-Clause-avehtari-Birthdays.txt`](licenses/BSD-3-Clause-avehtari-Birthdays.txt).
- **`casestudies_gumbel_copula`**: `spinkney/helpful_stan_functions` at commit
  `583d31de52e8036f6c38839f143b1323aa70b347` (2025-10-06),
  `examples/copula/stan/gumbel_copula_example.stan` +
  `functions/copula/gumbel_copula.stanfunctions`. Copyright (c) 2021 Sean
  Pinkney (`gumbel_copula_lpdf` by Ben Goodrich), BSD-3-Clause:
  [`licenses/BSD-3-Clause-helpful-stan-functions.txt`](licenses/BSD-3-Clause-helpful-stan-functions.txt).
- **`casestudies_mixedsolver_twocpt`**: `charlesm93/MixedSolver` at commit
  `1b8bfce8368cf9ae3188b2bd9b4e9528186be9e9` (2017-08-18),
  `fTwoCpt/fTwoCpt.stan` + `fTwoCpt/fTwoCpt.data.R`. Copyright (c) 2017 Charles
  Margossian, BSD-3-Clause:
  [`licenses/BSD-3-Clause-MixedSolver.txt`](licenses/BSD-3-Clause-MixedSolver.txt).
- **`casestudies_mvgam_beta_var`**: `nicholasjclark/mvgam` at commit
  `765e202022a871d497eb80530c0eaf7a6dece92e` (2026-12-22), stationary VAR
  functions (`sqrtm`, `partial_autocorrelation`, `rev_mapping`,
  `stationary_map`) extracted from `R/stan_assembly.R`. Copyright (c) 2021
  Nicholas Clark, MIT: [`licenses/MIT-mvgam.txt`](licenses/MIT-mvgam.txt).
- **`casestudies_scr_marginalized`**: `mbjoseph/scr-stan` at commit
  `ed0654c21ee955b249191f59feb4e614c1dcada2` (2020-05-17),
  `ch07/exponential-encounter-fn.stan`. Copyright 2020 Maxwell B. Joseph, MIT:
  [`licenses/MIT-scr-stan.txt`](licenses/MIT-scr-stan.txt).
- **`casestudies_splines_b_spline`**: `milkha/Splines_in_Stan` at commit
  `912ba64276360893195c442dacc1c61dd682b033` (2017-10-24), `b_spline.stan`
  (published as Stan Case Study *Splines In Stan* at
  `stan-dev/stan-dev.github.io` commit
  `14cdc22300243d0c0adb9b749014be276b4d3a79`). Explicit code license grant in
  `splines_in_stan.Rmd` ("The code and text are copyrighted by Milad
  Kharratzadeh and licensed under BSD (3-clause)"; only Stan code is used, no
  CC-BY-NC text):
  [`licenses/BSD-3-Clause-splines-in-stan.txt`](licenses/BSD-3-Clause-splines-in-stan.txt).
- **`casestudies_stanecon_joint_iv`**: `khakieconomics/stanecon_short_course`
  at commit `80263f84ebe95be3247e591515ea1ead84f26e3f` (2017-06-17),
  `models/joint_iv_2.stan`. CC0-1.0 Universal (Public Domain):
  [`licenses/CC0-1.0-stanecon.txt`](licenses/CC0-1.0-stanecon.txt).

## Models and Adaptations

| Entry | Upstream commit | License | Data size | Adaptations from upstream |
| --- | --- | --- | ---: | --- |
| `casestudies_birthdays_hsgp` | `f664d70b` | BSD-3-Clause | 26.7 kB | Inlined `#include gpbasisfun_functions.stan` verbatim; added attribution header and stripped trailing whitespace; data uses the first 4 years (1,461 days, 1969–1972) of `Birthdays/data/births_usa_1969.csv` with `c_f1=1.5, M_f1=10, J_f2=10`. |
| `casestudies_gumbel_copula` | `583d31de` | BSD-3-Clause | 2.1 kB | Inlined `#include gumbel_copula.stanfunctions` verbatim; updated call site to `gumbel_copula_lpdf(u \| v, theta)`; added attribution header and stripped trailing whitespace; deterministic 100-observation correlated lognormal data matching `gumbel_example.R`. |
| `casestudies_mixedsolver_twocpt` | `1b8bfce8` | BSD-3-Clause | 3.0 kB | Pure-Stan extraction of the Friberg-Karlsson 2-compartment PK/PD model: linear 2-compartment PK solved via `matrix_exp` and 5-state PD feedback ODE via `ode_bdf` with smooth Emax drug effect; `fTwoCpt.data.R` 79-event schedule rescaled from hours/ug to weeks/mg (`time/168`, `amt/1000`, `cObs/1000`) for well-conditioned solver steps at default test points. |
| `casestudies_mvgam_beta_var` | `765e2020` | MIT | 3.1 kB | Extracted `mvgam`'s Heaps (2023) stationary VAR(1) helper functions (`sqrtm`, `partial_autocorrelation`, `rev_mapping`, `stationary_map`) verbatim from `R/stan_assembly.R` and paired them with a penalized Fourier spline smooth and `beta_proportion_lpdf` observation model on deterministic `T=40, M=3, K=6` data. |
| `casestudies_scr_marginalized` | `ed0654c2` | MIT | 4.2 kB | Updated legacy `int y[...]` array syntax to Stan 2.33+ `array[...] int` syntax; added attribution header and stripped trailing whitespace; deterministic 25-trap, 64-grid-point spatial capture-recapture dataset following `ch07/exponential-encounter-fn.R`. |
| `casestudies_splines_b_spline` | `912ba642` | BSD-3-Clause | 2.2 kB | Updated legacy `real[]` array declarations in `b_spline.stan` to Stan 2.33+ `array[] real` syntax, removed teaching comments, normalized whitespace, and added attribution header (no semantic changes); deterministic 100-point noisy sinusoid with 10 cubic knots. |
| `casestudies_stanecon_joint_iv` | `80263f84` | CC0-1.0 | 7.5 kB | Added attribution header, normalized CRLF to LF, and stripped trailing whitespace (no semantic or code changes); deterministic `N=120, P=3` simultaneous-equations IV dataset. |

## SHA-256 of the programs

| Entry | SHA-256 |
| --- | --- |
| `casestudies_birthdays_hsgp` | `1471a7fbac5832ffaa36b1550409b3ed2416001a08b5b1369d9817ef81eb42ed` |
| `casestudies_gumbel_copula` | `17faa1efe2c258ea5c4207b8bea69b99646d7ef3d57668975ef86a35661bc371` |
| `casestudies_mixedsolver_twocpt` | `620f72717b4ee84042ca51c7d401d034cb21a1ad6331a29b1a329201a2171cc8` |
| `casestudies_mvgam_beta_var` | `33fd60a35a80924633585cf4372a49c6a5af8779ee5d8c102de6caf6a581b201` |
| `casestudies_scr_marginalized` | `ec5638cfc84ff816f21c335ea099c651fe0fa62932874c11818f460616f0dabf` |
| `casestudies_splines_b_spline` | `75cf47c383f1ed8fe7c692e4b3da01949758485268a59f1be330fecfee825ab1` |
| `casestudies_stanecon_joint_iv` | `6ff7a17ad11be71325d8657e710f8a0552b8d0527afa4b21db57e8f6fe04b718` |

## How the references were made

All 7 models carry three-point CmdStan 2.40.0 references recorded with
[`tools/verify_sample.py`](../../tools/verify_sample.py) on Darwin arm64 (clang)
into `docs/internal/artifacts/corpus-refs.json.gz`, including full `write_array`
rows at all three evaluation points. All 7 replay cleanly through
`tools/verify_refs.py` within the clean `1e-9` scaled-error gate (worst
`casestudies_mixedsolver_twocpt` at `6.76e-11`, all others `<= 5.72e-14`).
