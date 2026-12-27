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

## License

Every model in this directory comes from a permissively licensed upstream
source; license texts are kept under `licenses/` (and standard BSD-3-Clause
applies to the Stan Case Studies and Aki Vehtari's Birthdays code):

- `casestudies_birthdays_hsgp`: `avehtari/casestudies` (`Birthdays/gpbf3.stan` +
  `gpbasisfun_functions.stan`), Code copyright 2020–2023 Aki Vehtari, BSD-3-Clause.
- `casestudies_gumbel_copula`: `spinkney/helpful_stan_functions`, Copyright (c)
  2021 Sean Pinkney (`gumbel_copula_lpdf` by Ben Goodrich), BSD-3-Clause:
  [`licenses/BSD-3-Clause-helpful-stan-functions.txt`](licenses/BSD-3-Clause-helpful-stan-functions.txt).
- `casestudies_mixedsolver_twocpt`: `charlesm93/MixedSolver`, Copyright (c) 2017
  Charles Margossian, BSD-3-Clause:
  [`licenses/BSD-3-Clause-MixedSolver.txt`](licenses/BSD-3-Clause-MixedSolver.txt).
- `casestudies_mvgam_beta_var`: `nicholasjclark/mvgam`, Copyright (c) 2021
  Nicholas Clark, MIT: [`licenses/MIT-mvgam.txt`](licenses/MIT-mvgam.txt).
- `casestudies_scr_marginalized`: `mbjoseph/scr-stan`, Copyright 2020 Maxwell B.
  Joseph, MIT: [`licenses/MIT-scr-stan.txt`](licenses/MIT-scr-stan.txt).
- `casestudies_splines_b_spline`: Stan Case Study *Splines In Stan* by Milad
  Kharratzadeh, BSD-3-Clause (code).
- `casestudies_stanecon_joint_iv`: `khakieconomics/stanecon_short_course`
  (`models/joint_iv_2.stan`), CC0-1.0 Universal (Public Domain):
  [`licenses/CC0-1.0-stanecon.txt`](licenses/CC0-1.0-stanecon.txt).

## Models

| Entry | Upstream source | License | Data size | What it reaches |
| --- | --- | --- | ---: | --- |
| `casestudies_birthdays_hsgp` | `avehtari/casestudies/Birthdays/gpbf3.stan` | BSD-3-Clause | 26.7 kB | Multi-component additive + periodic HSGP (`log_modified_bessel_first_kind`, `linspaced_vector`, `normal_id_glm`) on 4 years of US daily births |
| `casestudies_gumbel_copula` | `spinkney/helpful_stan_functions/examples/copula/stan/gumbel_copula_example.stan` | BSD-3-Clause | 2.1 kB | Archimedean Gumbel copula UDF (`gumbel_copula_lpdf`) composed with `lognormal_cdf` |
| `casestudies_mixedsolver_twocpt` | `charlesm93/MixedSolver/fTwoCpt/` | BSD-3-Clause | 3.0 kB | Pure-Stan 2-compartment PK/PD Friberg-Karlsson model using `matrix_exp` + stiff `ode_bdf` |
| `casestudies_mvgam_beta_var` | `nicholasjclark/mvgam` (`R/stan_assembly.R`) | MIT | 3.1 kB | Dynamic GAM with Heaps (2023) stationary VAR(1) (`eigenvectors_sym`, `quad_form_sym`, `mdivide_left_spd`, `mdivide_right_spd`, `lkj_corr_cholesky`) + `beta_proportion_lpdf` |
| `casestudies_scr_marginalized` | `mbjoseph/scr-stan/ch07/exponential-encounter-fn.stan` | MIT | 4.2 kB | Spatial capture-recapture with marginalized activity centers, 2D `distance`, nested `log_sum_exp`, `binomial_logit_lpmf`, `categorical_rng` |
| `casestudies_splines_b_spline` | Stan Case Study `splines_in_stan` | BSD-3-Clause | 2.2 kB | Recursive user-defined Stan function (`build_b_spline`) computing piecewise B-spline bases |
| `casestudies_stanecon_joint_iv` | `khakieconomics/stanecon_short_course/models/joint_iv_2.stan` | CC0-1.0 | 7.5 kB | Simultaneous-equations econometric IV with `corr_matrix`, `lkj_corr`, `cholesky_decompose` |

## SHA-256 of the programs

| Entry | SHA-256 |
| --- | --- |
| `casestudies_birthdays_hsgp` | `664fe81b448641d142f89293c4966166e1ecb269afacfba533e915bb37b3f2e9` |
| `casestudies_gumbel_copula` | `cd417970695bdd439043080bdff610ea5f3fa64dffef290c336cf467d725ff67` |
| `casestudies_mixedsolver_twocpt` | `620f72717b4ee84042ca51c7d401d034cb21a1ad6331a29b1a329201a2171cc8` |
| `casestudies_mvgam_beta_var` | `33fd60a35a80924633585cf4372a49c6a5af8779ee5d8c102de6caf6a581b201` |
| `casestudies_scr_marginalized` | `e60b3f261a414ebcc659be17149477f74aff94c25c36974471aab25040f5d58c` |
| `casestudies_splines_b_spline` | `75cf47c383f1ed8fe7c692e4b3da01949758485268a59f1be330fecfee825ab1` |
| `casestudies_stanecon_joint_iv` | `e8a9fd7329a6ccea08e9cc52ff94482741dc3b4d1d5c733e73001ea64b64fbbb` |

## How the references were made

All 7 models carry three-point CmdStan 2.40.0 references recorded with
[`tools/verify_sample.py`](../../tools/verify_sample.py) on Darwin arm64 (clang)
into `docs/internal/artifacts/corpus-refs.json.gz`, including full `write_array`
rows at all three evaluation points. All 7 replay cleanly through
`tools/verify_refs.py` within the clean `1e-9` scaled-error gate (worst
`casestudies_mixedsolver_twocpt` at `6.76e-11`, all others `<= 5.72e-14`).
