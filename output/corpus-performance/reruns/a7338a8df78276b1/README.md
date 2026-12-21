# Corpus benchmark evidence

Run `a7338a8df78276b1`, started 2026-12-21T15:48:14Z, records 48 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0440/corpus-0440-rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `a7338a8df78276b1` (2026-12-21): 48 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 48 of 48 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `radon_pooled` | 33.5x | 9.33k | 0.112 | 4.76 | 42.3x |
| `s2_com_poisson` | 23.4x | 42.5k | 0.0675 | 3.65 | 54.1x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.4x | 50.6k | 1.27 | 24.9 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18x | 81.2k | 2.05 | 38.6 | 18.9x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.8x | 52.9k | 1.34 | 25.3 | 19x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.7x | 102k | 2.62 | 48 | 18.4x |
| `s2_custom_vreal` | 13.1x | 10.2k | 0.0122 | 2.34 | 192x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.2x | 59.7k | 2.31 | 29.9 | 13x |
| `rbioacc_odetk` | 12.2x | 20.4k | 0.434 | 10.5 | 24.1x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.89 | 61.4 | 12.5x |
| `logearn_height` | 9.66x | 138k | 0.165 | 3.13 | 18.9x |
| `log10earn_height` | 9.38x | 143k | 0.171 | 3.13 | 18.3x |
| `rats_model` | 8.91x | 54.5k | 0.0426 | 2.14 | 50.3x |
| `rstanarm_glm_gaussian` | 8.85x | 14.9k | 0.0574 | 23.6 | 412x |
| `s2_mo_simo_prior` | 7.64x | 21.3k | 0.018 | 2.88 | 160x |
| `sesame_one_pred_a` | 7.35x | 15.5k | 0.0122 | 1.62 | 132x |
| `s2_car_icar` | 7.09x | 1.7M | 0.417 | 6.14 | 14.7x |
| `s2_car_esicar` | 6.85x | 28.9k | 0.0202 | 3.4 | 168x |
| `s2_mm` | 6.28x | 26.6k | 0.0203 | 3.57 | 175x |
| `s2_mm_weights` | 6.22x | 27.8k | 0.0206 | 3.57 | 174x |
| `s2_car` | 5.93x | 30.6k | 0.022 | 3.27 | 149x |
| `s2_cumulative_cauchit` | 5.6x | 20.7k | 0.0234 | 2.56 | 110x |
| `s2_dist_sigma_re` | 5.14x | 29.4k | 0.0246 | 3.83 | 156x |
| `s2_cox_cens` | 5.09x | 22.1k | 0.0243 | 4.03 | 166x |
| `s2_mmc` | 4.87x | 35.4k | 0.0408 | 6.06 | 149x |
| `s2_cumulative_probit` | 4.7x | 13.7k | 0.0243 | 2.63 | 108x |
| `s2_cox` | 4.41x | 30.6k | 0.0273 | 3.08 | 113x |
| `s2_mi_trunc_lb` | 4.4x | 37.9k | 0.0673 | 3.51 | 52.2x |
| `s2_categorical_re` | 4.22x | 34.6k | 0.0731 | 4.63 | 63.3x |
| `s2_mixture_theta` | 4.21x | 80.4k | 0.177 | 4.07 | 23x |
| `ch09_m9_2` | 3.42x | 46.7k | 0.0107 | 1.41 | 132x |
| `ch09_m9_3` | 3.4x | 10.8k | 0.00798 | 1.41 | 176x |
| `s2_cens_interval` | 3.06x | 8.94k | 0.0225 | 2.61 | 116x |
| `rmsb_ormcon_logistic` | 2.8x | 30.8k | 1.63 | 14.1 | 8.64x |
| `rmsb_ormcon_probit` | 2.78x | 31.9k | 2.08 | 15.3 | 7.37x |
| `s2_mi_lognormal` | 2.76x | 14.8k | 0.0217 | 3.47 | 160x |
| `rstanarm_glmer_bernoulli` | 2.7x | 57.3k | 0.409 | 15.4 | 37.8x |
| `arma11` | 2.6x | 11.2k | 0.0349 | 1.97 | 56.4x |
| `s2_custom_vint` | 2.14x | 10.5k | 0.04 | 2.41 | 60.3x |
| `s2_cosy` | 2.1x | 14.7k | 0.0519 | 5.53 | 107x |
| `rstanarm_glmer_nb_count` | 2.09x | 221k | 1.13 | 17.7 | 15.7x |
| `s2_ar_cov` | 2.08x | 11.2k | 0.045 | 6.2 | 138x |
| `s2_dirichlet` | 2.06x | 12.6k | 0.092 | 3.38 | 36.7x |
| `s2_cumulative_cloglog` | 1.93x | 20.3k | 0.0438 | 2.53 | 57.7x |
| `s2_discrete_weibull` | 1.84x | 31.8k | 0.0788 | 2.41 | 30.6x |
| `s2_beta_binomial` | 1.84x | 10.4k | 0.0413 | 2.6 | 62.9x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0761 | 4.92 | 64.7x |
| `s2_fcor` | 1.62x | 9.87k | 0.0912 | 3.93 | 43.1x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
