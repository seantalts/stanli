# Corpus benchmark evidence

Run `1e91a2b893cf626d`, started 2026-12-19T21:25:17Z, records 72 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0400/corpus-0400-rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `1e91a2b893cf626d` (2026-12-19): 72 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 72 of 72 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M0_model` | 102x | 7.46k | 0.0127 | 1.7 | 134x |
| `radon_pooled` | 32.8x | 9.33k | 0.113 | 4.66 | 41.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.8x | 77.7k | 2.19 | 49 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.6x | 100k | 2.81 | 62.9 | 22.4x |
| `radon_county_intercept` | 18.7x | 62.8k | 1.52 | 29.7 | 19.6x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.3x | 52.9k | 1.33 | 25.8 | 19.4x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.7x | 102k | 2.61 | 48.2 | 18.5x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.1x | 68.5k | 1.56 | 22 | 14.2x |
| `s2_custom_vreal` | 13.1x | 10.2k | 0.0114 | 2.34 | 204x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13x | 47.3k | 1.06 | 15.4 | 14.6x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.85 | 61.4 | 12.7x |
| `rbioacc_odetk` | 11.4x | 20.4k | 0.466 | 10.5 | 22.5x |
| `earn_height` | 9.32x | 150k | 0.179 | 3.32 | 18.6x |
| `log10earn_height` | 9.21x | 143k | 0.171 | 3.1 | 18.2x |
| `dogs` | 8.97x | 20.7k | 0.177 | 4.04 | 22.8x |
| `rats_model` | 8.78x | 54.5k | 0.043 | 2.14 | 49.7x |
| `rstanarm_glm_gaussian` | 8.72x | 14.9k | 0.056 | 23.6 | 422x |
| `sesame_one_pred_a` | 7.26x | 15.5k | 0.0125 | 1.61 | 129x |
| `s2_car_icar` | 7.23x | 1.7M | 0.411 | 6.13 | 14.9x |
| `s2_car_esicar` | 6.99x | 28.9k | 0.0203 | 3.4 | 167x |
| `s2_car` | 5.9x | 30.6k | 0.0234 | 3.27 | 140x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.84x | 17.3k | 0.00878 | 2.27 | 258x |
| `s2_cumulative_cauchit` | 5.61x | 20.7k | 0.0232 | 2.56 | 110x |
| `dogs_hierarchical` | 5.61x | 9.37k | 0.083 | 2.03 | 24.5x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.54x | 23.8k | 0.0771 | 2.6 | 33.8x |
| `GLM_Binomial_model` | 5.38x | 13.3k | 0.0126 | 2.3 | 182x |
| `oncobayes2_blrm_exnex_sa` | 5.38x | 25.3k | 0.0537 | 12.5 | 233x |
| `s2_dist_sigma_re` | 5.09x | 29.4k | 0.0245 | 3.83 | 157x |
| `s2_cox_cens` | 5.02x | 22.1k | 0.0251 | 4.03 | 161x |
| `dogs_log` | 4.74x | 12.1k | 0.137 | 2.73 | 20x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 4.52x | 163k | 10.1 | 65.9 | 6.54x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 4.51x | 192k | 11.8 | 73 | 6.17x |
| `GLMM1_model` | 4.45x | 32.8k | 0.253 | 3.3 | 13x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.4x | 34.3k | 0.188 | 13 | 69.5x |
| `normal_mixture` | 4.3x | 7.96k | 0.167 | 2.02 | 12.1x |
| `s2_categorical_re` | 4.22x | 34.6k | 0.0736 | 4.63 | 62.9x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 575 | 2.36e+03 | 4.1x |
| `radon_county` | 3.91x | 48.8k | 1.06 | 6.03 | 5.67x |
| `eight_schools_centered` | 3.89x | 32.4k | 0.0113 | 1.92 | 171x |
| `s2_cumulative_probit` | 3.88x | 13.7k | 0.0269 | 2.63 | 97.9x |
| `dogs_nonhierarchical` | 3.61x | 56.4k | 0.697 | 8.83 | 12.7x |
| `sw_gamma` | 3.2x | 9.45k | 0.0143 | 2.6 | 182x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.18x | 33.5k | 0.74 | 14.6 | 19.7x |
| `pilots` | 3.18x | 551k | 0.172 | 2.68 | 15.6x |
| `arma11` | 3.16x | 11.2k | 0.0286 | 1.96 | 68.6x |
| `ctsem_ctsm_post4_100` | 3.12x | 616k | 8.65e+03 | 2.71e+04 | 3.13x |
| `prophet` | 3.1x | 1.66M | 40.3 | 127 | 3.16x |
| `s2_cens_interval` | 2.98x | 8.94k | 0.0234 | 2.61 | 111x |
| `ch13_m13_4nc` | 2.97x | 75.5k | 0.613 | 4.08 | 6.65x |
| `rmsb_ormcon_logistic` | 2.83x | 30.8k | 1.62 | 14.1 | 8.66x |
| `GLMM_Poisson_model` | 2.8x | 75.6k | 0.0552 | 3.02 | 54.7x |
| `rstanarm_glmer_bernoulli` | 2.76x | 57.3k | 0.405 | 15.4 | 38.1x |
| `diamonds` | 2.69x | 1.51M | 18.6 | 52.2 | 2.81x |
| `rmsb_ormcon_probit` | 2.6x | 31.9k | 2.27 | 15.4 | 6.77x |
| `s2_frechet` | 2.58x | 33.2k | 0.0493 | 2.9 | 58.8x |
| `GLM_Poisson_model` | 2.56x | 29.5k | 0.0215 | 2.31 | 107x |
| `2pl_latent_reg_irt` | 2.56x | 51.2k | 2.89 | 12.7 | 4.38x |
| `Mb_model` | 2.34x | 11k | 0.261 | 2.82 | 10.8x |
| `normal_mixture_k` | 2.26x | 243k | 41.6 | 97.4 | 2.34x |
| `dugongs_model` | 2.18x | 33.4k | 0.0243 | 2.01 | 82.7x |
| `s2_ar_cov` | 2.16x | 11.2k | 0.0435 | 6.2 | 143x |
| `s2_dirichlet` | 2.09x | 12.6k | 0.0902 | 3.38 | 37.5x |
| `one_comp_mm_elim_abs` | 2.03x | 18.9k | 4.38 | 11.1 | 2.53x |
| `s2_discrete_weibull` | 2.02x | 31.8k | 0.0709 | 2.41 | 34x |
| `s2_cumulative_cloglog` | 1.96x | 20.3k | 0.0434 | 2.53 | 58.3x |
| `sw_gaussian` | 1.88x | 10.9k | 0.0112 | 2.11 | 188x |
| `rstanarm_polr` | 1.84x | 15.2k | 0.075 | 4.92 | 65.7x |
| `rstanarm_glmer_nb_count` | 1.77x | 221k | 1.31 | 17.7 | 13.5x |
| `s2_fcor` | 1.71x | 9.87k | 0.0885 | 3.93 | 44.4x |
| `s2_custom_vint` | 1.61x | 10.5k | 0.0482 | 2.41 | 50.1x |
| `s2_beta_binomial` | 1.44x | 10.4k | 0.0495 | 2.6 | 52.6x |
| `sw_exgaussian` | 1.33x | 25.1k | 0.0453 | 2.8 | 61.8x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
