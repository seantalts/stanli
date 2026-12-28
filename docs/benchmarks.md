# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->415<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->4.29x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->5.16x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->42x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->37x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->414<!--/gen--> of the <!--gen:corpus_n_grad-->415<!--/gen--> models
  that pass the numerical check.
- Linear and multilevel regressions gain the most
  ([chart by kind of model](#by-kind)). Their observations are
  independent, so Stanli can batch them into vector operations
  ([loop recovery](how-it-works.md#recovering-vector-operations-from-scalar-loops),
  [how Stanli optimizes a model](optimizations.md)).
- Models with dense linear algebra, ODE solvers or sequential recurrences
  spend much of their time in Stan Math in both engines, so they gain less.
  Most of them are still faster than CmdStan.

All timings were measured on <!--gen:benchmark_hardware-->Apple M3 Ultra<!--/gen-->.

![Distribution of speedup over CmdStan across all models](benchmark-by-model.svg)

<a id="by-kind"></a>

![Speed by kind of model, Stanli against CmdStan](benchmark-by-category.svg)

![Time saved per model, Stanli against CmdStan](benchmark-time-saved.svg)

The first two charts show the gradient speedup and the speedup of
[total sampling](#total-sampling-estimate), which adds each engine's setup
time; the third shows the wall-clock time won or lost per fit in seconds,
minutes, or hours. Each model has one kind, listed in
[`tools/model_categories.json`](../tools/model_categories.json). A kind with
fewer than five measured models is shown under Other.

<a id="full-corpus"></a>

## Full corpus results

Every application model runs with the same settings. The language-conformance
fixtures belong to the [numerical corpus](../TESTING.md#every-model) and are not timed
here. CmdStan uses its default compiler settings. The `CmdStan / Stanli
gradient` column shows how many times faster Stanli's gradient is. The rows
are sorted by this column.

Total sampling is an estimate. It adds each engine's setup time to the time
for the gradients of a run with 1,000 warmup iterations and 1,000 draws. The
gradient count comes from a reference run ([method](#total-sampling-estimate)).
The last column shows how many times faster Stanli's total sampling is.

<!--gen:benchmark_table-->
| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch12_m12_4` | 4.2e+03x | 18.6k | 0.0216 | 44.2 | 2.05e+03x |
| `aalto_poisson_hurdle` | 417x | 6.92k | 0.0145 | 2.31 | 160x |
| `ch12_m12_3` | 199x | 10.8k | 0.0136 | 1.59 | 118x |
| `ch12_m12_3_alt` | 183x | 11k | 0.0111 | 1.58 | 142x |
| `M0_model` | 134x | 7.46k | 0.0125 | 1.71 | 136x |
| `examplemodels_dlm_nile` | 77x | 10.1k | 0.03 | 9.93 | 331x |
| `Mt_model` | 66.3x | 11k | 0.0179 | 2.68 | 150x |
| `nes_logit_model` | 58.8x | 17.8k | 0.00996 | 2.06 | 207x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 34.2x | 28.5k | 7.09 | 252 | 35.6x |
| `radon_pooled` | 34.1x | 9.33k | 0.114 | 4.71 | 41.1x |
| `brms_com_poisson` | 31.6x | 42.5k | 0.0562 | 3.74 | 66.5x |
| `arK` | 31x | 59.1k | 0.0344 | 2.53 | 73.7x |
| `aalto_poisson_simple` | 30.8x | 5.02k | 0.00814 | 1.56 | 191x |
| `dogs_hierarchical` | 30.4x | 9.37k | 0.0498 | 2.04 | 40.9x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.9x | 19k | 3.2 | 92.6 | 29x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 25.9x | 77.7k | 1.83 | 49.1 | 26.7x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 25.7x | 100k | 2.39 | 62.6 | 26.2x |
| `ch12_m12_6` | 22.8x | 111k | 13.9 | 313 | 22.6x |
| `ch12_m12_7` | 22.7x | 48.6k | 5.68 | 131 | 23x |
| `radon_county_intercept` | 22.2x | 62.8k | 1.3 | 30.2 | 23.2x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 22x | 50.6k | 1.08 | 24.8 | 23x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 21.9x | 81.2k | 1.74 | 39.6 | 22.8x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 21.8x | 52.9k | 1.12 | 25.8 | 23.1x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 21.4x | 102k | 2.17 | 48 | 22.1x |
| `ch12_m12_5` | 21.2x | 37.4k | 4.75 | 103 | 21.7x |
| `gpcm_latent_reg_irt` | 19.5x | 69k | 5.49 | 103 | 18.7x |
| `ctsem_ctsm` | 18.1x | 1.08M | 121 | 2.29e+03 | 18.9x |
| `ctsem_ctsm_400` | 17.8x | 1.89M | 2.12e+03 | 3.8e+04 | 17.9x |
| `brms_zi_asymlaplace` | 17.6x | 28.3k | 0.0189 | 2.54 | 135x |
| `ch16_m16_1` | 16.5x | 301k | 0.512 | 10.2 | 20x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 16.4x | 68.5k | 1.26 | 22.2 | 17.6x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 15.9x | 47.3k | 0.892 | 15.6 | 17.5x |
| `logearn_interaction` | 15.4x | 322k | 0.567 | 10.4 | 18.3x |
| `logearn_interaction_z` | 15.4x | 22k | 0.0473 | 2.5 | 52.9x |
| `brms_custom_vreal` | 15.2x | 10.2k | 0.0111 | 2.34 | 210x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 15.1x | 125k | 3.95 | 60.8 | 15.4x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 15.1x | 59.7k | 1.87 | 30 | 16.1x |
| `grsm_latent_reg_irt` | 14.6x | 63.1k | 3.49 | 55.4 | 15.9x |
| `cm_ddm` | 14.5x | 44.5k | 188 | 2.72e+03 | 14.5x |
| `logearn_height_male` | 14x | 189k | 0.276 | 5.37 | 19.4x |
| `brms_asymlaplace` | 13.5x | 23.4k | 0.0169 | 2.45 | 145x |
| `cm_betadiscrete` | 13.4x | 9.91k | 1.73 | 26.5 | 15.3x |
| `logearn_logheight_male` | 13.4x | 715k | 1.02 | 15.1 | 14.8x |
| `hbayesdm_dd_hyperbolic` | 13.4x | 54.2k | 0.951 | 15 | 15.7x |
| `ch14_m14_5` | 13.2x | 12k | 0.019 | 1.88 | 99x |
| `dogs` | 12.5x | 20.7k | 0.125 | 4.03 | 32.1x |
| `rbioacc_odetk` | 12.5x | 20.4k | 0.428 | 10.5 | 24.6x |
| `brms_hurdle_lognormal` | 12.3x | 12.5k | 0.0153 | 2.42 | 158x |
| `multi_occupancy` | 12.3x | 98.9k | 0.551 | 11.1 | 20.2x |
| `brms_logistic_normal` | 12.3x | 13.6k | 0.0342 | 5.56 | 163x |
| `brms_acat` | 12.2x | 12.2k | 0.156 | 4.48 | 28.7x |
| `nes` | 11.4x | 90.8k | 0.594 | 8.63 | 14.5x |
| `ch09_m5_8s` | 11.2x | 1.37M | 0.277 | 4.77 | 17.2x |
| `ch09_m5_8s2` | 10.9x | 1.11M | 0.233 | 4.23 | 18.1x |
| `ch14_m14_6` | 10.8x | 21.6k | 0.235 | 8.53 | 36.3x |
| `brms_acat_cs` | 10.7x | 18.3k | 0.305 | 7.03 | 23x |
| `kidscore_interaction_z` | 10.6x | 24k | 0.0306 | 2.09 | 68.1x |
| `kidscore_interaction_c` | 10.5x | 15.2k | 0.0223 | 1.94 | 86.9x |
| `kidscore_interaction` | 10.5x | 178k | 0.169 | 3.47 | 20.6x |
| `ch14_m14_6x` | 10.5x | 21.6k | 0.239 | 8.49 | 35.5x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0248 | 1.95 | 78.4x |
| `kidscore_mom_work` | 10.4x | 40.5k | 0.0461 | 2.08 | 45.2x |
| `walker_rw1_model` | 10.3x | 16.9k | 0.152 | 5.98 | 39.5x |
| `examplemodels_ms` | 9.94x | 27.4k | 16.5 | 79.7 | 4.82x |
| `ch14_m14_4x` | 9.93x | 9.05k | 0.0149 | 1.76 | 118x |
| `logearn_height` | 9.58x | 138k | 0.165 | 3.12 | 18.9x |
| `rats_model` | 9.47x | 54.5k | 0.0415 | 2.14 | 51.5x |
| `ch14_m14_4` | 9.46x | 9.05k | 0.0152 | 1.76 | 116x |
| `log10earn_height` | 9.37x | 143k | 0.171 | 3.13 | 18.2x |
| `earn_height` | 9.2x | 150k | 0.181 | 3.3 | 18.2x |
| `brms_se` | 9.06x | 7.2k | 0.0106 | 2.33 | 219x |
| `brms_binomial` | 9x | 7.52k | 0.0111 | 2.42 | 218x |
| `rstanarm_glm_gaussian` | 8.85x | 14.9k | 0.0329 | 23.6 | 718x |
| `brms_mo_simo_prior` | 8.77x | 21.3k | 0.018 | 2.88 | 160x |
| `brms_nonlinear` | 8.76x | 10.9k | 0.0128 | 2.74 | 214x |
| `brms_weights` | 8.75x | 9.98k | 0.0131 | 2.33 | 178x |
| `kidscore_momhsiq` | 8.73x | 90.5k | 0.0748 | 2.32 | 31x |
| `normal_mixture_k` | 8.64x | 243k | 11 | 97.1 | 8.83x |
| `brms_zi_poisson` | 8.62x | 11.5k | 0.0189 | 2.2 | 116x |
| `examplemodels_arch1` | 8.48x | 13.8k | 0.0174 | 1.34 | 76.8x |
| `brms_mono` | 8.21x | 20.4k | 0.0174 | 2.85 | 163x |
| `logmesquite_logvas` | 8.11x | 92.3k | 0.0318 | 2.35 | 74.1x |
| `brms_fcor` | 8.1x | 9.87k | 0.0271 | 3.93 | 145x |
| `logmesquite_logvash` | 8.08x | 93.7k | 0.0291 | 2.29 | 78.8x |
| `logmesquite` | 7.93x | 56.4k | 0.0232 | 2.02 | 87.1x |
| `brms_mv_rescor` | 7.9x | 13.3k | 0.0265 | 5.25 | 198x |
| `mesquite` | 7.77x | 160k | 0.048 | 2.17 | 45.2x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.75x | 8.49k | 0.0113 | 2.54 | 226x |
| `hdbayes_pwe_npp` | 7.65x | 28.1k | 0.0459 | 3.78 | 82.4x |
| `brms_spline_s` | 7.55x | 37.6k | 0.0202 | 3.36 | 166x |
| `brms_car_icar` | 7.54x | 1.7M | 0.394 | 6.14 | 15.6x |
| `sesame_one_pred_a` | 7.52x | 15.5k | 0.0128 | 1.62 | 126x |
| `low_dim_gauss_mix` | 7.43x | 14k | 0.206 | 3.5 | 16.9x |
| `brms_nl_noloop` | 7.39x | 52.6k | 0.0235 | 2.87 | 122x |
| `oncobayes2_blrm_exnex_sa` | 7.35x | 25.3k | 0.0405 | 12.5 | 308x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 7.31x | 44.4k | 0.639 | 6.48 | 10.1x |
| `brms_car_esicar` | 7.3x | 28.9k | 0.0197 | 3.4 | 173x |
| `ch15_m15_8` | 7.22x | 10.7k | 0.0241 | 1.84 | 76.7x |
| `cm_exgaussian` | 7.21x | 14k | 0.0858 | 3.25 | 37.9x |
| `brms_pois_fixed` | 7.14x | 24k | 0.0198 | 2.16 | 109x |
| `brms_hurdle_gamma` | 7.1x | 13.3k | 0.0177 | 2.42 | 136x |
| `brms_gp_approx` | 7.09x | 34k | 0.0222 | 4.15 | 187x |
| `brms_lognormal` | 7.06x | 8.28k | 0.0119 | 2.55 | 215x |
| `ch15_m15_9` | 7.04x | 11.3k | 0.0249 | 2.01 | 80.9x |
| `brms_s_by` | 6.95x | 70.7k | 0.0642 | 5.08 | 79.1x |
| `multinma_ndmm_mspline` | 6.91x | 35.4k | 0.175 | 27.7 | 158x |
| `brms_spline_t2` | 6.89x | 38.1k | 0.0295 | 3.89 | 132x |
| `brms_gp_matern32` | 6.87x | 133k | 0.577 | 10.3 | 17.9x |
| `mlumr_survival_relaxed` | 6.84x | 96.9k | 1.94 | 18.6 | 9.61x |
| `kidscore_momiq` | 6.81x | 60.1k | 0.0439 | 1.87 | 42.6x |
| `brms_pois_re` | 6.79x | 192k | 0.2 | 4.94 | 24.7x |
| `brms_re_pois` | 6.77x | 30k | 0.0173 | 3.4 | 196x |
| `brms_pois_re2` | 6.75x | 173k | 0.303 | 5.98 | 19.7x |
| `brms_zi_binomial` | 6.74x | 10.2k | 0.0169 | 2.24 | 133x |
| `brms_wiener` | 6.74x | 14.7k | 0.0655 | 2.85 | 43.6x |
| `logmesquite_logva` | 6.71x | 58.7k | 0.018 | 2.02 | 112x |
| `brms_s_cc` | 6.71x | 30.5k | 0.0168 | 3.19 | 190x |
| `bmgarch_bekk_arma` | 6.66x | 414k | 28 | 202 | 7.22x |
| `brms_mm` | 6.64x | 26.6k | 0.019 | 3.57 | 188x |
| `ch13_m13_7nc` | 6.57x | 7.88k | 0.00783 | 1.21 | 155x |
| `brms_mm_weights` | 6.57x | 27.8k | 0.0193 | 3.57 | 185x |
| `normal_mixture` | 6.41x | 7.96k | 0.116 | 2.02 | 17.4x |
| `brms_invgaussian` | 6.4x | 16.3k | 0.014 | 2.55 | 182x |
| `brms_car` | 6.4x | 30.6k | 0.0216 | 3.27 | 151x |
| `walker_rw1_model_naive` | 6.34x | 453k | 1.22 | 11.1 | 9.1x |
| `brms_zi_negbin` | 6.3x | 20.5k | 0.0343 | 2.37 | 69.3x |
| `election88_full` | 6.28x | 429k | 66.4 | 419 | 6.3x |
| `brms_me` | 6.22x | 57.9k | 0.0296 | 3.07 | 103x |
| `kidscore_momhs` | 6.22x | 24.8k | 0.023 | 1.73 | 75.3x |
| `brms_t2_by` | 6.18x | 36.4k | 0.0452 | 4.89 | 108x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 6.14x | 34.3k | 0.152 | 13 | 86.1x |
| `beeguts_guts_sd` | 6.11x | 18.9k | 3.06 | 23.2 | 7.57x |
| `brms_mv_shared_re` | 6.05x | 36.8k | 0.033 | 6.17 | 187x |
| `brms_cumulative_cauchit` | 6.03x | 20.7k | 0.0224 | 2.56 | 114x |
| `brms_re_slope` | 5.98x | 53.4k | 0.0335 | 5.88 | 176x |
| `brms_re_gauss` | 5.98x | 29.1k | 0.0178 | 3.46 | 195x |
| `brms_gp_by_approx` | 5.87x | 37.2k | 0.0334 | 5.01 | 150x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.84x | 23.8k | 0.0757 | 2.61 | 34.4x |
| `brms_mmc` | 5.81x | 35.4k | 0.0356 | 6.06 | 170x |
| `brms_me2_nomecor` | 5.76x | 50.4k | 0.0405 | 3.41 | 84.2x |
| `ch09_mp` | 5.75x | 38.9k | 0.00824 | 1.16 | 141x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.72x | 17.3k | 0.00973 | 2.27 | 233x |
| `brms_dist_sigma` | 5.68x | 10.7k | 0.0136 | 2.68 | 197x |
| `hbayesdm_gng_m4` | 5.67x | 67.7k | 4.7 | 33.2 | 7.07x |
| `brms_hurdle_pois` | 5.67x | 10.4k | 0.0189 | 2.22 | 117x |
| `seeds_centered_model` | 5.66x | 41.5k | 0.0253 | 2.75 | 109x |
| `brms_dist_sigma_re` | 5.65x | 29.4k | 0.0238 | 3.83 | 161x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.63x | 1.03M | 3.9 | 25.5 | 6.55x |
| `brms_gr_by` | 5.62x | 33.2k | 0.0203 | 3.85 | 189x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.58x | 192k | 9.75 | 74.7 | 7.67x |
| `brms_cox_cens` | 5.57x | 22.1k | 0.0227 | 4.03 | 178x |
| `brms_gauss_re` | 5.55x | 41.3k | 0.0453 | 3.95 | 87.2x |
| `aalto_lin_std` | 5.54x | 11k | 0.00979 | 2.28 | 233x |
| `GLM_Binomial_model` | 5.51x | 13.3k | 0.0122 | 2.3 | 188x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.51x | 163k | 8.45 | 65.7 | 7.77x |
| `brms_arma` | 5.46x | 42.2k | 0.0428 | 3.36 | 78.6x |
| `dogs_log` | 5.46x | 12.1k | 0.109 | 2.72 | 25x |
| `brms_mixture` | 5.42x | 303k | 0.39 | 5.72 | 14.7x |
| `ch15_m15_1` | 5.4x | 30.7k | 0.0181 | 2.21 | 122x |
| `ch15_m15_5` | 5.37x | 21.5k | 0.0158 | 2.23 | 141x |
| `brms_mixture_theta` | 5.35x | 80.4k | 0.142 | 4.08 | 28.7x |
| `aalto_lin` | 5.34x | 18.2k | 0.00995 | 2.04 | 205x |
| `cm_logstudent` | 5.31x | 2.02M | 9.77 | 55.2 | 5.65x |
| `ldaK2` | 5.28x | 19.8k | 0.443 | 4.91 | 11.1x |
| `brms_index_mi` | 5.25x | 18.6k | 0.0168 | 3.08 | 184x |
| `brms_mi_trunc_lb` | 5.25x | 37.9k | 0.0571 | 3.51 | 61.5x |
| `examplemodels_sur` | 5.24x | 30.2k | 0.137 | 4.81 | 35.2x |
| `extra_hurdle_poisson` | 5.18x | 8.4k | 0.0104 | 1.47 | 142x |
| `brms_re_negbin` | 5.15x | 30.3k | 0.0274 | 3.68 | 134x |
| `brms_gr_student` | 5.13x | 52.2k | 0.03 | 4.14 | 138x |
| `brms_cumulative_probit` | 5.08x | 13.7k | 0.0236 | 2.63 | 111x |
| `ch15_m15_6` | 5.08x | 15.6k | 0.011 | 1.92 | 175x |
| `brms_gev` | 5.07x | 12.2k | 0.0236 | 2.68 | 114x |
| `stanguide_copula` | 4.93x | 13.5k | 0.0786 | 4.19 | 53.3x |
| `brms_hurdle_cumulative` | 4.89x | 11.2k | 0.0271 | 3.06 | 113x |
| `brms_negbin_re` | 4.89x | 66.7k | 0.187 | 4.8 | 25.7x |
| `radon_county` | 4.85x | 48.8k | 1.04 | 6 | 5.79x |
| `brms_ar` | 4.85x | 10.4k | 0.0167 | 3.12 | 187x |
| `ch15_m15_2` | 4.83x | 32.4k | 0.026 | 2.48 | 95.7x |
| `brms_cox` | 4.76x | 30.6k | 0.0257 | 3.08 | 120x |
| `seeds_model` | 4.71x | 38.4k | 0.0237 | 2.49 | 105x |
| `brms_nlf` | 4.71x | 9.42k | 0.0151 | 2.82 | 187x |
| `seeds_stanified_model` | 4.7x | 42.2k | 0.0244 | 2.41 | 98.7x |
| `ch13_m13_7` | 4.7x | 19.9k | 0.00902 | 1.18 | 131x |
| `brms_categorical_re` | 4.62x | 34.6k | 0.0671 | 4.63 | 68.9x |
| `brms_multinomial` | 4.62x | 12.9k | 0.0396 | 3.03 | 76.3x |
| `brms_sar` | 4.58x | 10.9k | 0.0312 | 3 | 96.3x |
| `ch13_m13_4nc` | 4.57x | 75.5k | 0.4 | 4.06 | 10.2x |
| `kilpisjarvi` | 4.56x | 1.12M | 0.182 | 2.33 | 12.8x |
| `ch14_m14_1` | 4.56x | 37.6k | 0.0693 | 6.7 | 96.7x |
| `brms_me2` | 4.55x | 71.6k | 0.08 | 5.99 | 74.8x |
| `rstanarm_polr` | 4.54x | 15.2k | 0.0385 | 4.92 | 128x |
| `brms_zoi_beta` | 4.48x | 12.1k | 0.0289 | 2.57 | 88.7x |
| `GLMM1_model` | 4.48x | 32.8k | 0.246 | 3.3 | 13.4x |
| `brms_re_bern` | 4.47x | 27.4k | 0.0201 | 3.54 | 176x |
| `brms_zi_beta` | 4.43x | 10.2k | 0.0268 | 2.53 | 94.3x |
| `brms_hurdle_negbin` | 4.38x | 15.2k | 0.0445 | 2.39 | 53.7x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 4.32x | 33.5k | 0.588 | 14.6 | 24.9x |
| `brms_sar_error` | 4.31x | 11.4k | 0.0341 | 3.06 | 89.6x |
| `brms_cens` | 4.3x | 10.8k | 0.0184 | 3.17 | 173x |
| `brms_cumulative` | 4.3x | 9.89k | 0.0595 | 2.82 | 47.4x |
| `logmesquite_logvolume` | 4.29x | 12.4k | 0.00996 | 1.8 | 181x |
| `ldaK5` | 4.28x | 1.76M | 2.5e+03 | 1.07e+04 | 4.28x |
| `hmm_gaussian` | 4.23x | 63.9k | 4.34 | 22 | 5.06x |
| `brms_gp_by_gr` | 4.23x | 59.6k | 0.161 | 8.67 | 53.8x |
| `cm_geg` | 4.23x | 54k | 0.865 | 6.51 | 7.53x |
| `ch14_m14_10` | 4.22x | 11.2k | 1.25 | 8.4 | 6.71x |
| `brms_negbin_fixed` | 4.22x | 19.4k | 0.0533 | 2.59 | 48.7x |
| `brms_sratio_cs` | 4.18x | 20.4k | 0.512 | 5.98 | 11.7x |
| `brms_rate` | 4.17x | 7.8k | 0.0115 | 2.46 | 213x |
| `ch15_m15_3` | 4.11x | 7.74k | 0.0673 | 1.75 | 26.1x |
| `aalto_grp_aov` | 4.11x | 12.5k | 0.00924 | 2.03 | 220x |
| `brms_ma` | 4.1x | 11.1k | 0.0189 | 3.14 | 166x |
| `aalto_grp_prior_mean` | 4.09x | 19.3k | 0.0107 | 2.14 | 201x |
| `Mh_model` | 4.08x | 53.8k | 0.522 | 4.36 | 8.35x |
| `ch09_m9_1` | 4.03x | 11.3k | 0.0161 | 2.04 | 127x |
| `eight_schools_centered` | 4.03x | 32.4k | 0.0114 | 1.92 | 168x |
| `ch15_m15_4` | 4.02x | 8.81k | 0.0632 | 1.74 | 27.6x |
| `ch14_m14_9` | 4.02x | 12.5k | 1.38 | 8.68 | 6.3x |
| `ch09_m9_1_chains4` | 4x | 11.3k | 0.0161 | 2.04 | 127x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.99x | 1.45M | 2.23 | 11.5 | 5.13x |
| `ch14_m14_3` | 3.98x | 65.2k | 0.367 | 6.67 | 18.2x |
| `rstanarm_glmer_bernoulli` | 3.97x | 57.3k | 0.277 | 15.4 | 55.7x |
| `hbayesdm_prl_rp` | 3.97x | 49.6k | 2.68 | 14.2 | 5.29x |
| `hierarchical_gp` | 3.96x | 352k | 3.94 | 24.4 | 6.19x |
| `bayesdfa_dfa_gp` | 3.94x | 86.1k | 0.237 | 32.5 | 137x |
| `nn_rbm1bJ100` † | 3.93x | 5k | 603 | 2.37e+03 | 3.92x |
| `brms_cratio_cs` | 3.92x | 13.7k | 0.367 | 5.02 | 13.7x |
| `Mth_model` | 3.9x | 33.9k | 0.888 | 6.83 | 7.69x |
| `brms_pois_trunc_ub` | 3.89x | 21.9k | 0.155 | 2.89 | 18.6x |
| `ch14_m14_11` | 3.89x | 12.7k | 2.21 | 11.7 | 5.31x |
| `covid19imperial_v2` | 3.85x | 473k | 44.8 | 178 | 3.99x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.82x | 33.7k | 0.227 | 4.9 | 21.6x |
| `covid19imperial_v3` | 3.81x | 473k | 45.1 | 179 | 3.97x |
| `brms_mi_nhanes` | 3.81x | 312k | 0.165 | 4.15 | 25.2x |
| `ch09_m9_2` | 3.81x | 46.7k | 0.00971 | 1.41 | 145x |
| `examplemodels_kidney` | 3.81x | 183k | 0.468 | 4.6 | 9.82x |
| `blr` | 3.8x | 32.4k | 0.0167 | 2.14 | 128x |
| `ctsem_ctsm_post4_100` | 3.78x | 616k | 7.16e+03 | 2.72e+04 | 3.79x |
| `ch11_m_pois` | 3.73x | 6.85k | 0.0088 | 1.4 | 159x |
| `brms_pois_trunc_both` | 3.72x | 21.9k | 0.203 | 3.28 | 16.2x |
| `brms_gp_expquad` | 3.7x | 52.4k | 0.229 | 7.38 | 32.2x |
| `lsat_model` | 3.67x | 40.8k | 1.07 | 6.43 | 6x |
| `bym2_offset_only` | 3.66x | 202k | 6.06 | 25.4 | 4.2x |
| `brms_poisson` | 3.64x | 9.85k | 0.0108 | 1.91 | 178x |
| `sir` | 3.64x | 127k | 8.88 | 35.2 | 3.96x |
| `soil_incubation` | 3.62x | 203k | 2.62 | 11.5 | 4.39x |
| `Survey_model` | 3.61x | 11.1k | 0.211 | 2.64 | 12.5x |
| `ch14_m14_7` | 3.6x | 143k | 1.35 | 13.4 | 9.94x |
| `Mtbh_model` | 3.59x | 34.3k | 0.456 | 5.81 | 12.7x |
| `cm_bisa` | 3.57x | 27.9k | 0.374 | 4.43 | 11.8x |
| `ch16_m16_4` | 3.57x | 35.3k | 0.0632 | 2.03 | 32.1x |
| `ch11_m11_9` | 3.56x | 5.08k | 0.00901 | 1.49 | 165x |
| `brms_cens_interval` | 3.56x | 8.94k | 0.0212 | 2.61 | 123x |
| `cm_exwald` | 3.56x | 68k | 2.57 | 12.4 | 4.81x |
| `brms_gamma` | 3.53x | 9.45k | 0.0137 | 2.6 | 190x |
| `dogs_nonhierarchical` | 3.53x | 56.4k | 0.703 | 8.83 | 12.6x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.53x | 63.3k | 1.85 | 13.8 | 7.48x |
| `stanguide_cjs_history` | 3.51x | 60.8k | 0.0162 | 1.86 | 115x |
| `ch11_m11_5` | 3.51x | 29.3k | 0.133 | 2.48 | 18.7x |
| `bayesdfa_dfa` | 3.48x | 171k | 0.186 | 32.2 | 173x |
| `ch15_m15_7` | 3.48x | 28k | 0.114 | 7.08 | 62.1x |
| `accel_gp` | 3.47x | 1.5M | 4.01 | 18.6 | 4.64x |
| `brms_sratio` | 3.46x | 10.4k | 0.235 | 3.23 | 13.7x |
| `brms_cumulative_cs` | 3.45x | 22.3k | 0.409 | 5.01 | 12.2x |
| `ch09_m9_3` | 3.41x | 10.8k | 0.00818 | 1.41 | 172x |
| `aalto_binomb` | 3.41x | 5.61k | 0.00762 | 1.28 | 168x |
| `ch13_m13_4` | 3.39x | 34.4k | 0.163 | 2.92 | 18x |
| `ch13_m13_4b` | 3.39x | 34.4k | 0.164 | 2.79 | 17x |
| `ch13_m13_6` | 3.38x | 36.1k | 0.17 | 2.94 | 17.3x |
| `cm_lba2` | 3.38x | 140k | 6 | 23.8 | 3.97x |
| `iohmm_reg` | 3.38x | 462k | 47.8 | 166 | 3.47x |
| `brms_cratio` | 3.38x | 10.4k | 0.227 | 3.17 | 13.9x |
| `brms_sratio_plain` | 3.35x | 15.4k | 0.344 | 3.72 | 10.8x |
| `rmsb_ormcon_logistic` | 3.33x | 30.8k | 1.37 | 14 | 10.2x |
| `brms_shifted_lognormal` | 3.33x | 15.1k | 0.0176 | 2.79 | 158x |
| `bmgarch_ccc` | 3.32x | 62.2k | 3.01 | 23.8 | 7.9x |
| `aalto_grp_prior_mean_var` | 3.31x | 59.3k | 0.0224 | 3.03 | 135x |
| `ch14_m14_8nc` | 3.29x | 263k | 0.307 | 5.99 | 19.5x |
| `rmsb_ormcon_probit` | 3.29x | 31.9k | 1.8 | 15.4 | 8.54x |
| `gp_pois_regr` | 3.28x | 396k | 0.354 | 6.2 | 17.5x |
| `brms_unstr` | 3.28x | 46.4k | 0.104 | 6.76 | 64.8x |
| `brms_student` | 3.27x | 12.7k | 0.0164 | 2.71 | 165x |
| `hier_2pl` | 3.25x | 59.4k | 8.11 | 32.5 | 4x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.24x | 244k | 0.527 | 4.31 | 8.18x |
| `accel_splines` | 3.24x | 1.86M | 5.66 | 21.5 | 3.8x |
| `ch14_m14_2` | 3.23x | 135k | 1.01 | 9.82 | 9.68x |
| `ch13_m13_5` | 3.21x | 18.9k | 0.0811 | 2.45 | 30.3x |
| `pilots` | 3.2x | 551k | 0.171 | 2.68 | 15.7x |
| `lotka_volterra` | 3.2x | 75.1k | 1.45 | 7.82 | 5.4x |
| `prophet` | 3.2x | 1.66M | 38.3 | 125 | 3.27x |
| `surgical_model` | 3.19x | 22.2k | 0.0142 | 2.23 | 157x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.17x | 887k | 2.17 | 9.92 | 4.58x |
| `cm_gamma` | 3.17x | 2.01M | 22.5 | 72.7 | 3.24x |
| `cm_choco` | 3.15x | 15.1k | 0.384 | 4.8 | 12.5x |
| `ch11_m11_4` | 3.13x | 16.5k | 0.0705 | 2.16 | 30.7x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3.11x | 27.9k | 0.138 | 3.83 | 27.9x |
| `wells_dist` | 3.11x | 26.5k | 0.365 | 2.81 | 7.68x |
| `cm_logweibull` | 3.07x | 90.4k | 1.11 | 6.49 | 5.86x |
| `ch13_m13_1` | 3.06x | 18.5k | 0.0171 | 1.92 | 113x |
| `ch13_m13_2` | 3.05x | 22.9k | 0.0209 | 2.11 | 101x |
| `cm_loggamma` | 3.05x | 226k | 4.18 | 16 | 3.82x |
| `irt_2pl` | 3.02x | 61.4k | 0.735 | 5.14 | 7x |
| `cm_lba1` | 3.01x | 145k | 4.41 | 16.7 | 3.78x |
| `hmm_drive_1` | 3x | 39.6k | 2.09 | 10.1 | 4.85x |
| `brms_mi_lognormal` | 2.96x | 14.8k | 0.0212 | 3.47 | 164x |
| `arma11` | 2.9x | 11.2k | 0.0309 | 1.97 | 63.7x |
| `GLMM_Poisson_model` | 2.89x | 75.6k | 0.0541 | 3.02 | 55.8x |
| `stanguide_changepoint` | 2.86x | 7.05k | 0.633 | 3.89 | 6.15x |
| `brms_frechet` | 2.86x | 33.2k | 0.0445 | 2.9 | 65.3x |
| `nn_rbm1bJ10` | 2.85x | 2.03M | 141 | 404 | 2.87x |
| `brms_mi` | 2.83x | 15.1k | 0.0159 | 2.72 | 171x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.82x | 47.5k | 4.77 | 17 | 3.56x |
| `ch11_m11_10` | 2.82x | 10.7k | 0.0121 | 2.24 | 186x |
| `brms_trunc` | 2.82x | 27.2k | 0.0778 | 2.59 | 33.3x |
| `ch13_m13_3` | 2.78x | 27.8k | 0.0257 | 2.02 | 78.3x |
| `hdbayes_lm_npp` | 2.77x | 88.7k | 0.089 | 6.49 | 72.8x |
| `brms_gp` | 2.77x | 47.3k | 0.433 | 7.17 | 16.5x |
| `brms_weights_trunc` | 2.76x | 25.1k | 0.0774 | 2.65 | 34.2x |
| `brms_weibull` | 2.74x | 10.3k | 0.0204 | 2.76 | 135x |
| `diamonds` | 2.73x | 1.51M | 18.4 | 52.6 | 2.86x |
| `cm_lognormal` | 2.72x | 68k | 1.99 | 8.65 | 4.34x |
| `cm_lnr` | 2.72x | 41.9k | 3.33 | 12.8 | 3.83x |
| `examplemodels_stagnant2` | 2.7x | 56.7k | 0.0278 | 2.05 | 73.9x |
| `logistic_regression_rhs` | 2.7x | 137k | 5.49 | 18.2 | 3.32x |
| `cm_invgaussian` | 2.7x | 68.7k | 255 | 694 | 2.73x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.68x | 71.2k | 11 | 34.4 | 3.12x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.67x | 99.2k | 0.866 | 4.72 | 5.45x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.67x | 87.8k | 1.66 | 17.4 | 10.5x |
| `brms_ar_cov` | 2.66x | 11.2k | 0.0385 | 6.2 | 161x |
| `cm_weibull` | 2.66x | 2.03M | 23.9 | 66.9 | 2.8x |
| `brms_cosy` | 2.66x | 14.7k | 0.043 | 5.53 | 129x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.65x | 51k | 0.0354 | 2.82 | 79.5x |
| `bones_model` | 2.63x | 14.7k | 0.315 | 3.28 | 10.4x |
| `losscurve_sislob` | 2.63x | 21.3k | 0.0308 | 3.18 | 103x |
| `hmm_example` | 2.63x | 25.1k | 0.279 | 3.87 | 13.8x |
| `aalto_lin_std_t` | 2.61x | 13k | 0.0122 | 2.52 | 207x |
| `hbayesdm_igt_pvl_delta` | 2.6x | 112k | 2.27 | 9.89 | 4.36x |
| `brms_cumulative_cloglog` | 2.6x | 20.3k | 0.0356 | 2.53 | 71.1x |
| `hmm_drive_0` | 2.58x | 24.5k | 1.35 | 7.46 | 5.51x |
| `dugongs_model` | 2.57x | 33.4k | 0.0235 | 2.01 | 85.7x |
| `brms_categorical` | 2.57x | 11k | 0.0146 | 3.17 | 217x |
| `2pl_latent_reg_irt` | 2.56x | 51.2k | 2.86 | 12.6 | 4.42x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.55x | 27.3k | 0.0519 | 2.35 | 45.3x |
| `gp_regr` | 2.54x | 8.82k | 0.0206 | 4.79 | 233x |
| `GLM_Poisson_model` | 2.54x | 29.5k | 0.0212 | 2.31 | 109x |
| `brms_mv_norescor` | 2.47x | 11.6k | 0.0135 | 2.3 | 171x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.47x | 30.9k | 0.283 | 4.24 | 15x |
| `Mb_model` | 2.46x | 11k | 0.25 | 2.83 | 11.3x |
| `ch11_m11_8` | 2.44x | 50.9k | 0.0203 | 1.89 | 93.4x |
| `examplemodels_mr_ss` | 2.44x | 9.59k | 2.31 | 7.74 | 3.34x |
| `cm_rdm` | 2.41x | 67.7k | 6.96 | 20.3 | 2.91x |
| `ch09_m9_5` | 2.4x | 398k | 0.0609 | 1.57 | 25.8x |
| `cm_invgamma` | 2.38x | 79k | 1.16 | 5.89 | 5.06x |
| `brms_mv_subset` | 2.38x | 12.1k | 0.0149 | 2.3 | 155x |
| `ch09_m9_4` | 2.37x | 1.55M | 0.213 | 1.92 | 9.03x |
| `brms_threading` | 2.37x | 11.8k | 0.0127 | 2.22 | 174x |
| `brms_exgaussian` | 2.36x | 25.1k | 0.0318 | 2.8 | 88.2x |
| `ch11_m11_7` | 2.35x | 7.03k | 0.00985 | 1.77 | 180x |
| `one_comp_mm_elim_abs` | 2.34x | 18.9k | 3.78 | 11 | 2.9x |
| `multinma_smoking_re` | 2.3x | 120k | 0.176 | 16.5 | 93.3x |
| `brms_vonmises` | 2.29x | 730k | 0.495 | 3.62 | 7.32x |
| `brms_beta` | 2.29x | 8.99k | 0.0228 | 2.74 | 120x |
| `brms_dirichlet` | 2.24x | 12.6k | 0.0837 | 3.37 | 40.3x |
| `Rate_5_model` | 2.24x | 5.33k | 0.00828 | 1.38 | 167x |
| `Rate_3_model` | 2.24x | 5.2k | 0.00836 | 1.28 | 153x |
| `cm_lnr_bench` | 2.23x | 40.1k | 7.44 | 20.6 | 2.77x |
| `brms_gaussian` | 2.19x | 10.9k | 0.012 | 2.11 | 175x |
| `rstanarm_glmer_nb_count` | 2.18x | 221k | 1.07 | 17.7 | 16.6x |
| `brms_custom_vint` | 2.17x | 10.5k | 0.0381 | 2.41 | 63.3x |
| `brms_bernoulli` | 2.16x | 8.63k | 0.0107 | 2.07 | 194x |
| `cm_betagate` | 2.15x | 11.8k | 0.319 | 3.7 | 11.6x |
| `aalto_gpareto` | 2.14x | 9.37k | 0.0112 | 1.81 | 161x |
| `wells_dae_model` | 2.12x | 24.2k | 0.249 | 2.56 | 10.3x |
| `wells_interaction_model` | 2.12x | 32.1k | 0.328 | 2.71 | 8.27x |
| `brms_skewnormal` | 2.11x | 15.5k | 0.0287 | 2.85 | 99.4x |
| `aalto_binom2` | 2.11x | 7.7k | 0.00908 | 1.39 | 153x |
| `kronecker_gp` | 2.11x | 2M | 220 | 470 | 2.14x |
| `ch14_m14_8` | 2.08x | 204k | 0.341 | 4.38 | 12.8x |
| `wells_daae_c_model` | 2.07x | 17.6k | 0.193 | 2.58 | 13.4x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.07x | 11.2k | 0.12 | 2.36 | 19.7x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.04x | 21.6k | 2.38 | 7.24 | 3.05x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 2.03x | 334k | 26.9 | 60.8 | 2.26x |
| `cm_invweibull` | 2.02x | 87.1k | 1.59 | 6.34 | 3.99x |
| `Rate_1_model` | 2.02x | 4.69k | 0.00792 | 1.25 | 158x |
| `wells_dist100ars_model` | 2.01x | 19.1k | 0.189 | 2.4 | 12.7x |
| `wells_dae_inter_model` | 2.01x | 12.8k | 0.149 | 2.45 | 16.4x |
| `wells_dist100_model` | 1.99x | 11.5k | 0.112 | 2.19 | 19.6x |
| `ch11_m11_6` | 1.96x | 16.7k | 0.0173 | 1.98 | 114x |
| `ch12_m12_1` | 1.95x | 11.8k | 0.0176 | 2.21 | 126x |
| `Rate_2_model` | 1.95x | 7.31k | 0.00909 | 1.42 | 156x |
| `aalto_binom` | 1.92x | 5.11k | 0.00818 | 1.25 | 153x |
| `garch11` | 1.92x | 23.3k | 0.112 | 2.08 | 18.7x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.92x | 42.6k | 0.486 | 9.46 | 19.5x |
| `wells_dae_c_model` | 1.91x | 16.5k | 0.18 | 2.51 | 13.9x |
| `brms_discrete_weibull` | 1.91x | 31.8k | 0.0748 | 2.41 | 32.2x |
| `stanguide_ode_adjoint` | 1.87x | 23.4k | 3.37 | 9.58 | 2.84x |
| `brms_beta_binomial` | 1.85x | 10.4k | 0.0406 | 2.6 | 64.1x |
| `ch11_m11_11` | 1.85x | 143k | 0.0618 | 2.67 | 43.2x |
| `Rate_4_model` | 1.83x | 8.3k | 0.00925 | 1.39 | 151x |
| `aalto_bern` | 1.78x | 5.11k | 0.00844 | 1.44 | 170x |
| `brms_negbinomial` | 1.75x | 1.49M | 1.28 | 4.44 | 3.47x |
| `examplemodels_ssm` | 1.71x | 186k | 0.105 | 2.32 | 22.2x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0567 | 3.14 | 55.4x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `fb19daadb88a368e` (2026-12-28).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Not measured

- `casestudies_birthdays_hsgp`: failed; casestudies_birthdays_hsgp/cmdstan-build: failed (event 22)
- `casestudies_gumbel_copula`: failed; casestudies_gumbel_copula/cmdstan-build: failed (event 23)
- `casestudies_mixedsolver_twocpt`: failed; casestudies_mixedsolver_twocpt/cmdstan-build: failed (event 24)
- `casestudies_mvgam_beta_var`: failed; casestudies_mvgam_beta_var/cmdstan-build: failed (event 25)
- `casestudies_scr_marginalized`: failed; casestudies_scr_marginalized/cmdstan-build: failed (event 26)
- `casestudies_splines_b_spline`: failed; casestudies_splines_b_spline/cmdstan-build: failed (event 27)
- `casestudies_stanecon_joint_iv`: failed; casestudies_stanecon_joint_iv/cmdstan-build: failed (event 28)
- `examplemodels_bym2_islands`: failed; examplemodels_bym2_islands/cmdstan-build: failed (event 29)
- `examplemodels_planetary_motion`: failed; examplemodels_planetary_motion/cmdstan-build: failed (event 30)
- `examplemodels_reduce_sum_redcard`: failed; examplemodels_reduce_sum_redcard/cmdstan-build: failed (event 31)
- `examplemodels_sir_negbin`: failed; examplemodels_sir_negbin/cmdstan-build: failed (event 32)
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 4.00x faster in Stanli than in CmdStan, against 4.43x for default CmdStan. The speedup changes by more than 10% on 140 of 357 models: it shrinks on 132 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 34.1x | 8.31x |
| `brms_nonlinear` | 8.76x | 3.6x |
| `dogs` | 12.5x | 5.57x |
| `blr` | 3.8x | 1.81x |
| `logistic_regression_rhs` | 2.7x | 1.3x |
| `brms_nl_noloop` | 7.39x | 3.57x |
| `election88_full` | 6.28x | 3.04x |
| `ch14_m14_5` | 13.2x | 6.45x |
| `ch14_m14_4x` | 9.93x | 5.18x |
| `brms_dist_sigma` | 5.68x | 3.05x |
<!--/gen-->

<a id="how-we-measure"></a>

## Appendix: how we measure

Both engines evaluate the same model and data at the same unconstrained
parameter vectors. They use the sampling log density (`propto=true`) with the
Jacobian adjustment.

Each model has ten evaluation points and a gradient count. Both come from one
reference run per model. The reference run uses Stanli's NUTS sampler on the
real data with one chain, seed 1, 1,000 warmup iterations, 1,000 draws and
default adaptation, and it saves the warmup iterations. The run records
`n_leapfrog__` for every iteration, and each leapfrog step is one gradient.
The gradient count is the total over warmup and sampling. The file also
records the divergent and maximum-treedepth iterations.

The ten points are iterations of that run. They are chosen by systematic
selection over the cumulative gradient count of warmup and sampling together.
Iteration `i` is chosen for point `k` (0 to 9) when it is the first iteration
whose cumulative count reaches `(k + 0.5) / 10` of the total. So the parts of
the run where the sampler spends more gradients get more points. The sampler
already reports unconstrained draws, and the points are those values
unchanged.

A few models cannot start from random inits in (-2, 2), with Stanli or with
CmdStan. `tools/gen_benchmark_points.py` lists these models in `INIT_RADIUS`
with a smaller radius, and the model's entry records the radius that its run
used. `examplemodels_probit_multi_good` starts from (-0.5, 0.5): from wider
inits, `Phi` rounds to 0 or 1, `inv_Phi` then returns an infinity, and CmdStan
rejects 100 of 100 inits.

A model uses fixed points instead if the reference run fails, runs past its
time limit, or selects a point with a non-finite density or gradient. The
default limit is 30 minutes. In point 0 of the fixed points, coordinate `i` is
`0.1 + 0.05 * (i % 7) - 0.15 * (i % 3)`. For points 1 to 9, each coordinate
is drawn uniformly from (-2, 2) by a fixed integer generator, seeded from the
point and coordinate. The vectors, the counts and the reason for each
fallback are in
[`benchmark-points.json.gz`](internal/artifacts/benchmark-points.json.gz).
Both engines read the same vectors. The tables mark fallback models with †.

`ctsem_ctsm_post4_100` was run with an 8-hour limit, and its run took about
3.6 hours. It needs its posterior points because it fails the numerical check
at the fixed points. There Stanli and CmdStan differ by 1.4e-9, and each
engine's result changes by up to 3.0e-9 when the inputs change by 1 ULP. At
its posterior points the two engines agree to 9e-12.

`cm_ddm`, `ctsem_ctsm_400` and `ldaK5` were run with a 4-hour limit; their runs
took about 1.7, 1.5 and 1.1 hours. `nn_rbm1bJ100` did not finish within
4 hours, so it still uses the fixed points.

Each entry also records the Stanli build id and C ABI version of the library
that ran its reference run. These two values are provenance and nothing
compares them with the build under test. The file mixes builds on purpose:
`tools/gen_benchmark_points.py --missing` runs only new or changed models with
the current build and keeps every other entry. The ABI version counts changes
to the C function signatures, and the points are plain lists of doubles that
every build reads the same way, so an entry stays usable after the ABI number
moves. What can make an entry wrong is a changed model source or data, which
the loader rejects through the two hashes, or a changed number of parameters,
which the timing drivers reject. A newer sampler would draw different points
and take a somewhat different number of gradients. That moves the total
sampling estimate for the model. It does not move the gradient comparison,
because both engines evaluate the same points. Rerun a model's reference run
with `--models` when a change to NUTS or adaptation should move its count.

### Gradient time

Each engine builds its model and evaluates every point once outside the
timed window. It then warms up for at least 20 ms at the first finite point.
At each finite point it calibrates a batch size, then measures batches of
gradients for at least 40 ms. The gradient time of a process is the mean of
its per-point times. Each process spends about 0.45 s measuring.

Each measurement runs in a fresh process, and only one engine runs at a time.
There are six pairs of processes, which alternate the order (Stanli first,
then CmdStan first). Each pair gives a ratio of CmdStan's mean to Stanli's
mean. The reported speedup is the median of the six ratios, so a value above
1x means that Stanli is faster.

The artifacts also keep the median absolute deviation (MAD) of the ratios and
of each engine's mean latency. Check the MAD before you trust a small
difference. Both drivers use the same timer,
[`benchmark_timer.hpp`](../tools/benchmark_timer.hpp).

### Numerical gate

For a pair to count, the two engines must agree at every point on the log
density and on every gradient component. They agree when the scaled error
`abs(a-b) / max(abs(a), abs(b), 1) <= 1e-9`. Because both drivers evaluate the
proportional log density (`propto = true`), automatic `Stage::Data` constant
pruning can drop data-only normalizing constants that Stan Math keeps; when
gradients agree and at least two retained points have distinct reference log
densities, the harness also accepts pairs whose within-engine pairwise log
density differences `a_j - a_i` vs `b_j - b_i` agree within the same limit and
records `lp_comparison: "pairwise_differences"` (instead of `"direct"`) on the
pair check result.

The models below have their own gate. For some, the harness compares only
the log density, because CmdStan's gradient is no reference for them. Some
have a larger limit, about 4x the largest difference that we measured
between the engines. The table is in
[`numerical_gates.py`](../tools/numerical_gates.py).

<!--gen:benchmark_gates-->
| Model | Checked | Limit | Why |
| --- | --- | ---: | --- |
| `brms_gp` | log density and gradient | 1.5e-6 | cholesky_decompose of a jittered exp-quad covariance whose smallest pivot is 1.1e-12: factoring with Accelerate dpotrf instead of Eigen LLT shifts d/d(lscale) by up to 2.31e-7 across the 10 benchmark points while lp agrees to 2.77e-14 (moving the GP covariates by 1 ULP on arm64 moves the latent-GP gradients by up to 1.9e-7, and against a 60-digit mpmath reference both CmdStan and stanli carry ~3e-9 to 2e-8 gradient error) |
| `brms_gp_by_gr` | log density and gradient | 1.5e-6 | cholesky_decompose of five jittered exp-quad covariances whose smallest pivot is 1.8e-12: a 1-2 ULP shift in exp_tab_vec moves the latent-GP gradient by up to 7.45e-9 across the 10 benchmark points, over 200x below ILL_CONDITIONED_GATE |
| `brms_gp_expquad` | log density and gradient | 1.5e-6 | cholesky_decompose of a jittered exp-quad covariance whose smallest pivot is 3.7e-12: a 1-2 ULP shift in exp_tab_vec moves the latent-GP gradient by up to 1.14e-8 across the 10 benchmark points, over 130x below ILL_CONDITIONED_GATE |
| `cm_ddm` | log density | 0.00016 | wiener_lpdf with sw and st0 at precision 1e-3 is an adaptive integral, which stanli stops within its tolerance where CmdStan runs it to its evaluation cap (see the mismatch). Over the 10 posterior benchmark points (lp around -20 to -25), the log density agrees to 3.84e-5 (scaled, point 7; 1.59e-5 at point 0, 2.13e-5 at point 6), and the limit is 4x that; gradients through the partial of sw differ by order 1 wherever st0 > y - t0, where CmdStan's is wrong |
| `epinow2_estimate_secondary` | log density and gradient | 2e-7 | at points 3 and 7 the reporting overdispersion parameter gives phi = 7.17e6 and 6.28e6 in neg_binomial_2_lpmf, where d(phi)/d(theta[3]) = -2*phi (~ -1.4e7) amplifies 1-ULP digamma/log differences to ~1e-7: against a 60-digit mpmath reference, stanli's grad[3] error is 2.29e-7 at pt 3 and 2.41e-8 at pt 7 vs CmdStan's 2.81e-7 and 1.01e-7 (stanli is strictly closer at both points; lp agrees to 4.1e-14 and grad[0..2] to 5.4e-13) |
| `examplemodels_gp_fit_multi_output` | log density | 3e-7 | it factors a covariance with condition number 5.6e10: after a 1-ULP nudge of the inputs, CmdStan's gradient moves by up to 3.9e-5 and its log density by up to 1.6e-8, and stanli's log density moves by up to 7.2e-8; stanli and CmdStan differ by up to 2.3e-5 in the gradient and 7.7e-8 in the log density |
| `kronecker_gp` | log density | 1e-9 | eigenvectors_sym of a covariance with eigenvalue gaps near 1e-17: against a 160-digit reference CmdStan's d/d var1 is -27.2 where the truth is -11.44 |
| `nn_rbm1bJ100` | log density and gradient | 1e-8 | at the fixed points each gradient entry is a sum over 60,000 rows that cancel: after a 1-ULP nudge of the inputs, CmdStan's gradient moves by up to 2.1e-9, and stanli and CmdStan differ by up to 2.2e-9 |
| `stanguide_ode_adjoint` | log density | 1e-9 | the adjoint ODE solve runs at the guide's 1e-6 tolerances (MISMATCH_OUTPUTS in tools/verify_refs.py), so gradient entries 1, 2 and 5 differ from CmdStan by up to 4.0e-5; the log density agrees to 1e-14 |
<!--/gen-->

If a point is non-finite in both engines, the harness drops the point and
records it. The mean then covers the remaining points. There is no accepted
pair if a point is non-finite in only one engine, if the widths are unequal,
or if a command fails. A model with no point that is finite in both engines
also has no accepted pair. All six pairs must keep the same points.

The harness applies this check while it runs. The published records keep each
point's timing and scaled error. They do not keep the density and gradient
values. The independent
[three-point corpus replay](../TESTING.md#comparison-with-cmdstan-on-complete-models)
checks correctness separately.

### Setup

Stanli setup is the time for the compiler process that turns source into
MIR, plus the time to prepare a bound executor from the MIR and JSON data.
The preparation time is the median of six fresh processes.

CmdStan setup is the time for stanc to translate the model, plus a fresh C++
build of the ordinary model. Common CmdStan dependencies and precompiled
headers are built in advance. CmdStan data loading and model initialization
are not counted, and neither is the build of the gradient driver.

Each compilation phase is timed once per model with normal filesystem caches.
So setup is neither a cold-cache time nor the time of a first fit inside a
Python or R session. CmdStan builds finish before any gradient timing starts.
The timed stanc and make steps run one at a time, with nothing else building.
Only the gradient driver builds run in parallel, `--build-jobs` at a time, and
their time is not published.

If a model's CmdStan inputs match an earlier build, the harness reuses that
build's stanc and make durations from the [build cache](#reproduction). The
record marks the event `cached` and names the run that measured it.

### Total sampling estimate

For each engine, the estimate is its setup time plus the model's gradient
count from the reference run, times its warm gradient time. The warm gradient
time is the mean over the ten points. Both engines use the same count.

The benchmark itself runs no sampler, so adaptation, tree building, generated
quantities and CSV output are left out. The count comes from Stanli's sampler.
The estimate assumes that CmdStan's sampler would take about as many
gradients on the same model.

A fallback model uses 5,000 gradients. If a setup component is missing, the
estimate is left blank and the gradient result is kept.

### CmdStan on macOS

On macOS, CmdStan's makefile links TBB's malloc replacement
(`tbbmalloc_proxy`) into every model. The benchmark's CmdStan driver links
only `tbb`, as CmdStan does on Linux. On models that allocate a lot of memory,
this makes CmdStan faster than a default Mac build. In a spot check, the
default build was 1.7x slower on `ch12_m12_4` and 1.5x slower on
`gpcm_latent_reg_irt`.

### Loop-vectorization comparison

The stock pinned stanc3 leaves loop vectorization off at `--O1`. The
comparison turns on that one setting and runs the resulting compiler with
`--O1`. So CmdStan gets both the O1 optimizations and loop vectorization. This
does not test loop vectorization alone, and it is not `--Oexperimental`.

The Stanli timings come from the default run. The CmdStan timings are reused
from earlier runs with the same CmdStan build, toolchain, inputs and
settings; models added after those runs are omitted from this comparison until
their vectorized CmdStan timings are collected. Each run checks its own
Stanli gradients against its own CmdStan gradients. The default run's Stanli
gradients are not compared with the reused CmdStan gradients. Because the two
sides come from separate runs, the ratio is CmdStan's mean gradient time
divided by Stanli's.

The [compiler provenance](../output/corpus-performance-vectorized/compiler-provenance.json)
records the pinned source, build commands, tool versions and binary hash. The
[enabling patch](../output/corpus-performance-vectorized/stanc-o1vec.patch)
is kept with the [evidence](../output/corpus-performance-vectorized/README.md).
So are the stock and patched MIR for a loop over a scalar normal likelihood.

### Runs

<!--gen:benchmark_runs-->
CmdStan stanc and build times for 404 of 415 models were reused from the build cache and not remeasured. 8 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `GLM_Poisson_model`, `arma11`, `ch09_m9_2`, `kidscore_momhs` are from run `9a3903732c85be3f` (2026-12-28). The rerun was flagged again for `arma11`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 415 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->415<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`ae3b35461ac30611fee0ca8d5c34788eeaa97bee`<!--/gen-->; tracked differences and executable hashes in manifests |
| Default reference compiler | Stock stanc3 v2.40.0 (`STANC3_UPSTREAM_SHA`), no additional flags; Stanli compiles with the seantalts/stanc3 fork (`STANC3_SRC_SHA`) |
| CmdStan | <!--gen:benchmark_cmdstan-->2.40.0, `d3d5df6a22565edbe13edbd4eb40762cc8c5a4d6`<!--/gen--> |
| Stan Math | <!--gen:benchmark_stan_math-->`5252d51d47c1d5e78005fc043ad996fad6dd8da8`<!--/gen--> |
| Host | <!--gen:benchmark_host-->Apple M3 Ultra, macOS-26.6.2-arm64-arm-64bit, 32 logical CPUs, 96 GiB RAM<!--/gen--> |

The sweeps run one at a time on a shared development host with normal
background services. Each command asks for one thread from Stan, OpenMP and
common BLAS libraries.

Build the dependencies and `bench_grad`, then run the default sweep and the
loop-vectorization sweep with separate output paths:

```sh
./tools/dev_setup.sh
cmake --build build-rel --target bench_grad stanli_shared -j 4
python3 tools/gen_benchmark_points.py --lib build-rel/libstanli.dylib --jobs 8
python3 harnesses/corpus_bench.py deps/cmdstan deps/posteriordb \
  build/corpus-current/default.tsv --bench build-rel/bench_grad \
  --corpus all --rounds 6 --warmup-ms 20 --measure-ms 40 --points 10 \
  --gradient-timeout 60 --build-timeout 900
python3 harnesses/corpus_bench.py deps/cmdstan deps/posteriordb \
  build/corpus-current/vectorized.tsv --bench build-rel/bench_grad \
  --corpus all --rounds 6 --warmup-ms 20 --measure-ms 40 --points 10 \
  --gradient-timeout 60 --build-timeout 900 \
  --stanc build/corpus-current/stanc-o1vec-src/_build/default/src/stanc/stanc.exe \
  --stancflags=--O1
```

`--corpus` selects a source collection. `--filter TEXT` keeps the models
whose IDs contain `TEXT`, and `--models NAME,...` keeps exactly the named
models. An unknown name is an error.

`tools/gen_benchmark_points.py` reruns the reference runs and merges the
results into the committed points file. By default it reruns every model.
`--models NAME,...` limits it to the named models, and `--missing` limits it
to models with no entry or with changed source or data. `--jobs` and
`--timeout` set the parallelism and the limit for each model. A rerun of
named models may use a longer limit than the other models used. Use
`libstanli.so` on Linux.

The harness reads the points file by default through `--points-file`. It
rejects a model whose source or data no longer matches the file.

CmdStan binaries are built once and reused from a content-addressed cache,
`$STANLI_BENCH_CACHE` or `~/.cache/stanli/corpus-bench`. `--build-cache DIR`
sets another cache directory, and `--no-build-cache` builds inside the run
directory. `--build-jobs N` (default 8) sets how many gradient driver builds
run at once.

The harness rejects a CmdStan checkout that differs from `deps/pins.env` in
its CmdStan, Stan or Stan Math head, its tracked files or its `bin/stanc`.
`--allow-unpinned-cmdstan` turns off this check, and the manifest records
that you used it.

`--stanc` (alias `--cmdstan-stanc`) and `--stancflags` choose CmdStan's
compiler. Stanli uses `stanli-compile` in
`deps/stanc3/embed/<key>/`. `--resume` requires identical sources, inputs,
binaries and settings. When a command times out, the harness kills its
process group. A timeout never counts as a completed measurement.

Each `OUT.tsv` has a sibling directory, `OUT.tsv.run/`. It holds an immutable
manifest (source, input and executable hashes, machine, threads, compilers,
upstream checkouts and build flags). It also holds the frozen inputs, exact
commands, load averages, logs, raw paired timings and per-point scaled
errors. `OUT.tsv` is derived from these records.

Publish the complete runs, then regenerate the docs and browser catalog:

```sh
python3 tools/publish_corpus_bench.py build/corpus-current/default.tsv \
  output/corpus-performance
V=output/corpus-performance-vectorized
python3 tools/publish_corpus_bench.py build/corpus-current/vectorized.tsv \
  $V/cmdstan-runs/RUN_ID --compiler-evidence build/corpus-current
python3 tools/publish_corpus_bench.py --vectorized $V \
  --stanli-run output/corpus-performance \
  --cmdstan-run $V/cmdstan-runs/RUN_ID [--cmdstan-run ...]
python3 tools/gen_docs.py
python3 tools/gen_web_models.py deps/posteriordb
```

The publisher checks the whole inventory, the raw pairs and the recomputed
estimates. Every recorded scaled error must pass the
[numerical check](#numerical-gate). The publisher never fills a missing cell
from an older run, with one exception.

The exception is the loop-vectorization comparison. If CmdStan, its toolchain
and the patched stanc3 are unchanged, you can skip the vectorized sweep. List
the existing runs under `cmdstan-runs/`, and time only the models that they
lack with `--filter MODEL`. A later `--cmdstan-run` takes precedence for the
models that it contains. `publish_corpus_bench.py --vectorized` records in
`combined.json` which run supplied each model. The renderer checks the
inputs, settings, toolchain and compiler hash again.

A default run can also replace the models whose timings are not trustworthy.
`tools/loaded_models.py` lists the models of a run for two reasons. The first
is machine load: the 1-minute load average went above the threshold (default
6) at the start of any Stanli compile, gradient or preparation command. On a
platform without a load average, the harness records it as null. A null load
is no evidence of load, so only the second rule can list such a model. The
second is disagreeing rounds: for Stanli or for CmdStan, the slowest paired
round took more than 1.25 times as long as the fastest (`--max-spread`,
default 0.25). A round's time is its mean over the kept points, as in the
summary. Every model whose paired rounds all passed is checked, even when a
later step such as the CmdStan build failed. Both thresholds must be finite
numbers above zero. In the 0.37.0 run, the median spread was about 5% for both engines,
and nine of 404 models went above 25%. For example, `Rate_4_model`'s Stanli
rounds took 137 to 190 ns, while a quiet repeat measured 105 ns. Both engines
are checked, so the rule does not favor either one. `corpus_bench.py` prints
a warning for each model whose rounds disagree and, at the end, lists every
model to time again. Time exactly the listed models again from the same
checkout, binaries and settings as the first run, then publish both runs:

```sh
python3 harnesses/corpus_bench.py deps/cmdstan deps/posteriordb \
  build/corpus-current/rerun.tsv --bench build-rel/bench_grad \
  --corpus all --rounds 6 --warmup-ms 20 --measure-ms 40 --points 10 \
  --gradient-timeout 60 --build-timeout 900 \
  --models "$(python3 tools/loaded_models.py build/corpus-current/default.tsv)"
python3 tools/publish_corpus_bench.py build/corpus-current/default.tsv \
  output/corpus-performance --rerun build/corpus-current/rerun.tsv --max-load 6
```

The publisher rejects a rerun whose manifest identity differs from the first
run's in anything other than its model list. The first rerun must contain
exactly the flagged models, and its results are used even when they are
slower or failed. A model whose rerun was flagged again is noted in the
report. A further `--rerun` may time only those models. `substitutions.json`
records both thresholds and which run supplied each model, and each rerun is
kept under `reruns/RUN_ID/`. `replaced-results.json.gz` keeps the first run's
records of the replaced models. The renderer validates every record that it
uses, including the replaced and rerun records: their run IDs, input hashes,
timings and summaries. It then checks both rules again from the published
events and records. A run published before the spread rule has no
`max_spread` and is checked by load alone. Run each rerun once and publish
what it measured.

The [default evidence](../output/corpus-performance/README.md) and
[loop-vectorization evidence](../output/corpus-performance-vectorized/README.md)
directories hold the full inventories, manifests, summary TSVs, raw
timings, command events and checksums. Older runs and protocols are in
[benchmark history](../notes/performance/benchmark-history.md).

<a id="benchmarking-a-change"></a>

## Appendix: benchmarking a change

The corpus run above produces the published results. This appendix covers
how to measure one change against the branch that it targets.

### Compiler-pipeline regression checks

Before you merge a change to the compiler pipeline, benchmark both the
current default branch and the candidate. Run the full inventory
(`--corpus all`, no `--filter` or `--models`) with the shipped configuration
for both revisions, or the [selected models](#selected-models) when the
change qualifies. Use the same hardware, compiler, build mode, threads,
inputs and settings for both, with separate output paths.

Compare each model's source-to-MIR time, preparation time, warm gradient and
total sampling estimate as `100 * (candidate / baseline - 1)`. A model's
slowdown is major when its total sampling estimate grows by 2% or 5 ms,
whichever is greater. Show results for each model and each phase, because a
win in the aggregate can hide a regression. Keep missing, failed or timed-out
observations visible. They cannot count as a pass. Every existing numerical
check still applies.

Shared CI hosts can be noisier than that. If a result crosses the threshold,
investigate with a separate experiment on an idle host. Run at least six
alternating pairs of baseline and candidate, each in a fresh process, for the
affected phases. Keep all samples, and add controls with identical binaries
when needed. Do not rerun until a favorable sample appears. Fix a confirmed
regression before merge. The PR lists both revision SHAs, build identities,
exact commands, coverage, the phase comparison and links to the raw results.

<a id="selected-models"></a>

### Selected models

A change to StanLIR passes, lowering, preparation or kernels (`runtime/`), or
to the stanc3 pin (`STANC3_SRC_SHA` in `deps/pins.env`), may time a selected
set of models. Build `bench_grad` and `execution_manifest` with the shipped
configuration for both revisions, then run:

```sh
python3 tools/bench_select.py deps/posteriordb build/select \
  --base ../main/build-bench --candidate build-bench --opcodes OP_CATEGORICAL
```

The tool reads the same corpus and data as the benchmark. It compiles every
model with each revision's own compiler, prepares it with each revision's
runtime, and selects these models:

- Every model whose prepared program differs: the MIR, or the log-density
  or `write_array` StanLIR program as `execution_manifest --program` prints
  it.
- Every model whose programs call an opcode named with `--opcodes`.
  Name each opcode whose kernel the change edits. A kernel change leaves the
  program as it was, and a tool cannot tell reliably which opcodes a source
  change touches. Opcodes match by exact name.
- Every model whose preparation gets slower by more than 2% or 5 ms. The
  tool times preparation for every model in both revisions, one process at a
  time with the revisions alternating, and keeps the best of three. A pass
  can get slower without changing its output.
- Every model that fails to compile, print its programs or prepare in either
  revision. It is
  listed as unresolved, and the full corpus run is then required.
- The control models below, whose programs normally do not change.

The controls catch speed changes that come from the binary alone. For
example, PR #600 inserted an opcode in the middle of the opcode list, which
renumbered the opcodes after it. `brms_pois_re` got 3.4% slower with an
identical program. The controls cover different kinds and sizes of model.
The last column is the spread of the paired gradient speedup in the
[published run](../output/corpus-performance/README.md): the median absolute
deviation of the paired speedup, as a fraction of the speedup:

| Model | Why it is a control | Spread |
| --- | --- | ---: |
| `brms_pois_re2` | brms Poisson model with random effects (replaces `brms_pois_re`, which hit 4.59% CmdStan spread in the `7ae88bc23` run) | 1.44% |
| `brms_ar` | brms autoregressive model; a short loop in which each step reads the previous residuals | 1.22% |
| `eight_schools_noncentered` | tiny model, where fixed per-gradient costs dominate | 1.91% |
| `hmm_example` | hidden Markov model with a forward-algorithm loop | 0.94% |
| `one_comp_mm_elim_abs` | ODE solver | 1.90% |
| `gpcm_latent_reg_irt` | 530 parameters and large data | 0.64% |
| `cm_lba2` | cogmod model whose user functions branch on parameters | 0.83% |
| `mlumr_survival_mspline_relaxed` | mlumr model whose user functions run loops of 300 trips | 1.92% |
| `hierarchical_gp` | Gaussian process covariance with Cholesky factors, 933 parameters | 1.46% |
| `kronecker_gp` | dense linear algebra: symmetric eigendecomposition and matrix products | 1.81% |
| `oncobayes2_blrm_exnex_combo3` | oncobayes2 model: CRAN package code with `multi_normal_cholesky` | 1.24% |

A control is only useful if its own timing is steadier than the shift it has
to expose. The first version of this table used `arma11`, a short scalar
time-series loop. In the initial run it had the largest spread of the 362 timed
models, 7.6% against a median of 0.62%, so it could not show a 2% to 4% change.
`brms_ar` replaces it with a model of the same kind. The additional rows cover
branches on parameters inside user functions, long loops, Gaussian processes,
dense linear algebra and a CRAN package. `tests/test_bench_select.py`
fails if any control's spread in the published run exceeds
`max(4%, 2.5 × corpus median spread)`. The floor was 1.5% until the
December 2026 run. That run was quieter overall (median spread 0.71%), but
`hierarchical_gp` measured 3.59% and `eight_schools_noncentered` and
`hmm_example` about 2%. A 4% floor still catches a model like `arma11`.

`OUT/selection.json` holds the evidence: build identities, counts, each
changed model with a one-line summary of its opcode changes, the models that
use the named opcodes, the preparation times of every model, failures, and
the selected models with their reasons. Its `models` field is the list to
pass to the benchmark:

```sh
python3 harnesses/corpus_bench.py deps/cmdstan deps/posteriordb \
  build/selected/base.tsv --bench ../main/build-bench/bench_grad \
  --corpus all --models "$(python3 -c 'import json; print(json.load(open("build/select/selection.json"))["models"])')" \
  --rounds 6 --warmup-ms 20 --measure-ms 40 --points 10 \
  --gradient-timeout 60 --build-timeout 900
```

Run the candidate the same way with its own `bench_grad` and output path.
The threshold, re-measurement and evidence rules above apply unchanged. The
PR also reports the selection: the counts, the changed models with their
reasons, the named opcodes, the controls and the preparation comparison over
all models.

A stanc3 pin change can use the selection because the tool compiles each
model with the compiler that each revision's pin names. A model whose MIR or
prepared program is the same under both pins runs the same code, so timing it
again measures only noise. Build the embedded compiler for both pins before
the selection (`tools/stanc_embed/build.sh`), and report both pins in the PR.

The full corpus stays required for other changes to source-to-MIR compilation
(`compiler/`, `tools/stanc_embed`, the other pins in `deps/pins.env`), changes
to how the benchmark harness or timer measures, build flag or toolchain
changes, and any run where the selection tool fails on a model in either
revision.

### Focused execution-path benchmarks

For focused native timing, use `bench_grad --timed` for gradient latency and
`bench_grad --prep` for preparation timing. For corpus-wide gradient timing,
use `harnesses/corpus_bench.py`.

For repeatable native interpreter (`STANLI_DISABLE_JIT=1`) and browser WASM
gradient benchmarks (including paired ABBA comparisons and WASM binary size
tracking), see [Interpreter & Browser WASM Benchmarks](interpreter-wasm-benchmarks.md).

### Corpus benchmark build cache

The key for a cache entry covers the `.stan` bytes, the stanc binary and
flags, the gradient driver and timer sources, the CmdStan checkout, library,
compiler and environment identity, and the CmdStan path. So worktrees share
entries. An entry holds the model header, the gradient driver, the ordinary
executable and the original stanc and build durations. Stanli compilation,
preparation and every gradient are always measured fresh. The run directory
records the cache location and each model's hit or miss in
`build-prepass.jsonl` and `*.result.json`.
