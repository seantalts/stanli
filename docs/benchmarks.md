# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.97x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.75x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->42x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->34x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->404<!--/gen--> of the <!--gen:corpus_n_grad-->404<!--/gen--> models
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
| `ch12_m12_4` | 4.11e+03x | 18.6k | 0.0224 | 45.4 | 2.03e+03x |
| `aalto_poisson_hurdle` | 403x | 6.92k | 0.0179 | 2.31 | 129x |
| `ch12_m12_3` | 208x | 10.8k | 0.0137 | 1.6 | 117x |
| `ch12_m12_3_alt` | 178x | 11k | 0.0125 | 1.58 | 127x |
| `M0_model` | 127x | 7.46k | 0.0122 | 1.71 | 140x |
| `examplemodels_dlm_nile` | 78.7x | 10.1k | 0.0306 | 9.97 | 326x |
| `Mt_model` | 60.2x | 11k | 0.0209 | 2.69 | 129x |
| `nes_logit_model` | 58.4x | 17.8k | 0.00975 | 2.06 | 212x |
| `radon_pooled` | 33.7x | 9.33k | 0.116 | 4.79 | 41.4x |
| `arK` | 30.5x | 59.1k | 0.0348 | 2.54 | 72.9x |
| `aalto_poisson_simple` | 30.4x | 5.02k | 0.00866 | 1.56 | 180x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 28x | 19k | 3.2 | 96.3 | 30.1x |
| `brms_com_poisson` | 27.9x | 42.5k | 0.0583 | 3.65 | 62.7x |
| `gpcm_latent_reg_irt` | 23x | 69k | 5.34 | 110 | 20.6x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22.6x | 77.7k | 2.14 | 50.1 | 23.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 22.2x | 100k | 2.79 | 63.2 | 22.7x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0579 | 2.04 | 35.2x |
| `ch12_m12_6` | 19.4x | 111k | 17.5 | 322 | 18.4x |
| `ch12_m12_7` | 19.4x | 48.6k | 6.77 | 135 | 19.9x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 19x | 50.6k | 1.26 | 25.3 | 20x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.6x | 81.2k | 2.09 | 40 | 19.2x |
| `radon_county_intercept` | 18.5x | 62.8k | 1.54 | 29.9 | 19.4x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.5x | 52.9k | 1.33 | 26 | 19.5x |
| `ch12_m12_5` | 18.4x | 37.4k | 5.64 | 106 | 18.8x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.4x | 28.5k | 13.7 | 261 | 19x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 18.3x | 102k | 2.57 | 48.6 | 18.9x |
| `brms_zi_asymlaplace` | 17.5x | 28.3k | 0.0182 | 2.54 | 140x |
| `ctsem_ctsm` | 17.1x | 1.08M | 134 | 2.38e+03 | 17.8x |
| `ctsem_ctsm_400` | 16.7x | 1.89M | 2.32e+03 | 3.89e+04 | 16.8x |
| `logearn_interaction` | 15.9x | 322k | 0.578 | 10.9 | 18.8x |
| `brms_asymlaplace` | 15.6x | 23.4k | 0.0156 | 2.45 | 157x |
| `logearn_interaction_z` | 15.3x | 22k | 0.0485 | 2.52 | 51.9x |
| `brms_custom_vreal` | 14.8x | 10.2k | 0.0114 | 2.34 | 205x |
| `grsm_latent_reg_irt` | 14.6x | 63.1k | 3.57 | 56.7 | 15.9x |
| `ch16_m16_1` | 14x | 301k | 0.604 | 10.2 | 16.8x |
| `ch14_m14_6x` | 13.9x | 21.6k | 0.19 | 8.59 | 45.1x |
| `ch14_m14_6` | 13.8x | 21.6k | 0.193 | 8.58 | 44.5x |
| `ch14_m14_5` | 13.6x | 12k | 0.0188 | 1.88 | 100x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.5x | 68.5k | 1.57 | 22.7 | 14.5x |
| `logearn_height_male` | 13.4x | 189k | 0.281 | 5.37 | 19.1x |
| `logearn_logheight_male` | 13.3x | 715k | 1.03 | 15.4 | 14.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.3x | 47.3k | 1.08 | 16.1 | 14.8x |
| `hbayesdm_dd_hyperbolic` | 12.5x | 54.2k | 1.04 | 15.2 | 14.5x |
| `dogs` | 12.5x | 20.7k | 0.133 | 4.08 | 30.7x |
| `rbioacc_odetk` | 12.4x | 20.4k | 0.437 | 10.6 | 24.3x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.4x | 125k | 4.89 | 62.7 | 12.8x |
| `cm_betadiscrete` | 12.3x | 9.91k | 1.9 | 26.5 | 14x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.35 | 30.5 | 13x |
| `multi_occupancy` | 12.2x | 98.9k | 0.571 | 11.2 | 19.7x |
| `brms_hurdle_lognormal` | 11.7x | 12.5k | 0.0149 | 2.42 | 163x |
| `ch09_m5_8s` | 11.4x | 1.37M | 0.278 | 4.84 | 17.4x |
| `brms_logistic_normal` | 11.1x | 13.6k | 0.0382 | 5.58 | 146x |
| `ch09_m5_8s2` | 11x | 1.11M | 0.238 | 4.29 | 18.1x |
| `kidscore_interaction_c2` | 10.8x | 17.7k | 0.0245 | 1.95 | 79.9x |
| `kidscore_interaction_z` | 10.7x | 24k | 0.0307 | 2.09 | 68x |
| `kidscore_mom_work` | 10.7x | 40.5k | 0.0453 | 2.08 | 46x |
| `kidscore_interaction_c` | 10.7x | 15.2k | 0.0236 | 1.94 | 82.2x |
| `nes` | 10.6x | 90.8k | 0.669 | 8.84 | 13.2x |
| `kidscore_interaction` | 10.4x | 178k | 0.17 | 3.48 | 20.4x |
| `brms_mv_rescor` | 10x | 13.3k | 0.0235 | 5.25 | 223x |
| `walker_rw1_model` | 9.98x | 16.9k | 0.163 | 6.05 | 37.2x |
| `ch14_m14_4x` | 9.98x | 9.05k | 0.0149 | 1.77 | 119x |
| `ch14_m14_4` | 9.86x | 9.05k | 0.0148 | 1.76 | 119x |
| `brms_se` | 9.56x | 7.2k | 0.00957 | 2.33 | 244x |
| `logearn_height` | 9.4x | 138k | 0.168 | 3.11 | 18.5x |
| `rats_model` | 9.4x | 54.5k | 0.0417 | 2.14 | 51.4x |
| `earn_height` | 9.36x | 150k | 0.182 | 3.35 | 18.4x |
| `log10earn_height` | 9.36x | 143k | 0.173 | 3.13 | 18.1x |
| `rstanarm_glm_gaussian` | 9.02x | 14.9k | 0.0341 | 23.6 | 693x |
| `kidscore_momhsiq` | 8.93x | 90.5k | 0.0747 | 2.33 | 31.2x |
| `brms_nonlinear` | 8.83x | 10.9k | 0.0122 | 2.74 | 225x |
| `brms_zi_poisson` | 8.64x | 11.5k | 0.0187 | 2.2 | 118x |
| `normal_mixture_k` | 8.63x | 243k | 11.2 | 98.9 | 8.8x |
| `cm_ddm` | 8.56x | 44.5k | 319 | 2.72e+03 | 8.53x |
| `brms_weights` | 8.46x | 9.98k | 0.0121 | 2.33 | 192x |
| `examplemodels_arch1` | 8.32x | 13.8k | 0.0174 | 1.34 | 76.9x |
| `brms_binomial` | 8.31x | 7.52k | 0.0113 | 2.42 | 213x |
| `logmesquite_logvash` | 8.27x | 93.7k | 0.0283 | 2.3 | 81.4x |
| `logmesquite` | 8.07x | 56.4k | 0.0228 | 2.02 | 88.8x |
| `brms_mono` | 8.03x | 20.4k | 0.0176 | 2.85 | 162x |
| `logmesquite_logvas` | 7.99x | 92.3k | 0.0339 | 2.36 | 69.6x |
| `brms_mo_simo_prior` | 7.98x | 21.3k | 0.0178 | 2.88 | 162x |
| `mesquite` | 7.97x | 160k | 0.0492 | 2.18 | 44.4x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.95x | 8.49k | 0.0106 | 2.54 | 240x |
| `brms_fcor` | 7.92x | 9.87k | 0.0267 | 3.93 | 147x |
| `brms_car_icar` | 7.82x | 1.7M | 0.398 | 6.26 | 15.7x |
| `hdbayes_pwe_npp` | 7.66x | 28.1k | 0.0463 | 3.79 | 81.7x |
| `sesame_one_pred_a` | 7.59x | 15.5k | 0.0122 | 1.62 | 132x |
| `brms_car_esicar` | 7.47x | 28.9k | 0.0189 | 3.4 | 180x |
| `brms_nl_noloop` | 7.38x | 52.6k | 0.0238 | 2.87 | 120x |
| `examplemodels_ms` | 7.33x | 27.4k | 19.2 | 79.8 | 4.16x |
| `brms_spline_s` | 7.29x | 37.6k | 0.0199 | 3.36 | 169x |
| `brms_gp_approx` | 7.25x | 34k | 0.0215 | 4.15 | 193x |
| `ch13_m13_7nc` | 7.18x | 7.88k | 0.00736 | 1.21 | 165x |
| `brms_pois_fixed` | 7.17x | 24k | 0.0177 | 2.16 | 122x |
| `brms_hurdle_gamma` | 7.13x | 13.3k | 0.0184 | 2.42 | 131x |
| `logmesquite_logva` | 7.06x | 58.7k | 0.0189 | 2.02 | 107x |
| `brms_lognormal` | 6.97x | 8.28k | 0.0113 | 2.55 | 226x |
| `mlumr_survival_relaxed` | 6.93x | 96.9k | 1.95 | 19 | 9.7x |
| `ch15_m15_8` | 6.88x | 10.7k | 0.0246 | 1.84 | 74.8x |
| `brms_s_by` | 6.86x | 70.7k | 0.0658 | 5.09 | 77.4x |
| `multinma_ndmm_mspline` | 6.86x | 35.4k | 0.182 | 27.7 | 153x |
| `brms_pois_re` | 6.84x | 192k | 0.208 | 5 | 24x |
| `ch15_m15_9` | 6.8x | 11.3k | 0.0253 | 2.01 | 79.7x |
| `brms_wiener` | 6.79x | 14.7k | 0.0649 | 2.86 | 44x |
| `brms_zi_binomial` | 6.78x | 10.2k | 0.0171 | 2.24 | 131x |
| `brms_spline_t2` | 6.75x | 38.1k | 0.0288 | 3.89 | 135x |
| `kidscore_momiq` | 6.62x | 60.1k | 0.0436 | 1.87 | 42.9x |
| `brms_invgaussian` | 6.62x | 16.3k | 0.015 | 2.55 | 170x |
| `brms_s_cc` | 6.59x | 30.5k | 0.017 | 3.19 | 188x |
| `brms_pois_re2` | 6.56x | 173k | 0.317 | 6.04 | 19.1x |
| `bmgarch_bekk_arma` | 6.54x | 414k | 29.6 | 209 | 7.04x |
| `brms_zi_negbin` | 6.43x | 20.5k | 0.0344 | 2.38 | 69x |
| `walker_rw1_model_naive` | 6.42x | 453k | 1.26 | 11.4 | 9.03x |
| `examplemodels_sur` | 6.42x | 30.2k | 0.117 | 4.84 | 41.2x |
| `kidscore_momhs` | 6.37x | 24.8k | 0.0234 | 1.73 | 74.1x |
| `brms_me` | 6.34x | 57.9k | 0.03 | 3.07 | 102x |
| `brms_re_pois` | 6.27x | 30k | 0.0186 | 3.4 | 183x |
| `brms_t2_by` | 6.24x | 36.4k | 0.0452 | 4.9 | 108x |
| `beeguts_guts_sd` | 6.21x | 18.9k | 3.16 | 24.2 | 7.66x |
| `oncobayes2_blrm_exnex_sa` | 6.21x | 25.3k | 0.0426 | 12.5 | 294x |
| `brms_car` | 6.17x | 30.6k | 0.021 | 3.28 | 156x |
| `brms_mm_weights` | 6.17x | 27.8k | 0.0195 | 3.57 | 183x |
| `brms_mm` | 6.06x | 26.6k | 0.019 | 3.57 | 188x |
| `brms_cumulative_cauchit` | 6.05x | 20.7k | 0.0237 | 2.56 | 108x |
| `ch09_mp` | 6.01x | 38.9k | 0.00839 | 1.16 | 139x |
| `brms_me2_nomecor` | 6.01x | 50.4k | 0.0413 | 3.42 | 82.7x |
| `brms_gp_by_approx` | 5.95x | 37.2k | 0.0334 | 5.01 | 150x |
| `seeds_centered_model` | 5.86x | 41.5k | 0.024 | 2.75 | 115x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.85x | 17.3k | 0.00913 | 2.27 | 249x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.84x | 23.8k | 0.0742 | 2.61 | 35.2x |
| `brms_mixture` | 5.76x | 303k | 0.373 | 5.74 | 15.4x |
| `brms_re_slope` | 5.75x | 53.4k | 0.0351 | 5.89 | 168x |
| `aalto_lin` | 5.69x | 18.2k | 0.00934 | 2.04 | 218x |
| `brms_mv_shared_re` | 5.69x | 36.8k | 0.034 | 6.17 | 181x |
| `brms_dist_sigma_re` | 5.68x | 29.4k | 0.0251 | 3.84 | 153x |
| `aalto_lin_std` | 5.66x | 11k | 0.00939 | 2.28 | 243x |
| `brms_mmc` | 5.65x | 35.4k | 0.0374 | 6.07 | 162x |
| `brms_dist_sigma` | 5.64x | 10.7k | 0.0136 | 2.68 | 197x |
| `brms_arma` | 5.63x | 42.2k | 0.0415 | 3.37 | 81.1x |
| `election88_full` | 5.58x | 429k | 75.2 | 423 | 5.62x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.56x | 1.03M | 3.99 | 25.8 | 6.48x |
| `brms_gauss_re` | 5.53x | 41.3k | 0.0468 | 3.95 | 84.4x |
| `brms_re_gauss` | 5.51x | 29.1k | 0.018 | 3.46 | 192x |
| `GLM_Binomial_model` | 5.49x | 13.3k | 0.0121 | 2.3 | 190x |
| `ch15_m15_1` | 5.49x | 30.7k | 0.0186 | 2.21 | 119x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.45x | 192k | 10.2 | 75.9 | 7.41x |
| `ch15_m15_5` | 5.42x | 21.5k | 0.0148 | 2.23 | 150x |
| `brms_cox_cens` | 5.42x | 22.1k | 0.0236 | 4.03 | 171x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.41x | 163k | 8.64 | 67.2 | 7.77x |
| `brms_gr_by` | 5.41x | 33.2k | 0.0201 | 3.85 | 192x |
| `ch15_m15_6` | 5.33x | 15.6k | 0.0116 | 1.92 | 166x |
| `brms_acat` | 5.31x | 12.2k | 0.354 | 4.54 | 12.8x |
| `brms_mixture_theta` | 5.28x | 80.4k | 0.146 | 4.09 | 28x |
| `dogs_log` | 5.23x | 12.1k | 0.119 | 2.74 | 23.1x |
| `brms_hurdle_cumulative` | 5.21x | 11.2k | 0.0273 | 3.06 | 112x |
| `brms_acat_cs` | 5.16x | 18.3k | 0.649 | 7.14 | 11x |
| `brms_index_mi` | 5x | 18.6k | 0.0191 | 3.09 | 161x |
| `brms_gev` | 4.95x | 12.2k | 0.0235 | 2.68 | 114x |
| `ldaK2` | 4.95x | 19.8k | 0.462 | 4.8 | 10.4x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.94x | 34.3k | 0.183 | 13.1 | 71.3x |
| `ch15_m15_2` | 4.94x | 32.4k | 0.0252 | 2.49 | 98.8x |
| `brms_mi_trunc_lb` | 4.92x | 37.9k | 0.0613 | 3.51 | 57.3x |
| `brms_ar` | 4.91x | 10.4k | 0.0163 | 3.12 | 191x |
| `brms_cumulative_probit` | 4.9x | 13.7k | 0.0241 | 2.63 | 109x |
| `low_dim_gauss_mix` | 4.9x | 14k | 0.315 | 3.51 | 11.1x |
| `seeds_model` | 4.87x | 38.4k | 0.0232 | 2.5 | 107x |
| `brms_gp_matern32` | 4.87x | 133k | 0.813 | 10.4 | 12.8x |
| `ch13_m13_7` | 4.86x | 19.9k | 0.00804 | 1.18 | 146x |
| `seeds_stanified_model` | 4.86x | 42.2k | 0.0242 | 2.41 | 99.4x |
| `brms_gr_student` | 4.85x | 52.2k | 0.0316 | 4.14 | 131x |
| `brms_nlf` | 4.8x | 9.42k | 0.0146 | 2.82 | 193x |
| `brms_hurdle_pois` | 4.79x | 10.4k | 0.0208 | 2.22 | 107x |
| `kilpisjarvi` | 4.78x | 1.12M | 0.183 | 2.38 | 13x |
| `brms_cox` | 4.72x | 30.6k | 0.0256 | 3.08 | 120x |
| `ch14_m14_1` | 4.71x | 37.6k | 0.0698 | 6.71 | 96.2x |
| `hbayesdm_gng_m4` | 4.64x | 67.7k | 5.77 | 33.6 | 5.83x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.62x | 44.4k | 1.02 | 6.58 | 6.44x |
| `logmesquite_logvolume` | 4.57x | 12.4k | 0.00996 | 1.8 | 181x |
| `brms_multinomial` | 4.57x | 12.9k | 0.0407 | 3.03 | 74.4x |
| `ch11_m_pois` | 4.55x | 6.85k | 0.00809 | 1.4 | 173x |
| `brms_me2` | 4.51x | 71.6k | 0.0817 | 5.99 | 73.4x |
| `extra_hurdle_poisson` | 4.51x | 8.4k | 0.00978 | 1.47 | 150x |
| `GLMM1_model` | 4.5x | 32.8k | 0.254 | 3.33 | 13.1x |
| `normal_mixture` | 4.35x | 7.96k | 0.18 | 2.05 | 11.4x |
| `ch09_m9_2` | 4.34x | 46.7k | 0.0105 | 1.41 | 134x |
| `stanguide_copula` | 4.33x | 13.5k | 0.0892 | 4.19 | 47x |
| `brms_rate` | 4.33x | 7.8k | 0.0111 | 2.46 | 221x |
| `brms_sar` | 4.31x | 10.9k | 0.0349 | 3.01 | 86.2x |
| `brms_re_bern` | 4.3x | 27.4k | 0.0192 | 3.54 | 185x |
| `brms_categorical_re` | 4.27x | 34.6k | 0.0738 | 4.63 | 62.8x |
| `aalto_grp_prior_mean` | 4.19x | 19.3k | 0.0118 | 2.14 | 182x |
| `brms_cens` | 4.18x | 10.8k | 0.0196 | 3.18 | 162x |
| `brms_sar_error` | 4.18x | 11.4k | 0.035 | 3.06 | 87.5x |
| `ch09_m9_3` | 4.16x | 10.8k | 0.00822 | 1.41 | 171x |
| `cm_exgaussian` | 4.12x | 14k | 0.141 | 3.25 | 23.1x |
| `nn_rbm1bJ100` † | 4.1x | 5k | 587 | 2.39e+03 | 4.08x |
| `ldaK5` | 4.09x | 1.76M | 2.63e+03 | 1.08e+04 | 4.12x |
| `brms_ma` | 4.08x | 11.1k | 0.0183 | 3.14 | 172x |
| `eight_schools_centered` | 4.02x | 32.4k | 0.012 | 1.92 | 160x |
| `rstanarm_glmer_bernoulli` | 4x | 57.3k | 0.281 | 15.5 | 55x |
| `Mh_model` | 4x | 53.8k | 0.561 | 4.49 | 8x |
| `aalto_grp_aov` | 3.95x | 12.5k | 0.00954 | 2.03 | 213x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.94x | 33.7k | 0.227 | 4.93 | 21.7x |
| `radon_county` | 3.93x | 48.8k | 1.24 | 5.98 | 4.84x |
| `bayesdfa_dfa_gp` | 3.91x | 86.1k | 0.245 | 32.5 | 133x |
| `blr` | 3.85x | 32.4k | 0.0168 | 2.14 | 127x |
| `ctsem_ctsm_post4_100` | 3.84x | 616k | 7.32e+03 | 2.82e+04 | 3.85x |
| `Mth_model` | 3.83x | 33.9k | 0.935 | 6.96 | 7.44x |
| `brms_hurdle_negbin` | 3.8x | 15.2k | 0.0488 | 2.39 | 48.9x |
| `brms_gp_by_gr` | 3.78x | 59.6k | 0.177 | 8.67 | 49.1x |
| `ch11_m11_9` | 3.71x | 5.08k | 0.00823 | 1.49 | 181x |
| `sir` | 3.7x | 127k | 8.97 | 36 | 4.02x |
| `ch15_m15_7` | 3.67x | 28k | 0.112 | 7.09 | 63.2x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.65x | 1.45M | 2.45 | 11.4 | 4.65x |
| `bym2_offset_only` | 3.65x | 202k | 6.1 | 25.7 | 4.21x |
| `brms_gamma` | 3.65x | 9.45k | 0.0133 | 2.6 | 196x |
| `lsat_model` | 3.65x | 40.8k | 1.11 | 6.57 | 5.93x |
| `examplemodels_kidney` | 3.63x | 183k | 0.502 | 4.64 | 9.24x |
| `soil_incubation` | 3.59x | 203k | 2.67 | 11.8 | 4.42x |
| `hierarchical_gp` | 3.59x | 352k | 4.4 | 24.4 | 5.55x |
| `dogs_nonhierarchical` | 3.58x | 56.4k | 0.719 | 8.89 | 12.4x |
| `accel_gp` | 3.57x | 1.5M | 4.02 | 19 | 4.72x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.55x | 63.3k | 1.87 | 13.9 | 7.47x |
| `ch14_m14_7` | 3.55x | 143k | 1.39 | 13.5 | 9.7x |
| `brms_mi_nhanes` | 3.54x | 312k | 0.181 | 4.17 | 23.1x |
| `bayesdfa_dfa` | 3.52x | 171k | 0.191 | 32.2 | 169x |
| `Survey_model` | 3.52x | 11.1k | 0.226 | 2.66 | 11.8x |
| `brms_shifted_lognormal` | 3.5x | 15.1k | 0.0177 | 2.79 | 158x |
| `brms_student` | 3.5x | 12.7k | 0.0161 | 2.71 | 168x |
| `Mtbh_model` | 3.5x | 34.3k | 0.483 | 5.85 | 12.1x |
| `brms_zoi_beta` | 3.49x | 12.1k | 0.0346 | 2.57 | 74.4x |
| `brms_zi_beta` | 3.46x | 10.2k | 0.0309 | 2.53 | 82x |
| `brms_re_negbin` | 3.44x | 30.3k | 0.0354 | 3.68 | 104x |
| `hmm_drive_1` | 3.39x | 39.6k | 1.84 | 10.2 | 5.55x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0229 | 3.03 | 133x |
| `arma11` | 3.35x | 11.2k | 0.0285 | 1.97 | 68.9x |
| `brms_negbin_re` | 3.35x | 66.7k | 0.277 | 4.82 | 17.4x |
| `pilots` | 3.33x | 551k | 0.168 | 2.7 | 16.1x |
| `brms_cens_interval` | 3.32x | 8.94k | 0.0218 | 2.61 | 120x |
| `aalto_binomb` | 3.3x | 5.61k | 0.00858 | 1.28 | 149x |
| `ch16_m16_4` | 3.3x | 35.3k | 0.0666 | 2.03 | 30.5x |
| `ch09_m9_1_chains4` | 3.27x | 11.3k | 0.0182 | 2.04 | 112x |
| `stanguide_cjs_history` | 3.27x | 60.8k | 0.016 | 1.86 | 117x |
| `accel_splines` | 3.27x | 1.86M | 5.6 | 22 | 3.93x |
| `bmgarch_ccc` | 3.25x | 62.2k | 3.14 | 24 | 7.66x |
| `ch09_m9_1` | 3.25x | 11.3k | 0.018 | 2.04 | 113x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.25x | 33.5k | 0.774 | 14.7 | 18.9x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.25x | 244k | 0.526 | 4.31 | 8.2x |
| `lotka_volterra` | 3.23x | 75.1k | 1.48 | 7.89 | 5.32x |
| `prophet` | 3.17x | 1.66M | 39.7 | 129 | 3.25x |
| `cm_exwald` | 3.16x | 68k | 2.93 | 12.5 | 4.28x |
| `brms_unstr` | 3.14x | 46.4k | 0.11 | 6.77 | 61.5x |
| `brms_poisson` | 3.13x | 9.85k | 0.01 | 1.91 | 190x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.12x | 887k | 2.24 | 10 | 4.47x |
| `rmsb_ormcon_probit` | 3.06x | 31.9k | 1.96 | 15.5 | 7.88x |
| `brms_pois_trunc_ub` | 3.05x | 21.9k | 0.197 | 2.89 | 14.7x |
| `wells_dist` | 3.05x | 26.5k | 0.376 | 2.82 | 7.51x |
| `cm_bisa` | 3.04x | 27.9k | 0.443 | 4.45 | 10x |
| `covid19imperial_v3` | 3.04x | 473k | 57.5 | 181 | 3.14x |
| `hier_2pl` | 3.03x | 59.4k | 8.62 | 32.1 | 3.73x |
| `brms_cumulative` | 3.01x | 9.89k | 0.0833 | 2.82 | 33.9x |
| `cm_geg` | 3.01x | 54k | 1.21 | 6.56 | 5.41x |
| `irt_2pl` | 2.99x | 61.4k | 0.753 | 5.17 | 6.87x |
| `ch14_m14_10` | 2.99x | 11.2k | 1.75 | 8.37 | 4.77x |
| `covid19imperial_v2` | 2.98x | 473k | 57 | 177 | 3.1x |
| `hmm_gaussian` | 2.94x | 63.9k | 6.43 | 22.5 | 3.5x |
| `brms_categorical` | 2.93x | 11k | 0.0144 | 3.17 | 220x |
| `brms_mi_lognormal` | 2.93x | 14.8k | 0.0209 | 3.47 | 166x |
| `surgical_model` | 2.91x | 22.2k | 0.0146 | 2.23 | 153x |
| `ch14_m14_9` | 2.87x | 12.5k | 1.94 | 8.71 | 4.5x |
| `cm_lba2` | 2.86x | 140k | 7.18 | 24.4 | 3.4x |
| `rmsb_ormcon_logistic` | 2.86x | 30.8k | 1.63 | 14.2 | 8.68x |
| `ch11_m11_10` | 2.85x | 10.7k | 0.0112 | 2.24 | 199x |
| `ch14_m14_11` | 2.85x | 12.7k | 3.06 | 11.8 | 3.85x |
| `GLMM_Poisson_model` | 2.83x | 75.6k | 0.0563 | 3.02 | 53.7x |
| `ch14_m14_8nc` | 2.82x | 263k | 0.354 | 5.98 | 16.9x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.82x | 51k | 0.0334 | 2.82 | 84.3x |
| `gp_pois_regr` | 2.81x | 396k | 0.419 | 6.24 | 14.9x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.79x | 99.2k | 0.814 | 4.66 | 5.73x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.79x | 27.9k | 0.158 | 3.85 | 24.4x |
| `nn_rbm1bJ10` | 2.79x | 2.03M | 148 | 418 | 2.82x |
| `ch13_m13_4nc` | 2.76x | 75.5k | 0.671 | 4.1 | 6.1x |
| `iohmm_reg` | 2.75x | 462k | 59.7 | 168 | 2.82x |
| `hmm_drive_0` | 2.73x | 24.5k | 1.3 | 7.51 | 5.76x |
| `diamonds` | 2.73x | 1.51M | 18.4 | 53 | 2.88x |
| `cm_logstudent` | 2.71x | 2.02M | 19.5 | 56.3 | 2.89x |
| `dugongs_model` | 2.71x | 33.4k | 0.0224 | 2.01 | 90x |
| `logistic_regression_rhs` | 2.68x | 137k | 5.47 | 18.4 | 3.37x |
| `examplemodels_stagnant2` | 2.67x | 56.7k | 0.0269 | 2.05 | 76.4x |
| `aalto_lin_std_t` | 2.66x | 13k | 0.0118 | 2.53 | 214x |
| `hdbayes_lm_npp` | 2.65x | 88.7k | 0.0944 | 6.49 | 68.7x |
| `ch14_m14_3` | 2.64x | 65.2k | 0.548 | 6.68 | 12.2x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.64x | 27.3k | 0.0532 | 2.36 | 44.3x |
| `hmm_example` | 2.63x | 25.1k | 0.274 | 3.85 | 14.1x |
| `brms_pois_trunc_both` | 2.62x | 21.9k | 0.276 | 3.27 | 11.8x |
| `losscurve_sislob` | 2.61x | 21.3k | 0.0302 | 3.18 | 105x |
| `ch15_m15_3` | 2.61x | 7.74k | 0.0993 | 1.75 | 17.7x |
| `stanguide_changepoint` | 2.59x | 7.05k | 0.711 | 3.93 | 5.53x |
| `brms_frechet` | 2.58x | 33.2k | 0.0486 | 2.9 | 59.7x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.94 | 12.8 | 4.36x |
| `GLM_Poisson_model` | 2.57x | 29.5k | 0.0215 | 2.31 | 108x |
| `ch15_m15_4` | 2.56x | 8.81k | 0.0953 | 1.74 | 18.3x |
| `cm_loggamma` | 2.56x | 226k | 5 | 16.1 | 3.21x |
| `cm_invgaussian` | 2.54x | 68.7k | 275 | 699 | 2.54x |
| `brms_gp_expquad` | 2.53x | 52.4k | 0.327 | 7.39 | 22.6x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.52x | 47.5k | 5.16 | 16.4 | 3.18x |
| `brms_cratio_cs` | 2.51x | 13.7k | 0.59 | 5.06 | 8.58x |
| `brms_cumulative_cs` | 2.47x | 22.3k | 0.583 | 5.02 | 8.62x |
| `brms_negbin_fixed` | 2.47x | 19.4k | 0.0845 | 2.59 | 30.7x |
| `brms_weights_trunc` | 2.46x | 25.1k | 0.0857 | 2.65 | 30.9x |
| `brms_weibull` | 2.45x | 10.3k | 0.0219 | 2.76 | 126x |
| `brms_sratio_cs` | 2.45x | 20.4k | 0.874 | 6.01 | 6.88x |
| `bones_model` | 2.44x | 14.7k | 0.349 | 3.31 | 9.49x |
| `ch09_m9_5` | 2.43x | 398k | 0.0614 | 1.57 | 25.6x |
| `brms_mi` | 2.41x | 15.1k | 0.0169 | 2.72 | 161x |
| `cm_logweibull` | 2.41x | 90.4k | 1.39 | 6.39 | 4.59x |
| `brms_trunc` | 2.41x | 27.2k | 0.0906 | 2.6 | 28.7x |
| `hbayesdm_prl_rp` | 2.4x | 49.6k | 4.35 | 14 | 3.22x |
| `ch09_m9_4` | 2.39x | 1.55M | 0.213 | 1.93 | 9.06x |
| `Mb_model` | 2.38x | 11k | 0.269 | 2.85 | 10.6x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.38x | 87.8k | 1.87 | 17.5 | 9.36x |
| `brms_negbinomial` | 2.38x | 1.49M | 0.972 | 4.51 | 4.64x |
| `ch13_m13_1` | 2.35x | 18.5k | 0.0192 | 1.93 | 100x |
| `brms_sratio` | 2.35x | 10.4k | 0.337 | 3.23 | 9.58x |
| `brms_exgaussian` | 2.35x | 25.1k | 0.0319 | 2.8 | 87.9x |
| `brms_cratio` | 2.34x | 10.4k | 0.333 | 3.19 | 9.56x |
| `brms_dirichlet` | 2.32x | 12.6k | 0.0836 | 3.38 | 40.4x |
| `ch13_m13_2` | 2.32x | 22.9k | 0.024 | 2.11 | 87.8x |
| `brms_vonmises` | 2.32x | 730k | 0.514 | 3.67 | 7.15x |
| `ch14_m14_2` | 2.3x | 135k | 1.45 | 9.89 | 6.82x |
| `ch11_m11_8` | 2.29x | 50.9k | 0.0206 | 1.89 | 91.8x |
| `brms_sratio_plain` | 2.29x | 15.4k | 0.504 | 3.73 | 7.4x |
| `brms_cosy` | 2.29x | 14.7k | 0.0495 | 5.53 | 112x |
| `examplemodels_mr_ss` | 2.28x | 9.59k | 2.54 | 7.88 | 3.11x |
| `gp_regr` | 2.27x | 8.82k | 0.0248 | 4.79 | 193x |
| `brms_ar_cov` | 2.26x | 11.2k | 0.0422 | 6.2 | 147x |
| `cm_gamma` | 2.25x | 2.01M | 30.3 | 71.5 | 2.36x |
| `Rate_3_model` | 2.25x | 5.2k | 0.00799 | 1.28 | 160x |
| `one_comp_mm_elim_abs` | 2.25x | 18.9k | 4 | 11.3 | 2.82x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.24x | 71.2k | 13.2 | 34.6 | 2.63x |
| `cm_lba1` | 2.24x | 145k | 6.06 | 17.1 | 2.82x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0101 | 1.81 | 179x |
| `cm_choco` | 2.23x | 15.1k | 0.543 | 4.83 | 8.89x |
| `cm_lnr` | 2.2x | 41.9k | 4.12 | 12.7 | 3.09x |
| `Rate_5_model` | 2.2x | 5.33k | 0.0081 | 1.38 | 171x |
| `cm_rdm` | 2.17x | 67.7k | 7.75 | 20.2 | 2.61x |
| `ch13_m13_3` | 2.16x | 27.8k | 0.031 | 2.02 | 65x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.15x | 11.2k | 0.119 | 2.37 | 19.9x |
| `kronecker_gp` | 2.14x | 2M | 218 | 473 | 2.17x |
| `wells_interaction_model` | 2.14x | 32.1k | 0.324 | 2.71 | 8.37x |
| `wells_dae_model` | 2.14x | 24.2k | 0.247 | 2.55 | 10.4x |
| `brms_custom_vint` | 2.14x | 10.5k | 0.0404 | 2.41 | 59.8x |
| `brms_skewnormal` | 2.12x | 15.5k | 0.0287 | 2.85 | 99.4x |
| `ch11_m11_7` | 2.1x | 7.03k | 0.00914 | 1.77 | 194x |
| `brms_mv_norescor` | 2.09x | 11.6k | 0.0149 | 2.3 | 154x |
| `cm_weibull` | 2.07x | 2.03M | 30.9 | 66.8 | 2.16x |
| `multinma_smoking_re` | 2.06x | 120k | 0.201 | 16.5 | 82.1x |
| `aalto_binom2` | 2.04x | 7.7k | 0.00979 | 1.39 | 142x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.04x | 30.9k | 0.34 | 4.25 | 12.5x |
| `brms_bernoulli` | 2.04x | 8.63k | 0.0106 | 2.07 | 195x |
| `brms_cumulative_cloglog` | 2.03x | 20.3k | 0.043 | 2.53 | 58.9x |
| `brms_mv_subset` | 2.02x | 12.1k | 0.0144 | 2.3 | 160x |
| `wells_dist100ars_model` | 2.02x | 19.1k | 0.188 | 2.4 | 12.8x |
| `brms_threading` | 2.02x | 11.8k | 0.0121 | 2.22 | 183x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.02x | 21.6k | 2.42 | 7.36 | 3.04x |
| `ch14_m14_8` | 2.01x | 204k | 0.346 | 4.38 | 12.6x |
| `ch11_m11_5` | 2x | 29.3k | 0.23 | 2.49 | 10.8x |
| `rstanarm_glmer_nb_count` | 1.99x | 221k | 1.17 | 17.7 | 15.2x |
| `ch11_m11_6` | 1.99x | 16.7k | 0.0164 | 1.98 | 121x |
| `cm_lognormal` | 1.98x | 68k | 2.71 | 8.67 | 3.2x |
| `brms_gp` | 1.96x | 47.3k | 0.624 | 7.18 | 11.5x |
| `garch11` | 1.96x | 23.3k | 0.11 | 2.08 | 19x |
| `wells_dist100_model` | 1.94x | 11.5k | 0.114 | 2.19 | 19.2x |
| `cm_lnr_bench` | 1.93x | 40.1k | 8.78 | 20.9 | 2.38x |
| `wells_daae_c_model` | 1.93x | 17.6k | 0.206 | 2.58 | 12.5x |
| `ch13_m13_6` | 1.93x | 36.1k | 0.3 | 2.96 | 9.87x |
| `ch13_m13_4` | 1.92x | 34.4k | 0.287 | 2.94 | 10.2x |
| `Rate_1_model` | 1.92x | 4.69k | 0.0078 | 1.25 | 161x |
| `aalto_binom` | 1.92x | 5.11k | 0.00797 | 1.25 | 157x |
| `ch13_m13_4b` | 1.92x | 34.4k | 0.288 | 2.81 | 9.76x |
| `brms_gaussian` | 1.92x | 10.9k | 0.0114 | 2.11 | 185x |
| `wells_dae_c_model` | 1.92x | 16.5k | 0.179 | 2.51 | 14x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.91x | 42.6k | 0.483 | 9.45 | 19.6x |
| `Rate_2_model` | 1.9x | 7.31k | 0.00922 | 1.42 | 154x |
| `ch11_m11_11` | 1.9x | 143k | 0.0609 | 2.68 | 43.9x |
| `cm_invgamma` | 1.89x | 79k | 1.48 | 5.89 | 3.98x |
| `brms_beta` | 1.89x | 8.99k | 0.026 | 2.74 | 105x |
| `wells_dae_inter_model` | 1.89x | 12.8k | 0.158 | 2.45 | 15.5x |
| `rstanarm_polr` | 1.89x | 15.2k | 0.0713 | 4.93 | 69.1x |
| `stanguide_ode_adjoint` | 1.89x | 23.4k | 3.41 | 9.71 | 2.85x |
| `brms_beta_binomial` | 1.86x | 10.4k | 0.0405 | 2.6 | 64.2x |
| `brms_discrete_weibull` | 1.84x | 31.8k | 0.0784 | 2.41 | 30.8x |
| `cm_betagate` | 1.8x | 11.8k | 0.38 | 3.72 | 9.78x |
| `cm_invweibull` | 1.76x | 87.1k | 1.84 | 6.34 | 3.45x |
| `aalto_bern` | 1.76x | 5.11k | 0.00856 | 1.44 | 168x |
| `ch13_m13_5` | 1.74x | 18.9k | 0.14 | 2.46 | 17.5x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.74x | 334k | 31.5 | 61 | 1.94x |
| `ch11_m11_4` | 1.72x | 16.5k | 0.123 | 2.17 | 17.7x |
| `examplemodels_ssm` | 1.71x | 186k | 0.103 | 2.32 | 22.6x |
| `Rate_4_model` | 1.71x | 8.3k | 0.00905 | 1.39 | 154x |
| `ch12_m12_1` | 1.69x | 11.8k | 0.0193 | 2.21 | 114x |
| `hbayesdm_igt_pvl_delta` | 1.68x | 112k | 3.58 | 9.98 | 2.79x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0582 | 3.14 | 54x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `5a40aedf1d8ab961` (2026-12-26).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Fails the numerical check

No model fails.
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 3.57x faster in Stanli than in CmdStan, against 4.12x for default CmdStan. The speedup changes by more than 10% on 152 of 357 models: it shrinks on 144 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.7x | 8.04x |
| `brms_nonlinear` | 8.83x | 3.54x |
| `dogs` | 12.5x | 5.35x |
| `blr` | 3.85x | 1.76x |
| `brms_nl_noloop` | 7.38x | 3.45x |
| `ch14_m14_5` | 13.6x | 6.45x |
| `election88_full` | 5.58x | 2.69x |
| `logistic_regression_rhs` | 2.68x | 1.3x |
| `ch14_m14_4` | 9.86x | 5.1x |
| `ch14_m14_4x` | 9.98x | 5.17x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 146 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `Survey_model`, `aalto_bern`, `aalto_binom`, `aalto_binom2`, `aalto_binomb`, `aalto_gpareto`, `aalto_grp_aov`, `aalto_grp_prior_mean`, `aalto_grp_prior_mean_var`, `aalto_lin`, `aalto_lin_std`, `aalto_lin_std_t`, `aalto_poisson_hurdle`, `aalto_poisson_simple`, `accel_gp`, `accel_splines`, `arK`, `brms_custom_vreal`, `brms_dirichlet`, `brms_exgaussian`, `brms_fcor`, `brms_frechet`, `brms_gamma`, `brms_gauss_re`, `brms_gaussian`, `brms_hurdle_pois`, `brms_index_mi`, `brms_invgaussian`, `brms_logistic_normal`, `brms_lognormal`, `brms_ma`, `brms_me`, `brms_me2`, `brms_me2_nomecor`, `brms_mi`, `brms_mi_lognormal`, `brms_mi_nhanes`, `brms_mi_trunc_lb`, `brms_mixture`, `ch09_m9_1`, `ch09_m9_1_chains4`, `ch09_m9_4`, `ch09_m9_5`, `ch09_mp`, `ch11_m11_10`, `ch11_m11_11`, `ch11_m11_4`, `ch11_m11_5`, `ch11_m11_6`, `ch11_m11_7`, `cm_betagate`, `cm_bisa`, `cm_choco`, `cm_loggamma`, `cm_lognormal`, `cm_logstudent`, `cm_logweibull`, `cm_rdm`, `cm_weibull`, `multinma_smoking_re`, `nes`, `nes_logit_model`, `nn_rbm1bJ10` are from run `9d6135aaf6679496` (2026-12-26). `brms_dist_sigma_re`, `brms_gev`, `brms_gp`, `brms_gp_approx`, `brms_gp_by_approx`, `brms_gp_by_gr`, `brms_gp_expquad`, `brms_gp_matern32`, `brms_gr_by`, `brms_gr_student`, `brms_hurdle_cumulative`, `brms_hurdle_gamma`, `brms_hurdle_lognormal`, `brms_hurdle_negbin`, `ch11_m11_8`, `ch11_m_pois`, `cm_ddm`, `cm_lba2`, `cm_lnr`, `cm_lnr_bench`, `covid19imperial_v3`, `dogs`, `dugongs_model`, `earn_height`, `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj`, `eight_schools_centered`, `eight_schools_noncentered`, `election88_full`, `hbayesdm_gng_m4`, `hbayesdm_igt_pvl_delta`, `kidscore_interaction_c2`, `logearn_height`, `logmesquite`, `logmesquite_logva`, `logmesquite_logvas`, `logmesquite_logvash`, `logmesquite_logvolume`, `losscurve_sislob`, `low_dim_gauss_mix_collapse`, `lsat_model`, `mesquite`, `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed`, `multi_occupancy`, `multinma_ndmm_mspline`, `normal_mixture`, `radon_partially_pooled_centered`, `radon_partially_pooled_noncentered`, `radon_pooled`, `radon_variable_intercept_centered`, `radon_variable_intercept_noncentered`, `radon_variable_intercept_slope_centered`, `radon_variable_intercept_slope_noncentered`, `radon_variable_slope_centered`, `radon_variable_slope_noncentered`, `rats_model`, `sesame_one_pred_a`, `state_space_stochastic_level_stochastic_seasonal`, `surgical_model`, `walker_rw1_model`, `walker_rw1_model_naive`, `wells_daae_c_model` are from run `c1cdb9bd3b77182b` (2026-12-26). `brms_ar_cov`, `brms_arma`, `brms_asymlaplace`, `brms_discrete_weibull`, `brms_dist_sigma`, `ch09_m9_3`, `radon_hierarchical_intercept_centered` are from run `0a41d94363fd5821` (2026-12-26). `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `radon_county_intercept`, `radon_hierarchical_intercept_noncentered` are from run `2f3bbe8bba06efc7` (2026-12-26). `arma11`, `ch09_m9_2`, `nn_rbm1bJ100`, `prophet`, `radon_county` are from run `1bab966f62dc96dd` (2026-12-26). The rerun was flagged again for `arma11`, `ch09_m9_2`, `nn_rbm1bJ100`, `prophet`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`e6ad372d4b2a31613f26be38dc869e5bb1a09b40`<!--/gen-->; tracked differences and executable hashes in manifests |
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
