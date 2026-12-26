# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.88x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.69x<!--/gen-->).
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
| `ch12_m12_4` | 4.15e+03x | 18.6k | 0.0225 | 44.7 | 1.99e+03x |
| `aalto_poisson_hurdle` | 414x | 6.92k | 0.0186 | 2.32 | 125x |
| `ch12_m12_3` | 202x | 10.8k | 0.0129 | 1.6 | 124x |
| `ch12_m12_3_alt` | 178x | 11k | 0.0122 | 1.58 | 130x |
| `M0_model` | 128x | 7.46k | 0.0124 | 1.7 | 137x |
| `examplemodels_dlm_nile` | 77.8x | 10.1k | 0.0309 | 9.97 | 322x |
| `Mt_model` | 60.1x | 11k | 0.0188 | 2.68 | 142x |
| `nes_logit_model` | 59.6x | 17.8k | 0.00937 | 2.06 | 220x |
| `radon_pooled` | 34.1x | 9.33k | 0.114 | 4.78 | 41.8x |
| `aalto_poisson_simple` | 30.7x | 5.02k | 0.00839 | 1.56 | 185x |
| `arK` | 30x | 59.1k | 0.0355 | 2.53 | 71.2x |
| `brms_com_poisson` | 28.8x | 42.5k | 0.0577 | 3.66 | 63.4x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.3x | 19k | 3.25 | 95.4 | 29.3x |
| `gpcm_latent_reg_irt` | 22.5x | 69k | 5.28 | 106 | 20.1x |
| `dogs_hierarchical` | 22.1x | 9.37k | 0.0596 | 2.03 | 34.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.21 | 49.4 | 22.3x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.3x | 100k | 2.87 | 62.8 | 21.9x |
| `ch12_m12_6` | 19x | 111k | 17.7 | 316 | 17.9x |
| `ch12_m12_7` | 18.8x | 48.6k | 6.82 | 131 | 19.2x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.8x | 50.6k | 1.27 | 25 | 19.7x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.4x | 28.5k | 13.6 | 259 | 19x |
| `radon_county_intercept` | 18.4x | 62.8k | 1.55 | 29.9 | 19.3x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.3x | 81.2k | 2.08 | 39.5 | 19x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18x | 52.9k | 1.35 | 25.6 | 19x |
| `ch12_m12_5` | 17.9x | 37.4k | 5.66 | 104 | 18.4x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.5x | 102k | 2.63 | 48.1 | 18.3x |
| `brms_zi_asymlaplace` | 17.4x | 28.3k | 0.0178 | 2.54 | 142x |
| `ctsem_ctsm` | 16.8x | 1.08M | 130 | 2.29e+03 | 17.7x |
| `ctsem_ctsm_400` | 16.6x | 1.89M | 2.27e+03 | 3.79e+04 | 16.7x |
| `brms_asymlaplace` | 15.5x | 23.4k | 0.0165 | 2.45 | 148x |
| `logearn_interaction` | 15.3x | 322k | 0.578 | 10.4 | 18x |
| `logearn_interaction_z` | 15.2x | 22k | 0.0478 | 2.5 | 52.4x |
| `brms_custom_vreal` | 14.6x | 10.2k | 0.0189 | 2.34 | 123x |
| `grsm_latent_reg_irt` | 14.6x | 63.1k | 3.52 | 55.6 | 15.8x |
| `ch16_m16_1` | 14.2x | 301k | 0.599 | 10.3 | 17.2x |
| `ch14_m14_6` | 13.6x | 21.6k | 0.191 | 8.51 | 44.5x |
| `ch14_m14_6x` | 13.5x | 21.6k | 0.19 | 8.5 | 44.7x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.3x | 68.5k | 1.56 | 22.5 | 14.4x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.3x | 47.3k | 1.08 | 15.9 | 14.7x |
| `ch14_m14_5` | 13.2x | 12k | 0.0191 | 1.88 | 98.7x |
| `logearn_height_male` | 13.1x | 189k | 0.281 | 5.27 | 18.8x |
| `logearn_logheight_male` | 13.1x | 715k | 1.04 | 15.2 | 14.6x |
| `cm_betadiscrete` | 12.8x | 9.91k | 1.83 | 26.6 | 14.5x |
| `rbioacc_odetk` | 12.7x | 20.4k | 0.419 | 10.5 | 25.1x |
| `multi_occupancy` | 12.4x | 98.9k | 0.552 | 11.2 | 20.3x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.04 | 15 | 14.4x |
| `dogs` | 12.2x | 20.7k | 0.132 | 4.05 | 30.7x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.32 | 29.8 | 12.8x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12x | 125k | 4.94 | 62 | 12.5x |
| `brms_hurdle_lognormal` | 11.7x | 12.5k | 0.0154 | 2.42 | 158x |
| `ch09_m5_8s` | 11.3x | 1.37M | 0.278 | 4.81 | 17.3x |
| `brms_logistic_normal` | 10.7x | 13.6k | 0.0388 | 5.57 | 144x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.238 | 4.21 | 17.7x |
| `kidscore_interaction_z` | 10.6x | 24k | 0.0306 | 2.09 | 68.4x |
| `nes` | 10.5x | 90.8k | 0.654 | 8.69 | 13.3x |
| `kidscore_interaction` | 10.4x | 178k | 0.172 | 3.48 | 20.2x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0247 | 1.95 | 78.9x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0222 | 1.94 | 87.4x |
| `kidscore_mom_work` | 10.2x | 40.5k | 0.0464 | 2.08 | 44.9x |
| `brms_mv_rescor` | 9.9x | 13.3k | 0.0236 | 5.25 | 223x |
| `walker_rw1_model` | 9.8x | 16.9k | 0.163 | 6.01 | 37x |
| `ch14_m14_4` | 9.67x | 9.05k | 0.0146 | 1.76 | 120x |
| `ch14_m14_4x` | 9.63x | 9.05k | 0.0154 | 1.76 | 114x |
| `brms_se` | 9.54x | 7.2k | 0.0093 | 2.33 | 250x |
| `logearn_height` | 9.48x | 138k | 0.17 | 3.13 | 18.5x |
| `log10earn_height` | 9.38x | 143k | 0.172 | 3.13 | 18.1x |
| `earn_height` | 9.19x | 150k | 0.184 | 3.31 | 18x |
| `rats_model` | 9.07x | 54.5k | 0.0439 | 2.14 | 48.8x |
| `rstanarm_glm_gaussian` | 9.06x | 14.9k | 0.0329 | 23.6 | 718x |
| `brms_fcor` | 9.04x | 9.87k | 0.0251 | 3.93 | 157x |
| `kidscore_momhsiq` | 8.59x | 90.5k | 0.0755 | 2.31 | 30.6x |
| `brms_nonlinear` | 8.54x | 10.9k | 0.0127 | 2.74 | 216x |
| `normal_mixture_k` | 8.53x | 243k | 11.1 | 97.2 | 8.73x |
| `cm_ddm` | 8.48x | 44.5k | 315 | 2.69e+03 | 8.55x |
| `brms_weights` | 8.35x | 9.98k | 0.0134 | 2.33 | 174x |
| `brms_zi_poisson` | 8.3x | 11.5k | 0.0206 | 2.2 | 107x |
| `brms_binomial` | 8.26x | 7.52k | 0.0113 | 2.42 | 214x |
| `examplemodels_arch1` | 8.09x | 13.8k | 0.0176 | 1.33 | 75.9x |
| `logmesquite_logvash` | 8x | 93.7k | 0.0284 | 2.3 | 80.9x |
| `mesquite` | 7.98x | 160k | 0.0485 | 2.17 | 44.8x |
| `brms_mono` | 7.89x | 20.4k | 0.0178 | 2.85 | 161x |
| `logmesquite` | 7.88x | 56.4k | 0.0236 | 2.02 | 85.7x |
| `brms_mo_simo_prior` | 7.82x | 21.3k | 0.0178 | 2.88 | 161x |
| `logmesquite_logvas` | 7.82x | 92.3k | 0.0321 | 2.35 | 73.3x |
| `brms_car_icar` | 7.74x | 1.7M | 0.385 | 6.14 | 15.9x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.55x | 8.49k | 0.0107 | 2.54 | 239x |
| `hdbayes_pwe_npp` | 7.46x | 28.1k | 0.0528 | 3.78 | 71.6x |
| `brms_nl_noloop` | 7.4x | 52.6k | 0.0245 | 2.87 | 117x |
| `brms_car_esicar` | 7.37x | 28.9k | 0.0189 | 3.4 | 180x |
| `sesame_one_pred_a` | 7.37x | 15.5k | 0.0138 | 1.62 | 117x |
| `brms_gp_approx` | 7.36x | 34k | 0.0211 | 4.15 | 197x |
| `brms_spline_s` | 7.31x | 37.6k | 0.0198 | 3.36 | 170x |
| `examplemodels_ms` | 7.29x | 27.4k | 19.2 | 79.8 | 4.15x |
| `brms_pois_fixed` | 7.07x | 24k | 0.0179 | 2.16 | 121x |
| `ch13_m13_7nc` | 7.05x | 7.88k | 0.00779 | 1.21 | 156x |
| `multinma_ndmm_mspline` | 6.99x | 35.4k | 0.174 | 27.7 | 159x |
| `brms_hurdle_gamma` | 6.98x | 13.3k | 0.0179 | 2.42 | 135x |
| `brms_spline_t2` | 6.96x | 38.1k | 0.0286 | 3.89 | 136x |
| `brms_s_by` | 6.94x | 70.7k | 0.0634 | 5.09 | 80.3x |
| `brms_lognormal` | 6.93x | 8.28k | 0.0113 | 2.55 | 226x |
| `logmesquite_logva` | 6.91x | 58.7k | 0.0233 | 2.02 | 86.7x |
| `brms_pois_re` | 6.89x | 192k | 0.205 | 4.99 | 24.3x |
| `ch15_m15_9` | 6.88x | 11.3k | 0.025 | 2.01 | 80.6x |
| `ch15_m15_8` | 6.87x | 10.7k | 0.0245 | 1.84 | 75.2x |
| `mlumr_survival_relaxed` | 6.86x | 96.9k | 1.96 | 18.8 | 9.61x |
| `brms_wiener` | 6.81x | 14.7k | 0.0659 | 2.86 | 43.3x |
| `bmgarch_bekk_arma` | 6.72x | 414k | 28.3 | 207 | 7.31x |
| `brms_zi_binomial` | 6.64x | 10.2k | 0.0164 | 2.24 | 136x |
| `brms_s_cc` | 6.61x | 30.5k | 0.0166 | 3.19 | 192x |
| `brms_pois_re2` | 6.61x | 173k | 0.304 | 5.98 | 19.7x |
| `brms_invgaussian` | 6.59x | 16.3k | 0.0144 | 2.55 | 177x |
| `kidscore_momiq` | 6.58x | 60.1k | 0.0445 | 1.87 | 42x |
| `examplemodels_sur` | 6.42x | 30.2k | 0.117 | 4.83 | 41.4x |
| `brms_re_pois` | 6.36x | 30k | 0.0176 | 3.4 | 193x |
| `brms_t2_by` | 6.31x | 36.4k | 0.0457 | 4.89 | 107x |
| `kidscore_momhs` | 6.28x | 24.8k | 0.0318 | 1.73 | 54.5x |
| `brms_car` | 6.27x | 30.6k | 0.0217 | 3.27 | 151x |
| `brms_me` | 6.26x | 57.9k | 0.0298 | 3.07 | 103x |
| `brms_zi_negbin` | 6.23x | 20.5k | 0.0358 | 2.37 | 66.3x |
| `walker_rw1_model_naive` | 6.2x | 453k | 1.27 | 11.1 | 8.76x |
| `brms_cumulative_cauchit` | 6.16x | 20.7k | 0.0228 | 2.56 | 113x |
| `oncobayes2_blrm_exnex_sa` | 6.13x | 25.3k | 0.0412 | 12.5 | 303x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.99x | 17.3k | 0.00995 | 2.27 | 228x |
| `ch09_mp` | 5.97x | 38.9k | 0.00859 | 1.16 | 135x |
| `beeguts_guts_sd` | 5.97x | 18.9k | 3.23 | 23.6 | 7.3x |
| `brms_mm` | 5.93x | 26.6k | 0.0194 | 3.57 | 184x |
| `brms_mm_weights` | 5.93x | 27.8k | 0.0203 | 3.57 | 176x |
| `brms_gp_by_approx` | 5.91x | 37.2k | 0.033 | 5.01 | 152x |
| `brms_re_slope` | 5.83x | 53.4k | 0.0343 | 5.88 | 172x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.79x | 23.8k | 0.0744 | 2.6 | 35x |
| `brms_mv_shared_re` | 5.78x | 36.8k | 0.0342 | 6.17 | 181x |
| `brms_mixture` | 5.7x | 303k | 0.371 | 5.72 | 15.4x |
| `brms_dist_sigma_re` | 5.7x | 29.4k | 0.0247 | 3.83 | 155x |
| `brms_dist_sigma` | 5.69x | 10.7k | 0.0133 | 2.68 | 202x |
| `brms_mmc` | 5.68x | 35.4k | 0.037 | 6.06 | 164x |
| `seeds_centered_model` | 5.68x | 41.5k | 0.0239 | 2.75 | 115x |
| `brms_me2_nomecor` | 5.68x | 50.4k | 0.0401 | 3.41 | 85.1x |
| `GLM_Binomial_model` | 5.62x | 13.3k | 0.0123 | 2.3 | 186x |
| `election88_full` | 5.62x | 429k | 75 | 424 | 5.65x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.6x | 192k | 9.81 | 75 | 7.64x |
| `brms_re_gauss` | 5.59x | 29.1k | 0.0176 | 3.46 | 197x |
| `brms_gr_by` | 5.54x | 33.2k | 0.0209 | 3.85 | 184x |
| `aalto_lin` | 5.53x | 18.2k | 0.0101 | 2.04 | 202x |
| `aalto_lin_std` | 5.53x | 11k | 0.00962 | 2.28 | 237x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.51x | 1.03M | 3.99 | 25.6 | 6.4x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.47x | 163k | 8.34 | 65.5 | 7.85x |
| `ch15_m15_1` | 5.46x | 30.7k | 0.0187 | 2.21 | 118x |
| `brms_cox_cens` | 5.44x | 22.1k | 0.0285 | 4.03 | 142x |
| `brms_gauss_re` | 5.43x | 41.3k | 0.0455 | 3.94 | 86.7x |
| `ch15_m15_5` | 5.4x | 21.5k | 0.0149 | 2.23 | 150x |
| `brms_arma` | 5.32x | 42.2k | 0.0442 | 3.36 | 76.2x |
| `dogs_log` | 5.3x | 12.1k | 0.116 | 2.73 | 23.5x |
| `brms_acat` | 5.24x | 12.2k | 0.353 | 4.51 | 12.8x |
| `brms_mixture_theta` | 5.22x | 80.4k | 0.145 | 4.07 | 28.1x |
| `brms_hurdle_cumulative` | 5.2x | 11.2k | 0.0272 | 3.06 | 113x |
| `brms_acat_cs` | 5.13x | 18.3k | 0.633 | 7.08 | 11.2x |
| `brms_gev` | 5.06x | 12.2k | 0.0236 | 2.68 | 114x |
| `ch15_m15_6` | 5.04x | 15.6k | 0.0166 | 1.92 | 116x |
| `ldaK2` | 4.97x | 19.8k | 0.461 | 4.8 | 10.4x |
| `ch13_m13_7` | 4.96x | 19.9k | 0.00815 | 1.18 | 144x |
| `brms_index_mi` | 4.96x | 18.6k | 0.018 | 3.09 | 172x |
| `low_dim_gauss_mix` | 4.91x | 14k | 0.31 | 3.5 | 11.3x |
| `brms_cumulative_probit` | 4.89x | 13.7k | 0.0235 | 2.63 | 112x |
| `brms_ar` | 4.88x | 10.4k | 0.0174 | 3.12 | 180x |
| `ch15_m15_2` | 4.88x | 32.4k | 0.0246 | 2.48 | 101x |
| `brms_gp_matern32` | 4.87x | 133k | 0.808 | 10.3 | 12.8x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.87x | 34.3k | 0.185 | 13 | 70.4x |
| `brms_gr_student` | 4.86x | 52.2k | 0.0308 | 4.14 | 134x |
| `seeds_model` | 4.83x | 38.4k | 0.0225 | 2.49 | 111x |
| `brms_mi_trunc_lb` | 4.82x | 37.9k | 0.0608 | 3.51 | 57.7x |
| `brms_cox` | 4.81x | 30.6k | 0.0257 | 3.08 | 120x |
| `brms_hurdle_pois` | 4.77x | 10.4k | 0.0223 | 2.21 | 99.3x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.7x | 44.4k | 0.993 | 6.53 | 6.58x |
| `seeds_stanified_model` | 4.7x | 42.2k | 0.0247 | 2.41 | 97.4x |
| `ch11_m_pois` | 4.69x | 6.85k | 0.00832 | 1.4 | 168x |
| `brms_nlf` | 4.67x | 9.42k | 0.0149 | 2.82 | 189x |
| `hbayesdm_gng_m4` | 4.65x | 67.7k | 5.64 | 33.2 | 5.88x |
| `ch14_m14_1` | 4.65x | 37.6k | 0.0682 | 6.71 | 98.4x |
| `GLMM1_model` | 4.59x | 32.8k | 0.247 | 3.33 | 13.5x |
| `brms_categorical_re` | 4.59x | 34.6k | 0.0681 | 4.63 | 68x |
| `brms_multinomial` | 4.57x | 12.9k | 0.0403 | 3.03 | 75.1x |
| `brms_me2` | 4.53x | 71.6k | 0.0801 | 5.99 | 74.8x |
| `brms_re_bern` | 4.5x | 27.4k | 0.0186 | 3.54 | 190x |
| `kilpisjarvi` | 4.49x | 1.12M | 0.186 | 2.34 | 12.6x |
| `extra_hurdle_poisson` | 4.41x | 8.4k | 0.00933 | 1.47 | 157x |
| `brms_sar` | 4.32x | 10.9k | 0.0319 | 3 | 94.1x |
| `logmesquite_logvolume` | 4.3x | 12.4k | 0.0103 | 1.8 | 174x |
| `normal_mixture` | 4.29x | 7.96k | 0.178 | 2.03 | 11.4x |
| `stanguide_copula` | 4.27x | 13.5k | 0.091 | 4.19 | 46x |
| `ldaK5` | 4.15x | 1.76M | 2.58e+03 | 1.08e+04 | 4.17x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 582 | 2.38e+03 | 4.1x |
| `aalto_grp_prior_mean` | 4.07x | 19.3k | 0.011 | 2.14 | 194x |
| `brms_cens` | 4.04x | 10.8k | 0.0196 | 3.17 | 162x |
| `rstanarm_glmer_bernoulli` | 4.04x | 57.3k | 0.272 | 15.4 | 56.7x |
| `cm_exgaussian` | 4.02x | 14k | 0.143 | 3.25 | 22.8x |
| `brms_rate` | 4.02x | 7.8k | 0.0116 | 2.46 | 212x |
| `brms_sar_error` | 3.98x | 11.4k | 0.0342 | 3.06 | 89.3x |
| `Mh_model` | 3.97x | 53.8k | 0.537 | 4.37 | 8.13x |
| `aalto_grp_aov` | 3.96x | 12.5k | 0.00868 | 2.03 | 234x |
| `brms_ma` | 3.94x | 11.1k | 0.0189 | 3.14 | 166x |
| `radon_county` | 3.91x | 48.8k | 1.25 | 6.06 | 4.84x |
| `eight_schools_centered` | 3.9x | 32.4k | 0.0118 | 1.92 | 163x |
| `bayesdfa_dfa_gp` | 3.87x | 86.1k | 0.24 | 32.5 | 135x |
| `blr` | 3.86x | 32.4k | 0.0166 | 2.14 | 129x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.83x | 33.7k | 0.229 | 4.92 | 21.4x |
| `ch11_m11_9` | 3.83x | 5.08k | 0.00847 | 1.49 | 175x |
| `Mth_model` | 3.82x | 33.9k | 0.899 | 6.81 | 7.57x |
| `ctsem_ctsm_post4_100` | 3.73x | 616k | 7.4e+03 | 2.77e+04 | 3.74x |
| `lsat_model` | 3.67x | 40.8k | 1.08 | 6.5 | 6.04x |
| `brms_hurdle_negbin` | 3.66x | 15.2k | 0.049 | 2.39 | 48.8x |
| `ch09_m9_3` | 3.65x | 10.8k | 0.00869 | 1.41 | 162x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.65x | 1.45M | 2.41 | 11.3 | 4.71x |
| `brms_gp_by_gr` | 3.62x | 59.6k | 0.181 | 8.66 | 47.8x |
| `bym2_offset_only` | 3.61x | 202k | 6.08 | 25.2 | 4.14x |
| `hierarchical_gp` | 3.59x | 352k | 4.33 | 24.4 | 5.62x |
| `brms_mi_nhanes` | 3.58x | 312k | 0.177 | 4.16 | 23.5x |
| `sir` | 3.57x | 127k | 9.16 | 35.4 | 3.87x |
| `examplemodels_kidney` | 3.56x | 183k | 0.499 | 4.62 | 9.25x |
| `accel_gp` | 3.54x | 1.5M | 3.91 | 18.7 | 4.78x |
| `Survey_model` | 3.54x | 11.1k | 0.222 | 2.66 | 11.9x |
| `ch09_m9_2` | 3.51x | 46.7k | 0.00988 | 1.41 | 143x |
| `Mtbh_model` | 3.5x | 34.3k | 0.469 | 5.8 | 12.4x |
| `bayesdfa_dfa` | 3.49x | 171k | 0.189 | 32.2 | 171x |
| `brms_gamma` | 3.49x | 9.45k | 0.0142 | 2.6 | 183x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.48x | 63.3k | 1.87 | 13.8 | 7.39x |
| `ch14_m14_7` | 3.46x | 143k | 1.39 | 13.4 | 9.64x |
| `soil_incubation` | 3.46x | 203k | 2.73 | 11.7 | 4.29x |
| `brms_re_negbin` | 3.44x | 30.3k | 0.0353 | 3.68 | 104x |
| `brms_shifted_lognormal` | 3.43x | 15.1k | 0.0176 | 2.79 | 159x |
| `dogs_nonhierarchical` | 3.41x | 56.4k | 0.732 | 8.82 | 12.1x |
| `ch16_m16_4` | 3.39x | 35.3k | 0.0659 | 2.03 | 30.8x |
| `brms_zoi_beta` | 3.39x | 12.1k | 0.035 | 2.57 | 73.5x |
| `hmm_drive_1` | 3.38x | 39.6k | 1.84 | 10.1 | 5.47x |
| `brms_negbin_re` | 3.34x | 66.7k | 0.268 | 4.8 | 17.9x |
| `aalto_grp_prior_mean_var` | 3.34x | 59.3k | 0.0231 | 3.03 | 131x |
| `stanguide_cjs_history` | 3.3x | 60.8k | 0.0157 | 1.86 | 119x |
| `brms_zi_beta` | 3.29x | 10.2k | 0.0313 | 2.53 | 80.9x |
| `bmgarch_ccc` | 3.29x | 62.2k | 3.04 | 23.8 | 7.83x |
| `aalto_binomb` | 3.28x | 5.61k | 0.00836 | 1.28 | 153x |
| `pilots` | 3.26x | 551k | 0.171 | 2.69 | 15.8x |
| `accel_splines` | 3.24x | 1.86M | 5.56 | 21.6 | 3.89x |
| `brms_student` | 3.24x | 12.7k | 0.0162 | 2.71 | 167x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.21x | 244k | 0.526 | 4.32 | 8.21x |
| `brms_cens_interval` | 3.19x | 8.94k | 0.0214 | 2.61 | 122x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.16x | 33.5k | 0.777 | 14.6 | 18.8x |
| `ch09_m9_1` | 3.16x | 11.3k | 0.018 | 2.04 | 114x |
| `ch09_m9_1_chains4` | 3.15x | 11.3k | 0.0176 | 2.04 | 116x |
| `cm_exwald` | 3.14x | 68k | 2.94 | 12.5 | 4.27x |
| `brms_unstr` | 3.13x | 46.4k | 0.108 | 6.77 | 62.5x |
| `prophet` | 3.12x | 1.66M | 39.7 | 126 | 3.18x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.12x | 887k | 2.25 | 9.98 | 4.44x |
| `lotka_volterra` | 3.1x | 75.1k | 1.5 | 7.8 | 5.21x |
| `brms_poisson` | 3.09x | 9.85k | 0.0112 | 1.91 | 171x |
| `hier_2pl` | 3.05x | 59.4k | 8.56 | 32.3 | 3.77x |
| `rmsb_ormcon_probit` | 3.05x | 31.9k | 1.95 | 15.4 | 7.88x |
| `wells_dist` | 3.04x | 26.5k | 0.369 | 2.81 | 7.6x |
| `covid19imperial_v2` | 3.04x | 473k | 56.3 | 178 | 3.16x |
| `covid19imperial_v3` | 3.03x | 473k | 57.1 | 178 | 3.12x |
| `brms_pois_trunc_ub` | 3.01x | 21.9k | 0.196 | 2.88 | 14.7x |
| `irt_2pl` | 3.01x | 61.4k | 0.745 | 5.16 | 6.92x |
| `ch14_m14_10` | 3x | 11.2k | 1.75 | 8.39 | 4.8x |
| `brms_cumulative` | 2.97x | 9.89k | 0.088 | 2.82 | 32x |
| `hmm_gaussian` | 2.95x | 63.9k | 6.27 | 22.3 | 3.55x |
| `cm_geg` | 2.95x | 54k | 1.23 | 6.55 | 5.31x |
| `rmsb_ormcon_logistic` | 2.93x | 30.8k | 1.57 | 14.1 | 9.01x |
| `cm_bisa` | 2.93x | 27.9k | 0.459 | 4.43 | 9.64x |
| `ch15_m15_7` | 2.91x | 28k | 0.137 | 7.08 | 51.9x |
| `GLMM_Poisson_model` | 2.89x | 75.6k | 0.055 | 3.02 | 54.9x |
| `surgical_model` | 2.89x | 22.2k | 0.0144 | 2.23 | 154x |
| `brms_mi_lognormal` | 2.88x | 14.8k | 0.02 | 3.47 | 174x |
| `ch14_m14_8nc` | 2.86x | 263k | 0.353 | 5.99 | 17x |
| `cm_lba2` | 2.85x | 140k | 7.17 | 24 | 3.35x |
| `ch14_m14_9` | 2.85x | 12.5k | 1.94 | 8.67 | 4.48x |
| `nn_rbm1bJ10` | 2.82x | 2.03M | 145 | 414 | 2.85x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.82x | 27.9k | 0.154 | 3.84 | 24.9x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.79x | 51k | 0.0343 | 2.82 | 82.2x |
| `ch11_m11_10` | 2.76x | 10.7k | 0.0111 | 2.24 | 202x |
| `ch14_m14_11` | 2.75x | 12.7k | 3.08 | 11.7 | 3.78x |
| `diamonds` | 2.74x | 1.51M | 18.5 | 52.9 | 2.86x |
| `cm_logstudent` | 2.73x | 2.02M | 19.4 | 56.7 | 2.92x |
| `brms_categorical` | 2.72x | 11k | 0.0141 | 3.17 | 225x |
| `hmm_drive_0` | 2.72x | 24.5k | 1.3 | 7.49 | 5.75x |
| `logistic_regression_rhs` | 2.71x | 137k | 5.43 | 18.2 | 3.36x |
| `gp_pois_regr` | 2.71x | 396k | 0.425 | 6.19 | 14.6x |
| `iohmm_reg` | 2.71x | 462k | 59.4 | 166 | 2.8x |
| `brms_pois_trunc_both` | 2.68x | 21.9k | 0.27 | 3.27 | 12.1x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.67x | 27.3k | 0.0523 | 2.36 | 45.1x |
| `ch13_m13_4nc` | 2.67x | 75.5k | 0.679 | 4.05 | 5.97x |
| `hdbayes_lm_npp` | 2.63x | 88.7k | 0.0915 | 6.49 | 70.9x |
| `hmm_example` | 2.62x | 25.1k | 0.278 | 3.86 | 13.9x |
| `ch15_m15_3` | 2.62x | 7.74k | 0.0992 | 1.75 | 17.7x |
| `ch14_m14_3` | 2.62x | 65.2k | 0.554 | 6.66 | 12x |
| `losscurve_sislob` | 2.61x | 21.3k | 0.0315 | 3.18 | 101x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.6x | 99.2k | 0.866 | 4.65 | 5.37x |
| `examplemodels_stagnant2` | 2.6x | 56.7k | 0.0274 | 2.05 | 75x |
| `aalto_lin_std_t` | 2.6x | 13k | 0.0143 | 2.53 | 177x |
| `arma11` | 2.58x | 11.2k | 0.035 | 1.97 | 56.1x |
| `brms_frechet` | 2.57x | 33.2k | 0.0483 | 2.9 | 60.1x |
| `GLM_Poisson_model` | 2.57x | 29.5k | 0.0205 | 2.31 | 113x |
| `2pl_latent_reg_irt` | 2.55x | 51.2k | 2.9 | 12.6 | 4.36x |
| `dugongs_model` | 2.55x | 33.4k | 0.0234 | 2.01 | 86.1x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.55x | 47.5k | 5.13 | 16.5 | 3.22x |
| `ch15_m15_4` | 2.53x | 8.81k | 0.0955 | 1.74 | 18.2x |
| `brms_weibull` | 2.53x | 10.3k | 0.0217 | 2.76 | 127x |
| `cm_invgaussian` | 2.51x | 68.7k | 276 | 695 | 2.52x |
| `cm_loggamma` | 2.51x | 226k | 5.12 | 16 | 3.13x |
| `stanguide_changepoint` | 2.5x | 7.05k | 0.708 | 3.88 | 5.49x |
| `brms_cumulative_cs` | 2.5x | 22.3k | 0.561 | 4.99 | 8.9x |
| `brms_gp_expquad` | 2.49x | 52.4k | 0.329 | 7.38 | 22.5x |
| `brms_negbin_fixed` | 2.49x | 19.4k | 0.0816 | 2.59 | 31.8x |
| `cm_logweibull` | 2.49x | 90.4k | 1.35 | 6.42 | 4.75x |
| `brms_sratio_cs` | 2.46x | 20.4k | 0.869 | 5.98 | 6.88x |
| `brms_cratio_cs` | 2.44x | 13.7k | 0.589 | 5.02 | 8.52x |
| `brms_mi` | 2.42x | 15.1k | 0.0168 | 2.72 | 162x |
| `brms_weights_trunc` | 2.4x | 25.1k | 0.0852 | 2.65 | 31x |
| `Mb_model` | 2.4x | 11k | 0.258 | 2.83 | 11x |
| `bones_model` | 2.39x | 14.7k | 0.339 | 3.28 | 9.68x |
| `brms_negbinomial` | 2.38x | 1.49M | 0.938 | 4.41 | 4.7x |
| `brms_sratio` | 2.37x | 10.4k | 0.337 | 3.24 | 9.6x |
| `brms_trunc` | 2.37x | 27.2k | 0.0904 | 2.59 | 28.7x |
| `hbayesdm_prl_rp` | 2.35x | 49.6k | 4.39 | 14 | 3.18x |
| `ch13_m13_1` | 2.34x | 18.5k | 0.0211 | 1.93 | 91.5x |
| `ch09_m9_4` | 2.34x | 1.55M | 0.214 | 1.92 | 8.96x |
| `one_comp_mm_elim_abs` | 2.32x | 18.9k | 3.88 | 11.1 | 2.86x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.021 | 1.89 | 90.2x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.31x | 87.8k | 1.9 | 17.5 | 9.19x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.0844 | 3.38 | 40x |
| `cm_gamma` | 2.31x | 2.01M | 29.8 | 71.3 | 2.39x |
| `brms_exgaussian` | 2.3x | 25.1k | 0.0315 | 2.8 | 88.9x |
| `ch09_m9_5` | 2.29x | 398k | 0.0623 | 1.57 | 25.2x |
| `brms_cratio` | 2.28x | 10.4k | 0.335 | 3.17 | 9.44x |
| `examplemodels_mr_ss` | 2.27x | 9.59k | 2.51 | 7.81 | 3.11x |
| `ch14_m14_2` | 2.26x | 135k | 1.43 | 9.81 | 6.86x |
| `cm_choco` | 2.25x | 15.1k | 0.54 | 4.83 | 8.95x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0103 | 1.81 | 175x |
| `brms_cosy` | 2.24x | 14.7k | 0.0496 | 5.53 | 111x |
| `Rate_3_model` | 2.24x | 5.2k | 0.0088 | 1.28 | 146x |
| `brms_ar_cov` | 2.23x | 11.2k | 0.0435 | 6.2 | 142x |
| `ch13_m13_2` | 2.22x | 22.9k | 0.0248 | 2.11 | 85.2x |
| `brms_vonmises` | 2.22x | 730k | 0.516 | 3.64 | 7.06x |
| `garch11` | 2.21x | 23.3k | 0.101 | 2.08 | 20.7x |
| `brms_sratio_plain` | 2.21x | 15.4k | 0.504 | 3.7 | 7.34x |
| `cm_lnr` | 2.19x | 41.9k | 4.16 | 12.8 | 3.09x |
| `Rate_5_model` | 2.19x | 5.33k | 0.00909 | 1.38 | 152x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.19x | 71.2k | 13.3 | 33.9 | 2.55x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.17x | 11.2k | 0.117 | 2.37 | 20.3x |
| `gp_regr` | 2.17x | 8.82k | 0.0238 | 4.79 | 202x |
| `wells_interaction_model` | 2.15x | 32.1k | 0.321 | 2.71 | 8.44x |
| `cm_lba1` | 2.14x | 145k | 6.18 | 16.8 | 2.71x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.0393 | 2.41 | 61.3x |
| `wells_dae_model` | 2.13x | 24.2k | 0.246 | 2.56 | 10.4x |
| `cm_rdm` | 2.12x | 67.7k | 7.88 | 20.3 | 2.58x |
| `ch13_m13_3` | 2.11x | 27.8k | 0.0305 | 2.02 | 66.2x |
| `kronecker_gp` | 2.1x | 2M | 221 | 469 | 2.13x |
| `brms_mv_norescor` | 2.09x | 11.6k | 0.0158 | 2.3 | 145x |
| `cm_weibull` | 2.08x | 2.03M | 31.1 | 67.7 | 2.18x |
| `multinma_smoking_re` | 2.08x | 120k | 0.196 | 16.5 | 84.1x |
| `brms_cumulative_cloglog` | 2.07x | 20.3k | 0.042 | 2.53 | 60.2x |
| `brms_skewnormal` | 2.07x | 15.5k | 0.0293 | 2.85 | 97.3x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.07x | 30.9k | 0.337 | 4.25 | 12.6x |
| `ch11_m11_7` | 2.05x | 7.03k | 0.00989 | 1.77 | 179x |
| `brms_mv_subset` | 2.04x | 12.1k | 0.0139 | 2.3 | 165x |
| `wells_dist100ars_model` | 2.04x | 19.1k | 0.187 | 2.39 | 12.8x |
| `cm_lognormal` | 2.03x | 68k | 2.66 | 8.67 | 3.26x |
| `aalto_binom2` | 2.03x | 7.7k | 0.00952 | 1.39 | 146x |
| `brms_bernoulli` | 2.02x | 8.63k | 0.0104 | 2.07 | 198x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.02x | 21.6k | 2.33 | 7.21 | 3.09x |
| `brms_threading` | 2.02x | 11.8k | 0.0135 | 2.22 | 165x |
| `ch11_m11_5` | 2.02x | 29.3k | 0.226 | 2.49 | 11x |
| `rstanarm_glmer_nb_count` | 2x | 221k | 1.16 | 17.7 | 15.3x |
| `wells_dist100_model` | 1.99x | 11.5k | 0.112 | 2.19 | 19.5x |
| `wells_daae_c_model` | 1.96x | 17.6k | 0.203 | 2.58 | 12.7x |
| `brms_gp` | 1.94x | 47.3k | 0.612 | 7.17 | 11.7x |
| `Rate_1_model` | 1.93x | 4.69k | 0.00797 | 1.25 | 157x |
| `ch11_m11_6` | 1.93x | 16.7k | 0.0173 | 1.98 | 114x |
| `cm_invgamma` | 1.91x | 79k | 1.46 | 5.89 | 4.05x |
| `wells_dae_c_model` | 1.91x | 16.5k | 0.178 | 2.51 | 14.1x |
| `cm_lnr_bench` | 1.91x | 40.1k | 8.74 | 20.5 | 2.35x |
| `ch13_m13_6` | 1.91x | 36.1k | 0.299 | 2.95 | 9.86x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.9x | 42.6k | 0.482 | 9.46 | 19.6x |
| `aalto_binom` | 1.89x | 5.11k | 0.00755 | 1.25 | 166x |
| `Rate_2_model` | 1.89x | 7.31k | 0.0089 | 1.42 | 159x |
| `wells_dae_inter_model` | 1.89x | 12.8k | 0.157 | 2.45 | 15.6x |
| `brms_beta_binomial` | 1.87x | 10.4k | 0.0404 | 2.6 | 64.4x |
| `brms_gaussian` | 1.86x | 10.9k | 0.0113 | 2.11 | 187x |
| `rstanarm_polr` | 1.86x | 15.2k | 0.0716 | 4.92 | 68.8x |
| `stanguide_ode_adjoint` | 1.85x | 23.4k | 3.4 | 9.62 | 2.83x |
| `brms_beta` | 1.85x | 8.99k | 0.025 | 2.74 | 109x |
| `ch13_m13_4b` | 1.85x | 34.4k | 0.289 | 2.8 | 9.69x |
| `ch13_m13_4` | 1.84x | 34.4k | 0.288 | 2.92 | 10.1x |
| `ch14_m14_8` | 1.84x | 204k | 0.38 | 4.37 | 11.5x |
| `ch11_m11_11` | 1.83x | 143k | 0.0605 | 2.67 | 44.2x |
| `brms_discrete_weibull` | 1.82x | 31.8k | 0.078 | 2.41 | 30.9x |
| `cm_betagate` | 1.77x | 11.8k | 0.386 | 3.72 | 9.63x |
| `cm_invweibull` | 1.77x | 87.1k | 1.84 | 6.29 | 3.43x |
| `aalto_bern` | 1.76x | 5.11k | 0.00865 | 1.44 | 166x |
| `Rate_4_model` | 1.74x | 8.3k | 0.009 | 1.39 | 155x |
| `ch13_m13_5` | 1.72x | 18.9k | 0.141 | 2.45 | 17.4x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.72x | 334k | 31.6 | 60.5 | 1.91x |
| `ch11_m11_4` | 1.7x | 16.5k | 0.123 | 2.17 | 17.6x |
| `examplemodels_ssm` | 1.68x | 186k | 0.104 | 2.32 | 22.4x |
| `ch12_m12_1` | 1.64x | 11.8k | 0.0193 | 2.21 | 114x |
| `hbayesdm_igt_pvl_delta` | 1.62x | 112k | 3.61 | 9.83 | 2.72x |
| `ch12_m12_2` | 1.58x | 64.2k | 0.0569 | 3.14 | 55.2x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `7a6bb2acd5e8e3fb` (2026-12-26).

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
With loop vectorization on, the median model's gradient is 3.55x faster in Stanli than in CmdStan, against 3.97x for default CmdStan. The speedup changes by more than 10% on 141 of 357 models: it shrinks on 133 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 34.1x | 8.16x |
| `brms_nonlinear` | 8.54x | 3.54x |
| `dogs` | 12.2x | 5.37x |
| `blr` | 3.86x | 1.8x |
| `brms_nl_noloop` | 7.4x | 3.53x |
| `election88_full` | 5.62x | 2.69x |
| `logistic_regression_rhs` | 2.71x | 1.31x |
| `ch14_m14_5` | 13.2x | 6.41x |
| `ch14_m14_4` | 9.67x | 5.11x |
| `ch14_m14_4x` | 9.63x | 5.11x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 164 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `GLM_Poisson_model`, `M0_model`, `Mb_model`, `Mh_model`, `Mt_model`, `Mtbh_model`, `Mth_model`, `Rate_1_model`, `Rate_2_model`, `Rate_3_model`, `Rate_4_model`, `Rate_5_model`, `Survey_model`, `aalto_bern`, `aalto_binom`, `aalto_binom2`, `aalto_binomb`, `aalto_grp_prior_mean`, `aalto_lin`, `aalto_lin_std`, `brms_frechet`, `brms_gamma`, `brms_gauss_re`, `brms_gaussian`, `brms_gev`, `brms_gp`, `brms_gp_approx`, `brms_gp_by_approx`, `brms_gp_matern32`, `brms_weights`, `brms_weights_trunc`, `brms_wiener`, `brms_zi_asymlaplace`, `brms_zi_beta`, `brms_zi_binomial`, `brms_zi_negbin`, `brms_zi_poisson`, `brms_zoi_beta`, `bym2_offset_only`, `ch09_m5_8s`, `ch09_m5_8s2`, `ch09_m9_1`, `ch09_m9_4`, `ch09_m9_5`, `ch09_mp`, `ch11_m11_10`, `ch11_m11_11`, `ch11_m11_4`, `ch11_m11_5`, `ch11_m11_6`, `ch11_m11_7`, `ch11_m11_8`, `ch11_m11_9`, `ch12_m12_5`, `ch12_m12_6`, `ch12_m12_7`, `ch13_m13_1`, `ch13_m13_2`, `ch13_m13_4`, `ch13_m13_4b`, `ch13_m13_4nc`, `ch13_m13_5`, `ch13_m13_6`, `ch13_m13_7`, `ch14_m14_3`, `ch14_m14_4`, `ch14_m14_4x`, `dogs_log`, `dogs_nonhierarchical`, `garch11`, `hbayesdm_igt_pvl_delta`, `kidscore_momhsiq`, `kilpisjarvi`, `kronecker_gp`, `ldaK2`, `ldaK5`, `log10earn_height`, `logearn_height`, `nn_rbm1bJ100`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `seeds_centered_model`, `seeds_model`, `seeds_stanified_model`, `sesame_one_pred_a`, `sir`, `soil_incubation`, `stanguide_changepoint`, `stanguide_cjs_history`, `stanguide_copula`, `stanguide_integrate_1d_normal`, `stanguide_map_rect_logistic`, `stanguide_ode_adjoint`, `state_space_stochastic_level_stochastic_seasonal`, `surgical_model`, `walker_rw1_model`, `walker_rw1_model_naive` are from run `c8bdba428aece950` (2026-12-26). `ch09_m9_1_chains4`, `ch14_m14_1`, `ch14_m14_10`, `ch14_m14_11`, `ch14_m14_2`, `ch14_m14_5`, `cm_logstudent`, `cm_logweibull`, `cm_rdm`, `cm_weibull`, `covid19imperial_v2`, `covid19imperial_v3`, `ctsem_ctsm`, `ctsem_ctsm_400`, `ctsem_ctsm_post4_100`, `diamonds`, `dogs`, `dogs_hierarchical`, `hbayesdm_prl_rp`, `hier_2pl`, `hierarchical_gp`, `hmm_drive_0`, `hmm_drive_1`, `hmm_example`, `hmm_gaussian`, `iohmm_reg`, `irt_2pl`, `kidscore_interaction`, `kidscore_interaction_c`, `kidscore_interaction_c2`, `kidscore_interaction_z`, `kidscore_mom_work`, `kidscore_momhs` are from run `72b46aed2c87e614` (2026-12-26). `aalto_lin_std_t`, `aalto_poisson_hurdle`, `brms_cox_cens`, `brms_cratio`, `brms_cratio_cs`, `brms_cumulative`, `brms_cumulative_cauchit`, `brms_cumulative_cloglog`, `brms_cumulative_cs`, `brms_cumulative_probit`, `brms_custom_vint`, `brms_custom_vreal`, `brms_dirichlet`, `brms_fcor`, `ch09_m9_2`, `ch09_m9_3`, `ch13_m13_3`, `ch13_m13_7nc`, `hdbayes_lm_npp`, `hdbayes_pwe_npp` are from run `8da5a5c04a697882` (2026-12-26). The rerun was flagged again for `brms_cox_cens`, `brms_cratio`, `brms_cratio_cs`, `brms_cumulative`, `brms_cumulative_cauchit`, `brms_cumulative_cloglog`, `brms_cumulative_cs`, `brms_cumulative_probit`, `brms_custom_vint`, `brms_custom_vreal`, `brms_dirichlet`, `brms_fcor`, `ch09_m9_2`, `ch09_m9_3`, `ch13_m13_3`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`5cc1e5302160dba70473cf1127470d81ea04620c`<!--/gen-->; tracked differences and executable hashes in manifests |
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
