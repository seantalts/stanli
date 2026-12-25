# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.87x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.70x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->41x<!--/gen--> faster**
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
| `ch12_m12_4` | 4.17e+03x | 18.6k | 0.0233 | 45 | 1.93e+03x |
| `aalto_poisson_hurdle` | 408x | 6.92k | 0.017 | 2.31 | 136x |
| `ch12_m12_3` | 202x | 10.8k | 0.0126 | 1.6 | 127x |
| `ch12_m12_3_alt` | 183x | 11k | 0.0126 | 1.58 | 125x |
| `M0_model` | 129x | 7.46k | 0.0127 | 1.71 | 134x |
| `examplemodels_dlm_nile` | 78.4x | 10.1k | 0.0305 | 9.96 | 326x |
| `Mt_model` | 60.5x | 11k | 0.0189 | 2.68 | 142x |
| `nes_logit_model` | 58.5x | 17.8k | 0.00957 | 2.06 | 216x |
| `radon_pooled` | 33.4x | 9.33k | 0.116 | 4.79 | 41.4x |
| `aalto_poisson_simple` | 30.6x | 5.02k | 0.00955 | 1.56 | 163x |
| `arK` | 30.5x | 59.1k | 0.0353 | 2.54 | 72x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.9x | 19k | 3.22 | 96.3 | 29.9x |
| `brms_com_poisson` | 27.7x | 42.5k | 0.0573 | 3.63 | 63.3x |
| `gpcm_latent_reg_irt` | 22.5x | 69k | 5.2 | 107 | 20.5x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0545 | 2.04 | 37.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22x | 77.7k | 2.21 | 49.7 | 22.5x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.4x | 100k | 2.88 | 63.1 | 21.9x |
| `ch12_m12_7` | 19x | 48.6k | 6.86 | 132 | 19.3x |
| `ch12_m12_6` | 19x | 111k | 17.7 | 321 | 18.1x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.7x | 50.6k | 1.29 | 25.5 | 19.7x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.7x | 81.2k | 2.06 | 40 | 19.4x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.7x | 28.5k | 13.5 | 259 | 19.3x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.55 | 30 | 19.3x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.4x | 52.9k | 1.35 | 26 | 19.3x |
| `ch12_m12_5` | 18.1x | 37.4k | 5.63 | 104 | 18.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.9x | 102k | 2.63 | 48.6 | 18.5x |
| `brms_zi_asymlaplace` | 17.7x | 28.3k | 0.0183 | 2.54 | 139x |
| `ctsem_ctsm_400` | 17x | 1.89M | 2.25e+03 | 3.84e+04 | 17.1x |
| `ctsem_ctsm` | 16.9x | 1.08M | 133 | 2.33e+03 | 17.6x |
| `brms_asymlaplace` | 15.6x | 23.4k | 0.0214 | 2.45 | 114x |
| `logearn_interaction` | 15.4x | 322k | 0.597 | 10.7 | 17.9x |
| `brms_custom_vreal` | 15.1x | 10.2k | 0.0114 | 2.34 | 205x |
| `logearn_interaction_z` | 15.1x | 22k | 0.0479 | 2.51 | 52.4x |
| `grsm_latent_reg_irt` | 14.8x | 63.1k | 3.57 | 56.6 | 15.8x |
| `ch16_m16_1` | 14.1x | 301k | 0.603 | 10.2 | 17x |
| `ch14_m14_6` | 13.8x | 21.6k | 0.191 | 8.54 | 44.8x |
| `ch14_m14_6x` | 13.7x | 21.6k | 0.19 | 8.55 | 44.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.4x | 68.5k | 1.57 | 22.7 | 14.5x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.4x | 47.3k | 1.08 | 15.9 | 14.7x |
| `ch14_m14_5` | 13.3x | 12k | 0.0188 | 1.88 | 100x |
| `logearn_height_male` | 13.1x | 189k | 0.284 | 5.37 | 18.9x |
| `logearn_logheight_male` | 13x | 715k | 1.05 | 15.3 | 14.5x |
| `rbioacc_odetk` | 12.7x | 20.4k | 0.432 | 10.7 | 24.7x |
| `cm_betadiscrete` | 12.6x | 9.91k | 1.85 | 26.5 | 14.4x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.05 | 15.1 | 14.4x |
| `multi_occupancy` | 12.3x | 98.9k | 0.555 | 11.2 | 20.1x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.34 | 30.5 | 13x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 5.02 | 62.4 | 12.4x |
| `brms_hurdle_lognormal` | 11.6x | 12.5k | 0.0146 | 2.42 | 166x |
| `ch09_m5_8s` | 11.2x | 1.37M | 0.279 | 4.79 | 17.2x |
| `brms_logistic_normal` | 11x | 13.6k | 0.0375 | 5.58 | 149x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.237 | 4.2 | 17.7x |
| `kidscore_interaction_c2` | 10.6x | 17.7k | 0.0246 | 1.95 | 79.4x |
| `kidscore_interaction_z` | 10.4x | 24k | 0.0303 | 2.08 | 68.7x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0218 | 1.94 | 89.2x |
| `kidscore_mom_work` | 10.4x | 40.5k | 0.0449 | 2.08 | 46.3x |
| `kidscore_interaction` | 10.3x | 178k | 0.171 | 3.46 | 20.3x |
| `nes` | 10.3x | 90.8k | 0.664 | 8.73 | 13.1x |
| `brms_mv_rescor` | 10x | 13.3k | 0.023 | 5.25 | 229x |
| `walker_rw1_model` | 9.99x | 16.9k | 0.163 | 6.05 | 37.1x |
| `ch14_m14_4` | 9.81x | 9.05k | 0.0153 | 1.76 | 116x |
| `ch14_m14_4x` | 9.63x | 9.05k | 0.0158 | 1.76 | 112x |
| `logearn_height` | 9.52x | 138k | 0.168 | 3.13 | 18.6x |
| `dogs` | 9.47x | 20.7k | 0.167 | 4.06 | 24.4x |
| `brms_se` | 9.34x | 7.2k | 0.00934 | 2.33 | 249x |
| `rats_model` | 9.27x | 54.5k | 0.0422 | 2.15 | 50.9x |
| `log10earn_height` | 9.25x | 143k | 0.179 | 3.13 | 17.5x |
| `earn_height` | 9.17x | 150k | 0.182 | 3.32 | 18.2x |
| `brms_fcor` | 8.9x | 9.87k | 0.025 | 3.93 | 157x |
| `rstanarm_glm_gaussian` | 8.9x | 14.9k | 0.0334 | 23.6 | 707x |
| `brms_nonlinear` | 8.73x | 10.9k | 0.0125 | 2.74 | 220x |
| `kidscore_momhsiq` | 8.68x | 90.5k | 0.0761 | 2.33 | 30.6x |
| `cm_ddm` | 8.58x | 44.5k | 316 | 2.73e+03 | 8.63x |
| `normal_mixture_k` | 8.54x | 243k | 11.2 | 97.4 | 8.73x |
| `brms_zi_poisson` | 8.51x | 11.5k | 0.019 | 2.2 | 115x |
| `examplemodels_arch1` | 8.32x | 13.8k | 0.0171 | 1.33 | 78.1x |
| `brms_weights` | 8.26x | 9.98k | 0.0124 | 2.33 | 188x |
| `brms_binomial` | 8.24x | 7.52k | 0.0111 | 2.42 | 218x |
| `logmesquite_logvas` | 8.15x | 92.3k | 0.0312 | 2.36 | 75.6x |
| `logmesquite_logvash` | 8.12x | 93.7k | 0.0286 | 2.3 | 80.3x |
| `logmesquite` | 8x | 56.4k | 0.0276 | 2.02 | 73.4x |
| `mesquite` | 7.98x | 160k | 0.0479 | 2.18 | 45.4x |
| `brms_mo_simo_prior` | 7.91x | 21.3k | 0.0183 | 2.88 | 157x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.84x | 8.49k | 0.011 | 2.54 | 231x |
| `brms_mono` | 7.81x | 20.4k | 0.0177 | 2.85 | 161x |
| `brms_car_icar` | 7.68x | 1.7M | 0.389 | 6.17 | 15.9x |
| `sesame_one_pred_a` | 7.49x | 15.5k | 0.0125 | 1.62 | 129x |
| `brms_car_esicar` | 7.45x | 28.9k | 0.0184 | 3.4 | 185x |
| `brms_nl_noloop` | 7.44x | 52.6k | 0.0238 | 2.87 | 120x |
| `brms_spline_s` | 7.38x | 37.6k | 0.0198 | 3.36 | 169x |
| `brms_gp_approx` | 7.35x | 34k | 0.0214 | 4.15 | 194x |
| `examplemodels_ms` | 7.35x | 27.4k | 19.1 | 78.9 | 4.13x |
| `hdbayes_pwe_npp` | 7.28x | 28.1k | 0.0472 | 3.78 | 80.1x |
| `brms_pois_fixed` | 7.15x | 24k | 0.0183 | 2.16 | 118x |
| `ch13_m13_7nc` | 7.1x | 7.88k | 0.00749 | 1.21 | 162x |
| `brms_hurdle_gamma` | 7.05x | 13.3k | 0.018 | 2.42 | 134x |
| `brms_lognormal` | 6.98x | 8.28k | 0.0107 | 2.55 | 238x |
| `brms_pois_re` | 6.95x | 192k | 0.203 | 4.99 | 24.6x |
| `logmesquite_logva` | 6.93x | 58.7k | 0.0178 | 2.02 | 113x |
| `ch15_m15_8` | 6.93x | 10.7k | 0.0248 | 1.84 | 74.5x |
| `brms_s_by` | 6.86x | 70.7k | 0.0644 | 5.09 | 79x |
| `mlumr_survival_relaxed` | 6.81x | 96.9k | 1.97 | 18.9 | 9.6x |
| `brms_s_cc` | 6.79x | 30.5k | 0.0166 | 3.19 | 192x |
| `brms_spline_t2` | 6.79x | 38.1k | 0.0287 | 3.89 | 135x |
| `multinma_ndmm_mspline` | 6.74x | 35.4k | 0.176 | 27.7 | 157x |
| `ch15_m15_9` | 6.73x | 11.3k | 0.0258 | 2.01 | 78.1x |
| `brms_invgaussian` | 6.68x | 16.3k | 0.0149 | 2.55 | 172x |
| `bmgarch_bekk_arma` | 6.66x | 414k | 29 | 208 | 7.17x |
| `brms_zi_binomial` | 6.64x | 10.2k | 0.0172 | 2.24 | 130x |
| `brms_wiener` | 6.64x | 14.7k | 0.066 | 2.85 | 43.2x |
| `kidscore_momiq` | 6.62x | 60.1k | 0.0455 | 1.87 | 41.1x |
| `brms_pois_re2` | 6.52x | 173k | 0.312 | 6 | 19.2x |
| `brms_re_pois` | 6.47x | 30k | 0.0186 | 3.4 | 183x |
| `examplemodels_sur` | 6.41x | 30.2k | 0.117 | 4.84 | 41.4x |
| `brms_mm_weights` | 6.32x | 27.8k | 0.019 | 3.57 | 188x |
| `walker_rw1_model_naive` | 6.31x | 453k | 1.26 | 11.3 | 8.98x |
| `kidscore_momhs` | 6.29x | 24.8k | 0.0231 | 1.73 | 74.8x |
| `brms_me` | 6.29x | 57.9k | 0.035 | 3.07 | 87.6x |
| `brms_mm` | 6.28x | 26.6k | 0.0187 | 3.57 | 190x |
| `brms_t2_by` | 6.27x | 36.4k | 0.0452 | 4.9 | 108x |
| `brms_car` | 6.26x | 30.6k | 0.0211 | 3.27 | 156x |
| `oncobayes2_blrm_exnex_sa` | 6.25x | 25.3k | 0.0481 | 12.5 | 260x |
| `brms_zi_negbin` | 6.17x | 20.5k | 0.0339 | 2.37 | 70.1x |
| <code>eight_schools_</code><br><code>noncentered</code> | 6.03x | 17.3k | 0.00955 | 2.27 | 238x |
| `brms_cumulative_cauchit` | 6x | 20.7k | 0.0226 | 2.56 | 113x |
| `beeguts_guts_sd` | 5.96x | 18.9k | 3.21 | 23.7 | 7.39x |
| `brms_dist_sigma` | 5.96x | 10.7k | 0.0144 | 2.68 | 186x |
| `brms_gp_by_approx` | 5.95x | 37.2k | 0.0333 | 5.01 | 150x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.91x | 23.8k | 0.0746 | 2.61 | 35x |
| `ch09_mp` | 5.87x | 38.9k | 0.00896 | 1.16 | 130x |
| `brms_re_slope` | 5.85x | 53.4k | 0.0346 | 5.88 | 170x |
| `seeds_centered_model` | 5.84x | 41.5k | 0.0248 | 2.76 | 111x |
| `brms_dist_sigma_re` | 5.82x | 29.4k | 0.024 | 3.84 | 160x |
| `brms_mv_shared_re` | 5.72x | 36.8k | 0.0345 | 6.17 | 179x |
| `brms_mixture` | 5.69x | 303k | 0.374 | 5.7 | 15.2x |
| `brms_mmc` | 5.67x | 35.4k | 0.0357 | 6.07 | 170x |
| `brms_me2_nomecor` | 5.65x | 50.4k | 0.0416 | 3.41 | 82.1x |
| `election88_full` | 5.6x | 429k | 75.1 | 421 | 5.61x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.59x | 1.03M | 3.97 | 25.9 | 6.53x |
| `brms_re_gauss` | 5.57x | 29.1k | 0.0175 | 3.46 | 198x |
| `GLM_Binomial_model` | 5.51x | 13.3k | 0.0125 | 2.3 | 184x |
| `aalto_lin` | 5.49x | 18.2k | 0.0103 | 2.04 | 197x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.49x | 163k | 8.47 | 66.6 | 7.86x |
| `aalto_lin_std` | 5.46x | 11k | 0.0105 | 2.28 | 217x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.46x | 192k | 10 | 74.9 | 7.47x |
| `brms_cox_cens` | 5.46x | 22.1k | 0.0231 | 4.03 | 175x |
| `brms_gr_by` | 5.41x | 33.2k | 0.0196 | 3.85 | 196x |
| `ch15_m15_5` | 5.41x | 21.5k | 0.0162 | 2.23 | 138x |
| `brms_gauss_re` | 5.41x | 41.3k | 0.0462 | 3.95 | 85.4x |
| `ch15_m15_1` | 5.36x | 30.7k | 0.0184 | 2.21 | 120x |
| `brms_arma` | 5.35x | 42.2k | 0.0436 | 3.37 | 77.3x |
| `brms_hurdle_cumulative` | 5.3x | 11.2k | 0.0266 | 3.06 | 115x |
| `brms_acat` | 5.21x | 12.2k | 0.351 | 4.5 | 12.8x |
| `brms_acat_cs` | 5.14x | 18.3k | 0.631 | 7.06 | 11.2x |
| `brms_mixture_theta` | 5.12x | 80.4k | 0.146 | 4.07 | 27.8x |
| `brms_index_mi` | 5.07x | 18.6k | 0.0176 | 3.09 | 175x |
| `ch15_m15_6` | 5.03x | 15.6k | 0.0116 | 1.92 | 166x |
| `seeds_model` | 5.01x | 38.4k | 0.0232 | 2.5 | 108x |
| `low_dim_gauss_mix` | 4.98x | 14k | 0.308 | 3.5 | 11.4x |
| `brms_gr_student` | 4.97x | 52.2k | 0.0313 | 4.14 | 132x |
| `ldaK2` | 4.96x | 19.8k | 0.462 | 4.82 | 10.4x |
| `ch13_m13_7` | 4.96x | 19.9k | 0.008 | 1.18 | 147x |
| `brms_cumulative_probit` | 4.93x | 13.7k | 0.0238 | 2.63 | 110x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.92x | 34.3k | 0.183 | 13.1 | 71.2x |
| `ch15_m15_2` | 4.9x | 32.4k | 0.0259 | 2.49 | 96x |
| `brms_gp_matern32` | 4.87x | 133k | 0.81 | 10.3 | 12.7x |
| `brms_gev` | 4.85x | 12.2k | 0.0239 | 2.68 | 112x |
| `brms_mi_trunc_lb` | 4.82x | 37.9k | 0.061 | 3.51 | 57.6x |
| `seeds_stanified_model` | 4.82x | 42.2k | 0.0237 | 2.41 | 101x |
| `brms_hurdle_pois` | 4.78x | 10.4k | 0.0204 | 2.22 | 109x |
| `brms_cox` | 4.76x | 30.6k | 0.0256 | 3.08 | 120x |
| `brms_ar` | 4.72x | 10.4k | 0.0175 | 3.12 | 179x |
| `brms_re_bern` | 4.66x | 27.4k | 0.0198 | 3.54 | 178x |
| `ch14_m14_1` | 4.66x | 37.6k | 0.0753 | 6.71 | 89.2x |
| `extra_hurdle_poisson` | 4.64x | 8.4k | 0.00958 | 1.47 | 153x |
| `GLMM1_model` | 4.64x | 32.8k | 0.247 | 3.32 | 13.5x |
| `brms_nlf` | 4.62x | 9.42k | 0.0156 | 2.82 | 181x |
| `hbayesdm_gng_m4` | 4.58x | 67.7k | 5.78 | 33.2 | 5.75x |
| `brms_multinomial` | 4.58x | 12.9k | 0.0401 | 3.03 | 75.6x |
| `kilpisjarvi` | 4.57x | 1.12M | 0.187 | 2.37 | 12.7x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.57x | 44.4k | 1.01 | 6.51 | 6.44x |
| `ch11_m_pois` | 4.53x | 6.85k | 0.00819 | 1.4 | 171x |
| `brms_categorical_re` | 4.52x | 34.6k | 0.0692 | 4.63 | 66.9x |
| `brms_me2` | 4.48x | 71.6k | 0.0805 | 5.99 | 74.4x |
| `normal_mixture` | 4.37x | 7.96k | 0.177 | 2.03 | 11.5x |
| `ch09_m9_3` | 4.36x | 10.8k | 0.00904 | 1.41 | 156x |
| `logmesquite_logvolume` | 4.34x | 12.4k | 0.00944 | 1.8 | 191x |
| `brms_sar` | 4.34x | 10.9k | 0.0325 | 3 | 92.5x |
| `stanguide_copula` | 4.33x | 13.5k | 0.0879 | 4.19 | 47.7x |
| `ldaK5` | 4.18x | 1.76M | 2.59e+03 | 1.08e+04 | 4.17x |
| `aalto_grp_prior_mean` | 4.17x | 19.3k | 0.0107 | 2.14 | 200x |
| `cm_exgaussian` | 4.13x | 14k | 0.147 | 3.26 | 22.1x |
| `brms_sar_error` | 4.12x | 11.4k | 0.0345 | 3.06 | 88.6x |
| `nn_rbm1bJ100` † | 4.1x | 5k | 584 | 2.39e+03 | 4.09x |
| `aalto_grp_aov` | 4.04x | 12.5k | 0.00895 | 2.03 | 227x |
| `eight_schools_centered` | 4.02x | 32.4k | 0.0117 | 1.92 | 165x |
| `brms_rate` | 4.01x | 7.8k | 0.0115 | 2.46 | 214x |
| `brms_cens` | 3.99x | 10.8k | 0.019 | 3.17 | 167x |
| `Mh_model` | 3.95x | 53.8k | 0.548 | 4.41 | 8.04x |
| `bayesdfa_dfa_gp` | 3.93x | 86.1k | 0.24 | 32.5 | 135x |
| `radon_county` | 3.91x | 48.8k | 1.26 | 6.05 | 4.82x |
| `blr` | 3.87x | 32.4k | 0.0177 | 2.14 | 121x |
| `Mth_model` | 3.87x | 33.9k | 0.907 | 6.88 | 7.58x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.84x | 33.7k | 0.231 | 4.92 | 21.3x |
| `ctsem_ctsm_post4_100` | 3.78x | 616k | 7.39e+03 | 2.8e+04 | 3.78x |
| `brms_ma` | 3.75x | 11.1k | 0.0189 | 3.14 | 166x |
| `brms_hurdle_negbin` | 3.75x | 15.2k | 0.0494 | 2.39 | 48.4x |
| `dogs_log` | 3.72x | 12.1k | 0.158 | 2.74 | 17.3x |
| `lsat_model` | 3.72x | 40.8k | 1.08 | 6.53 | 6.04x |
| `ch11_m11_9` | 3.72x | 5.08k | 0.00821 | 1.49 | 181x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.71x | 1.45M | 2.48 | 11.7 | 4.74x |
| `brms_gp_by_gr` | 3.69x | 59.6k | 0.181 | 8.66 | 47.8x |
| `sir` | 3.65x | 127k | 9.02 | 36.3 | 4.03x |
| `bym2_offset_only` | 3.61x | 202k | 6.06 | 25.1 | 4.14x |
| `ch09_m9_2` | 3.61x | 46.7k | 0.00974 | 1.41 | 145x |
| `brms_gamma` | 3.6x | 9.45k | 0.0184 | 2.6 | 141x |
| `hierarchical_gp` | 3.59x | 352k | 4.39 | 24.5 | 5.58x |
| `brms_mi_nhanes` | 3.59x | 312k | 0.186 | 4.18 | 22.5x |
| `bayesdfa_dfa` | 3.58x | 171k | 0.186 | 32.2 | 173x |
| `ch14_m14_7` | 3.54x | 143k | 1.37 | 13.4 | 9.72x |
| `dogs_nonhierarchical` | 3.54x | 56.4k | 0.711 | 8.87 | 12.5x |
| `accel_gp` | 3.52x | 1.5M | 4 | 18.7 | 4.68x |
| `soil_incubation` | 3.52x | 203k | 2.8 | 12 | 4.3x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.51x | 63.3k | 1.86 | 13.9 | 7.47x |
| `examplemodels_kidney` | 3.51x | 183k | 0.507 | 4.62 | 9.11x |
| `Survey_model` | 3.51x | 11.1k | 0.224 | 2.66 | 11.9x |
| `Mtbh_model` | 3.49x | 34.3k | 0.471 | 5.82 | 12.4x |
| `brms_re_negbin` | 3.46x | 30.3k | 0.0351 | 3.68 | 105x |
| `brms_zoi_beta` | 3.42x | 12.1k | 0.0344 | 2.57 | 74.7x |
| `brms_shifted_lognormal` | 3.41x | 15.1k | 0.017 | 2.79 | 165x |
| `pilots` | 3.38x | 551k | 0.174 | 2.7 | 15.6x |
| `bmgarch_ccc` | 3.37x | 62.2k | 2.99 | 24 | 8.01x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0233 | 3.03 | 130x |
| `brms_negbin_re` | 3.35x | 66.7k | 0.27 | 4.81 | 17.8x |
| `brms_zi_beta` | 3.35x | 10.2k | 0.0313 | 2.53 | 80.8x |
| `hmm_drive_1` | 3.35x | 39.6k | 1.82 | 10 | 5.52x |
| `stanguide_cjs_history` | 3.3x | 60.8k | 0.0154 | 1.86 | 121x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.29x | 244k | 0.524 | 4.34 | 8.27x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.27x | 33.5k | 0.789 | 14.7 | 18.6x |
| `arma11` | 3.26x | 11.2k | 0.0286 | 1.96 | 68.6x |
| `aalto_binomb` | 3.25x | 5.61k | 0.00788 | 1.28 | 162x |
| `brms_cens_interval` | 3.25x | 8.94k | 0.0215 | 2.61 | 122x |
| `brms_student` | 3.24x | 12.7k | 0.0161 | 2.71 | 168x |
| `accel_splines` | 3.23x | 1.86M | 5.62 | 21.8 | 3.88x |
| `prophet` | 3.19x | 1.66M | 39.7 | 129 | 3.25x |
| `ch09_m9_1` | 3.14x | 11.3k | 0.0179 | 2.04 | 114x |
| `ch16_m16_4` | 3.12x | 35.3k | 0.0706 | 2.03 | 28.8x |
| `cm_exwald` | 3.12x | 68k | 2.92 | 12.4 | 4.25x |
| `lotka_volterra` | 3.12x | 75.1k | 1.51 | 7.88 | 5.23x |
| `brms_pois_trunc_ub` | 3.11x | 21.9k | 0.194 | 2.89 | 14.9x |
| `wells_dist` | 3.11x | 26.5k | 0.373 | 2.84 | 7.61x |
| `ch09_m9_1_chains4` | 3.09x | 11.3k | 0.019 | 2.04 | 108x |
| `brms_unstr` | 3.07x | 46.4k | 0.111 | 6.76 | 61x |
| `covid19imperial_v3` | 3.07x | 473k | 56.2 | 178 | 3.17x |
| `irt_2pl` | 3.06x | 61.4k | 0.747 | 5.19 | 6.94x |
| `brms_poisson` | 3.05x | 9.85k | 0.0105 | 1.91 | 182x |
| `covid19imperial_v2` | 3.05x | 473k | 56.4 | 179 | 3.17x |
| `rmsb_ormcon_probit` | 3.05x | 31.9k | 1.98 | 15.5 | 7.83x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.03x | 887k | 2.22 | 9.75 | 4.38x |
| `hier_2pl` | 3.03x | 59.4k | 8.57 | 32.4 | 3.77x |
| `cm_bisa` | 2.98x | 27.9k | 0.452 | 4.43 | 9.8x |
| `surgical_model` | 2.95x | 22.2k | 0.0143 | 2.23 | 156x |
| `ch15_m15_7` | 2.95x | 28k | 0.135 | 7.08 | 52.6x |
| `ch14_m14_10` | 2.95x | 11.2k | 1.75 | 8.33 | 4.76x |
| `brms_cumulative` | 2.94x | 9.89k | 0.0829 | 2.82 | 34x |
| `cm_geg` | 2.93x | 54k | 1.22 | 6.48 | 5.33x |
| `brms_mi_lognormal` | 2.93x | 14.8k | 0.0214 | 3.47 | 162x |
| `hmm_gaussian` | 2.93x | 63.9k | 6.39 | 22.4 | 3.51x |
| `GLMM_Poisson_model` | 2.92x | 75.6k | 0.0543 | 3.02 | 55.7x |
| `cm_lba2` | 2.87x | 140k | 7.23 | 24.2 | 3.35x |
| `rmsb_ormcon_logistic` | 2.85x | 30.8k | 1.63 | 14.2 | 8.7x |
| `ch14_m14_9` | 2.82x | 12.5k | 1.95 | 8.62 | 4.43x |
| `nn_rbm1bJ10` | 2.81x | 2.03M | 142 | 410 | 2.9x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.8x | 51k | 0.0334 | 2.82 | 84.2x |
| `gp_pois_regr` | 2.8x | 396k | 0.421 | 6.22 | 14.8x |
| `ch14_m14_11` | 2.78x | 12.7k | 3.08 | 11.7 | 3.8x |
| `ch11_m11_10` | 2.77x | 10.7k | 0.0125 | 2.24 | 179x |
| `brms_categorical` | 2.77x | 11k | 0.0138 | 3.17 | 229x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.77x | 27.9k | 0.162 | 3.85 | 23.7x |
| `rstanarm_glmer_bernoulli` | 2.77x | 57.3k | 0.396 | 15.5 | 39x |
| `hmm_drive_0` | 2.77x | 24.5k | 1.28 | 7.51 | 5.86x |
| `ch14_m14_8nc` | 2.76x | 263k | 0.363 | 5.99 | 16.5x |
| `iohmm_reg` | 2.76x | 462k | 59.9 | 170 | 2.83x |
| `diamonds` | 2.75x | 1.51M | 18.4 | 52.7 | 2.87x |
| `brms_pois_trunc_both` | 2.72x | 21.9k | 0.272 | 3.28 | 12.1x |
| `ch13_m13_4nc` | 2.68x | 75.5k | 0.679 | 4.07 | 6x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.68x | 47.5k | 4.82 | 16.6 | 3.43x |
| `logistic_regression_rhs` | 2.68x | 137k | 5.49 | 18.5 | 3.37x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.67x | 27.3k | 0.0573 | 2.36 | 41.1x |
| `hmm_example` | 2.66x | 25.1k | 0.277 | 3.87 | 14x |
| `aalto_lin_std_t` | 2.66x | 13k | 0.0121 | 2.53 | 209x |
| `examplemodels_stagnant2` | 2.65x | 56.7k | 0.0273 | 2.05 | 75.2x |
| `cm_logstudent` | 2.65x | 2.02M | 20.2 | 57 | 2.82x |
| `hdbayes_lm_npp` | 2.65x | 88.7k | 0.0934 | 6.49 | 69.5x |
| `stanguide_changepoint` | 2.62x | 7.05k | 0.717 | 3.98 | 5.55x |
| `ch14_m14_3` | 2.61x | 65.2k | 0.552 | 6.66 | 12.1x |
| `GLM_Poisson_model` | 2.6x | 29.5k | 0.0207 | 2.31 | 112x |
| `ch15_m15_3` | 2.59x | 7.74k | 0.0991 | 1.75 | 17.7x |
| `brms_gp_expquad` | 2.58x | 52.4k | 0.321 | 7.38 | 23x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.87 | 12.7 | 4.41x |
| `brms_frechet` | 2.57x | 33.2k | 0.0483 | 2.9 | 60x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.53x | 99.2k | 0.886 | 4.63 | 5.22x |
| `cm_invgaussian` | 2.53x | 68.7k | 277 | 701 | 2.53x |
| `brms_weibull` | 2.52x | 10.3k | 0.0217 | 2.76 | 127x |
| `ch15_m15_4` | 2.51x | 8.81k | 0.094 | 1.74 | 18.5x |
| `losscurve_sislob` | 2.5x | 21.3k | 0.031 | 3.18 | 103x |
| `brms_cumulative_cs` | 2.5x | 22.3k | 0.562 | 5.02 | 8.93x |
| `brms_negbin_fixed` | 2.47x | 19.4k | 0.0829 | 2.59 | 31.3x |
| `cm_loggamma` | 2.47x | 226k | 5.13 | 16 | 3.11x |
| `brms_sratio_cs` | 2.46x | 20.4k | 0.866 | 5.98 | 6.9x |
| `cm_logweibull` | 2.45x | 90.4k | 1.42 | 6.5 | 4.57x |
| `Mb_model` | 2.43x | 11k | 0.257 | 2.84 | 11x |
| `bones_model` | 2.42x | 14.7k | 0.339 | 3.28 | 9.69x |
| `brms_mi` | 2.42x | 15.1k | 0.0165 | 2.72 | 165x |
| `brms_weights_trunc` | 2.42x | 25.1k | 0.0866 | 2.64 | 30.6x |
| `brms_cratio_cs` | 2.41x | 13.7k | 0.589 | 5 | 8.49x |
| `hbayesdm_prl_rp` | 2.4x | 49.6k | 4.39 | 14.1 | 3.22x |
| `ch09_m9_5` | 2.4x | 398k | 0.0607 | 1.57 | 25.9x |
| `brms_sratio` | 2.37x | 10.4k | 0.338 | 3.23 | 9.54x |
| `brms_negbinomial` | 2.37x | 1.49M | 0.951 | 4.45 | 4.68x |
| `brms_trunc` | 2.36x | 27.2k | 0.0916 | 2.59 | 28.3x |
| `ch09_m9_4` | 2.35x | 1.55M | 0.214 | 1.92 | 9x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.34x | 87.8k | 1.87 | 17.4 | 9.31x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.0213 | 1.89 | 89.1x |
| `cm_gamma` | 2.31x | 2.01M | 29.9 | 71.8 | 2.4x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.083 | 3.38 | 40.7x |
| `ch13_m13_1` | 2.3x | 18.5k | 0.0205 | 1.93 | 94.1x |
| `one_comp_mm_elim_abs` | 2.3x | 18.9k | 3.96 | 11.3 | 2.85x |
| `examplemodels_mr_ss` | 2.29x | 9.59k | 2.47 | 7.84 | 3.17x |
| `brms_vonmises` | 2.28x | 730k | 0.506 | 3.65 | 7.2x |
| `brms_ar_cov` | 2.28x | 11.2k | 0.0428 | 6.2 | 145x |
| `Rate_5_model` | 2.28x | 5.33k | 0.00884 | 1.38 | 157x |
| `brms_cosy` | 2.27x | 14.7k | 0.0487 | 5.53 | 114x |
| `brms_exgaussian` | 2.27x | 25.1k | 0.032 | 2.8 | 87.6x |
| `ch14_m14_2` | 2.27x | 135k | 1.45 | 9.84 | 6.78x |
| `brms_cratio` | 2.26x | 10.4k | 0.339 | 3.17 | 9.36x |
| `brms_sratio_plain` | 2.25x | 15.4k | 0.501 | 3.71 | 7.41x |
| `garch11` | 2.25x | 23.3k | 0.0973 | 2.08 | 21.4x |
| `ch13_m13_2` | 2.25x | 22.9k | 0.0238 | 2.11 | 88.6x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0105 | 1.81 | 172x |
| `cm_lnr` | 2.21x | 41.9k | 4.15 | 12.8 | 3.1x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.21x | 71.2k | 13.3 | 34.4 | 2.6x |
| `ch13_m13_3` | 2.19x | 27.8k | 0.0309 | 2.02 | 65.3x |
| `Rate_3_model` | 2.19x | 5.2k | 0.00803 | 1.28 | 160x |
| `brms_mv_norescor` | 2.17x | 11.6k | 0.0143 | 2.3 | 160x |
| `gp_regr` | 2.16x | 8.82k | 0.0227 | 4.79 | 211x |
| `cm_lba1` | 2.16x | 145k | 6.11 | 16.6 | 2.71x |
| `dugongs_model` | 2.16x | 33.4k | 0.0255 | 2.01 | 78.8x |
| `wells_interaction_model` | 2.14x | 32.1k | 0.327 | 2.72 | 8.3x |
| `kronecker_gp` | 2.13x | 2M | 219 | 475 | 2.17x |
| `cm_choco` | 2.13x | 15.1k | 0.547 | 4.79 | 8.75x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.0386 | 2.41 | 62.5x |
| `cm_rdm` | 2.12x | 67.7k | 7.95 | 20.3 | 2.55x |
| `brms_skewnormal` | 2.11x | 15.5k | 0.0293 | 2.85 | 97.3x |
| `cm_weibull` | 2.1x | 2.03M | 31.1 | 68.7 | 2.21x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.1x | 11.2k | 0.12 | 2.37 | 19.7x |
| `ch11_m11_7` | 2.09x | 7.03k | 0.00914 | 1.77 | 194x |
| `wells_dae_model` | 2.09x | 24.2k | 0.25 | 2.55 | 10.2x |
| `multinma_smoking_re` | 2.09x | 120k | 0.197 | 16.5 | 83.5x |
| `brms_mv_subset` | 2.07x | 12.1k | 0.014 | 2.31 | 165x |
| `rstanarm_glmer_nb_count` | 2.05x | 221k | 1.17 | 17.8 | 15.2x |
| `cm_lognormal` | 2.04x | 68k | 2.65 | 8.71 | 3.28x |
| `brms_cumulative_cloglog` | 2.03x | 20.3k | 0.0434 | 2.53 | 58.4x |
| `brms_threading` | 2.02x | 11.8k | 0.0123 | 2.22 | 180x |
| `ch11_m11_5` | 2.01x | 29.3k | 0.229 | 2.49 | 10.8x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.01x | 30.9k | 0.343 | 4.25 | 12.4x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2x | 21.6k | 2.4 | 7.25 | 3.02x |
| `wells_dist100ars_model` | 2x | 19.1k | 0.19 | 2.4 | 12.6x |
| `brms_bernoulli` | 1.98x | 8.63k | 0.0106 | 2.07 | 196x |
| `ch11_m11_6` | 1.98x | 16.7k | 0.0167 | 1.98 | 119x |
| `aalto_binom2` | 1.97x | 7.7k | 0.00859 | 1.39 | 161x |
| `Rate_2_model` | 1.95x | 7.31k | 0.00904 | 1.42 | 157x |
| `wells_daae_c_model` | 1.95x | 17.6k | 0.204 | 2.59 | 12.7x |
| `Rate_1_model` | 1.94x | 4.69k | 0.00836 | 1.25 | 150x |
| `wells_dist100_model` | 1.94x | 11.5k | 0.114 | 2.19 | 19.2x |
| `brms_gp` | 1.92x | 47.3k | 0.622 | 7.18 | 11.6x |
| `wells_dae_c_model` | 1.92x | 16.5k | 0.18 | 2.52 | 14x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.92x | 42.6k | 0.483 | 9.46 | 19.6x |
| `aalto_binom` | 1.91x | 5.11k | 0.00761 | 1.25 | 165x |
| `wells_dae_inter_model` | 1.9x | 12.8k | 0.158 | 2.45 | 15.6x |
| `cm_invgamma` | 1.89x | 79k | 1.46 | 5.85 | 4.02x |
| `brms_gaussian` | 1.89x | 10.9k | 0.0109 | 2.11 | 193x |
| `cm_lnr_bench` | 1.89x | 40.1k | 8.82 | 20.5 | 2.33x |
| `stanguide_ode_adjoint` | 1.87x | 23.4k | 3.44 | 9.67 | 2.81x |
| `ch13_m13_4b` | 1.87x | 34.4k | 0.289 | 2.8 | 9.72x |
| `ch11_m11_11` | 1.87x | 143k | 0.0609 | 2.68 | 43.9x |
| `rstanarm_polr` | 1.87x | 15.2k | 0.0738 | 4.93 | 66.8x |
| `ch13_m13_6` | 1.85x | 36.1k | 0.302 | 2.94 | 9.73x |
| `brms_beta_binomial` | 1.85x | 10.4k | 0.0408 | 2.6 | 63.8x |
| `ch13_m13_4` | 1.85x | 34.4k | 0.288 | 2.92 | 10.1x |
| `ch14_m14_8` | 1.82x | 204k | 0.396 | 4.38 | 11.1x |
| `brms_beta` | 1.81x | 8.99k | 0.0263 | 2.74 | 104x |
| `brms_discrete_weibull` | 1.8x | 31.8k | 0.0801 | 2.41 | 30.1x |
| `Rate_4_model` | 1.78x | 8.3k | 0.0085 | 1.39 | 164x |
| `ch11_m11_4` | 1.75x | 16.5k | 0.122 | 2.17 | 17.8x |
| `cm_betagate` | 1.74x | 11.8k | 0.391 | 3.7 | 9.47x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.73x | 334k | 31.4 | 60.8 | 1.93x |
| `ch13_m13_5` | 1.73x | 18.9k | 0.141 | 2.46 | 17.4x |
| `aalto_bern` | 1.73x | 5.11k | 0.00881 | 1.44 | 163x |
| `cm_invweibull` | 1.71x | 87.1k | 1.84 | 6.31 | 3.42x |
| `examplemodels_ssm` | 1.7x | 186k | 0.108 | 2.32 | 21.5x |
| `ch12_m12_1` | 1.65x | 11.8k | 0.025 | 2.21 | 88.2x |
| `hbayesdm_igt_pvl_delta` | 1.6x | 112k | 3.64 | 9.86 | 2.71x |
| `ch12_m12_2` | 1.59x | 64.2k | 0.0565 | 3.14 | 55.6x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `17e08ea0a5ec2a4d` (2026-12-25).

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
With loop vectorization on, the median model's gradient is 3.55x faster in Stanli than in CmdStan, against 3.99x for default CmdStan. The speedup changes by more than 10% on 150 of 357 models: it shrinks on 142 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.4x | 7.99x |
| `brms_nonlinear` | 8.73x | 3.59x |
| `dogs` | 9.47x | 4.1x |
| `blr` | 3.87x | 1.8x |
| `brms_nl_noloop` | 7.44x | 3.5x |
| `ch14_m14_5` | 13.3x | 6.4x |
| `election88_full` | 5.6x | 2.69x |
| `logistic_regression_rhs` | 2.68x | 1.3x |
| `brms_dist_sigma` | 5.96x | 3.03x |
| `ch14_m14_4` | 9.81x | 5.1x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 148 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `GLM_Poisson_model`, `M0_model`, `Mb_model`, `Mh_model`, `Mt_model`, `Mtbh_model`, `Mth_model`, `Rate_1_model`, `Rate_2_model`, `Rate_3_model`, `Rate_4_model`, `Rate_5_model`, `Survey_model`, `aalto_bern`, `aalto_binom`, `aalto_binom2`, `aalto_binomb`, `aalto_gpareto`, `aalto_grp_aov`, `aalto_grp_prior_mean`, `aalto_grp_prior_mean_var`, `aalto_lin`, `aalto_lin_std`, `aalto_lin_std_t`, `aalto_poisson_hurdle`, `aalto_poisson_simple`, `accel_gp`, `accel_splines`, `arK`, `brms_gauss_re`, `brms_gaussian`, `brms_gev`, `brms_gp`, `brms_gp_approx`, `brms_gp_by_approx`, `brms_gp_by_gr`, `brms_gp_expquad`, `brms_gp_matern32`, `brms_gr_by`, `brms_gr_student`, `brms_hurdle_cumulative`, `brms_hurdle_gamma`, `brms_hurdle_lognormal`, `brms_hurdle_negbin`, `brms_hurdle_pois`, `brms_index_mi`, `brms_invgaussian`, `brms_logistic_normal`, `brms_mixture_theta`, `brms_mm`, `brms_mm_weights`, `brms_mmc`, `brms_mo_simo_prior`, `brms_mono`, `brms_multinomial`, `brms_mv_norescor`, `brms_mv_rescor`, `brms_mv_shared_re`, `brms_mv_subset`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_negbinomial`, `brms_nl_noloop`, `brms_nlf`, `brms_re_bern`, `ch09_m9_5`, `ch09_mp`, `ch11_m11_10`, `ch11_m11_11`, `ch11_m11_4`, `ch11_m11_5`, `ch11_m11_6`, `ch11_m11_7`, `ch11_m11_8`, `ch11_m11_9`, `ch11_m_pois`, `ch12_m12_2`, `ch12_m12_3`, `cm_logstudent`, `cm_logweibull`, `cm_rdm`, `cm_weibull`, `covid19imperial_v2`, `covid19imperial_v3`, `ctsem_ctsm`, `ctsem_ctsm_400`, `ctsem_ctsm_post4_100`, `diamonds`, `dogs`, `dogs_hierarchical`, `dogs_log`, `dogs_nonhierarchical`, `dugongs_model`, `earn_height`, `eight_schools_centered`, `eight_schools_noncentered`, `election88_full`, `gp_regr`, `gpcm_latent_reg_irt`, `grsm_latent_reg_irt`, `hbayesdm_dd_hyperbolic`, `hbayesdm_gng_m4`, `hbayesdm_igt_pvl_delta`, `hbayesdm_prl_rp`, `hdbayes_lm_npp`, `hdbayes_pwe_npp`, `kidscore_momhsiq`, `kidscore_momiq`, `logearn_height`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county` are from run `8bea4d8abb38f9eb` (2026-12-25). `brms_me`, `brms_me2`, `brms_me2_nomecor`, `brms_mi`, `brms_mi_lognormal`, `brms_mi_nhanes`, `brms_mi_trunc_lb`, `brms_mixture`, `examplemodels_stochvol_optimized`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `radon_variable_intercept_slope_centered`, `radon_variable_intercept_slope_noncentered`, `stanguide_changepoint`, `stanguide_cjs_history`, `stanguide_copula`, `stanguide_integrate_1d_normal`, `stanguide_map_rect_logistic`, `stanguide_ode_adjoint`, `state_space_stochastic_level_stochastic_seasonal` are from run `9208f8eed7faee74` (2026-12-25). `arma11`, `brms_lognormal`, `brms_ma`, `ch09_m9_2`, `nn_rbm1bJ100` are from run `4a1df73a5f617d37` (2026-12-25). The rerun was flagged again for `arma11`, `brms_lognormal`, `brms_ma`, `ch09_m9_2`, `nn_rbm1bJ100`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`e21e589bd75452851c65b39a34c0319570752e34`<!--/gen-->; tracked differences and executable hashes in manifests |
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
