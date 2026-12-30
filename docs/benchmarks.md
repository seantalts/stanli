# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->415<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->4.34x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->5.17x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->39x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->36x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->415<!--/gen--> of the <!--gen:corpus_n_grad-->415<!--/gen--> models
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
| `ch12_m12_4` | 4.19e+03x | 18.6k | 0.0221 | 44.5 | 2.01e+03x |
| `aalto_poisson_hurdle` | 423x | 6.92k | 0.0169 | 2.31 | 137x |
| `ch12_m12_3` | 203x | 10.8k | 0.0123 | 1.6 | 130x |
| `ch12_m12_3_alt` | 185x | 11k | 0.0119 | 1.58 | 134x |
| `M0_model` | 135x | 7.46k | 0.0132 | 1.71 | 129x |
| `examplemodels_dlm_nile` | 76.7x | 10.1k | 0.0306 | 9.94 | 324x |
| `Mt_model` | 66.9x | 11k | 0.0188 | 2.68 | 142x |
| `nes_logit_model` | 57.5x | 17.8k | 0.00969 | 2.06 | 213x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 34.6x | 28.5k | 7.02 | 250 | 35.6x |
| `radon_pooled` | 34.1x | 9.33k | 0.116 | 4.72 | 40.7x |
| `brms_com_poisson` | 31x | 42.5k | 0.0568 | 3.74 | 66x |
| `aalto_poisson_simple` | 30.7x | 5.02k | 0.00892 | 1.56 | 175x |
| `arK` | 30.5x | 59.1k | 0.0345 | 2.53 | 73.4x |
| `dogs_hierarchical` | 29.1x | 9.37k | 0.0523 | 2.03 | 38.8x |
| <code>casestudies_stanecon_</code><br><code>joint_iv</code> | 28.5x | 28.4k | 0.111 | 10.7 | 95.9x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.6x | 19k | 3.25 | 93.1 | 28.7x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 26x | 77.7k | 1.84 | 49.1 | 26.7x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 25.3x | 100k | 2.4 | 62.2 | 25.9x |
| `ch12_m12_7` | 23x | 48.6k | 5.56 | 130 | 23.3x |
| `ch12_m12_6` | 22.6x | 111k | 14 | 315 | 22.5x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 22.1x | 50.6k | 1.06 | 24.9 | 23.3x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 22x | 81.2k | 1.72 | 39.5 | 23x |
| `radon_county_intercept` | 21.9x | 62.8k | 1.31 | 29.7 | 22.6x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 21.6x | 52.9k | 1.12 | 25.7 | 22.8x |
| `ch12_m12_5` | 21.4x | 37.4k | 4.68 | 103 | 22x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 21.3x | 102k | 2.19 | 47.9 | 21.9x |
| `gpcm_latent_reg_irt` | 19.5x | 69k | 5.46 | 103 | 18.9x |
| `ctsem_ctsm` | 18.2x | 1.08M | 121 | 2.3e+03 | 19x |
| `ctsem_ctsm_400` | 18x | 1.89M | 2.09e+03 | 3.77e+04 | 18.1x |
| `brms_zi_asymlaplace` | 17.4x | 28.3k | 0.0196 | 2.54 | 130x |
| `ch16_m16_1` | 16.5x | 301k | 0.51 | 10.3 | 20.1x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 16.4x | 68.5k | 1.26 | 22.2 | 17.6x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 15.9x | 47.3k | 0.897 | 15.5 | 17.2x |
| `logearn_interaction_z` | 15.4x | 22k | 0.0476 | 2.51 | 52.6x |
| `logearn_interaction` | 15.3x | 322k | 0.571 | 10.4 | 18.2x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 15.2x | 59.7k | 1.85 | 29.7 | 16.1x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 15.1x | 125k | 3.93 | 60.6 | 15.4x |
| `grsm_latent_reg_irt` | 14.9x | 63.1k | 3.49 | 55.5 | 15.9x |
| `brms_custom_vreal` | 14.7x | 10.2k | 0.0118 | 2.34 | 198x |
| `cm_ddm` | 14.3x | 44.5k | 187 | 2.66e+03 | 14.2x |
| `cm_betadiscrete` | 13.6x | 9.91k | 1.71 | 26.4 | 15.4x |
| `logearn_logheight_male` | 13.6x | 715k | 1.01 | 15.3 | 15.1x |
| `brms_asymlaplace` | 13.3x | 23.4k | 0.0163 | 2.44 | 150x |
| `logearn_height_male` | 13.2x | 189k | 0.275 | 5.26 | 19.1x |
| `ch14_m14_5` | 13.2x | 12k | 0.0196 | 1.88 | 95.9x |
| `hbayesdm_dd_hyperbolic` | 13.1x | 54.2k | 0.96 | 14.7 | 15.3x |
| `dogs` | 12.6x | 20.7k | 0.126 | 4.05 | 32.2x |
| `multi_occupancy` | 12.5x | 98.9k | 0.544 | 11.1 | 20.5x |
| `brms_hurdle_lognormal` | 12.4x | 12.5k | 0.0151 | 2.42 | 160x |
| `brms_acat` | 12.3x | 12.2k | 0.154 | 4.48 | 29x |
| `brms_logistic_normal` | 12.2x | 13.6k | 0.0351 | 5.57 | 159x |
| `rbioacc_odetk` | 12.1x | 20.4k | 0.431 | 10.4 | 24.2x |
| `nes` | 11.4x | 90.8k | 0.599 | 8.68 | 14.5x |
| `kidscore_interaction_c2` | 11.1x | 17.7k | 0.0248 | 1.96 | 78.9x |
| `ch09_m5_8s` | 11x | 1.37M | 0.278 | 4.78 | 17.2x |
| `ch09_m5_8s2` | 10.8x | 1.11M | 0.237 | 4.21 | 17.8x |
| `brms_acat_cs` | 10.7x | 18.3k | 0.305 | 7.02 | 23x |
| `kidscore_interaction_z` | 10.7x | 24k | 0.0298 | 2.08 | 69.9x |
| `walker_rw1_model` | 10.6x | 16.9k | 0.151 | 6.01 | 39.7x |
| `ch14_m14_6x` | 10.6x | 21.6k | 0.239 | 8.47 | 35.5x |
| `ch14_m14_6` | 10.5x | 21.6k | 0.239 | 8.5 | 35.6x |
| `kidscore_interaction` | 10.5x | 178k | 0.17 | 3.45 | 20.3x |
| `kidscore_interaction_c` | 10.5x | 15.2k | 0.0227 | 1.94 | 85.3x |
| `kidscore_mom_work` | 10.3x | 40.5k | 0.0447 | 2.07 | 46.3x |
| `ch14_m14_4x` | 10x | 9.05k | 0.0156 | 1.77 | 113x |
| `ch14_m14_4` | 9.68x | 9.05k | 0.0149 | 1.76 | 119x |
| `examplemodels_ms` | 9.56x | 27.4k | 16.5 | 77.3 | 4.69x |
| `rats_model` | 9.4x | 54.5k | 0.0427 | 2.14 | 50.1x |
| `logearn_height` | 9.38x | 138k | 0.168 | 3.12 | 18.5x |
| `log10earn_height` | 9.32x | 143k | 0.172 | 3.12 | 18.1x |
| `earn_height` | 9.28x | 150k | 0.181 | 3.32 | 18.4x |
| `brms_se` | 9.14x | 7.2k | 0.0102 | 2.33 | 229x |
| `brms_binomial` | 9x | 7.52k | 0.0118 | 2.42 | 206x |
| `rstanarm_glm_gaussian` | 8.96x | 14.9k | 0.0354 | 23.6 | 666x |
| `brms_weights` | 8.84x | 9.98k | 0.0119 | 2.33 | 196x |
| `brms_nonlinear` | 8.81x | 10.9k | 0.0128 | 2.74 | 214x |
| `kidscore_momhsiq` | 8.77x | 90.5k | 0.0751 | 2.32 | 30.9x |
| `brms_zi_poisson` | 8.69x | 11.5k | 0.0205 | 2.2 | 107x |
| `normal_mixture_k` | 8.65x | 243k | 11 | 97.7 | 8.89x |
| `examplemodels_arch1` | 8.45x | 13.8k | 0.0169 | 1.34 | 78.9x |
| `brms_mo_simo_prior` | 8.44x | 21.3k | 0.0178 | 2.88 | 162x |
| <code>casestudies_scr_</code><br><code>marginalized</code> | 8.28x | 15.7k | 3.54 | 31.4 | 8.89x |
| `brms_mono` | 8.15x | 20.4k | 0.0178 | 2.85 | 160x |
| `brms_fcor` | 8.14x | 9.87k | 0.0263 | 3.93 | 149x |
| `logmesquite_logvash` | 8.13x | 93.7k | 0.0286 | 2.29 | 80.2x |
| `logmesquite_logvas` | 7.95x | 92.3k | 0.0327 | 2.35 | 71.8x |
| `brms_mv_rescor` | 7.78x | 13.3k | 0.0271 | 5.25 | 194x |
| `mesquite` | 7.76x | 160k | 0.0492 | 2.17 | 44.1x |
| `logmesquite` | 7.69x | 56.4k | 0.0244 | 2.02 | 82.6x |
| `hdbayes_pwe_npp` | 7.68x | 28.1k | 0.0475 | 3.78 | 79.6x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.67x | 8.49k | 0.0114 | 2.54 | 223x |
| `brms_spline_s` | 7.56x | 37.6k | 0.0197 | 3.36 | 170x |
| `brms_car_icar` | 7.49x | 1.7M | 0.394 | 6.12 | 15.5x |
| `brms_nl_noloop` | 7.43x | 52.6k | 0.0235 | 2.87 | 122x |
| `low_dim_gauss_mix` | 7.42x | 14k | 0.208 | 3.5 | 16.8x |
| `brms_car_esicar` | 7.38x | 28.9k | 0.0194 | 3.4 | 175x |
| `sesame_one_pred_a` | 7.35x | 15.5k | 0.0127 | 1.61 | 128x |
| `cm_exgaussian` | 7.35x | 14k | 0.0849 | 3.25 | 38.3x |
| `oncobayes2_blrm_exnex_sa` | 7.35x | 25.3k | 0.0429 | 12.5 | 292x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 7.33x | 44.4k | 0.635 | 6.48 | 10.2x |
| `kidscore_momiq` | 7.29x | 60.1k | 0.0446 | 1.89 | 42.4x |
| `ch15_m15_8` | 7.25x | 10.7k | 0.0246 | 1.84 | 75.1x |
| `brms_hurdle_gamma` | 7.12x | 13.3k | 0.0189 | 2.42 | 128x |
| `ch15_m15_9` | 7.11x | 11.3k | 0.0247 | 2.01 | 81.4x |
| `brms_gp_approx` | 7.1x | 34k | 0.0217 | 4.15 | 191x |
| `brms_pois_fixed` | 7.06x | 24k | 0.0187 | 2.16 | 116x |
| `brms_gp_matern32` | 7.05x | 133k | 0.555 | 10.3 | 18.5x |
| `brms_lognormal` | 6.91x | 8.28k | 0.0108 | 2.55 | 237x |
| `brms_re_pois` | 6.87x | 30k | 0.0174 | 3.4 | 195x |
| `brms_pois_re` | 6.86x | 192k | 0.2 | 4.97 | 24.8x |
| `multinma_ndmm_mspline` | 6.84x | 35.4k | 0.178 | 27.7 | 156x |
| `brms_s_by` | 6.83x | 70.7k | 0.064 | 5.08 | 79.4x |
| `brms_spline_t2` | 6.82x | 38.1k | 0.0291 | 3.88 | 133x |
| `brms_pois_re2` | 6.81x | 173k | 0.299 | 5.99 | 20x |
| `mlumr_survival_relaxed` | 6.75x | 96.9k | 1.96 | 18.6 | 9.52x |
| `brms_mm` | 6.74x | 26.6k | 0.0187 | 3.57 | 190x |
| `brms_wiener` | 6.71x | 14.7k | 0.0656 | 2.85 | 43.5x |
| `bmgarch_bekk_arma` | 6.69x | 414k | 28 | 204 | 7.28x |
| `brms_s_cc` | 6.64x | 30.5k | 0.0171 | 3.19 | 186x |
| `logmesquite_logva` | 6.64x | 58.7k | 0.0185 | 2.02 | 109x |
| `brms_zi_binomial` | 6.62x | 10.2k | 0.017 | 2.24 | 132x |
| `walker_rw1_model_naive` | 6.59x | 453k | 1.19 | 11.1 | 9.35x |
| `brms_invgaussian` | 6.52x | 16.3k | 0.0142 | 2.55 | 179x |
| `brms_mm_weights` | 6.46x | 27.8k | 0.0191 | 3.57 | 187x |
| `normal_mixture` | 6.46x | 7.96k | 0.116 | 2.03 | 17.5x |
| `ch13_m13_7nc` | 6.46x | 7.88k | 0.00823 | 1.21 | 147x |
| `brms_car` | 6.39x | 30.6k | 0.0216 | 3.27 | 151x |
| <code>casestudies_gumbel_</code><br><code>copula</code> | 6.33x | 14.4k | 0.0915 | 2.21 | 24.1x |
| `ch09_mp` | 6.32x | 38.9k | 0.00856 | 1.16 | 136x |
| `brms_me` | 6.28x | 57.9k | 0.03 | 3.07 | 102x |
| `brms_t2_by` | 6.25x | 36.4k | 0.0454 | 4.89 | 108x |
| `kidscore_momhs` | 6.24x | 24.8k | 0.023 | 1.73 | 75.2x |
| `brms_zi_negbin` | 6.2x | 20.5k | 0.0362 | 2.37 | 65.7x |
| `election88_full` | 6.18x | 429k | 66.1 | 411 | 6.22x |
| `beeguts_guts_sd` | 6.12x | 18.9k | 3.1 | 23.4 | 7.56x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 6.09x | 34.3k | 0.153 | 13 | 85.5x |
| `brms_gp_by_approx` | 6.02x | 37.2k | 0.0332 | 5.01 | 151x |
| `brms_mmc` | 5.98x | 35.4k | 0.0355 | 6.06 | 171x |
| `brms_re_slope` | 5.97x | 53.4k | 0.0334 | 5.88 | 176x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.94x | 23.8k | 0.0749 | 2.61 | 34.9x |
| `brms_re_gauss` | 5.93x | 29.1k | 0.0175 | 3.46 | 198x |
| `brms_cumulative_cauchit` | 5.9x | 20.7k | 0.0231 | 2.56 | 111x |
| `brms_mv_shared_re` | 5.89x | 36.8k | 0.0333 | 6.17 | 185x |
| `brms_me2_nomecor` | 5.76x | 50.4k | 0.0415 | 3.41 | 82.2x |
| `hbayesdm_gng_m4` | 5.73x | 67.7k | 4.58 | 33.2 | 7.25x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.68x | 17.3k | 0.0103 | 2.27 | 221x |
| `brms_gauss_re` | 5.68x | 41.3k | 0.0447 | 3.95 | 88.3x |
| `seeds_centered_model` | 5.62x | 41.5k | 0.0249 | 2.75 | 110x |
| `brms_dist_sigma_re` | 5.61x | 29.4k | 0.0234 | 3.83 | 164x |
| `brms_gr_by` | 5.59x | 33.2k | 0.0197 | 3.85 | 196x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.59x | 1.03M | 3.91 | 25.6 | 6.55x |
| `brms_cox_cens` | 5.57x | 22.1k | 0.0235 | 4.03 | 171x |
| <code>examplemodels_reduce_</code><br><code>sum_redcard</code> | 5.57x | 9.7k | 0.104 | 2.36 | 22.7x |
| `brms_dist_sigma` | 5.55x | 10.7k | 0.014 | 2.68 | 191x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.54x | 192k | 9.7 | 74.5 | 7.67x |
| `dogs_log` | 5.52x | 12.1k | 0.108 | 2.72 | 25.1x |
| `brms_hurdle_pois` | 5.49x | 10.4k | 0.0192 | 2.21 | 115x |
| `cm_logstudent` | 5.46x | 2.02M | 9.77 | 56 | 5.74x |
| `GLM_Binomial_model` | 5.44x | 13.3k | 0.0124 | 2.3 | 185x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.43x | 163k | 8.38 | 66 | 7.87x |
| `brms_index_mi` | 5.41x | 18.6k | 0.0177 | 3.09 | 174x |
| `ch15_m15_1` | 5.41x | 30.7k | 0.0189 | 2.21 | 117x |
| `aalto_lin` | 5.4x | 18.2k | 0.00998 | 2.04 | 204x |
| `brms_mixture` | 5.39x | 303k | 0.389 | 5.68 | 14.6x |
| `aalto_lin_std` | 5.34x | 11k | 0.0103 | 2.28 | 221x |
| `brms_arma` | 5.33x | 42.2k | 0.0424 | 3.36 | 79.3x |
| `brms_mi_trunc_lb` | 5.32x | 37.9k | 0.0569 | 3.52 | 61.8x |
| `ch15_m15_5` | 5.32x | 21.5k | 0.0162 | 2.23 | 138x |
| `examplemodels_sur` | 5.31x | 30.2k | 0.136 | 4.82 | 35.4x |
| `extra_hurdle_poisson` | 5.22x | 8.4k | 0.0102 | 1.47 | 144x |
| `brms_mixture_theta` | 5.22x | 80.4k | 0.142 | 4.07 | 28.6x |
| `ch15_m15_6` | 5.19x | 15.6k | 0.0116 | 1.92 | 166x |
| `ldaK2` | 5.1x | 19.8k | 0.436 | 4.76 | 10.9x |
| `brms_gev` | 5.08x | 12.2k | 0.0237 | 2.68 | 113x |
| `brms_re_negbin` | 5.08x | 30.3k | 0.0267 | 3.68 | 138x |
| `brms_gr_student` | 5.07x | 52.2k | 0.0302 | 4.14 | 137x |
| <code>examplemodels_bym2_</code><br><code>islands</code> | 5.02x | 474k | 0.572 | 6.29 | 11x |
| `brms_cumulative_probit` | 5.01x | 13.7k | 0.0234 | 2.63 | 112x |
| `brms_hurdle_cumulative` | 4.9x | 11.2k | 0.0274 | 3.06 | 112x |
| `brms_ar` | 4.9x | 10.4k | 0.017 | 3.12 | 183x |
| `brms_negbin_re` | 4.87x | 66.7k | 0.186 | 4.8 | 25.7x |
| `seeds_model` | 4.83x | 38.4k | 0.0234 | 2.49 | 106x |
| `radon_county` | 4.83x | 48.8k | 1.03 | 5.95 | 5.76x |
| `ch15_m15_2` | 4.83x | 32.4k | 0.0259 | 2.48 | 95.7x |
| `brms_nlf` | 4.8x | 9.42k | 0.0154 | 2.82 | 183x |
| `brms_cox` | 4.77x | 30.6k | 0.0256 | 3.08 | 120x |
| `seeds_stanified_model` | 4.71x | 42.2k | 0.0248 | 2.41 | 97.2x |
| `stanguide_copula` | 4.71x | 13.5k | 0.0805 | 4.18 | 52x |
| `ch14_m14_1` | 4.71x | 37.6k | 0.0682 | 6.71 | 98.4x |
| <code>casestudies_splines_b_</code><br><code>spline</code> | 4.71x | 120k | 0.074 | 3.34 | 45.1x |
| `kilpisjarvi` | 4.67x | 1.12M | 0.179 | 2.35 | 13.2x |
| `GLMM1_model` | 4.64x | 32.8k | 0.247 | 3.33 | 13.5x |
| `brms_multinomial` | 4.62x | 12.9k | 0.0394 | 3.03 | 76.8x |
| `brms_sar` | 4.58x | 10.9k | 0.0307 | 3 | 97.8x |
| `brms_zoi_beta` | 4.57x | 12.1k | 0.0312 | 2.57 | 82.5x |
| `ch13_m13_4nc` | 4.56x | 75.5k | 0.4 | 4.06 | 10.2x |
| `ch13_m13_7` | 4.54x | 19.9k | 0.00824 | 1.18 | 143x |
| `brms_categorical_re` | 4.54x | 34.6k | 0.0667 | 4.62 | 69.2x |
| `rstanarm_polr` | 4.5x | 15.2k | 0.0395 | 4.93 | 125x |
| `brms_me2` | 4.49x | 71.6k | 0.0799 | 5.98 | 74.8x |
| `brms_zi_beta` | 4.47x | 10.2k | 0.0265 | 2.53 | 95.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 4.4x | 33.5k | 0.583 | 14.6 | 25.1x |
| `ch11_m_pois` | 4.39x | 6.85k | 0.00885 | 1.4 | 158x |
| `brms_sar_error` | 4.38x | 11.4k | 0.0337 | 3.06 | 90.7x |
| `brms_re_bern` | 4.38x | 27.4k | 0.0197 | 3.54 | 180x |
| `brms_negbin_fixed` | 4.35x | 19.4k | 0.0512 | 2.59 | 50.6x |
| `logmesquite_logvolume` | 4.34x | 12.4k | 0.0103 | 1.8 | 175x |
| `hmm_gaussian` | 4.34x | 63.9k | 4.34 | 22.4 | 5.17x |
| `brms_hurdle_negbin` | 4.31x | 15.2k | 0.0461 | 2.39 | 51.9x |
| `brms_cumulative` | 4.3x | 9.89k | 0.0602 | 2.82 | 46.8x |
| `brms_cens` | 4.3x | 10.8k | 0.0197 | 3.17 | 161x |
| `brms_ma` | 4.28x | 11.1k | 0.0185 | 3.14 | 170x |
| `cm_geg` | 4.21x | 54k | 0.873 | 6.54 | 7.49x |
| `ldaK5` | 4.2x | 1.76M | 2.53e+03 | 1.06e+04 | 4.2x |
| `ch14_m14_10` | 4.16x | 11.2k | 1.26 | 8.38 | 6.64x |
| `brms_gp_by_gr` | 4.16x | 59.6k | 0.159 | 8.66 | 54.4x |
| `Mh_model` | 4.15x | 53.8k | 0.524 | 4.35 | 8.31x |
| `brms_sratio_cs` | 4.14x | 20.4k | 0.514 | 5.96 | 11.6x |
| `ch15_m15_3` | 4.12x | 7.74k | 0.0666 | 1.75 | 26.3x |
| `aalto_grp_prior_mean` | 4.08x | 19.3k | 0.0111 | 2.14 | 193x |
| `hierarchical_gp` | 4.06x | 352k | 3.86 | 24.4 | 6.32x |
| `ch14_m14_9` | 4.03x | 12.5k | 1.39 | 8.72 | 6.28x |
| `ch09_m9_1` | 4.02x | 11.3k | 0.0167 | 2.04 | 122x |
| `ch14_m14_3` | 4.01x | 65.2k | 0.368 | 6.66 | 18.1x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 4.01x | 1.45M | 2.23 | 11.5 | 5.16x |
| `ch09_m9_1_chains4` | 4.01x | 11.3k | 0.0161 | 2.04 | 127x |
| `hbayesdm_prl_rp` | 3.99x | 49.6k | 2.61 | 14 | 5.38x |
| `eight_schools_centered` | 3.99x | 32.4k | 0.0117 | 1.92 | 165x |
| `brms_rate` | 3.99x | 7.8k | 0.0114 | 2.46 | 216x |
| `nn_rbm1bJ100` † | 3.99x | 5k | 596 | 2.36e+03 | 3.96x |
| `ch15_m15_4` | 3.98x | 8.81k | 0.0626 | 1.74 | 27.8x |
| `rstanarm_glmer_bernoulli` | 3.94x | 57.3k | 0.28 | 15.4 | 55.2x |
| `brms_cratio_cs` | 3.94x | 13.7k | 0.366 | 5.01 | 13.7x |
| `brms_pois_trunc_ub` | 3.93x | 21.9k | 0.156 | 2.89 | 18.6x |
| `bayesdfa_dfa_gp` | 3.92x | 86.1k | 0.238 | 32.5 | 136x |
| `covid19imperial_v2` | 3.91x | 473k | 44.2 | 180 | 4.07x |
| `blr` | 3.91x | 32.4k | 0.0166 | 2.14 | 129x |
| `Mth_model` | 3.89x | 33.9k | 0.88 | 6.8 | 7.73x |
| `brms_gp_expquad` | 3.88x | 52.4k | 0.215 | 7.38 | 34.3x |
| <code>casestudies_mvgam_beta_</code><br><code>var</code> | 3.88x | 630k | 8.02 | 44.1 | 5.5x |
| `aalto_grp_aov` | 3.87x | 12.5k | 0.00972 | 2.03 | 209x |
| `brms_mi_nhanes` | 3.87x | 312k | 0.165 | 4.16 | 25.2x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.86x | 33.7k | 0.22 | 4.9 | 22.2x |
| `ch14_m14_11` | 3.85x | 12.7k | 2.21 | 11.6 | 5.26x |
| `covid19imperial_v3` | 3.85x | 473k | 44.9 | 178 | 3.96x |
| `examplemodels_sir_negbin` | 3.82x | 11.7k | 0.259 | 3.85 | 14.8x |
| `examplemodels_kidney` | 3.81x | 183k | 0.47 | 4.62 | 9.83x |
| `ctsem_ctsm_post4_100` | 3.75x | 616k | 7.16e+03 | 2.69e+04 | 3.76x |
| `lsat_model` | 3.71x | 40.8k | 1.07 | 6.46 | 6.04x |
| `brms_pois_trunc_both` | 3.69x | 21.9k | 0.204 | 3.28 | 16.1x |
| `ch14_m14_7` | 3.65x | 143k | 1.34 | 13.4 | 10x |
| `brms_poisson` | 3.63x | 9.85k | 0.0108 | 1.91 | 177x |
| `sir` | 3.62x | 127k | 8.99 | 35.5 | 3.95x |
| `ch15_m15_7` | 3.62x | 28k | 0.111 | 7.08 | 63.7x |
| `bym2_offset_only` | 3.61x | 202k | 6.22 | 26.1 | 4.19x |
| `ch09_m9_2` | 3.6x | 46.7k | 0.00976 | 1.41 | 145x |
| `dogs_nonhierarchical` | 3.59x | 56.4k | 0.701 | 8.84 | 12.6x |
| `cm_bisa` | 3.58x | 27.9k | 0.376 | 4.44 | 11.8x |
| <code>casestudies_mixedsolver_</code><br><code>twocpt</code> † | 3.58x | 5k | 59.9 | 222 | 3.71x |
| `Survey_model` | 3.58x | 11.1k | 0.215 | 2.64 | 12.2x |
| `ch16_m16_4` | 3.57x | 35.3k | 0.0632 | 2.03 | 32.1x |
| `brms_gamma` | 3.56x | 9.45k | 0.0144 | 2.6 | 180x |
| `cm_exwald` | 3.55x | 68k | 2.55 | 12.4 | 4.86x |
| `diamonds` | 3.54x | 1.51M | 14.2 | 52.9 | 3.73x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.53x | 63.3k | 1.83 | 13.7 | 7.52x |
| `ch11_m11_5` | 3.52x | 29.3k | 0.132 | 2.48 | 18.8x |
| `soil_incubation` | 3.52x | 203k | 2.65 | 11.5 | 4.35x |
| `brms_cens_interval` | 3.52x | 8.94k | 0.0213 | 2.61 | 123x |
| `Mtbh_model` | 3.51x | 34.3k | 0.463 | 5.79 | 12.5x |
| `brms_sratio` | 3.5x | 10.4k | 0.235 | 3.24 | 13.8x |
| `bayesdfa_dfa` | 3.49x | 171k | 0.185 | 32.2 | 174x |
| `cm_lba2` | 3.48x | 140k | 5.98 | 24.5 | 4.1x |
| `accel_gp` | 3.47x | 1.5M | 4.01 | 18.7 | 4.66x |
| `brms_shifted_lognormal` | 3.46x | 15.1k | 0.0178 | 2.79 | 157x |
| `aalto_binomb` | 3.46x | 5.61k | 0.00856 | 1.28 | 150x |
| `ch11_m11_9` | 3.46x | 5.08k | 0.00915 | 1.49 | 163x |
| `brms_cumulative_cs` | 3.45x | 22.3k | 0.414 | 4.99 | 12.1x |
| `ch13_m13_4b` | 3.44x | 34.4k | 0.162 | 2.8 | 17.3x |
| `ch09_m9_3` | 3.41x | 10.8k | 0.00878 | 1.41 | 160x |
| `brms_cratio` | 3.4x | 10.4k | 0.23 | 3.17 | 13.8x |
| `gp_pois_regr` | 3.39x | 396k | 0.345 | 6.2 | 17.9x |
| `stanguide_cjs_history` | 3.38x | 60.8k | 0.0166 | 1.86 | 112x |
| `ch13_m13_4` | 3.36x | 34.4k | 0.163 | 2.92 | 17.9x |
| `ch13_m13_6` | 3.35x | 36.1k | 0.17 | 2.93 | 17.3x |
| `brms_sratio_plain` | 3.35x | 15.4k | 0.346 | 3.72 | 10.8x |
| `iohmm_reg` | 3.35x | 462k | 48.3 | 166 | 3.43x |
| `aalto_grp_prior_mean_var` | 3.33x | 59.3k | 0.0229 | 3.03 | 132x |
| `brms_unstr` | 3.32x | 46.4k | 0.103 | 6.77 | 65.4x |
| `rmsb_ormcon_probit` | 3.31x | 31.9k | 1.78 | 15.4 | 8.64x |
| `brms_student` | 3.3x | 12.7k | 0.0165 | 2.71 | 164x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.3x | 244k | 0.524 | 4.31 | 8.23x |
| `rmsb_ormcon_logistic` | 3.26x | 30.8k | 1.39 | 14 | 10.1x |
| `ch14_m14_8nc` | 3.25x | 263k | 0.311 | 5.99 | 19.3x |
| `bmgarch_ccc` | 3.24x | 62.2k | 2.99 | 23.7 | 7.93x |
| `ch14_m14_2` | 3.22x | 135k | 1.02 | 9.81 | 9.61x |
| `accel_splines` | 3.22x | 1.86M | 5.6 | 21.5 | 3.84x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.22x | 887k | 2.16 | 9.94 | 4.6x |
| `hier_2pl` | 3.21x | 59.4k | 8.04 | 32.2 | 4x |
| `ch13_m13_5` | 3.21x | 18.9k | 0.081 | 2.45 | 30.3x |
| `cm_loggamma` | 3.2x | 226k | 4.09 | 16.1 | 3.95x |
| `pilots` | 3.2x | 551k | 0.171 | 2.68 | 15.7x |
| `lotka_volterra` | 3.19x | 75.1k | 1.44 | 7.72 | 5.38x |
| `ch13_m13_1` | 3.18x | 18.5k | 0.0174 | 1.92 | 110x |
| `prophet` | 3.18x | 1.66M | 38.4 | 126 | 3.27x |
| `surgical_model` | 3.16x | 22.2k | 0.0145 | 2.23 | 154x |
| `ch11_m11_4` | 3.16x | 16.5k | 0.0707 | 2.17 | 30.6x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3.15x | 27.9k | 0.139 | 3.84 | 27.6x |
| `cm_choco` | 3.14x | 15.1k | 0.387 | 4.81 | 12.4x |
| `cm_logweibull` | 3.13x | 90.4k | 1.1 | 6.54 | 5.93x |
| `wells_dist` | 3.08x | 26.5k | 0.367 | 2.8 | 7.63x |
| `irt_2pl` | 3.04x | 61.4k | 0.732 | 5.14 | 7.03x |
| `brms_mi_lognormal` | 3.02x | 14.8k | 0.0205 | 3.47 | 169x |
| `cm_lba1` | 3.01x | 145k | 4.49 | 16.9 | 3.75x |
| `GLMM_Poisson_model` | 2.97x | 75.6k | 0.0553 | 3.02 | 54.7x |
| `cm_gamma` | 2.96x | 2.01M | 23 | 71.1 | 3.09x |
| `ch13_m13_2` | 2.93x | 22.9k | 0.021 | 2.11 | 100x |
| `brms_gp` | 2.91x | 47.3k | 0.407 | 7.14 | 17.5x |
| `hmm_drive_1` | 2.9x | 39.6k | 2.12 | 10.1 | 4.74x |
| `brms_trunc` | 2.83x | 27.2k | 0.0784 | 2.6 | 33.1x |
| `brms_mi` | 2.82x | 15.1k | 0.0159 | 2.72 | 171x |
| `ch13_m13_3` | 2.82x | 27.8k | 0.026 | 2.02 | 77.5x |
| `nn_rbm1bJ10` | 2.8x | 2.03M | 146 | 412 | 2.83x |
| `brms_frechet` | 2.8x | 33.2k | 0.0451 | 2.9 | 64.3x |
| `brms_weights_trunc` | 2.79x | 25.1k | 0.0767 | 2.65 | 34.5x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.79x | 47.5k | 4.67 | 16.4 | 3.52x |
| `brms_weibull` | 2.77x | 10.3k | 0.0201 | 2.76 | 137x |
| `stanguide_changepoint` | 2.77x | 7.05k | 0.636 | 3.86 | 6.06x |
| `hdbayes_lm_npp` | 2.77x | 88.7k | 0.0869 | 6.48 | 74.6x |
| `cm_invgaussian` | 2.75x | 68.7k | 254 | 699 | 2.75x |
| <code>casestudies_birthdays_</code><br><code>hsgp</code> | 2.72x | 269k | 3.67 | 15.1 | 4.13x |
| `ch11_m11_10` | 2.72x | 10.7k | 0.0112 | 2.24 | 201x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.71x | 71.2k | 10.9 | 34.5 | 3.17x |
| `brms_cosy` | 2.69x | 14.7k | 0.0438 | 5.53 | 126x |
| `examplemodels_stagnant2` | 2.69x | 56.7k | 0.0272 | 2.05 | 75.4x |
| `cm_lognormal` | 2.69x | 68k | 1.99 | 8.63 | 4.33x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.67x | 87.8k | 1.66 | 17.4 | 10.5x |
| `hmm_example` | 2.67x | 25.1k | 0.274 | 3.86 | 14.1x |
| `cm_lnr` | 2.66x | 41.9k | 3.37 | 12.6 | 3.74x |
| `brms_ar_cov` | 2.65x | 11.2k | 0.039 | 6.2 | 159x |
| `bones_model` | 2.63x | 14.7k | 0.31 | 3.28 | 10.6x |
| `losscurve_sislob` | 2.61x | 21.3k | 0.0313 | 3.18 | 102x |
| `cm_weibull` | 2.61x | 2.03M | 24 | 66.3 | 2.76x |
| `brms_categorical` | 2.61x | 11k | 0.0153 | 3.17 | 206x |
| `logistic_regression_rhs` | 2.6x | 137k | 5.45 | 17.9 | 3.29x |
| `hmm_drive_0` | 2.59x | 24.5k | 1.36 | 7.46 | 5.49x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.59x | 51k | 0.0354 | 2.82 | 79.5x |
| `hbayesdm_igt_pvl_delta` | 2.59x | 112k | 2.24 | 9.76 | 4.36x |
| `aalto_lin_std_t` | 2.58x | 13k | 0.0126 | 2.52 | 201x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.57x | 27.3k | 0.0528 | 2.35 | 44.6x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.83 | 12.6 | 4.46x |
| `brms_cumulative_cloglog` | 2.57x | 20.3k | 0.0351 | 2.53 | 72x |
| `gp_regr` | 2.56x | 8.82k | 0.0209 | 4.79 | 230x |
| `GLM_Poisson_model` | 2.56x | 29.5k | 0.0211 | 2.31 | 110x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.56x | 99.2k | 0.871 | 4.64 | 5.33x |
| `dugongs_model` | 2.56x | 33.4k | 0.0225 | 2.01 | 89.3x |
| `arma11` | 2.55x | 11.2k | 0.0329 | 1.96 | 59.7x |
| `brms_mv_norescor` | 2.52x | 11.6k | 0.0147 | 2.3 | 157x |
| `ch11_m11_8` | 2.47x | 50.9k | 0.0199 | 1.89 | 94.9x |
| `examplemodels_mr_ss` | 2.46x | 9.59k | 2.31 | 7.78 | 3.38x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.46x | 30.9k | 0.285 | 4.25 | 14.9x |
| `Mb_model` | 2.46x | 11k | 0.251 | 2.82 | 11.2x |
| `cm_invgamma` | 2.43x | 79k | 1.19 | 5.94 | 5x |
| <code>examplemodels_planetary_</code><br><code>motion</code> | 2.41x | 5.15k | 0.364 | 3.58 | 9.85x |
| `cm_rdm` | 2.38x | 67.7k | 6.98 | 20.2 | 2.9x |
| `brms_threading` | 2.34x | 11.8k | 0.0126 | 2.22 | 176x |
| `ch09_m9_4` | 2.33x | 1.55M | 0.213 | 1.92 | 9.01x |
| `brms_exgaussian` | 2.32x | 25.1k | 0.0315 | 2.8 | 88.9x |
| `brms_mv_subset` | 2.32x | 12.1k | 0.014 | 2.3 | 165x |
| `multinma_smoking_re` | 2.31x | 120k | 0.178 | 16.5 | 92.7x |
| `ch11_m11_7` | 2.3x | 7.03k | 0.00949 | 1.77 | 187x |
| `cm_lnr_bench` | 2.29x | 40.1k | 7.28 | 20.6 | 2.83x |
| `brms_vonmises` | 2.29x | 730k | 0.5 | 3.63 | 7.27x |
| `ch09_m9_5` | 2.28x | 398k | 0.061 | 1.57 | 25.7x |
| `one_comp_mm_elim_abs` | 2.28x | 18.9k | 3.83 | 10.9 | 2.85x |
| `Rate_3_model` | 2.26x | 5.2k | 0.00857 | 1.28 | 149x |
| `brms_beta` | 2.26x | 8.99k | 0.0223 | 2.74 | 123x |
| `brms_dirichlet` | 2.25x | 12.6k | 0.0845 | 3.38 | 40x |
| `brms_gaussian` | 2.22x | 10.9k | 0.0114 | 2.11 | 185x |
| `Rate_5_model` | 2.22x | 5.33k | 0.00843 | 1.38 | 164x |
| `rstanarm_glmer_nb_count` | 2.19x | 221k | 1.07 | 17.7 | 16.6x |
| `garch11` | 2.16x | 23.3k | 0.1 | 2.08 | 20.7x |
| `cm_betagate` | 2.15x | 11.8k | 0.315 | 3.71 | 11.8x |
| `wells_dae_model` | 2.14x | 24.2k | 0.249 | 2.56 | 10.3x |
| `brms_custom_vint` | 2.14x | 10.5k | 0.0388 | 2.41 | 62.2x |
| `wells_interaction_model` | 2.13x | 32.1k | 0.325 | 2.71 | 8.32x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.13x | 11.2k | 0.119 | 2.37 | 19.9x |
| `brms_skewnormal` | 2.13x | 15.5k | 0.0292 | 2.85 | 97.7x |
| `kronecker_gp` | 2.12x | 2M | 218 | 471 | 2.16x |
| `brms_bernoulli` | 2.11x | 8.63k | 0.0106 | 2.07 | 195x |
| `aalto_binom2` | 2.09x | 7.7k | 0.00928 | 1.39 | 149x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 2.06x | 334k | 26.6 | 61 | 2.29x |
| `aalto_gpareto` | 2.05x | 9.37k | 0.0112 | 1.81 | 162x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.05x | 21.6k | 2.3 | 7.22 | 3.14x |
| `wells_daae_c_model` | 2.03x | 17.6k | 0.195 | 2.58 | 13.3x |
| `wells_dist100ars_model` | 2.02x | 19.1k | 0.188 | 2.4 | 12.8x |
| `ch14_m14_8` | 2.02x | 204k | 0.35 | 4.38 | 12.5x |
| `wells_dist100_model` | 2.02x | 11.5k | 0.112 | 2.19 | 19.5x |
| `Rate_2_model` | 2.01x | 7.31k | 0.00943 | 1.42 | 150x |
| `wells_dae_inter_model` | 2x | 12.8k | 0.15 | 2.45 | 16.3x |
| `Rate_1_model` | 1.98x | 4.69k | 0.00821 | 1.25 | 153x |
| `cm_invweibull` | 1.96x | 87.1k | 1.59 | 6.24 | 3.92x |
| `ch11_m11_6` | 1.95x | 16.7k | 0.017 | 1.98 | 116x |
| `ch12_m12_1` | 1.95x | 11.8k | 0.0179 | 2.21 | 123x |
| `brms_discrete_weibull` | 1.94x | 31.8k | 0.0745 | 2.41 | 32.4x |
| `aalto_binom` | 1.94x | 5.11k | 0.00836 | 1.25 | 150x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.93x | 42.6k | 0.481 | 9.46 | 19.7x |
| `wells_dae_c_model` | 1.92x | 16.5k | 0.18 | 2.51 | 13.9x |
| `brms_beta_binomial` | 1.88x | 10.4k | 0.0412 | 2.6 | 63.2x |
| `stanguide_ode_adjoint` | 1.86x | 23.4k | 3.41 | 9.58 | 2.81x |
| `Rate_4_model` | 1.84x | 8.3k | 0.00928 | 1.39 | 150x |
| `ch11_m11_11` | 1.83x | 143k | 0.0609 | 2.67 | 43.9x |
| `brms_negbinomial` | 1.71x | 1.49M | 1.29 | 4.39 | 3.42x |
| `aalto_bern` | 1.69x | 5.11k | 0.00885 | 1.44 | 162x |
| `examplemodels_ssm` | 1.68x | 186k | 0.101 | 2.32 | 22.9x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0564 | 3.14 | 55.7x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `31dfa78c0795e25c` (2026-12-28).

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
With loop vectorization on, the median model's gradient is 4.02x faster in Stanli than in CmdStan, against 4.40x for default CmdStan. The speedup changes by more than 10% on 138 of 357 models: it shrinks on 130 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 34.1x | 8.26x |
| `brms_nonlinear` | 8.81x | 3.64x |
| `dogs` | 12.6x | 5.56x |
| `blr` | 3.91x | 1.81x |
| `brms_nl_noloop` | 7.43x | 3.6x |
| `ch14_m14_5` | 13.2x | 6.47x |
| `election88_full` | 6.18x | 3.06x |
| `logistic_regression_rhs` | 2.6x | 1.31x |
| `ch14_m14_4x` | 10x | 5.19x |
| `ch14_m14_4` | 9.68x | 5.17x |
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
| `examplemodels_dlm_fx_equicorr` | log density | 1e-8 | stanli uses the Joseph covariance update in gaussian_dlm_obs, matching a 55-digit reference to 1.15e-15 across all 10 benchmark points (0.00 on 6/10); CmdStan's non-Joseph update over T=2465 steps diverges by up to 2.88e-9 on lp (pt 3) and 4.52e-4 on grad[1] (pt 2) |
| `examplemodels_dlm_fx_factor` | log density | 2e-5 | two distinct effects over the 10 benchmark points: (1) CmdStan declares the local constant matrix identity as local_scalar_t__, so inv_wishart_lpdf<true> keeps -nu*k*HALF_LOG_TWO (-0.34657359, 1.34e-5 relative) while stanli's propto pruning drops it (after removing that constant, max lp diff is 9.17e-10); (2) stanli's Joseph covariance update matches a 55-digit reference to 5.33e-15 while CmdStan's non-Joseph update diverges by up to 1.28e-5 on grad[2] (pt 8) |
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
CmdStan stanc and build times for 415 of 415 models were reused from the build cache and not remeasured. 42 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `aalto_binomb`, `arma11`, `brms_ma`, `brms_zoi_beta`, `bym2_offset_only`, `casestudies_birthdays_hsgp`, `casestudies_gumbel_copula`, `casestudies_mixedsolver_twocpt`, `casestudies_mvgam_beta_var`, `casestudies_scr_marginalized`, `casestudies_splines_b_spline`, `casestudies_stanecon_joint_iv`, `ch09_m5_8s`, `ch09_m5_8s2`, `ch09_m9_1`, `ch09_m9_1_chains4`, `ch09_m9_2`, `ch09_m9_3`, `ch09_m9_4`, `ch09_m9_5`, `ch09_mp`, `ch11_m11_10`, `ch11_m11_11`, `ch11_m11_4`, `ch11_m11_5`, `ch11_m11_6`, `ch11_m11_7`, `ch11_m11_8`, `ch11_m11_9`, `ch11_m_pois`, `ch12_m12_1`, `ch12_m12_2`, `ch12_m12_3`, `ch12_m12_3_alt`, `ch12_m12_4`, `ch12_m12_5`, `ch12_m12_6`, `ch12_m12_7`, `ch13_m13_1`, `ch13_m13_2`, `log10earn_height`, `sesame_one_pred_a` are from run `d87405bfd315928d` (2026-12-28). The rerun was flagged again for `arma11`, `ch09_m9_2`, `ch09_m9_3`, `sesame_one_pred_a`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 415 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->415<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`441e8d0434923ce3b4ed32e556885a12fecb41fa`<!--/gen-->; tracked differences and executable hashes in manifests |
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
