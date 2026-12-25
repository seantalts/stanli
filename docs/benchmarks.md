# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.90x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.68x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->42x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->33x<!--/gen-->), mostly because CmdStan builds C++ code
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
| `ch12_m12_4` | 4.2e+03x | 18.6k | 0.0228 | 44.6 | 1.96e+03x |
| `aalto_poisson_hurdle` | 414x | 6.92k | 0.0165 | 2.31 | 140x |
| `ch12_m12_3` | 201x | 10.8k | 0.0132 | 1.6 | 121x |
| `ch12_m12_3_alt` | 172x | 11k | 0.0124 | 1.58 | 128x |
| `M0_model` | 131x | 7.46k | 0.0132 | 1.7 | 130x |
| `examplemodels_dlm_nile` | 78.9x | 10.1k | 0.0301 | 9.94 | 330x |
| `Mt_model` | 60.5x | 11k | 0.0186 | 2.68 | 144x |
| `nes_logit_model` | 58.3x | 17.8k | 0.00955 | 2.06 | 216x |
| `radon_pooled` | 33.4x | 9.33k | 0.113 | 4.68 | 41.5x |
| `arK` | 30.9x | 59.1k | 0.0359 | 2.53 | 70.6x |
| `aalto_poisson_simple` | 30.5x | 5.02k | 0.00843 | 1.56 | 185x |
| `brms_com_poisson` | 29.5x | 42.5k | 0.0586 | 3.68 | 62.9x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.2x | 19k | 3.24 | 94.1 | 29.1x |
| `gpcm_latent_reg_irt` | 22.3x | 69k | 5.23 | 106 | 20.3x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0559 | 2.03 | 36.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.18 | 49.3 | 22.5x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.7x | 100k | 2.8 | 62.4 | 22.3x |
| `ch12_m12_7` | 19x | 48.6k | 6.8 | 131 | 19.2x |
| `ch12_m12_6` | 18.8x | 111k | 17 | 312 | 18.4x |
| `radon_county_intercept` | 18.7x | 62.8k | 1.53 | 29.9 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.7x | 81.2k | 2.03 | 39.8 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.6x | 50.6k | 1.26 | 24.9 | 19.8x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.6x | 28.5k | 13.2 | 254 | 19.2x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.1x | 52.9k | 1.33 | 25.8 | 19.3x |
| `ch12_m12_5` | 18.1x | 37.4k | 5.6 | 104 | 18.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.9x | 102k | 2.59 | 47.8 | 18.5x |
| `brms_zi_asymlaplace` | 17.3x | 28.3k | 0.0187 | 2.54 | 136x |
| `ctsem_ctsm` | 17.1x | 1.08M | 129 | 2.3e+03 | 17.8x |
| `ctsem_ctsm_400` | 16.8x | 1.89M | 2.24e+03 | 3.76e+04 | 16.8x |
| `brms_asymlaplace` | 15.8x | 23.4k | 0.016 | 2.45 | 153x |
| `logearn_interaction` | 15.1x | 322k | 0.575 | 10.4 | 18x |
| `logearn_interaction_z` | 15x | 22k | 0.0486 | 2.5 | 51.5x |
| `brms_custom_vreal` | 14.6x | 10.2k | 0.0116 | 2.34 | 201x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.55 | 55 | 15.5x |
| `ch16_m16_1` | 13.8x | 301k | 0.602 | 10.1 | 16.8x |
| `ch14_m14_6` | 13.8x | 21.6k | 0.188 | 8.51 | 45.2x |
| `ch14_m14_6x` | 13.7x | 21.6k | 0.187 | 8.53 | 45.7x |
| `logearn_height_male` | 13.5x | 189k | 0.28 | 5.33 | 19x |
| `ch14_m14_5` | 13.5x | 12k | 0.0188 | 1.88 | 100x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.2x | 68.5k | 1.57 | 22.5 | 14.3x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.1x | 47.3k | 1.08 | 15.5 | 14.4x |
| `logearn_logheight_male` | 13x | 715k | 1.03 | 15 | 14.5x |
| `cm_betadiscrete` | 12.7x | 9.91k | 1.82 | 26.3 | 14.5x |
| `hbayesdm_dd_hyperbolic` | 12.5x | 54.2k | 1.02 | 14.8 | 14.6x |
| `rbioacc_odetk` | 12.4x | 20.4k | 0.438 | 10.4 | 23.8x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.29 | 29.8 | 13x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 4.91 | 61.2 | 12.5x |
| `multi_occupancy` | 11.9x | 98.9k | 0.567 | 11.1 | 19.5x |
| `brms_hurdle_lognormal` | 11.6x | 12.5k | 0.0152 | 2.42 | 159x |
| `ch09_m5_8s` | 11x | 1.37M | 0.278 | 4.71 | 16.9x |
| `ch09_m5_8s2` | 10.8x | 1.11M | 0.235 | 4.22 | 18x |
| `kidscore_interaction_c2` | 10.8x | 17.7k | 0.0255 | 1.95 | 76.5x |
| `brms_logistic_normal` | 10.7x | 13.6k | 0.0401 | 5.57 | 139x |
| `kidscore_interaction_z` | 10.7x | 24k | 0.0304 | 2.08 | 68.5x |
| `nes` | 10.6x | 90.8k | 0.657 | 8.69 | 13.2x |
| `kidscore_mom_work` | 10.4x | 40.5k | 0.0454 | 2.08 | 45.7x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0227 | 1.94 | 85.3x |
| `walker_rw1_model` | 10.4x | 16.9k | 0.159 | 6.03 | 37.9x |
| `brms_mv_rescor` | 9.9x | 13.3k | 0.0247 | 5.25 | 213x |
| `kidscore_interaction` | 9.85x | 178k | 0.172 | 3.41 | 19.8x |
| `logearn_height` | 9.84x | 138k | 0.167 | 3.15 | 18.9x |
| `ch14_m14_4x` | 9.68x | 9.05k | 0.0152 | 1.76 | 116x |
| `brms_se` | 9.44x | 7.2k | 0.0116 | 2.33 | 201x |
| `ch14_m14_4` | 9.42x | 9.05k | 0.0151 | 1.76 | 117x |
| `earn_height` | 9.41x | 150k | 0.179 | 3.31 | 18.5x |
| `log10earn_height` | 9.21x | 143k | 0.173 | 3.11 | 18x |
| `rstanarm_glm_gaussian` | 9.19x | 14.9k | 0.0723 | 23.6 | 327x |
| `dogs` | 9x | 20.7k | 0.179 | 4.05 | 22.6x |
| `rats_model` | 8.92x | 54.5k | 0.0434 | 2.14 | 49.2x |
| `brms_fcor` | 8.89x | 9.87k | 0.0257 | 3.93 | 153x |
| `brms_zi_poisson` | 8.63x | 11.5k | 0.0202 | 2.2 | 109x |
| `kidscore_momhsiq` | 8.61x | 90.5k | 0.0754 | 2.31 | 30.7x |
| `brms_nonlinear` | 8.58x | 10.9k | 0.0135 | 2.74 | 204x |
| `normal_mixture_k` | 8.54x | 243k | 11 | 96.7 | 8.78x |
| `cm_ddm` | 8.53x | 44.5k | 314 | 2.67e+03 | 8.5x |
| `brms_weights` | 8.49x | 9.98k | 0.0131 | 2.33 | 177x |
| `examplemodels_arch1` | 8.4x | 13.8k | 0.0164 | 1.34 | 81.2x |
| `brms_binomial` | 8.3x | 7.52k | 0.0119 | 2.42 | 203x |
| `logmesquite_logvash` | 8.16x | 93.7k | 0.0286 | 2.3 | 80.2x |
| `brms_car_icar` | 7.99x | 1.7M | 0.38 | 6.15 | 16.2x |
| `logmesquite_logvas` | 7.92x | 92.3k | 0.0326 | 2.35 | 72.1x |
| `logmesquite` | 7.86x | 56.4k | 0.0241 | 2.02 | 83.9x |
| `mesquite` | 7.85x | 160k | 0.0479 | 2.17 | 45.3x |
| `brms_mo_simo_prior` | 7.77x | 21.3k | 0.0197 | 2.88 | 147x |
| `brms_mono` | 7.71x | 20.4k | 0.019 | 2.85 | 150x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.7x | 8.49k | 0.0114 | 2.54 | 222x |
| `sesame_one_pred_a` | 7.42x | 15.5k | 0.0126 | 1.62 | 128x |
| `brms_nl_noloop` | 7.37x | 52.6k | 0.0245 | 2.87 | 117x |
| `examplemodels_ms` | 7.36x | 27.4k | 19 | 79.1 | 4.15x |
| `brms_car_esicar` | 7.31x | 28.9k | 0.0208 | 3.4 | 164x |
| `brms_gp_approx` | 7.28x | 34k | 0.0216 | 4.15 | 192x |
| `hdbayes_pwe_npp` | 7.21x | 28.1k | 0.0495 | 3.77 | 76.3x |
| `brms_spline_s` | 7.11x | 37.6k | 0.0204 | 3.36 | 165x |
| `brms_pois_fixed` | 7.08x | 24k | 0.0184 | 2.16 | 117x |
| `brms_hurdle_gamma` | 7.01x | 13.3k | 0.0186 | 2.42 | 130x |
| `ch13_m13_7nc` | 6.95x | 7.88k | 0.00784 | 1.21 | 155x |
| `brms_s_by` | 6.9x | 70.7k | 0.0682 | 5.08 | 74.6x |
| `ch15_m15_8` | 6.89x | 10.7k | 0.0256 | 1.84 | 71.9x |
| `logmesquite_logva` | 6.89x | 58.7k | 0.0189 | 2.02 | 107x |
| `kidscore_momiq` | 6.88x | 60.1k | 0.0437 | 1.87 | 42.9x |
| `brms_spline_t2` | 6.87x | 38.1k | 0.029 | 3.89 | 134x |
| `ch15_m15_9` | 6.81x | 11.3k | 0.0259 | 2.01 | 77.8x |
| `brms_lognormal` | 6.81x | 8.28k | 0.0121 | 2.55 | 211x |
| `mlumr_survival_relaxed` | 6.74x | 96.9k | 1.99 | 18.6 | 9.38x |
| `brms_invgaussian` | 6.73x | 16.3k | 0.0141 | 2.55 | 181x |
| `brms_wiener` | 6.69x | 14.7k | 0.0651 | 2.85 | 43.9x |
| `brms_re_pois` | 6.68x | 30k | 0.0182 | 3.4 | 187x |
| `multinma_ndmm_mspline` | 6.66x | 35.4k | 0.209 | 27.7 | 133x |
| `brms_zi_binomial` | 6.66x | 10.2k | 0.0174 | 2.24 | 129x |
| `bmgarch_bekk_arma` | 6.57x | 414k | 28.5 | 202 | 7.09x |
| `brms_s_cc` | 6.55x | 30.5k | 0.0178 | 3.19 | 179x |
| `brms_pois_re` | 6.5x | 192k | 0.213 | 4.96 | 23.3x |
| `examplemodels_sur` | 6.47x | 30.2k | 0.115 | 4.83 | 42.1x |
| `brms_me` | 6.34x | 57.9k | 0.0306 | 3.07 | 100x |
| `brms_t2_by` | 6.32x | 36.4k | 0.048 | 4.89 | 102x |
| `walker_rw1_model_naive` | 6.32x | 453k | 1.24 | 11.2 | 9x |
| `brms_car` | 6.27x | 30.6k | 0.0234 | 3.27 | 140x |
| `brms_zi_negbin` | 6.26x | 20.5k | 0.0337 | 2.37 | 70.5x |
| `brms_mm` | 6.25x | 26.6k | 0.0204 | 3.57 | 175x |
| `brms_mm_weights` | 6.21x | 27.8k | 0.0199 | 3.57 | 179x |
| `oncobayes2_blrm_exnex_sa` | 6.15x | 25.3k | 0.0616 | 12.5 | 203x |
| `kidscore_momhs` | 6.15x | 24.8k | 0.0235 | 1.73 | 73.6x |
| `brms_cumulative_cauchit` | 6.08x | 20.7k | 0.0239 | 2.56 | 107x |
| `beeguts_guts_sd` | 5.93x | 18.9k | 3.19 | 23.5 | 7.35x |
| `brms_gp_by_approx` | 5.91x | 37.2k | 0.0348 | 5.01 | 144x |
| `brms_me2_nomecor` | 5.87x | 50.4k | 0.0421 | 3.41 | 81.1x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.83x | 17.3k | 0.00969 | 2.27 | 234x |
| `ch09_mp` | 5.8x | 38.9k | 0.00794 | 1.16 | 146x |
| `brms_mmc` | 5.71x | 35.4k | 0.0376 | 6.06 | 161x |
| `seeds_centered_model` | 5.69x | 41.5k | 0.0262 | 2.75 | 105x |
| `brms_mixture` | 5.68x | 303k | 0.368 | 5.71 | 15.5x |
| `aalto_lin` | 5.67x | 18.2k | 0.0103 | 2.04 | 197x |
| `brms_dist_sigma` | 5.66x | 10.7k | 0.015 | 2.68 | 178x |
| `GLM_Binomial_model` | 5.61x | 13.3k | 0.0132 | 2.3 | 174x |
| `brms_re_slope` | 5.61x | 53.4k | 0.0365 | 5.88 | 161x |
| `brms_gr_by` | 5.6x | 33.2k | 0.0208 | 3.85 | 185x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.6x | 23.8k | 0.0761 | 2.6 | 34.2x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.59x | 192k | 9.7 | 74.5 | 7.68x |
| `election88_full` | 5.57x | 429k | 74.2 | 408 | 5.5x |
| `aalto_lin_std` | 5.56x | 11k | 0.0103 | 2.28 | 221x |
| `brms_pois_re2` | 5.5x | 173k | 0.362 | 5.98 | 16.5x |
| `brms_cox_cens` | 5.5x | 22.1k | 0.0263 | 4.03 | 153x |
| `ch15_m15_1` | 5.49x | 30.7k | 0.0198 | 2.21 | 112x |
| `brms_re_gauss` | 5.49x | 29.1k | 0.0189 | 3.46 | 183x |
| `brms_dist_sigma_re` | 5.49x | 29.4k | 0.0239 | 3.83 | 161x |
| `brms_mv_shared_re` | 5.44x | 36.8k | 0.0375 | 6.17 | 165x |
| `ch15_m15_5` | 5.42x | 21.5k | 0.0155 | 2.23 | 144x |
| `brms_arma` | 5.39x | 42.2k | 0.0432 | 3.36 | 78x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.35x | 163k | 8.44 | 65.3 | 7.74x |
| `brms_hurdle_cumulative` | 5.32x | 11.2k | 0.0271 | 3.06 | 113x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.29x | 1.03M | 4.01 | 24.8 | 6.2x |
| `brms_acat_cs` | 5.22x | 18.3k | 0.627 | 7.06 | 11.2x |
| `brms_acat` | 5.11x | 12.2k | 0.355 | 4.48 | 12.6x |
| `brms_mixture_theta` | 5.1x | 80.4k | 0.149 | 4.07 | 27.3x |
| `brms_gauss_re` | 5.02x | 41.3k | 0.0487 | 3.94 | 81x |
| `ch15_m15_6` | 5x | 15.6k | 0.0123 | 1.92 | 156x |
| `brms_mi_trunc_lb` | 4.94x | 37.9k | 0.0617 | 3.52 | 56.9x |
| `ch13_m13_7` | 4.9x | 19.9k | 0.00819 | 1.18 | 144x |
| `brms_gev` | 4.89x | 12.2k | 0.0251 | 2.68 | 107x |
| `brms_index_mi` | 4.88x | 18.6k | 0.0189 | 3.09 | 163x |
| `ldaK2` | 4.88x | 19.8k | 0.462 | 4.75 | 10.3x |
| `brms_hurdle_pois` | 4.88x | 10.4k | 0.0208 | 2.21 | 106x |
| `brms_gr_student` | 4.88x | 52.2k | 0.0313 | 4.14 | 132x |
| `brms_cumulative_probit` | 4.87x | 13.7k | 0.0243 | 2.63 | 108x |
| `brms_ar` | 4.86x | 10.4k | 0.018 | 3.12 | 174x |
| `brms_cox` | 4.85x | 30.6k | 0.0264 | 3.08 | 117x |
| `ch15_m15_2` | 4.85x | 32.4k | 0.0276 | 2.49 | 90.2x |
| `low_dim_gauss_mix` | 4.83x | 14k | 0.308 | 3.46 | 11.2x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.82x | 34.3k | 0.206 | 13.1 | 63.4x |
| `seeds_model` | 4.81x | 38.4k | 0.0248 | 2.49 | 100x |
| `brms_gp_matern32` | 4.81x | 133k | 0.811 | 10.3 | 12.7x |
| `dogs_log` | 4.79x | 12.1k | 0.143 | 2.73 | 19.1x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.73x | 44.4k | 0.991 | 6.51 | 6.57x |
| `hbayesdm_gng_m4` | 4.67x | 67.7k | 5.58 | 33 | 5.91x |
| `seeds_stanified_model` | 4.66x | 42.2k | 0.0246 | 2.41 | 97.7x |
| `extra_hurdle_poisson` | 4.66x | 8.4k | 0.00983 | 1.47 | 149x |
| `ch14_m14_1` | 4.65x | 37.6k | 0.0685 | 6.71 | 97.9x |
| `brms_nlf` | 4.61x | 9.42k | 0.0154 | 2.82 | 183x |
| `brms_multinomial` | 4.59x | 12.9k | 0.0412 | 3.02 | 73.5x |
| `ch11_m_pois` | 4.57x | 6.85k | 0.00895 | 1.4 | 156x |
| `GLMM1_model` | 4.57x | 32.8k | 0.248 | 3.31 | 13.3x |
| `brms_re_bern` | 4.57x | 27.4k | 0.0195 | 3.54 | 181x |
| `brms_categorical_re` | 4.49x | 34.6k | 0.0703 | 4.63 | 65.8x |
| `kilpisjarvi` | 4.45x | 1.12M | 0.184 | 2.35 | 12.7x |
| `brms_me2` | 4.43x | 71.6k | 0.0804 | 5.98 | 74.4x |
| `normal_mixture` | 4.34x | 7.96k | 0.165 | 2.02 | 12.2x |
| `logmesquite_logvolume` | 4.26x | 12.4k | 0.01 | 1.8 | 180x |
| `brms_sar` | 4.22x | 10.9k | 0.0344 | 3 | 87.4x |
| `ldaK5` | 4.19x | 1.76M | 2.56e+03 | 1.07e+04 | 4.17x |
| `brms_rate` | 4.18x | 7.8k | 0.0122 | 2.46 | 201x |
| `cm_exgaussian` | 4.13x | 14k | 0.142 | 3.26 | 22.9x |
| `aalto_grp_aov` | 4.12x | 12.5k | 0.00922 | 2.03 | 220x |
| `brms_cens` | 4.08x | 10.8k | 0.0201 | 3.17 | 158x |
| `nn_rbm1bJ100` † | 4.07x | 5k | 583 | 2.36e+03 | 4.05x |
| `brms_sar_error` | 4.04x | 11.4k | 0.0364 | 3.06 | 84.1x |
| `aalto_grp_prior_mean` | 4.04x | 19.3k | 0.011 | 2.14 | 194x |
| `Mh_model` | 3.98x | 53.8k | 0.543 | 4.39 | 8.09x |
| `eight_schools_centered` | 3.97x | 32.4k | 0.0121 | 1.92 | 159x |
| `bayesdfa_dfa_gp` | 3.95x | 86.1k | 0.258 | 32.5 | 126x |
| `brms_ma` | 3.94x | 11.1k | 0.0199 | 3.14 | 158x |
| `radon_county` | 3.93x | 48.8k | 1.07 | 5.93 | 5.56x |
| `stanguide_copula` | 3.92x | 13.5k | 0.0949 | 4.18 | 44.1x |
| `bym2_offset_only` | 3.89x | 202k | 5.95 | 26.2 | 4.4x |
| `Mth_model` | 3.86x | 33.9k | 0.904 | 6.85 | 7.57x |
| `blr` | 3.81x | 32.4k | 0.0172 | 2.14 | 125x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.8x | 33.7k | 0.228 | 4.91 | 21.5x |
| `lsat_model` | 3.79x | 40.8k | 1.07 | 6.5 | 6.09x |
| `ctsem_ctsm_post4_100` | 3.74x | 616k | 7.28e+03 | 2.73e+04 | 3.75x |
| `brms_hurdle_negbin` | 3.67x | 15.2k | 0.0497 | 2.39 | 48x |
| `brms_gp_by_gr` | 3.65x | 59.6k | 0.184 | 8.65 | 46.9x |
| `ch14_m14_7` | 3.61x | 143k | 1.37 | 13.4 | 9.75x |
| `brms_gamma` | 3.59x | 9.45k | 0.0145 | 2.6 | 179x |
| `examplemodels_kidney` | 3.57x | 183k | 0.496 | 4.61 | 9.28x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.57x | 1.45M | 2.43 | 11.2 | 4.61x |
| `sir` | 3.57x | 127k | 9.02 | 35.1 | 3.89x |
| `hierarchical_gp` | 3.56x | 352k | 4.35 | 24.3 | 5.57x |
| `dogs_nonhierarchical` | 3.55x | 56.4k | 0.71 | 8.84 | 12.5x |
| `brms_mi_nhanes` | 3.55x | 312k | 0.179 | 4.16 | 23.2x |
| `ch16_m16_4` | 3.55x | 35.3k | 0.0639 | 2.03 | 31.8x |
| `ch11_m11_9` | 3.53x | 5.08k | 0.00962 | 1.49 | 155x |
| `bayesdfa_dfa` | 3.5x | 171k | 0.211 | 32.2 | 153x |
| `Mtbh_model` | 3.49x | 34.3k | 0.471 | 5.79 | 12.3x |
| `brms_shifted_lognormal` | 3.49x | 15.1k | 0.0181 | 2.79 | 154x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.49x | 63.3k | 1.85 | 13.8 | 7.44x |
| `brms_re_negbin` | 3.47x | 30.3k | 0.0353 | 3.68 | 104x |
| `brms_zoi_beta` | 3.46x | 12.1k | 0.036 | 2.57 | 71.4x |
| `Survey_model` | 3.46x | 11.1k | 0.225 | 2.65 | 11.8x |
| `accel_gp` | 3.45x | 1.5M | 4 | 18.5 | 4.63x |
| `ch09_m9_2` | 3.44x | 46.7k | 0.0101 | 1.41 | 140x |
| `ch09_m9_3` | 3.41x | 10.8k | 0.00886 | 1.41 | 159x |
| `hmm_drive_1` | 3.41x | 39.6k | 1.82 | 10.1 | 5.54x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0232 | 3.03 | 131x |
| `soil_incubation` | 3.34x | 203k | 2.79 | 11.5 | 4.13x |
| `bmgarch_ccc` | 3.33x | 62.2k | 3 | 23.8 | 7.92x |
| `brms_pois_trunc_ub` | 3.32x | 21.9k | 0.185 | 2.88 | 15.6x |
| `brms_zi_beta` | 3.32x | 10.2k | 0.032 | 2.53 | 79x |
| `brms_cens_interval` | 3.32x | 8.94k | 0.0222 | 2.61 | 118x |
| `pilots` | 3.29x | 551k | 0.168 | 2.69 | 16x |
| `accel_splines` | 3.29x | 1.86M | 5.5 | 21.7 | 3.94x |
| `aalto_binomb` | 3.29x | 5.61k | 0.0079 | 1.28 | 162x |
| `brms_student` | 3.28x | 12.7k | 0.0161 | 2.71 | 169x |
| `brms_negbin_re` | 3.27x | 66.7k | 0.274 | 4.79 | 17.5x |
| `prophet` | 3.17x | 1.66M | 39.3 | 129 | 3.28x |
| `brms_poisson` | 3.15x | 9.85k | 0.0112 | 1.91 | 171x |
| `ch09_m9_1_chains4` | 3.14x | 11.3k | 0.0183 | 2.04 | 112x |
| `stanguide_cjs_history` | 3.14x | 60.8k | 0.0169 | 1.86 | 110x |
| `brms_unstr` | 3.14x | 46.4k | 0.112 | 6.77 | 60.4x |
| `ch09_m9_1` | 3.13x | 11.3k | 0.018 | 2.04 | 113x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.13x | 33.5k | 0.808 | 14.6 | 18.1x |
| `cm_exwald` | 3.1x | 68k | 2.93 | 12.4 | 4.22x |
| `lotka_volterra` | 3.09x | 75.1k | 1.51 | 7.8 | 5.18x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.07x | 887k | 2.24 | 9.89 | 4.41x |
| `covid19imperial_v2` | 3.05x | 473k | 55.9 | 176 | 3.15x |
| `hier_2pl` | 3.05x | 59.4k | 8.52 | 32.3 | 3.8x |
| `wells_dist` | 3.04x | 26.5k | 0.37 | 2.79 | 7.56x |
| `covid19imperial_v3` | 3.01x | 473k | 56.4 | 174 | 3.09x |
| `irt_2pl` | 2.99x | 61.4k | 0.737 | 5.13 | 6.97x |
| `rmsb_ormcon_probit` | 2.99x | 31.9k | 1.96 | 15.3 | 7.81x |
| `hmm_gaussian` | 2.97x | 63.9k | 6.31 | 22.5 | 3.56x |
| `ch14_m14_10` | 2.96x | 11.2k | 1.74 | 8.33 | 4.77x |
| `ch15_m15_7` | 2.96x | 28k | 0.132 | 7.08 | 53.5x |
| `cm_bisa` | 2.95x | 27.9k | 0.455 | 4.43 | 9.74x |
| `cm_geg` | 2.93x | 54k | 1.23 | 6.49 | 5.3x |
| `brms_mi_lognormal` | 2.92x | 14.8k | 0.0225 | 3.47 | 154x |
| `GLMM_Poisson_model` | 2.92x | 75.6k | 0.0549 | 3.02 | 55.1x |
| `brms_cumulative` | 2.91x | 9.89k | 0.0835 | 2.81 | 33.7x |
| `surgical_model` | 2.89x | 22.2k | 0.0155 | 2.23 | 143x |
| `cm_lba2` | 2.86x | 140k | 7.24 | 24.4 | 3.37x |
| `ch14_m14_11` | 2.85x | 12.7k | 3.05 | 11.8 | 3.86x |
| `ch14_m14_9` | 2.84x | 12.5k | 1.95 | 8.62 | 4.42x |
| `ch11_m11_10` | 2.83x | 10.7k | 0.0117 | 2.24 | 192x |
| `rmsb_ormcon_logistic` | 2.81x | 30.8k | 1.6 | 14 | 8.75x |
| `nn_rbm1bJ10` | 2.8x | 2.03M | 146 | 412 | 2.82x |
| `gp_pois_regr` | 2.79x | 396k | 0.412 | 6.2 | 15.1x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.79x | 51k | 0.0341 | 2.82 | 82.7x |
| `ch14_m14_8nc` | 2.79x | 263k | 0.358 | 5.98 | 16.7x |
| `cm_logstudent` | 2.78x | 2.02M | 19.3 | 57.4 | 2.98x |
| `brms_pois_trunc_both` | 2.77x | 21.9k | 0.262 | 3.27 | 12.5x |
| `iohmm_reg` | 2.75x | 462k | 57.6 | 162 | 2.82x |
| `rstanarm_glmer_bernoulli` | 2.75x | 57.3k | 0.41 | 15.4 | 37.6x |
| `hmm_drive_0` | 2.74x | 24.5k | 1.29 | 7.47 | 5.8x |
| `diamonds` | 2.72x | 1.51M | 18.5 | 53 | 2.87x |
| `hmm_example` | 2.71x | 25.1k | 0.269 | 3.86 | 14.3x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.7x | 27.9k | 0.157 | 3.83 | 24.5x |
| `examplemodels_stagnant2` | 2.68x | 56.7k | 0.0282 | 2.05 | 72.8x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.68x | 27.3k | 0.0525 | 2.36 | 44.8x |
| `logistic_regression_rhs` | 2.68x | 137k | 5.38 | 18.2 | 3.39x |
| `ch13_m13_4nc` | 2.67x | 75.5k | 0.673 | 4.07 | 6.04x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.66x | 47.5k | 4.79 | 16.3 | 3.4x |
| `aalto_lin_std_t` | 2.65x | 13k | 0.0131 | 2.53 | 192x |
| `arma11` | 2.65x | 11.2k | 0.0324 | 1.96 | 60.6x |
| `brms_frechet` | 2.65x | 33.2k | 0.0479 | 2.9 | 60.5x |
| `hdbayes_lm_npp` | 2.63x | 88.7k | 0.0929 | 6.49 | 69.8x |
| `2pl_latent_reg_irt` | 2.62x | 51.2k | 2.82 | 12.6 | 4.49x |
| `ch15_m15_3` | 2.62x | 7.74k | 0.103 | 1.76 | 17.1x |
| `ch14_m14_3` | 2.61x | 65.2k | 0.553 | 6.66 | 12x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.6x | 99.2k | 0.876 | 4.68 | 5.34x |
| `brms_categorical` | 2.58x | 11k | 0.0152 | 3.17 | 208x |
| `brms_weibull` | 2.55x | 10.3k | 0.0219 | 2.76 | 126x |
| `ch15_m15_4` | 2.54x | 8.81k | 0.0947 | 1.74 | 18.4x |
| `losscurve_sislob` | 2.54x | 21.3k | 0.0362 | 3.18 | 87.8x |
| `GLM_Poisson_model` | 2.54x | 29.5k | 0.0224 | 2.31 | 103x |
| `stanguide_changepoint` | 2.53x | 7.05k | 0.708 | 3.9 | 5.51x |
| `brms_gp_expquad` | 2.52x | 52.4k | 0.323 | 7.37 | 22.8x |
| `brms_negbin_fixed` | 2.51x | 19.4k | 0.0817 | 2.59 | 31.7x |
| `cm_invgaussian` | 2.51x | 68.7k | 276 | 695 | 2.52x |
| `brms_cumulative_cs` | 2.5x | 22.3k | 0.564 | 5 | 8.86x |
| `hbayesdm_prl_rp` | 2.42x | 49.6k | 4.23 | 13.8 | 3.26x |
| `brms_mi` | 2.42x | 15.1k | 0.0186 | 2.72 | 146x |
| `brms_cratio_cs` | 2.41x | 13.7k | 0.592 | 5.01 | 8.46x |
| `brms_weights_trunc` | 2.41x | 25.1k | 0.0869 | 2.64 | 30.4x |
| `cm_logweibull` | 2.41x | 90.4k | 1.38 | 6.42 | 4.66x |
| `bones_model` | 2.4x | 14.7k | 0.34 | 3.28 | 9.67x |
| `brms_cosy` | 2.4x | 14.7k | 0.0478 | 5.53 | 116x |
| `brms_sratio_cs` | 2.37x | 20.4k | 0.891 | 5.99 | 6.72x |
| `brms_negbinomial` | 2.37x | 1.49M | 0.932 | 4.4 | 4.72x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.36x | 87.8k | 1.89 | 17.4 | 9.21x |
| `ch09_m9_5` | 2.36x | 398k | 0.0606 | 1.57 | 25.9x |
| `Mb_model` | 2.36x | 11k | 0.26 | 2.82 | 10.8x |
| `cm_loggamma` | 2.36x | 226k | 5.36 | 15.9 | 2.96x |
| `one_comp_mm_elim_abs` | 2.35x | 18.9k | 3.84 | 11.1 | 2.9x |
| `brms_sratio` | 2.35x | 10.4k | 0.34 | 3.22 | 9.47x |
| `cm_gamma` | 2.34x | 2.01M | 30.2 | 73 | 2.42x |
| `brms_exgaussian` | 2.34x | 25.1k | 0.0319 | 2.8 | 88x |
| `brms_trunc` | 2.33x | 27.2k | 0.0911 | 2.59 | 28.4x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.32x | 244k | 0.726 | 4.32 | 5.94x |
| `ch09_m9_4` | 2.31x | 1.55M | 0.215 | 1.92 | 8.95x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.0836 | 3.38 | 40.4x |
| `examplemodels_mr_ss` | 2.3x | 9.59k | 2.47 | 7.82 | 3.17x |
| `ch11_m11_8` | 2.3x | 50.9k | 0.0208 | 1.89 | 90.8x |
| `ch13_m13_1` | 2.3x | 18.5k | 0.0198 | 1.92 | 97.1x |
| `ch14_m14_2` | 2.29x | 135k | 1.42 | 9.82 | 6.89x |
| `brms_ar_cov` | 2.28x | 11.2k | 0.0439 | 6.2 | 141x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.28x | 71.2k | 12.9 | 34.6 | 2.67x |
| `Rate_3_model` | 2.25x | 5.2k | 0.00906 | 1.28 | 141x |
| `ch13_m13_2` | 2.24x | 22.9k | 0.0245 | 2.11 | 86.1x |
| `brms_sratio_plain` | 2.24x | 15.4k | 0.511 | 3.71 | 7.26x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0105 | 1.81 | 172x |
| `cm_choco` | 2.23x | 15.1k | 0.54 | 4.79 | 8.88x |
| `brms_cratio` | 2.22x | 10.4k | 0.34 | 3.17 | 9.33x |
| `Rate_5_model` | 2.2x | 5.33k | 0.00843 | 1.38 | 164x |
| `cm_lnr` | 2.19x | 41.9k | 4.09 | 12.7 | 3.09x |
| `brms_skewnormal` | 2.18x | 15.5k | 0.0285 | 2.85 | 99.9x |
| `brms_mv_norescor` | 2.17x | 11.6k | 0.0157 | 2.3 | 147x |
| `wells_interaction_model` | 2.17x | 32.1k | 0.321 | 2.71 | 8.45x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.15x | 11.2k | 0.119 | 2.37 | 19.9x |
| `gp_regr` | 2.14x | 8.82k | 0.0233 | 4.79 | 206x |
| `ch13_m13_3` | 2.13x | 27.8k | 0.0312 | 2.02 | 64.6x |
| `cm_lba1` | 2.13x | 145k | 6.12 | 16.6 | 2.71x |
| `wells_dae_model` | 2.13x | 24.2k | 0.248 | 2.55 | 10.3x |
| `cm_weibull` | 2.13x | 2.03M | 30.7 | 67.5 | 2.2x |
| `brms_custom_vint` | 2.12x | 10.5k | 0.0393 | 2.41 | 61.4x |
| `kronecker_gp` | 2.11x | 2M | 220 | 470 | 2.14x |
| `ch11_m11_7` | 2.09x | 7.03k | 0.00958 | 1.77 | 185x |
| `cm_rdm` | 2.08x | 67.7k | 7.84 | 20 | 2.55x |
| `multinma_smoking_re` | 2.07x | 120k | 0.217 | 16.5 | 75.9x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.06x | 30.9k | 0.341 | 4.24 | 12.4x |
| `brms_mv_subset` | 2.05x | 12.1k | 0.0158 | 2.3 | 146x |
| `wells_dist100ars_model` | 2.04x | 19.1k | 0.184 | 2.39 | 13x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.04x | 21.6k | 2.33 | 7.24 | 3.11x |
| `brms_threading` | 2.03x | 11.8k | 0.0134 | 2.22 | 165x |
| `aalto_binom2` | 2.01x | 7.7k | 0.00864 | 1.39 | 160x |
| `brms_cumulative_cloglog` | 2.01x | 20.3k | 0.0437 | 2.53 | 57.9x |
| `brms_bernoulli` | 1.99x | 8.63k | 0.0107 | 2.07 | 193x |
| `rstanarm_glmer_nb_count` | 1.98x | 221k | 1.18 | 17.7 | 15x |
| `wells_daae_c_model` | 1.97x | 17.6k | 0.199 | 2.58 | 12.9x |
| `wells_dist100_model` | 1.97x | 11.5k | 0.113 | 2.19 | 19.3x |
| `wells_dae_c_model` | 1.97x | 16.5k | 0.177 | 2.51 | 14.2x |
| `cm_invgamma` | 1.96x | 79k | 1.46 | 5.93 | 4.05x |
| `cm_lnr_bench` | 1.96x | 40.1k | 8.54 | 20.6 | 2.41x |
| `garch11` | 1.95x | 23.3k | 0.109 | 2.08 | 19.1x |
| `cm_lognormal` | 1.95x | 68k | 2.7 | 8.57 | 3.17x |
| `Rate_2_model` | 1.94x | 7.31k | 0.0107 | 1.42 | 132x |
| `ch11_m11_5` | 1.94x | 29.3k | 0.23 | 2.47 | 10.8x |
| `brms_vonmises` | 1.94x | 730k | 0.588 | 3.64 | 6.18x |
| `ch11_m11_6` | 1.92x | 16.7k | 0.0181 | 1.98 | 110x |
| `brms_gp` | 1.92x | 47.3k | 0.62 | 7.15 | 11.5x |
| `Rate_1_model` | 1.92x | 4.69k | 0.00801 | 1.25 | 157x |
| `dugongs_model` | 1.91x | 33.4k | 0.0275 | 2.01 | 73.1x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.9x | 42.6k | 0.503 | 9.46 | 18.8x |
| `ch13_m13_4` | 1.9x | 34.4k | 0.283 | 2.92 | 10.3x |
| `brms_gaussian` | 1.9x | 10.9k | 0.0115 | 2.11 | 183x |
| `stanguide_ode_adjoint` | 1.9x | 23.4k | 3.33 | 9.67 | 2.91x |
| `wells_dae_inter_model` | 1.9x | 12.8k | 0.159 | 2.45 | 15.4x |
| `ch13_m13_4b` | 1.9x | 34.4k | 0.288 | 2.8 | 9.75x |
| `ch11_m11_11` | 1.89x | 143k | 0.0601 | 2.67 | 44.5x |
| `aalto_binom` | 1.88x | 5.11k | 0.0077 | 1.25 | 163x |
| `brms_beta_binomial` | 1.88x | 10.4k | 0.0412 | 2.6 | 63.1x |
| `brms_discrete_weibull` | 1.88x | 31.8k | 0.0785 | 2.41 | 30.7x |
| `ch13_m13_6` | 1.85x | 36.1k | 0.303 | 2.93 | 9.69x |
| `brms_beta` | 1.84x | 8.99k | 0.0265 | 2.74 | 104x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0789 | 4.92 | 62.4x |
| `ch14_m14_8` | 1.81x | 204k | 0.387 | 4.37 | 11.3x |
| `aalto_bern` | 1.79x | 5.11k | 0.00928 | 1.44 | 155x |
| `Rate_4_model` | 1.78x | 8.3k | 0.00929 | 1.39 | 150x |
| `cm_invweibull` | 1.77x | 87.1k | 1.83 | 6.3 | 3.44x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.77x | 334k | 31.1 | 61.3 | 1.97x |
| `cm_betagate` | 1.76x | 11.8k | 0.385 | 3.71 | 9.63x |
| `ch13_m13_5` | 1.75x | 18.9k | 0.141 | 2.45 | 17.4x |
| `ch11_m11_4` | 1.72x | 16.5k | 0.122 | 2.17 | 17.8x |
| `examplemodels_ssm` | 1.68x | 186k | 0.101 | 2.32 | 23x |
| `ch12_m12_1` | 1.67x | 11.8k | 0.0194 | 2.21 | 113x |
| `ch12_m12_2` | 1.61x | 64.2k | 0.0571 | 3.14 | 55x |
| `hbayesdm_igt_pvl_delta` | 1.59x | 112k | 3.64 | 9.75 | 2.68x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `2b3a6090717b1da5` (2026-12-25).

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
With loop vectorization on, the median model's gradient is 3.56x faster in Stanli than in CmdStan, against 3.98x for default CmdStan. The speedup changes by more than 10% on 141 of 357 models: it shrinks on 132 and grows on 9. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.4x | 8.16x |
| `brms_nonlinear` | 8.58x | 3.56x |
| `dogs` | 9x | 3.97x |
| `blr` | 3.81x | 1.8x |
| `brms_nl_noloop` | 7.37x | 3.53x |
| `ch14_m14_5` | 13.5x | 6.5x |
| `election88_full` | 5.57x | 2.72x |
| `logistic_regression_rhs` | 2.68x | 1.33x |
| `ch14_m14_4x` | 9.68x | 5.13x |
| `brms_dist_sigma` | 5.66x | 3.04x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 12 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `brms_ma`, `ch09_m9_2`, `garch11`, `stanguide_integrate_1d_normal` are from run `9d814572eee3adf2` (2026-12-25). `arma11`, `kidscore_momiq`, `logearn_height`, `sesame_one_pred_a` are from run `5b05d2de62958789` (2026-12-25). The rerun was flagged again for `arma11`, `kidscore_momiq`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`6e1368a1054ae867691c5029e842c7132f1f334f`<!--/gen-->; tracked differences and executable hashes in manifests |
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
