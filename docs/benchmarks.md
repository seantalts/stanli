# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.59x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.37x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->36x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->32x<!--/gen-->), mostly because CmdStan builds C++ code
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
| `ch12_m12_4` | 4.08e+03x | 18.6k | 0.0267 | 44.9 | 1.68e+03x |
| `aalto_poisson_hurdle` | 424x | 6.92k | 0.0161 | 2.31 | 144x |
| `ch12_m12_3` | 156x | 10.8k | 0.0113 | 1.6 | 142x |
| `ch12_m12_3_alt` | 146x | 11k | 0.0113 | 1.58 | 140x |
| `M0_model` | 102x | 7.46k | 0.0128 | 1.7 | 133x |
| `examplemodels_dlm_nile` | 77.4x | 10.1k | 0.0303 | 9.95 | 329x |
| `nes_logit_model` | 57.3x | 17.8k | 0.00921 | 2.06 | 224x |
| `Mt_model` | 43x | 11k | 0.0171 | 2.68 | 156x |
| `radon_pooled` | 33.5x | 9.33k | 0.112 | 4.76 | 42.3x |
| `aalto_poisson_simple` | 29.1x | 5.02k | 0.0081 | 1.56 | 192x |
| `arK` | 28x | 59.1k | 0.0369 | 2.52 | 68.5x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.3x | 19k | 3.27 | 95.6 | 29.2x |
| `s2_com_poisson` | 23.4x | 42.5k | 0.0675 | 3.65 | 54.1x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.5x | 100k | 2.81 | 62.4 | 22.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.4x | 77.7k | 2.18 | 49.2 | 22.5x |
| `ch12_m12_7` | 19.3x | 48.6k | 6.84 | 133 | 19.5x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.4x | 50.6k | 1.27 | 24.9 | 19.6x |
| `radon_county_intercept` | 18.4x | 62.8k | 1.54 | 29.7 | 19.3x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.3x | 28.5k | 13.5 | 256 | 18.9x |
| `ch12_m12_5` | 18.1x | 37.4k | 5.58 | 103 | 18.4x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18x | 81.2k | 2.05 | 38.6 | 18.9x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.8x | 52.9k | 1.34 | 25.3 | 19x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.7x | 102k | 2.62 | 48 | 18.4x |
| `ctsem_ctsm_400` | 15.7x | 1.89M | 2.43e+03 | 3.76e+04 | 15.5x |
| `gpcm_latent_reg_irt` | 15.3x | 69k | 6.6 | 105 | 15.9x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.59 | 55.5 | 15.4x |
| `sw_asymlaplace` | 14.2x | 23.4k | 0.0169 | 2.44 | 145x |
| `ch16_m16_1` | 14.1x | 301k | 0.605 | 10.3 | 17x |
| `logearn_interaction_z` | 14.1x | 22k | 0.0513 | 2.51 | 48.9x |
| `ch12_m12_6` | 14x | 111k | 22.4 | 308 | 13.7x |
| `logearn_interaction` | 14x | 322k | 0.619 | 10.3 | 16.7x |
| `s2_zi_asymlaplace` | 13.8x | 28.3k | 0.0205 | 2.54 | 124x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.1x | 68.5k | 1.57 | 22.5 | 14.3x |
| `s2_custom_vreal` | 13.1x | 10.2k | 0.0122 | 2.34 | 192x |
| `ch14_m14_5` | 13x | 12k | 0.0188 | 1.88 | 99.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13x | 47.3k | 1.09 | 15.6 | 14.3x |
| `ctsem_ctsm` | 12.9x | 1.08M | 173 | 2.36e+03 | 13.6x |
| `cm_betadiscrete` | 12.4x | 9.91k | 1.89 | 26.6 | 14.1x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.2x | 59.7k | 2.31 | 29.9 | 13x |
| `logearn_logheight_male` | 12.2x | 715k | 1.1 | 15.1 | 13.8x |
| `logearn_height_male` | 12.2x | 189k | 0.3 | 5.24 | 17.5x |
| `rbioacc_odetk` | 12.2x | 20.4k | 0.434 | 10.5 | 24.1x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.89 | 61.4 | 12.5x |
| `hbayesdm_dd_hyperbolic` | 11.9x | 54.2k | 1.04 | 14.7 | 14.2x |
| `ch09_m5_8s` | 11.3x | 1.37M | 0.274 | 4.75 | 17.3x |
| `kidscore_interaction_z` | 11x | 24k | 0.0298 | 2.09 | 70.1x |
| `ch09_m5_8s2` | 10.9x | 1.11M | 0.235 | 4.22 | 17.9x |
| `kidscore_interaction_c2` | 10.6x | 17.7k | 0.0243 | 1.95 | 80.2x |
| `walker_rw1_model` | 10.5x | 16.9k | 0.154 | 6.02 | 39.2x |
| `kidscore_mom_work` | 10.5x | 40.5k | 0.0455 | 2.08 | 45.7x |
| `ch14_m14_6` | 10.4x | 21.6k | 0.244 | 8.51 | 34.9x |
| `kidscore_interaction` | 10.4x | 178k | 0.169 | 3.43 | 20.3x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0226 | 1.94 | 85.7x |
| `ch14_m14_6x` | 10.2x | 21.6k | 0.247 | 8.48 | 34.3x |
| `s2_logistic_normal` | 10.1x | 13.6k | 0.0431 | 5.58 | 130x |
| `ch14_m14_4` | 9.81x | 9.05k | 0.0141 | 1.76 | 125x |
| `nes` | 9.76x | 90.8k | 0.705 | 8.73 | 12.4x |
| `sw_hurdle_lognormal` | 9.59x | 12.5k | 0.0174 | 2.42 | 139x |
| `ch14_m14_4x` | 9.54x | 9.05k | 0.0146 | 1.76 | 120x |
| `logearn_height` | 9.47x | 138k | 0.167 | 3.12 | 18.7x |
| `earn_height` | 9.26x | 150k | 0.182 | 3.32 | 18.2x |
| `log10earn_height` | 9.1x | 143k | 0.172 | 3.09 | 17.9x |
| `multi_occupancy` | 9.01x | 98.9k | 0.713 | 11.1 | 15.6x |
| `dogs` | 8.94x | 20.7k | 0.178 | 4.04 | 22.7x |
| `rats_model` | 8.91x | 54.5k | 0.0426 | 2.14 | 50.3x |
| `rstanarm_glm_gaussian` | 8.85x | 14.9k | 0.0574 | 23.6 | 412x |
| `cm_ddm` | 8.59x | 44.5k | 313 | 2.69e+03 | 8.6x |
| `sw_se` | 8.45x | 7.2k | 0.011 | 2.33 | 212x |
| `kidscore_momhsiq` | 8.42x | 90.5k | 0.0763 | 2.31 | 30.3x |
| `sw_binomial` | 8.32x | 7.52k | 0.0126 | 2.42 | 193x |
| `logmesquite_logvash` | 8.12x | 93.7k | 0.0287 | 2.3 | 79.9x |
| `examplemodels_arch1` | 7.99x | 13.8k | 0.0168 | 1.34 | 79.4x |
| `mesquite` | 7.95x | 160k | 0.0488 | 2.17 | 44.6x |
| `logmesquite` | 7.89x | 56.4k | 0.0243 | 2.02 | 83.1x |
| `sw_mono` | 7.85x | 20.4k | 0.018 | 2.85 | 158x |
| `logmesquite_logvas` | 7.81x | 92.3k | 0.0338 | 2.35 | 69.7x |
| `s2_mo_simo_prior` | 7.64x | 21.3k | 0.018 | 2.88 | 160x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.52x | 8.49k | 0.0112 | 2.54 | 228x |
| `sesame_one_pred_a` | 7.51x | 15.5k | 0.0118 | 1.61 | 137x |
| `sw_weights` | 7.45x | 9.98k | 0.0134 | 2.33 | 173x |
| `hdbayes_pwe_npp` | 7.42x | 28.1k | 0.0486 | 3.78 | 77.9x |
| `s2_gp_approx` | 7.15x | 34k | 0.0218 | 4.15 | 190x |
| `examplemodels_ms` | 7.13x | 27.4k | 10.8 | 78 | 7.25x |
| `logmesquite_logva` | 7.12x | 58.7k | 0.0178 | 2.03 | 114x |
| `s2_car_icar` | 7.09x | 1.7M | 0.417 | 6.14 | 14.7x |
| `sw_nonlinear` | 7.07x | 10.9k | 0.0143 | 2.74 | 192x |
| `sw_spline_s` | 7.06x | 37.6k | 0.0204 | 3.36 | 165x |
| `ch13_m13_7nc` | 6.92x | 7.88k | 0.00727 | 1.21 | 167x |
| `s2_car_esicar` | 6.85x | 28.9k | 0.0202 | 3.4 | 168x |
| `ch15_m15_8` | 6.84x | 10.7k | 0.0245 | 1.84 | 75.3x |
| `ch15_m15_9` | 6.81x | 11.3k | 0.0256 | 2.01 | 78.7x |
| `s2_nl_noloop` | 6.73x | 52.6k | 0.0259 | 2.87 | 111x |
| `mlumr_survival_relaxed` | 6.69x | 96.9k | 1.98 | 18.7 | 9.42x |
| `s2_wiener` | 6.65x | 14.7k | 0.0665 | 2.85 | 42.9x |
| `sw_spline_t2` | 6.63x | 38.1k | 0.0311 | 3.88 | 125x |
| `kidscore_momiq` | 6.61x | 60.1k | 0.0441 | 1.87 | 42.3x |
| `s2_s_by` | 6.58x | 70.7k | 0.0701 | 5.09 | 72.6x |
| `sw_hurdle_gamma` | 6.49x | 13.3k | 0.0193 | 2.42 | 125x |
| `i319_pois_re` | 6.43x | 192k | 0.22 | 5.01 | 22.8x |
| `s2_s_cc` | 6.34x | 30.5k | 0.0176 | 3.19 | 181x |
| `ch09_mp` | 6.31x | 38.9k | 0.00791 | 1.16 | 147x |
| `walker_rw1_model_naive` | 6.29x | 453k | 1.26 | 11.1 | 8.84x |
| `s2_mm` | 6.28x | 26.6k | 0.0203 | 3.57 | 175x |
| `sw_lognormal` | 6.23x | 8.28k | 0.0126 | 2.55 | 202x |
| `s2_mm_weights` | 6.22x | 27.8k | 0.0206 | 3.57 | 174x |
| `kidscore_momhs` | 6.21x | 24.8k | 0.0242 | 1.73 | 71.5x |
| `sw_zi_binomial` | 6.13x | 10.2k | 0.0183 | 2.24 | 122x |
| `sw_me` | 6.09x | 57.9k | 0.0313 | 3.07 | 97.8x |
| `sw_re_pois` | 5.99x | 30k | 0.0191 | 3.4 | 178x |
| `beeguts_guts_sd` | 5.98x | 18.9k | 3.15 | 23.6 | 7.48x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.98x | 23.8k | 0.0718 | 2.6 | 36.2x |
| `sw_acat` | 5.98x | 12.2k | 0.305 | 4.48 | 14.7x |
| `multinma_ndmm_mspline` | 5.97x | 35.4k | 0.211 | 27.7 | 131x |
| `i319_pois_fixed` | 5.95x | 24k | 0.02 | 2.16 | 108x |
| `s2_car` | 5.93x | 30.6k | 0.022 | 3.27 | 149x |
| `s2_t2_by` | 5.9x | 36.4k | 0.0486 | 4.89 | 101x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.77x | 17.3k | 0.0104 | 2.27 | 218x |
| `i319_pois_re2` | 5.69x | 173k | 0.355 | 5.97 | 16.8x |
| `s2_me2_nomecor` | 5.67x | 50.4k | 0.0435 | 3.42 | 78.5x |
| `dogs_hierarchical` | 5.62x | 9.37k | 0.0831 | 2.03 | 24.5x |
| `s2_cumulative_cauchit` | 5.6x | 20.7k | 0.0234 | 2.56 | 110x |
| `sw_mv_rescor` | 5.56x | 13.3k | 0.0318 | 5.25 | 165x |
| `seeds_centered_model` | 5.56x | 41.5k | 0.0248 | 2.75 | 111x |
| `election88_full` | 5.55x | 429k | 74.2 | 418 | 5.64x |
| `bmgarch_bekk_arma` | 5.54x | 414k | 34.3 | 204 | 5.94x |
| `aalto_lin` | 5.54x | 18.2k | 0.0103 | 2.04 | 198x |
| `aalto_lin_std` | 5.51x | 11k | 0.0105 | 2.28 | 216x |
| `GLM_Binomial_model` | 5.5x | 13.3k | 0.0131 | 2.3 | 176x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.49x | 1.03M | 3.94 | 25.5 | 6.46x |
| `s2_invgaussian` | 5.44x | 16.3k | 0.0166 | 2.55 | 154x |
| `sw_re_gauss` | 5.39x | 29.1k | 0.0179 | 3.46 | 193x |
| `s2_gr_by` | 5.35x | 33.2k | 0.022 | 3.85 | 175x |
| `ch15_m15_1` | 5.34x | 30.7k | 0.02 | 2.21 | 111x |
| `oncobayes2_blrm_exnex_sa` | 5.3x | 25.3k | 0.0554 | 12.5 | 226x |
| `s2_dist_sigma_re` | 5.14x | 29.4k | 0.0246 | 3.83 | 156x |
| `sw_mixture` | 5.12x | 303k | 0.411 | 5.71 | 13.9x |
| `s2_gp_by_approx` | 5.11x | 37.2k | 0.0378 | 5.01 | 132x |
| `s2_cox_cens` | 5.09x | 22.1k | 0.0243 | 4.03 | 166x |
| `sw_re_slope` | 5.08x | 53.4k | 0.039 | 5.88 | 151x |
| `ch15_m15_5` | 5.08x | 21.5k | 0.0162 | 2.23 | 138x |
| `i319_gauss_re` | 5x | 41.3k | 0.0492 | 3.94 | 80.1x |
| `sw_dist_sigma` | 4.99x | 10.7k | 0.0156 | 2.68 | 172x |
| `s2_index_mi` | 4.97x | 18.6k | 0.0207 | 3.09 | 149x |
| `s2_hurdle_cumulative` | 4.97x | 11.2k | 0.0309 | 3.07 | 99.1x |
| `ch15_m15_6` | 4.96x | 15.6k | 0.0126 | 1.92 | 152x |
| `ch13_m13_7` | 4.92x | 19.9k | 0.00748 | 1.18 | 157x |
| `ldaK2` | 4.91x | 19.8k | 0.46 | 4.8 | 10.4x |
| `sw_acat_cs` | 4.88x | 18.3k | 0.663 | 7.04 | 10.6x |
| `s2_mmc` | 4.87x | 35.4k | 0.0408 | 6.06 | 149x |
| `s2_gr_student` | 4.86x | 52.2k | 0.0549 | 4.14 | 75.4x |
| `low_dim_gauss_mix` | 4.83x | 14k | 0.309 | 3.47 | 11.2x |
| `ch15_m15_2` | 4.79x | 32.4k | 0.026 | 2.48 | 95.5x |
| `seeds_model` | 4.79x | 38.4k | 0.0247 | 2.49 | 101x |
| `s2_mv_shared_re` | 4.78x | 36.8k | 0.0395 | 6.17 | 156x |
| `extra_hurdle_poisson` | 4.77x | 8.4k | 0.00983 | 1.47 | 149x |
| `s2_cumulative_probit` | 4.7x | 13.7k | 0.0243 | 2.63 | 108x |
| `dogs_log` | 4.67x | 12.1k | 0.14 | 2.73 | 19.4x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 4.65x | 192k | 11.7 | 74.4 | 6.36x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.64x | 44.4k | 0.993 | 6.5 | 6.55x |
| `seeds_stanified_model` | 4.63x | 42.2k | 0.0243 | 2.41 | 99x |
| `hbayesdm_gng_m4` | 4.6x | 67.7k | 5.69 | 33.1 | 5.81x |
| `kilpisjarvi` | 4.55x | 1.12M | 0.184 | 2.36 | 12.8x |
| `GLMM1_model` | 4.54x | 32.8k | 0.251 | 3.31 | 13.2x |
| `ch11_m_pois` | 4.52x | 6.85k | 0.00933 | 1.4 | 150x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 4.48x | 163k | 10.1 | 65 | 6.41x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.47x | 34.3k | 0.192 | 13.1 | 68.1x |
| `s2_gev` | 4.45x | 12.2k | 0.0252 | 2.68 | 106x |
| `sw_zi_poisson` | 4.42x | 11.5k | 0.0181 | 2.2 | 122x |
| `normal_mixture` | 4.41x | 7.96k | 0.168 | 2.04 | 12.1x |
| `s2_cox` | 4.41x | 30.6k | 0.0273 | 3.08 | 113x |
| `s2_mi_trunc_lb` | 4.4x | 37.9k | 0.0673 | 3.51 | 52.2x |
| `sw_hurdle_pois` | 4.38x | 10.4k | 0.0223 | 2.21 | 99.3x |
| `logmesquite_logvolume` | 4.26x | 12.4k | 0.0105 | 1.8 | 172x |
| `s2_nlf` | 4.26x | 9.42k | 0.0171 | 2.82 | 165x |
| `s2_categorical_re` | 4.22x | 34.6k | 0.0731 | 4.63 | 63.3x |
| `s2_mixture_theta` | 4.21x | 80.4k | 0.177 | 4.07 | 23x |
| `s2_sar` | 4.2x | 10.9k | 0.0335 | 3 | 89.6x |
| `sw_re_bern` | 4.2x | 27.4k | 0.0205 | 3.54 | 173x |
| `ldaK5` | 4.16x | 1.76M | 2.54e+03 | 1.05e+04 | 4.15x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 578 | 2.36e+03 | 4.09x |
| `aalto_grp_prior_mean` | 4.11x | 19.3k | 0.0109 | 2.14 | 197x |
| `aalto_grp_aov` | 4.04x | 12.5k | 0.00929 | 2.03 | 219x |
| `cm_exgaussian` | 4.03x | 14k | 0.146 | 3.26 | 22.4x |
| `s2_sar_error` | 3.95x | 11.4k | 0.0367 | 3.06 | 83.2x |
| `radon_county` | 3.94x | 48.8k | 1.07 | 6.03 | 5.66x |
| `s2_rate` | 3.92x | 7.8k | 0.0128 | 2.46 | 192x |
| `stanguide_copula` | 3.89x | 13.5k | 0.0964 | 4.19 | 43.4x |
| `s2_me2` | 3.87x | 71.6k | 0.0929 | 5.99 | 64.5x |
| `eight_schools_centered` | 3.84x | 32.4k | 0.0117 | 1.92 | 164x |
| `ctsem_ctsm_post4_100` | 3.81x | 616k | 7.19e+03 | 2.73e+04 | 3.79x |
| `blr` | 3.76x | 32.4k | 0.0169 | 2.14 | 127x |
| `ch11_m11_9` | 3.76x | 5.08k | 0.00878 | 1.49 | 169x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.73x | 33.7k | 0.231 | 4.9 | 21.2x |
| `s2_zoi_beta` | 3.71x | 12.1k | 0.0338 | 2.57 | 76.1x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.65x | 1.45M | 2.49 | 11.6 | 4.68x |
| `i320_gp_matern32` | 3.65x | 133k | 1.06 | 10.3 | 9.73x |
| `Mh_model` | 3.64x | 53.8k | 0.586 | 4.37 | 7.46x |
| `Survey_model` | 3.64x | 11.1k | 0.214 | 2.64 | 12.3x |
| `sir` | 3.63x | 127k | 8.99 | 35.4 | 3.93x |
| `Mth_model` | 3.62x | 33.9k | 0.947 | 6.81 | 7.19x |
| `examplemodels_kidney` | 3.6x | 183k | 0.49 | 4.61 | 9.41x |
| `lsat_model` | 3.59x | 40.8k | 1.1 | 6.44 | 5.83x |
| `bym2_offset_only` | 3.58x | 202k | 6.13 | 25.3 | 4.12x |
| `dogs_nonhierarchical` | 3.53x | 56.4k | 0.708 | 8.85 | 12.5x |
| `sw_cens` | 3.53x | 10.8k | 0.0211 | 3.17 | 150x |
| `s2_zi_beta` | 3.53x | 10.2k | 0.0319 | 2.53 | 79.4x |
| `ch16_m16_4` | 3.5x | 35.3k | 0.0653 | 2.03 | 31.1x |
| `bayesdfa_dfa_gp` | 3.43x | 86.1k | 0.282 | 32.5 | 115x |
| `ch09_m9_2` | 3.42x | 46.7k | 0.0107 | 1.41 | 132x |
| `ch09_m9_3` | 3.4x | 10.8k | 0.00798 | 1.41 | 176x |
| `soil_incubation` | 3.4x | 203k | 2.74 | 11.5 | 4.2x |
| `aalto_grp_prior_mean_var` | 3.39x | 59.3k | 0.0232 | 3.03 | 131x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.37x | 63.3k | 1.92 | 13.7 | 7.12x |
| `hmm_drive_1` | 3.36x | 39.6k | 1.84 | 10 | 5.46x |
| `i319_negbin_re` | 3.34x | 66.7k | 0.272 | 4.81 | 17.7x |
| `sw_re_negbin` | 3.33x | 30.3k | 0.0356 | 3.68 | 103x |
| `ch14_m14_7` | 3.3x | 143k | 1.48 | 13.4 | 9.03x |
| `Mtbh_model` | 3.3x | 34.3k | 0.481 | 5.77 | 12x |
| `pilots` | 3.28x | 551k | 0.168 | 2.69 | 16x |
| `stanguide_cjs_history` | 3.27x | 60.8k | 0.0173 | 1.86 | 108x |
| `i320_mi_nhanes` | 3.27x | 312k | 0.193 | 4.16 | 21.5x |
| `accel_gp` | 3.26x | 1.5M | 4.24 | 18.5 | 4.36x |
| `ch14_m14_1` | 3.26x | 37.6k | 0.0913 | 6.7 | 73.5x |
| `sw_gamma` | 3.25x | 9.45k | 0.0153 | 2.6 | 170x |
| `bayesdfa_dfa` | 3.22x | 171k | 0.212 | 32.2 | 152x |
| `aalto_binomb` | 3.21x | 5.61k | 0.00743 | 1.28 | 172x |
| `cm_exwald` | 3.18x | 68k | 2.86 | 12.4 | 4.34x |
| `ch09_m9_1` | 3.17x | 11.3k | 0.0178 | 2.04 | 115x |
| `i320_pois_trunc_ub` | 3.16x | 21.9k | 0.189 | 2.88 | 15.2x |
| `cm_bisa` | 3.12x | 27.9k | 0.435 | 4.44 | 10.2x |
| `lotka_volterra` | 3.11x | 75.1k | 1.49 | 7.74 | 5.21x |
| `s2_multinomial` | 3.11x | 12.9k | 0.0561 | 3.03 | 54x |
| `ch09_m9_1_chains4` | 3.11x | 11.3k | 0.0176 | 2.04 | 116x |
| `prophet` | 3.1x | 1.66M | 40 | 126 | 3.16x |
| `hierarchical_gp` | 3.08x | 352k | 5.02 | 24.1 | 4.81x |
| `wells_dist` | 3.07x | 26.5k | 0.368 | 2.8 | 7.6x |
| `sw_poisson` | 3.07x | 9.85k | 0.0116 | 1.91 | 165x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.07x | 33.5k | 0.771 | 14.6 | 19x |
| `s2_cens_interval` | 3.06x | 8.94k | 0.0225 | 2.61 | 116x |
| `s2_shifted_lognormal` | 3.03x | 15.1k | 0.0189 | 2.79 | 148x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3x | 27.9k | 0.143 | 3.84 | 26.8x |
| `hier_2pl` | 3x | 59.4k | 8.7 | 32.2 | 3.7x |
| `sw_student` | 2.98x | 12.7k | 0.0171 | 2.71 | 159x |
| `accel_splines` | 2.97x | 1.86M | 6.09 | 21.6 | 3.55x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.96x | 887k | 2.37 | 9.96 | 4.21x |
| `cm_logstudent` | 2.96x | 2.02M | 18.3 | 57.4 | 3.14x |
| `covid19imperial_v3` | 2.96x | 473k | 60.1 | 185 | 3.07x |
| `covid19imperial_v2` | 2.95x | 473k | 59.3 | 182 | 3.06x |
| `GLMM_Poisson_model` | 2.95x | 75.6k | 0.0552 | 3.02 | 54.8x |
| `s2_unstr` | 2.92x | 46.4k | 0.117 | 6.76 | 57.7x |
| `surgical_model` | 2.92x | 22.2k | 0.0141 | 2.23 | 157x |
| `ch13_m13_4nc` | 2.92x | 75.5k | 0.614 | 4.04 | 6.58x |
| `sw_cumulative` | 2.91x | 9.89k | 0.084 | 2.82 | 33.6x |
| `ch14_m14_10` | 2.9x | 11.2k | 1.76 | 8.29 | 4.7x |
| `hmm_gaussian` | 2.9x | 63.9k | 6.28 | 22.1 | 3.52x |
| `sw_arma` | 2.88x | 42.2k | 0.0712 | 3.36 | 47.2x |
| `irt_2pl` | 2.85x | 61.4k | 0.795 | 5.16 | 6.49x |
| `ch14_m14_9` | 2.84x | 12.5k | 1.95 | 8.63 | 4.42x |
| `cm_geg` | 2.83x | 54k | 1.26 | 6.49 | 5.13x |
| `cm_lba2` | 2.83x | 140k | 7.3 | 24.4 | 3.34x |
| `ch14_m14_3` | 2.81x | 65.2k | 0.518 | 6.69 | 12.9x |
| `rmsb_ormcon_logistic` | 2.8x | 30.8k | 1.63 | 14.1 | 8.64x |
| `nn_rbm1bJ10` | 2.79x | 2.03M | 145 | 409 | 2.82x |
| `rmsb_ormcon_probit` | 2.78x | 31.9k | 2.08 | 15.3 | 7.37x |
| `s2_mi_lognormal` | 2.76x | 14.8k | 0.0217 | 3.47 | 160x |
| `s2_hurdle_negbin` | 2.74x | 15.2k | 0.056 | 2.4 | 42.8x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.72x | 51k | 0.0345 | 2.82 | 81.7x |
| `ch14_m14_11` | 2.71x | 12.7k | 3.18 | 11.8 | 3.69x |
| `diamonds` | 2.71x | 1.51M | 18.4 | 52.3 | 2.84x |
| `rstanarm_glmer_bernoulli` | 2.7x | 57.3k | 0.409 | 15.4 | 37.8x |
| `hmm_example` | 2.7x | 25.1k | 0.271 | 3.86 | 14.2x |
| `logistic_regression_rhs` | 2.67x | 137k | 5.46 | 18.3 | 3.35x |
| `i320_pois_trunc_both` | 2.66x | 21.9k | 0.274 | 3.27 | 12x |
| `iohmm_reg` | 2.66x | 462k | 60.8 | 167 | 2.75x |
| `hmm_drive_0` | 2.66x | 24.5k | 1.32 | 7.48 | 5.68x |
| `ch15_m15_7` | 2.65x | 28k | 0.146 | 7.08 | 48.4x |
| `bmgarch_ccc` | 2.65x | 62.2k | 3.7 | 23.7 | 6.41x |
| `stanguide_changepoint` | 2.64x | 7.05k | 0.677 | 3.89 | 5.75x |
| `ch11_m11_10` | 2.63x | 10.7k | 0.0117 | 2.24 | 192x |
| `sw_ar` | 2.62x | 10.4k | 0.0221 | 3.12 | 141x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.62x | 47.5k | 4.95 | 16.6 | 3.36x |
| `GLM_Poisson_model` | 2.61x | 29.5k | 0.0215 | 2.31 | 108x |
| `s2_frechet` | 2.6x | 33.2k | 0.0483 | 2.9 | 60.1x |
| `arma11` | 2.6x | 11.2k | 0.0331 | 1.96 | 59.4x |
| `examplemodels_stagnant2` | 2.58x | 56.7k | 0.0275 | 2.05 | 74.8x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.87 | 12.6 | 4.39x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.57x | 99.2k | 0.873 | 4.65 | 5.33x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.57x | 27.3k | 0.0537 | 2.36 | 43.9x |
| `aalto_lin_std_t` | 2.57x | 13k | 0.0124 | 2.52 | 203x |
| `hdbayes_lm_npp` | 2.56x | 88.7k | 0.094 | 6.48 | 69x |
| `sw_weibull` | 2.55x | 10.3k | 0.0222 | 2.76 | 124x |
| `s2_gp_by_gr` | 2.55x | 59.6k | 0.252 | 8.65 | 34.4x |
| `ch14_m14_8nc` | 2.51x | 263k | 0.4 | 5.99 | 14.9x |
| `losscurve_sislob` | 2.49x | 21.3k | 0.0341 | 3.18 | 93.3x |
| `cm_loggamma` | 2.48x | 226k | 5.09 | 16 | 3.14x |
| `cm_logweibull` | 2.48x | 90.4k | 1.32 | 6.36 | 4.81x |
| `i319_negbin_fixed` | 2.46x | 19.4k | 0.0829 | 2.59 | 31.3x |
| `ch15_m15_3` | 2.44x | 7.74k | 0.101 | 1.75 | 17.3x |
| `sw_ma` | 2.43x | 11.1k | 0.0246 | 3.14 | 128x |
| `sw_cumulative_cs` | 2.43x | 22.3k | 0.575 | 4.99 | 8.69x |
| `ch15_m15_4` | 2.41x | 8.81k | 0.096 | 1.74 | 18.1x |
| `sw_negbinomial` | 2.4x | 1.49M | 0.93 | 4.43 | 4.76x |
| `sw_sratio` | 2.4x | 10.4k | 0.346 | 3.24 | 9.38x |
| `sw_zi_negbin` | 2.4x | 20.5k | 0.0519 | 2.37 | 45.7x |
| `sw_cratio_cs` | 2.39x | 13.7k | 0.594 | 5 | 8.41x |
| `sw_mi` | 2.36x | 15.1k | 0.0178 | 2.72 | 153x |
| `cm_gamma` | 2.35x | 2.01M | 29.1 | 71.3 | 2.45x |
| `hbayesdm_prl_rp` | 2.35x | 49.6k | 4.36 | 13.9 | 3.19x |
| `ch09_m9_5` | 2.34x | 398k | 0.0605 | 1.57 | 25.9x |
| `ch09_m9_4` | 2.34x | 1.55M | 0.214 | 1.92 | 8.98x |
| `Mb_model` | 2.34x | 11k | 0.262 | 2.82 | 10.8x |
| `normal_mixture_k` | 2.32x | 243k | 41.1 | 96.9 | 2.36x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.32x | 244k | 0.744 | 4.32 | 5.81x |
| `gp_pois_regr` | 2.31x | 396k | 0.507 | 6.21 | 12.2x |
| `bones_model` | 2.3x | 14.7k | 0.356 | 3.29 | 9.23x |
| `i320_sratio_cs` | 2.3x | 20.4k | 0.906 | 5.94 | 6.55x |
| `ch11_m11_5` | 2.29x | 29.3k | 0.199 | 2.48 | 12.5x |
| `examplemodels_mr_ss` | 2.27x | 9.59k | 2.51 | 7.79 | 3.11x |
| `ch11_m11_8` | 2.26x | 50.9k | 0.0213 | 1.89 | 89x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0102 | 1.81 | 177x |
| `Rate_3_model` | 2.24x | 5.2k | 0.00827 | 1.28 | 155x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.23x | 87.8k | 1.99 | 17.4 | 8.76x |
| `dugongs_model` | 2.23x | 33.4k | 0.0253 | 2.01 | 79.7x |
| `sw_cratio` | 2.22x | 10.4k | 0.345 | 3.16 | 9.15x |
| `ch14_m14_2` | 2.21x | 135k | 1.44 | 9.76 | 6.79x |
| `cm_lba1` | 2.2x | 145k | 6.03 | 16.7 | 2.77x |
| `Rate_5_model` | 2.2x | 5.33k | 0.00873 | 1.38 | 159x |
| `i320_sratio_plain` | 2.19x | 15.4k | 0.522 | 3.72 | 7.12x |
| `one_comp_mm_elim_abs` | 2.15x | 18.9k | 4.05 | 10.9 | 2.68x |
| `sw_mv_norescor` | 2.15x | 11.6k | 0.015 | 2.3 | 153x |
| `cm_invgamma` | 2.15x | 79k | 1.31 | 5.91 | 4.52x |
| `cm_choco` | 2.14x | 15.1k | 0.567 | 4.82 | 8.49x |
| `s2_custom_vint` | 2.14x | 10.5k | 0.04 | 2.41 | 60.3x |
| `cm_lnr` | 2.13x | 41.9k | 4.2 | 12.6 | 3.01x |
| `cm_lognormal` | 2.13x | 68k | 2.51 | 8.61 | 3.43x |
| `cm_invgaussian` | 2.12x | 68.7k | 325 | 691 | 2.12x |
| `s2_weights_trunc` | 2.11x | 25.1k | 0.0973 | 2.65 | 27.2x |
| `sw_skewnormal` | 2.11x | 15.5k | 0.0285 | 2.85 | 100x |
| `multinma_smoking_re` | 2.11x | 120k | 0.203 | 16.5 | 81x |
| `s2_cosy` | 2.1x | 14.7k | 0.0519 | 5.53 | 107x |
| `ch11_m11_6` | 2.1x | 16.7k | 0.0158 | 1.98 | 125x |
| `examplemodels_sur` | 2.09x | 30.2k | 0.332 | 4.82 | 14.6x |
| `ch13_m13_4b` | 2.09x | 34.4k | 0.251 | 2.8 | 11.1x |
| `rstanarm_glmer_nb_count` | 2.09x | 221k | 1.13 | 17.7 | 15.7x |
| `cm_rdm` | 2.09x | 67.7k | 8.04 | 20.2 | 2.52x |
| `ch13_m13_4` | 2.09x | 34.4k | 0.255 | 2.92 | 11.5x |
| `cm_weibull` | 2.09x | 2.03M | 30.3 | 66.1 | 2.18x |
| `aalto_binom2` | 2.08x | 7.7k | 0.00882 | 1.39 | 157x |
| `s2_ar_cov` | 2.08x | 11.2k | 0.045 | 6.2 | 138x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.07x | 30.9k | 0.335 | 4.25 | 12.7x |
| `ch13_m13_6` | 2.07x | 36.1k | 0.265 | 2.93 | 11.1x |
| `s2_dirichlet` | 2.06x | 12.6k | 0.092 | 3.38 | 36.7x |
| `ch11_m11_7` | 2.06x | 7.03k | 0.00894 | 1.77 | 198x |
| `sw_trunc` | 2.06x | 27.2k | 0.102 | 2.59 | 25.3x |
| `kronecker_gp` | 2.05x | 2M | 225 | 466 | 2.07x |
| `s2_mv_subset` | 2.05x | 12.1k | 0.0152 | 2.3 | 151x |
| `garch11` | 2.04x | 23.3k | 0.104 | 2.08 | 20.1x |
| `s2_threading` | 2.02x | 11.8k | 0.0137 | 2.22 | 163x |
| `ch13_m13_5` | 2.01x | 18.9k | 0.121 | 2.45 | 20.3x |
| `ch13_m13_2` | 2x | 22.9k | 0.0258 | 2.11 | 81.7x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2x | 21.6k | 2.42 | 7.26 | 3x |
| `ch11_m11_4` | 1.99x | 16.5k | 0.106 | 2.16 | 20.4x |
| `ch13_m13_1` | 1.96x | 18.5k | 0.0195 | 1.92 | 98.8x |
| `Rate_1_model` | 1.96x | 4.69k | 0.00751 | 1.25 | 167x |
| `sw_vonmises` | 1.95x | 730k | 0.584 | 3.63 | 6.23x |
| `Rate_2_model` | 1.95x | 7.31k | 0.0091 | 1.42 | 156x |
| `s2_cumulative_cloglog` | 1.93x | 20.3k | 0.0438 | 2.53 | 57.7x |
| `ch13_m13_3` | 1.91x | 27.8k | 0.0316 | 2.02 | 63.8x |
| `aalto_binom` | 1.89x | 5.11k | 0.008 | 1.25 | 157x |
| `cm_lnr_bench` | 1.89x | 40.1k | 8.63 | 20.3 | 2.35x |
| `sw_gaussian` | 1.88x | 10.9k | 0.0116 | 2.11 | 182x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.88x | 42.6k | 0.497 | 9.45 | 19x |
| `i320_gp_expquad` | 1.88x | 52.4k | 0.429 | 7.36 | 17.1x |
| `wells_dae_model` | 1.86x | 24.2k | 0.284 | 2.56 | 9.01x |
| `sw_categorical` | 1.85x | 11k | 0.0182 | 3.17 | 174x |
| `s2_discrete_weibull` | 1.84x | 31.8k | 0.0788 | 2.41 | 30.6x |
| `s2_beta_binomial` | 1.84x | 10.4k | 0.0413 | 2.6 | 62.9x |
| `sw_bernoulli` | 1.84x | 8.63k | 0.0114 | 2.07 | 181x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0761 | 4.92 | 64.7x |
| `gp_regr` | 1.81x | 8.82k | 0.0254 | 4.79 | 189x |
| `wells_interaction_model` | 1.8x | 32.1k | 0.382 | 2.7 | 7.09x |
| `sw_beta` | 1.8x | 8.99k | 0.0264 | 2.74 | 104x |
| `cm_invweibull` | 1.78x | 87.1k | 1.8 | 6.32 | 3.51x |
| `ch11_m11_11` | 1.78x | 143k | 0.0619 | 2.67 | 43.2x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.78x | 11.2k | 0.139 | 2.37 | 17x |
| `ch14_m14_8` | 1.74x | 204k | 0.401 | 4.37 | 10.9x |
| `Rate_4_model` | 1.74x | 8.3k | 0.00868 | 1.39 | 161x |
| `aalto_bern` | 1.74x | 5.11k | 0.00949 | 1.44 | 152x |
| `ch12_m12_1` | 1.73x | 11.8k | 0.0182 | 2.21 | 121x |
| `wells_dae_c_model` | 1.71x | 16.5k | 0.199 | 2.51 | 12.6x |
| `stanguide_ode_adjoint` | 1.71x | 23.4k | 3.71 | 9.56 | 2.58x |
| `cm_betagate` | 1.7x | 11.8k | 0.405 | 3.72 | 9.18x |
| `hbayesdm_igt_pvl_delta` | 1.69x | 112k | 3.45 | 9.82 | 2.85x |
| `wells_dist100ars_model` | 1.69x | 19.1k | 0.223 | 2.4 | 10.8x |
| `examplemodels_ssm` | 1.67x | 186k | 0.103 | 2.32 | 22.5x |
| `s2_fcor` | 1.62x | 9.87k | 0.0912 | 3.93 | 43.1x |
| `ch12_m12_2` | 1.61x | 64.2k | 0.0561 | 3.14 | 56x |
| `wells_daae_c_model` | 1.59x | 17.6k | 0.245 | 2.58 | 10.5x |
| `sw_gp` | 1.57x | 47.3k | 0.742 | 7.16 | 9.65x |
| `wells_dae_inter_model` | 1.56x | 12.8k | 0.187 | 2.45 | 13.1x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 1.48x | 71.2k | 19.5 | 34.3 | 1.76x |
| `sw_exgaussian` | 1.41x | 25.1k | 0.0441 | 2.8 | 63.6x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.41x | 334k | 38.8 | 60.8 | 1.57x |
| `wells_dist100_model` | 1.4x | 11.5k | 0.156 | 2.19 | 14.1x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `bfc617f522db6685` (2026-12-21).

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
With loop vectorization on, the median model's gradient is 3.30x faster in Stanli than in CmdStan, against 3.63x for default CmdStan. The speedup changes by more than 10% on 142 of 357 models: it shrinks on 134 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.5x | 8.16x |
| `sw_nonlinear` | 7.07x | 2.96x |
| `dogs` | 8.94x | 3.91x |
| `blr` | 3.76x | 1.77x |
| `s2_nl_noloop` | 6.73x | 3.25x |
| `logistic_regression_rhs` | 2.67x | 1.3x |
| `election88_full` | 5.55x | 2.72x |
| `ch14_m14_5` | 13x | 6.44x |
| `sw_dist_sigma` | 4.99x | 2.63x |
| `ch14_m14_4` | 9.81x | 5.19x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 48 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `ch09_m9_2`, `ch09_m9_3`, `radon_pooled`, `radon_variable_intercept_centered`, `radon_variable_intercept_noncentered`, `radon_variable_intercept_slope_centered`, `radon_variable_intercept_slope_noncentered`, `radon_variable_slope_centered`, `radon_variable_slope_noncentered`, `rats_model`, `rbioacc_odetk`, `rmsb_ormcon_logistic`, `rmsb_ormcon_probit`, `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr`, `s2_ar_cov`, `s2_beta_binomial`, `s2_car`, `s2_car_esicar`, `s2_car_icar`, `s2_categorical_re`, `s2_cens_interval`, `s2_com_poisson`, `s2_cosy`, `s2_cox`, `s2_cox_cens`, `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal`, `s2_dirichlet`, `s2_discrete_weibull`, `s2_dist_sigma_re`, `s2_fcor`, `s2_mi_lognormal`, `s2_mi_trunc_lb`, `s2_mixture_theta`, `s2_mm`, `s2_mm_weights`, `s2_mmc`, `s2_mo_simo_prior` are from run `a7338a8df78276b1` (2026-12-21). `log10earn_height` is from run `b08b93e31dce6c7c` (2026-12-21). `arma11`, `logearn_height`, `sesame_one_pred_a` are from run `9e3a59b1378b7bfb` (2026-12-21). The rerun was flagged again for `arma11`, `logearn_height`, `sesame_one_pred_a`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`588f6964e727af12d82445b38b80bb2d53f80a07`<!--/gen-->; tracked differences and executable hashes in manifests |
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
renumbered the opcodes after it. `i319_pois_re` got 3.4% slower with an
identical program. The controls cover different kinds and sizes of model.
The last column is the spread of the paired gradient speedup in the
[published run](../output/corpus-performance/README.md): the median absolute
deviation of the paired speedup, as a fraction of the speedup:

| Model | Why it is a control | Spread |
| --- | --- | ---: |
| `i319_pois_re2` | brms Poisson model with random effects (replaces `i319_pois_re`, which hit 4.59% CmdStan spread in the `7ae88bc23` run) | 1.44% |
| `sw_ar` | brms autoregressive model; a short loop in which each step reads the previous residuals | 1.22% |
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
`sw_ar` replaces it with a model of the same kind. The additional rows cover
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
