# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.53x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.34x<!--/gen-->).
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
| `ch12_m12_4` | 4.05e+03x | 18.6k | 0.0266 | 43.8 | 1.65e+03x |
| `aalto_poisson_hurdle` | 410x | 6.92k | 0.0149 | 2.31 | 155x |
| `ch12_m12_3` | 159x | 10.8k | 0.0113 | 1.6 | 142x |
| `ch12_m12_3_alt` | 150x | 11k | 0.011 | 1.58 | 144x |
| `M0_model` | 102x | 7.46k | 0.0126 | 1.71 | 135x |
| `examplemodels_dlm_nile` | 76.7x | 10.1k | 0.0308 | 9.93 | 323x |
| `nes_logit_model` | 58.5x | 17.8k | 0.00934 | 2.06 | 221x |
| `Mt_model` | 43.5x | 11k | 0.0166 | 2.68 | 161x |
| `radon_pooled` | 34.8x | 9.33k | 0.112 | 4.77 | 42.7x |
| `aalto_poisson_simple` | 30.4x | 5.02k | 0.00835 | 1.56 | 186x |
| `arK` | 28.4x | 59.1k | 0.0364 | 2.53 | 69.4x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.3x | 19k | 3.22 | 91.8 | 28.5x |
| `s2_com_poisson` | 23.4x | 42.5k | 0.0673 | 3.65 | 54.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.6x | 77.7k | 2.18 | 48.8 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.4x | 100k | 2.84 | 62.1 | 21.8x |
| `ch12_m12_7` | 19.2x | 48.6k | 6.79 | 131 | 19.3x |
| `radon_county_intercept` | 18.8x | 62.8k | 1.52 | 29.8 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.6x | 50.6k | 1.27 | 24.7 | 19.5x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.4x | 81.2k | 2.04 | 39.4 | 19.3x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.2x | 28.5k | 13.4 | 253 | 18.8x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.1x | 52.9k | 1.32 | 25.6 | 19.3x |
| `ch12_m12_5` | 17.9x | 37.4k | 5.61 | 102 | 18.3x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.5x | 102k | 2.61 | 47.4 | 18.2x |
| `gpcm_latent_reg_irt` | 15x | 69k | 6.71 | 103 | 15.4x |
| `grsm_latent_reg_irt` | 14.2x | 63.1k | 3.58 | 54.9 | 15.3x |
| `ch16_m16_1` | 14.2x | 301k | 0.597 | 10.3 | 17.2x |
| `sw_asymlaplace` | 14.2x | 23.4k | 0.0163 | 2.44 | 150x |
| `ch12_m12_6` | 14.1x | 111k | 22.4 | 311 | 13.9x |
| `logearn_interaction` | 14.1x | 322k | 0.621 | 10.4 | 16.7x |
| `logearn_interaction_z` | 14x | 22k | 0.051 | 2.5 | 49x |
| `ctsem_ctsm_400` | 14x | 1.89M | 2.67e+03 | 3.71e+04 | 13.9x |
| `s2_zi_asymlaplace` | 13.5x | 28.3k | 0.0218 | 2.54 | 117x |
| `s2_custom_vreal` | 13.2x | 10.2k | 0.0116 | 2.34 | 202x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.2x | 68.5k | 1.55 | 21.9 | 14.2x |
| `ch14_m14_5` | 13.1x | 12k | 0.019 | 1.88 | 98.7x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.8x | 47.3k | 1.07 | 15.4 | 14.4x |
| `logearn_height_male` | 12.7x | 189k | 0.298 | 5.3 | 17.8x |
| `logearn_logheight_male` | 12.4x | 715k | 1.09 | 15.2 | 14x |
| `rbioacc_odetk` | 12.4x | 20.4k | 0.429 | 10.5 | 24.4x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.84 | 60.9 | 12.6x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.29 | 29.8 | 13x |
| `hbayesdm_dd_hyperbolic` | 12x | 54.2k | 1.03 | 14.9 | 14.4x |
| `ctsem_ctsm` | 11.9x | 1.08M | 186 | 2.31e+03 | 12.5x |
| `ch09_m5_8s` | 11.3x | 1.37M | 0.273 | 4.77 | 17.5x |
| `kidscore_interaction_z` | 10.9x | 24k | 0.0303 | 2.09 | 68.9x |
| `kidscore_interaction_c2` | 10.9x | 17.7k | 0.0237 | 1.95 | 82.3x |
| `ch09_m5_8s2` | 10.8x | 1.11M | 0.235 | 4.22 | 18x |
| `cm_betadiscrete` | 10.6x | 9.91k | 2.18 | 26.6 | 12.2x |
| `walker_rw1_model` | 10.3x | 16.9k | 0.155 | 6.01 | 38.7x |
| `kidscore_interaction_c` | 10.3x | 15.2k | 0.0223 | 1.94 | 86.9x |
| `kidscore_interaction` | 10.2x | 178k | 0.172 | 3.43 | 20x |
| `kidscore_mom_work` | 9.96x | 40.5k | 0.0456 | 2.07 | 45.3x |
| `s2_logistic_normal` | 9.87x | 13.6k | 0.0422 | 5.57 | 132x |
| `nes` | 9.85x | 90.8k | 0.685 | 8.59 | 12.5x |
| `sw_hurdle_lognormal` | 9.77x | 12.5k | 0.0164 | 2.42 | 148x |
| `logearn_height` | 9.67x | 138k | 0.165 | 3.12 | 18.9x |
| `ch14_m14_4` | 9.63x | 9.05k | 0.0144 | 1.76 | 122x |
| `ch14_m14_4x` | 9.62x | 9.05k | 0.0145 | 1.76 | 122x |
| `log10earn_height` | 9.43x | 143k | 0.171 | 3.12 | 18.3x |
| `earn_height` | 9.33x | 150k | 0.179 | 3.3 | 18.4x |
| `ch14_m14_6` | 8.98x | 21.6k | 0.278 | 8.49 | 30.6x |
| `rats_model` | 8.93x | 54.5k | 0.0434 | 2.14 | 49.2x |
| `ch14_m14_6x` | 8.92x | 21.6k | 0.278 | 8.48 | 30.5x |
| `dogs` | 8.88x | 20.7k | 0.179 | 4.05 | 22.7x |
| `multi_occupancy` | 8.85x | 98.9k | 0.721 | 11.1 | 15.4x |
| `rstanarm_glm_gaussian` | 8.77x | 14.9k | 0.0546 | 23.6 | 433x |
| `kidscore_momhsiq` | 8.71x | 90.5k | 0.0758 | 2.32 | 30.6x |
| `cm_ddm` | 8.58x | 44.5k | 314 | 2.7e+03 | 8.6x |
| `sw_binomial` | 8.45x | 7.52k | 0.0116 | 2.42 | 208x |
| `sw_se` | 8.27x | 7.2k | 0.0113 | 2.33 | 207x |
| `logmesquite_logvash` | 8.06x | 93.7k | 0.0323 | 2.3 | 71.2x |
| `logmesquite_logvas` | 7.97x | 92.3k | 0.0349 | 2.36 | 67.7x |
| `logmesquite` | 7.91x | 56.4k | 0.0246 | 2.02 | 82.3x |
| `examplemodels_arch1` | 7.87x | 13.8k | 0.0173 | 1.34 | 77.1x |
| `mesquite` | 7.85x | 160k | 0.0488 | 2.17 | 44.5x |
| `s2_mo_simo_prior` | 7.78x | 21.3k | 0.019 | 2.88 | 151x |
| `sw_mono` | 7.72x | 20.4k | 0.019 | 2.85 | 150x |
| `hdbayes_pwe_npp` | 7.58x | 28.1k | 0.0472 | 3.78 | 80.1x |
| `sesame_one_pred_a` | 7.47x | 15.5k | 0.0124 | 1.61 | 131x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.41x | 8.49k | 0.0113 | 2.54 | 226x |
| `ch13_m13_7nc` | 7.37x | 7.88k | 0.00752 | 1.21 | 161x |
| `sw_weights` | 7.36x | 9.98k | 0.0136 | 2.33 | 171x |
| `examplemodels_ms` | 7.07x | 27.4k | 10.8 | 78.2 | 7.27x |
| `s2_car_icar` | 7.07x | 1.7M | 0.415 | 6.12 | 14.8x |
| `sw_nonlinear` | 7.05x | 10.9k | 0.0146 | 2.74 | 188x |
| `s2_gp_approx` | 7.04x | 34k | 0.0231 | 4.15 | 180x |
| `sw_spline_s` | 7.01x | 37.6k | 0.021 | 3.36 | 160x |
| `ch09_mp` | 6.94x | 38.9k | 0.00769 | 1.16 | 151x |
| `s2_car_esicar` | 6.93x | 28.9k | 0.02 | 3.4 | 170x |
| `ch15_m15_8` | 6.88x | 10.7k | 0.0248 | 1.84 | 74.5x |
| `logmesquite_logva` | 6.82x | 58.7k | 0.019 | 2.02 | 106x |
| `mlumr_survival_relaxed` | 6.8x | 96.9k | 1.97 | 18.7 | 9.51x |
| `s2_nl_noloop` | 6.74x | 52.6k | 0.0262 | 2.87 | 110x |
| `sw_spline_t2` | 6.71x | 38.1k | 0.0303 | 3.89 | 128x |
| `s2_s_by` | 6.67x | 70.7k | 0.0688 | 5.08 | 73.9x |
| `ch15_m15_9` | 6.63x | 11.3k | 0.027 | 2.01 | 74.4x |
| `sw_hurdle_gamma` | 6.63x | 13.3k | 0.0198 | 2.42 | 122x |
| `s2_wiener` | 6.62x | 14.7k | 0.0669 | 2.85 | 42.6x |
| `kidscore_momiq` | 6.44x | 60.1k | 0.0442 | 1.86 | 42.2x |
| `i319_pois_re` | 6.43x | 192k | 0.221 | 4.99 | 22.6x |
| `sw_lognormal` | 6.3x | 8.28k | 0.0116 | 2.55 | 220x |
| `s2_s_cc` | 6.29x | 30.5k | 0.0176 | 3.19 | 181x |
| `s2_mm_weights` | 6.24x | 27.8k | 0.0203 | 3.57 | 176x |
| `sw_re_pois` | 6.24x | 30k | 0.0185 | 3.4 | 184x |
| `kidscore_momhs` | 6.24x | 24.8k | 0.0226 | 1.73 | 76.5x |
| `s2_mm` | 6.22x | 26.6k | 0.0198 | 3.57 | 180x |
| `sw_zi_binomial` | 6.16x | 10.2k | 0.0187 | 2.24 | 120x |
| `walker_rw1_model_naive` | 6.11x | 453k | 1.26 | 11.1 | 8.82x |
| `s2_t2_by` | 6.1x | 36.4k | 0.0475 | 4.89 | 103x |
| `beeguts_guts_sd` | 6x | 18.9k | 3.16 | 23.4 | 7.43x |
| `i319_pois_fixed` | 5.98x | 24k | 0.0202 | 2.16 | 107x |
| `sw_me` | 5.96x | 57.9k | 0.0319 | 3.07 | 96x |
| `sw_acat` | 5.96x | 12.2k | 0.306 | 4.48 | 14.6x |
| `multinma_ndmm_mspline` | 5.94x | 35.4k | 0.209 | 27.7 | 133x |
| `s2_car` | 5.9x | 30.6k | 0.0233 | 3.28 | 140x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.86x | 23.8k | 0.0734 | 2.6 | 35.5x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.83x | 17.3k | 0.00969 | 2.27 | 234x |
| `s2_cumulative_cauchit` | 5.69x | 20.7k | 0.024 | 2.56 | 107x |
| `s2_me2_nomecor` | 5.64x | 50.4k | 0.0407 | 3.41 | 83.7x |
| `seeds_centered_model` | 5.58x | 41.5k | 0.0253 | 2.75 | 109x |
| `dogs_hierarchical` | 5.55x | 9.37k | 0.0835 | 2.03 | 24.3x |
| `i319_pois_re2` | 5.54x | 173k | 0.356 | 5.95 | 16.7x |
| `election88_full` | 5.49x | 429k | 74.9 | 412 | 5.49x |
| `GLM_Binomial_model` | 5.48x | 13.3k | 0.0133 | 2.3 | 173x |
| `sw_mv_rescor` | 5.48x | 13.3k | 0.0327 | 5.25 | 160x |
| `aalto_lin_std` | 5.48x | 11k | 0.0104 | 2.28 | 220x |
| `s2_invgaussian` | 5.4x | 16.3k | 0.0155 | 2.55 | 164x |
| `sw_re_gauss` | 5.4x | 29.1k | 0.018 | 3.46 | 192x |
| `ch15_m15_1` | 5.39x | 30.7k | 0.0187 | 2.21 | 118x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.38x | 1.03M | 3.97 | 25 | 6.28x |
| `bmgarch_bekk_arma` | 5.37x | 414k | 35 | 203 | 5.8x |
| `s2_gr_by` | 5.32x | 33.2k | 0.0212 | 3.85 | 181x |
| `aalto_lin` | 5.22x | 18.2k | 0.01 | 2.04 | 203x |
| `oncobayes2_blrm_exnex_sa` | 5.2x | 25.3k | 0.058 | 12.5 | 216x |
| `sw_mixture` | 5.19x | 303k | 0.404 | 5.7 | 14.1x |
| `s2_dist_sigma_re` | 5.05x | 29.4k | 0.0258 | 3.83 | 148x |
| `s2_gp_by_approx` | 5.04x | 37.2k | 0.0381 | 5.01 | 131x |
| `s2_index_mi` | 5.03x | 18.6k | 0.0182 | 3.09 | 169x |
| `sw_re_slope` | 5x | 53.4k | 0.0391 | 5.88 | 150x |
| `s2_hurdle_cumulative` | 4.99x | 11.2k | 0.0283 | 3.06 | 108x |
| `s2_cox_cens` | 4.98x | 22.1k | 0.0257 | 4.03 | 157x |
| `i319_gauss_re` | 4.96x | 41.3k | 0.0501 | 3.94 | 78.7x |
| `ch15_m15_6` | 4.96x | 15.6k | 0.0123 | 1.92 | 157x |
| `ch15_m15_5` | 4.95x | 21.5k | 0.016 | 2.23 | 139x |
| `low_dim_gauss_mix` | 4.94x | 14k | 0.306 | 3.49 | 11.4x |
| `ch13_m13_7` | 4.9x | 19.9k | 0.00788 | 1.18 | 149x |
| `s2_mmc` | 4.9x | 35.4k | 0.0409 | 6.06 | 148x |
| `sw_acat_cs` | 4.86x | 18.3k | 0.666 | 7.02 | 10.5x |
| `s2_gr_student` | 4.82x | 52.2k | 0.0334 | 4.14 | 124x |
| `sw_dist_sigma` | 4.81x | 10.7k | 0.0145 | 2.68 | 185x |
| `ch15_m15_2` | 4.79x | 32.4k | 0.0257 | 2.48 | 96.7x |
| `ldaK2` | 4.78x | 19.8k | 0.465 | 4.74 | 10.2x |
| `seeds_model` | 4.75x | 38.4k | 0.0237 | 2.49 | 105x |
| `s2_mv_shared_re` | 4.69x | 36.8k | 0.0402 | 6.17 | 153x |
| `seeds_stanified_model` | 4.68x | 42.2k | 0.0242 | 2.41 | 99.5x |
| `extra_hurdle_poisson` | 4.66x | 8.4k | 0.00972 | 1.47 | 151x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.66x | 44.4k | 0.993 | 6.47 | 6.51x |
| `hbayesdm_gng_m4` | 4.66x | 67.7k | 5.72 | 33.2 | 5.8x |
| `dogs_log` | 4.65x | 12.1k | 0.138 | 2.73 | 19.8x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 4.61x | 192k | 11.7 | 74.2 | 6.36x |
| `sw_zi_poisson` | 4.58x | 11.5k | 0.0173 | 2.2 | 127x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 4.55x | 163k | 9.87 | 65.6 | 6.65x |
| `ch11_m_pois` | 4.55x | 6.85k | 0.00786 | 1.4 | 178x |
| `kilpisjarvi` | 4.54x | 1.12M | 0.184 | 2.34 | 12.7x |
| `GLMM1_model` | 4.5x | 32.8k | 0.254 | 3.32 | 13.1x |
| `s2_cox` | 4.47x | 30.6k | 0.0273 | 3.08 | 113x |
| `normal_mixture` | 4.4x | 7.96k | 0.165 | 2.02 | 12.3x |
| `sw_hurdle_pois` | 4.38x | 10.4k | 0.0216 | 2.21 | 103x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.34x | 34.3k | 0.189 | 13 | 69.2x |
| `s2_mi_trunc_lb` | 4.32x | 37.9k | 0.0672 | 3.51 | 52.2x |
| `s2_gev` | 4.3x | 12.2k | 0.0268 | 2.68 | 99.8x |
| `logmesquite_logvolume` | 4.28x | 12.4k | 0.0104 | 1.8 | 173x |
| `s2_categorical_re` | 4.27x | 34.6k | 0.0738 | 4.63 | 62.7x |
| `s2_sar` | 4.22x | 10.9k | 0.0333 | 3 | 90.1x |
| `s2_mixture_theta` | 4.16x | 80.4k | 0.181 | 4.07 | 22.5x |
| `nn_rbm1bJ100` † | 4.13x | 5k | 574 | 2.36e+03 | 4.11x |
| `s2_nlf` | 4.11x | 9.42k | 0.0159 | 2.82 | 178x |
| `sw_re_bern` | 4.1x | 27.4k | 0.0202 | 3.54 | 175x |
| `aalto_grp_prior_mean` | 4.06x | 19.3k | 0.0111 | 2.14 | 194x |
| `s2_sar_error` | 4x | 11.4k | 0.0362 | 3.06 | 84.5x |
| `radon_county` | 3.96x | 48.8k | 1.05 | 6.01 | 5.71x |
| `ldaK5` | 3.95x | 1.76M | 2.7e+03 | 1.08e+04 | 3.98x |
| `s2_rate` | 3.95x | 7.8k | 0.0128 | 2.46 | 192x |
| `aalto_grp_aov` | 3.94x | 12.5k | 0.00889 | 2.03 | 228x |
| `s2_cumulative_probit` | 3.88x | 13.7k | 0.0276 | 2.63 | 95.3x |
| `s2_me2` | 3.87x | 71.6k | 0.0914 | 5.98 | 65.4x |
| `stanguide_copula` | 3.85x | 13.5k | 0.0976 | 4.18 | 42.8x |
| `eight_schools_centered` | 3.85x | 32.4k | 0.012 | 1.92 | 161x |
| `cm_exgaussian` | 3.83x | 14k | 0.151 | 3.25 | 21.6x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.75x | 33.7k | 0.229 | 4.9 | 21.4x |
| `blr` | 3.74x | 32.4k | 0.0167 | 2.14 | 128x |
| `ctsem_ctsm_post4_100` | 3.71x | 616k | 7.3e+03 | 2.71e+04 | 3.71x |
| `i320_gp_matern32` | 3.63x | 133k | 1.07 | 10.3 | 9.67x |
| `sir` | 3.62x | 127k | 9 | 35.4 | 3.94x |
| `s2_zoi_beta` | 3.62x | 12.1k | 0.0347 | 2.57 | 74x |
| `ch11_m11_9` | 3.62x | 5.08k | 0.00861 | 1.49 | 173x |
| `Survey_model` | 3.62x | 11.1k | 0.213 | 2.63 | 12.3x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.6x | 1.45M | 2.47 | 11.4 | 4.63x |
| `Mth_model` | 3.59x | 33.9k | 0.937 | 6.76 | 7.22x |
| `lsat_model` | 3.58x | 40.8k | 1.1 | 6.48 | 5.87x |
| `bym2_offset_only` | 3.56x | 202k | 6.19 | 25.2 | 4.08x |
| `dogs_nonhierarchical` | 3.53x | 56.4k | 0.704 | 8.81 | 12.5x |
| `Mh_model` | 3.52x | 53.8k | 0.587 | 4.33 | 7.38x |
| `examplemodels_kidney` | 3.5x | 183k | 0.505 | 4.62 | 9.16x |
| `ch16_m16_4` | 3.49x | 35.3k | 0.0645 | 2.03 | 31.5x |
| `s2_zi_beta` | 3.45x | 10.2k | 0.0316 | 2.53 | 79.9x |
| `sw_cens` | 3.44x | 10.8k | 0.0212 | 3.17 | 150x |
| `soil_incubation` | 3.43x | 203k | 2.72 | 11.6 | 4.26x |
| `ch09_m9_3` | 3.42x | 10.8k | 0.00881 | 1.41 | 160x |
| `aalto_grp_prior_mean_var` | 3.37x | 59.3k | 0.023 | 3.03 | 132x |
| `sw_re_negbin` | 3.35x | 30.3k | 0.0358 | 3.68 | 103x |
| `ch14_m14_1` | 3.34x | 37.6k | 0.0896 | 6.71 | 74.8x |
| `Mtbh_model` | 3.31x | 34.3k | 0.48 | 5.77 | 12x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.31x | 63.3k | 1.94 | 13.8 | 7.1x |
| `accel_gp` | 3.31x | 1.5M | 4.24 | 18.7 | 4.41x |
| `ch09_m9_2` | 3.29x | 46.7k | 0.00939 | 1.41 | 150x |
| `i319_negbin_re` | 3.29x | 66.7k | 0.276 | 4.8 | 17.4x |
| `hmm_drive_1` | 3.28x | 39.6k | 1.86 | 9.98 | 5.37x |
| `stanguide_cjs_history` | 3.27x | 60.8k | 0.0162 | 1.86 | 115x |
| `pilots` | 3.26x | 551k | 0.168 | 2.68 | 16x |
| `i320_mi_nhanes` | 3.22x | 312k | 0.193 | 4.15 | 21.5x |
| `bayesdfa_dfa_gp` | 3.21x | 86.1k | 0.298 | 32.5 | 109x |
| `sw_gamma` | 3.21x | 9.45k | 0.0151 | 2.6 | 172x |
| `ch09_m9_1` | 3.2x | 11.3k | 0.0173 | 2.04 | 118x |
| `ch14_m14_7` | 3.2x | 143k | 1.51 | 13.4 | 8.83x |
| `aalto_binomb` | 3.18x | 5.61k | 0.00771 | 1.28 | 166x |
| `bayesdfa_dfa` | 3.17x | 171k | 0.215 | 32.2 | 150x |
| `lotka_volterra` | 3.14x | 75.1k | 1.47 | 7.72 | 5.26x |
| `s2_multinomial` | 3.12x | 12.9k | 0.0552 | 3.02 | 54.8x |
| `hierarchical_gp` | 3.12x | 352k | 4.98 | 24.3 | 4.88x |
| `prophet` | 3.1x | 1.66M | 40.1 | 127 | 3.18x |
| `i320_pois_trunc_ub` | 3.09x | 21.9k | 0.193 | 2.88 | 14.9x |
| `sw_poisson` | 3.09x | 9.85k | 0.0113 | 1.91 | 168x |
| `wells_dist` | 3.09x | 26.5k | 0.367 | 2.81 | 7.65x |
| `s2_shifted_lognormal` | 3.08x | 15.1k | 0.0182 | 2.79 | 153x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3.07x | 27.9k | 0.144 | 3.84 | 26.7x |
| `cm_bisa` | 3.06x | 27.9k | 0.434 | 4.42 | 10.2x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.05x | 33.5k | 0.768 | 14.6 | 19x |
| `ch09_m9_1_chains4` | 3.04x | 11.3k | 0.0174 | 2.04 | 117x |
| `sw_student` | 3.01x | 12.7k | 0.0167 | 2.71 | 162x |
| `accel_splines` | 2.99x | 1.86M | 5.97 | 21.4 | 3.58x |
| `hier_2pl` | 2.99x | 59.4k | 8.65 | 32 | 3.7x |
| `covid19imperial_v2` | 2.97x | 473k | 57.9 | 176 | 3.05x |
| `covid19imperial_v3` | 2.97x | 473k | 57.2 | 176 | 3.08x |
| `sw_cumulative` | 2.95x | 9.89k | 0.0833 | 2.82 | 33.8x |
| `ch13_m13_4nc` | 2.95x | 75.5k | 0.611 | 4.07 | 6.66x |
| `s2_cens_interval` | 2.95x | 8.94k | 0.0223 | 2.61 | 117x |
| `ch14_m14_10` | 2.93x | 11.2k | 1.77 | 8.39 | 4.74x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.92x | 887k | 2.37 | 9.9 | 4.17x |
| `cm_logstudent` | 2.92x | 2.02M | 18.1 | 56.2 | 3.11x |
| `surgical_model` | 2.89x | 22.2k | 0.0144 | 2.23 | 155x |
| `cm_exwald` | 2.89x | 68k | 3.15 | 12.5 | 3.96x |
| `hmm_gaussian` | 2.86x | 63.9k | 6.32 | 22 | 3.49x |
| `sw_arma` | 2.86x | 42.2k | 0.07 | 3.36 | 48x |
| `GLMM_Poisson_model` | 2.86x | 75.6k | 0.0556 | 3.02 | 54.4x |
| `arma11` | 2.83x | 11.2k | 0.0309 | 1.96 | 63.6x |
| `irt_2pl` | 2.82x | 61.4k | 0.8 | 5.14 | 6.42x |
| `ch14_m14_3` | 2.81x | 65.2k | 0.51 | 6.66 | 13.1x |
| `ch14_m14_9` | 2.81x | 12.5k | 1.96 | 8.65 | 4.41x |
| `s2_mi_lognormal` | 2.79x | 14.8k | 0.0227 | 3.47 | 153x |
| `cm_geg` | 2.79x | 54k | 1.28 | 6.47 | 5.07x |
| `cm_lba2` | 2.79x | 140k | 7.46 | 24.2 | 3.25x |
| `s2_unstr` | 2.78x | 46.4k | 0.123 | 6.77 | 54.9x |
| `rmsb_ormcon_probit` | 2.77x | 31.9k | 2.13 | 15.4 | 7.23x |
| `s2_hurdle_negbin` | 2.77x | 15.2k | 0.051 | 2.39 | 46.9x |
| `nn_rbm1bJ10` | 2.77x | 2.03M | 146 | 411 | 2.81x |
| `rmsb_ormcon_logistic` | 2.76x | 30.8k | 1.63 | 14 | 8.59x |
| `rstanarm_glmer_bernoulli` | 2.74x | 57.3k | 0.403 | 15.4 | 38.3x |
| `stanguide_changepoint` | 2.74x | 7.05k | 0.678 | 3.94 | 5.8x |
| `diamonds` | 2.71x | 1.51M | 18.5 | 52.6 | 2.84x |
| `hmm_drive_0` | 2.71x | 24.5k | 1.3 | 7.49 | 5.77x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.71x | 51k | 0.0346 | 2.82 | 81.4x |
| `i320_pois_trunc_both` | 2.71x | 21.9k | 0.275 | 3.28 | 11.9x |
| `ch15_m15_7` | 2.69x | 28k | 0.144 | 7.08 | 49.1x |
| `bmgarch_ccc` | 2.68x | 62.2k | 3.69 | 23.8 | 6.44x |
| `ch14_m14_11` | 2.68x | 12.7k | 3.15 | 11.6 | 3.7x |
| `ch11_m11_10` | 2.66x | 10.7k | 0.0115 | 2.24 | 195x |
| `sw_ar` | 2.65x | 10.4k | 0.0218 | 3.12 | 143x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.65x | 47.5k | 4.86 | 16.4 | 3.38x |
| `hmm_example` | 2.64x | 25.1k | 0.278 | 3.86 | 13.9x |
| `iohmm_reg` | 2.63x | 462k | 60.8 | 166 | 2.73x |
| `logistic_regression_rhs` | 2.59x | 137k | 5.54 | 18.1 | 3.26x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.58x | 27.3k | 0.0521 | 2.36 | 45.2x |
| `GLM_Poisson_model` | 2.57x | 29.5k | 0.0213 | 2.31 | 108x |
| `examplemodels_stagnant2` | 2.57x | 56.7k | 0.0284 | 2.05 | 72.2x |
| `sw_ma` | 2.57x | 11.1k | 0.0238 | 3.14 | 132x |
| `aalto_lin_std_t` | 2.57x | 13k | 0.0122 | 2.52 | 207x |
| `s2_frechet` | 2.57x | 33.2k | 0.0496 | 2.9 | 58.5x |
| `s2_gp_by_gr` | 2.53x | 59.6k | 0.254 | 8.65 | 34x |
| `cm_loggamma` | 2.53x | 226k | 5.02 | 16 | 3.19x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.52x | 99.2k | 0.884 | 4.65 | 5.27x |
| `2pl_latent_reg_irt` | 2.5x | 51.2k | 2.93 | 12.6 | 4.29x |
| `losscurve_sislob` | 2.5x | 21.3k | 0.0348 | 3.18 | 91.3x |
| `hdbayes_lm_npp` | 2.49x | 88.7k | 0.0957 | 6.48 | 67.7x |
| `cm_logweibull` | 2.47x | 90.4k | 1.32 | 6.35 | 4.81x |
| `i319_negbin_fixed` | 2.46x | 19.4k | 0.083 | 2.59 | 31.2x |
| `ch14_m14_8nc` | 2.46x | 263k | 0.404 | 5.98 | 14.8x |
| `ch15_m15_3` | 2.45x | 7.74k | 0.102 | 1.76 | 17.2x |
| `sw_mi` | 2.44x | 15.1k | 0.0175 | 2.72 | 156x |
| `sw_cumulative_cs` | 2.42x | 22.3k | 0.575 | 4.98 | 8.66x |
| `sw_cratio_cs` | 2.42x | 13.7k | 0.591 | 5.01 | 8.48x |
| `cm_gamma` | 2.4x | 2.01M | 28.5 | 71.8 | 2.52x |
| `sw_weibull` | 2.38x | 10.3k | 0.0244 | 2.75 | 113x |
| `sw_negbinomial` | 2.38x | 1.49M | 0.929 | 4.41 | 4.75x |
| `Mb_model` | 2.38x | 11k | 0.26 | 2.82 | 10.9x |
| `i320_sratio_cs` | 2.38x | 20.4k | 0.891 | 5.96 | 6.69x |
| `normal_mixture_k` | 2.37x | 243k | 40.7 | 98.7 | 2.43x |
| `hbayesdm_prl_rp` | 2.37x | 49.6k | 4.34 | 14 | 3.21x |
| `sw_zi_negbin` | 2.37x | 20.5k | 0.0499 | 2.37 | 47.5x |
| `ch09_m9_5` | 2.35x | 398k | 0.0608 | 1.57 | 25.8x |
| `ch15_m15_4` | 2.35x | 8.81k | 0.096 | 1.74 | 18.1x |
| `bones_model` | 2.31x | 14.7k | 0.358 | 3.28 | 9.16x |
| `gp_pois_regr` | 2.3x | 396k | 0.506 | 6.2 | 12.2x |
| `ch11_m11_5` | 2.29x | 29.3k | 0.198 | 2.48 | 12.5x |
| `ch11_m11_8` | 2.28x | 50.9k | 0.021 | 1.89 | 90x |
| `aalto_gpareto` | 2.28x | 9.37k | 0.0103 | 1.81 | 175x |
| `ch09_m9_4` | 2.26x | 1.55M | 0.213 | 1.91 | 8.97x |
| `examplemodels_mr_ss` | 2.25x | 9.59k | 2.49 | 7.71 | 3.09x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.24x | 244k | 0.747 | 4.28 | 5.73x |
| `sw_sratio` | 2.23x | 10.4k | 0.35 | 3.19 | 9.13x |
| `ch14_m14_2` | 2.22x | 135k | 1.44 | 9.81 | 6.81x |
| `dugongs_model` | 2.22x | 33.4k | 0.0251 | 2.01 | 80.3x |
| `sw_cratio` | 2.2x | 10.4k | 0.345 | 3.16 | 9.15x |
| `i320_sratio_plain` | 2.19x | 15.4k | 0.517 | 3.7 | 7.16x |
| `Rate_5_model` | 2.19x | 5.33k | 0.00842 | 1.38 | 164x |
| `cm_invgamma` | 2.17x | 79k | 1.28 | 5.91 | 4.62x |
| `cm_lba1` | 2.17x | 145k | 6.12 | 16.8 | 2.74x |
| `s2_cosy` | 2.16x | 14.7k | 0.0511 | 5.53 | 108x |
| `Rate_3_model` | 2.16x | 5.2k | 0.0076 | 1.28 | 169x |
| `one_comp_mm_elim_abs` | 2.16x | 18.9k | 4.07 | 11 | 2.69x |
| `sw_mv_norescor` | 2.16x | 11.6k | 0.0149 | 2.3 | 154x |
| `s2_ar_cov` | 2.15x | 11.2k | 0.0442 | 6.2 | 140x |
| `ch13_m13_6` | 2.12x | 36.1k | 0.264 | 2.94 | 11.1x |
| `s2_custom_vint` | 2.12x | 10.5k | 0.0395 | 2.41 | 61.1x |
| `ch11_m11_6` | 2.11x | 16.7k | 0.0161 | 1.98 | 123x |
| `multinma_smoking_re` | 2.11x | 120k | 0.201 | 16.5 | 82x |
| `cm_invgaussian` | 2.11x | 68.7k | 327 | 694 | 2.12x |
| `s2_weights_trunc` | 2.1x | 25.1k | 0.099 | 2.65 | 26.7x |
| `ch13_m13_4b` | 2.1x | 34.4k | 0.252 | 2.79 | 11.1x |
| `cm_weibull` | 2.1x | 2.03M | 30 | 66.4 | 2.21x |
| `aalto_binom2` | 2.09x | 7.7k | 0.00933 | 1.39 | 148x |
| `cm_choco` | 2.09x | 15.1k | 0.569 | 4.78 | 8.4x |
| `rstanarm_glmer_nb_count` | 2.09x | 221k | 1.13 | 17.7 | 15.6x |
| `kronecker_gp` | 2.08x | 2M | 223 | 472 | 2.11x |
| `cm_lognormal` | 2.08x | 68k | 2.55 | 8.55 | 3.36x |
| `s2_dirichlet` | 2.07x | 12.6k | 0.092 | 3.38 | 36.7x |
| `ch13_m13_4` | 2.07x | 34.4k | 0.256 | 2.92 | 11.4x |
| `s2_discrete_weibull` | 2.06x | 31.8k | 0.0717 | 2.41 | 33.6x |
| `sw_trunc` | 2.05x | 27.2k | 0.103 | 2.59 | 25.3x |
| `s2_threading` | 2.05x | 11.8k | 0.0121 | 2.22 | 184x |
| `sw_skewnormal` | 2.05x | 15.5k | 0.0309 | 2.85 | 92.2x |
| `ch11_m11_7` | 2.04x | 7.03k | 0.0098 | 1.77 | 181x |
| `examplemodels_sur` | 2.03x | 30.2k | 0.337 | 4.82 | 14.3x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.02x | 87.8k | 2.15 | 17.4 | 8.08x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.02x | 30.9k | 0.345 | 4.25 | 12.3x |
| `ch11_m11_4` | 2x | 16.5k | 0.106 | 2.17 | 20.5x |
| `cm_lnr` | 1.99x | 41.9k | 4.43 | 12.5 | 2.83x |
| `s2_mv_subset` | 1.99x | 12.1k | 0.0156 | 2.3 | 148x |
| `ch13_m13_1` | 1.99x | 18.5k | 0.0201 | 1.92 | 95.8x |
| `ch13_m13_5` | 1.98x | 18.9k | 0.122 | 2.45 | 20x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.95x | 21.6k | 2.42 | 7.22 | 2.98x |
| `garch11` | 1.94x | 23.3k | 0.11 | 2.08 | 18.9x |
| `ch13_m13_2` | 1.94x | 22.9k | 0.0248 | 2.11 | 84.9x |
| `Rate_1_model` | 1.92x | 4.69k | 0.00808 | 1.25 | 155x |
| `sw_gaussian` | 1.92x | 10.9k | 0.0115 | 2.11 | 183x |
| `cm_lnr_bench` | 1.92x | 40.1k | 8.62 | 20.6 | 2.39x |
| `s2_cumulative_cloglog` | 1.92x | 20.3k | 0.0448 | 2.53 | 56.4x |
| `cm_rdm` | 1.92x | 67.7k | 8.67 | 20.1 | 2.32x |
| `aalto_binom` | 1.9x | 5.11k | 0.00785 | 1.25 | 160x |
| `Rate_2_model` | 1.88x | 7.31k | 0.00881 | 1.42 | 161x |
| `i320_gp_expquad` | 1.88x | 52.4k | 0.427 | 7.37 | 17.3x |
| `ch13_m13_3` | 1.86x | 27.8k | 0.0324 | 2.01 | 62.2x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.85x | 42.6k | 0.504 | 9.45 | 18.8x |
| `sw_bernoulli` | 1.85x | 8.63k | 0.0123 | 2.07 | 169x |
| `s2_beta_binomial` | 1.85x | 10.4k | 0.0419 | 2.6 | 62x |
| `ch11_m11_11` | 1.85x | 143k | 0.0611 | 2.67 | 43.7x |
| `cm_invweibull` | 1.84x | 87.1k | 1.74 | 6.29 | 3.61x |
| `gp_regr` | 1.82x | 8.82k | 0.0247 | 4.79 | 194x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0783 | 4.93 | 62.9x |
| `sw_beta` | 1.8x | 8.99k | 0.0258 | 2.74 | 106x |
| `sw_categorical` | 1.8x | 11k | 0.0178 | 3.17 | 177x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.8x | 11.2k | 0.137 | 2.37 | 17.2x |
| `wells_interaction_model` | 1.8x | 32.1k | 0.383 | 2.7 | 7.07x |
| `wells_dae_model` | 1.79x | 24.2k | 0.288 | 2.55 | 8.85x |
| `ch14_m14_8` | 1.79x | 204k | 0.394 | 4.38 | 11.1x |
| `sw_vonmises` | 1.78x | 730k | 0.635 | 3.63 | 5.72x |
| `ch12_m12_1` | 1.74x | 11.8k | 0.018 | 2.21 | 123x |
| `Rate_4_model` | 1.73x | 8.3k | 0.00879 | 1.39 | 159x |
| `stanguide_ode_adjoint` | 1.72x | 23.4k | 3.66 | 9.62 | 2.63x |
| `wells_dist100ars_model` | 1.72x | 19.1k | 0.22 | 2.4 | 10.9x |
| `cm_betagate` | 1.71x | 11.8k | 0.395 | 3.7 | 9.38x |
| `wells_dae_c_model` | 1.7x | 16.5k | 0.199 | 2.51 | 12.6x |
| `s2_fcor` | 1.68x | 9.87k | 0.0876 | 3.93 | 44.8x |
| `aalto_bern` | 1.67x | 5.11k | 0.00866 | 1.44 | 166x |
| `hbayesdm_igt_pvl_delta` | 1.67x | 112k | 3.47 | 9.78 | 2.82x |
| `examplemodels_ssm` | 1.64x | 186k | 0.102 | 2.32 | 22.8x |
| `ch12_m12_2` | 1.63x | 64.2k | 0.0558 | 3.14 | 56.3x |
| `wells_daae_c_model` | 1.61x | 17.6k | 0.244 | 2.58 | 10.6x |
| `sw_gp` | 1.59x | 47.3k | 0.738 | 7.16 | 9.7x |
| `wells_dae_inter_model` | 1.56x | 12.8k | 0.186 | 2.45 | 13.2x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.38x | 334k | 39.1 | 60.5 | 1.55x |
| `wells_dist100_model` | 1.38x | 11.5k | 0.158 | 2.19 | 13.9x |
| `sw_exgaussian` | 1.34x | 25.1k | 0.0455 | 2.8 | 61.6x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 1.32x | 71.2k | 22 | 34.1 | 1.55x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `e7cca4e5a447d8e6` (2026-12-20).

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
With loop vectorization on, the median model's gradient is 3.28x faster in Stanli than in CmdStan, against 3.59x for default CmdStan. The speedup changes by more than 10% on 137 of 357 models: it shrinks on 128 and grows on 9. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 34.8x | 8.24x |
| `sw_nonlinear` | 7.05x | 2.95x |
| `dogs` | 8.88x | 3.9x |
| `blr` | 3.74x | 1.76x |
| `ch14_m14_5` | 13.1x | 6.37x |
| `s2_nl_noloop` | 6.74x | 3.28x |
| `election88_full` | 5.49x | 2.69x |
| `logistic_regression_rhs` | 2.59x | 1.29x |
| `ch14_m14_4x` | 9.62x | 5.12x |
| `ch14_m14_4` | 9.63x | 5.13x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 11 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal`, `s2_dirichlet`, `s2_discrete_weibull`, `sesame_one_pred_a` are from run `899867c6740ca080` (2026-12-20). `kidscore_momiq` is from run `64aa179d215f1913` (2026-12-20). `arma11`, `ch09_m9_2`, `log10earn_height`, `logearn_height` are from run `9d8c5d6500cfcd9d` (2026-12-20). The rerun was flagged again for `arma11`, `ch09_m9_2`, `logearn_height`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`c13de909602f862893d3858e2c5057b0fa3b7caf`<!--/gen-->; tracked differences and executable hashes in manifests |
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

The corpus run times gradients only. To time generated quantities,
standalone function calls, and slowdowns when a model falls back to the
interpreter, use the phase benchmarks, which go through the public API:

```sh
# From the repository root, after building the runtime and MIR fixtures.
python3 tools/bench_model_phases.py /absolute/path/libstanli.dylib \
  tools/bench_execution_paths.json ode_nested_for
python3 tools/bench_function_paths.py /absolute/path/libstanli.dylib affine
```

The [execution-path manifest](../tools/bench_execution_paths.json) lists the
workloads: nested loops, runtime indexing, loop and branch callbacks, RNG
output and arguments, runtime integer expressions, solver controls in
generated quantities, bounded temporaries in generated quantities, and canary
models that must stay on the interpreter. `bench_function_paths.py` accepts `affine`,
`branch_exit`, `sized`, `nested_identity`, `nested_scalars` and
`nested_matrices`; the nested cases take an optional outer extent (default 4).

`bench_model_phases.py` reports source compilation, preparation, first and
warm gradients, first and warm output rows, and a seeded 100-warmup/100-draw
fit (`--skip-inference` omits the fit). Its times include Python and ctypes
overhead, so confirm native gradient times with `bench_grad --timed`. Peak
RSS is the `getrusage` memory of the whole process (bytes on macOS, KiB on
Linux).

Collect six alternating pairs of baseline and candidate, in fresh processes
with nothing else running. Keep the raw samples, hashes and build settings,
and check numerical parity separately. These focused runs do not replace the
corpus run or change its published tables.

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
