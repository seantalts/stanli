# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.45x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.29x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->35x<!--/gen--> faster**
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
| `ch12_m12_4` | 4.07e+03x | 18.6k | 0.0271 | 44.4 | 1.64e+03x |
| `aalto_poisson_hurdle` | 287x | 6.92k | 0.0143 | 2.31 | 162x |
| `ch12_m12_3` | 157x | 10.8k | 0.0117 | 1.6 | 136x |
| `ch12_m12_3_alt` | 153x | 11k | 0.012 | 1.58 | 132x |
| `M0_model` | 102x | 7.46k | 0.0127 | 1.7 | 134x |
| `examplemodels_dlm_nile` | 76.5x | 10.1k | 0.0302 | 9.93 | 329x |
| `nes_logit_model` | 58.3x | 17.8k | 0.0094 | 2.06 | 219x |
| `Mt_model` | 45.1x | 11k | 0.0162 | 2.68 | 165x |
| `radon_pooled` | 32.8x | 9.33k | 0.113 | 4.66 | 41.3x |
| `aalto_poisson_simple` | 30.3x | 5.02k | 0.0082 | 1.56 | 190x |
| `arK` | 28.6x | 59.1k | 0.037 | 2.53 | 68.5x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.2x | 19k | 3.27 | 95 | 29x |
| `s2_com_poisson` | 23.3x | 42.5k | 0.0682 | 3.65 | 53.5x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.8x | 77.7k | 2.19 | 49 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.6x | 100k | 2.81 | 62.9 | 22.4x |
| `ch12_m12_7` | 18.9x | 48.6k | 6.83 | 131 | 19.1x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.7x | 50.6k | 1.25 | 25.1 | 20.1x |
| `radon_county_intercept` | 18.7x | 62.8k | 1.52 | 29.7 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.4x | 81.2k | 2.08 | 40.1 | 19.3x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.3x | 52.9k | 1.33 | 25.8 | 19.4x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.1x | 28.5k | 13.7 | 256 | 18.7x |
| `ch12_m12_5` | 17.8x | 37.4k | 5.63 | 102 | 18.2x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.7x | 102k | 2.61 | 48.2 | 18.5x |
| `s2_zi_asymlaplace` | 16x | 28.3k | 0.0208 | 2.54 | 122x |
| `ctsem_ctsm_400` | 15.3x | 1.89M | 2.43e+03 | 3.75e+04 | 15.5x |
| `gpcm_latent_reg_irt` | 15.2x | 69k | 6.62 | 105 | 15.8x |
| `grsm_latent_reg_irt` | 14.3x | 63.1k | 3.6 | 55.4 | 15.4x |
| `logearn_interaction` | 14.3x | 322k | 0.612 | 10.4 | 17x |
| `sw_asymlaplace` | 14.3x | 23.4k | 0.0157 | 2.44 | 156x |
| `ch12_m12_6` | 14.1x | 111k | 22.5 | 313 | 13.9x |
| `logearn_interaction_z` | 14x | 22k | 0.0507 | 2.51 | 49.5x |
| `ch16_m16_1` | 13.9x | 301k | 0.602 | 10.2 | 16.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.1x | 68.5k | 1.56 | 22 | 14.2x |
| `ch14_m14_5` | 13.1x | 12k | 0.0191 | 1.88 | 98.7x |
| `s2_custom_vreal` | 13.1x | 10.2k | 0.0114 | 2.34 | 204x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13x | 47.3k | 1.06 | 15.4 | 14.6x |
| `ctsem_ctsm` | 12.7x | 1.08M | 173 | 2.28e+03 | 13.1x |
| `logearn_height_male` | 12.6x | 189k | 0.297 | 5.28 | 17.8x |
| `hbayesdm_dd_hyperbolic` | 12.2x | 54.2k | 1.02 | 14.9 | 14.6x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.85 | 61.4 | 12.7x |
| `logearn_logheight_male` | 12x | 715k | 1.11 | 14.9 | 13.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 11.9x | 59.7k | 2.33 | 29.9 | 12.8x |
| `rbioacc_odetk` | 11.4x | 20.4k | 0.466 | 10.5 | 22.5x |
| `ch09_m5_8s` | 11.4x | 1.37M | 0.273 | 4.77 | 17.5x |
| `kidscore_interaction_z` | 11x | 24k | 0.0298 | 2.09 | 70.2x |
| `cm_betadiscrete` | 10.8x | 9.91k | 2.15 | 26.2 | 12.2x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.234 | 4.2 | 17.9x |
| `kidscore_interaction` | 10.7x | 178k | 0.171 | 3.5 | 20.4x |
| `walker_rw1_model` | 10.4x | 16.9k | 0.156 | 6.02 | 38.6x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0251 | 1.95 | 77.5x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0225 | 1.94 | 86.1x |
| `kidscore_mom_work` | 10.3x | 40.5k | 0.045 | 2.07 | 46x |
| `ch14_m14_4` | 9.91x | 9.05k | 0.0143 | 1.76 | 123x |
| `sw_hurdle_lognormal` | 9.86x | 12.5k | 0.0168 | 2.42 | 144x |
| `ch14_m14_4x` | 9.82x | 9.05k | 0.0141 | 1.76 | 125x |
| `s2_logistic_normal` | 9.8x | 13.6k | 0.0417 | 5.57 | 134x |
| `nes` | 9.48x | 90.8k | 0.707 | 8.58 | 12.1x |
| `logearn_height` | 9.39x | 138k | 0.167 | 3.1 | 18.5x |
| `earn_height` | 9.32x | 150k | 0.179 | 3.32 | 18.6x |
| `log10earn_height` | 9.21x | 143k | 0.171 | 3.1 | 18.2x |
| `multi_occupancy` | 9.06x | 98.9k | 0.709 | 11.1 | 15.7x |
| `dogs` | 8.97x | 20.7k | 0.177 | 4.04 | 22.8x |
| `ch14_m14_6` | 8.91x | 21.6k | 0.283 | 8.52 | 30.1x |
| `ch14_m14_6x` | 8.89x | 21.6k | 0.278 | 8.48 | 30.5x |
| `rats_model` | 8.78x | 54.5k | 0.043 | 2.14 | 49.7x |
| `rstanarm_glm_gaussian` | 8.72x | 14.9k | 0.056 | 23.6 | 422x |
| `kidscore_momhsiq` | 8.66x | 90.5k | 0.0747 | 2.32 | 31x |
| `sw_se` | 8.57x | 7.2k | 0.011 | 2.33 | 212x |
| `cm_ddm` | 8.43x | 44.5k | 322 | 2.73e+03 | 8.47x |
| `sw_binomial` | 8.31x | 7.52k | 0.0127 | 2.42 | 190x |
| `logmesquite_logvash` | 8.06x | 93.7k | 0.0285 | 2.29 | 80.5x |
| `examplemodels_arch1` | 7.94x | 13.8k | 0.0168 | 1.34 | 79.6x |
| `mesquite` | 7.92x | 160k | 0.0485 | 2.17 | 44.7x |
| `logmesquite_logvas` | 7.87x | 92.3k | 0.033 | 2.35 | 71.3x |
| `s2_mo_simo_prior` | 7.79x | 21.3k | 0.0189 | 2.88 | 152x |
| `logmesquite` | 7.71x | 56.4k | 0.0244 | 2.02 | 82.5x |
| `sw_mono` | 7.6x | 20.4k | 0.0178 | 2.85 | 160x |
| `sw_weights` | 7.48x | 9.98k | 0.0138 | 2.33 | 169x |
| `hdbayes_pwe_npp` | 7.47x | 28.1k | 0.0479 | 3.78 | 78.9x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.43x | 8.49k | 0.0104 | 2.54 | 243x |
| `ch13_m13_7nc` | 7.32x | 7.88k | 0.00763 | 1.21 | 159x |
| `sesame_one_pred_a` | 7.26x | 15.5k | 0.0125 | 1.61 | 129x |
| `s2_car_icar` | 7.23x | 1.7M | 0.411 | 6.13 | 14.9x |
| `sw_nonlinear` | 7.18x | 10.9k | 0.0142 | 2.74 | 193x |
| `examplemodels_ms` | 7.16x | 27.4k | 10.8 | 78.9 | 7.28x |
| `s2_car_esicar` | 6.99x | 28.9k | 0.0203 | 3.4 | 167x |
| `s2_gp_approx` | 6.98x | 34k | 0.0221 | 4.15 | 188x |
| `logmesquite_logva` | 6.96x | 58.7k | 0.0179 | 2.02 | 113x |
| `sw_spline_s` | 6.87x | 37.6k | 0.0204 | 3.36 | 165x |
| `s2_nl_noloop` | 6.85x | 52.6k | 0.0254 | 2.87 | 113x |
| `kidscore_momiq` | 6.78x | 60.1k | 0.0432 | 1.87 | 43.3x |
| `ch15_m15_8` | 6.77x | 10.7k | 0.0236 | 1.84 | 78.1x |
| `ch15_m15_9` | 6.73x | 11.3k | 0.0248 | 2.01 | 81.1x |
| `mlumr_survival_relaxed` | 6.7x | 96.9k | 1.99 | 18.7 | 9.4x |
| `s2_wiener` | 6.65x | 14.7k | 0.066 | 2.85 | 43.2x |
| `sw_spline_t2` | 6.65x | 38.1k | 0.0298 | 3.89 | 130x |
| `s2_s_by` | 6.57x | 70.7k | 0.0676 | 5.08 | 75.1x |
| `sw_hurdle_gamma` | 6.52x | 13.3k | 0.0197 | 2.42 | 123x |
| `s2_s_cc` | 6.39x | 30.5k | 0.018 | 3.19 | 177x |
| `sw_lognormal` | 6.34x | 8.28k | 0.0116 | 2.55 | 221x |
| `s2_mm_weights` | 6.32x | 27.8k | 0.0202 | 3.57 | 176x |
| `sw_re_pois` | 6.29x | 30k | 0.018 | 3.4 | 189x |
| `s2_mm` | 6.24x | 26.6k | 0.0199 | 3.57 | 179x |
| `kidscore_momhs` | 6.18x | 24.8k | 0.0227 | 1.73 | 76.2x |
| `i319_pois_re` | 6.17x | 192k | 0.221 | 4.95 | 22.4x |
| `walker_rw1_model_naive` | 6.16x | 453k | 1.27 | 11.2 | 8.82x |
| `sw_me` | 6.08x | 57.9k | 0.0298 | 3.07 | 103x |
| `ch09_mp` | 6.04x | 38.9k | 0.00869 | 1.16 | 134x |
| `sw_zi_binomial` | 6.04x | 10.2k | 0.0176 | 2.24 | 127x |
| `i319_pois_fixed` | 6.01x | 24k | 0.0206 | 2.16 | 105x |
| `s2_t2_by` | 6x | 36.4k | 0.0478 | 4.89 | 102x |
| `sw_acat` | 5.96x | 12.2k | 0.308 | 4.48 | 14.5x |
| `s2_car` | 5.9x | 30.6k | 0.0234 | 3.27 | 140x |
| `multinma_ndmm_mspline` | 5.89x | 35.4k | 0.208 | 27.7 | 133x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.84x | 17.3k | 0.00878 | 2.27 | 258x |
| `aalto_lin` | 5.7x | 18.2k | 0.00982 | 2.04 | 207x |
| `seeds_centered_model` | 5.67x | 41.5k | 0.0248 | 2.75 | 111x |
| `i319_pois_re2` | 5.66x | 173k | 0.359 | 5.99 | 16.7x |
| `s2_cumulative_cauchit` | 5.61x | 20.7k | 0.0232 | 2.56 | 110x |
| `dogs_hierarchical` | 5.61x | 9.37k | 0.083 | 2.03 | 24.5x |
| `s2_me2_nomecor` | 5.59x | 50.4k | 0.0415 | 3.41 | 82.2x |
| `election88_full` | 5.56x | 429k | 74.9 | 417 | 5.57x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.54x | 23.8k | 0.0771 | 2.6 | 33.8x |
| `sw_mv_rescor` | 5.5x | 13.3k | 0.0317 | 5.25 | 165x |
| `sw_re_gauss` | 5.49x | 29.1k | 0.0182 | 3.46 | 190x |
| `aalto_lin_std` | 5.43x | 11k | 0.0091 | 2.28 | 250x |
| `s2_invgaussian` | 5.43x | 16.3k | 0.0146 | 2.55 | 175x |
| `bmgarch_bekk_arma` | 5.42x | 414k | 34.6 | 202 | 5.84x |
| `GLM_Binomial_model` | 5.38x | 13.3k | 0.0126 | 2.3 | 182x |
| `oncobayes2_blrm_exnex_sa` | 5.38x | 25.3k | 0.0537 | 12.5 | 233x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.38x | 1.03M | 4 | 25 | 6.24x |
| `s2_gr_by` | 5.36x | 33.2k | 0.0206 | 3.85 | 187x |
| `ch15_m15_1` | 5.34x | 30.7k | 0.0186 | 2.21 | 119x |
| `s2_gp_by_approx` | 5.29x | 37.2k | 0.0374 | 5.01 | 134x |
| `s2_dist_sigma_re` | 5.09x | 29.4k | 0.0245 | 3.83 | 157x |
| `sw_mixture` | 5.08x | 303k | 0.406 | 5.67 | 14x |
| `i319_gauss_re` | 5.05x | 41.3k | 0.048 | 3.95 | 82.2x |
| `s2_hurdle_cumulative` | 5.04x | 11.2k | 0.0281 | 3.06 | 109x |
| `ch15_m15_5` | 5.04x | 21.5k | 0.0154 | 2.23 | 145x |
| `s2_cox_cens` | 5.02x | 22.1k | 0.0251 | 4.03 | 161x |
| `sw_re_slope` | 5x | 53.4k | 0.038 | 5.88 | 155x |
| `ch15_m15_6` | 4.98x | 15.6k | 0.0123 | 1.92 | 157x |
| `ch13_m13_7` | 4.96x | 19.9k | 0.00739 | 1.18 | 159x |
| `s2_index_mi` | 4.93x | 18.6k | 0.0178 | 3.08 | 173x |
| `s2_mmc` | 4.9x | 35.4k | 0.0404 | 6.06 | 150x |
| `sw_dist_sigma` | 4.89x | 10.7k | 0.0149 | 2.68 | 180x |
| `low_dim_gauss_mix` | 4.88x | 14k | 0.31 | 3.49 | 11.3x |
| `sw_acat_cs` | 4.85x | 18.3k | 0.669 | 7.05 | 10.5x |
| `s2_gr_student` | 4.84x | 52.2k | 0.0325 | 4.14 | 127x |
| `ldaK2` | 4.75x | 19.8k | 0.464 | 4.74 | 10.2x |
| `dogs_log` | 4.74x | 12.1k | 0.137 | 2.73 | 20x |
| `seeds_model` | 4.73x | 38.4k | 0.0231 | 2.49 | 108x |
| `seeds_stanified_model` | 4.67x | 42.2k | 0.0244 | 2.41 | 98.8x |
| `ch15_m15_2` | 4.66x | 32.4k | 0.0266 | 2.48 | 93.4x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.63x | 44.4k | 0.981 | 6.43 | 6.56x |
| `ch11_m_pois` | 4.62x | 6.85k | 0.00808 | 1.4 | 173x |
| `s2_mv_shared_re` | 4.61x | 36.8k | 0.0402 | 6.17 | 153x |
| `hbayesdm_gng_m4` | 4.61x | 67.7k | 5.74 | 33.3 | 5.8x |
| `kilpisjarvi` | 4.59x | 1.12M | 0.185 | 2.37 | 12.8x |
| `sw_zi_poisson` | 4.57x | 11.5k | 0.0172 | 2.2 | 128x |
| `extra_hurdle_poisson` | 4.56x | 8.4k | 0.01 | 1.47 | 147x |
| `sw_hurdle_pois` | 4.55x | 10.4k | 0.0215 | 2.21 | 103x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 4.52x | 163k | 10.1 | 65.9 | 6.54x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 4.51x | 192k | 11.8 | 73 | 6.17x |
| `GLMM1_model` | 4.45x | 32.8k | 0.253 | 3.3 | 13x |
| `s2_cox` | 4.42x | 30.6k | 0.0277 | 3.08 | 111x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.4x | 34.3k | 0.188 | 13 | 69.5x |
| `s2_mi_trunc_lb` | 4.38x | 37.9k | 0.066 | 3.52 | 53.2x |
| `logmesquite_logvolume` | 4.36x | 12.4k | 0.00913 | 1.8 | 198x |
| `s2_gev` | 4.31x | 12.2k | 0.0258 | 2.68 | 104x |
| `normal_mixture` | 4.3x | 7.96k | 0.167 | 2.02 | 12.1x |
| `s2_categorical_re` | 4.22x | 34.6k | 0.0736 | 4.63 | 62.9x |
| `s2_sar` | 4.19x | 10.9k | 0.034 | 3 | 88.4x |
| `sw_re_bern` | 4.18x | 27.4k | 0.0206 | 3.54 | 172x |
| `aalto_grp_prior_mean` | 4.13x | 19.3k | 0.0106 | 2.14 | 203x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 575 | 2.36e+03 | 4.1x |
| `s2_mixture_theta` | 4.11x | 80.4k | 0.18 | 4.06 | 22.6x |
| `s2_rate` | 4.07x | 7.8k | 0.0125 | 2.46 | 197x |
| `s2_nlf` | 4.06x | 9.42k | 0.0161 | 2.82 | 175x |
| `aalto_grp_aov` | 3.97x | 12.5k | 0.009 | 2.03 | 226x |
| `s2_sar_error` | 3.92x | 11.4k | 0.0368 | 3.06 | 83.1x |
| `radon_county` | 3.91x | 48.8k | 1.06 | 6.03 | 5.67x |
| `eight_schools_centered` | 3.89x | 32.4k | 0.0113 | 1.92 | 171x |
| `s2_cumulative_probit` | 3.88x | 13.7k | 0.0269 | 2.63 | 97.9x |
| `ldaK5` | 3.84x | 1.76M | 2.77e+03 | 1.06e+04 | 3.84x |
| `s2_me2` | 3.8x | 71.6k | 0.0918 | 5.98 | 65.2x |
| `cm_exgaussian` | 3.77x | 14k | 0.152 | 3.26 | 21.5x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.75x | 33.7k | 0.231 | 4.91 | 21.3x |
| `blr` | 3.72x | 32.4k | 0.0173 | 2.14 | 123x |
| `Mh_model` | 3.69x | 53.8k | 0.584 | 4.4 | 7.54x |
| `beeguts_guts_sd` | 3.69x | 18.9k | 5.17 | 23.4 | 4.53x |
| `Mth_model` | 3.67x | 33.9k | 0.937 | 6.82 | 7.28x |
| `dogs_nonhierarchical` | 3.61x | 56.4k | 0.697 | 8.83 | 12.7x |
| `Survey_model` | 3.6x | 11.1k | 0.214 | 2.63 | 12.3x |
| `ch11_m11_9` | 3.59x | 5.08k | 0.00771 | 1.49 | 193x |
| `lsat_model` | 3.56x | 40.8k | 1.1 | 6.44 | 5.86x |
| `ch16_m16_4` | 3.54x | 35.3k | 0.0626 | 2.03 | 32.4x |
| `bym2_offset_only` | 3.51x | 202k | 6.18 | 24.8 | 4.01x |
| `s2_zoi_beta` | 3.5x | 12.1k | 0.0351 | 2.57 | 73.1x |
| `examplemodels_kidney` | 3.5x | 183k | 0.502 | 4.62 | 9.19x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.5x | 1.45M | 2.48 | 11.2 | 4.52x |
| `i320_gp_matern32` | 3.45x | 133k | 1.13 | 10.3 | 9.1x |
| `ch09_m9_3` | 3.45x | 10.8k | 0.0082 | 1.41 | 171x |
| `ch09_m9_2` | 3.45x | 46.7k | 0.00981 | 1.41 | 144x |
| `s2_zi_beta` | 3.41x | 10.2k | 0.0312 | 2.53 | 81x |
| `sw_re_negbin` | 3.38x | 30.3k | 0.035 | 3.68 | 105x |
| `ch14_m14_1` | 3.36x | 37.6k | 0.0896 | 6.71 | 74.8x |
| `hmm_drive_1` | 3.32x | 39.6k | 1.85 | 10.1 | 5.42x |
| `i320_mi_nhanes` | 3.32x | 312k | 0.192 | 4.16 | 21.7x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.32x | 63.3k | 1.93 | 13.6 | 7.08x |
| `Mtbh_model` | 3.31x | 34.3k | 0.481 | 5.78 | 12x |
| `accel_gp` | 3.29x | 1.5M | 4.23 | 18.6 | 4.41x |
| `bayesdfa_dfa` | 3.28x | 171k | 0.21 | 32.2 | 153x |
| `i319_negbin_re` | 3.27x | 66.7k | 0.273 | 4.8 | 17.6x |
| `sir` | 3.27x | 127k | 9.94 | 35.3 | 3.55x |
| `sw_cens` | 3.27x | 10.8k | 0.0214 | 3.17 | 148x |
| `ch14_m14_7` | 3.27x | 143k | 1.5 | 13.4 | 8.97x |
| `aalto_grp_prior_mean_var` | 3.26x | 59.3k | 0.0225 | 3.03 | 135x |
| `stanguide_cjs_history` | 3.25x | 60.8k | 0.0164 | 1.86 | 114x |
| `aalto_binomb` | 3.24x | 5.61k | 0.00746 | 1.28 | 172x |
| `bayesdfa_dfa_gp` | 3.22x | 86.1k | 0.299 | 32.5 | 109x |
| `sw_gamma` | 3.2x | 9.45k | 0.0143 | 2.6 | 182x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.18x | 33.5k | 0.74 | 14.6 | 19.7x |
| `pilots` | 3.18x | 551k | 0.172 | 2.68 | 15.6x |
| `hierarchical_gp` | 3.15x | 352k | 4.96 | 24.3 | 4.9x |
| `cm_bisa` | 3.13x | 27.9k | 0.426 | 4.42 | 10.4x |
| `stanguide_copula` | 3.13x | 13.5k | 0.118 | 4.19 | 35.5x |
| `ch09_m9_1` | 3.13x | 11.3k | 0.0172 | 2.04 | 118x |
| `ctsem_ctsm_post4_100` | 3.12x | 616k | 8.65e+03 | 2.71e+04 | 3.13x |
| `ch09_m9_1_chains4` | 3.11x | 11.3k | 0.0176 | 2.04 | 116x |
| `prophet` | 3.1x | 1.66M | 40.3 | 127 | 3.16x |
| `sw_student` | 3.07x | 12.7k | 0.0174 | 2.71 | 155x |
| `s2_multinomial` | 3.07x | 12.9k | 0.056 | 3.02 | 54x |
| `accel_splines` | 3.05x | 1.86M | 5.9 | 21.4 | 3.63x |
| `wells_dist` | 3.05x | 26.5k | 0.369 | 2.8 | 7.57x |
| `soil_incubation` | 3.03x | 203k | 3.06 | 11.5 | 3.76x |
| `s2_shifted_lognormal` | 3.03x | 15.1k | 0.0191 | 2.79 | 146x |
| `sw_poisson` | 3.02x | 9.85k | 0.0112 | 1.91 | 171x |
| `hier_2pl` | 2.98x | 59.4k | 8.79 | 32.5 | 3.7x |
| `s2_cens_interval` | 2.98x | 8.94k | 0.0234 | 2.61 | 111x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.98x | 27.9k | 0.145 | 3.83 | 26.5x |
| `ch13_m13_4nc` | 2.97x | 75.5k | 0.613 | 4.08 | 6.65x |
| `hmm_gaussian` | 2.95x | 63.9k | 6.22 | 22.2 | 3.57x |
| `sw_arma` | 2.95x | 42.2k | 0.0691 | 3.36 | 48.7x |
| `cm_exwald` | 2.94x | 68k | 3.13 | 12.6 | 4.01x |
| `covid19imperial_v3` | 2.94x | 473k | 58.4 | 175 | 3.01x |
| `covid19imperial_v2` | 2.93x | 473k | 58.2 | 175 | 3.01x |
| `ch14_m14_10` | 2.92x | 11.2k | 1.76 | 8.29 | 4.71x |
| `arma11` | 2.87x | 11.2k | 0.0309 | 1.96 | 63.5x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.87x | 887k | 2.41 | 9.83 | 4.08x |
| `sw_cumulative` | 2.86x | 9.89k | 0.0849 | 2.82 | 33.1x |
| `surgical_model` | 2.85x | 22.2k | 0.0146 | 2.23 | 152x |
| `cm_logstudent` | 2.83x | 2.02M | 18.8 | 56.7 | 3.02x |
| `rmsb_ormcon_logistic` | 2.83x | 30.8k | 1.62 | 14.1 | 8.66x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.82x | 99.2k | 0.784 | 4.64 | 5.91x |
| `ch14_m14_9` | 2.8x | 12.5k | 1.95 | 8.65 | 4.42x |
| `GLMM_Poisson_model` | 2.8x | 75.6k | 0.0552 | 3.02 | 54.7x |
| `s2_unstr` | 2.79x | 46.4k | 0.124 | 6.77 | 54.4x |
| `cm_geg` | 2.79x | 54k | 1.28 | 6.46 | 5.03x |
| `irt_2pl` | 2.78x | 61.4k | 0.799 | 5.12 | 6.41x |
| `ch14_m14_3` | 2.77x | 65.2k | 0.522 | 6.66 | 12.8x |
| `rstanarm_glmer_bernoulli` | 2.76x | 57.3k | 0.405 | 15.4 | 38.1x |
| `lotka_volterra` | 2.76x | 75.1k | 1.68 | 7.72 | 4.61x |
| `s2_mi_lognormal` | 2.75x | 14.8k | 0.0214 | 3.47 | 162x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.72x | 51k | 0.0339 | 2.82 | 83x |
| `s2_hurdle_negbin` | 2.71x | 15.2k | 0.0508 | 2.39 | 47x |
| `hmm_drive_0` | 2.69x | 24.5k | 1.29 | 7.45 | 5.77x |
| `ch14_m14_11` | 2.69x | 12.7k | 3.18 | 11.6 | 3.65x |
| `diamonds` | 2.69x | 1.51M | 18.6 | 52.2 | 2.81x |
| `bmgarch_ccc` | 2.68x | 62.2k | 3.65 | 23.8 | 6.52x |
| `ch15_m15_7` | 2.68x | 28k | 0.146 | 7.08 | 48.6x |
| `sw_ar` | 2.67x | 10.4k | 0.0219 | 3.12 | 143x |
| `iohmm_reg` | 2.63x | 462k | 61.8 | 166 | 2.68x |
| `logistic_regression_rhs` | 2.62x | 137k | 5.47 | 18.1 | 3.3x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.62x | 47.5k | 4.94 | 16.4 | 3.33x |
| `stanguide_changepoint` | 2.61x | 7.05k | 0.677 | 3.88 | 5.74x |
| `ch11_m11_10` | 2.6x | 10.7k | 0.0112 | 2.24 | 200x |
| `hmm_example` | 2.6x | 25.1k | 0.275 | 3.84 | 14x |
| `rmsb_ormcon_probit` | 2.6x | 31.9k | 2.27 | 15.4 | 6.77x |
| `sw_ma` | 2.59x | 11.1k | 0.0231 | 3.14 | 136x |
| `s2_frechet` | 2.58x | 33.2k | 0.0493 | 2.9 | 58.8x |
| `GLM_Poisson_model` | 2.56x | 29.5k | 0.0215 | 2.31 | 107x |
| `2pl_latent_reg_irt` | 2.56x | 51.2k | 2.89 | 12.7 | 4.38x |
| `aalto_lin_std_t` | 2.55x | 13k | 0.0118 | 2.53 | 214x |
| `losscurve_sislob` | 2.53x | 21.3k | 0.0334 | 3.18 | 95.2x |
| `cm_logweibull` | 2.53x | 90.4k | 1.3 | 6.41 | 4.93x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.5x | 27.3k | 0.0518 | 2.35 | 45.5x |
| `examplemodels_stagnant2` | 2.49x | 56.7k | 0.0275 | 2.05 | 74.5x |
| `ch15_m15_3` | 2.48x | 7.74k | 0.102 | 1.75 | 17.2x |
| `i319_negbin_fixed` | 2.47x | 19.4k | 0.0831 | 2.59 | 31.2x |
| `sw_cumulative_cs` | 2.47x | 22.3k | 0.573 | 5 | 8.72x |
| `hdbayes_lm_npp` | 2.46x | 88.7k | 0.0962 | 6.49 | 67.4x |
| `cm_loggamma` | 2.46x | 226k | 5.17 | 16 | 3.1x |
| `sw_cratio_cs` | 2.46x | 13.7k | 0.577 | 5.01 | 8.68x |
| `sw_mi` | 2.46x | 15.1k | 0.0171 | 2.72 | 159x |
| `ch14_m14_8nc` | 2.45x | 263k | 0.405 | 5.99 | 14.8x |
| `i320_sratio_cs` | 2.44x | 20.4k | 0.86 | 5.96 | 6.93x |
| `sw_weibull` | 2.43x | 10.3k | 0.0227 | 2.76 | 121x |
| `ch09_m9_5` | 2.41x | 398k | 0.0603 | 1.57 | 26x |
| `sw_zi_negbin` | 2.41x | 20.5k | 0.05 | 2.37 | 47.5x |
| `s2_gp_by_gr` | 2.4x | 59.6k | 0.268 | 8.66 | 32.3x |
| `sw_negbinomial` | 2.38x | 1.49M | 0.94 | 4.41 | 4.7x |
| `ch15_m15_4` | 2.36x | 8.81k | 0.0971 | 1.74 | 17.9x |
| `cm_lba2` | 2.36x | 140k | 8.59 | 24 | 2.79x |
| `ch09_m9_4` | 2.34x | 1.55M | 0.213 | 1.92 | 9.02x |
| `Mb_model` | 2.34x | 11k | 0.261 | 2.82 | 10.8x |
| `hbayesdm_prl_rp` | 2.32x | 49.6k | 4.39 | 13.8 | 3.15x |
| `cm_gamma` | 2.3x | 2.01M | 30.2 | 71.7 | 2.37x |
| `ch11_m11_5` | 2.29x | 29.3k | 0.199 | 2.48 | 12.4x |
| `aalto_gpareto` | 2.28x | 9.37k | 0.011 | 1.81 | 164x |
| `examplemodels_mr_ss` | 2.27x | 9.59k | 2.49 | 7.78 | 3.12x |
| `ch14_m14_2` | 2.26x | 135k | 1.43 | 9.82 | 6.86x |
| `normal_mixture_k` | 2.26x | 243k | 41.6 | 97.4 | 2.34x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.26x | 244k | 0.745 | 4.3 | 5.78x |
| `gp_pois_regr` | 2.25x | 396k | 0.507 | 6.2 | 12.2x |
| `sw_sratio` | 2.24x | 10.4k | 0.341 | 3.18 | 9.34x |
| `sw_cratio` | 2.24x | 10.4k | 0.336 | 3.16 | 9.41x |
| `bones_model` | 2.24x | 14.7k | 0.36 | 3.28 | 9.09x |
| `ch11_m11_8` | 2.23x | 50.9k | 0.0202 | 1.89 | 93.8x |
| `i320_sratio_plain` | 2.23x | 15.4k | 0.502 | 3.71 | 7.4x |
| `Rate_3_model` | 2.23x | 5.2k | 0.00772 | 1.28 | 166x |
| `dugongs_model` | 2.18x | 33.4k | 0.0243 | 2.01 | 82.7x |
| `Rate_5_model` | 2.17x | 5.33k | 0.00808 | 1.38 | 171x |
| `s2_cosy` | 2.17x | 14.7k | 0.0515 | 5.53 | 107x |
| `s2_ar_cov` | 2.16x | 11.2k | 0.0435 | 6.2 | 143x |
| `cm_weibull` | 2.16x | 2.03M | 30 | 66.7 | 2.23x |
| `multinma_smoking_re` | 2.14x | 120k | 0.201 | 16.5 | 81.7x |
| `s2_weights_trunc` | 2.14x | 25.1k | 0.0965 | 2.65 | 27.4x |
| `cm_invgaussian` | 2.13x | 68.7k | 327 | 699 | 2.13x |
| `cm_lba1` | 2.12x | 145k | 6.23 | 16.6 | 2.66x |
| `sw_mv_norescor` | 2.12x | 11.6k | 0.015 | 2.3 | 153x |
| `cm_invgamma` | 2.11x | 79k | 1.31 | 5.91 | 4.51x |
| `aalto_binom2` | 2.11x | 7.7k | 0.00842 | 1.39 | 165x |
| `ch13_m13_6` | 2.11x | 36.1k | 0.266 | 2.94 | 11.1x |
| `ch13_m13_4b` | 2.11x | 34.4k | 0.258 | 2.8 | 10.9x |
| `ch13_m13_4` | 2.1x | 34.4k | 0.255 | 2.92 | 11.5x |
| `ch11_m11_6` | 2.09x | 16.7k | 0.0163 | 1.98 | 122x |
| `s2_dirichlet` | 2.09x | 12.6k | 0.0902 | 3.38 | 37.5x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.09x | 30.9k | 0.336 | 4.25 | 12.6x |
| `cm_lnr_bench` | 2.09x | 40.1k | 8.05 | 20.6 | 2.56x |
| `cm_choco` | 2.08x | 15.1k | 0.576 | 4.8 | 8.34x |
| `cm_lognormal` | 2.08x | 68k | 2.53 | 8.55 | 3.38x |
| `sw_trunc` | 2.08x | 27.2k | 0.101 | 2.59 | 25.7x |
| `s2_threading` | 2.06x | 11.8k | 0.0122 | 2.22 | 182x |
| `s2_mv_subset` | 2.06x | 12.1k | 0.0153 | 2.3 | 151x |
| `examplemodels_sur` | 2.05x | 30.2k | 0.338 | 4.82 | 14.3x |
| `cm_lnr` | 2.03x | 41.9k | 4.38 | 12.6 | 2.87x |
| `one_comp_mm_elim_abs` | 2.03x | 18.9k | 4.38 | 11.1 | 2.53x |
| `s2_discrete_weibull` | 2.02x | 31.8k | 0.0709 | 2.41 | 34x |
| `ch13_m13_5` | 2.02x | 18.9k | 0.121 | 2.45 | 20.3x |
| `ch11_m11_7` | 2.01x | 7.03k | 0.00831 | 1.77 | 213x |
| `nn_rbm1bJ10` | 2.01x | 2.03M | 196 | 398 | 2.03x |
| `ch13_m13_2` | 2x | 22.9k | 0.0248 | 2.11 | 85x |
| `sw_skewnormal` | 1.99x | 15.5k | 0.0306 | 2.85 | 93.1x |
| `ch11_m11_4` | 1.98x | 16.5k | 0.107 | 2.16 | 20.3x |
| `garch11` | 1.96x | 23.3k | 0.109 | 2.08 | 19.2x |
| `ch13_m13_1` | 1.96x | 18.5k | 0.0197 | 1.92 | 97.5x |
| `s2_cumulative_cloglog` | 1.96x | 20.3k | 0.0434 | 2.53 | 58.3x |
| `kronecker_gp` | 1.95x | 2M | 232 | 458 | 1.98x |
| `Rate_1_model` | 1.93x | 4.69k | 0.00772 | 1.25 | 163x |
| `cm_rdm` | 1.92x | 67.7k | 8.57 | 20.1 | 2.35x |
| `Rate_2_model` | 1.91x | 7.31k | 0.00934 | 1.42 | 152x |
| `aalto_binom` | 1.89x | 5.11k | 0.00726 | 1.25 | 173x |
| `sw_bernoulli` | 1.88x | 8.63k | 0.0107 | 2.07 | 193x |
| `sw_gaussian` | 1.88x | 10.9k | 0.0112 | 2.11 | 188x |
| `ch13_m13_3` | 1.87x | 27.8k | 0.0311 | 2.01 | 64.7x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.85x | 42.6k | 0.503 | 9.46 | 18.8x |
| `ch11_m11_11` | 1.84x | 143k | 0.0616 | 2.67 | 43.4x |
| `rstanarm_polr` | 1.84x | 15.2k | 0.075 | 4.92 | 65.7x |
| `cm_invweibull` | 1.82x | 87.1k | 1.75 | 6.3 | 3.59x |
| `aalto_bern` | 1.8x | 5.11k | 0.00857 | 1.44 | 168x |
| `sw_vonmises` | 1.8x | 730k | 0.638 | 3.63 | 5.7x |
| `wells_dae_model` | 1.8x | 24.2k | 0.29 | 2.55 | 8.81x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.8x | 11.2k | 0.139 | 2.37 | 17x |
| `wells_interaction_model` | 1.79x | 32.1k | 0.38 | 2.7 | 7.11x |
| `sw_categorical` | 1.79x | 11k | 0.0181 | 3.17 | 175x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.79x | 21.6k | 2.66 | 7.27 | 2.73x |
| `gp_regr` | 1.79x | 8.82k | 0.0256 | 4.79 | 187x |
| `ch14_m14_8` | 1.78x | 204k | 0.398 | 4.37 | 11x |
| `rstanarm_glmer_nb_count` | 1.77x | 221k | 1.31 | 17.7 | 13.5x |
| `Rate_4_model` | 1.77x | 8.3k | 0.00845 | 1.39 | 165x |
| `i320_gp_expquad` | 1.76x | 52.4k | 0.456 | 7.37 | 16.2x |
| `wells_dist100ars_model` | 1.72x | 19.1k | 0.222 | 2.4 | 10.8x |
| `s2_fcor` | 1.71x | 9.87k | 0.0885 | 3.93 | 44.4x |
| `wells_dae_c_model` | 1.69x | 16.5k | 0.201 | 2.51 | 12.5x |
| `cm_betagate` | 1.68x | 11.8k | 0.402 | 3.7 | 9.23x |
| `hbayesdm_igt_pvl_delta` | 1.65x | 112k | 3.48 | 9.73 | 2.79x |
| `examplemodels_ssm` | 1.63x | 186k | 0.103 | 2.32 | 22.6x |
| `wells_daae_c_model` | 1.63x | 17.6k | 0.241 | 2.58 | 10.7x |
| `sw_beta` | 1.62x | 8.99k | 0.0283 | 2.74 | 96.9x |
| `stanguide_ode_adjoint` | 1.61x | 23.4k | 3.95 | 9.61 | 2.43x |
| `s2_custom_vint` | 1.61x | 10.5k | 0.0482 | 2.41 | 50.1x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0554 | 3.14 | 56.7x |
| `wells_dae_inter_model` | 1.57x | 12.8k | 0.187 | 2.45 | 13.1x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.56x | 87.8k | 2.83 | 17.5 | 6.18x |
| `i320_pois_trunc_both` | 1.5x | 21.9k | 0.477 | 3.27 | 6.87x |
| `ch12_m12_1` | 1.5x | 11.8k | 0.0192 | 2.21 | 115x |
| `sw_gp` | 1.5x | 47.3k | 0.779 | 7.15 | 9.17x |
| `s2_beta_binomial` | 1.44x | 10.4k | 0.0495 | 2.6 | 52.6x |
| `i320_pois_trunc_ub` | 1.39x | 21.9k | 0.413 | 2.88 | 6.96x |
| `wells_dist100_model` | 1.36x | 11.5k | 0.157 | 2.19 | 14x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.35x | 334k | 40.4 | 60.7 | 1.5x |
| `sw_exgaussian` | 1.33x | 25.1k | 0.0453 | 2.8 | 61.8x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 1.26x | 71.2k | 23.2 | 34.5 | 1.49x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `9b5fffb002f956fe` (2026-12-19).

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
With loop vectorization on, the median model's gradient is 3.24x faster in Stanli than in CmdStan, against 3.54x for default CmdStan. The speedup changes by more than 10% on 136 of 357 models: it shrinks on 127 and grows on 9. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 32.8x | 8.17x |
| `sw_nonlinear` | 7.18x | 2.98x |
| `dogs` | 8.97x | 3.98x |
| `blr` | 3.72x | 1.78x |
| `ch14_m14_5` | 13.1x | 6.28x |
| `s2_nl_noloop` | 6.85x | 3.29x |
| `election88_full` | 5.56x | 2.7x |
| `logistic_regression_rhs` | 2.62x | 1.3x |
| `ch14_m14_4` | 9.91x | 5.17x |
| `ch14_m14_4x` | 9.82x | 5.21x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 72 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `GLM_Poisson_model`, `M0_model`, `Mb_model`, `ch13_m13_4nc`, `ctsem_ctsm_post4_100`, `diamonds`, `dogs`, `dogs_hierarchical`, `dogs_log`, `dogs_nonhierarchical`, `dugongs_model`, `earn_height`, `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj`, `eight_schools_centered`, `eight_schools_noncentered`, `log10earn_height`, `nn_rbm1bJ100`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `radon_partially_pooled_centered`, `radon_partially_pooled_noncentered`, `radon_pooled`, `radon_variable_intercept_slope_noncentered`, `radon_variable_slope_centered`, `radon_variable_slope_noncentered`, `rats_model`, `rbioacc_odetk`, `rmsb_ormcon_logistic`, `rmsb_ormcon_probit`, `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr`, `s2_ar_cov`, `s2_beta_binomial`, `s2_car`, `s2_car_esicar`, `s2_car_icar`, `s2_categorical_re`, `s2_cens_interval`, `s2_cox_cens`, `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal`, `s2_dirichlet`, `s2_discrete_weibull`, `s2_dist_sigma_re`, `s2_fcor`, `s2_frechet`, `sesame_one_pred_a`, `stanguide_integrate_1d_normal`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian` are from run `1e91a2b893cf626d` (2026-12-19). `arma11` is from run `0ab18e370f0c8df5` (2026-12-19). The rerun was flagged again for `arma11`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`1256eb8552a2980ec3c35897994ca900eb44ead8`<!--/gen-->; tracked differences and executable hashes in manifests |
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
