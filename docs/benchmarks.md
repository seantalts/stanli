# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.88x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.67x<!--/gen-->).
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
| `ch12_m12_4` | 4.16e+03x | 18.6k | 0.0222 | 44.3 | 2e+03x |
| `aalto_poisson_hurdle` | 406x | 6.92k | 0.0176 | 2.3 | 131x |
| `ch12_m12_3` | 204x | 10.8k | 0.0143 | 1.6 | 112x |
| `ch12_m12_3_alt` | 176x | 11k | 0.0141 | 1.58 | 112x |
| `M0_model` | 133x | 7.46k | 0.0136 | 1.71 | 125x |
| `examplemodels_dlm_nile` | 76.3x | 10.1k | 0.0318 | 9.92 | 312x |
| `Mt_model` | 60.7x | 11k | 0.0196 | 2.68 | 136x |
| `nes_logit_model` | 59.4x | 17.8k | 0.0105 | 2.06 | 197x |
| `radon_pooled` | 34.5x | 9.33k | 0.112 | 4.82 | 42.9x |
| `arK` | 30.7x | 59.1k | 0.0355 | 2.53 | 71.4x |
| `aalto_poisson_simple` | 29.5x | 5.02k | 0.00883 | 1.56 | 176x |
| `brms_com_poisson` | 29.5x | 42.5k | 0.0587 | 3.65 | 62.3x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.9x | 19k | 3.26 | 93.9 | 28.8x |
| `gpcm_latent_reg_irt` | 21.9x | 69k | 5.19 | 105 | 20.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.18 | 49 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.6x | 100k | 2.83 | 62.4 | 22x |
| `dogs_hierarchical` | 21.5x | 9.37k | 0.055 | 2.03 | 36.9x |
| `ch12_m12_7` | 19.2x | 48.6k | 6.77 | 132 | 19.5x |
| `ch12_m12_6` | 19x | 111k | 16.9 | 309 | 18.3x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.9x | 28.5k | 13 | 254 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.6x | 50.6k | 1.26 | 25 | 19.8x |
| `radon_county_intercept` | 18.5x | 62.8k | 1.55 | 29.9 | 19.3x |
| `ch12_m12_5` | 18.2x | 37.4k | 5.53 | 103 | 18.6x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.1x | 81.2k | 2.05 | 39.1 | 19.1x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18x | 52.9k | 1.34 | 25.4 | 19x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.6x | 102k | 2.62 | 47.6 | 18.2x |
| `brms_zi_asymlaplace` | 17.3x | 28.3k | 0.02 | 2.54 | 127x |
| `ctsem_ctsm` | 16.9x | 1.08M | 130 | 2.31e+03 | 17.7x |
| `ctsem_ctsm_400` | 16.7x | 1.89M | 2.27e+03 | 3.81e+04 | 16.7x |
| `logearn_interaction` | 15.8x | 322k | 0.579 | 10.7 | 18.6x |
| `brms_asymlaplace` | 15.7x | 23.4k | 0.0163 | 2.45 | 150x |
| `logearn_interaction_z` | 15.1x | 22k | 0.0491 | 2.5 | 50.8x |
| `brms_custom_vreal` | 14.4x | 10.2k | 0.0126 | 2.34 | 185x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.51 | 54.9 | 15.7x |
| `ch16_m16_1` | 14x | 301k | 0.598 | 10.1 | 16.9x |
| `ch14_m14_6` | 13.8x | 21.6k | 0.187 | 8.51 | 45.4x |
| `logearn_height_male` | 13.5x | 189k | 0.28 | 5.3 | 18.9x |
| `ch14_m14_5` | 13.5x | 12k | 0.0195 | 1.88 | 96.5x |
| `ch14_m14_6x` | 13.3x | 21.6k | 0.189 | 8.47 | 44.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.3x | 47.3k | 1.06 | 15.8 | 14.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.2x | 68.5k | 1.55 | 22.3 | 14.3x |
| `logearn_logheight_male` | 13x | 715k | 1.03 | 14.8 | 14.4x |
| `hbayesdm_dd_hyperbolic` | 12.4x | 54.2k | 1.01 | 14.8 | 14.6x |
| `cm_betadiscrete` | 12.4x | 9.91k | 1.85 | 26 | 14.1x |
| `rbioacc_odetk` | 12.3x | 20.4k | 0.434 | 10.5 | 24.1x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 4.85 | 61 | 12.6x |
| `multi_occupancy` | 12x | 98.9k | 0.561 | 11.1 | 19.8x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12x | 59.7k | 2.3 | 29.6 | 12.9x |
| `brms_hurdle_lognormal` | 11.5x | 12.5k | 0.0158 | 2.42 | 153x |
| `ch09_m5_8s` | 11.3x | 1.37M | 0.277 | 4.77 | 17.2x |
| `kidscore_interaction_z` | 11.2x | 24k | 0.0309 | 2.1 | 67.8x |
| `brms_logistic_normal` | 10.7x | 13.6k | 0.0402 | 5.57 | 138x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.237 | 4.21 | 17.7x |
| `kidscore_interaction_c2` | 10.6x | 17.7k | 0.0248 | 1.95 | 78.6x |
| `nes` | 10.3x | 90.8k | 0.649 | 8.62 | 13.3x |
| `kidscore_interaction` | 10.2x | 178k | 0.171 | 3.45 | 20.2x |
| `kidscore_mom_work` | 10.2x | 40.5k | 0.0445 | 2.07 | 46.5x |
| `kidscore_interaction_c` | 10.2x | 15.2k | 0.0229 | 1.94 | 84.7x |
| `brms_mv_rescor` | 10.1x | 13.3k | 0.0245 | 5.25 | 214x |
| `ch14_m14_4x` | 9.79x | 9.05k | 0.0149 | 1.76 | 118x |
| `walker_rw1_model` | 9.73x | 16.9k | 0.168 | 6.04 | 35.9x |
| `ch14_m14_4` | 9.72x | 9.05k | 0.0147 | 1.76 | 120x |
| `logearn_height` | 9.57x | 138k | 0.172 | 3.17 | 18.4x |
| `earn_height` | 9.44x | 150k | 0.177 | 3.32 | 18.7x |
| `log10earn_height` | 9.28x | 143k | 0.174 | 3.11 | 17.9x |
| `brms_fcor` | 9.23x | 9.87k | 0.0259 | 3.93 | 152x |
| `brms_se` | 9.21x | 7.2k | 0.0104 | 2.33 | 223x |
| `rats_model` | 8.98x | 54.5k | 0.0446 | 2.14 | 47.9x |
| `dogs` | 8.98x | 20.7k | 0.18 | 4.04 | 22.4x |
| `rstanarm_glm_gaussian` | 8.93x | 14.9k | 0.0691 | 23.6 | 342x |
| `normal_mixture_k` | 8.78x | 243k | 11 | 97.9 | 8.87x |
| `brms_nonlinear` | 8.68x | 10.9k | 0.0137 | 2.74 | 201x |
| `kidscore_momhsiq` | 8.6x | 90.5k | 0.0755 | 2.32 | 30.7x |
| `cm_ddm` | 8.56x | 44.5k | 312 | 2.68e+03 | 8.6x |
| `brms_zi_poisson` | 8.41x | 11.5k | 0.0205 | 2.2 | 107x |
| `brms_weights` | 8.25x | 9.98k | 0.0133 | 2.33 | 176x |
| `brms_binomial` | 8.23x | 7.52k | 0.0124 | 2.42 | 196x |
| `examplemodels_arch1` | 8.22x | 13.8k | 0.0176 | 1.33 | 76x |
| `logmesquite_logvash` | 8.05x | 93.7k | 0.0296 | 2.29 | 77.5x |
| `logmesquite` | 7.91x | 56.4k | 0.0235 | 2.02 | 86.1x |
| `logmesquite_logvas` | 7.89x | 92.3k | 0.0328 | 2.35 | 71.7x |
| `mesquite` | 7.83x | 160k | 0.0487 | 2.17 | 44.6x |
| `brms_car_icar` | 7.81x | 1.7M | 0.384 | 6.16 | 16x |
| `brms_mono` | 7.8x | 20.4k | 0.019 | 2.85 | 150x |
| `brms_mo_simo_prior` | 7.78x | 21.3k | 0.0191 | 2.88 | 151x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.75x | 8.49k | 0.0116 | 2.54 | 219x |
| `kidscore_momiq` | 7.65x | 60.1k | 0.0447 | 1.91 | 42.6x |
| `sesame_one_pred_a` | 7.44x | 15.5k | 0.0132 | 1.62 | 122x |
| `brms_car_esicar` | 7.41x | 28.9k | 0.0199 | 3.4 | 170x |
| `hdbayes_pwe_npp` | 7.35x | 28.1k | 0.0506 | 3.78 | 74.7x |
| `brms_nl_noloop` | 7.31x | 52.6k | 0.0246 | 2.87 | 117x |
| `examplemodels_ms` | 7.25x | 27.4k | 19 | 78 | 4.1x |
| `brms_spline_s` | 7.18x | 37.6k | 0.0201 | 3.36 | 168x |
| `brms_gp_approx` | 7.17x | 34k | 0.0231 | 4.15 | 179x |
| `brms_pois_fixed` | 7.13x | 24k | 0.0192 | 2.16 | 113x |
| `brms_hurdle_gamma` | 7.04x | 13.3k | 0.0209 | 2.42 | 116x |
| `logmesquite_logva` | 7.03x | 58.7k | 0.0184 | 2.02 | 110x |
| `ch15_m15_8` | 6.92x | 10.7k | 0.0253 | 1.84 | 72.8x |
| `ch13_m13_7nc` | 6.92x | 7.88k | 0.00801 | 1.21 | 152x |
| `brms_spline_t2` | 6.91x | 38.1k | 0.0306 | 3.89 | 127x |
| `brms_s_by` | 6.89x | 70.7k | 0.0664 | 5.08 | 76.5x |
| `brms_lognormal` | 6.87x | 8.28k | 0.0119 | 2.55 | 214x |
| `ch15_m15_9` | 6.75x | 11.3k | 0.0261 | 2.01 | 77x |
| `brms_invgaussian` | 6.74x | 16.3k | 0.0145 | 2.55 | 176x |
| `brms_wiener` | 6.71x | 14.7k | 0.0668 | 2.85 | 42.7x |
| `brms_s_cc` | 6.7x | 30.5k | 0.0178 | 3.19 | 179x |
| `mlumr_survival_relaxed` | 6.66x | 96.9k | 1.99 | 18.6 | 9.37x |
| `brms_zi_binomial` | 6.65x | 10.2k | 0.0179 | 2.24 | 125x |
| `multinma_ndmm_mspline` | 6.6x | 35.4k | 0.211 | 27.7 | 132x |
| `bmgarch_bekk_arma` | 6.55x | 414k | 29.9 | 212 | 7.11x |
| `brms_pois_re` | 6.54x | 192k | 0.21 | 4.96 | 23.6x |
| `brms_mm` | 6.47x | 26.6k | 0.0209 | 3.57 | 171x |
| `examplemodels_sur` | 6.43x | 30.2k | 0.117 | 4.83 | 41.3x |
| `walker_rw1_model_naive` | 6.4x | 453k | 1.25 | 11.3 | 9.02x |
| `brms_re_pois` | 6.37x | 30k | 0.019 | 3.4 | 179x |
| `brms_t2_by` | 6.37x | 36.4k | 0.0469 | 4.89 | 104x |
| `brms_zi_negbin` | 6.33x | 20.5k | 0.0342 | 2.37 | 69.5x |
| `brms_mm_weights` | 6.32x | 27.8k | 0.0206 | 3.57 | 173x |
| `ch09_mp` | 6.31x | 38.9k | 0.00801 | 1.16 | 145x |
| `kidscore_momhs` | 6.2x | 24.8k | 0.0234 | 1.73 | 73.8x |
| `brms_me` | 6.2x | 57.9k | 0.0296 | 3.07 | 104x |
| `brms_car` | 6.14x | 30.6k | 0.023 | 3.27 | 143x |
| `oncobayes2_blrm_exnex_sa` | 6.11x | 25.3k | 0.066 | 12.5 | 190x |
| `brms_cumulative_cauchit` | 6x | 20.7k | 0.0237 | 2.56 | 108x |
| `brms_gp_by_approx` | 5.93x | 37.2k | 0.0374 | 5.02 | 134x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.88x | 17.3k | 0.0102 | 2.27 | 222x |
| `beeguts_guts_sd` | 5.81x | 18.9k | 3.22 | 23.2 | 7.22x |
| `aalto_lin` | 5.76x | 18.2k | 0.0117 | 2.04 | 174x |
| `aalto_lin_std` | 5.74x | 11k | 0.0109 | 2.28 | 209x |
| `brms_me2_nomecor` | 5.71x | 50.4k | 0.0424 | 3.41 | 80.5x |
| `brms_mixture` | 5.69x | 303k | 0.371 | 5.67 | 15.3x |
| `brms_re_gauss` | 5.66x | 29.1k | 0.018 | 3.46 | 192x |
| `seeds_centered_model` | 5.66x | 41.5k | 0.026 | 2.75 | 106x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.62x | 23.8k | 0.0775 | 2.61 | 33.7x |
| `brms_dist_sigma_re` | 5.58x | 29.4k | 0.0243 | 3.83 | 158x |
| `brms_re_slope` | 5.54x | 53.4k | 0.0372 | 5.88 | 158x |
| `election88_full` | 5.54x | 429k | 73.8 | 412 | 5.58x |
| `brms_arma` | 5.51x | 42.2k | 0.0432 | 3.37 | 78x |
| `brms_dist_sigma` | 5.49x | 10.7k | 0.0143 | 2.68 | 187x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.49x | 1.03M | 3.98 | 25.5 | 6.41x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.43x | 192k | 9.81 | 73.9 | 7.52x |
| `GLM_Binomial_model` | 5.42x | 13.3k | 0.013 | 2.3 | 177x |
| `brms_mv_shared_re` | 5.42x | 36.8k | 0.0371 | 6.17 | 166x |
| `brms_cox_cens` | 5.41x | 22.1k | 0.0243 | 4.03 | 166x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.4x | 163k | 8.47 | 65.6 | 7.74x |
| `brms_gr_by` | 5.39x | 33.2k | 0.022 | 3.85 | 175x |
| `ch15_m15_5` | 5.39x | 21.5k | 0.0154 | 2.23 | 145x |
| `ch15_m15_1` | 5.33x | 30.7k | 0.0199 | 2.21 | 111x |
| `brms_mmc` | 5.32x | 35.4k | 0.0385 | 6.06 | 158x |
| `brms_pois_re2` | 5.31x | 173k | 0.377 | 5.97 | 15.8x |
| `brms_hurdle_cumulative` | 5.3x | 11.2k | 0.0277 | 3.06 | 111x |
| `brms_acat_cs` | 5.27x | 18.3k | 0.638 | 7.1 | 11.1x |
| `brms_acat` | 5.22x | 12.2k | 0.366 | 4.57 | 12.5x |
| `brms_gauss_re` | 5.11x | 41.3k | 0.0491 | 3.95 | 80.3x |
| `ch15_m15_6` | 5.06x | 15.6k | 0.0121 | 1.92 | 159x |
| `ldaK2` | 4.95x | 19.8k | 0.458 | 4.77 | 10.4x |
| `brms_gr_student` | 4.92x | 52.2k | 0.0326 | 4.14 | 127x |
| `brms_mi_trunc_lb` | 4.91x | 37.9k | 0.0611 | 3.52 | 57.6x |
| `brms_hurdle_pois` | 4.9x | 10.4k | 0.0204 | 2.22 | 109x |
| `low_dim_gauss_mix` | 4.89x | 14k | 0.312 | 3.5 | 11.2x |
| `brms_gp_matern32` | 4.85x | 133k | 0.853 | 10.5 | 12.3x |
| `ch15_m15_2` | 4.85x | 32.4k | 0.0267 | 2.48 | 93.1x |
| `brms_cumulative_probit` | 4.84x | 13.7k | 0.0265 | 2.63 | 99.5x |
| `brms_ar` | 4.83x | 10.4k | 0.0182 | 3.12 | 172x |
| `ch13_m13_7` | 4.83x | 19.9k | 0.00776 | 1.18 | 152x |
| `brms_gev` | 4.82x | 12.2k | 0.0253 | 2.68 | 106x |
| `brms_index_mi` | 4.8x | 18.6k | 0.0186 | 3.08 | 165x |
| `seeds_model` | 4.79x | 38.4k | 0.0249 | 2.49 | 100x |
| `seeds_stanified_model` | 4.76x | 42.2k | 0.0247 | 2.41 | 97.5x |
| `brms_nlf` | 4.72x | 9.42k | 0.0155 | 2.82 | 183x |
| `dogs_log` | 4.71x | 12.1k | 0.145 | 2.73 | 18.8x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.7x | 34.3k | 0.204 | 13 | 63.9x |
| `brms_cox` | 4.69x | 30.6k | 0.0276 | 3.08 | 112x |
| `extra_hurdle_poisson` | 4.63x | 8.4k | 0.0098 | 1.47 | 150x |
| `hbayesdm_gng_m4` | 4.63x | 67.7k | 5.68 | 33.3 | 5.85x |
| `ch14_m14_1` | 4.62x | 37.6k | 0.0697 | 6.7 | 96.1x |
| `brms_re_bern` | 4.6x | 27.4k | 0.0193 | 3.54 | 183x |
| `brms_mixture_theta` | 4.58x | 80.4k | 0.163 | 4.07 | 25x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.58x | 44.4k | 0.999 | 6.45 | 6.45x |
| `ch11_m_pois` | 4.57x | 6.85k | 0.00848 | 1.4 | 165x |
| `GLMM1_model` | 4.56x | 32.8k | 0.254 | 3.33 | 13.1x |
| `brms_categorical_re` | 4.55x | 34.6k | 0.0699 | 4.63 | 66.3x |
| `brms_multinomial` | 4.52x | 12.9k | 0.0421 | 3.02 | 71.9x |
| `brms_me2` | 4.48x | 71.6k | 0.081 | 5.99 | 74x |
| `kilpisjarvi` | 4.42x | 1.12M | 0.187 | 2.34 | 12.5x |
| `logmesquite_logvolume` | 4.38x | 12.4k | 0.011 | 1.8 | 163x |
| `normal_mixture` | 4.38x | 7.96k | 0.167 | 2.03 | 12.1x |
| `ldaK5` | 4.25x | 1.76M | 2.53e+03 | 1.07e+04 | 4.23x |
| `ch09_m9_3` | 4.24x | 10.8k | 0.00892 | 1.41 | 158x |
| `brms_sar` | 4.24x | 10.9k | 0.0334 | 3 | 89.8x |
| `cm_exgaussian` | 4.2x | 14k | 0.141 | 3.26 | 23.2x |
| `brms_rate` | 4.18x | 7.8k | 0.0122 | 2.46 | 202x |
| `aalto_grp_prior_mean` | 4.12x | 19.3k | 0.0131 | 2.15 | 164x |
| `brms_sar_error` | 4.1x | 11.4k | 0.0363 | 3.06 | 84.2x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 583 | 2.37e+03 | 4.07x |
| `stanguide_copula` | 4.07x | 13.5k | 0.0946 | 4.19 | 44.3x |
| `eight_schools_centered` | 4.07x | 32.4k | 0.0125 | 1.92 | 154x |
| `brms_cens` | 4.02x | 10.8k | 0.0205 | 3.17 | 155x |
| `bayesdfa_dfa_gp` | 4.01x | 86.1k | 0.26 | 32.5 | 125x |
| `aalto_grp_aov` | 3.91x | 12.5k | 0.0112 | 2.03 | 181x |
| `radon_county` | 3.9x | 48.8k | 1.07 | 6 | 5.6x |
| `Mh_model` | 3.89x | 53.8k | 0.546 | 4.37 | 8x |
| `Mth_model` | 3.87x | 33.9k | 0.892 | 6.82 | 7.65x |
| `brms_ma` | 3.79x | 11.1k | 0.02 | 3.14 | 157x |
| `blr` | 3.79x | 32.4k | 0.0176 | 2.14 | 122x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.74x | 33.7k | 0.228 | 4.9 | 21.5x |
| `lsat_model` | 3.72x | 40.8k | 1.07 | 6.46 | 6.02x |
| `ch09_m9_2` | 3.72x | 46.7k | 0.00979 | 1.41 | 144x |
| `brms_hurdle_negbin` | 3.69x | 15.2k | 0.0504 | 2.39 | 47.4x |
| `ctsem_ctsm_post4_100` | 3.68x | 616k | 7.3e+03 | 2.71e+04 | 3.71x |
| `sir` | 3.65x | 127k | 8.98 | 35.5 | 3.95x |
| `bym2_offset_only` | 3.61x | 202k | 6.11 | 25.3 | 4.14x |
| `examplemodels_kidney` | 3.6x | 183k | 0.498 | 4.64 | 9.32x |
| `brms_mi_nhanes` | 3.59x | 312k | 0.179 | 4.16 | 23.3x |
| `brms_gp_by_gr` | 3.59x | 59.6k | 0.195 | 8.69 | 44.4x |
| `ch11_m11_9` | 3.59x | 5.08k | 0.0088 | 1.49 | 169x |
| `ch14_m14_7` | 3.56x | 143k | 1.37 | 13.4 | 9.75x |
| `dogs_nonhierarchical` | 3.55x | 56.4k | 0.717 | 8.86 | 12.4x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.55x | 1.45M | 2.45 | 11.2 | 4.57x |
| `hierarchical_gp` | 3.52x | 352k | 4.41 | 24.2 | 5.49x |
| `ch16_m16_4` | 3.52x | 35.3k | 0.0645 | 2.03 | 31.5x |
| `brms_gamma` | 3.5x | 9.45k | 0.0152 | 2.6 | 171x |
| `Mtbh_model` | 3.5x | 34.3k | 0.464 | 5.78 | 12.5x |
| `Survey_model` | 3.46x | 11.1k | 0.222 | 2.63 | 11.9x |
| `brms_shifted_lognormal` | 3.46x | 15.1k | 0.0185 | 2.79 | 151x |
| `accel_gp` | 3.45x | 1.5M | 3.97 | 18.4 | 4.64x |
| `bayesdfa_dfa` | 3.44x | 171k | 0.207 | 32.2 | 155x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.41x | 63.3k | 1.86 | 13.6 | 7.28x |
| `soil_incubation` | 3.4x | 203k | 2.78 | 11.8 | 4.25x |
| `brms_zoi_beta` | 3.4x | 12.1k | 0.0353 | 2.57 | 72.7x |
| `hmm_drive_1` | 3.39x | 39.6k | 1.83 | 10.1 | 5.52x |
| `brms_re_negbin` | 3.37x | 30.3k | 0.0358 | 3.68 | 103x |
| `aalto_grp_prior_mean_var` | 3.35x | 59.3k | 0.0254 | 3.03 | 119x |
| `brms_zi_beta` | 3.32x | 10.2k | 0.0318 | 2.53 | 79.5x |
| `stanguide_cjs_history` | 3.32x | 60.8k | 0.0182 | 1.86 | 102x |
| `brms_student` | 3.3x | 12.7k | 0.0165 | 2.71 | 164x |
| `brms_cens_interval` | 3.3x | 8.94k | 0.0228 | 2.61 | 114x |
| `brms_negbin_re` | 3.29x | 66.7k | 0.269 | 4.8 | 17.8x |
| `bmgarch_ccc` | 3.29x | 62.2k | 3.17 | 24.2 | 7.65x |
| `pilots` | 3.28x | 551k | 0.17 | 2.69 | 15.8x |
| `brms_pois_trunc_ub` | 3.27x | 21.9k | 0.185 | 2.88 | 15.6x |
| `aalto_binomb` | 3.24x | 5.61k | 0.0082 | 1.28 | 156x |
| `prophet` | 3.18x | 1.66M | 39.2 | 130 | 3.31x |
| `accel_splines` | 3.17x | 1.86M | 5.59 | 21.4 | 3.83x |
| `ch09_m9_1` | 3.17x | 11.3k | 0.0182 | 2.04 | 112x |
| `brms_unstr` | 3.15x | 46.4k | 0.11 | 6.76 | 61.5x |
| `cm_exwald` | 3.14x | 68k | 2.9 | 12.4 | 4.28x |
| `covid19imperial_v2` | 3.12x | 473k | 55.5 | 179 | 3.23x |
| `brms_poisson` | 3.11x | 9.85k | 0.0112 | 1.91 | 171x |
| `ch09_m9_1_chains4` | 3.1x | 11.3k | 0.0178 | 2.04 | 115x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.1x | 33.5k | 0.811 | 14.6 | 18x |
| `wells_dist` | 3.08x | 26.5k | 0.368 | 2.81 | 7.63x |
| `covid19imperial_v3` | 3.07x | 473k | 56.4 | 179 | 3.17x |
| `irt_2pl` | 3.05x | 61.4k | 0.732 | 5.14 | 7.02x |
| `hier_2pl` | 3.05x | 59.4k | 8.61 | 32.5 | 3.78x |
| `rmsb_ormcon_probit` | 3x | 31.9k | 1.95 | 15.3 | 7.83x |
| `lotka_volterra` | 3x | 75.1k | 1.51 | 7.7 | 5.1x |
| `ch15_m15_7` | 3x | 28k | 0.134 | 7.08 | 53x |
| `brms_cumulative` | 2.98x | 9.89k | 0.0823 | 2.82 | 34.3x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.98x | 887k | 2.3 | 9.85 | 4.29x |
| `ch14_m14_10` | 2.98x | 11.2k | 1.74 | 8.37 | 4.82x |
| `hmm_gaussian` | 2.94x | 63.9k | 6.34 | 22.4 | 3.54x |
| `cm_bisa` | 2.91x | 27.9k | 0.457 | 4.42 | 9.68x |
| `brms_mi_lognormal` | 2.89x | 14.8k | 0.022 | 3.47 | 158x |
| `GLMM_Poisson_model` | 2.89x | 75.6k | 0.0565 | 3.02 | 53.5x |
| `cm_lba2` | 2.88x | 140k | 7.32 | 24.8 | 3.39x |
| `cm_geg` | 2.86x | 54k | 1.24 | 6.43 | 5.21x |
| `surgical_model` | 2.86x | 22.2k | 0.0155 | 2.23 | 144x |
| `ch14_m14_11` | 2.83x | 12.7k | 3.07 | 11.7 | 3.81x |
| `rmsb_ormcon_logistic` | 2.82x | 30.8k | 1.61 | 14 | 8.73x |
| `brms_pois_trunc_both` | 2.82x | 21.9k | 0.262 | 3.28 | 12.5x |
| `ch14_m14_9` | 2.81x | 12.5k | 1.95 | 8.62 | 4.42x |
| `gp_pois_regr` | 2.81x | 396k | 0.418 | 6.21 | 14.9x |
| `nn_rbm1bJ10` | 2.81x | 2.03M | 144 | 410 | 2.84x |
| `iohmm_reg` | 2.8x | 462k | 57.8 | 166 | 2.88x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.79x | 51k | 0.0351 | 2.82 | 80.3x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.79x | 47.5k | 4.61 | 16.6 | 3.59x |
| `ch14_m14_8nc` | 2.76x | 263k | 0.36 | 5.98 | 16.6x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.76x | 27.9k | 0.156 | 3.84 | 24.6x |
| `ch11_m11_10` | 2.75x | 10.7k | 0.0118 | 2.24 | 191x |
| `cm_logstudent` | 2.74x | 2.02M | 19.3 | 56.2 | 2.9x |
| `rstanarm_glmer_bernoulli` | 2.73x | 57.3k | 0.413 | 15.4 | 37.4x |
| `diamonds` | 2.72x | 1.51M | 18.4 | 52.7 | 2.87x |
| `hmm_drive_0` | 2.69x | 24.5k | 1.28 | 7.41 | 5.79x |
| `hmm_example` | 2.68x | 25.1k | 0.272 | 3.86 | 14.2x |
| `ch13_m13_4nc` | 2.66x | 75.5k | 0.672 | 4.05 | 6.02x |
| `logistic_regression_rhs` | 2.65x | 137k | 5.4 | 18 | 3.34x |
| `examplemodels_stagnant2` | 2.63x | 56.7k | 0.0277 | 2.05 | 74x |
| `ch14_m14_3` | 2.63x | 65.2k | 0.552 | 6.67 | 12.1x |
| `aalto_lin_std_t` | 2.62x | 13k | 0.0136 | 2.53 | 185x |
| `hdbayes_lm_npp` | 2.62x | 88.7k | 0.0932 | 6.49 | 69.6x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.61x | 99.2k | 0.868 | 4.67 | 5.38x |
| `brms_frechet` | 2.61x | 33.2k | 0.0503 | 2.91 | 57.8x |
| `ch15_m15_3` | 2.61x | 7.74k | 0.0982 | 1.75 | 17.9x |
| `arma11` | 2.61x | 11.2k | 0.0347 | 1.97 | 56.7x |
| `brms_categorical` | 2.57x | 11k | 0.016 | 3.17 | 198x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.55x | 27.3k | 0.0525 | 2.35 | 44.9x |
| `ch15_m15_4` | 2.54x | 8.81k | 0.0936 | 1.74 | 18.6x |
| `brms_weibull` | 2.54x | 10.3k | 0.0223 | 2.76 | 123x |
| `GLM_Poisson_model` | 2.53x | 29.5k | 0.0226 | 2.31 | 102x |
| `2pl_latent_reg_irt` | 2.53x | 51.2k | 2.93 | 12.7 | 4.34x |
| `brms_negbin_fixed` | 2.52x | 19.4k | 0.0819 | 2.59 | 31.7x |
| `brms_gp_expquad` | 2.51x | 52.4k | 0.344 | 7.41 | 21.6x |
| `brms_mi` | 2.5x | 15.1k | 0.0171 | 2.72 | 159x |
| `cm_invgaussian` | 2.5x | 68.7k | 274 | 694 | 2.53x |
| `losscurve_sislob` | 2.49x | 21.3k | 0.0351 | 3.18 | 90.6x |
| `stanguide_changepoint` | 2.48x | 7.05k | 0.715 | 3.9 | 5.45x |
| `brms_cumulative_cs` | 2.46x | 22.3k | 0.582 | 5.02 | 8.62x |
| `brms_negbinomial` | 2.43x | 1.49M | 0.92 | 4.42 | 4.81x |
| `brms_weights_trunc` | 2.43x | 25.1k | 0.0866 | 2.65 | 30.6x |
| `hbayesdm_prl_rp` | 2.42x | 49.6k | 4.27 | 13.8 | 3.23x |
| `ch09_m9_4` | 2.39x | 1.55M | 0.212 | 1.92 | 9.1x |
| `bones_model` | 2.39x | 14.7k | 0.361 | 3.32 | 9.21x |
| `brms_cratio_cs` | 2.38x | 13.7k | 0.595 | 5 | 8.4x |
| `brms_sratio` | 2.37x | 10.4k | 0.339 | 3.23 | 9.55x |
| `brms_trunc` | 2.36x | 27.2k | 0.0918 | 2.59 | 28.2x |
| `Mb_model` | 2.36x | 11k | 0.257 | 2.82 | 10.9x |
| `brms_sratio_cs` | 2.35x | 20.4k | 0.893 | 5.95 | 6.66x |
| `ch11_m11_8` | 2.34x | 50.9k | 0.0207 | 1.89 | 91.5x |
| `cm_loggamma` | 2.34x | 226k | 5.36 | 15.8 | 2.95x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.33x | 87.8k | 1.9 | 17.4 | 9.16x |
| `cm_logweibull` | 2.33x | 90.4k | 1.39 | 6.3 | 4.55x |
| `cm_gamma` | 2.31x | 2.01M | 29.8 | 71.7 | 2.4x |
| `ch09_m9_5` | 2.3x | 398k | 0.0614 | 1.57 | 25.5x |
| `brms_cosy` | 2.3x | 14.7k | 0.0487 | 5.53 | 114x |
| `brms_ar_cov` | 2.29x | 11.2k | 0.0442 | 6.2 | 140x |
| `examplemodels_mr_ss` | 2.28x | 9.59k | 2.48 | 7.72 | 3.12x |
| `brms_dirichlet` | 2.28x | 12.6k | 0.0862 | 3.38 | 39.2x |
| `brms_exgaussian` | 2.28x | 25.1k | 0.0319 | 2.8 | 87.9x |
| `ch14_m14_2` | 2.28x | 135k | 1.43 | 9.84 | 6.88x |
| `brms_sratio_plain` | 2.27x | 15.4k | 0.507 | 3.72 | 7.34x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.27x | 244k | 0.742 | 4.29 | 5.78x |
| `cm_choco` | 2.26x | 15.1k | 0.54 | 4.81 | 8.9x |
| `ch13_m13_1` | 2.25x | 18.5k | 0.02 | 1.92 | 96.3x |
| `brms_cratio` | 2.25x | 10.4k | 0.339 | 3.16 | 9.34x |
| `ch13_m13_2` | 2.24x | 22.9k | 0.024 | 2.11 | 87.8x |
| `aalto_gpareto` | 2.22x | 9.37k | 0.0112 | 1.81 | 161x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.22x | 71.2k | 13.2 | 34.3 | 2.61x |
| `Rate_5_model` | 2.2x | 5.33k | 0.00851 | 1.38 | 163x |
| `gp_regr` | 2.2x | 8.82k | 0.0236 | 4.79 | 203x |
| `brms_skewnormal` | 2.18x | 15.5k | 0.0293 | 2.85 | 97.4x |
| `Rate_3_model` | 2.18x | 5.2k | 0.00802 | 1.28 | 160x |
| `cm_lnr` | 2.17x | 41.9k | 4.13 | 12.6 | 3.04x |
| `wells_interaction_model` | 2.16x | 32.1k | 0.327 | 2.71 | 8.29x |
| `brms_mv_norescor` | 2.16x | 11.6k | 0.0158 | 2.3 | 146x |
| `cm_lba1` | 2.15x | 145k | 6.33 | 17.1 | 2.7x |
| `one_comp_mm_elim_abs` | 2.15x | 18.9k | 4.09 | 11 | 2.69x |
| `wells_dae_model` | 2.13x | 24.2k | 0.247 | 2.56 | 10.3x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.042 | 2.42 | 57.5x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.12x | 11.2k | 0.12 | 2.37 | 19.8x |
| `ch13_m13_3` | 2.12x | 27.8k | 0.0303 | 2.02 | 66.6x |
| `cm_rdm` | 2.1x | 67.7k | 7.87 | 20.1 | 2.56x |
| `kronecker_gp` | 2.1x | 2M | 220 | 468 | 2.13x |
| `ch11_m11_7` | 2.08x | 7.03k | 0.00983 | 1.77 | 180x |
| `aalto_binom2` | 2.07x | 7.7k | 0.00883 | 1.39 | 157x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.07x | 30.9k | 0.339 | 4.25 | 12.5x |
| `brms_mv_subset` | 2.07x | 12.1k | 0.0159 | 2.3 | 145x |
| `brms_threading` | 2.05x | 11.8k | 0.0126 | 2.22 | 176x |
| `multinma_smoking_re` | 2.05x | 120k | 0.217 | 16.5 | 75.9x |
| `wells_dist100ars_model` | 2.04x | 19.1k | 0.187 | 2.4 | 12.8x |
| `cm_weibull` | 2.03x | 2.03M | 31.1 | 66.3 | 2.13x |
| `brms_bernoulli` | 2.02x | 8.63k | 0.0113 | 2.07 | 184x |
| `rstanarm_glmer_nb_count` | 2.01x | 221k | 1.17 | 17.7 | 15.2x |
| `garch11` | 2.01x | 23.3k | 0.107 | 2.08 | 19.5x |
| `brms_cumulative_cloglog` | 1.99x | 20.3k | 0.0435 | 2.53 | 58.2x |
| `wells_daae_c_model` | 1.98x | 17.6k | 0.203 | 2.58 | 12.7x |
| `cm_lognormal` | 1.97x | 68k | 2.7 | 8.63 | 3.19x |
| `wells_dist100_model` | 1.97x | 11.5k | 0.114 | 2.19 | 19.2x |
| `cm_invgamma` | 1.97x | 79k | 1.46 | 5.94 | 4.08x |
| `ch11_m11_5` | 1.97x | 29.3k | 0.229 | 2.48 | 10.8x |
| `brms_vonmises` | 1.95x | 730k | 0.587 | 3.63 | 6.18x |
| `brms_gp` | 1.94x | 47.3k | 0.626 | 7.19 | 11.5x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.94x | 42.6k | 0.495 | 9.46 | 19.1x |
| `dugongs_model` | 1.93x | 33.4k | 0.0284 | 2.01 | 71x |
| `cm_lnr_bench` | 1.93x | 40.1k | 8.56 | 20.4 | 2.39x |
| `wells_dae_c_model` | 1.93x | 16.5k | 0.18 | 2.51 | 14x |
| `brms_gaussian` | 1.93x | 10.9k | 0.0123 | 2.11 | 172x |
| `Rate_2_model` | 1.92x | 7.31k | 0.00966 | 1.42 | 147x |
| `brms_beta_binomial` | 1.92x | 10.4k | 0.0406 | 2.6 | 64x |
| `aalto_binom` | 1.92x | 5.11k | 0.00798 | 1.25 | 157x |
| `wells_dae_inter_model` | 1.91x | 12.8k | 0.158 | 2.45 | 15.6x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.9x | 21.6k | 2.47 | 7.19 | 2.91x |
| `ch11_m11_6` | 1.9x | 16.7k | 0.0174 | 1.98 | 114x |
| `Rate_1_model` | 1.89x | 4.69k | 0.00772 | 1.25 | 162x |
| `ch13_m13_4b` | 1.88x | 34.4k | 0.283 | 2.8 | 9.88x |
| `ch13_m13_4` | 1.86x | 34.4k | 0.29 | 2.92 | 10.1x |
| `brms_discrete_weibull` | 1.86x | 31.8k | 0.0789 | 2.41 | 30.6x |
| `ch11_m11_11` | 1.86x | 143k | 0.061 | 2.67 | 43.8x |
| `brms_beta` | 1.85x | 8.99k | 0.0267 | 2.74 | 103x |
| `ch13_m13_6` | 1.85x | 36.1k | 0.299 | 2.94 | 9.82x |
| `rstanarm_polr` | 1.84x | 15.2k | 0.0795 | 4.93 | 62x |
| `ch14_m14_8` | 1.83x | 204k | 0.386 | 4.38 | 11.3x |
| `examplemodels_ssm` | 1.77x | 186k | 0.0947 | 2.32 | 24.5x |
| `cm_betagate` | 1.75x | 11.8k | 0.39 | 3.71 | 9.5x |
| `cm_invweibull` | 1.75x | 87.1k | 1.89 | 6.4 | 3.38x |
| `Rate_4_model` | 1.75x | 8.3k | 0.00897 | 1.39 | 155x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.74x | 334k | 31.2 | 60.4 | 1.94x |
| `stanguide_ode_adjoint` | 1.7x | 23.4k | 3.74 | 9.7 | 2.59x |
| `ch13_m13_5` | 1.7x | 18.9k | 0.14 | 2.45 | 17.5x |
| `ch11_m11_4` | 1.69x | 16.5k | 0.123 | 2.16 | 17.6x |
| `ch12_m12_1` | 1.67x | 11.8k | 0.0201 | 2.21 | 110x |
| `aalto_bern` | 1.66x | 5.11k | 0.00936 | 1.44 | 154x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0563 | 3.14 | 55.8x |
| `hbayesdm_igt_pvl_delta` | 1.58x | 112k | 3.66 | 9.79 | 2.67x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `29bac5f80046ebd0` (2026-12-25).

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
With loop vectorization on, the median model's gradient is 3.53x faster in Stanli than in CmdStan, against 4.02x for default CmdStan. The speedup changes by more than 10% on 143 of 357 models: it shrinks on 135 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 34.5x | 8.24x |
| `brms_nonlinear` | 8.68x | 3.59x |
| `dogs` | 8.98x | 3.98x |
| `blr` | 3.79x | 1.79x |
| `ch14_m14_5` | 13.5x | 6.53x |
| `brms_nl_noloop` | 7.31x | 3.55x |
| `election88_full` | 5.54x | 2.74x |
| `logistic_regression_rhs` | 2.65x | 1.32x |
| `ch14_m14_4` | 9.72x | 5.13x |
| `ch14_m14_4x` | 9.79x | 5.18x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 9 models were timed again because the 1-minute load average was above 8, or because the slowest paired round took more than 1.25 times as long as the fastest. `aalto_grp_aov`, `aalto_grp_prior_mean`, `aalto_grp_prior_mean_var`, `aalto_lin`, `aalto_lin_std`, `aalto_lin_std_t`, `logearn_height` are from run `a0fdf6541e9d61af` (2026-12-25). `arma11`, `ch09_m9_3` are from run `44ef88c3b62ea7dd` (2026-12-25). The rerun was flagged again for `arma11`, `ch09_m9_3`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`f9de70f3ffa47c8b42065be3e1be24653a9d278a`<!--/gen-->; tracked differences and executable hashes in manifests |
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
