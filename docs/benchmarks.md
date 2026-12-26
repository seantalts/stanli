# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.91x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.70x<!--/gen-->).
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
| `ch12_m12_4` | 4.12e+03x | 18.6k | 0.0215 | 45.1 | 2.09e+03x |
| `aalto_poisson_hurdle` | 405x | 6.92k | 0.0176 | 2.31 | 131x |
| `ch12_m12_3` | 201x | 10.8k | 0.0141 | 1.6 | 113x |
| `ch12_m12_3_alt` | 177x | 11k | 0.0122 | 1.58 | 130x |
| `M0_model` | 131x | 7.46k | 0.012 | 1.71 | 142x |
| `examplemodels_dlm_nile` | 78.1x | 10.1k | 0.0302 | 9.95 | 329x |
| `Mt_model` | 60x | 11k | 0.0187 | 2.68 | 143x |
| `nes_logit_model` | 58.9x | 17.8k | 0.00902 | 2.06 | 229x |
| `radon_pooled` | 33.7x | 9.33k | 0.113 | 4.72 | 41.8x |
| `aalto_poisson_simple` | 31.2x | 5.02k | 0.0115 | 1.56 | 136x |
| `arK` | 30.6x | 59.1k | 0.0341 | 2.53 | 74.4x |
| `brms_com_poisson` | 28.4x | 42.5k | 0.058 | 3.65 | 63x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.7x | 19k | 3.26 | 95.8 | 29.4x |
| `gpcm_latent_reg_irt` | 22.6x | 69k | 5.25 | 105 | 20x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0561 | 2.04 | 36.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.2 | 49.2 | 22.3x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.4x | 100k | 2.85 | 63.3 | 22.2x |
| `ch12_m12_7` | 19.2x | 48.6k | 6.82 | 133 | 19.5x |
| `ch12_m12_6` | 18.7x | 111k | 17.8 | 314 | 17.6x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.55 | 30 | 19.4x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.5x | 50.6k | 1.28 | 25 | 19.5x |
| `ch12_m12_5` | 18.4x | 37.4k | 5.57 | 104 | 18.7x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.3x | 81.2k | 2.08 | 39.3 | 18.9x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.1x | 28.5k | 13.8 | 258 | 18.7x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.1x | 52.9k | 1.35 | 25.8 | 19.1x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.5x | 102k | 2.61 | 47.5 | 18.2x |
| `brms_zi_asymlaplace` | 17.4x | 28.3k | 0.0201 | 2.54 | 127x |
| `ctsem_ctsm` | 17x | 1.08M | 132 | 2.34e+03 | 17.8x |
| `ctsem_ctsm_400` | 17x | 1.89M | 2.23e+03 | 3.79e+04 | 17x |
| `brms_asymlaplace` | 15.5x | 23.4k | 0.0149 | 2.45 | 165x |
| `logearn_interaction_z` | 15.3x | 22k | 0.0483 | 2.51 | 51.9x |
| `logearn_interaction` | 15.1x | 322k | 0.582 | 10.4 | 17.8x |
| `grsm_latent_reg_irt` | 14.9x | 63.1k | 3.54 | 56.7 | 16x |
| `brms_custom_vreal` | 14.6x | 10.2k | 0.0112 | 2.34 | 209x |
| `ch16_m16_1` | 14.1x | 301k | 0.6 | 10.3 | 17.1x |
| `ch14_m14_6x` | 13.7x | 21.6k | 0.19 | 8.53 | 45x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.5x | 68.5k | 1.55 | 22.6 | 14.6x |
| `ch14_m14_6` | 13.4x | 21.6k | 0.19 | 8.48 | 44.6x |
| `logearn_height_male` | 13.4x | 189k | 0.281 | 5.35 | 19x |
| `ch14_m14_5` | 13.3x | 12k | 0.0191 | 1.88 | 98.6x |
| `logearn_logheight_male` | 13.2x | 715k | 1.08 | 15.6 | 14.4x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.1x | 47.3k | 1.08 | 15.6 | 14.5x |
| `rbioacc_odetk` | 12.5x | 20.4k | 0.428 | 10.5 | 24.5x |
| `cm_betadiscrete` | 12.5x | 9.91k | 1.85 | 26.4 | 14.3x |
| `hbayesdm_dd_hyperbolic` | 12.4x | 54.2k | 1.03 | 14.9 | 14.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.3 | 30.1 | 13.1x |
| `multi_occupancy` | 12.2x | 98.9k | 0.549 | 11.1 | 20.3x |
| `dogs` | 12.2x | 20.7k | 0.133 | 4.06 | 30.5x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 4.94 | 61.8 | 12.5x |
| `brms_hurdle_lognormal` | 11.7x | 12.5k | 0.016 | 2.42 | 152x |
| `ch09_m5_8s` | 11.1x | 1.37M | 0.281 | 4.81 | 17.1x |
| `brms_logistic_normal` | 10.9x | 13.6k | 0.0383 | 5.57 | 146x |
| `ch09_m5_8s2` | 10.8x | 1.11M | 0.24 | 4.24 | 17.7x |
| `nes` | 10.6x | 90.8k | 0.656 | 8.73 | 13.3x |
| `kidscore_interaction_z` | 10.6x | 24k | 0.0299 | 2.08 | 69.6x |
| `kidscore_interaction_c` | 10.6x | 15.2k | 0.0219 | 1.94 | 88.6x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0244 | 1.95 | 79.8x |
| `kidscore_mom_work` | 10.2x | 40.5k | 0.0444 | 2.07 | 46.7x |
| `kidscore_interaction` | 10.2x | 178k | 0.172 | 3.47 | 20.2x |
| `brms_mv_rescor` | 10.2x | 13.3k | 0.0238 | 5.25 | 221x |
| `walker_rw1_model` | 10.2x | 16.9k | 0.16 | 6.04 | 37.8x |
| `ch14_m14_4x` | 9.76x | 9.05k | 0.0171 | 1.76 | 103x |
| `ch14_m14_4` | 9.72x | 9.05k | 0.0161 | 1.76 | 109x |
| `logearn_height` | 9.5x | 138k | 0.167 | 3.13 | 18.7x |
| `log10earn_height` | 9.28x | 143k | 0.172 | 3.13 | 18.2x |
| `earn_height` | 9.21x | 150k | 0.188 | 3.37 | 17.9x |
| `brms_se` | 9.2x | 7.2k | 0.00984 | 2.33 | 237x |
| `rats_model` | 9.1x | 54.5k | 0.0421 | 2.14 | 50.8x |
| `brms_fcor` | 9.07x | 9.87k | 0.0248 | 3.93 | 159x |
| `rstanarm_glm_gaussian` | 8.94x | 14.9k | 0.0306 | 23.6 | 770x |
| `brms_nonlinear` | 8.75x | 10.9k | 0.0128 | 2.74 | 214x |
| `kidscore_momhsiq` | 8.67x | 90.5k | 0.0753 | 2.32 | 30.8x |
| `cm_ddm` | 8.6x | 44.5k | 314 | 2.71e+03 | 8.63x |
| `normal_mixture_k` | 8.58x | 243k | 11 | 96.8 | 8.77x |
| `brms_zi_poisson` | 8.53x | 11.5k | 0.0253 | 2.2 | 87x |
| `examplemodels_arch1` | 8.39x | 13.8k | 0.0167 | 1.34 | 79.8x |
| `brms_weights` | 8.27x | 9.98k | 0.0123 | 2.33 | 189x |
| `brms_binomial` | 8.25x | 7.52k | 0.0117 | 2.42 | 208x |
| `logmesquite_logvas` | 8.08x | 92.3k | 0.0313 | 2.36 | 75.2x |
| `logmesquite_logvash` | 8.03x | 93.7k | 0.0282 | 2.3 | 81.4x |
| `mesquite` | 8.02x | 160k | 0.0472 | 2.18 | 46.1x |
| `logmesquite` | 7.94x | 56.4k | 0.0224 | 2.02 | 90.3x |
| `brms_mo_simo_prior` | 7.89x | 21.3k | 0.0173 | 2.88 | 167x |
| `brms_mono` | 7.85x | 20.4k | 0.0171 | 2.85 | 166x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.74x | 8.49k | 0.0109 | 2.54 | 234x |
| `brms_car_icar` | 7.69x | 1.7M | 0.388 | 6.16 | 15.9x |
| `hdbayes_pwe_npp` | 7.59x | 28.1k | 0.0469 | 3.78 | 80.6x |
| `brms_car_esicar` | 7.44x | 28.9k | 0.0191 | 3.4 | 178x |
| `brms_nl_noloop` | 7.39x | 52.6k | 0.0239 | 2.87 | 120x |
| `brms_gp_approx` | 7.35x | 34k | 0.0207 | 4.15 | 200x |
| `examplemodels_ms` | 7.31x | 27.4k | 19 | 78.4 | 4.13x |
| `sesame_one_pred_a` | 7.22x | 15.5k | 0.0124 | 1.61 | 130x |
| `ch13_m13_7nc` | 7.2x | 7.88k | 0.00797 | 1.21 | 152x |
| `brms_spline_s` | 7.14x | 37.6k | 0.0199 | 3.36 | 169x |
| `brms_hurdle_gamma` | 7.05x | 13.3k | 0.0188 | 2.42 | 129x |
| `brms_pois_re` | 7.04x | 192k | 0.204 | 4.99 | 24.5x |
| `brms_pois_fixed` | 7x | 24k | 0.0181 | 2.16 | 119x |
| `logmesquite_logva` | 6.99x | 58.7k | 0.0175 | 2.02 | 116x |
| `multinma_ndmm_mspline` | 6.93x | 35.4k | 0.173 | 27.7 | 160x |
| `brms_spline_t2` | 6.85x | 38.1k | 0.0293 | 3.89 | 133x |
| `ch15_m15_8` | 6.83x | 10.7k | 0.0245 | 1.84 | 75.2x |
| `brms_s_by` | 6.8x | 70.7k | 0.0656 | 5.09 | 77.6x |
| `mlumr_survival_relaxed` | 6.8x | 96.9k | 1.96 | 18.8 | 9.61x |
| `brms_lognormal` | 6.78x | 8.28k | 0.0114 | 2.55 | 223x |
| `brms_wiener` | 6.74x | 14.7k | 0.0667 | 2.86 | 42.8x |
| `bmgarch_bekk_arma` | 6.69x | 414k | 28.6 | 206 | 7.21x |
| `brms_s_cc` | 6.66x | 30.5k | 0.0224 | 3.19 | 143x |
| `ch15_m15_9` | 6.65x | 11.3k | 0.0261 | 2.01 | 77x |
| `kidscore_momiq` | 6.64x | 60.1k | 0.0446 | 1.87 | 41.9x |
| `brms_zi_binomial` | 6.6x | 10.2k | 0.0178 | 2.24 | 126x |
| `brms_invgaussian` | 6.6x | 16.3k | 0.0141 | 2.55 | 181x |
| `brms_pois_re2` | 6.59x | 173k | 0.309 | 5.99 | 19.4x |
| `brms_re_pois` | 6.43x | 30k | 0.0175 | 3.4 | 194x |
| `examplemodels_sur` | 6.36x | 30.2k | 0.117 | 4.82 | 41.3x |
| `brms_mm` | 6.27x | 26.6k | 0.0191 | 3.57 | 187x |
| `kidscore_momhs` | 6.27x | 24.8k | 0.0231 | 1.73 | 74.9x |
| `brms_t2_by` | 6.24x | 36.4k | 0.0469 | 4.89 | 104x |
| `brms_zi_negbin` | 6.21x | 20.5k | 0.0355 | 2.37 | 66.8x |
| `brms_car` | 6.21x | 30.6k | 0.0217 | 3.27 | 151x |
| `brms_mm_weights` | 6.21x | 27.8k | 0.0194 | 3.57 | 184x |
| `brms_me` | 6.2x | 57.9k | 0.0291 | 3.07 | 105x |
| `walker_rw1_model_naive` | 6.18x | 453k | 1.27 | 11.2 | 8.81x |
| `oncobayes2_blrm_exnex_sa` | 6.07x | 25.3k | 0.0419 | 12.5 | 298x |
| `beeguts_guts_sd` | 5.99x | 18.9k | 3.21 | 23.6 | 7.35x |
| `brms_cumulative_cauchit` | 5.99x | 20.7k | 0.0227 | 2.56 | 113x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.99x | 17.3k | 0.00924 | 2.27 | 245x |
| `brms_re_slope` | 5.89x | 53.4k | 0.0343 | 5.88 | 172x |
| `brms_gp_by_approx` | 5.89x | 37.2k | 0.0342 | 5.01 | 146x |
| `aalto_lin_std` | 5.82x | 11k | 0.00939 | 2.28 | 243x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.77x | 23.8k | 0.0742 | 2.61 | 35.1x |
| `brms_mmc` | 5.74x | 35.4k | 0.036 | 6.06 | 168x |
| `brms_dist_sigma` | 5.74x | 10.7k | 0.0135 | 2.68 | 199x |
| `brms_dist_sigma_re` | 5.73x | 29.4k | 0.0241 | 3.83 | 159x |
| `ch09_mp` | 5.72x | 38.9k | 0.00872 | 1.16 | 133x |
| `seeds_centered_model` | 5.71x | 41.5k | 0.0239 | 2.75 | 115x |
| `brms_mixture` | 5.69x | 303k | 0.371 | 5.71 | 15.4x |
| `brms_mv_shared_re` | 5.66x | 36.8k | 0.0349 | 6.17 | 177x |
| `aalto_lin` | 5.62x | 18.2k | 0.0103 | 2.04 | 199x |
| `brms_re_gauss` | 5.6x | 29.1k | 0.018 | 3.46 | 192x |
| `election88_full` | 5.59x | 429k | 73.8 | 418 | 5.66x |
| `brms_me2_nomecor` | 5.57x | 50.4k | 0.0412 | 3.41 | 82.8x |
| `GLM_Binomial_model` | 5.54x | 13.3k | 0.0121 | 2.3 | 189x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.52x | 1.03M | 3.95 | 25.7 | 6.51x |
| `brms_gr_by` | 5.52x | 33.2k | 0.0203 | 3.85 | 189x |
| `brms_cox_cens` | 5.48x | 22.1k | 0.0231 | 4.03 | 175x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.48x | 163k | 8.41 | 66.1 | 7.86x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.45x | 192k | 10 | 75 | 7.5x |
| `brms_gauss_re` | 5.44x | 41.3k | 0.0451 | 3.95 | 87.4x |
| `ch15_m15_1` | 5.43x | 30.7k | 0.0183 | 2.21 | 121x |
| `ch15_m15_5` | 5.38x | 21.5k | 0.0147 | 2.23 | 151x |
| `brms_arma` | 5.35x | 42.2k | 0.042 | 3.36 | 80.1x |
| `dogs_log` | 5.27x | 12.1k | 0.116 | 2.73 | 23.6x |
| `brms_mixture_theta` | 5.22x | 80.4k | 0.144 | 4.07 | 28.2x |
| `brms_hurdle_cumulative` | 5.22x | 11.2k | 0.0267 | 3.06 | 114x |
| `brms_acat` | 5.21x | 12.2k | 0.354 | 4.51 | 12.8x |
| `ch15_m15_6` | 5.11x | 15.6k | 0.0116 | 1.92 | 166x |
| `brms_index_mi` | 5.09x | 18.6k | 0.0179 | 3.09 | 172x |
| `brms_acat_cs` | 5.09x | 18.3k | 0.64 | 7.07 | 11x |
| `brms_gev` | 4.97x | 12.2k | 0.0234 | 2.68 | 115x |
| `seeds_model` | 4.95x | 38.4k | 0.0232 | 2.5 | 108x |
| `brms_ar` | 4.94x | 10.4k | 0.0166 | 3.12 | 188x |
| `brms_mi_trunc_lb` | 4.91x | 37.9k | 0.062 | 3.52 | 56.7x |
| `low_dim_gauss_mix` | 4.9x | 14k | 0.309 | 3.49 | 11.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.88x | 34.3k | 0.184 | 13.1 | 70.8x |
| `brms_gr_student` | 4.87x | 52.2k | 0.031 | 4.14 | 133x |
| `brms_cumulative_probit` | 4.86x | 13.7k | 0.0238 | 2.63 | 110x |
| `brms_hurdle_pois` | 4.86x | 10.4k | 0.0203 | 2.22 | 109x |
| `ch15_m15_2` | 4.84x | 32.4k | 0.0301 | 2.49 | 82.5x |
| `brms_gp_matern32` | 4.84x | 133k | 0.812 | 10.3 | 12.7x |
| `brms_cox` | 4.8x | 30.6k | 0.0278 | 3.08 | 111x |
| `seeds_stanified_model` | 4.76x | 42.2k | 0.0239 | 2.41 | 101x |
| `ch13_m13_7` | 4.75x | 19.9k | 0.00819 | 1.18 | 144x |
| `ldaK2` | 4.75x | 19.8k | 0.469 | 4.75 | 10.1x |
| `ch11_m_pois` | 4.68x | 6.85k | 0.00886 | 1.4 | 158x |
| `brms_multinomial` | 4.68x | 12.9k | 0.0396 | 3.03 | 76.5x |
| `hbayesdm_gng_m4` | 4.63x | 67.7k | 5.6 | 32.8 | 5.85x |
| `brms_nlf` | 4.58x | 9.42k | 0.0155 | 2.82 | 182x |
| `ch14_m14_1` | 4.57x | 37.6k | 0.0695 | 6.71 | 96.5x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.56x | 44.4k | 1.01 | 6.44 | 6.4x |
| `extra_hurdle_poisson` | 4.54x | 8.4k | 0.0101 | 1.47 | 146x |
| `GLMM1_model` | 4.53x | 32.8k | 0.248 | 3.3 | 13.3x |
| `brms_categorical_re` | 4.53x | 34.6k | 0.0689 | 4.62 | 67.1x |
| `kilpisjarvi` | 4.52x | 1.12M | 0.192 | 2.36 | 12.3x |
| `brms_re_bern` | 4.49x | 27.4k | 0.0199 | 3.54 | 178x |
| `brms_me2` | 4.49x | 71.6k | 0.0797 | 5.99 | 75.1x |
| `logmesquite_logvolume` | 4.4x | 12.4k | 0.00989 | 1.8 | 182x |
| `normal_mixture` | 4.32x | 7.96k | 0.178 | 2.03 | 11.4x |
| `brms_sar` | 4.32x | 10.9k | 0.0325 | 3 | 92.5x |
| `stanguide_copula` | 4.21x | 13.5k | 0.0881 | 4.18 | 47.5x |
| `aalto_grp_prior_mean` | 4.16x | 19.3k | 0.0106 | 2.14 | 203x |
| `ldaK5` | 4.13x | 1.76M | 2.61e+03 | 1.07e+04 | 4.12x |
| `brms_cens` | 4.13x | 10.8k | 0.0187 | 3.17 | 169x |
| `brms_rate` | 4.1x | 7.8k | 0.0118 | 2.46 | 208x |
| `brms_sar_error` | 4.1x | 11.4k | 0.0348 | 3.06 | 87.8x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 588 | 2.38e+03 | 4.05x |
| `cm_exgaussian` | 4.05x | 14k | 0.142 | 3.25 | 22.9x |
| `eight_schools_centered` | 4.05x | 32.4k | 0.0115 | 1.92 | 168x |
| `aalto_grp_aov` | 3.98x | 12.5k | 0.00997 | 2.03 | 204x |
| `Mh_model` | 3.94x | 53.8k | 0.539 | 4.36 | 8.09x |
| `rstanarm_glmer_bernoulli` | 3.94x | 57.3k | 0.284 | 15.4 | 54.5x |
| `radon_county` | 3.93x | 48.8k | 1.25 | 6 | 4.81x |
| `Mth_model` | 3.91x | 33.9k | 0.887 | 6.83 | 7.7x |
| `blr` | 3.9x | 32.4k | 0.017 | 2.14 | 126x |
| `bayesdfa_dfa_gp` | 3.9x | 86.1k | 0.238 | 32.5 | 136x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.9x | 33.7k | 0.223 | 4.91 | 22x |
| `brms_ma` | 3.84x | 11.1k | 0.0187 | 3.14 | 168x |
| `ctsem_ctsm_post4_100` | 3.74x | 616k | 7.32e+03 | 2.75e+04 | 3.76x |
| `lsat_model` | 3.69x | 40.8k | 1.09 | 6.53 | 6.01x |
| `ch11_m11_9` | 3.67x | 5.08k | 0.00836 | 1.49 | 178x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.67x | 1.45M | 2.41 | 11.3 | 4.68x |
| `brms_hurdle_negbin` | 3.66x | 15.2k | 0.0497 | 2.39 | 48x |
| `bym2_offset_only` | 3.65x | 202k | 6.03 | 25.1 | 4.16x |
| `ch09_m9_2` | 3.64x | 46.7k | 0.00995 | 1.41 | 142x |
| `sir` | 3.61x | 127k | 9.32 | 36.8 | 3.95x |
| `brms_mi_nhanes` | 3.61x | 312k | 0.178 | 4.17 | 23.5x |
| `brms_gp_by_gr` | 3.59x | 59.6k | 0.184 | 8.66 | 47x |
| `Mtbh_model` | 3.57x | 34.3k | 0.46 | 5.81 | 12.6x |
| `hierarchical_gp` | 3.56x | 352k | 4.36 | 24.2 | 5.55x |
| `examplemodels_kidney` | 3.54x | 183k | 0.503 | 4.63 | 9.21x |
| `ch14_m14_7` | 3.54x | 143k | 1.39 | 13.4 | 9.69x |
| `bayesdfa_dfa` | 3.5x | 171k | 0.186 | 32.2 | 173x |
| `dogs_nonhierarchical` | 3.5x | 56.4k | 0.724 | 8.86 | 12.2x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.49x | 63.3k | 1.86 | 13.8 | 7.42x |
| `brms_gamma` | 3.48x | 9.45k | 0.0143 | 2.6 | 182x |
| `accel_gp` | 3.47x | 1.5M | 4.02 | 18.8 | 4.67x |
| `Survey_model` | 3.47x | 11.1k | 0.225 | 2.65 | 11.8x |
| `brms_zoi_beta` | 3.43x | 12.1k | 0.0353 | 2.57 | 72.7x |
| `soil_incubation` | 3.42x | 203k | 2.79 | 11.7 | 4.19x |
| `brms_negbin_re` | 3.38x | 66.7k | 0.267 | 4.8 | 18x |
| `brms_re_negbin` | 3.38x | 30.3k | 0.035 | 3.68 | 105x |
| `ch09_m9_3` | 3.37x | 10.8k | 0.00889 | 1.41 | 158x |
| `aalto_grp_prior_mean_var` | 3.37x | 59.3k | 0.023 | 3.03 | 132x |
| `brms_zi_beta` | 3.36x | 10.2k | 0.0313 | 2.53 | 80.7x |
| `pilots` | 3.34x | 551k | 0.166 | 2.69 | 16.2x |
| `brms_shifted_lognormal` | 3.33x | 15.1k | 0.0175 | 2.79 | 160x |
| `ch16_m16_4` | 3.32x | 35.3k | 0.065 | 2.03 | 31.2x |
| `bmgarch_ccc` | 3.31x | 62.2k | 3.04 | 23.9 | 7.84x |
| `brms_student` | 3.29x | 12.7k | 0.0177 | 2.71 | 153x |
| `aalto_binomb` | 3.27x | 5.61k | 0.00773 | 1.28 | 166x |
| `hmm_drive_1` | 3.27x | 39.6k | 1.87 | 10 | 5.36x |
| `brms_cens_interval` | 3.26x | 8.94k | 0.0218 | 2.61 | 120x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.24x | 244k | 0.527 | 4.31 | 8.18x |
| `prophet` | 3.24x | 1.66M | 39.9 | 131 | 3.28x |
| `stanguide_cjs_history` | 3.23x | 60.8k | 0.0151 | 1.86 | 123x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.21x | 33.5k | 0.775 | 14.6 | 18.8x |
| `ch09_m9_1_chains4` | 3.21x | 11.3k | 0.0189 | 2.04 | 108x |
| `cm_exwald` | 3.19x | 68k | 2.88 | 12.5 | 4.36x |
| `accel_splines` | 3.18x | 1.86M | 5.65 | 21.7 | 3.84x |
| `ch09_m9_1` | 3.15x | 11.3k | 0.0178 | 2.04 | 114x |
| `brms_poisson` | 3.12x | 9.85k | 0.0115 | 1.91 | 167x |
| `lotka_volterra` | 3.12x | 75.1k | 1.5 | 7.82 | 5.21x |
| `brms_pois_trunc_ub` | 3.1x | 21.9k | 0.197 | 2.9 | 14.7x |
| `brms_unstr` | 3.1x | 46.4k | 0.115 | 6.77 | 58.7x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.08x | 887k | 2.26 | 9.9 | 4.39x |
| `irt_2pl` | 3.08x | 61.4k | 0.775 | 5.23 | 6.75x |
| `hier_2pl` | 3.06x | 59.4k | 8.47 | 32.3 | 3.81x |
| `covid19imperial_v3` | 3.06x | 473k | 56 | 178 | 3.17x |
| `covid19imperial_v2` | 3.04x | 473k | 56.6 | 178 | 3.15x |
| `wells_dist` | 3.04x | 26.5k | 0.371 | 2.8 | 7.54x |
| `rmsb_ormcon_probit` | 3x | 31.9k | 1.98 | 15.3 | 7.74x |
| `ch14_m14_10` | 3x | 11.2k | 1.76 | 8.43 | 4.8x |
| `hmm_gaussian` | 2.97x | 63.9k | 6.28 | 22.4 | 3.56x |
| `cm_bisa` | 2.97x | 27.9k | 0.449 | 4.43 | 9.87x |
| `ch15_m15_7` | 2.95x | 28k | 0.136 | 7.08 | 51.9x |
| `cm_geg` | 2.94x | 54k | 1.22 | 6.49 | 5.31x |
| `brms_cumulative` | 2.92x | 9.89k | 0.0826 | 2.82 | 34.1x |
| `GLMM_Poisson_model` | 2.9x | 75.6k | 0.0543 | 3.02 | 55.7x |
| `ch14_m14_8nc` | 2.9x | 263k | 0.349 | 5.99 | 17.2x |
| `surgical_model` | 2.89x | 22.2k | 0.0146 | 2.23 | 152x |
| `brms_mi_lognormal` | 2.89x | 14.8k | 0.0197 | 3.47 | 177x |
| `ch14_m14_9` | 2.86x | 12.5k | 1.93 | 8.66 | 4.48x |
| `rmsb_ormcon_logistic` | 2.84x | 30.8k | 1.6 | 14.1 | 8.8x |
| `nn_rbm1bJ10` | 2.83x | 2.03M | 141 | 405 | 2.86x |
| `cm_lba2` | 2.81x | 140k | 7.2 | 24.2 | 3.36x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.8x | 51k | 0.0338 | 2.82 | 83.3x |
| `brms_categorical` | 2.79x | 11k | 0.0143 | 3.17 | 221x |
| `ch14_m14_11` | 2.79x | 12.7k | 3.07 | 11.6 | 3.78x |
| `gp_pois_regr` | 2.79x | 396k | 0.42 | 6.2 | 14.8x |
| `iohmm_reg` | 2.78x | 462k | 58.6 | 167 | 2.85x |
| `ch11_m11_10` | 2.78x | 10.7k | 0.0119 | 2.24 | 188x |
| `cm_logstudent` | 2.75x | 2.02M | 19.3 | 56 | 2.9x |
| `diamonds` | 2.72x | 1.51M | 18.5 | 53 | 2.86x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.71x | 27.9k | 0.157 | 3.84 | 24.4x |
| `logistic_regression_rhs` | 2.71x | 137k | 5.44 | 18.5 | 3.4x |
| `hmm_drive_0` | 2.7x | 24.5k | 1.31 | 7.46 | 5.69x |
| `brms_pois_trunc_both` | 2.7x | 21.9k | 0.276 | 3.27 | 11.9x |
| `aalto_lin_std_t` | 2.67x | 13k | 0.012 | 2.53 | 210x |
| `ch13_m13_4nc` | 2.67x | 75.5k | 0.678 | 4.07 | 6.01x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.66x | 99.2k | 0.86 | 4.65 | 5.41x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.65x | 27.3k | 0.0529 | 2.36 | 44.6x |
| `hmm_example` | 2.64x | 25.1k | 0.275 | 3.86 | 14x |
| `examplemodels_stagnant2` | 2.63x | 56.7k | 0.0269 | 2.05 | 76.2x |
| `ch15_m15_3` | 2.62x | 7.74k | 0.0993 | 1.76 | 17.7x |
| `hdbayes_lm_npp` | 2.62x | 88.7k | 0.0934 | 6.49 | 69.4x |
| `ch14_m14_3` | 2.61x | 65.2k | 0.553 | 6.67 | 12.1x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.57x | 47.5k | 5.03 | 16.4 | 3.25x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.87 | 12.7 | 4.42x |
| `GLM_Poisson_model` | 2.56x | 29.5k | 0.0205 | 2.31 | 113x |
| `losscurve_sislob` | 2.55x | 21.3k | 0.0306 | 3.18 | 104x |
| `brms_frechet` | 2.55x | 33.2k | 0.0486 | 2.9 | 59.6x |
| `arma11` | 2.54x | 11.2k | 0.0362 | 1.96 | 54.3x |
| `stanguide_changepoint` | 2.53x | 7.05k | 0.716 | 3.92 | 5.48x |
| `ch15_m15_4` | 2.53x | 8.81k | 0.0929 | 1.74 | 18.7x |
| `dugongs_model` | 2.53x | 33.4k | 0.0229 | 2.01 | 88x |
| `cm_invgaussian` | 2.51x | 68.7k | 277 | 699 | 2.53x |
| `brms_cumulative_cs` | 2.51x | 22.3k | 0.56 | 4.99 | 8.93x |
| `cm_logweibull` | 2.5x | 90.4k | 1.39 | 6.53 | 4.7x |
| `cm_loggamma` | 2.5x | 226k | 5.08 | 15.9 | 3.14x |
| `brms_negbin_fixed` | 2.49x | 19.4k | 0.0822 | 2.59 | 31.5x |
| `brms_gp_expquad` | 2.48x | 52.4k | 0.326 | 7.37 | 22.6x |
| `brms_weibull` | 2.47x | 10.3k | 0.022 | 2.76 | 125x |
| `brms_mi` | 2.46x | 15.1k | 0.0161 | 2.72 | 169x |
| `brms_sratio_cs` | 2.45x | 20.4k | 0.867 | 5.97 | 6.88x |
| `brms_cratio_cs` | 2.44x | 13.7k | 0.584 | 5 | 8.56x |
| `bones_model` | 2.4x | 14.7k | 0.336 | 3.28 | 9.77x |
| `brms_sratio` | 2.4x | 10.4k | 0.336 | 3.23 | 9.59x |
| `Mb_model` | 2.4x | 11k | 0.261 | 2.83 | 10.9x |
| `ch09_m9_4` | 2.4x | 1.55M | 0.211 | 1.93 | 9.13x |
| `brms_negbinomial` | 2.4x | 1.49M | 0.935 | 4.44 | 4.75x |
| `brms_weights_trunc` | 2.39x | 25.1k | 0.0859 | 2.64 | 30.8x |
| `brms_trunc` | 2.37x | 27.2k | 0.0904 | 2.59 | 28.7x |
| `hbayesdm_prl_rp` | 2.37x | 49.6k | 4.44 | 14 | 3.16x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.35x | 87.8k | 1.88 | 17.5 | 9.27x |
| `brms_cosy` | 2.34x | 14.7k | 0.0491 | 5.53 | 113x |
| `ch09_m9_5` | 2.33x | 398k | 0.0602 | 1.57 | 26x |
| `one_comp_mm_elim_abs` | 2.33x | 18.9k | 3.89 | 11.2 | 2.88x |
| `ch13_m13_1` | 2.32x | 18.5k | 0.0203 | 1.93 | 94.8x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.0845 | 3.38 | 40x |
| `brms_exgaussian` | 2.31x | 25.1k | 0.0319 | 2.8 | 87.8x |
| `ch11_m11_8` | 2.3x | 50.9k | 0.0215 | 1.89 | 88.1x |
| `brms_cratio` | 2.29x | 10.4k | 0.335 | 3.17 | 9.45x |
| `ch13_m13_2` | 2.28x | 22.9k | 0.0242 | 2.11 | 87x |
| `cm_gamma` | 2.28x | 2.01M | 30.4 | 71.3 | 2.35x |
| `ch14_m14_2` | 2.28x | 135k | 1.44 | 9.85 | 6.85x |
| `brms_ar_cov` | 2.28x | 11.2k | 0.0423 | 6.2 | 147x |
| `Rate_3_model` | 2.26x | 5.2k | 0.00832 | 1.28 | 154x |
| `examplemodels_mr_ss` | 2.25x | 9.59k | 2.5 | 7.75 | 3.1x |
| `brms_vonmises` | 2.25x | 730k | 0.511 | 3.63 | 7.1x |
| `brms_sratio_plain` | 2.24x | 15.4k | 0.511 | 3.71 | 7.27x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.23x | 71.2k | 13.3 | 34.3 | 2.58x |
| `aalto_gpareto` | 2.22x | 9.37k | 0.00966 | 1.81 | 187x |
| `cm_choco` | 2.22x | 15.1k | 0.538 | 4.8 | 8.92x |
| `cm_lnr` | 2.2x | 41.9k | 4.11 | 12.7 | 3.08x |
| `Rate_5_model` | 2.18x | 5.33k | 0.00824 | 1.38 | 168x |
| `cm_lba1` | 2.17x | 145k | 6.07 | 16.8 | 2.77x |
| `wells_interaction_model` | 2.16x | 32.1k | 0.321 | 2.71 | 8.44x |
| `garch11` | 2.16x | 23.3k | 0.0981 | 2.08 | 21.2x |
| `wells_dae_model` | 2.16x | 24.2k | 0.245 | 2.55 | 10.4x |
| `kronecker_gp` | 2.15x | 2M | 217 | 472 | 2.18x |
| `ch13_m13_3` | 2.15x | 27.8k | 0.0314 | 2.02 | 64.1x |
| `gp_regr` | 2.15x | 8.82k | 0.0225 | 4.79 | 213x |
| `brms_skewnormal` | 2.12x | 15.5k | 0.0293 | 2.85 | 97.3x |
| `cm_rdm` | 2.12x | 67.7k | 7.86 | 20.3 | 2.58x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.12x | 11.2k | 0.117 | 2.37 | 20.2x |
| `brms_mv_norescor` | 2.11x | 11.6k | 0.0148 | 2.3 | 156x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.1x | 30.9k | 0.335 | 4.25 | 12.7x |
| `brms_custom_vint` | 2.1x | 10.5k | 0.0396 | 2.41 | 61x |
| `cm_weibull` | 2.08x | 2.03M | 31 | 68.8 | 2.22x |
| `brms_mv_subset` | 2.06x | 12.1k | 0.0142 | 2.3 | 162x |
| `multinma_smoking_re` | 2.05x | 120k | 0.195 | 16.5 | 84.4x |
| `wells_dist100ars_model` | 2.05x | 19.1k | 0.186 | 2.4 | 12.9x |
| `brms_bernoulli` | 2.05x | 8.63k | 0.0109 | 2.07 | 189x |
| `ch11_m11_7` | 2.05x | 7.03k | 0.00938 | 1.77 | 189x |
| `brms_cumulative_cloglog` | 2.04x | 20.3k | 0.0418 | 2.53 | 60.5x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.03x | 21.6k | 2.36 | 7.21 | 3.06x |
| `brms_threading` | 2.02x | 11.8k | 0.0132 | 2.22 | 169x |
| `aalto_binom2` | 2.02x | 7.7k | 0.00921 | 1.39 | 150x |
| `ch11_m11_5` | 1.99x | 29.3k | 0.228 | 2.48 | 10.9x |
| `wells_dist100_model` | 1.98x | 11.5k | 0.113 | 2.19 | 19.4x |
| `wells_daae_c_model` | 1.98x | 17.6k | 0.2 | 2.58 | 12.9x |
| `ch11_m11_6` | 1.98x | 16.7k | 0.0221 | 1.98 | 89.4x |
| `rstanarm_glmer_nb_count` | 1.96x | 221k | 1.17 | 17.7 | 15.1x |
| `cm_lognormal` | 1.96x | 68k | 2.72 | 8.62 | 3.17x |
| `cm_lnr_bench` | 1.95x | 40.1k | 8.67 | 20.8 | 2.4x |
| `wells_dae_c_model` | 1.95x | 16.5k | 0.175 | 2.51 | 14.4x |
| `Rate_2_model` | 1.93x | 7.31k | 0.00881 | 1.42 | 161x |
| `brms_gp` | 1.92x | 47.3k | 0.616 | 7.15 | 11.6x |
| `Rate_1_model` | 1.92x | 4.69k | 0.0082 | 1.25 | 153x |
| `wells_dae_inter_model` | 1.91x | 12.8k | 0.158 | 2.45 | 15.5x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.91x | 42.6k | 0.49 | 9.46 | 19.3x |
| `ch13_m13_4b` | 1.89x | 34.4k | 0.284 | 2.8 | 9.85x |
| `brms_gaussian` | 1.89x | 10.9k | 0.0126 | 2.11 | 168x |
| `brms_beta` | 1.89x | 8.99k | 0.0263 | 2.74 | 104x |
| `aalto_binom` | 1.88x | 5.11k | 0.00813 | 1.25 | 154x |
| `stanguide_ode_adjoint` | 1.88x | 23.4k | 3.38 | 9.64 | 2.85x |
| `rstanarm_polr` | 1.87x | 15.2k | 0.0715 | 4.93 | 68.9x |
| `cm_invgamma` | 1.87x | 79k | 1.46 | 5.85 | 4.02x |
| `ch13_m13_4` | 1.86x | 34.4k | 0.288 | 2.92 | 10.2x |
| `brms_beta_binomial` | 1.86x | 10.4k | 0.0412 | 2.6 | 63.2x |
| `ch13_m13_6` | 1.84x | 36.1k | 0.304 | 2.93 | 9.65x |
| `ch11_m11_11` | 1.83x | 143k | 0.0612 | 2.67 | 43.7x |
| `ch14_m14_8` | 1.83x | 204k | 0.384 | 4.37 | 11.4x |
| `brms_discrete_weibull` | 1.83x | 31.8k | 0.0782 | 2.41 | 30.8x |
| `Rate_4_model` | 1.8x | 8.3k | 0.00815 | 1.39 | 171x |
| `cm_betagate` | 1.77x | 11.8k | 0.39 | 3.71 | 9.51x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.75x | 334k | 31.3 | 61 | 1.95x |
| `cm_invweibull` | 1.75x | 87.1k | 1.82 | 6.3 | 3.45x |
| `aalto_bern` | 1.74x | 5.11k | 0.00985 | 1.44 | 146x |
| `ch13_m13_5` | 1.7x | 18.9k | 0.141 | 2.45 | 17.4x |
| `ch11_m11_4` | 1.68x | 16.5k | 0.123 | 2.17 | 17.5x |
| `examplemodels_ssm` | 1.66x | 186k | 0.102 | 2.32 | 22.7x |
| `ch12_m12_1` | 1.65x | 11.8k | 0.0197 | 2.21 | 112x |
| `hbayesdm_igt_pvl_delta` | 1.62x | 112k | 3.62 | 9.82 | 2.72x |
| `ch12_m12_2` | 1.57x | 64.2k | 0.0576 | 3.14 | 54.5x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `76e135bb627d4724` (2026-12-26).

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
With loop vectorization on, the median model's gradient is 3.56x faster in Stanli than in CmdStan, against 3.98x for default CmdStan. The speedup changes by more than 10% on 141 of 357 models: it shrinks on 133 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.7x | 8.2x |
| `brms_nonlinear` | 8.75x | 3.58x |
| `dogs` | 12.2x | 5.32x |
| `blr` | 3.9x | 1.82x |
| `brms_nl_noloop` | 7.39x | 3.53x |
| `logistic_regression_rhs` | 2.71x | 1.31x |
| `ch14_m14_5` | 13.3x | 6.43x |
| `election88_full` | 5.59x | 2.74x |
| `ch14_m14_4` | 9.72x | 5.11x |
| `brms_dist_sigma` | 5.74x | 3.02x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 137 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `2pl_latent_reg_irt`, `GLMM1_model`, `GLMM_Poisson_model`, `GLM_Binomial_model`, `GLM_Poisson_model`, `M0_model`, `Mb_model`, `Mh_model`, `Mt_model`, `Mtbh_model`, `aalto_binomb`, `aalto_gpareto`, `brms_mi_lognormal`, `brms_mi_nhanes`, `brms_mi_trunc_lb`, `brms_mixture`, `brms_mixture_theta`, `brms_mm`, `brms_mm_weights`, `brms_mmc`, `brms_mo_simo_prior`, `brms_mono`, `brms_multinomial`, `cm_ddm`, `cm_exgaussian`, `cm_exwald`, `cm_gamma`, `cm_geg`, `cm_invgamma`, `cm_invgaussian`, `cm_invweibull`, `cm_lba1`, `cm_lba2`, `cm_rdm`, `cm_weibull`, `covid19imperial_v2`, `covid19imperial_v3`, `ctsem_ctsm`, `ctsem_ctsm_400`, `epinow2_estimate_infections`, `epinow2_estimate_secondary`, `examplemodels_arch1`, `examplemodels_cjs_cov_raneff`, `examplemodels_cjs_mnl_ran`, `examplemodels_covid_sens_spec`, `examplemodels_dlm_fx_equicorr`, `examplemodels_dlm_fx_factor`, `examplemodels_dlm_nile`, `hdbayes_pwe_npp`, `hier_2pl`, `hierarchical_gp`, `hmm_drive_0`, `hmm_drive_1`, `kidscore_interaction_c`, `kidscore_interaction_c2`, `kidscore_interaction_z`, `log10earn_height`, `logearn_height_male`, `logearn_interaction`, `logearn_interaction_z`, `logearn_logheight_male`, `low_dim_gauss_mix_collapse`, `lsat_model`, `mesquite`, `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed`, `multi_occupancy`, `multinma_ndmm_mspline`, `multinma_smoking_re`, `nes`, `nes_logit_model`, `nn_rbm1bJ10`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `sir`, `soil_incubation`, `stanguide_changepoint`, `stanguide_cjs_history`, `stanguide_copula`, `stanguide_integrate_1d_normal`, `stanguide_map_rect_logistic`, `stanguide_ode_adjoint`, `wells_dae_c_model`, `wells_dae_inter_model`, `wells_dae_model` are from run `d2b7008b34b9ffd4` (2026-12-26). `aalto_grp_aov`, `aalto_grp_prior_mean`, `aalto_grp_prior_mean_var`, `aalto_lin`, `aalto_lin_std`, `aalto_lin_std_t`, `aalto_poisson_hurdle`, `brms_logistic_normal`, `brms_lognormal`, `brms_ma`, `brms_me`, `brms_me2`, `brms_me2_nomecor`, `brms_mi`, `ctsem_ctsm_post4_100`, `diamonds`, `dogs`, `dogs_hierarchical`, `dogs_log`, `dogs_nonhierarchical`, `dugongs_model`, `earn_height` are from run `36769d4423275f51` (2026-12-26). `aalto_poisson_simple`, `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj`, `eight_schools_centered`, `eight_schools_noncentered`, `election88_full`, `hmm_example`, `hmm_gaussian`, `iohmm_reg`, `irt_2pl`, `kidscore_interaction`, `logearn_height`, `logistic_regression_rhs`, `logmesquite_logvash`, `logmesquite_logvolume`, `losscurve_sislob` are from run `aba71c4ce5308d18` (2026-12-26). `arma11`, `logmesquite`, `logmesquite_logva`, `logmesquite_logvas`, `lotka_volterra`, `low_dim_gauss_mix` are from run `37d43bbb0fdf554e` (2026-12-26). `nn_rbm1bJ100` is from run `3baaa92e74309d7a` (2026-12-26). `ch09_m9_2` is from run `2ef182a31bd24b7b` (2026-12-26).

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`d8914953b69a5c6673922eb401af38e680a1d994`<!--/gen-->; tracked differences and executable hashes in manifests |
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
