# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->4.15x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->5.09x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->41x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->36x<!--/gen-->), mostly because CmdStan builds C++ code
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
| `ch12_m12_4` | 3.94e+03x | 18.6k | 0.0249 | 47.4 | 1.9e+03x |
| `aalto_poisson_hurdle` | 429x | 6.92k | 0.0167 | 2.32 | 139x |
| `ch12_m12_3` | 212x | 10.8k | 0.0141 | 1.61 | 114x |
| `ch12_m12_3_alt` | 193x | 11k | 0.0131 | 1.59 | 122x |
| `M0_model` | 130x | 7.46k | 0.0125 | 1.71 | 136x |
| `examplemodels_dlm_nile` | 77.6x | 10.1k | 0.0322 | 10 | 311x |
| `Mt_model` | 60.2x | 11k | 0.018 | 2.69 | 149x |
| `nes_logit_model` | 59x | 17.8k | 0.0106 | 2.07 | 196x |
| `radon_pooled` | 33.7x | 9.33k | 0.115 | 4.76 | 41.5x |
| `aalto_poisson_simple` | 31.3x | 5.02k | 0.00963 | 1.56 | 162x |
| `arK` | 30.7x | 59.1k | 0.037 | 2.56 | 69.1x |
| `brms_com_poisson` | 29.3x | 42.5k | 0.0551 | 3.66 | 66.4x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.5x | 19k | 3.35 | 97.9 | 29.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 25.4x | 77.7k | 1.92 | 49.9 | 26x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 25.1x | 100k | 2.48 | 63.8 | 25.7x |
| `ch12_m12_7` | 22x | 48.6k | 5.94 | 133 | 22.4x |
| `dogs_hierarchical` | 21.8x | 9.37k | 0.0585 | 2.05 | 35x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 21.7x | 50.6k | 1.1 | 25.2 | 22.9x |
| `ch12_m12_6` | 21.5x | 111k | 14.8 | 315 | 21.4x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 21.4x | 52.9k | 1.16 | 26.2 | 22.5x |
| `radon_county_intercept` | 21.3x | 62.8k | 1.36 | 30.2 | 22.3x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 21.3x | 81.2k | 1.78 | 39.7 | 22.3x |
| `ch12_m12_5` | 21x | 37.4k | 5.21 | 111 | 21.4x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 20.7x | 102k | 2.26 | 48.3 | 21.4x |
| `gpcm_latent_reg_irt` | 20.1x | 69k | 5.55 | 107 | 19.3x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.3x | 28.5k | 13.7 | 258 | 18.9x |
| `brms_zi_asymlaplace` | 17.5x | 28.3k | 0.0178 | 2.54 | 143x |
| `ctsem_ctsm_400` | 17.3x | 1.89M | 2.31e+03 | 3.99e+04 | 17.3x |
| `ctsem_ctsm` | 17.2x | 1.08M | 128 | 2.3e+03 | 17.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 15.7x | 47.3k | 0.923 | 15.9 | 17.2x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 15.4x | 68.5k | 1.35 | 22.6 | 16.7x |
| `logearn_interaction` | 15.4x | 322k | 0.583 | 10.6 | 18.3x |
| `brms_asymlaplace` | 15.4x | 23.4k | 0.0143 | 2.44 | 171x |
| `logearn_interaction_z` | 15.3x | 22k | 0.0481 | 2.52 | 52.4x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 14.7x | 125k | 4.19 | 62.9 | 15x |
| `brms_custom_vreal` | 14.7x | 10.2k | 0.0111 | 2.34 | 210x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 14.6x | 59.7k | 1.97 | 30 | 15.2x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.59 | 56.1 | 15.6x |
| `ch16_m16_1` | 14.1x | 301k | 0.602 | 10.3 | 17x |
| `logearn_height_male` | 13.6x | 189k | 0.282 | 5.4 | 19.2x |
| `cm_betadiscrete` | 13.6x | 9.91k | 1.69 | 26.4 | 15.6x |
| `ch14_m14_5` | 13.5x | 12k | 0.0185 | 1.88 | 102x |
| `logearn_logheight_male` | 13.4x | 715k | 1.04 | 15.5 | 14.9x |
| `hbayesdm_dd_hyperbolic` | 12.9x | 54.2k | 1 | 15.2 | 15.2x |
| `multi_occupancy` | 12.3x | 98.9k | 0.558 | 11.2 | 20.1x |
| `dogs` | 12.2x | 20.7k | 0.136 | 4.11 | 30.3x |
| `brms_acat` | 12.2x | 12.2k | 0.157 | 4.52 | 28.8x |
| `rbioacc_odetk` | 11.8x | 20.4k | 0.449 | 10.5 | 23.4x |
| `brms_hurdle_lognormal` | 11.8x | 12.5k | 0.0146 | 2.42 | 167x |
| `ch09_m5_8s` | 11.4x | 1.37M | 0.274 | 4.81 | 17.5x |
| `ch14_m14_6x` | 11.2x | 21.6k | 0.227 | 8.53 | 37.5x |
| `ch14_m14_6` | 11.1x | 21.6k | 0.23 | 8.51 | 37x |
| `ch09_m5_8s2` | 11x | 1.11M | 0.233 | 4.24 | 18.2x |
| `brms_logistic_normal` | 11x | 13.6k | 0.0376 | 5.57 | 148x |
| `kidscore_interaction` | 10.9x | 178k | 0.173 | 3.6 | 20.7x |
| `cm_ddm` | 10.8x | 44.5k | 250 | 2.71e+03 | 10.8x |
| `nes` | 10.7x | 90.8k | 0.655 | 8.85 | 13.5x |
| `kidscore_interaction_z` | 10.7x | 24k | 0.0307 | 2.09 | 68x |
| `kidscore_interaction_c2` | 10.7x | 17.7k | 0.0243 | 1.95 | 80.4x |
| `kidscore_interaction_c` | 10.6x | 15.2k | 0.022 | 1.94 | 88.4x |
| `kidscore_mom_work` | 10.6x | 40.5k | 0.0447 | 2.09 | 46.7x |
| `brms_acat_cs` | 10.5x | 18.3k | 0.318 | 7.1 | 22.3x |
| `ch14_m14_4x` | 9.92x | 9.05k | 0.014 | 1.76 | 126x |
| `ch14_m14_4` | 9.85x | 9.05k | 0.0143 | 1.76 | 124x |
| `examplemodels_ms` | 9.76x | 27.4k | 16.5 | 78.8 | 4.78x |
| `walker_rw1_model` | 9.73x | 16.9k | 0.166 | 6.04 | 36.4x |
| `rats_model` | 9.55x | 54.5k | 0.0413 | 2.14 | 51.9x |
| `logearn_height` | 9.51x | 138k | 0.168 | 3.14 | 18.6x |
| `earn_height` | 9.37x | 150k | 0.189 | 3.39 | 18x |
| `log10earn_height` | 9.27x | 143k | 0.172 | 3.1 | 18.1x |
| `brms_se` | 9.27x | 7.2k | 0.00901 | 2.33 | 258x |
| `rstanarm_glm_gaussian` | 9.14x | 14.9k | 0.0311 | 23.6 | 758x |
| `brms_nonlinear` | 8.96x | 10.9k | 0.0139 | 2.74 | 197x |
| `kidscore_momhsiq` | 8.83x | 90.5k | 0.075 | 2.33 | 31.1x |
| `normal_mixture_k` | 8.73x | 243k | 11.1 | 99.3 | 8.92x |
| `brms_zi_poisson` | 8.59x | 11.5k | 0.0191 | 2.2 | 115x |
| `brms_binomial` | 8.28x | 7.52k | 0.0106 | 2.42 | 229x |
| `logmesquite_logvash` | 8.27x | 93.7k | 0.0276 | 2.3 | 83.3x |
| `brms_mv_rescor` | 8.24x | 13.3k | 0.0282 | 5.25 | 186x |
| `examplemodels_arch1` | 8.23x | 13.8k | 0.0158 | 1.34 | 84.7x |
| `brms_weights` | 8.2x | 9.98k | 0.0119 | 2.33 | 196x |
| `brms_fcor` | 8.12x | 9.87k | 0.026 | 3.93 | 151x |
| `brms_mono` | 8.09x | 20.4k | 0.0197 | 2.85 | 145x |
| `mesquite` | 7.97x | 160k | 0.0478 | 2.18 | 45.6x |
| `logmesquite` | 7.94x | 56.4k | 0.0225 | 2.02 | 89.9x |
| `logmesquite_logvas` | 7.93x | 92.3k | 0.0318 | 2.36 | 74.1x |
| `brms_mo_simo_prior` | 7.84x | 21.3k | 0.0212 | 2.88 | 136x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.81x | 8.49k | 0.0104 | 2.54 | 245x |
| `hdbayes_pwe_npp` | 7.73x | 28.1k | 0.046 | 3.79 | 82.3x |
| `brms_car_icar` | 7.62x | 1.7M | 0.389 | 6.16 | 15.9x |
| `brms_car_esicar` | 7.47x | 28.9k | 0.0189 | 3.4 | 180x |
| `sesame_one_pred_a` | 7.47x | 15.5k | 0.0126 | 1.62 | 128x |
| `brms_nl_noloop` | 7.38x | 52.6k | 0.0256 | 2.87 | 112x |
| `logmesquite_logva` | 7.37x | 58.7k | 0.0172 | 2.03 | 118x |
| `cm_exgaussian` | 7.36x | 14k | 0.0846 | 3.26 | 38.6x |
| `brms_gp_approx` | 7.34x | 34k | 0.0203 | 4.15 | 205x |
| `brms_pois_fixed` | 7.23x | 24k | 0.0192 | 2.16 | 113x |
| `brms_spline_s` | 7.2x | 37.6k | 0.0186 | 3.36 | 181x |
| `ch15_m15_8` | 7.14x | 10.7k | 0.0228 | 1.84 | 80.8x |
| `oncobayes2_blrm_exnex_sa` | 7.05x | 25.3k | 0.0392 | 12.5 | 319x |
| `brms_hurdle_gamma` | 7.05x | 13.3k | 0.0172 | 2.42 | 141x |
| `low_dim_gauss_mix` | 7.03x | 14k | 0.221 | 3.51 | 15.9x |
| `ch13_m13_7nc` | 7.02x | 7.88k | 0.00881 | 1.21 | 138x |
| `brms_lognormal` | 6.99x | 8.28k | 0.0107 | 2.55 | 238x |
| `ch15_m15_9` | 6.99x | 11.3k | 0.0236 | 2.01 | 85.2x |
| `multinma_ndmm_mspline` | 6.98x | 35.4k | 0.175 | 27.7 | 158x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 6.97x | 44.4k | 0.678 | 6.54 | 9.65x |
| `mlumr_survival_relaxed` | 6.93x | 96.9k | 1.98 | 19.1 | 9.64x |
| `brms_spline_t2` | 6.91x | 38.1k | 0.0277 | 3.89 | 140x |
| `brms_pois_re` | 6.89x | 192k | 0.211 | 5.02 | 23.8x |
| `brms_wiener` | 6.79x | 14.7k | 0.0638 | 2.85 | 44.7x |
| `kidscore_momiq` | 6.78x | 60.1k | 0.0434 | 1.88 | 43.2x |
| `brms_s_by` | 6.77x | 70.7k | 0.0646 | 5.09 | 78.7x |
| `brms_zi_binomial` | 6.77x | 10.2k | 0.0174 | 2.24 | 128x |
| `brms_pois_re2` | 6.69x | 173k | 0.321 | 6.1 | 19x |
| `brms_invgaussian` | 6.65x | 16.3k | 0.013 | 2.55 | 196x |
| `bmgarch_bekk_arma` | 6.62x | 414k | 28.8 | 205 | 7.13x |
| `brms_mm` | 6.61x | 26.6k | 0.0185 | 3.57 | 192x |
| `ch09_mp` | 6.55x | 38.9k | 0.0102 | 1.16 | 114x |
| `brms_mm_weights` | 6.53x | 27.8k | 0.019 | 3.57 | 188x |
| `brms_re_pois` | 6.5x | 30k | 0.0172 | 3.4 | 198x |
| `brms_s_cc` | 6.5x | 30.5k | 0.0165 | 3.19 | 193x |
| `brms_me` | 6.32x | 57.9k | 0.0305 | 3.07 | 101x |
| `kidscore_momhs` | 6.29x | 24.8k | 0.0233 | 1.73 | 74.3x |
| `brms_zi_negbin` | 6.29x | 20.5k | 0.0347 | 2.37 | 68.4x |
| `brms_car` | 6.23x | 30.6k | 0.0213 | 3.27 | 154x |
| `normal_mixture` | 6.2x | 7.96k | 0.121 | 2.04 | 16.8x |
| `brms_t2_by` | 6.2x | 36.4k | 0.044 | 4.9 | 111x |
| `walker_rw1_model_naive` | 6.15x | 453k | 1.27 | 11.2 | 8.85x |
| `brms_cumulative_cauchit` | 6.14x | 20.7k | 0.0217 | 2.56 | 118x |
| `beeguts_guts_sd` | 6.13x | 18.9k | 3.09 | 23.6 | 7.62x |
| `brms_gp_by_approx` | 6.01x | 37.2k | 0.0322 | 5.01 | 156x |
| `brms_re_slope` | 5.96x | 53.4k | 0.0333 | 5.88 | 176x |
| `election88_full` | 5.96x | 429k | 72.3 | 435 | 6.01x |
| `brms_mmc` | 5.96x | 35.4k | 0.0384 | 6.07 | 158x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.96x | 23.8k | 0.0721 | 2.61 | 36.2x |
| `brms_mv_shared_re` | 5.84x | 36.8k | 0.037 | 6.18 | 167x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.82x | 17.3k | 0.0102 | 2.27 | 221x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 5.79x | 34.3k | 0.163 | 13.1 | 80.2x |
| `aalto_lin_std` | 5.78x | 11k | 0.0111 | 2.28 | 206x |
| `seeds_centered_model` | 5.77x | 41.5k | 0.0251 | 2.75 | 110x |
| `brms_dist_sigma` | 5.77x | 10.7k | 0.0123 | 2.68 | 218x |
| `aalto_lin` | 5.75x | 18.2k | 0.0109 | 2.04 | 187x |
| `brms_me2_nomecor` | 5.75x | 50.4k | 0.0411 | 3.41 | 83x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.66x | 1.03M | 3.95 | 25.9 | 6.57x |
| `brms_dist_sigma_re` | 5.62x | 29.4k | 0.0235 | 3.83 | 163x |
| `brms_gp_matern32` | 5.59x | 133k | 0.7 | 10.4 | 14.8x |
| `brms_gauss_re` | 5.59x | 41.3k | 0.0441 | 3.95 | 89.6x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.59x | 192k | 10.1 | 76.6 | 7.56x |
| `GLM_Binomial_model` | 5.58x | 13.3k | 0.0126 | 2.3 | 182x |
| `brms_re_gauss` | 5.56x | 29.1k | 0.0169 | 3.46 | 205x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.55x | 163k | 8.75 | 68.3 | 7.81x |
| `ch15_m15_1` | 5.51x | 30.7k | 0.0179 | 2.21 | 124x |
| `brms_index_mi` | 5.5x | 18.6k | 0.0157 | 3.09 | 196x |
| `brms_arma` | 5.44x | 42.2k | 0.0414 | 3.37 | 81.3x |
| `brms_mi_trunc_lb` | 5.44x | 37.9k | 0.0584 | 3.52 | 60.2x |
| `examplemodels_sur` | 5.44x | 30.2k | 0.135 | 4.83 | 35.8x |
| `brms_gr_by` | 5.42x | 33.2k | 0.0191 | 3.85 | 201x |
| `cm_logstudent` | 5.42x | 2.02M | 9.7 | 55.2 | 5.69x |
| `brms_cox_cens` | 5.37x | 22.1k | 0.0228 | 4.03 | 176x |
| `ch15_m15_5` | 5.31x | 21.5k | 0.0149 | 2.23 | 150x |
| `brms_mixture_theta` | 5.29x | 80.4k | 0.153 | 4.11 | 27x |
| `dogs_log` | 5.28x | 12.1k | 0.121 | 2.75 | 22.9x |
| `brms_mixture` | 5.26x | 303k | 0.4 | 5.72 | 14.3x |
| `brms_gev` | 5.15x | 12.2k | 0.0252 | 2.68 | 107x |
| `extra_hurdle_poisson` | 5.08x | 8.4k | 0.0102 | 1.47 | 144x |
| `ldaK2` | 5.07x | 19.8k | 0.451 | 4.81 | 10.6x |
| `brms_hurdle_cumulative` | 5.02x | 11.2k | 0.0261 | 3.06 | 117x |
| `ch15_m15_6` | 5.01x | 15.6k | 0.0113 | 1.92 | 170x |
| `seeds_model` | 4.98x | 38.4k | 0.0225 | 2.5 | 111x |
| `ch13_m13_7` | 4.95x | 19.9k | 0.00722 | 1.18 | 163x |
| `seeds_stanified_model` | 4.93x | 42.2k | 0.0224 | 2.41 | 107x |
| `brms_gr_student` | 4.9x | 52.2k | 0.0296 | 4.14 | 140x |
| `brms_ar` | 4.9x | 10.4k | 0.0161 | 3.12 | 194x |
| `brms_cumulative_probit` | 4.87x | 13.7k | 0.0226 | 2.63 | 117x |
| `brms_nlf` | 4.85x | 9.42k | 0.0172 | 2.82 | 164x |
| `hbayesdm_gng_m4` | 4.81x | 67.7k | 5.63 | 34.1 | 6.05x |
| `brms_multinomial` | 4.8x | 12.9k | 0.0423 | 3.03 | 71.8x |
| `ch15_m15_2` | 4.79x | 32.4k | 0.0249 | 2.48 | 99.7x |
| `brms_cox` | 4.77x | 30.6k | 0.0247 | 3.08 | 124x |
| `brms_hurdle_pois` | 4.76x | 10.4k | 0.0195 | 2.21 | 113x |
| `GLMM1_model` | 4.76x | 32.8k | 0.246 | 3.36 | 13.6x |
| `brms_negbin_re` | 4.72x | 66.7k | 0.203 | 4.84 | 23.9x |
| `ch11_m_pois` | 4.7x | 6.85k | 0.0093 | 1.4 | 150x |
| `kilpisjarvi` | 4.68x | 1.12M | 0.183 | 2.36 | 13x |
| `brms_categorical_re` | 4.66x | 34.6k | 0.0659 | 4.63 | 70.3x |
| `brms_me2` | 4.63x | 71.6k | 0.0791 | 5.99 | 75.8x |
| `radon_county` | 4.56x | 48.8k | 1.08 | 5.93 | 5.49x |
| `logmesquite_logvolume` | 4.52x | 12.4k | 0.00971 | 1.8 | 186x |
| `ch14_m14_1` | 4.51x | 37.6k | 0.0706 | 6.71 | 95.1x |
| `ch13_m13_4nc` | 4.43x | 75.5k | 0.412 | 4.05 | 9.84x |
| `brms_cens` | 4.38x | 10.8k | 0.0186 | 3.18 | 171x |
| `hmm_gaussian` | 4.36x | 63.9k | 4.45 | 22.9 | 5.13x |
| `brms_hurdle_negbin` | 4.29x | 15.2k | 0.0451 | 2.39 | 53x |
| `brms_sar` | 4.27x | 10.9k | 0.0313 | 3 | 95.9x |
| `brms_cumulative` | 4.24x | 9.89k | 0.0592 | 2.82 | 47.6x |
| `brms_re_bern` | 4.22x | 27.4k | 0.0198 | 3.54 | 178x |
| `aalto_grp_prior_mean` | 4.21x | 19.3k | 0.012 | 2.15 | 179x |
| `ldaK5` | 4.19x | 1.76M | 2.64e+03 | 1.11e+04 | 4.19x |
| `brms_zoi_beta` | 4.17x | 12.1k | 0.0309 | 2.57 | 83.1x |
| `cm_geg` | 4.16x | 54k | 0.869 | 6.5 | 7.48x |
| `ch09_m9_1` | 4.15x | 11.3k | 0.0152 | 2.04 | 134x |
| `brms_rate` | 4.14x | 7.8k | 0.0133 | 2.46 | 185x |
| `brms_re_negbin` | 4.14x | 30.3k | 0.0301 | 3.68 | 122x |
| `stanguide_copula` | 4.13x | 13.5k | 0.0917 | 4.19 | 45.7x |
| `brms_sar_error` | 4.11x | 11.4k | 0.0337 | 3.06 | 90.9x |
| `brms_negbin_fixed` | 4.1x | 19.4k | 0.057 | 2.6 | 45.6x |
| `Mh_model` | 4.1x | 53.8k | 0.541 | 4.4 | 8.13x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 587 | 2.38e+03 | 4.06x |
| `ch09_m9_1_chains4` | 4.08x | 11.3k | 0.015 | 2.04 | 137x |
| `brms_zi_beta` | 4.06x | 10.2k | 0.0275 | 2.53 | 92.2x |
| `ch09_m9_3` | 4.02x | 10.8k | 0.008 | 1.41 | 176x |
| `brms_pois_trunc_ub` | 4x | 21.9k | 0.161 | 2.91 | 18x |
| `ch14_m14_3` | 3.98x | 65.2k | 0.366 | 6.66 | 18.2x |
| `bayesdfa_dfa_gp` | 3.96x | 86.1k | 0.239 | 32.5 | 136x |
| `brms_cratio_cs` | 3.96x | 13.7k | 0.363 | 4.99 | 13.8x |
| `brms_mi_nhanes` | 3.96x | 312k | 0.161 | 4.17 | 25.8x |
| `ctsem_ctsm_post4_100` | 3.93x | 616k | 7.55e+03 | 2.98e+04 | 3.94x |
| `rstanarm_glmer_bernoulli` | 3.92x | 57.3k | 0.286 | 15.5 | 54.1x |
| `eight_schools_centered` | 3.91x | 32.4k | 0.0121 | 1.92 | 159x |
| `brms_ma` | 3.89x | 11.1k | 0.0188 | 3.14 | 167x |
| `brms_sratio_cs` | 3.88x | 20.4k | 0.551 | 5.97 | 10.8x |
| `covid19imperial_v3` | 3.87x | 473k | 44.5 | 178 | 4.01x |
| `covid19imperial_v2` | 3.85x | 473k | 45.1 | 178 | 3.95x |
| `blr` | 3.84x | 32.4k | 0.0162 | 2.14 | 132x |
| `ch09_m9_2` | 3.84x | 46.7k | 0.00912 | 1.41 | 155x |
| `aalto_grp_aov` | 3.83x | 12.5k | 0.01 | 2.03 | 203x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.82x | 33.7k | 0.227 | 4.91 | 21.7x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.8x | 1.45M | 2.35 | 11.5 | 4.87x |
| `Mth_model` | 3.8x | 33.9k | 0.925 | 6.87 | 7.43x |
| `rstanarm_polr` | 3.79x | 15.2k | 0.0428 | 4.93 | 115x |
| `examplemodels_kidney` | 3.79x | 183k | 0.467 | 4.6 | 9.85x |
| `hbayesdm_prl_rp` | 3.79x | 49.6k | 2.8 | 14.2 | 5.07x |
| `brms_poisson` | 3.78x | 9.85k | 0.0109 | 1.91 | 176x |
| `ch11_m11_9` | 3.77x | 5.08k | 0.00961 | 1.49 | 155x |
| `brms_gp_by_gr` | 3.77x | 59.6k | 0.174 | 8.66 | 49.8x |
| `brms_cens_interval` | 3.74x | 8.94k | 0.0204 | 2.61 | 128x |
| `lsat_model` | 3.72x | 40.8k | 1.1 | 6.59 | 6x |
| `sir` | 3.7x | 127k | 8.86 | 35.8 | 4.04x |
| `hierarchical_gp` | 3.69x | 352k | 4.34 | 24.7 | 5.7x |
| `cm_bisa` | 3.65x | 27.9k | 0.372 | 4.45 | 12x |
| `ch15_m15_3` | 3.65x | 7.74k | 0.0737 | 1.75 | 23.8x |
| `soil_incubation` | 3.65x | 203k | 2.62 | 11.8 | 4.51x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.64x | 33.5k | 0.704 | 14.7 | 20.8x |
| `brms_pois_trunc_both` | 3.63x | 21.9k | 0.217 | 3.31 | 15.3x |
| `cm_exwald` | 3.6x | 68k | 2.54 | 12.5 | 4.9x |
| `ch14_m14_7` | 3.58x | 143k | 1.35 | 13.3 | 9.9x |
| `bym2_offset_only` | 3.58x | 202k | 6.02 | 25 | 4.15x |
| `bayesdfa_dfa` | 3.57x | 171k | 0.186 | 32.2 | 174x |
| `brms_gamma` | 3.56x | 9.45k | 0.0127 | 2.6 | 204x |
| `Mtbh_model` | 3.54x | 34.3k | 0.471 | 5.82 | 12.4x |
| `ch16_m16_4` | 3.53x | 35.3k | 0.0625 | 2.03 | 32.5x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.5x | 63.3k | 1.92 | 14 | 7.31x |
| `ch15_m15_4` | 3.5x | 8.81k | 0.0714 | 1.74 | 24.4x |
| `dogs_nonhierarchical` | 3.49x | 56.4k | 0.756 | 8.95 | 11.8x |
| `Survey_model` | 3.48x | 11.1k | 0.232 | 2.67 | 11.5x |
| `ch11_m11_5` | 3.48x | 29.3k | 0.142 | 2.5 | 17.7x |
| `accel_gp` | 3.47x | 1.5M | 4.16 | 19.1 | 4.6x |
| `ch14_m14_11` | 3.44x | 12.7k | 2.52 | 11.7 | 4.65x |
| `brms_sratio` | 3.41x | 10.4k | 0.24 | 3.23 | 13.5x |
| `pilots` | 3.4x | 551k | 0.17 | 2.71 | 15.9x |
| `ch15_m15_7` | 3.39x | 28k | 0.118 | 7.08 | 60.2x |
| `brms_shifted_lognormal` | 3.38x | 15.1k | 0.0167 | 2.79 | 168x |
| `brms_cumulative_cs` | 3.35x | 22.3k | 0.429 | 5.01 | 11.7x |
| `ch14_m14_10` | 3.35x | 11.2k | 1.55 | 8.34 | 5.39x |
| `ch13_m13_4b` | 3.34x | 34.4k | 0.166 | 2.8 | 16.8x |
| `bmgarch_ccc` | 3.33x | 62.2k | 3.04 | 24 | 7.89x |
| `ch13_m13_6` | 3.33x | 36.1k | 0.174 | 2.95 | 16.9x |
| `cm_lba2` | 3.31x | 140k | 6.21 | 24.5 | 3.94x |
| `ch14_m14_8nc` | 3.31x | 263k | 0.305 | 5.99 | 19.6x |
| `aalto_grp_prior_mean_var` | 3.3x | 59.3k | 0.0237 | 3.03 | 128x |
| `ch13_m13_4` | 3.28x | 34.4k | 0.167 | 2.92 | 17.5x |
| `brms_sratio_plain` | 3.27x | 15.4k | 0.35 | 3.72 | 10.6x |
| `brms_cratio` | 3.27x | 10.4k | 0.236 | 3.17 | 13.4x |
| `aalto_binomb` | 3.27x | 5.61k | 0.0088 | 1.28 | 146x |
| `iohmm_reg` | 3.26x | 462k | 51 | 171 | 3.36x |
| `ch13_m13_1` | 3.26x | 18.5k | 0.0162 | 1.93 | 119x |
| `rmsb_ormcon_probit` | 3.26x | 31.9k | 1.82 | 15.4 | 8.46x |
| `accel_splines` | 3.24x | 1.86M | 5.81 | 22.4 | 3.84x |
| `brms_student` | 3.24x | 12.7k | 0.0158 | 2.71 | 172x |
| `stanguide_cjs_history` | 3.23x | 60.8k | 0.0162 | 1.86 | 115x |
| `ch14_m14_9` | 3.23x | 12.5k | 1.69 | 8.64 | 5.12x |
| `prophet` | 3.19x | 1.66M | 39 | 130 | 3.33x |
| `brms_unstr` | 3.19x | 46.4k | 0.109 | 6.77 | 62.3x |
| `hier_2pl` | 3.18x | 59.4k | 8.42 | 33.1 | 3.93x |
| `lotka_volterra` | 3.18x | 75.1k | 1.48 | 7.86 | 5.3x |
| `ch11_m11_4` | 3.16x | 16.5k | 0.076 | 2.18 | 28.6x |
| `hmm_drive_1` | 3.13x | 39.6k | 2.02 | 10.3 | 5.07x |
| `ch13_m13_5` | 3.12x | 18.9k | 0.081 | 2.45 | 30.3x |
| `cm_gamma` | 3.1x | 2.01M | 23 | 74.5 | 3.24x |
| `ch14_m14_2` | 3.09x | 135k | 1.06 | 9.79 | 9.23x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.09x | 887k | 2.19 | 9.81 | 4.47x |
| `cm_choco` | 3.08x | 15.1k | 0.391 | 4.79 | 12.3x |
| `cm_loggamma` | 3.06x | 226k | 4.23 | 16.3 | 3.84x |
| `wells_dist` | 3.04x | 26.5k | 0.372 | 2.81 | 7.53x |
| `ch13_m13_2` | 3.03x | 22.9k | 0.0204 | 2.11 | 104x |
| `brms_mi_lognormal` | 3.01x | 14.8k | 0.0195 | 3.47 | 179x |
| `cm_logweibull` | 3x | 90.4k | 1.11 | 6.42 | 5.78x |
| `irt_2pl` | 2.99x | 61.4k | 0.764 | 5.21 | 6.82x |
| `cm_lba1` | 2.95x | 145k | 4.49 | 16.6 | 3.69x |
| `gp_pois_regr` | 2.94x | 396k | 0.405 | 6.23 | 15.4x |
| `brms_gp_expquad` | 2.92x | 52.4k | 0.283 | 7.38 | 26.1x |
| `GLMM_Poisson_model` | 2.92x | 75.6k | 0.0544 | 3.02 | 55.5x |
| `surgical_model` | 2.88x | 22.2k | 0.0142 | 2.23 | 157x |
| `brms_trunc` | 2.88x | 27.2k | 0.0754 | 2.59 | 34.4x |
| `brms_mi` | 2.87x | 15.1k | 0.015 | 2.72 | 182x |
| `rmsb_ormcon_logistic` | 2.87x | 30.8k | 1.61 | 14.1 | 8.76x |
| `ch13_m13_3` | 2.86x | 27.8k | 0.0248 | 2.02 | 81.2x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.86x | 27.9k | 0.153 | 3.85 | 25.2x |
| `diamonds` | 2.85x | 1.51M | 18.6 | 55.7 | 2.99x |
| `stanguide_changepoint` | 2.85x | 7.05k | 0.639 | 3.93 | 6.15x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.83x | 244k | 0.606 | 4.33 | 7.16x |
| `brms_frechet` | 2.81x | 33.2k | 0.0439 | 2.9 | 66.1x |
| `ch11_m11_10` | 2.81x | 10.7k | 0.0134 | 2.24 | 167x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.81x | 99.2k | 0.837 | 4.74 | 5.66x |
| `brms_weights_trunc` | 2.81x | 25.1k | 0.075 | 2.65 | 35.3x |
| `nn_rbm1bJ10` | 2.8x | 2.03M | 147 | 413 | 2.82x |
| `hdbayes_lm_npp` | 2.77x | 88.7k | 0.0888 | 6.49 | 73.1x |
| `brms_weibull` | 2.76x | 10.3k | 0.02 | 2.76 | 138x |
| `dugongs_model` | 2.75x | 33.4k | 0.0234 | 2.01 | 86.1x |
| `brms_cumulative_cloglog` | 2.74x | 20.3k | 0.0331 | 2.53 | 76.5x |
| `logistic_regression_rhs` | 2.72x | 137k | 5.65 | 19.1 | 3.37x |
| `examplemodels_stagnant2` | 2.68x | 56.7k | 0.027 | 2.05 | 76.1x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.68x | 51k | 0.0329 | 2.82 | 85.5x |
| `hmm_example` | 2.67x | 25.1k | 0.278 | 3.88 | 14x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.67x | 27.3k | 0.0516 | 2.36 | 45.7x |
| `cm_lognormal` | 2.66x | 68k | 2 | 8.63 | 4.33x |
| `cm_invgaussian` | 2.66x | 68.7k | 259 | 695 | 2.69x |
| `losscurve_sislob` | 2.65x | 21.3k | 0.0295 | 3.18 | 108x |
| `cm_weibull` | 2.65x | 2.03M | 24.8 | 68.8 | 2.77x |
| `brms_cosy` | 2.64x | 14.7k | 0.043 | 5.53 | 129x |
| `cm_lnr` | 2.63x | 41.9k | 3.4 | 12.7 | 3.72x |
| `hmm_drive_0` | 2.63x | 24.5k | 1.37 | 7.56 | 5.51x |
| `arma11` | 2.63x | 11.2k | 0.0322 | 1.96 | 61.1x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.61x | 87.8k | 1.78 | 17.6 | 9.93x |
| `brms_ar_cov` | 2.61x | 11.2k | 0.038 | 6.2 | 163x |
| `brms_mv_norescor` | 2.6x | 11.6k | 0.0157 | 2.3 | 147x |
| `brms_categorical` | 2.59x | 11k | 0.0142 | 3.17 | 223x |
| `aalto_lin_std_t` | 2.58x | 13k | 0.0132 | 2.53 | 191x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.56x | 47.5k | 5.09 | 16.5 | 3.25x |
| `GLM_Poisson_model` | 2.55x | 29.5k | 0.0207 | 2.31 | 112x |
| `2pl_latent_reg_irt` | 2.54x | 51.2k | 2.96 | 12.7 | 4.3x |
| `ch09_m9_4` | 2.48x | 1.55M | 0.213 | 1.95 | 9.15x |
| `ch09_m9_5` | 2.47x | 398k | 0.0623 | 1.57 | 25.3x |
| `cm_invgamma` | 2.46x | 79k | 1.15 | 5.93 | 5.15x |
| `brms_mv_subset` | 2.45x | 12.1k | 0.0156 | 2.31 | 148x |
| `gp_regr` | 2.39x | 8.82k | 0.0216 | 4.79 | 222x |
| `brms_threading` | 2.39x | 11.8k | 0.0115 | 2.22 | 193x |
| `Mb_model` | 2.39x | 11k | 0.26 | 2.84 | 10.9x |
| `aalto_gpareto` | 2.38x | 9.37k | 0.0109 | 1.81 | 167x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.38x | 71.2k | 12.4 | 34.8 | 2.8x |
| `brms_exgaussian` | 2.35x | 25.1k | 0.0305 | 2.8 | 92x |
| `bones_model` | 2.35x | 14.7k | 0.341 | 3.27 | 9.6x |
| `brms_beta` | 2.33x | 8.99k | 0.022 | 2.74 | 125x |
| `ch11_m11_8` | 2.33x | 50.9k | 0.0226 | 1.89 | 83.9x |
| `cm_rdm` | 2.32x | 67.7k | 7.16 | 20.1 | 2.81x |
| `one_comp_mm_elim_abs` | 2.31x | 18.9k | 3.88 | 11.1 | 2.86x |
| `cm_lnr_bench` | 2.31x | 40.1k | 7.36 | 20.8 | 2.83x |
| `brms_dirichlet` | 2.29x | 12.6k | 0.0824 | 3.38 | 41x |
| `examplemodels_mr_ss` | 2.27x | 9.59k | 2.49 | 7.81 | 3.14x |
| `brms_gp` | 2.27x | 47.3k | 0.526 | 7.17 | 13.6x |
| `hbayesdm_igt_pvl_delta` | 2.25x | 112k | 2.67 | 9.98 | 3.74x |
| `brms_gaussian` | 2.25x | 10.9k | 0.0103 | 2.11 | 206x |
| `rstanarm_glmer_nb_count` | 2.22x | 221k | 1.07 | 17.8 | 16.6x |
| `Rate_3_model` | 2.21x | 5.2k | 0.00801 | 1.28 | 160x |
| `brms_bernoulli` | 2.18x | 8.63k | 0.00927 | 2.07 | 223x |
| `Rate_5_model` | 2.17x | 5.33k | 0.00924 | 1.38 | 150x |
| `brms_custom_vint` | 2.14x | 10.5k | 0.0379 | 2.41 | 63.7x |
| `kronecker_gp` | 2.14x | 2M | 221 | 482 | 2.18x |
| `brms_skewnormal` | 2.13x | 15.5k | 0.0279 | 2.85 | 102x |
| `ch11_m11_7` | 2.12x | 7.03k | 0.0105 | 1.77 | 169x |
| `cm_betagate` | 2.11x | 11.8k | 0.322 | 3.71 | 11.5x |
| `brms_vonmises` | 2.1x | 730k | 0.55 | 3.64 | 6.62x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.08x | 30.9k | 0.335 | 4.25 | 12.7x |
| `aalto_binom2` | 2.08x | 7.7k | 0.00993 | 1.39 | 140x |
| `brms_negbinomial` | 2.06x | 1.49M | 1.15 | 4.56 | 3.97x |
| `wells_interaction_model` | 2.06x | 32.1k | 0.334 | 2.71 | 8.1x |
| `multinma_smoking_re` | 2.06x | 120k | 0.201 | 16.5 | 82x |
| `wells_dae_model` | 2.06x | 24.2k | 0.255 | 2.55 | 10x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.04x | 21.6k | 2.41 | 7.38 | 3.06x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.04x | 11.2k | 0.121 | 2.37 | 19.5x |
| `ch14_m14_8` | 2.03x | 204k | 0.345 | 4.37 | 12.7x |
| `garch11` | 2.02x | 23.3k | 0.109 | 2.09 | 19.2x |
| `wells_daae_c_model` | 2.01x | 17.6k | 0.197 | 2.58 | 13.1x |
| `ch11_m11_6` | 1.98x | 16.7k | 0.018 | 1.98 | 110x |
| `wells_dist100ars_model` | 1.97x | 19.1k | 0.194 | 2.4 | 12.4x |
| `Rate_1_model` | 1.97x | 4.69k | 0.00783 | 1.25 | 160x |
| `wells_dist100_model` | 1.96x | 11.5k | 0.114 | 2.19 | 19.3x |
| `wells_dae_inter_model` | 1.95x | 12.8k | 0.153 | 2.45 | 16x |
| `Rate_2_model` | 1.95x | 7.31k | 0.00959 | 1.42 | 148x |
| `cm_invweibull` | 1.93x | 87.1k | 1.65 | 6.31 | 3.82x |
| `brms_discrete_weibull` | 1.92x | 31.8k | 0.0749 | 2.41 | 32.2x |
| `wells_dae_c_model` | 1.92x | 16.5k | 0.177 | 2.51 | 14.2x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.9x | 42.6k | 0.511 | 9.5 | 18.6x |
| `aalto_binom` | 1.89x | 5.11k | 0.00867 | 1.25 | 145x |
| `brms_beta_binomial` | 1.88x | 10.4k | 0.0411 | 2.6 | 63.4x |
| `ch11_m11_11` | 1.87x | 143k | 0.065 | 2.68 | 41.2x |
| `stanguide_ode_adjoint` | 1.87x | 23.4k | 3.38 | 9.62 | 2.85x |
| `Rate_4_model` | 1.84x | 8.3k | 0.0092 | 1.39 | 151x |
| `ch12_m12_1` | 1.77x | 11.8k | 0.0208 | 2.21 | 106x |
| `aalto_bern` | 1.75x | 5.11k | 0.0104 | 1.44 | 139x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.71x | 334k | 31.8 | 60.4 | 1.9x |
| `examplemodels_ssm` | 1.66x | 186k | 0.105 | 2.32 | 22.2x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0609 | 3.15 | 51.6x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `e7ec09f791910a75` (2026-12-27).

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
With loop vectorization on, the median model's gradient is 3.85x faster in Stanli than in CmdStan, against 4.27x for default CmdStan. The speedup changes by more than 10% on 159 of 357 models: it shrinks on 151 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.7x | 8.21x |
| `brms_nonlinear` | 8.96x | 3.48x |
| `dogs` | 12.2x | 5.15x |
| `brms_nl_noloop` | 7.38x | 3.4x |
| `logistic_regression_rhs` | 2.72x | 1.26x |
| `blr` | 3.84x | 1.8x |
| `election88_full` | 5.96x | 2.79x |
| `ch14_m14_5` | 13.5x | 6.5x |
| `ch14_m14_4` | 9.85x | 5.13x |
| `ch14_m14_4x` | 9.92x | 5.2x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 191 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `bayesdfa_dfa`, `bayesdfa_dfa_gp`, `beeguts_guts_sd`, `blr`, `bmgarch_bekk_arma`, `bmgarch_ccc`, `bones_model`, `brms_acat`, `brms_acat_cs`, `brms_ar`, `brms_ar_cov`, `brms_arma`, `brms_asymlaplace`, `brms_bernoulli`, `brms_beta`, `brms_beta_binomial`, `brms_binomial`, `brms_car`, `brms_car_esicar`, `brms_car_icar`, `brms_categorical`, `brms_categorical_re`, `brms_cens`, `brms_cens_interval`, `brms_com_poisson`, `brms_cosy`, `brms_cox`, `brms_cox_cens`, `brms_cratio`, `brms_cratio_cs`, `brms_cumulative`, `brms_cumulative_cauchit`, `brms_cumulative_cloglog`, `brms_cumulative_cs`, `brms_cumulative_probit`, `brms_custom_vint`, `brms_custom_vreal`, `brms_dirichlet`, `brms_discrete_weibull`, `brms_dist_sigma`, `brms_dist_sigma_re`, `brms_exgaussian`, `brms_fcor`, `brms_frechet`, `brms_gamma`, `brms_gauss_re`, `brms_gaussian`, `brms_gev`, `brms_gp`, `brms_gp_approx`, `brms_gp_by_approx`, `brms_gp_by_gr`, `brms_gp_expquad`, `brms_gp_matern32`, `brms_gr_by`, `brms_gr_student`, `brms_hurdle_cumulative`, `brms_hurdle_gamma`, `brms_hurdle_lognormal`, `brms_hurdle_negbin`, `brms_hurdle_pois`, `brms_index_mi`, `brms_invgaussian`, `brms_logistic_normal`, `brms_lognormal`, `brms_ma`, `brms_me`, `brms_me2`, `brms_me2_nomecor`, `brms_mi`, `brms_mi_lognormal`, `brms_mi_nhanes`, `brms_mi_trunc_lb`, `brms_mixture`, `brms_mm`, `brms_mm_weights`, `brms_re_bern`, `brms_re_gauss`, `brms_re_negbin`, `brms_re_pois`, `brms_re_slope`, `brms_s_by`, `brms_s_cc`, `brms_sar`, `brms_sar_error`, `brms_se`, `brms_shifted_lognormal`, `brms_skewnormal`, `brms_spline_s`, `brms_spline_t2`, `brms_sratio`, `brms_sratio_cs`, `brms_sratio_plain`, `brms_student`, `brms_t2_by`, `brms_threading`, `brms_trunc`, `brms_unstr`, `brms_vonmises`, `brms_weibull`, `brms_weights`, `brms_weights_trunc`, `brms_wiener`, `brms_zi_asymlaplace`, `brms_zi_beta`, `brms_zi_binomial`, `brms_zi_negbin`, `brms_zi_poisson`, `brms_zoi_beta`, `bym2_offset_only`, `ch09_m5_8s`, `ch09_m5_8s2`, `ch09_m9_1`, `ch09_m9_1_chains4`, `ch09_m9_2`, `ch09_m9_3`, `ch12_m12_6`, `ch12_m12_7`, `ch13_m13_1`, `ch13_m13_2`, `ch13_m13_3`, `ch13_m13_4`, `ch13_m13_4b`, `ch13_m13_4nc`, `ch13_m13_5`, `ch13_m13_6`, `ch13_m13_7`, `ch14_m14_1`, `ch14_m14_10`, `ch14_m14_11`, `ch14_m14_2`, `ch14_m14_3`, `ch14_m14_4`, `ch14_m14_4x`, `ch14_m14_5`, `ch14_m14_6`, `ch14_m14_6x`, `ch14_m14_7`, `ch14_m14_8`, `ch14_m14_8nc`, `ch14_m14_9`, `ch15_m15_1`, `ch15_m15_2`, `ch15_m15_3`, `ch15_m15_4`, `ch15_m15_5`, `ch15_m15_6`, `ch15_m15_7`, `ch15_m15_8`, `ch15_m15_9`, `ch16_m16_1`, `ch16_m16_4`, `cm_betadiscrete`, `cm_betagate`, `cm_bisa`, `cm_choco`, `cm_ddm`, `cm_exgaussian`, `cm_exwald`, `cm_gamma`, `cm_geg`, `cm_invgamma`, `cm_invgaussian`, `cm_invweibull`, `cm_lba1`, `cm_lba2`, `cm_lnr`, `cm_lnr_bench`, `cm_loggamma`, `cm_lognormal`, `cm_logstudent`, `cm_logweibull`, `cm_rdm`, `cm_weibull`, `covid19imperial_v2`, `covid19imperial_v3`, `ctsem_ctsm`, `examplemodels_arch1`, `examplemodels_cjs_cov_raneff`, `examplemodels_cjs_mnl_ran`, `examplemodels_covid_sens_spec`, `examplemodels_dlm_fx_equicorr`, `examplemodels_gp_fit_multi_output`, `examplemodels_hmm_marginal`, `examplemodels_irt_1pl_hier`, `examplemodels_irt_multilevel`, `examplemodels_kidney`, `examplemodels_mr_ss`, `examplemodels_ms`, `log10earn_height` are from run `f085e25b8960426c` (2026-12-27). `arma11` is from run `352de5b7e9fde0b4` (2026-12-27). The rerun was flagged again for `arma11`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`b86fff85bc7b00d13e91b6f5712519668b082249`<!--/gen-->; tracked differences and executable hashes in manifests |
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
