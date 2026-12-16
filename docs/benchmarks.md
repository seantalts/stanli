# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.05x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->3.61x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->33x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->29x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->402<!--/gen--> of the <!--gen:corpus_n_grad-->404<!--/gen--> models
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
| `ch12_m12_4` | 4.03e+03x | 18.6k | 0.0543 | 43.8 | 807x |
| `aalto_poisson_hurdle` | 266x | 6.92k | 0.0159 | 2.3 | 145x |
| `ch12_m12_3` | 145x | 10.8k | 0.0121 | 1.6 | 132x |
| `ch12_m12_3_alt` | 135x | 11k | 0.0114 | 1.58 | 139x |
| `M0_model` | 94.7x | 7.46k | 0.0131 | 1.71 | 130x |
| `examplemodels_dlm_nile` | 76x | 10.1k | 0.0305 | 9.91 | 325x |
| `nes_logit_model` | 54.1x | 17.8k | 0.0101 | 2.06 | 205x |
| `Mt_model` | 40.8x | 11k | 0.0164 | 2.67 | 163x |
| `radon_pooled` | 28.8x | 9.33k | 0.128 | 4.69 | 36.6x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.4x | 19k | 3.28 | 93.2 | 28.4x |
| `s2_com_poisson` | 21x | 42.5k | 0.0786 | 3.75 | 47.7x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 19.1x | 77.7k | 2.45 | 48.5 | 19.8x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 19x | 100k | 3.24 | 63.3 | 19.5x |
| `arK` | 19x | 59.1k | 0.0497 | 2.52 | 50.7x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.4x | 28.5k | 13.2 | 252 | 19.1x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.3x | 52.9k | 1.38 | 25.5 | 18.5x |
| `aalto_poisson_simple` | 17.3x | 5.02k | 0.00837 | 1.56 | 186x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 17.2x | 50.6k | 1.35 | 24.8 | 18.4x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 17.2x | 81.2k | 2.18 | 39 | 17.9x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.1x | 102k | 2.69 | 48 | 17.8x |
| `radon_county_intercept` | 16.8x | 62.8k | 1.67 | 29.7 | 17.7x |
| `ch12_m12_7` | 16.6x | 48.6k | 7.76 | 131 | 16.8x |
| `ch12_m12_5` | 16x | 37.4k | 6.26 | 102 | 16.4x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.9x | 47.3k | 1.02 | 15.6 | 15.3x |
| `gpcm_latent_reg_irt` | 13.6x | 69k | 7.39 | 103 | 13.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.3x | 68.5k | 1.56 | 22.1 | 14.2x |
| `ch16_m16_1` | 12.7x | 301k | 0.661 | 10.2 | 15.4x |
| `logearn_interaction_z` | 12.4x | 22k | 0.0574 | 2.52 | 43.9x |
| `grsm_latent_reg_irt` | 12.4x | 63.1k | 4.13 | 55 | 13.3x |
| `logearn_interaction` | 12.1x | 322k | 0.725 | 10.5 | 14.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.31 | 29.7 | 12.9x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 4.96 | 62 | 12.5x |
| `hbayesdm_dd_hyperbolic` | 11x | 54.2k | 1.12 | 14.9 | 13.3x |
| `s2_zi_asymlaplace` | 11x | 28.3k | 0.0234 | 2.54 | 108x |
| `logearn_height_male` | 10.9x | 189k | 0.346 | 5.38 | 15.6x |
| `logearn_logheight_male` | 10.7x | 715k | 1.26 | 15.2 | 12x |
| `cm_betadiscrete` | 10.5x | 9.91k | 2.2 | 26.2 | 11.9x |
| `ch14_m14_5` | 10.5x | 12k | 0.0213 | 1.88 | 88.2x |
| `s2_custom_vreal` | 9.9x | 10.2k | 0.0137 | 2.34 | 171x |
| `sw_asymlaplace` | 9.84x | 23.4k | 0.0188 | 2.44 | 130x |
| `dogs` | 9.15x | 20.7k | 0.174 | 4.04 | 23.3x |
| `kidscore_interaction_c2` | 8.59x | 17.7k | 0.028 | 1.95 | 69.7x |
| `kidscore_interaction` | 8.57x | 178k | 0.207 | 3.49 | 16.9x |
| `kidscore_interaction_z` | 8.48x | 24k | 0.0356 | 2.08 | 58.5x |
| `kidscore_interaction_c` | 8.41x | 15.2k | 0.0254 | 1.94 | 76.2x |
| `kidscore_mom_work` | 8.29x | 40.5k | 0.0536 | 2.08 | 38.7x |
| `ctsem_ctsm_400` † | 8.22x | 5k | 12.5 | 198 | 15.8x |
| `ctsem_ctsm` | 8.15x | 1.08M | 264 | 2.27e+03 | 8.6x |
| `logmesquite_logvash` | 8.14x | 93.7k | 0.0284 | 2.29 | 80.9x |
| `logearn_height` | 8.13x | 138k | 0.202 | 3.18 | 15.7x |
| `rbioacc_odetk` | 8.09x | 20.4k | 0.647 | 10.4 | 16.1x |
| `logmesquite_logvas` | 7.94x | 92.3k | 0.0326 | 2.35 | 72.1x |
| `mesquite` | 7.91x | 160k | 0.0476 | 2.17 | 45.6x |
| `walker_rw1_model` | 7.9x | 16.9k | 0.199 | 6 | 30.1x |
| `log10earn_height` | 7.87x | 143k | 0.211 | 3.18 | 15.1x |
| `ch12_m12_6` | 7.87x | 111k | 40 | 313 | 7.82x |
| `logmesquite` | 7.85x | 56.4k | 0.0237 | 2.02 | 85.3x |
| `ch14_m14_4` | 7.77x | 9.05k | 0.0158 | 1.76 | 112x |
| `ch14_m14_4x` | 7.74x | 9.05k | 0.0166 | 1.76 | 106x |
| `earn_height` | 7.69x | 150k | 0.214 | 3.31 | 15.5x |
| `rats_model` | 7.64x | 54.5k | 0.0489 | 2.14 | 43.7x |
| `rstanarm_glm_gaussian` | 7.54x | 14.9k | 0.072 | 23.6 | 328x |
| `nes` | 7.48x | 90.8k | 0.905 | 8.56 | 9.46x |
| `ch09_m5_8s` | 7.24x | 1.37M | 0.425 | 4.79 | 11.3x |
| `ch09_m5_8s2` | 7.13x | 1.11M | 0.358 | 4.21 | 11.8x |
| `examplemodels_arch1` | 7.06x | 13.8k | 0.0174 | 1.33 | 76.9x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.06x | 8.49k | 0.0108 | 2.54 | 236x |
| `kidscore_momhsiq` | 6.96x | 90.5k | 0.0916 | 2.32 | 25.3x |
| `sw_hurdle_lognormal` | 6.74x | 12.5k | 0.0168 | 2.42 | 144x |
| `i319_pois_re` | 6.6x | 192k | 0.208 | 4.96 | 23.9x |
| `dogs_hierarchical` | 6.59x | 9.37k | 0.0747 | 2.03 | 27.2x |
| `logmesquite_logva` | 6.52x | 58.7k | 0.0183 | 2.02 | 110x |
| `sw_se` | 6.41x | 7.2k | 0.0106 | 2.33 | 220x |
| `sw_nonlinear` | 5.92x | 10.9k | 0.0149 | 2.74 | 184x |
| `s2_logistic_normal` | 5.76x | 13.6k | 0.0601 | 5.57 | 92.6x |
| `walker_rw1_model_naive` | 5.71x | 453k | 1.35 | 11.1 | 8.26x |
| `sw_re_pois` | 5.67x | 30k | 0.0188 | 3.4 | 180x |
| `s2_mm` | 5.61x | 26.6k | 0.0222 | 3.57 | 161x |
| `sw_binomial` | 5.59x | 7.52k | 0.0134 | 2.42 | 181x |
| `s2_mm_weights` | 5.57x | 27.8k | 0.0207 | 3.57 | 173x |
| `examplemodels_ms` | 5.57x | 27.4k | 13.7 | 79 | 5.76x |
| `election88_full` | 5.48x | 429k | 74.7 | 416 | 5.58x |
| `ch15_m15_1` | 5.46x | 30.7k | 0.019 | 2.21 | 116x |
| `i319_gauss_re` | 5.42x | 41.3k | 0.0459 | 3.95 | 86x |
| `mlumr_survival_relaxed` | 5.4x | 96.9k | 2.45 | 18.6 | 7.61x |
| `kidscore_momiq` | 5.35x | 60.1k | 0.0519 | 1.87 | 36x |
| `sw_me` | 5.31x | 57.9k | 0.0342 | 3.07 | 89.7x |
| `i319_pois_fixed` | 5.31x | 24k | 0.0222 | 2.16 | 97.5x |
| `s2_car_icar` | 5.26x | 1.7M | 0.55 | 6.11 | 11.1x |
| `s2_hurdle_cumulative` | 5.24x | 11.2k | 0.028 | 3.06 | 109x |
| `sw_zi_binomial` | 5.23x | 10.2k | 0.0185 | 2.24 | 121x |
| `ch15_m15_8` | 5.2x | 10.7k | 0.0294 | 1.84 | 62.7x |
| `s2_gp_approx` | 5.19x | 34k | 0.0266 | 4.15 | 156x |
| `s2_car_esicar` | 5.19x | 28.9k | 0.0237 | 3.4 | 143x |
| `sw_acat` | 5.17x | 12.2k | 0.35 | 4.48 | 12.8x |
| `multinma_ndmm_mspline` | 5.14x | 35.4k | 0.247 | 27.7 | 112x |
| `ch15_m15_9` | 5.13x | 11.3k | 0.0306 | 2.01 | 65.8x |
| `s2_me2_nomecor` | 5.13x | 50.4k | 0.045 | 3.42 | 76x |
| `i319_pois_re2` | 5.12x | 173k | 0.393 | 5.98 | 15.2x |
| `ch13_m13_7nc` | 5.1x | 7.88k | 0.00731 | 1.21 | 166x |
| `bmgarch_bekk_arma` † | 5.1x | 5k | 0.472 | 17.5 | 37.1x |
| `oncobayes2_blrm_exnex_sa` | 5.06x | 25.3k | 0.0582 | 12.5 | 215x |
| `multi_occupancy` | 5.02x | 98.9k | 1.26 | 11.2 | 8.87x |
| `ch15_m15_5` | 5.02x | 21.5k | 0.015 | 2.23 | 149x |
| `kidscore_momhs` | 5.02x | 24.8k | 0.0266 | 1.73 | 65.1x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5x | 1.03M | 4.33 | 25.4 | 5.86x |
| `s2_invgaussian` | 4.93x | 16.3k | 0.0161 | 2.55 | 159x |
| `sw_lognormal` | 4.92x | 8.28k | 0.0117 | 2.55 | 218x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 4.87x | 23.8k | 0.0863 | 2.6 | 30.1x |
| `sesame_one_pred_a` | 4.82x | 15.5k | 0.0147 | 1.61 | 110x |
| `ch09_mp` | 4.81x | 38.9k | 0.00798 | 1.16 | 146x |
| `sw_re_gauss` | 4.79x | 29.1k | 0.0195 | 3.46 | 178x |
| `s2_cumulative_cauchit` | 4.75x | 20.7k | 0.0273 | 2.56 | 93.7x |
| <code>eight_schools_</code><br><code>noncentered</code> | 4.74x | 17.3k | 0.00947 | 2.27 | 239x |
| `s2_mmc` | 4.74x | 35.4k | 0.0421 | 6.06 | 144x |
| `low_dim_gauss_mix` | 4.69x | 14k | 0.324 | 3.5 | 10.8x |
| `dogs_log` | 4.68x | 12.1k | 0.138 | 2.72 | 19.7x |
| `sw_weights` | 4.68x | 9.98k | 0.0138 | 2.33 | 168x |
| `ch15_m15_2` | 4.66x | 32.4k | 0.0269 | 2.48 | 92.3x |
| `s2_gr_by` | 4.65x | 33.2k | 0.0228 | 3.85 | 169x |
| `sw_re_slope` | 4.63x | 53.4k | 0.0404 | 5.88 | 146x |
| `s2_index_mi` | 4.58x | 18.6k | 0.0185 | 3.08 | 167x |
| `s2_car` | 4.58x | 30.6k | 0.0258 | 3.27 | 127x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.51x | 44.4k | 1.03 | 6.45 | 6.28x |
| `s2_s_cc` | 4.48x | 30.5k | 0.0207 | 3.19 | 154x |
| `sw_hurdle_gamma` | 4.42x | 13.3k | 0.0218 | 2.42 | 111x |
| `s2_gp_by_approx` | 4.37x | 37.2k | 0.0417 | 5.01 | 120x |
| `s2_gr_student` | 4.31x | 52.2k | 0.0338 | 4.14 | 122x |
| `s2_mv_shared_re` | 4.29x | 36.8k | 0.0426 | 6.17 | 145x |
| `s2_nl_noloop` | 4.22x | 52.6k | 0.0343 | 2.87 | 83.5x |
| `sw_spline_s` | 4.22x | 37.6k | 0.0269 | 3.36 | 125x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.22x | 34.3k | 0.196 | 13.1 | 66.7x |
| `normal_mixture` | 4.2x | 7.96k | 0.175 | 2.03 | 11.6x |
| `kilpisjarvi` | 4.2x | 1.12M | 0.203 | 2.37 | 11.7x |
| `seeds_centered_model` | 4.19x | 41.5k | 0.0281 | 2.75 | 97.8x |
| `logmesquite_logvolume` | 4.16x | 12.4k | 0.0102 | 1.8 | 177x |
| `ch15_m15_6` | 4.16x | 15.6k | 0.0125 | 1.92 | 153x |
| `GLMM1_model` | 4.15x | 32.8k | 0.276 | 3.31 | 12x |
| `aalto_lin_std` | 4.15x | 11k | 0.00961 | 2.28 | 237x |
| `sw_acat_cs` | 4.12x | 18.3k | 0.777 | 7.01 | 9.03x |
| `radon_county` | 4.12x | 48.8k | 1.01 | 6 | 5.93x |
| `ldaK2` | 4.09x | 19.8k | 0.551 | 4.78 | 8.67x |
| `ch13_m13_7` | 4.06x | 19.9k | 0.00732 | 1.18 | 161x |
| `s2_dist_sigma_re` | 4.05x | 29.4k | 0.0299 | 3.83 | 128x |
| `nn_rbm1bJ100` † | 4.05x | 5k | 583 | 2.35e+03 | 4.04x |
| `sw_re_bern` | 4.04x | 27.4k | 0.0212 | 3.54 | 167x |
| `s2_gev` | 3.98x | 12.2k | 0.027 | 2.68 | 99.3x |
| `aalto_lin` | 3.98x | 18.2k | 0.0103 | 2.04 | 198x |
| `s2_categorical_re` | 3.94x | 34.6k | 0.0794 | 4.63 | 58.3x |
| `sw_spline_t2` | 3.9x | 38.1k | 0.0424 | 3.89 | 91.6x |
| `dogs_nonhierarchical` | 3.78x | 56.4k | 0.665 | 8.83 | 13.3x |
| `sw_mono` | 3.76x | 20.4k | 0.023 | 2.85 | 124x |
| `sw_hurdle_pois` | 3.74x | 10.4k | 0.0233 | 2.21 | 95.2x |
| `s2_mixture_theta` | 3.73x | 80.4k | 0.194 | 4.06 | 20.9x |
| `s2_mi_trunc_lb` | 3.71x | 37.9k | 0.0686 | 3.51 | 51.1x |
| `s2_nlf` | 3.7x | 9.42k | 0.0178 | 2.82 | 159x |
| `s2_s_by` | 3.69x | 70.7k | 0.107 | 5.08 | 47.6x |
| `hdbayes_pwe_npp` | 3.65x | 28.1k | 0.0827 | 3.79 | 45.8x |
| `Survey_model` | 3.64x | 11.1k | 0.209 | 2.64 | 12.6x |
| `seeds_model` | 3.64x | 38.4k | 0.0264 | 2.49 | 94.4x |
| `i320_mi_nhanes` | 3.61x | 312k | 0.177 | 4.16 | 23.5x |
| `s2_mo_simo_prior` | 3.6x | 21.3k | 0.025 | 2.88 | 115x |
| `aalto_grp_aov` | 3.58x | 12.5k | 0.00872 | 2.03 | 233x |
| `seeds_stanified_model` | 3.57x | 42.2k | 0.0274 | 2.41 | 87.9x |
| `s2_me2` | 3.55x | 71.6k | 0.098 | 5.99 | 61.1x |
| `Mth_model` | 3.55x | 33.9k | 0.954 | 6.77 | 7.1x |
| `s2_cox_cens` | 3.53x | 22.1k | 0.0295 | 4.03 | 136x |
| `s2_t2_by` | 3.52x | 36.4k | 0.0682 | 4.89 | 71.7x |
| `sw_dist_sigma` | 3.5x | 10.7k | 0.0167 | 2.68 | 161x |
| `s2_cumulative_probit` | 3.48x | 13.7k | 0.0297 | 2.63 | 88.5x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.46x | 1.45M | 2.47 | 11.1 | 4.51x |
| `Mh_model` | 3.45x | 53.8k | 0.609 | 4.34 | 7.13x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 3.44x | 5k | 0.0446 | 4.21 | 94.3x |
| `sw_cumulative` | 3.43x | 9.89k | 0.0733 | 2.82 | 38.5x |
| `bayesdfa_dfa` | 3.42x | 171k | 0.21 | 32.2 | 154x |
| `s2_sar` | 3.38x | 10.9k | 0.0393 | 3 | 76.4x |
| `GLM_Binomial_model` | 3.37x | 13.3k | 0.0145 | 2.3 | 159x |
| `i319_negbin_re` | 3.36x | 66.7k | 0.265 | 4.8 | 18.1x |
| `Mtbh_model` | 3.34x | 34.3k | 0.484 | 5.79 | 12x |
| `ch13_m13_4nc` | 3.28x | 75.5k | 0.552 | 4.07 | 7.37x |
| `examplemodels_kidney` | 3.24x | 183k | 0.553 | 4.64 | 8.39x |
| `aalto_grp_prior_mean` | 3.23x | 19.3k | 0.0106 | 2.14 | 202x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.23x | 192k | 17 | 74.9 | 4.4x |
| `i320_gp_matern32` | 3.23x | 133k | 1.21 | 10.3 | 8.53x |
| `cm_bisa` | 3.22x | 27.9k | 0.418 | 4.44 | 10.6x |
| `hmm_drive_1` | 3.21x | 39.6k | 1.92 | 10.1 | 5.26x |
| `sw_re_negbin` | 3.21x | 30.3k | 0.0364 | 3.68 | 101x |
| `sw_zi_poisson` | 3.2x | 11.5k | 0.0207 | 2.2 | 106x |
| `s2_multinomial` | 3.2x | 12.9k | 0.0539 | 3.02 | 56.1x |
| `ch09_m9_1` | 3.18x | 11.3k | 0.0179 | 2.04 | 114x |
| `cm_exgaussian` | 3.17x | 14k | 0.18 | 3.26 | 18.1x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.16x | 163k | 14.4 | 65.8 | 4.55x |
| `accel_gp` | 3.14x | 1.5M | 4.4 | 18.6 | 4.23x |
| `s2_sar_error` | 3.14x | 11.4k | 0.0434 | 3.06 | 70.4x |
| `ch16_m16_4` | 3.13x | 35.3k | 0.0696 | 2.03 | 29.2x |
| `ch09_m9_1_chains4` | 3.13x | 11.3k | 0.0174 | 2.04 | 117x |
| `eight_schools_centered` | 3.11x | 32.4k | 0.0113 | 1.92 | 171x |
| `covid19imperial_v3` | 3.11x | 473k | 54.6 | 176 | 3.22x |
| `covid19imperial_v2` | 3.1x | 473k | 55.6 | 179 | 3.22x |
| `sw_poisson` | 3.07x | 9.85k | 0.011 | 1.91 | 173x |
| `bym2_offset_only` | 3.07x | 202k | 7.13 | 25.2 | 3.53x |
| `aalto_grp_prior_mean_var` | 3.06x | 59.3k | 0.0237 | 3.03 | 128x |
| `ch11_m_pois` | 3.04x | 6.85k | 0.00818 | 1.4 | 171x |
| `s2_zi_beta` | 3.01x | 10.2k | 0.0316 | 2.53 | 79.9x |
| `hier_2pl` | 3x | 59.4k | 8.68 | 32.3 | 3.72x |
| `s2_zoi_beta` | 2.98x | 12.1k | 0.0368 | 2.57 | 69.9x |
| `sw_mixture` | 2.97x | 303k | 0.688 | 5.71 | 8.29x |
| `s2_cox` | 2.96x | 30.6k | 0.0348 | 3.08 | 88.5x |
| `ldaK5` † | 2.95x | 5k | 10.4 | 33.2 | 3.2x |
| `ch14_m14_3` | 2.94x | 65.2k | 0.488 | 6.66 | 13.7x |
| `ctsem_ctsm_post4_100` | 2.92x | 616k | 9.16e+03 | 2.68e+04 | 2.93x |
| `sw_ar` | 2.9x | 10.4k | 0.0215 | 3.12 | 145x |
| `hierarchical_gp` | 2.9x | 352k | 5.34 | 24.4 | 4.56x |
| `ch14_m14_10` | 2.89x | 11.2k | 1.8 | 8.36 | 4.64x |
| `hmm_example` | 2.86x | 25.1k | 0.252 | 3.85 | 15.3x |
| `sw_cens` | 2.85x | 10.8k | 0.0221 | 3.17 | 144x |
| `prophet` | 2.85x | 1.66M | 43.2 | 126 | 2.92x |
| `accel_splines` | 2.84x | 1.86M | 6.39 | 21.7 | 3.39x |
| `cm_logstudent` | 2.83x | 2.02M | 18.2 | 53.6 | 2.95x |
| `lsat_model` | 2.82x | 40.8k | 1.39 | 6.46 | 4.63x |
| `ch11_m11_9` | 2.81x | 5.08k | 0.00823 | 1.49 | 181x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.81x | 27.9k | 0.153 | 3.84 | 25x |
| `soil_incubation` | 2.79x | 203k | 3.36 | 11.5 | 3.43x |
| `hmm_drive_0` | 2.78x | 24.5k | 1.26 | 7.46 | 5.93x |
| `hmm_gaussian` | 2.77x | 63.9k | 6.66 | 22.4 | 3.36x |
| `rmsb_ormcon_logistic` | 2.76x | 30.8k | 1.66 | 14 | 8.42x |
| `sw_arma` | 2.74x | 42.2k | 0.0735 | 3.36 | 45.8x |
| `ch14_m14_9` | 2.72x | 12.5k | 2.01 | 8.62 | 4.29x |
| `pilots` | 2.71x | 551k | 0.203 | 2.69 | 13.3x |
| `cm_exwald` | 2.68x | 68k | 3.43 | 12.5 | 3.64x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.66x | 47.5k | 4.84 | 16.5 | 3.42x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.65x | 33.5k | 0.871 | 14.6 | 16.8x |
| `ch14_m14_11` | 2.63x | 12.7k | 3.28 | 11.7 | 3.58x |
| `stanguide_cjs_history` | 2.62x | 60.8k | 0.0179 | 1.86 | 104x |
| `cm_geg` | 2.61x | 54k | 1.38 | 6.5 | 4.72x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.61x | 887k | 2.59 | 9.83 | 3.79x |
| `lotka_volterra` | 2.61x | 75.1k | 1.75 | 7.71 | 4.4x |
| `diamonds` | 2.6x | 1.51M | 19.3 | 52.7 | 2.73x |
| `ch11_m11_10` | 2.59x | 10.7k | 0.0107 | 2.24 | 210x |
| `ch09_m9_2` | 2.57x | 46.7k | 0.0102 | 1.41 | 138x |
| `cm_lba2` | 2.57x | 140k | 7.89 | 24 | 3.05x |
| `wells_dist` | 2.56x | 26.5k | 0.438 | 2.8 | 6.4x |
| `losscurve_sislob` | 2.55x | 21.3k | 0.0349 | 3.18 | 91.1x |
| `i319_negbin_fixed` | 2.54x | 19.4k | 0.0811 | 2.59 | 31.9x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 2.53x | 63.3k | 2.54 | 13.7 | 5.41x |
| `ch11_m11_5` | 2.53x | 29.3k | 0.181 | 2.48 | 13.7x |
| `cm_logweibull` | 2.51x | 90.4k | 1.31 | 6.39 | 4.87x |
| `bmgarch_ccc` † | 2.5x | 5k | 0.354 | 14.8 | 41.7x |
| `ch09_m9_3` | 2.47x | 10.8k | 0.00854 | 1.41 | 165x |
| `sw_negbinomial` | 2.46x | 1.49M | 0.916 | 4.44 | 4.85x |
| `2pl_latent_reg_irt` | 2.46x | 51.2k | 3 | 12.6 | 4.21x |
| `s2_rate` | 2.45x | 7.8k | 0.0138 | 2.46 | 177x |
| `hbayesdm_gng_m4` | 2.45x | 67.7k | 10.6 | 33 | 3.12x |
| `cm_choco` | 2.44x | 15.1k | 0.49 | 4.79 | 9.77x |
| `sir` | 2.44x | 127k | 13.3 | 35.2 | 2.64x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.43x | 244k | 0.693 | 4.29 | 6.19x |
| `cm_loggamma` | 2.43x | 226k | 5.23 | 16 | 3.07x |
| `s2_hurdle_negbin` | 2.42x | 15.2k | 0.0571 | 2.39 | 41.8x |
| `iohmm_reg` | 2.4x | 462k | 67.4 | 165 | 2.45x |
| `ch13_m13_4` | 2.4x | 34.4k | 0.227 | 2.93 | 12.9x |
| `cm_gamma` | 2.39x | 2.01M | 28.5 | 71.5 | 2.51x |
| `examplemodels_stagnant2` | 2.38x | 56.7k | 0.0293 | 2.05 | 70x |
| `ch13_m13_6` | 2.36x | 36.1k | 0.239 | 2.94 | 12.3x |
| `s2_cens_interval` | 2.36x | 8.94k | 0.0247 | 2.61 | 106x |
| `sw_mi` | 2.35x | 15.1k | 0.0172 | 2.72 | 158x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.35x | 99.2k | 0.952 | 4.64 | 4.88x |
| `rmsb_ormcon_probit` | 2.33x | 31.9k | 2.52 | 15.4 | 6.09x |
| `sw_gamma` | 2.32x | 9.45k | 0.0165 | 2.6 | 158x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.31x | 51k | 0.0377 | 2.82 | 74.7x |
| `surgical_model` | 2.31x | 22.2k | 0.0154 | 2.23 | 144x |
| `sw_student` | 2.31x | 12.7k | 0.0191 | 2.71 | 142x |
| `ch14_m14_7` | 2.31x | 143k | 2.11 | 13.4 | 6.35x |
| `ch13_m13_4b` | 2.3x | 34.4k | 0.229 | 2.79 | 12.2x |
| `sw_ma` | 2.29x | 11.1k | 0.0245 | 3.14 | 128x |
| `dugongs_model` | 2.27x | 33.4k | 0.0239 | 2.01 | 84.2x |
| `aalto_binomb` | 2.27x | 5.61k | 0.0105 | 1.28 | 122x |
| `extra_hurdle_poisson` | 2.27x | 8.4k | 0.0103 | 1.47 | 142x |
| `s2_gp_by_gr` | 2.25x | 59.6k | 0.285 | 8.65 | 30.4x |
| `logistic_regression_rhs` | 2.25x | 137k | 6.35 | 18.1 | 2.85x |
| `ch11_m11_4` | 2.24x | 16.5k | 0.0952 | 2.17 | 22.8x |
| `rstanarm_glmer_bernoulli` | 2.24x | 57.3k | 0.498 | 15.4 | 31x |
| `sw_sratio` | 2.24x | 10.4k | 0.358 | 3.22 | 9x |
| `s2_shifted_lognormal` | 2.23x | 15.1k | 0.0223 | 2.79 | 125x |
| `cm_invgamma` | 2.21x | 79k | 1.27 | 5.91 | 4.67x |
| `garch11` | 2.21x | 23.3k | 0.0988 | 2.08 | 21.1x |
| `s2_mi_lognormal` | 2.2x | 14.8k | 0.0251 | 3.47 | 138x |
| `i320_sratio_plain` | 2.19x | 15.4k | 0.521 | 3.72 | 7.14x |
| `ch15_m15_3` | 2.19x | 7.74k | 0.114 | 1.76 | 15.4x |
| `bones_model` | 2.18x | 14.7k | 0.373 | 3.28 | 8.79x |
| `blr` | 2.17x | 32.4k | 0.0235 | 2.14 | 91x |
| `ch13_m13_5` | 2.15x | 18.9k | 0.111 | 2.45 | 22x |
| `cm_lba1` | 2.15x | 145k | 6.15 | 16.8 | 2.73x |
| `sw_cratio` | 2.15x | 10.4k | 0.357 | 3.17 | 8.88x |
| `one_comp_mm_elim_abs` | 2.15x | 18.9k | 4.26 | 11.3 | 2.65x |
| `ch14_m14_8nc` | 2.14x | 263k | 0.469 | 5.99 | 12.8x |
| `sw_cumulative_cs` | 2.13x | 22.3k | 0.643 | 4.97 | 7.72x |
| `cm_lognormal` | 2.13x | 68k | 2.54 | 8.62 | 3.4x |
| `irt_2pl` | 2.12x | 61.4k | 1.03 | 5.12 | 4.98x |
| `ch15_m15_4` | 2.11x | 8.81k | 0.108 | 1.74 | 16.1x |
| `GLM_Poisson_model` | 2.1x | 29.5k | 0.0232 | 2.31 | 99.5x |
| `sw_mv_norescor` | 2.08x | 11.6k | 0.0147 | 2.3 | 156x |
| `ch11_m11_8` | 2.08x | 50.9k | 0.0225 | 1.89 | 84.1x |
| `s2_discrete_weibull` | 2.08x | 31.8k | 0.0702 | 2.41 | 34.3x |
| `cm_lnr_bench` | 2.07x | 40.1k | 8.01 | 20.5 | 2.56x |
| `GLMM_Poisson_model` | 2.07x | 75.6k | 0.0716 | 3.02 | 42.2x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.06x | 27.3k | 0.0632 | 2.36 | 37.3x |
| `s2_threading` | 2.05x | 11.8k | 0.0122 | 2.22 | 182x |
| `Mb_model` | 2.04x | 11k | 0.296 | 2.83 | 9.54x |
| `sw_zi_negbin` | 2.03x | 20.5k | 0.0572 | 2.37 | 41.5x |
| `cm_weibull` | 2.03x | 2.03M | 30.9 | 65.9 | 2.13x |
| `s2_mv_subset` | 2.02x | 12.1k | 0.0164 | 2.3 | 141x |
| `s2_frechet` | 2.01x | 33.2k | 0.0588 | 2.9 | 49.3x |
| `nn_rbm1bJ10` | 2.01x | 2.03M | 203 | 414 | 2.03x |
| `multinma_smoking_re` | 1.96x | 120k | 0.22 | 16.5 | 74.7x |
| `examplemodels_mr_ss` | 1.95x | 9.59k | 2.89 | 7.75 | 2.68x |
| `kronecker_gp` | 1.95x | 2M | 236 | 468 | 1.98x |
| `sw_weibull` | 1.93x | 10.3k | 0.0253 | 2.75 | 109x |
| `gp_pois_regr` | 1.92x | 396k | 0.602 | 6.2 | 10.3x |
| `hdbayes_lm_npp` | 1.91x | 88.7k | 0.12 | 6.48 | 53.9x |
| `ch11_m11_6` | 1.9x | 16.7k | 0.0171 | 1.98 | 116x |
| `normal_mixture_k` | 1.9x | 243k | 50 | 96.8 | 1.93x |
| `aalto_lin_std_t` | 1.89x | 13k | 0.0128 | 2.52 | 197x |
| `s2_weights_trunc` | 1.89x | 25.1k | 0.107 | 2.65 | 24.8x |
| `arma11` | 1.88x | 11.2k | 0.0418 | 1.96 | 46.9x |
| `beeguts_guts_sd` | 1.88x | 18.9k | 10.1 | 23.4 | 2.33x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.87x | 42.6k | 0.512 | 9.46 | 18.5x |
| `ch11_m11_7` | 1.86x | 7.03k | 0.00899 | 1.77 | 197x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.86x | 21.6k | 2.61 | 7.26 | 2.78x |
| `s2_unstr` | 1.86x | 46.4k | 0.178 | 6.77 | 38.1x |
| `aalto_gpareto` | 1.86x | 9.37k | 0.0119 | 1.81 | 152x |
| `gp_regr` | 1.85x | 8.82k | 0.0243 | 4.79 | 198x |
| `sw_gaussian` | 1.85x | 10.9k | 0.0119 | 2.11 | 178x |
| `Rate_3_model` | 1.85x | 5.2k | 0.00745 | 1.28 | 172x |
| `wells_interaction_model` | 1.84x | 32.1k | 0.375 | 2.71 | 7.21x |
| `sw_cratio_cs` | 1.84x | 13.7k | 0.768 | 5.02 | 6.53x |
| `Rate_5_model` | 1.84x | 5.33k | 0.00842 | 1.38 | 164x |
| `sw_bernoulli` | 1.84x | 8.63k | 0.0112 | 2.07 | 184x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.83x | 11.2k | 0.137 | 2.37 | 17.3x |
| `ch14_m14_2` | 1.83x | 135k | 1.75 | 9.79 | 5.59x |
| `s2_cumulative_cloglog` | 1.82x | 20.3k | 0.0468 | 2.53 | 54x |
| `i320_sratio_cs` | 1.82x | 20.4k | 1.16 | 5.95 | 5.15x |
| `s2_cosy` | 1.82x | 14.7k | 0.0608 | 5.53 | 91x |
| `s2_fcor` | 1.81x | 9.87k | 0.0816 | 3.93 | 48.2x |
| `sw_trunc` | 1.79x | 27.2k | 0.115 | 2.59 | 22.6x |
| `sw_beta` | 1.79x | 8.99k | 0.027 | 2.74 | 101x |
| `cm_invweibull` | 1.79x | 87.1k | 1.78 | 6.28 | 3.52x |
| `wells_dae_model` | 1.79x | 24.2k | 0.288 | 2.55 | 8.85x |
| `ch13_m13_1` | 1.77x | 18.5k | 0.0214 | 1.92 | 90.2x |
| `ch11_m11_11` | 1.76x | 143k | 0.0627 | 2.67 | 42.6x |
| `cm_lnr` | 1.75x | 41.9k | 5.12 | 12.7 | 2.48x |
| `cm_betagate` | 1.75x | 11.8k | 0.391 | 3.7 | 9.47x |
| `s2_ar_cov` | 1.74x | 11.2k | 0.0567 | 6.2 | 109x |
| `wells_dae_c_model` | 1.74x | 16.5k | 0.196 | 2.51 | 12.8x |
| `wells_dist100ars_model` | 1.74x | 19.1k | 0.219 | 2.4 | 11x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 1.73x | 5k | 0.0811 | 3.69 | 45.5x |
| `cm_rdm` | 1.72x | 67.7k | 9.75 | 20.4 | 2.09x |
| `i320_gp_expquad` | 1.69x | 52.4k | 0.481 | 7.38 | 15.3x |
| `rstanarm_polr` | 1.69x | 15.2k | 0.0846 | 4.93 | 58.2x |
| `sw_vonmises` | 1.68x | 730k | 0.678 | 3.62 | 5.35x |
| `ch13_m13_2` | 1.68x | 22.9k | 0.027 | 2.11 | 78x |
| `rstanarm_glmer_nb_count` | 1.64x | 221k | 1.45 | 17.7 | 12.3x |
| `s2_custom_vint` | 1.64x | 10.5k | 0.0493 | 2.41 | 48.9x |
| `ch14_m14_8` | 1.62x | 204k | 0.431 | 4.37 | 10.1x |
| `Rate_1_model` | 1.62x | 4.69k | 0.00765 | 1.25 | 164x |
| `aalto_binom` | 1.62x | 5.11k | 0.00769 | 1.25 | 163x |
| `wells_daae_c_model` | 1.62x | 17.6k | 0.242 | 2.58 | 10.7x |
| `ch14_m14_1` | 1.62x | 37.6k | 0.168 | 6.71 | 40x |
| `ch13_m13_3` | 1.62x | 27.8k | 0.0358 | 2.02 | 56.3x |
| `stanguide_ode_adjoint` | 1.61x | 23.4k | 3.9 | 9.62 | 2.47x |
| `cm_invgaussian` † | 1.6x | 5k | 0.385 | 4.43 | 11.5x |
| `wells_dae_inter_model` | 1.6x | 12.8k | 0.185 | 2.45 | 13.2x |
| `sw_categorical` | 1.55x | 11k | 0.0201 | 3.17 | 158x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.54x | 87.8k | 2.88 | 17.5 | 6.07x |
| `stanguide_changepoint` | 1.54x | 7.05k | 1.17 | 3.9 | 3.33x |
| `aalto_bern` | 1.52x | 5.11k | 0.00896 | 1.44 | 160x |
| `ch15_m15_7` | 1.51x | 28k | 0.249 | 7.08 | 28.4x |
| `sw_skewnormal` | 1.51x | 15.5k | 0.0361 | 2.85 | 78.8x |
| `s2_dirichlet` | 1.5x | 12.6k | 0.121 | 3.38 | 27.8x |
| `i320_pois_trunc_ub` | 1.49x | 21.9k | 0.397 | 2.89 | 7.27x |
| `ch14_m14_6x` | 1.47x | 21.6k | 1.61 | 8.5 | 5.27x |
| `sw_gp` | 1.47x | 47.3k | 0.799 | 7.17 | 8.97x |
| `ch09_m9_4` | 1.46x | 1.55M | 0.332 | 1.92 | 5.79x |
| `stanguide_copula` | 1.45x | 13.5k | 0.24 | 4.19 | 17.4x |
| `ch14_m14_6` | 1.45x | 21.6k | 1.63 | 8.5 | 5.23x |
| `sw_mv_rescor` | 1.44x | 13.3k | 0.0773 | 5.25 | 67.9x |
| `ch12_m12_1` | 1.43x | 11.8k | 0.0203 | 2.21 | 109x |
| `examplemodels_ssm` | 1.42x | 186k | 0.115 | 2.32 | 20.2x |
| `s2_beta_binomial` | 1.42x | 10.4k | 0.0504 | 2.6 | 51.6x |
| `ch12_m12_2` | 1.38x | 64.2k | 0.0639 | 3.14 | 49.2x |
| `wells_dist100_model` | 1.38x | 11.5k | 0.159 | 2.19 | 13.8x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.37x | 5k | 1.42 | 7.14 | 5.03x |
| `ch09_m9_5` | 1.34x | 398k | 0.0981 | 1.57 | 16x |
| `bayesdfa_dfa_gp` † | 1.34x | 5k | 0.0808 | 31.7 | 392x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.33x | 334k | 41 | 60.9 | 1.49x |
| `hbayesdm_igt_pvl_delta` | 1.31x | 112k | 4.47 | 9.79 | 2.19x |
| `i320_pois_trunc_both` | 1.27x | 21.9k | 0.569 | 3.27 | 5.75x |
| `aalto_binom2` | 1.23x | 7.7k | 0.00941 | 1.39 | 147x |
| `Rate_2_model` | 1.22x | 7.31k | 0.00888 | 1.42 | 160x |
| `hbayesdm_prl_rp` | 1.22x | 49.6k | 8.18 | 13.8 | 1.68x |
| `sw_exgaussian` | 1.18x | 25.1k | 0.0508 | 2.8 | 55.1x |
| `examplemodels_sur` | 1.04x | 30.2k | 0.636 | 4.8 | 7.55x |
| `cm_ddm` † | 1.01x | 5k | 822 | 836 | 1.02x |
| `s2_wiener` | 0.987x | 14.7k | 0.376 | 2.85 | 7.59x |
| `Rate_4_model` | 0.843x | 8.3k | 0.00969 | 1.39 | 144x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `2073dc51e228761e` (2026-12-16).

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
With loop vectorization on, the median model's gradient is 2.81x faster in Stanli than in CmdStan, against 3.11x for default CmdStan. The speedup changes by more than 10% on 141 of 362 models: it shrinks on 130 and grows on 11. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 28.8x | 7.08x |
| `sw_nonlinear` | 5.92x | 2.44x |
| `dogs` | 9.15x | 4.06x |
| `blr` | 2.17x | 1.01x |
| `ch14_m14_5` | 10.5x | 5.11x |
| `election88_full` | 5.48x | 2.7x |
| `s2_nl_noloop` | 4.22x | 2.1x |
| `logistic_regression_rhs` | 2.25x | 1.12x |
| `ch14_m14_4` | 7.77x | 4.11x |
| `ch14_m14_4x` | 7.74x | 4.14x |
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
| `cm_ddm` | log density | 2.5e-7 | wiener_lpdf with sw and st0 at precision 1e-3 is an adaptive integral, which stanli stops within its tolerance where CmdStan runs it to its evaluation cap (see the mismatch). Over the benchmark points the log density agrees to 6.3e-8 (scaled) on macOS arm64 and Linux x86-64 alike, and the limit is 4x that; gradients through the partial of sw differ by order 1 wherever st0 > y - t0, where CmdStan's is wrong |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 4 models were measured while the 1-minute load average was above 6 and timed again. `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj`, `eight_schools_centered`, `eight_schools_noncentered` are from run `79c3b066fc2083c6` (2026-12-16).

Stanli timings in the loop-vectorization comparison are from the default run (363 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`f56b37071d8b3c796ff728809721f179eb8797ab`<!--/gen-->; tracked differences and executable hashes in manifests |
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
