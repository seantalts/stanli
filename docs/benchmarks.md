# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->415<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->4.80x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->5.79x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->39x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->37x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->414<!--/gen--> of the <!--gen:corpus_n_grad-->414<!--/gen--> models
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
| `ch12_m12_4` | 4.24e+03x | 18.6k | 0.021 | 43.9 | 2.09e+03x |
| `aalto_poisson_hurdle` | 429x | 6.92k | 0.0147 | 2.22 | 152x |
| `ch12_m12_3` | 214x | 10.8k | 0.0128 | 1.51 | 118x |
| `ch12_m12_3_alt` | 193x | 11k | 0.0119 | 1.6 | 134x |
| `M0_model` | 147x | 7.46k | 0.0126 | 1.64 | 130x |
| `examplemodels_dlm_nile` | 109x | 10.1k | 0.0284 | 7.92 | 279x |
| `Mt_model` | 68.8x | 11k | 0.0179 | 2.51 | 140x |
| `nes_logit_model` | 59.4x | 17.8k | 0.00946 | 2.14 | 227x |
| `radon_pooled` | 38.6x | 9.33k | 0.116 | 5.26 | 45.4x |
| `arK` | 38.3x | 59.1k | 0.0332 | 2.57 | 77.2x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 31.5x | 19k | 2.91 | 97.3 | 33.4x |
| `brms_com_poisson` | 31.5x | 42.5k | 0.0573 | 3.89 | 67.9x |
| `aalto_poisson_simple` | 30.6x | 5.02k | 0.00828 | 1.48 | 178x |
| <code>casestudies_stanecon_</code><br><code>joint_iv</code> | 30x | 28.4k | 0.109 | 10.4 | 95.5x |
| `dogs_hierarchical` | 29x | 9.37k | 0.0522 | 1.96 | 37.6x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 27.9x | 77.7k | 1.89 | 53.5 | 28.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 27.5x | 100k | 2.46 | 68.6 | 27.9x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 23.3x | 52.9k | 1.15 | 27.7 | 24.1x |
| `radon_county_intercept` | 23.2x | 62.8k | 1.34 | 32 | 23.9x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 23.2x | 102k | 2.2 | 52.2 | 23.8x |
| `ch12_m12_7` | 23.1x | 48.6k | 5.55 | 131 | 23.6x |
| `ch12_m12_6` | 23.1x | 111k | 13.8 | 314 | 22.8x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 23x | 50.6k | 1.09 | 26.2 | 24x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 22.9x | 81.2k | 1.76 | 41.9 | 23.9x |
| `ch12_m12_5` | 22x | 37.4k | 4.72 | 104 | 22.1x |
| `brms_zi_asymlaplace` | 20.6x | 28.3k | 0.0191 | 2.6 | 136x |
| `ctsem_ctsm` | 20.1x | 1.08M | 108 | 2.25e+03 | 20.9x |
| `gpcm_latent_reg_irt` | 19.8x | 69k | 5.1 | 102 | 20.1x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 19.7x | 28.5k | 13.2 | 267 | 20.3x |
| `logearn_interaction` | 19.5x | 322k | 0.582 | 12.9 | 22.2x |
| `ctsem_ctsm_400` | 19.5x | 1.89M | 1.9e+03 | 3.72e+04 | 19.5x |
| `logearn_interaction_z` | 19.3x | 22k | 0.0482 | 2.69 | 55.9x |
| `cm_ddm` | 18.2x | 44.5k | 148 | 2.67e+03 | 18x |
| `ch16_m16_1` | 18.1x | 301k | 0.508 | 10.9 | 21.4x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 17.5x | 47.3k | 0.873 | 16.7 | 19.1x |
| `logearn_height_male` | 17.4x | 189k | 0.283 | 6.54 | 23.1x |
| `logearn_logheight_male` | 16.8x | 715k | 1.04 | 19.1 | 18.4x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 16.8x | 68.5k | 1.29 | 23.2 | 18.1x |
| `brms_custom_vreal` | 16.7x | 10.2k | 0.0128 | 2.36 | 184x |
| `brms_asymlaplace` | 16.2x | 23.4k | 0.017 | 2.55 | 150x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 16.1x | 125k | 4.04 | 66.8 | 16.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 15.9x | 59.7k | 1.91 | 31.9 | 16.7x |
| `hbayesdm_dd_hyperbolic` | 15.4x | 54.2k | 0.937 | 16.6 | 17.7x |
| `grsm_latent_reg_irt` | 15.1x | 63.1k | 3.42 | 55.7 | 16.3x |
| `nes` | 14.9x | 90.8k | 0.603 | 10.8 | 18x |
| `dogs` | 14.6x | 20.7k | 0.122 | 3.89 | 31.7x |
| `kidscore_interaction_z` | 14.5x | 24k | 0.03 | 2.22 | 74.1x |
| `rbioacc_odetk` | 14.4x | 20.4k | 0.408 | 11.1 | 27.1x |
| `ch14_m14_5` | 14.4x | 12k | 0.0188 | 1.78 | 94.5x |
| `brms_logistic_normal` | 14.1x | 13.6k | 0.0331 | 5.44 | 164x |
| `brms_hurdle_lognormal` | 13.9x | 12.5k | 0.0153 | 2.47 | 161x |
| `kidscore_interaction_c` | 13.9x | 15.2k | 0.0229 | 2.05 | 89.3x |
| `multi_occupancy` | 13.7x | 98.9k | 0.537 | 11.4 | 21.3x |
| `cm_betadiscrete` | 13.7x | 9.91k | 1.7 | 26.4 | 15.5x |
| `kidscore_interaction_c2` | 13.4x | 17.7k | 0.0245 | 2.03 | 82.6x |
| `kidscore_mom_work` | 13.4x | 40.5k | 0.045 | 2.27 | 50.5x |
| `brms_acat` | 13.4x | 12.2k | 0.146 | 4.52 | 31x |
| `kidscore_interaction` | 13.4x | 178k | 0.172 | 4.02 | 23.4x |
| `brms_acat_cs` | 13.1x | 18.3k | 0.263 | 7.15 | 27.2x |
| `ch09_m5_8s` | 12.6x | 1.37M | 0.281 | 5.08 | 18.1x |
| `earn_height` | 12x | 150k | 0.181 | 3.66 | 20.2x |
| `ch09_m5_8s2` | 11.9x | 1.11M | 0.241 | 4.42 | 18.3x |
| `logearn_height` | 11.6x | 138k | 0.169 | 3.5 | 20.8x |
| `log10earn_height` | 11.3x | 143k | 0.174 | 3.53 | 20.3x |
| `kidscore_momhsiq` | 11.2x | 90.5k | 0.0763 | 2.53 | 33.2x |
| `ch14_m14_6x` | 11.2x | 21.6k | 0.232 | 7.49 | 32.2x |
| `ch14_m14_6` | 11x | 21.6k | 0.237 | 7.51 | 31.7x |
| `walker_rw1_model` | 10.9x | 16.9k | 0.151 | 6.25 | 41.3x |
| `brms_se` | 10.9x | 7.2k | 0.00989 | 2.37 | 240x |
| `brms_weights` | 10.6x | 9.98k | 0.013 | 2.35 | 181x |
| `logmesquite_logvas` | 10.4x | 92.3k | 0.031 | 2.39 | 77.3x |
| `examplemodels_ms` | 10.4x | 27.4k | 7.79 | 81.3 | 10.4x |
| `rats_model` | 10.4x | 54.5k | 0.0419 | 2.21 | 52.7x |
| `mesquite` | 10.3x | 160k | 0.0474 | 2.29 | 48.3x |
| `logmesquite` | 10.2x | 56.4k | 0.0226 | 2.28 | 101x |
| `brms_zi_poisson` | 10.2x | 11.5k | 0.0194 | 2.24 | 116x |
| `brms_nonlinear` | 10.2x | 10.9k | 0.0131 | 2.73 | 208x |
| `ch14_m14_4x` | 10.1x | 9.05k | 0.0151 | 1.65 | 109x |
| `logmesquite_logvash` | 10.1x | 93.7k | 0.0282 | 2.32 | 82.2x |
| `brms_mono` | 10.1x | 20.4k | 0.0187 | 2.82 | 150x |
| `ch14_m14_4` | 10.1x | 9.05k | 0.0149 | 1.65 | 111x |
| `normal_mixture_k` | 9.97x | 243k | 10.3 | 105 | 10.2x |
| `brms_mo_simo_prior` | 9.76x | 21.3k | 0.0186 | 2.87 | 155x |
| `examplemodels_arch1` | 9.66x | 13.8k | 0.0165 | 1.36 | 82.4x |
| `brms_binomial` | 9.61x | 7.52k | 0.0116 | 2.41 | 208x |
| `sesame_one_pred_a` | 9.23x | 15.5k | 0.0126 | 1.66 | 131x |
| `brms_fcor` | 9.15x | 9.87k | 0.0293 | 3.9 | 133x |
| `hdbayes_pwe_npp` | 9.09x | 28.1k | 0.0456 | 3.91 | 85.8x |
| `bmgarch_bekk_arma` | 9.06x | 414k | 21.4 | 207 | 9.71x |
| `rstanarm_glm_gaussian` | 8.96x | 14.9k | 0.031 | 23.6 | 760x |
| `brms_car_icar` | 8.92x | 1.7M | 0.388 | 6.63 | 17.1x |
| `brms_spline_s` | 8.82x | 37.6k | 0.0196 | 3.37 | 172x |
| `cm_exgaussian` | 8.65x | 14k | 0.0852 | 3.2 | 37.6x |
| `low_dim_gauss_mix` | 8.58x | 14k | 0.194 | 3.6 | 18.6x |
| `brms_nl_noloop` | 8.57x | 52.6k | 0.0252 | 2.87 | 114x |
| `logmesquite_logva` | 8.46x | 58.7k | 0.0177 | 2.18 | 123x |
| `brms_hurdle_gamma` | 8.45x | 13.3k | 0.0178 | 2.45 | 138x |
| `brms_car_esicar` | 8.44x | 28.9k | 0.0194 | 3.44 | 178x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 8.38x | 44.4k | 0.598 | 6.85 | 11.5x |
| `brms_gp_matern32` | 8.27x | 133k | 0.583 | 10.5 | 17.9x |
| `brms_wiener` | 8.19x | 14.7k | 0.0651 | 2.96 | 45.4x |
| `brms_mm_weights` | 8.18x | 27.8k | 0.0191 | 3.61 | 189x |
| `ch15_m15_9` | 8.15x | 11.3k | 0.0243 | 1.85 | 76.2x |
| <code>casestudies_scr_</code><br><code>marginalized</code> | 8.13x | 15.7k | 3.55 | 31.5 | 8.88x |
| `brms_lognormal` | 8.12x | 8.28k | 0.0128 | 2.54 | 198x |
| `brms_re_pois` | 8.11x | 30k | 0.0174 | 3.42 | 196x |
| `ch15_m15_8` | 8.11x | 10.7k | 0.0241 | 1.68 | 69.9x |
| `brms_gp_approx` | 8.01x | 34k | 0.0237 | 4.19 | 176x |
| `brms_mm` | 7.94x | 26.6k | 0.0204 | 3.61 | 177x |
| `brms_pois_re2` | 7.87x | 173k | 0.302 | 5.95 | 19.7x |
| `brms_mv_rescor` | 7.82x | 13.3k | 0.0278 | 5.15 | 185x |
| `brms_pois_re` | 7.79x | 192k | 0.201 | 4.84 | 24.2x |
| `brms_spline_t2` | 7.75x | 38.1k | 0.0283 | 3.81 | 135x |
| `mlumr_survival_relaxed` | 7.74x | 96.9k | 1.9 | 20.3 | 10.7x |
| `kidscore_momhs` | 7.73x | 24.8k | 0.0235 | 1.8 | 76.5x |
| `normal_mixture` | 7.73x | 7.96k | 0.107 | 2.1 | 19.6x |
| `oncobayes2_blrm_exnex_sa` | 7.7x | 25.3k | 0.041 | 12.3 | 299x |
| `brms_invgaussian` | 7.69x | 16.3k | 0.014 | 2.7 | 192x |
| `kidscore_momiq` | 7.68x | 60.1k | 0.0453 | 1.98 | 43.8x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.64x | 8.49k | 0.0101 | 2.32 | 229x |
| `brms_s_by` | 7.62x | 70.7k | 0.0635 | 4.97 | 78.2x |
| `brms_zi_binomial` | 7.59x | 10.2k | 0.017 | 2.28 | 134x |
| <code>casestudies_gumbel_</code><br><code>copula</code> | 7.47x | 14.4k | 0.0901 | 2.35 | 26.1x |
| `election88_full` | 7.41x | 429k | 65.7 | 485 | 7.39x |
| `brms_pois_fixed` | 7.4x | 24k | 0.018 | 2.19 | 121x |
| `brms_s_cc` | 7.39x | 30.5k | 0.0186 | 3.14 | 169x |
| `brms_me` | 7.33x | 57.9k | 0.0304 | 3.05 | 100x |
| `hbayesdm_gng_m4` | 7.31x | 67.7k | 4.2 | 36.3 | 8.64x |
| `brms_cumulative_cauchit` | 7.24x | 20.7k | 0.023 | 2.6 | 113x |
| `brms_car` | 7.22x | 30.6k | 0.0223 | 3.32 | 149x |
| `brms_re_slope` | 7.17x | 53.4k | 0.0342 | 5.81 | 170x |
| `brms_mv_shared_re` | 7.13x | 36.8k | 0.0336 | 6.12 | 182x |
| `brms_gauss_re` | 7.08x | 41.3k | 0.0479 | 3.73 | 77.9x |
| `brms_t2_by` | 7.07x | 36.4k | 0.0427 | 4.81 | 113x |
| `brms_re_gauss` | 7.06x | 29.1k | 0.0177 | 3.48 | 197x |
| `dogs_log` | 7.06x | 12.1k | 0.101 | 2.63 | 26.1x |
| `brms_mmc` | 7.02x | 35.4k | 0.0352 | 6.13 | 174x |
| `brms_gr_by` | 6.96x | 33.2k | 0.0211 | 3.85 | 182x |
| `multinma_ndmm_mspline` | 6.94x | 35.4k | 0.176 | 27.6 | 157x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 6.69x | 34.3k | 0.148 | 12.8 | 86.6x |
| `ch13_m13_7nc` | 6.66x | 7.88k | 0.00704 | 1.13 | 161x |
| `brms_me2_nomecor` | 6.65x | 50.4k | 0.0418 | 3.36 | 80.4x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 6.6x | 192k | 9.34 | 81.2 | 8.69x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 6.6x | 163k | 8.04 | 72.4 | 9x |
| `ldaK5` | 6.57x | 1.76M | 1.77e+03 | 1.17e+04 | 6.6x |
| `brms_index_mi` | 6.52x | 18.6k | 0.0177 | 3.1 | 175x |
| `brms_gp_by_approx` | 6.5x | 37.2k | 0.0359 | 4.96 | 138x |
| `brms_gev` | 6.46x | 12.2k | 0.0255 | 2.75 | 108x |
| `ch09_mp` | 6.45x | 38.9k | 0.00766 | 1.08 | 141x |
| `brms_dist_sigma` | 6.44x | 10.7k | 0.0136 | 2.69 | 197x |
| `seeds_centered_model` | 6.4x | 41.5k | 0.0219 | 2.81 | 128x |
| `brms_cox_cens` | 6.35x | 22.1k | 0.0243 | 4.06 | 167x |
| `brms_hurdle_pois` | 6.34x | 10.4k | 0.0187 | 2.26 | 121x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 6.27x | 23.8k | 0.0731 | 2.74 | 37.4x |
| `walker_rw1_model_naive` | 6.24x | 453k | 1.24 | 11.1 | 8.95x |
| `cm_logstudent` | 6.23x | 2.02M | 9.66 | 62.9 | 6.51x |
| `ch15_m15_1` | 6.23x | 30.7k | 0.0186 | 2.09 | 112x |
| `brms_dist_sigma_re` | 6.21x | 29.4k | 0.0259 | 3.88 | 150x |
| `GLM_Binomial_model` | 6.19x | 13.3k | 0.0124 | 2.18 | 175x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 6.09x | 1.03M | 3.91 | 27.4 | 7.01x |
| `brms_mi_trunc_lb` | 6.08x | 37.9k | 0.0562 | 3.54 | 63x |
| <code>eight_schools_</code><br><code>noncentered</code> | 6.04x | 17.3k | 0.00996 | 2.08 | 209x |
| `brms_zi_negbin` | 6.02x | 20.5k | 0.0407 | 2.49 | 61.2x |
| `brms_gr_student` | 5.98x | 52.2k | 0.0297 | 4.15 | 140x |
| `ch15_m15_6` | 5.77x | 15.6k | 0.0108 | 1.81 | 168x |
| `brms_cox` | 5.74x | 30.6k | 0.0252 | 3.09 | 123x |
| `brms_mixture_theta` | 5.71x | 80.4k | 0.145 | 4.14 | 28.5x |
| <code>examplemodels_reduce_</code><br><code>sum_redcard</code> | 5.7x | 9.7k | 0.102 | 2.37 | 23.2x |
| `brms_nlf` | 5.66x | 9.42k | 0.0153 | 2.81 | 183x |
| `ch15_m15_5` | 5.63x | 21.5k | 0.0147 | 2.12 | 144x |
| `seeds_model` | 5.63x | 38.4k | 0.0207 | 2.59 | 125x |
| `brms_sar` | 5.58x | 10.9k | 0.0317 | 3.11 | 98.1x |
| `aalto_lin_std` | 5.56x | 11k | 0.00985 | 2.18 | 222x |
| `brms_sar_error` | 5.55x | 11.4k | 0.0337 | 3.25 | 96.4x |
| `extra_hurdle_poisson` | 5.55x | 8.4k | 0.0106 | 1.43 | 134x |
| `aalto_lin` | 5.54x | 18.2k | 0.0099 | 1.94 | 196x |
| `seeds_stanified_model` | 5.48x | 42.2k | 0.0216 | 2.47 | 114x |
| `brms_cumulative_probit` | 5.47x | 13.7k | 0.0234 | 2.62 | 112x |
| `ch13_m13_4nc` | 5.47x | 75.5k | 0.393 | 4.23 | 10.8x |
| `brms_arma` | 5.43x | 42.2k | 0.0445 | 3.36 | 75.6x |
| `ch14_m14_1` | 5.38x | 37.6k | 0.0645 | 5.66 | 87.7x |
| `rstanarm_polr` | 5.35x | 15.2k | 0.0382 | 5.3 | 139x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 5.33x | 33.7k | 0.177 | 5 | 28.3x |
| `ch11_m_pois` | 5.32x | 6.85k | 0.00908 | 1.31 | 145x |
| `soil_incubation` | 5.31x | 203k | 2.92 | 17.5 | 5.97x |
| `ch15_m15_2` | 5.29x | 32.4k | 0.0251 | 2.33 | 93.1x |
| `brms_re_bern` | 5.29x | 27.4k | 0.0193 | 3.54 | 184x |
| `bmgarch_ccc` | 5.28x | 62.2k | 2.07 | 23.3 | 11.3x |
| `brms_ar` | 5.26x | 10.4k | 0.0183 | 3.14 | 172x |
| `radon_county` | 5.25x | 48.8k | 1.03 | 6.41 | 6.24x |
| `GLMM1_model` | 5.25x | 32.8k | 0.238 | 3.27 | 13.7x |
| `Mh_model` | 5.22x | 53.8k | 0.528 | 4.92 | 9.31x |
| `kilpisjarvi` | 5.21x | 1.12M | 0.185 | 2.54 | 13.7x |
| `brms_me2` | 5.2x | 71.6k | 0.0806 | 5.85 | 72.6x |
| `examplemodels_sur` | 5.14x | 30.2k | 0.14 | 5 | 35.7x |
| `brms_hurdle_cumulative` | 5.12x | 11.2k | 0.0276 | 3.05 | 110x |
| `brms_mixture` | 5.11x | 303k | 0.452 | 5.79 | 12.8x |
| `logmesquite_logvolume` | 5.04x | 12.4k | 0.0102 | 1.81 | 176x |
| `stanguide_copula` | 5.02x | 13.5k | 0.0759 | 4.32 | 56.9x |
| `ctsem_ctsm_post4_100` | 5.01x | 616k | 4.88e+03 | 2.45e+04 | 5.03x |
| <code>examplemodels_bym2_</code><br><code>islands</code> | 5.01x | 474k | 0.569 | 6.38 | 11.2x |
| `ldaK2` | 5x | 19.8k | 0.454 | 4.67 | 10.3x |
| `brms_zoi_beta` | 4.97x | 12.1k | 0.0287 | 2.58 | 90.1x |
| `brms_multinomial` | 4.88x | 12.9k | 0.0402 | 2.96 | 73.7x |
| `brms_categorical_re` | 4.87x | 34.6k | 0.0684 | 4.6 | 67.3x |
| `examplemodels_sir_negbin` | 4.83x | 11.7k | 0.308 | 4.42 | 14.3x |
| `ch13_m13_7` | 4.81x | 19.9k | 0.00776 | 1.11 | 143x |
| `brms_zi_beta` | 4.78x | 10.2k | 0.0254 | 2.56 | 101x |
| `brms_rate` | 4.76x | 7.8k | 0.0112 | 2.56 | 228x |
| `bayesdfa_dfa_gp` | 4.72x | 86.1k | 0.225 | 25.4 | 113x |
| `cm_geg` | 4.72x | 54k | 0.868 | 6.77 | 7.8x |
| `brms_mi_nhanes` | 4.7x | 312k | 0.159 | 3.97 | 25x |
| `bayesdfa_dfa` | 4.63x | 171k | 0.157 | 25.1 | 160x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 4.61x | 1.45M | 2.19 | 12.8 | 5.85x |
| `lotka_volterra` | 4.6x | 75.1k | 1.74 | 10.9 | 6.28x |
| `brms_cens` | 4.6x | 10.8k | 0.0195 | 3.29 | 168x |
| <code>casestudies_splines_b_</code><br><code>spline</code> | 4.58x | 120k | 0.0749 | 3.54 | 47.3x |
| `rstanarm_glmer_nb_count` | 4.57x | 221k | 0.536 | 18 | 33.5x |
| `hierarchical_gp` | 4.56x | 352k | 3.87 | 25.5 | 6.59x |
| `hmm_gaussian` | 4.55x | 63.9k | 4.42 | 23.5 | 5.32x |
| `examplemodels_kidney` | 4.52x | 183k | 0.442 | 4.01 | 9.07x |
| `ch15_m15_3` | 4.52x | 7.74k | 0.0679 | 1.71 | 25.1x |
| `brms_re_negbin` | 4.52x | 30.3k | 0.0335 | 3.7 | 110x |
| `brms_sratio_cs` | 4.51x | 20.4k | 0.502 | 6.05 | 12x |
| `ch11_m11_5` | 4.51x | 29.3k | 0.132 | 2.44 | 18.5x |
| `brms_negbin_re` | 4.48x | 66.7k | 0.223 | 4.55 | 20.4x |
| `hbayesdm_prl_rp` | 4.48x | 49.6k | 2.53 | 15 | 5.95x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 4.47x | 33.5k | 0.584 | 14.4 | 24.6x |
| `sir` | 4.47x | 127k | 10.6 | 50.1 | 4.73x |
| `ch11_m11_9` | 4.46x | 5.08k | 0.00825 | 1.39 | 168x |
| `lsat_model` | 4.43x | 40.8k | 1.04 | 7.14 | 6.88x |
| `ch14_m14_10` | 4.4x | 11.2k | 1.25 | 8.31 | 6.64x |
| `ch15_m15_4` | 4.39x | 8.81k | 0.0651 | 1.67 | 25.7x |
| `blr` | 4.38x | 32.4k | 0.0164 | 2.02 | 123x |
| `ch13_m13_4` | 4.38x | 34.4k | 0.164 | 3.01 | 18.4x |
| `brms_gp_by_gr` | 4.38x | 59.6k | 0.17 | 8.36 | 49.3x |
| `brms_ma` | 4.37x | 11.1k | 0.0214 | 3.14 | 147x |
| `brms_cratio_cs` | 4.36x | 13.7k | 0.349 | 4.96 | 14.2x |
| `brms_hurdle_negbin` | 4.36x | 15.2k | 0.0519 | 2.43 | 46.8x |
| `ch14_m14_3` | 4.35x | 65.2k | 0.376 | 6.33 | 16.8x |
| `ch13_m13_4b` | 4.35x | 34.4k | 0.165 | 2.82 | 17.1x |
| `bym2_offset_only` | 4.29x | 202k | 6.05 | 28.7 | 4.75x |
| `ch13_m13_6` | 4.29x | 36.1k | 0.172 | 2.92 | 17x |
| `ch14_m14_11` | 4.28x | 12.7k | 2.2 | 12.2 | 5.55x |
| `ch09_m9_1_chains4` | 4.23x | 11.3k | 0.0159 | 1.95 | 123x |
| `brms_cumulative` | 4.23x | 9.89k | 0.0603 | 2.86 | 47.4x |
| `brms_gp_expquad` | 4.19x | 52.4k | 0.227 | 6.81 | 30x |
| `ch09_m9_1` | 4.18x | 11.3k | 0.0161 | 1.95 | 121x |
| `cm_exwald` | 4.15x | 68k | 2.55 | 13.7 | 5.37x |
| `brms_pois_trunc_ub` | 4.14x | 21.9k | 0.161 | 2.95 | 18.4x |
| `ch14_m14_7` | 4.13x | 143k | 1.3 | 12.6 | 9.71x |
| `ch16_m16_4` | 4.11x | 35.3k | 0.0628 | 1.94 | 31x |
| `aalto_binomb` | 4.1x | 5.61k | 0.00809 | 1.22 | 151x |
| `cm_bisa` | 4.1x | 27.9k | 0.379 | 4.34 | 11.4x |
| `aalto_grp_aov` | 4.09x | 12.5k | 0.00946 | 1.94 | 205x |
| `brms_poisson` | 4.09x | 9.85k | 0.0102 | 1.98 | 194x |
| `brms_cumulative_cs` | 4.08x | 22.3k | 0.388 | 5.06 | 13x |
| `brms_gamma` | 4.08x | 9.45k | 0.015 | 2.62 | 174x |
| `eight_schools_centered` | 4.07x | 32.4k | 0.011 | 1.78 | 162x |
| `aalto_grp_prior_mean` | 4.07x | 19.3k | 0.011 | 2.2 | 200x |
| <code>casestudies_mvgam_beta_</code><br><code>var</code> | 4.05x | 630k | 7.74 | 44.5 | 5.75x |
| `ch14_m14_9` | 4.04x | 12.5k | 1.39 | 8.53 | 6.14x |
| `nn_rbm1bJ100` † | 4.02x | 5k | 608 | 2.43e+03 | 4x |
| `rstanarm_glmer_bernoulli` | 4x | 57.3k | 0.281 | 15.4 | 54.7x |
| `stanguide_cjs_history` | 4x | 60.8k | 0.0152 | 1.92 | 127x |
| `Mth_model` | 3.99x | 33.9k | 0.894 | 6.69 | 7.48x |
| `prophet` | 3.96x | 1.66M | 36.5 | 148 | 4.06x |
| `Mtbh_model` | 3.92x | 34.3k | 0.453 | 5.47 | 12.1x |
| `irt_2pl` | 3.89x | 61.4k | 0.727 | 5.71 | 7.85x |
| `brms_shifted_lognormal` | 3.88x | 15.1k | 0.0179 | 2.82 | 157x |
| `cm_lba2` | 3.88x | 140k | 6.03 | 26.7 | 4.43x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.87x | 63.3k | 1.8 | 14.1 | 7.84x |
| `accel_gp` | 3.86x | 1.5M | 4.07 | 20 | 4.92x |
| `brms_cens_interval` | 3.83x | 8.94k | 0.0223 | 2.7 | 121x |
| `covid19imperial_v2` | 3.8x | 473k | 43.8 | 171 | 3.9x |
| `brms_pois_trunc_both` | 3.79x | 21.9k | 0.209 | 3.13 | 14.9x |
| `covid19imperial_v3` | 3.78x | 473k | 44 | 171 | 3.89x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3.77x | 27.9k | 0.135 | 3.92 | 29.1x |
| `aalto_grp_prior_mean_var` | 3.77x | 59.3k | 0.0218 | 2.95 | 135x |
| `dogs_nonhierarchical` | 3.75x | 56.4k | 0.674 | 8.3 | 12.3x |
| `ch14_m14_2` | 3.75x | 135k | 1.01 | 9.16 | 9.1x |
| `cm_loggamma` | 3.71x | 226k | 4.14 | 18.3 | 4.43x |
| `accel_splines` | 3.71x | 1.86M | 5.71 | 24.1 | 4.22x |
| `brms_sratio_plain` | 3.71x | 15.4k | 0.335 | 3.81 | 11.4x |
| `ch15_m15_7` | 3.69x | 28k | 0.108 | 5.93 | 54.7x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.69x | 887k | 2.15 | 10.9 | 5.06x |
| `brms_student` | 3.68x | 12.7k | 0.0167 | 2.7 | 161x |
| `Survey_model` | 3.67x | 11.1k | 0.215 | 2.55 | 11.9x |
| `rmsb_ormcon_probit` | 3.63x | 31.9k | 1.76 | 15.4 | 8.74x |
| `gp_pois_regr` | 3.62x | 396k | 0.351 | 5.81 | 16.6x |
| `wells_dist` | 3.6x | 26.5k | 0.364 | 3.01 | 8.28x |
| `ch13_m13_1` | 3.59x | 18.5k | 0.0169 | 1.78 | 105x |
| `brms_sratio` | 3.59x | 10.4k | 0.232 | 3.26 | 14x |
| `cm_choco` | 3.58x | 15.1k | 0.382 | 4.61 | 12.1x |
| `hier_2pl` | 3.57x | 59.4k | 7.78 | 33.6 | 4.32x |
| `cm_logweibull` | 3.55x | 90.4k | 1.09 | 6.63 | 6.09x |
| `brms_mi_lognormal` | 3.54x | 14.8k | 0.0224 | 3.45 | 154x |
| `brms_cratio` | 3.54x | 10.4k | 0.232 | 3.24 | 14x |
| <code>casestudies_mixedsolver_</code><br><code>twocpt</code> † | 3.53x | 5k | 61.5 | 224 | 3.64x |
| `GLMM_Poisson_model` | 3.53x | 75.6k | 0.0542 | 2.9 | 53.6x |
| `brms_negbin_fixed` | 3.52x | 19.4k | 0.064 | 2.44 | 38.1x |
| `diamonds` | 3.52x | 1.51M | 14.2 | 52.5 | 3.69x |
| `rmsb_ormcon_logistic` | 3.5x | 30.8k | 1.41 | 14 | 9.94x |
| `surgical_model` | 3.5x | 22.2k | 0.0141 | 2.38 | 169x |
| `ch13_m13_5` | 3.47x | 18.9k | 0.0822 | 2.33 | 28.4x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 3.47x | 47.5k | 4.61 | 18.5 | 4.02x |
| `pilots` | 3.46x | 551k | 0.17 | 2.77 | 16.3x |
| `ch14_m14_8nc` | 3.46x | 263k | 0.312 | 5.55 | 17.8x |
| `ch09_m9_3` | 3.45x | 10.8k | 0.00854 | 1.32 | 155x |
| `ch11_m11_4` | 3.44x | 16.5k | 0.0726 | 2.02 | 27.9x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.43x | 244k | 0.519 | 4.49 | 8.65x |
| `hdbayes_lm_npp` | 3.42x | 88.7k | 0.0767 | 6.66 | 86.8x |
| `ch13_m13_2` | 3.41x | 22.9k | 0.0208 | 1.98 | 95.6x |
| `cm_lba1` | 3.4x | 145k | 4.43 | 18.2 | 4.12x |
| `brms_trunc` | 3.4x | 27.2k | 0.0796 | 2.63 | 33x |
| `stanguide_changepoint` | 3.38x | 7.05k | 0.618 | 3.74 | 6.04x |
| `iohmm_reg` | 3.36x | 462k | 48.4 | 166 | 3.42x |
| `ch09_m9_2` | 3.35x | 46.7k | 0.0101 | 1.34 | 133x |
| `cm_gamma` | 3.33x | 2.01M | 23.6 | 80.1 | 3.4x |
| `brms_weights_trunc` | 3.32x | 25.1k | 0.0783 | 2.68 | 34.2x |
| `ch13_m13_3` | 3.28x | 27.8k | 0.026 | 1.9 | 73.3x |
| `brms_frechet` | 3.28x | 33.2k | 0.0457 | 2.92 | 63.9x |
| `brms_mi` | 3.27x | 15.1k | 0.0165 | 2.74 | 166x |
| `GLM_Poisson_model` | 3.25x | 29.5k | 0.0204 | 2.2 | 108x |
| `brms_weibull` | 3.23x | 10.3k | 0.0207 | 2.78 | 135x |
| `brms_gp` | 3.2x | 47.3k | 0.438 | 7.2 | 16.4x |
| `ch11_m11_10` | 3.19x | 10.7k | 0.0111 | 2.07 | 186x |
| `brms_cumulative_cloglog` | 3.15x | 20.3k | 0.0347 | 2.57 | 74.1x |
| `brms_unstr` | 3.14x | 46.4k | 0.117 | 6.68 | 57.3x |
| `cm_lnr` | 3.13x | 41.9k | 3.35 | 13.9 | 4.13x |
| `bones_model` | 3.11x | 14.7k | 0.31 | 3.19 | 10.3x |
| `cm_lognormal` | 3.08x | 68k | 1.99 | 9.09 | 4.58x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 3.06x | 99.2k | 0.814 | 4.99 | 6.13x |
| `hmm_drive_1` | 3x | 39.6k | 2.14 | 9.82 | 4.6x |
| `logistic_regression_rhs` | 2.98x | 137k | 5.78 | 20.8 | 3.6x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.97x | 71.2k | 10.2 | 34.8 | 3.41x |
| `brms_negbinomial` | 2.97x | 16.3k | 0.0209 | 2.27 | 109x |
| `cm_weibull` | 2.97x | 2.03M | 24 | 74.2 | 3.09x |
| `hbayesdm_igt_pvl_delta` | 2.96x | 112k | 2.16 | 10.2 | 4.73x |
| `cm_invgaussian` | 2.95x | 68.7k | 259 | 769 | 2.97x |
| `examplemodels_stagnant2` | 2.93x | 56.7k | 0.0274 | 2.22 | 81x |
| `arma11` | 2.92x | 11.2k | 0.0327 | 1.86 | 56.9x |
| `nn_rbm1bJ10` | 2.92x | 2.03M | 147 | 432 | 2.93x |
| `brms_mv_norescor` | 2.91x | 11.6k | 0.0138 | 2.36 | 171x |
| `2pl_latent_reg_irt` | 2.9x | 51.2k | 2.83 | 13.1 | 4.64x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.89x | 87.8k | 1.6 | 17.4 | 10.9x |
| `brms_cosy` | 2.88x | 14.7k | 0.0438 | 5.48 | 125x |
| `brms_ar_cov` | 2.87x | 11.2k | 0.0376 | 6.14 | 163x |
| `losscurve_sislob` | 2.83x | 21.3k | 0.0307 | 3.19 | 104x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.81x | 27.3k | 0.0508 | 2.5 | 49.2x |
| `brms_vonmises` | 2.8x | 730k | 0.495 | 3.92 | 7.92x |
| `gp_regr` | 2.79x | 8.82k | 0.021 | 4.32 | 206x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.79x | 30.9k | 0.284 | 4.25 | 15x |
| `dugongs_model` | 2.75x | 33.4k | 0.0224 | 1.89 | 84.2x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.75x | 51k | 0.0347 | 2.86 | 82.3x |
| `hmm_example` | 2.75x | 25.1k | 0.279 | 3.59 | 12.9x |
| `aalto_lin_std_t` | 2.74x | 13k | 0.012 | 2.38 | 198x |
| <code>casestudies_birthdays_</code><br><code>hsgp</code> | 2.71x | 269k | 3.73 | 14.9 | 3.99x |
| `brms_mv_subset` | 2.71x | 12.1k | 0.0146 | 2.4 | 164x |
| `Mb_model` | 2.71x | 11k | 0.252 | 2.69 | 10.7x |
| `examplemodels_mr_ss` | 2.71x | 9.59k | 2.24 | 8.2 | 3.65x |
| `ch11_m11_8` | 2.67x | 50.9k | 0.02 | 1.83 | 91.6x |
| `cm_invgamma` | 2.66x | 79k | 1.18 | 5.91 | 5.02x |
| `brms_categorical` | 2.66x | 11k | 0.0143 | 3.05 | 214x |
| `hmm_drive_0` | 2.65x | 24.5k | 1.36 | 7.08 | 5.22x |
| `cm_lnr_bench` | 2.64x | 40.1k | 7.46 | 23 | 3.08x |
| `cm_rdm` | 2.63x | 67.7k | 6.99 | 21.7 | 3.1x |
| `brms_threading` | 2.61x | 11.8k | 0.0122 | 2.27 | 185x |
| `multinma_smoking_re` | 2.6x | 120k | 0.174 | 16.2 | 93x |
| `ch11_m11_7` | 2.6x | 7.03k | 0.00994 | 1.68 | 169x |
| `brms_exgaussian` | 2.59x | 25.1k | 0.0344 | 2.79 | 81.1x |
| `aalto_gpareto` | 2.58x | 9.37k | 0.0105 | 1.81 | 171x |
| `brms_gaussian` | 2.49x | 10.9k | 0.0127 | 2.21 | 174x |
| `cm_betagate` | 2.49x | 11.8k | 0.309 | 3.54 | 11.4x |
| `brms_beta` | 2.47x | 8.99k | 0.0225 | 2.75 | 122x |
| `brms_skewnormal` | 2.37x | 15.5k | 0.0285 | 2.86 | 100x |
| `garch11` | 2.36x | 23.3k | 0.105 | 1.97 | 18.8x |
| `brms_dirichlet` | 2.36x | 12.6k | 0.0856 | 3.35 | 39.1x |
| `brms_custom_vint` | 2.35x | 10.5k | 0.0391 | 2.57 | 65.7x |
| `one_comp_mm_elim_abs` | 2.34x | 18.9k | 3.82 | 11.2 | 2.92x |
| `ch09_m9_5` | 2.34x | 398k | 0.0619 | 1.5 | 24.2x |
| <code>examplemodels_planetary_</code><br><code>motion</code> | 2.33x | 5.15k | 0.383 | 3.65 | 9.54x |
| `ch09_m9_4` | 2.32x | 1.55M | 0.22 | 1.88 | 8.53x |
| `brms_bernoulli` | 2.3x | 8.63k | 0.0103 | 2.13 | 206x |
| `Rate_3_model` | 2.25x | 5.2k | 0.00757 | 1.24 | 163x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 2.22x | 334k | 26.7 | 65.6 | 2.46x |
| `kronecker_gp` | 2.21x | 2M | 221 | 497 | 2.25x |
| `cm_invweibull` | 2.21x | 87.1k | 1.63 | 6.49 | 3.99x |
| `ch11_m11_6` | 2.19x | 16.7k | 0.0168 | 1.92 | 114x |
| `Rate_5_model` | 2.19x | 5.33k | 0.00847 | 1.34 | 158x |
| `ch14_m14_8` | 2.19x | 204k | 0.35 | 4.04 | 11.6x |
| `aalto_binom2` | 2.18x | 7.7k | 0.00875 | 1.34 | 153x |
| `wells_dae_model` | 2.17x | 24.2k | 0.25 | 2.74 | 11x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.13x | 11.2k | 0.122 | 2.38 | 19.6x |
| `wells_interaction_model` | 2.11x | 32.1k | 0.329 | 2.78 | 8.46x |
| `Rate_2_model` | 2.11x | 7.31k | 0.00926 | 1.36 | 147x |
| `brms_discrete_weibull` | 2.1x | 31.8k | 0.0762 | 2.47 | 32.4x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 2.08x | 42.6k | 0.478 | 9.38 | 19.6x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.08x | 21.6k | 2.31 | 7.36 | 3.18x |
| `wells_dist100ars_model` | 2.07x | 19.1k | 0.189 | 2.45 | 13x |
| `wells_daae_c_model` | 2.05x | 17.6k | 0.195 | 2.76 | 14.1x |
| `ch11_m11_11` | 2.05x | 143k | 0.0618 | 2.46 | 39.8x |
| `ch12_m12_1` | 2x | 11.8k | 0.0187 | 2.08 | 111x |
| `wells_dist100_model` | 1.99x | 11.5k | 0.112 | 2.28 | 20.4x |
| `wells_dae_inter_model` | 1.99x | 12.8k | 0.151 | 2.6 | 17.2x |
| `brms_beta_binomial` | 1.98x | 10.4k | 0.0416 | 2.64 | 63.5x |
| `Rate_1_model` | 1.96x | 4.69k | 0.00815 | 1.21 | 149x |
| `wells_dae_c_model` | 1.93x | 16.5k | 0.18 | 2.65 | 14.7x |
| `aalto_binom` | 1.91x | 5.11k | 0.00809 | 1.21 | 150x |
| `Rate_4_model` | 1.87x | 8.3k | 0.00829 | 1.36 | 164x |
| `examplemodels_ssm` | 1.86x | 186k | 0.103 | 2.39 | 23.1x |
| `stanguide_ode_adjoint` | 1.85x | 23.4k | 3.46 | 9.1 | 2.63x |
| `aalto_bern` | 1.76x | 5.11k | 0.00846 | 1.37 | 163x |
| `ch12_m12_2` | 1.71x | 64.2k | 0.057 | 2.88 | 50.5x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `63e47a9b07441081` (2026-12-31).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Not measured

- `beeguts_guts_sd`: failed; beeguts_guts_sd/gradient/0/stanli: failed (event 1894)
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 4.33x faster in Stanli than in CmdStan, against 4.80x for default CmdStan. The speedup changes by more than 10% on 167 of 414 models: it shrinks on 166 and grows on 1. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 38.6x | 9.41x |
| `brms_nonlinear` | 10.2x | 3.72x |
| `brms_nl_noloop` | 8.57x | 3.58x |
| `dogs` | 14.6x | 6.13x |
| `blr` | 4.38x | 1.85x |
| `casestudies_splines_b_spline` | 4.58x | 2.08x |
| `brms_dist_sigma` | 6.44x | 3.01x |
| `election88_full` | 7.41x | 3.52x |
| `examplemodels_sum_to_zero_binomial` | 3.77x | 1.83x |
| `brms_gamma` | 4.08x | 2.01x |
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
| `rbioacc_odetk` | log density and gradient | 3e-8 | kinked linear-interpolation RHS under ARKODE ode_rk45 (stan-dev/math PR #3453): adaptive step-control differences across the piecewise-linear forcing kink shift gradients by up to ~7.6e-9 while lp agrees to ~1.5e-11 (matching the 4x mismatch floor) |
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
CmdStan stanc and build times for 23 of 415 models were reused from the build cache and not remeasured. 11 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `brms_gr_student`, `brms_hurdle_cumulative`, `brms_hurdle_gamma`, `brms_hurdle_lognormal`, `brms_hurdle_negbin`, `brms_hurdle_pois`, `brms_index_mi`, `brms_invgaussian`, `brms_logistic_normal`, `logearn_height` are from run `aec8838c62f1b106` (2027-01-01). `arma11` is from run `5554a7c6a2c8466b` (2027-01-01).

Stanli timings in the loop-vectorization comparison are from the default run. The CmdStan timings with loop vectorization are reused from run `5a2416a79cc988ea` (2027-01-01).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->415<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`3b6388640347e3f2c948a67dff2d6dd1b7b92a40`<!--/gen-->; tracked differences and executable hashes in manifests |
| Default reference compiler | Stock stanc3 v2.40.0 (`STANC3_UPSTREAM_SHA`), no additional flags; Stanli compiles with the seantalts/stanc3 fork (`STANC3_SRC_SHA`) |
| CmdStan | <!--gen:benchmark_cmdstan-->2.40.0, `a170029c337f9795047c6fe71677519f9dbddd1f`<!--/gen--> |
| Stan Math | <!--gen:benchmark_stan_math-->`5263acd3a072d5a838ce842d969fa9afdf49b9d9`<!--/gen--> |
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
