# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.69x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.51x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->36x<!--/gen--> faster**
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
| `ch12_m12_4` | 4.04e+03x | 18.6k | 0.0268 | 44.1 | 1.65e+03x |
| `aalto_poisson_hurdle` | 413x | 6.92k | 0.0152 | 2.31 | 152x |
| `ch12_m12_3` | 161x | 10.8k | 0.0125 | 1.59 | 127x |
| `ch12_m12_3_alt` | 149x | 11k | 0.0116 | 1.58 | 136x |
| `M0_model` | 105x | 7.46k | 0.0126 | 1.71 | 136x |
| `examplemodels_dlm_nile` | 78x | 10.1k | 0.0309 | 9.94 | 322x |
| `nes_logit_model` | 59.4x | 17.8k | 0.00998 | 2.06 | 207x |
| `Mt_model` | 43.9x | 11k | 0.0173 | 2.68 | 155x |
| `radon_pooled` | 33.6x | 9.33k | 0.113 | 4.73 | 41.6x |
| `arK` | 30.8x | 59.1k | 0.0357 | 2.54 | 71.1x |
| `aalto_poisson_simple` | 29.8x | 5.02k | 0.00955 | 1.56 | 163x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.8x | 19k | 3.27 | 94.2 | 28.8x |
| `brms_com_poisson` | 24x | 42.5k | 0.0688 | 3.66 | 53.2x |
| `gpcm_latent_reg_irt` | 22.4x | 69k | 4.59 | 104 | 22.8x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.6x | 100k | 2.82 | 63.1 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.6x | 77.7k | 2.17 | 48.6 | 22.4x |
| `ch12_m12_7` | 18.9x | 48.6k | 6.77 | 130 | 19.2x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.8x | 50.6k | 1.24 | 24.8 | 20x |
| `radon_county_intercept` | 18.4x | 62.8k | 1.5 | 29.9 | 19.9x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.2x | 81.2k | 2.05 | 38.8 | 19x |
| `ch12_m12_5` | 18.1x | 37.4k | 5.66 | 105 | 18.5x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18x | 28.5k | 13.3 | 255 | 19.1x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.9x | 52.9k | 1.35 | 25.4 | 18.8x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.7x | 102k | 2.61 | 48 | 18.4x |
| `ctsem_ctsm_400` | 16.5x | 1.89M | 2.28e+03 | 3.75e+04 | 16.4x |
| `ctsem_ctsm` | 16.4x | 1.08M | 132 | 2.29e+03 | 17.3x |
| `brms_zi_asymlaplace` | 16.4x | 28.3k | 0.0207 | 2.54 | 123x |
| `logearn_interaction_z` | 15.2x | 22k | 0.0483 | 2.5 | 51.8x |
| `logearn_interaction` | 15x | 322k | 0.577 | 10.3 | 17.9x |
| `brms_asymlaplace` | 14.7x | 23.4k | 0.0176 | 2.45 | 139x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.53 | 55.5 | 15.7x |
| `logearn_height_male` | 14.4x | 189k | 0.278 | 5.52 | 19.9x |
| `ch12_m12_6` | 14.3x | 111k | 22.3 | 316 | 14.2x |
| `brms_custom_vreal` | 14.1x | 10.2k | 0.0126 | 2.34 | 185x |
| `ch16_m16_1` | 14x | 301k | 0.596 | 10.2 | 17.1x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.4x | 47.3k | 1.07 | 15.6 | 14.6x |
| `ch14_m14_5` | 13.4x | 12k | 0.0196 | 1.88 | 95.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.2x | 68.5k | 1.54 | 21.9 | 14.3x |
| `logearn_logheight_male` | 13x | 715k | 1.03 | 14.9 | 14.5x |
| `rbioacc_odetk` | 12.6x | 20.4k | 0.431 | 10.5 | 24.4x |
| `cm_betadiscrete` | 12.5x | 9.91k | 1.84 | 26.4 | 14.3x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.02 | 14.9 | 14.6x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.3x | 125k | 4.84 | 61.5 | 12.7x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.33 | 29.8 | 12.8x |
| `brms_hurdle_lognormal` | 11.2x | 12.5k | 0.0176 | 2.42 | 137x |
| `kidscore_interaction_z` | 11x | 24k | 0.0307 | 2.09 | 67.9x |
| `ch09_m5_8s2` | 10.9x | 1.11M | 0.235 | 4.22 | 18x |
| `ch09_m5_8s` | 10.8x | 1.37M | 0.28 | 4.69 | 16.8x |
| `kidscore_interaction_c2` | 10.7x | 17.7k | 0.0254 | 1.95 | 76.7x |
| `nes` | 10.5x | 90.8k | 0.654 | 8.61 | 13.2x |
| `ch14_m14_6x` | 10.4x | 21.6k | 0.242 | 8.52 | 35.3x |
| `ch14_m14_6` | 10.4x | 21.6k | 0.245 | 8.51 | 34.7x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0227 | 1.94 | 85.3x |
| `kidscore_interaction` | 10.3x | 178k | 0.171 | 3.45 | 20.2x |
| `kidscore_mom_work` | 10.3x | 40.5k | 0.0462 | 2.08 | 45x |
| `brms_logistic_normal` | 10.2x | 13.6k | 0.0431 | 5.57 | 129x |
| `ch14_m14_4x` | 9.71x | 9.05k | 0.0147 | 1.76 | 120x |
| `ch14_m14_4` | 9.64x | 9.05k | 0.015 | 1.76 | 118x |
| `brms_se` | 9.43x | 7.2k | 0.0113 | 2.33 | 206x |
| `earn_height` | 9.38x | 150k | 0.18 | 3.31 | 18.4x |
| `logearn_height` | 9.35x | 138k | 0.167 | 3.1 | 18.6x |
| `log10earn_height` | 9.24x | 143k | 0.173 | 3.12 | 18x |
| `walker_rw1_model` | 9.1x | 16.9k | 0.174 | 5.99 | 34.5x |
| `multi_occupancy` | 9.1x | 98.9k | 0.704 | 11.1 | 15.8x |
| `normal_mixture_k` | 9.05x | 243k | 10.5 | 96.9 | 9.26x |
| `rats_model` | 9.01x | 54.5k | 0.044 | 2.14 | 48.6x |
| `dogs` | 8.97x | 20.7k | 0.178 | 4.04 | 22.7x |
| `rstanarm_glm_gaussian` | 8.87x | 14.9k | 0.0743 | 23.6 | 318x |
| `brms_fcor` | 8.58x | 9.87k | 0.0263 | 3.93 | 150x |
| `cm_ddm` | 8.56x | 44.5k | 314 | 2.68e+03 | 8.53x |
| `kidscore_momhsiq` | 8.53x | 90.5k | 0.0755 | 2.31 | 30.5x |
| `brms_binomial` | 8.47x | 7.52k | 0.0129 | 2.42 | 188x |
| `examplemodels_arch1` | 8.15x | 13.8k | 0.0171 | 1.34 | 78x |
| `brms_weights` | 8.08x | 9.98k | 0.0137 | 2.33 | 170x |
| `brms_mo_simo_prior` | 8.05x | 21.3k | 0.0205 | 2.88 | 140x |
| `brms_nonlinear` | 7.88x | 10.9k | 0.0148 | 2.74 | 185x |
| `mesquite` | 7.85x | 160k | 0.0499 | 2.17 | 43.6x |
| `logmesquite_logvash` | 7.84x | 93.7k | 0.0297 | 2.29 | 77.2x |
| `logmesquite_logvas` | 7.84x | 92.3k | 0.0342 | 2.35 | 68.7x |
| `logmesquite` | 7.76x | 56.4k | 0.0255 | 2.02 | 79.1x |
| `brms_mono` | 7.65x | 20.4k | 0.0197 | 2.85 | 145x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.51x | 8.49k | 0.0113 | 2.54 | 225x |
| `hdbayes_pwe_npp` | 7.48x | 28.1k | 0.0494 | 3.78 | 76.5x |
| `brms_car_icar` | 7.47x | 1.7M | 0.392 | 6.08 | 15.5x |
| `sesame_one_pred_a` | 7.4x | 15.5k | 0.0133 | 1.61 | 121x |
| `brms_car_esicar` | 7.35x | 28.9k | 0.0217 | 3.4 | 157x |
| `brms_spline_s` | 7.33x | 37.6k | 0.0215 | 3.36 | 156x |
| `brms_mv_rescor` | 7.24x | 13.3k | 0.03 | 5.25 | 175x |
| `logmesquite_logva` | 7.1x | 58.7k | 0.019 | 2.02 | 106x |
| `brms_gp_approx` | 7.06x | 34k | 0.0241 | 4.15 | 173x |
| `examplemodels_ms` | 7.01x | 27.4k | 10.9 | 77.5 | 7.11x |
| `ch15_m15_8` | 6.94x | 10.7k | 0.0242 | 1.84 | 76.1x |
| `brms_nl_noloop` | 6.93x | 52.6k | 0.0266 | 2.87 | 108x |
| `mlumr_survival_relaxed` | 6.81x | 96.9k | 1.97 | 18.8 | 9.54x |
| `ch13_m13_7nc` | 6.81x | 7.88k | 0.00894 | 1.21 | 136x |
| `brms_wiener` | 6.79x | 14.7k | 0.0672 | 2.85 | 42.4x |
| `brms_hurdle_gamma` | 6.78x | 13.3k | 0.0207 | 2.42 | 117x |
| `brms_s_by` | 6.72x | 70.7k | 0.0687 | 5.08 | 74x |
| `ch15_m15_9` | 6.7x | 11.3k | 0.0256 | 2.01 | 78.6x |
| `kidscore_momiq` | 6.66x | 60.1k | 0.0447 | 1.87 | 41.8x |
| `brms_pois_re` | 6.58x | 192k | 0.216 | 4.97 | 23x |
| `brms_lognormal` | 6.58x | 8.28k | 0.0132 | 2.55 | 193x |
| `brms_spline_t2` | 6.57x | 38.1k | 0.0319 | 3.88 | 122x |
| `ch09_mp` | 6.42x | 38.9k | 0.00788 | 1.16 | 148x |
| `brms_s_cc` | 6.36x | 30.5k | 0.0186 | 3.19 | 171x |
| `brms_re_pois` | 6.34x | 30k | 0.0196 | 3.4 | 173x |
| `brms_mm_weights` | 6.31x | 27.8k | 0.0212 | 3.57 | 168x |
| `brms_mm` | 6.31x | 26.6k | 0.0211 | 3.57 | 169x |
| `kidscore_momhs` | 6.28x | 24.8k | 0.0235 | 1.73 | 73.7x |
| `multinma_ndmm_mspline` | 6.27x | 35.4k | 0.214 | 27.7 | 129x |
| `brms_zi_binomial` | 6.2x | 10.2k | 0.0184 | 2.24 | 122x |
| `walker_rw1_model_naive` | 6.12x | 453k | 1.27 | 11 | 8.67x |
| `brms_me` | 6.1x | 57.9k | 0.0317 | 3.07 | 96.6x |
| `brms_car` | 6.08x | 30.6k | 0.0243 | 3.27 | 134x |
| `brms_t2_by` | 6.02x | 36.4k | 0.0497 | 4.89 | 98.5x |
| `beeguts_guts_sd` | 5.96x | 18.9k | 3.18 | 23.4 | 7.38x |
| `brms_pois_fixed` | 5.92x | 24k | 0.0211 | 2.16 | 102x |
| `oncobayes2_blrm_exnex_sa` | 5.85x | 25.3k | 0.0631 | 12.5 | 198x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.83x | 17.3k | 0.0103 | 2.27 | 221x |
| `brms_invgaussian` | 5.76x | 16.3k | 0.0158 | 2.55 | 162x |
| `brms_me2_nomecor` | 5.75x | 50.4k | 0.0426 | 3.41 | 80.1x |
| `brms_cumulative_cauchit` | 5.71x | 20.7k | 0.0243 | 2.56 | 106x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.69x | 23.8k | 0.0765 | 2.6 | 34x |
| `brms_pois_re2` | 5.65x | 173k | 0.358 | 5.98 | 16.7x |
| `seeds_centered_model` | 5.64x | 41.5k | 0.025 | 2.75 | 110x |
| `election88_full` | 5.54x | 429k | 73.6 | 409 | 5.57x |
| `aalto_lin_std` | 5.53x | 11k | 0.011 | 2.28 | 207x |
| `brms_re_gauss` | 5.51x | 29.1k | 0.0195 | 3.46 | 178x |
| `aalto_lin` | 5.5x | 18.2k | 0.0103 | 2.04 | 198x |
| `GLM_Binomial_model` | 5.5x | 13.3k | 0.013 | 2.3 | 176x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.5x | 1.03M | 3.93 | 25.1 | 6.38x |
| `bmgarch_bekk_arma` | 5.48x | 414k | 34.2 | 204 | 5.95x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.44x | 163k | 8.44 | 65.7 | 7.79x |
| `brms_dist_sigma_re` | 5.43x | 29.4k | 0.0259 | 3.83 | 148x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.43x | 192k | 9.9 | 73.8 | 7.45x |
| `brms_gr_by` | 5.35x | 33.2k | 0.0219 | 3.85 | 175x |
| `brms_re_slope` | 5.32x | 53.4k | 0.0381 | 5.88 | 154x |
| `ch15_m15_1` | 5.31x | 30.7k | 0.0206 | 2.21 | 107x |
| `dogs_hierarchical` | 5.28x | 9.37k | 0.0879 | 2.03 | 23.1x |
| `brms_acat` | 5.22x | 12.2k | 0.35 | 4.5 | 12.8x |
| `brms_mmc` | 5.15x | 35.4k | 0.0414 | 6.06 | 146x |
| `brms_gauss_re` | 5.14x | 41.3k | 0.0498 | 3.95 | 79.3x |
| `brms_gp_by_approx` | 5.11x | 37.2k | 0.0389 | 5.01 | 129x |
| `brms_dist_sigma` | 5.1x | 10.7k | 0.0157 | 2.68 | 170x |
| `brms_hurdle_cumulative` | 5.08x | 11.2k | 0.0291 | 3.06 | 105x |
| `brms_cox_cens` | 5.06x | 22.1k | 0.0267 | 4.03 | 151x |
| `ch15_m15_6` | 5.06x | 15.6k | 0.0122 | 1.92 | 157x |
| `ch15_m15_5` | 5.01x | 21.5k | 0.016 | 2.23 | 139x |
| `brms_mv_shared_re` | 4.99x | 36.8k | 0.0404 | 6.17 | 153x |
| `low_dim_gauss_mix` | 4.98x | 14k | 0.31 | 3.5 | 11.3x |
| `brms_acat_cs` | 4.97x | 18.3k | 0.64 | 7.01 | 10.9x |
| `brms_index_mi` | 4.94x | 18.6k | 0.0196 | 3.08 | 158x |
| `ch13_m13_7` | 4.92x | 19.9k | 0.00836 | 1.18 | 141x |
| `ldaK2` | 4.86x | 19.8k | 0.462 | 4.75 | 10.3x |
| `ch15_m15_2` | 4.83x | 32.4k | 0.027 | 2.49 | 92.1x |
| `seeds_stanified_model` | 4.82x | 42.2k | 0.0243 | 2.41 | 99x |
| `brms_arma` | 4.82x | 42.2k | 0.048 | 3.36 | 70.1x |
| `seeds_model` | 4.8x | 38.4k | 0.0236 | 2.49 | 105x |
| `brms_gr_student` | 4.78x | 52.2k | 0.0333 | 4.14 | 124x |
| `brms_cumulative_probit` | 4.72x | 13.7k | 0.0253 | 2.63 | 104x |
| `dogs_log` | 4.64x | 12.1k | 0.14 | 2.73 | 19.5x |
| `extra_hurdle_poisson` | 4.63x | 8.4k | 0.00967 | 1.47 | 152x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.62x | 44.4k | 0.994 | 6.33 | 6.37x |
| `hbayesdm_gng_m4` | 4.62x | 67.7k | 5.74 | 32.9 | 5.73x |
| `brms_zi_poisson` | 4.58x | 11.5k | 0.0183 | 2.2 | 120x |
| `GLMM1_model` | 4.55x | 32.8k | 0.248 | 3.31 | 13.3x |
| `brms_re_bern` | 4.54x | 27.4k | 0.0213 | 3.54 | 166x |
| `brms_mixture` | 4.54x | 303k | 0.465 | 5.7 | 12.3x |
| `brms_cox` | 4.52x | 30.6k | 0.0281 | 3.08 | 109x |
| `brms_hurdle_pois` | 4.51x | 10.4k | 0.0236 | 2.22 | 93.8x |
| `ch11_m_pois` | 4.5x | 6.85k | 0.00904 | 1.4 | 154x |
| `brms_gev` | 4.49x | 12.2k | 0.026 | 2.68 | 103x |
| `kilpisjarvi` | 4.48x | 1.12M | 0.185 | 2.34 | 12.6x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.48x | 34.3k | 0.191 | 13 | 68.2x |
| `brms_me2` | 4.46x | 71.6k | 0.0834 | 5.99 | 71.7x |
| `brms_multinomial` | 4.44x | 12.9k | 0.0439 | 3.03 | 69x |
| `brms_mi_trunc_lb` | 4.43x | 37.9k | 0.0674 | 3.51 | 52.1x |
| `brms_rate` | 4.32x | 7.8k | 0.0125 | 2.46 | 197x |
| `brms_nlf` | 4.31x | 9.42k | 0.0172 | 2.82 | 164x |
| `brms_categorical_re` | 4.3x | 34.6k | 0.0728 | 4.62 | 63.5x |
| `logmesquite_logvolume` | 4.29x | 12.4k | 0.0104 | 1.8 | 173x |
| `normal_mixture` | 4.25x | 7.96k | 0.169 | 2.02 | 12x |
| `brms_sar` | 4.25x | 10.9k | 0.034 | 3 | 88.2x |
| `ch14_m14_1` | 4.24x | 37.6k | 0.0749 | 6.71 | 89.6x |
| `brms_ar` | 4.22x | 10.4k | 0.0187 | 3.12 | 167x |
| `ldaK5` | 4.18x | 1.76M | 2.52e+03 | 1.05e+04 | 4.18x |
| `nn_rbm1bJ100` † | 4.07x | 5k | 583 | 2.36e+03 | 4.05x |
| `brms_gp_matern32` | 4.06x | 133k | 0.954 | 10.3 | 10.8x |
| `brms_sar_error` | 4.01x | 11.4k | 0.0368 | 3.06 | 83.1x |
| `aalto_grp_prior_mean` | 3.99x | 19.3k | 0.011 | 2.14 | 195x |
| `aalto_grp_aov` | 3.97x | 12.5k | 0.00965 | 2.03 | 210x |
| `radon_county` | 3.94x | 48.8k | 1.06 | 6.01 | 5.69x |
| `stanguide_copula` | 3.9x | 13.5k | 0.0959 | 4.18 | 43.6x |
| `eight_schools_centered` | 3.88x | 32.4k | 0.0125 | 1.92 | 154x |
| `cm_exgaussian` | 3.88x | 14k | 0.148 | 3.25 | 22x |
| `brms_mixture_theta` | 3.82x | 80.4k | 0.194 | 4.07 | 21x |
| `bayesdfa_dfa_gp` | 3.79x | 86.1k | 0.261 | 32.5 | 124x |
| `ch09_m9_3` | 3.77x | 10.8k | 0.00875 | 1.41 | 161x |
| `ch09_m9_2` | 3.74x | 46.7k | 0.00938 | 1.41 | 151x |
| `ch11_m11_9` | 3.73x | 5.08k | 0.00849 | 1.49 | 175x |
| `blr` | 3.71x | 32.4k | 0.0172 | 2.14 | 124x |
| `bym2_offset_only` | 3.7x | 202k | 6.01 | 25.3 | 4.21x |
| `ctsem_ctsm_post4_100` | 3.68x | 616k | 7.41e+03 | 2.74e+04 | 3.7x |
| `brms_cens` | 3.66x | 10.8k | 0.0218 | 3.17 | 145x |
| `Mth_model` | 3.66x | 33.9k | 0.934 | 6.8 | 7.28x |
| `lsat_model` | 3.66x | 40.8k | 1.07 | 6.46 | 6.02x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.66x | 33.7k | 0.232 | 4.89 | 21.1x |
| `sir` | 3.65x | 127k | 8.96 | 35.6 | 3.97x |
| `brms_zoi_beta` | 3.62x | 12.1k | 0.0357 | 2.57 | 71.9x |
| `Mh_model` | 3.56x | 53.8k | 0.596 | 4.35 | 7.3x |
| `ch14_m14_7` | 3.54x | 143k | 1.39 | 13.4 | 9.7x |
| `brms_ma` | 3.52x | 11.1k | 0.0212 | 3.14 | 148x |
| `examplemodels_kidney` | 3.51x | 183k | 0.511 | 4.63 | 9.07x |
| `bayesdfa_dfa` | 3.48x | 171k | 0.207 | 32.2 | 155x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.47x | 1.45M | 2.49 | 11 | 4.44x |
| `ch16_m16_4` | 3.47x | 35.3k | 0.0657 | 2.03 | 30.9x |
| `accel_gp` | 3.44x | 1.5M | 4.02 | 18.4 | 4.59x |
| `brms_zi_beta` | 3.43x | 10.2k | 0.0317 | 2.53 | 79.7x |
| `dogs_nonhierarchical` | 3.43x | 56.4k | 0.727 | 8.82 | 12.1x |
| `Survey_model` | 3.43x | 11.1k | 0.226 | 2.64 | 11.7x |
| `brms_re_negbin` | 3.42x | 30.3k | 0.037 | 3.68 | 99.3x |
| `hierarchical_gp` | 3.41x | 352k | 4.5 | 24 | 5.33x |
| `soil_incubation` | 3.4x | 203k | 2.73 | 11.5 | 4.19x |
| `Mtbh_model` | 3.39x | 34.3k | 0.473 | 5.79 | 12.2x |
| `examplemodels_sur` | 3.39x | 30.2k | 0.209 | 4.82 | 23x |
| `aalto_grp_prior_mean_var` | 3.37x | 59.3k | 0.0237 | 3.03 | 128x |
| `brms_negbin_re` | 3.37x | 66.7k | 0.272 | 4.8 | 17.7x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.35x | 63.3k | 1.92 | 13.7 | 7.16x |
| `brms_gp_by_gr` | 3.26x | 59.6k | 0.203 | 8.65 | 42.7x |
| `aalto_binomb` | 3.25x | 5.61k | 0.00803 | 1.28 | 159x |
| `brms_gamma` | 3.24x | 9.45k | 0.0155 | 2.6 | 168x |
| `brms_mi_nhanes` | 3.23x | 312k | 0.193 | 4.16 | 21.5x |
| `brms_unstr` | 3.22x | 46.4k | 0.109 | 6.77 | 61.9x |
| `brms_student` | 3.21x | 12.7k | 0.0168 | 2.71 | 161x |
| `hmm_drive_1` | 3.2x | 39.6k | 1.93 | 10.1 | 5.22x |
| `brms_shifted_lognormal` | 3.19x | 15.1k | 0.0197 | 2.79 | 141x |
| `stanguide_cjs_history` | 3.19x | 60.8k | 0.0169 | 1.86 | 110x |
| `cm_exwald` | 3.17x | 68k | 2.87 | 12.3 | 4.3x |
| `lotka_volterra` | 3.16x | 75.1k | 1.46 | 7.76 | 5.32x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.16x | 33.5k | 0.745 | 14.6 | 19.6x |
| `pilots` | 3.15x | 551k | 0.17 | 2.68 | 15.8x |
| `brms_pois_trunc_ub` | 3.14x | 21.9k | 0.192 | 2.88 | 15x |
| `ch09_m9_1` | 3.12x | 11.3k | 0.0185 | 2.04 | 111x |
| `brms_cens_interval` | 3.12x | 8.94k | 0.024 | 2.61 | 109x |
| `ch09_m9_1_chains4` | 3.12x | 11.3k | 0.0181 | 2.04 | 113x |
| `accel_splines` | 3.11x | 1.86M | 5.62 | 21 | 3.74x |
| `prophet` | 3.09x | 1.66M | 40 | 126 | 3.15x |
| `hier_2pl` | 3.05x | 59.4k | 8.47 | 32.2 | 3.79x |
| `cm_bisa` | 3.05x | 27.9k | 0.436 | 4.42 | 10.1x |
| `wells_dist` | 3.04x | 26.5k | 0.37 | 2.79 | 7.54x |
| `covid19imperial_v3` | 3.03x | 473k | 56 | 177 | 3.16x |
| `brms_poisson` | 3.02x | 9.85k | 0.0118 | 1.91 | 162x |
| `covid19imperial_v2` | 3.01x | 473k | 56.9 | 177 | 3.1x |
| `cm_logstudent` | 3x | 2.02M | 18.3 | 57.8 | 3.17x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.99x | 887k | 2.28 | 9.82 | 4.31x |
| `irt_2pl` | 2.99x | 61.4k | 0.736 | 5.13 | 6.96x |
| `brms_cumulative` | 2.95x | 9.89k | 0.0833 | 2.82 | 33.8x |
| `ch14_m14_10` | 2.93x | 11.2k | 1.77 | 8.36 | 4.71x |
| `GLMM_Poisson_model` | 2.91x | 75.6k | 0.0544 | 3.02 | 55.5x |
| `brms_mi_lognormal` | 2.89x | 14.8k | 0.0226 | 3.47 | 154x |
| `arma11` | 2.88x | 11.2k | 0.0314 | 1.96 | 62.5x |
| `surgical_model` | 2.85x | 22.2k | 0.0151 | 2.23 | 147x |
| `cm_geg` | 2.83x | 54k | 1.27 | 6.5 | 5.14x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.83x | 99.2k | 0.816 | 4.66 | 5.72x |
| `rmsb_ormcon_logistic` | 2.82x | 30.8k | 1.64 | 14.1 | 8.58x |
| `ch14_m14_3` | 2.8x | 65.2k | 0.504 | 6.63 | 13.2x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.8x | 27.9k | 0.155 | 3.84 | 24.7x |
| `brms_hurdle_negbin` | 2.8x | 15.2k | 0.0517 | 2.39 | 46.2x |
| `nn_rbm1bJ10` | 2.79x | 2.03M | 144 | 408 | 2.83x |
| `ch14_m14_9` | 2.75x | 12.5k | 2.01 | 8.71 | 4.33x |
| `ch11_m11_10` | 2.75x | 10.7k | 0.0117 | 2.24 | 192x |
| `rmsb_ormcon_probit` | 2.74x | 31.9k | 2.13 | 15.3 | 7.19x |
| `rstanarm_glmer_bernoulli` | 2.74x | 57.3k | 0.414 | 15.4 | 37.3x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.73x | 51k | 0.0351 | 2.82 | 80.3x |
| `cm_lba2` | 2.73x | 140k | 7.3 | 24.1 | 3.29x |
| `ch15_m15_7` | 2.72x | 28k | 0.145 | 7.08 | 48.7x |
| `bmgarch_ccc` | 2.72x | 62.2k | 3.61 | 23.7 | 6.58x |
| `hmm_gaussian` | 2.72x | 63.9k | 6.78 | 22.1 | 3.26x |
| `brms_pois_trunc_both` | 2.69x | 21.9k | 0.276 | 3.28 | 11.9x |
| `diamonds` | 2.69x | 1.51M | 18.4 | 52.2 | 2.84x |
| `logistic_regression_rhs` | 2.68x | 137k | 5.51 | 18.4 | 3.34x |
| `cm_logweibull` | 2.67x | 90.4k | 1.29 | 6.5 | 5.03x |
| `ch14_m14_11` | 2.67x | 12.7k | 3.21 | 11.7 | 3.64x |
| `iohmm_reg` | 2.63x | 462k | 60.7 | 165 | 2.73x |
| `ch13_m13_4nc` | 2.63x | 75.5k | 0.676 | 4.03 | 5.96x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.61x | 47.5k | 4.89 | 16.4 | 3.34x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.6x | 27.3k | 0.0517 | 2.35 | 45.5x |
| `aalto_lin_std_t` | 2.59x | 13k | 0.0133 | 2.53 | 190x |
| `hmm_drive_0` | 2.59x | 24.5k | 1.37 | 7.47 | 5.45x |
| `brms_categorical` | 2.59x | 11k | 0.0163 | 3.17 | 194x |
| `2pl_latent_reg_irt` | 2.58x | 51.2k | 2.85 | 12.6 | 4.41x |
| `GLM_Poisson_model` | 2.58x | 29.5k | 0.0216 | 2.31 | 107x |
| `ch14_m14_8nc` | 2.55x | 263k | 0.39 | 5.98 | 15.3x |
| `ch15_m15_3` | 2.54x | 7.74k | 0.0998 | 1.75 | 17.5x |
| `ch15_m15_4` | 2.54x | 8.81k | 0.0944 | 1.74 | 18.4x |
| `hdbayes_lm_npp` | 2.53x | 88.7k | 0.0956 | 6.48 | 67.8x |
| `examplemodels_stagnant2` | 2.52x | 56.7k | 0.0283 | 2.05 | 72.6x |
| `stanguide_changepoint` | 2.52x | 7.05k | 0.704 | 3.88 | 5.5x |
| `brms_negbin_fixed` | 2.5x | 19.4k | 0.0815 | 2.59 | 31.8x |
| `brms_zi_negbin` | 2.5x | 20.5k | 0.05 | 2.37 | 47.5x |
| `brms_frechet` | 2.5x | 33.2k | 0.0515 | 2.9 | 56.3x |
| `gp_pois_regr` | 2.49x | 396k | 0.464 | 6.19 | 13.4x |
| `losscurve_sislob` | 2.48x | 21.3k | 0.0354 | 3.18 | 89.7x |
| `brms_mi` | 2.45x | 15.1k | 0.018 | 2.72 | 151x |
| `brms_cumulative_cs` | 2.45x | 22.3k | 0.568 | 4.99 | 8.79x |
| `cm_loggamma` | 2.42x | 226k | 5.15 | 15.7 | 3.05x |
| `brms_cratio_cs` | 2.42x | 13.7k | 0.591 | 5.02 | 8.49x |
| `cm_gamma` | 2.4x | 2.01M | 29.1 | 71.7 | 2.46x |
| `brms_negbinomial` | 2.4x | 1.49M | 0.924 | 4.39 | 4.76x |
| `hmm_example` | 2.38x | 25.1k | 0.306 | 3.86 | 12.6x |
| `brms_weibull` | 2.37x | 10.3k | 0.0246 | 2.76 | 112x |
| `brms_sratio_cs` | 2.36x | 20.4k | 0.895 | 5.98 | 6.68x |
| `ch09_m9_5` | 2.35x | 398k | 0.0617 | 1.57 | 25.4x |
| `Mb_model` | 2.33x | 11k | 0.267 | 2.83 | 10.6x |
| `ch09_m9_4` | 2.33x | 1.55M | 0.213 | 1.92 | 9.02x |
| `brms_dirichlet` | 2.32x | 12.6k | 0.0848 | 3.38 | 39.8x |
| `ch14_m14_2` | 2.31x | 135k | 1.38 | 9.75 | 7.08x |
| `bones_model` | 2.3x | 14.7k | 0.357 | 3.29 | 9.21x |
| `brms_sratio` | 2.27x | 10.4k | 0.345 | 3.2 | 9.28x |
| `ch11_m11_8` | 2.26x | 50.9k | 0.0212 | 1.89 | 89.5x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.25x | 244k | 0.75 | 4.3 | 5.74x |
| `aalto_gpareto` | 2.25x | 9.37k | 0.0114 | 1.81 | 159x |
| `examplemodels_mr_ss` | 2.24x | 9.59k | 2.49 | 7.71 | 3.1x |
| `ch13_m13_2` | 2.23x | 22.9k | 0.0247 | 2.11 | 85.5x |
| `Rate_3_model` | 2.23x | 5.2k | 0.00862 | 1.28 | 149x |
| `brms_cratio` | 2.23x | 10.4k | 0.348 | 3.17 | 9.12x |
| `Rate_5_model` | 2.22x | 5.33k | 0.00874 | 1.38 | 158x |
| `cm_lba1` | 2.22x | 145k | 6.06 | 16.8 | 2.77x |
| `brms_sratio_plain` | 2.22x | 15.4k | 0.522 | 3.72 | 7.13x |
| `brms_exgaussian` | 2.21x | 25.1k | 0.0327 | 2.8 | 85.8x |
| `cm_weibull` | 2.21x | 2.03M | 29.6 | 67.9 | 2.3x |
| `cm_invgamma` | 2.19x | 79k | 1.32 | 5.99 | 4.56x |
| `ch13_m13_1` | 2.18x | 18.5k | 0.0202 | 1.92 | 95.3x |
| `one_comp_mm_elim_abs` | 2.18x | 18.9k | 4.07 | 11.1 | 2.72x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.16x | 87.8k | 2.04 | 17.4 | 8.56x |
| `brms_skewnormal` | 2.15x | 15.5k | 0.0294 | 2.85 | 96.8x |
| `cm_lnr` | 2.14x | 41.9k | 4.2 | 12.6 | 3x |
| `brms_cosy` | 2.13x | 14.7k | 0.0519 | 5.53 | 107x |
| `ch13_m13_3` | 2.13x | 27.8k | 0.0311 | 2.02 | 64.7x |
| `brms_weights_trunc` | 2.12x | 25.1k | 0.097 | 2.64 | 27.3x |
| `cm_lognormal` | 2.12x | 68k | 2.52 | 8.62 | 3.42x |
| `cm_invgaussian` | 2.12x | 68.7k | 325 | 693 | 2.13x |
| `brms_ar_cov` | 2.11x | 11.2k | 0.0467 | 6.2 | 133x |
| `cm_choco` | 2.1x | 15.1k | 0.572 | 4.8 | 8.39x |
| `cm_rdm` | 2.1x | 67.7k | 7.85 | 20.3 | 2.58x |
| `kronecker_gp` | 2.1x | 2M | 219 | 467 | 2.13x |
| `brms_mv_norescor` | 2.09x | 11.6k | 0.0158 | 2.3 | 145x |
| `brms_gp_expquad` | 2.09x | 52.4k | 0.39 | 7.36 | 18.9x |
| `brms_trunc` | 2.08x | 27.2k | 0.102 | 2.59 | 25.3x |
| `brms_custom_vint` | 2.07x | 10.5k | 0.0411 | 2.41 | 58.8x |
| `hbayesdm_prl_rp` | 2.07x | 49.6k | 4.91 | 13.7 | 2.79x |
| `rstanarm_glmer_nb_count` | 2.07x | 221k | 1.15 | 17.7 | 15.5x |
| `wells_dae_model` | 2.07x | 24.2k | 0.255 | 2.55 | 10x |
| `brms_mv_subset` | 2.06x | 12.1k | 0.0163 | 2.3 | 141x |
| `multinma_smoking_re` | 2.05x | 120k | 0.212 | 16.5 | 77.5x |
| `ch11_m11_7` | 2.04x | 7.03k | 0.00988 | 1.77 | 179x |
| `garch11` | 2.04x | 23.3k | 0.106 | 2.08 | 19.6x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.04x | 11.2k | 0.123 | 2.37 | 19.2x |
| `brms_threading` | 2.03x | 11.8k | 0.0132 | 2.22 | 169x |
| `wells_interaction_model` | 2.03x | 32.1k | 0.341 | 2.71 | 7.95x |
| `aalto_binom2` | 2.03x | 7.7k | 0.00905 | 1.39 | 153x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.02x | 30.9k | 0.342 | 4.25 | 12.4x |
| `gp_regr` | 2.02x | 8.82k | 0.0241 | 4.79 | 199x |
| `brms_bernoulli` | 1.99x | 8.63k | 0.0122 | 2.07 | 170x |
| `ch11_m11_5` | 1.98x | 29.3k | 0.23 | 2.48 | 10.8x |
| `brms_cumulative_cloglog` | 1.98x | 20.3k | 0.0442 | 2.53 | 57.2x |
| `dugongs_model` | 1.97x | 33.4k | 0.0269 | 2.01 | 74.9x |
| `brms_gp` | 1.94x | 47.3k | 0.604 | 7.16 | 11.9x |
| `ch11_m11_6` | 1.94x | 16.7k | 0.0176 | 1.98 | 112x |
| `aalto_binom` | 1.92x | 5.11k | 0.00796 | 1.25 | 157x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.92x | 21.6k | 2.46 | 7.25 | 2.95x |
| `cm_lnr_bench` | 1.92x | 40.1k | 8.53 | 20.4 | 2.39x |
| `brms_vonmises` | 1.92x | 730k | 0.592 | 3.63 | 6.14x |
| `wells_dist100ars_model` | 1.91x | 19.1k | 0.2 | 2.4 | 12x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.91x | 42.6k | 0.5 | 9.46 | 18.9x |
| `Rate_1_model` | 1.9x | 4.69k | 0.00791 | 1.25 | 159x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 1.89x | 71.2k | 15.5 | 34.1 | 2.2x |
| `Rate_2_model` | 1.89x | 7.31k | 0.00933 | 1.42 | 152x |
| `wells_daae_c_model` | 1.89x | 17.6k | 0.207 | 2.58 | 12.4x |
| `ch13_m13_6` | 1.89x | 36.1k | 0.299 | 2.94 | 9.83x |
| `brms_gaussian` | 1.87x | 10.9k | 0.0124 | 2.11 | 170x |
| `ch13_m13_4b` | 1.87x | 34.4k | 0.286 | 2.79 | 9.79x |
| `wells_dist100_model` | 1.86x | 11.5k | 0.119 | 2.19 | 18.4x |
| `wells_dae_inter_model` | 1.86x | 12.8k | 0.16 | 2.45 | 15.3x |
| `brms_beta_binomial` | 1.85x | 10.4k | 0.0428 | 2.6 | 60.8x |
| `ch11_m11_11` | 1.84x | 143k | 0.0616 | 2.67 | 43.4x |
| `brms_discrete_weibull` | 1.83x | 31.8k | 0.081 | 2.41 | 29.8x |
| `ch13_m13_4` | 1.82x | 34.4k | 0.293 | 2.92 | 9.95x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0794 | 4.93 | 62x |
| `brms_beta` | 1.82x | 8.99k | 0.0268 | 2.74 | 102x |
| `Rate_4_model` | 1.81x | 8.3k | 0.00905 | 1.39 | 154x |
| `wells_dae_c_model` | 1.81x | 16.5k | 0.187 | 2.51 | 13.4x |
| `ch14_m14_8` | 1.77x | 204k | 0.395 | 4.37 | 11.1x |
| `cm_invweibull` | 1.76x | 87.1k | 1.78 | 6.25 | 3.51x |
| `ch13_m13_5` | 1.75x | 18.9k | 0.14 | 2.45 | 17.5x |
| `aalto_bern` | 1.75x | 5.11k | 0.00933 | 1.44 | 154x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.75x | 334k | 31.5 | 61.3 | 1.94x |
| `cm_betagate` | 1.73x | 11.8k | 0.391 | 3.71 | 9.48x |
| `ch12_m12_1` | 1.71x | 11.8k | 0.0191 | 2.21 | 115x |
| `examplemodels_ssm` | 1.71x | 186k | 0.1 | 2.32 | 23.2x |
| `stanguide_ode_adjoint` | 1.7x | 23.4k | 3.69 | 9.53 | 2.59x |
| `ch11_m11_4` | 1.69x | 16.5k | 0.123 | 2.16 | 17.6x |
| `ch12_m12_2` | 1.62x | 64.2k | 0.0568 | 3.14 | 55.3x |
| `hbayesdm_igt_pvl_delta` | 1.57x | 112k | 3.67 | 9.73 | 2.65x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `9730c3b5829f6a4e` (2026-12-23).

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
With loop vectorization on, the median model's gradient is 3.45x faster in Stanli than in CmdStan, against 3.77x for default CmdStan. The speedup changes by more than 10% on 142 of 357 models: it shrinks on 130 and grows on 12. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.6x | 8.14x |
| `brms_nonlinear` | 7.88x | 3.28x |
| `dogs` | 8.97x | 3.97x |
| `blr` | 3.71x | 1.77x |
| `brms_nl_noloop` | 6.93x | 3.31x |
| `logistic_regression_rhs` | 2.68x | 1.29x |
| `ch14_m14_5` | 13.4x | 6.48x |
| `election88_full` | 5.54x | 2.75x |
| `brms_dist_sigma` | 5.1x | 2.67x |
| `ch14_m14_4x` | 9.71x | 5.12x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 14 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `ch09_m9_2`, `examplemodels_stochvol_optimized`, `gp_pois_regr`, `gp_regr`, `gpcm_latent_reg_irt`, `grsm_latent_reg_irt`, `hbayesdm_dd_hyperbolic`, `kilpisjarvi`, `kronecker_gp`, `ldaK2`, `ldaK5`, `logearn_height` are from run `de7c14555055b177` (2026-12-23). `arma11`, `log10earn_height` are from run `8f9ba2f6c86a8295` (2026-12-23). The rerun was flagged again for `arma11`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `brms_acat`, `brms_acat_cs`, `brms_ar`, `brms_arma`, `brms_asymlaplace`, `brms_bernoulli`, `brms_beta`, `brms_binomial`, `brms_categorical`, `brms_cens`, `brms_cratio`, `brms_cratio_cs`, `brms_cumulative`, `brms_cumulative_cs`, `brms_dist_sigma`, `brms_exgaussian`, `brms_gamma`, `brms_gaussian`, `brms_gp`, `brms_hurdle_gamma`, `brms_hurdle_lognormal`, `brms_hurdle_pois`, `brms_lognormal`, `brms_ma`, `brms_me`, `brms_mi`, `brms_mixture`, `brms_mono`, `brms_mv_norescor`, `brms_mv_rescor`, `brms_negbinomial`, `brms_nonlinear`, `brms_poisson`, `brms_re_bern`, `brms_re_gauss`, `brms_re_negbin`, `brms_re_pois`, `brms_re_slope`, `brms_se`, `brms_skewnormal`, `brms_spline_s`, `brms_spline_t2`, `brms_sratio`, `brms_student`, `brms_trunc`, `brms_vonmises`, `brms_weibull`, `brms_weights`, `brms_zi_binomial`, `brms_zi_negbin`, `brms_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `brms_gp_expquad`, `brms_gp_matern32`, `brms_mi_nhanes`, `brms_pois_trunc_both`, `brms_pois_trunc_ub`, `brms_sratio_cs`, `brms_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `brms_gauss_re`, `brms_negbin_fixed`, `brms_negbin_re`, `brms_pois_fixed`, `brms_pois_re`, `brms_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `brms_cumulative_cauchit`, `brms_cumulative_cloglog`, `brms_cumulative_probit`, `brms_custom_vint`, `brms_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`3008ea407278aca4d56477f6d129b42aca39f973`<!--/gen-->; tracked differences and executable hashes in manifests |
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
