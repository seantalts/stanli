# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.69x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->28x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->401<!--/gen--> of the <!--gen:corpus_n_grad-->404<!--/gen--> models
  that pass the numerical check.
- Linear and multilevel regressions gain the most
  ([chart by kind of model](#by-kind)). Their observations are
  independent, so Stanli can batch them into vector operations
  ([loop recovery](how-it-works.md#recovering-vector-operations-from-scalar-loops),
  [archived notes on the earlier engine's optimizations](internal/archive/graph-engine-optimizations.md)).
- Models with dense linear algebra, ODE solvers or sequential recurrences
  spend much of their time in Stan Math in both engines, so they gain less.
  Most of them are still faster than CmdStan.

All timings were measured on <!--gen:benchmark_hardware-->Apple M3 Ultra<!--/gen-->.

![Speed of every model, Stanli against CmdStan](benchmark-by-model.svg)

<a id="by-kind"></a>

![Speed by kind of model, Stanli against CmdStan](benchmark-by-category.svg)

Both charts show the gradient speedup and the speedup of
[total sampling](#total-sampling-estimate), which adds each engine's setup
time. Each model has one kind, listed in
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
| `ch12_m12_4` | 3.98e+03x | 18.6k | 0.0531 | 44 | 828x |
| `aalto_poisson_hurdle` | 216x | 6.92k | 0.0177 | 2.31 | 131x |
| `ch12_m12_3` | 104x | 10.8k | 0.0117 | 1.6 | 137x |
| `ch12_m12_3_alt` | 95.3x | 11k | 0.0111 | 1.58 | 142x |
| `examplemodels_dlm_nile` | 77x | 10.1k | 0.0309 | 9.94 | 322x |
| `M0_model` | 74.4x | 7.46k | 0.0122 | 1.71 | 140x |
| `Mt_model` | 39x | 11k | 0.0166 | 2.67 | 161x |
| `radon_pooled` | 28.6x | 9.33k | 0.13 | 4.71 | 36.2x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.5x | 19k | 3.28 | 93.9 | 28.6x |
| `s2_com_poisson` | 21x | 42.5k | 0.0818 | 3.78 | 46.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 19.4x | 77.7k | 2.45 | 49.3 | 20.2x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 19.3x | 100k | 3.15 | 62.6 | 19.9x |
| `arK` | 18.9x | 59.1k | 0.0496 | 2.53 | 51.1x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.7x | 28.5k | 13.1 | 255 | 19.5x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.2x | 52.9k | 1.4 | 25.7 | 18.3x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 16.9x | 102k | 2.72 | 47.8 | 17.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 16.8x | 50.6k | 1.4 | 24.9 | 17.9x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 16.7x | 81.2k | 2.24 | 39.2 | 17.5x |
| `radon_county_intercept` | 15.1x | 62.8k | 1.89 | 30.1 | 15.9x |
| `aalto_poisson_simple` | 14.7x | 5.02k | 0.00857 | 1.56 | 182x |
| `gpcm_latent_reg_irt` | 13.9x | 69k | 7.3 | 105 | 14.4x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.7x | 47.3k | 1.02 | 15.5 | 15.1x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.3x | 68.5k | 1.55 | 22.2 | 14.3x |
| `grsm_latent_reg_irt` | 12.9x | 63.1k | 3.96 | 55.3 | 14x |
| `ch16_m16_1` | 12.8x | 301k | 0.653 | 10.1 | 15.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12x | 59.7k | 2.31 | 29.3 | 12.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 11.9x | 125k | 4.93 | 61 | 12.4x |
| `hbayesdm_dd_hyperbolic` | 11.1x | 54.2k | 1.12 | 15 | 13.4x |
| `logearn_height_male` | 10.6x | 189k | 0.354 | 5.31 | 15x |
| `s2_zi_asymlaplace` | 10.6x | 28.3k | 0.0236 | 2.54 | 108x |
| `logearn_logheight_male` | 10.1x | 715k | 1.34 | 15.1 | 11.3x |
| `s2_custom_vreal` | 9.82x | 10.2k | 0.0131 | 2.34 | 179x |
| `sw_asymlaplace` | 9.78x | 23.4k | 0.0189 | 2.45 | 129x |
| `dogs` | 9.08x | 20.7k | 0.176 | 4.04 | 22.9x |
| `logmesquite` | 7.94x | 56.4k | 0.0244 | 2.02 | 82.9x |
| `logmesquite_logvas` | 7.92x | 92.3k | 0.0334 | 2.36 | 70.6x |
| `ctsem_ctsm_400` † | 7.78x | 5k | 13.2 | 198 | 15x |
| `kidscore_interaction` | 7.77x | 178k | 0.217 | 3.43 | 15.8x |
| `mesquite` | 7.77x | 160k | 0.0494 | 2.17 | 43.9x |
| `ctsem_ctsm` | 7.75x | 1.08M | 280 | 2.29e+03 | 8.16x |
| `logmesquite_logvash` | 7.74x | 93.7k | 0.0294 | 2.29 | 78x |
| `ch14_m14_4` | 7.49x | 9.05k | 0.0168 | 1.76 | 105x |
| `ch14_m14_4x` | 7.43x | 9.05k | 0.016 | 1.76 | 110x |
| `ch14_m14_5` | 7.38x | 12k | 0.0288 | 1.88 | 65.3x |
| `rbioacc_odetk` | 7.16x | 20.4k | 0.732 | 10.5 | 14.3x |
| `nes` | 7.08x | 90.8k | 0.965 | 8.72 | 9.04x |
| `rats_model` | 6.99x | 54.5k | 0.0524 | 2.14 | 40.9x |
| `examplemodels_arch1` | 6.88x | 13.8k | 0.0191 | 1.34 | 69.8x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 6.73x | 8.49k | 0.0126 | 2.54 | 202x |
| `kidscore_momhsiq` | 6.57x | 90.5k | 0.0958 | 2.31 | 24.2x |
| `kidscore_mom_work` | 6.56x | 40.5k | 0.0661 | 2.08 | 31.4x |
| `i319_pois_re` | 6.53x | 192k | 0.209 | 4.97 | 23.8x |
| `logearn_interaction` | 6.49x | 322k | 1.37 | 10.3 | 7.55x |
| `logmesquite_logva` | 6.4x | 58.7k | 0.019 | 2.02 | 106x |
| `logearn_interaction_z` | 6.33x | 22k | 0.102 | 2.5 | 24.6x |
| `sw_binomial` | 6.18x | 7.52k | 0.013 | 2.42 | 186x |
| `sw_se` | 6.13x | 7.2k | 0.0116 | 2.33 | 200x |
| `dogs_hierarchical` | 6x | 9.37k | 0.0786 | 2.03 | 25.9x |
| `sw_nonlinear` | 5.92x | 10.9k | 0.0144 | 2.74 | 190x |
| `s2_logistic_normal` | 5.8x | 13.6k | 0.0604 | 5.57 | 92.1x |
| `s2_mm_weights` | 5.76x | 27.8k | 0.0215 | 3.57 | 166x |
| `sw_re_pois` | 5.67x | 30k | 0.0198 | 3.4 | 172x |
| `log10earn_height` | 5.63x | 143k | 0.281 | 3.14 | 11.2x |
| `s2_mm` | 5.6x | 26.6k | 0.0211 | 3.57 | 169x |
| `logearn_height` | 5.52x | 138k | 0.276 | 3.1 | 11.2x |
| `election88_full` | 5.51x | 429k | 75.4 | 421 | 5.58x |
| `mlumr_survival_relaxed` | 5.46x | 96.9k | 2.45 | 18.8 | 7.67x |
| `walker_rw1_model_naive` | 5.41x | 453k | 1.44 | 11.2 | 7.72x |
| `s2_multinomial` | 5.39x | 12.9k | 0.0363 | 3.03 | 83.3x |
| `i319_gauss_re` | 5.26x | 41.3k | 0.0463 | 3.95 | 85.3x |
| `s2_car_esicar` | 5.25x | 28.9k | 0.0231 | 3.4 | 147x |
| `ch12_m12_7` | 5.25x | 48.6k | 24.5 | 130 | 5.32x |
| `ch12_m12_5` | 5.23x | 37.4k | 19 | 102 | 5.34x |
| `ch15_m15_1` | 5.22x | 30.7k | 0.0188 | 2.21 | 118x |
| `i319_pois_re2` | 5.19x | 173k | 0.385 | 5.97 | 15.5x |
| `multinma_ndmm_mspline` | 5.15x | 35.4k | 0.25 | 27.7 | 111x |
| `s2_car_icar` | 5.13x | 1.7M | 0.575 | 6.12 | 10.7x |
| `sw_acat` | 5.13x | 12.2k | 0.358 | 4.49 | 12.5x |
| `kidscore_interaction_c` | 5.12x | 15.2k | 0.0355 | 1.94 | 54.6x |
| `kidscore_momiq` | 5.08x | 60.1k | 0.0546 | 1.87 | 34.2x |
| `kidscore_interaction_c2` | 5.06x | 17.7k | 0.0413 | 1.95 | 47.2x |
| `s2_gp_approx` | 5.05x | 34k | 0.0275 | 4.15 | 151x |
| `examplemodels_ms` | 5.03x | 27.4k | 15 | 78.3 | 5.22x |
| `kidscore_interaction_z` | 5.03x | 24k | 0.0539 | 2.08 | 38.7x |
| `hdbayes_pwe_npp` | 4.93x | 28.1k | 0.0658 | 3.78 | 57.5x |
| `ch13_m13_7nc` | 4.88x | 7.88k | 0.00736 | 1.21 | 165x |
| `s2_invgaussian` | 4.86x | 16.3k | 0.0159 | 2.55 | 161x |
| `earn_height` | 4.81x | 150k | 0.34 | 3.32 | 9.76x |
| `dogs_log` | 4.79x | 12.1k | 0.142 | 2.73 | 19.2x |
| `sw_re_gauss` | 4.77x | 29.1k | 0.0202 | 3.46 | 172x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 4.77x | 1.03M | 4.49 | 25.2 | 5.61x |
| `sw_lognormal` | 4.76x | 8.28k | 0.0125 | 2.55 | 204x |
| `kidscore_momhs` | 4.76x | 24.8k | 0.0275 | 1.73 | 62.9x |
| `s2_s_cc` | 4.74x | 30.5k | 0.0202 | 3.19 | 158x |
| `oncobayes2_blrm_exnex_sa` | 4.72x | 25.3k | 0.0627 | 12.5 | 200x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 4.68x | 23.8k | 0.0948 | 2.62 | 27.7x |
| `ch09_m5_8s` | 4.67x | 1.37M | 0.651 | 4.77 | 7.33x |
| `s2_gr_by` | 4.62x | 33.2k | 0.0224 | 3.85 | 172x |
| `ch15_m15_5` | 4.61x | 21.5k | 0.0168 | 2.23 | 132x |
| <code>eight_schools_</code><br><code>noncentered</code> | 4.59x | 17.3k | 0.0102 | 2.27 | 223x |
| `s2_index_mi` | 4.57x | 18.6k | 0.0192 | 3.09 | 161x |
| `sw_spline_s` | 4.56x | 37.6k | 0.0256 | 3.36 | 131x |
| `ch15_m15_2` | 4.5x | 32.4k | 0.027 | 2.48 | 92.2x |
| `s2_cumulative_cauchit` | 4.47x | 20.7k | 0.0285 | 2.56 | 90x |
| `s2_car` | 4.46x | 30.6k | 0.0263 | 3.28 | 124x |
| `s2_nl_noloop` | 4.46x | 52.6k | 0.033 | 2.87 | 86.7x |
| `s2_me2_nomecor` | 4.43x | 50.4k | 0.0496 | 3.41 | 68.8x |
| `multi_occupancy` | 4.41x | 98.9k | 1.4 | 11 | 7.88x |
| `sw_zi_binomial` | 4.31x | 10.2k | 0.0194 | 2.24 | 115x |
| `s2_mmc` | 4.25x | 35.4k | 0.046 | 6.06 | 132x |
| `sesame_one_pred_a` | 4.21x | 15.5k | 0.016 | 1.61 | 101x |
| `s2_gev` | 4.2x | 12.2k | 0.0266 | 2.68 | 101x |
| `s2_mv_shared_re` | 4.18x | 36.8k | 0.0435 | 6.17 | 142x |
| `i319_pois_fixed` | 4.15x | 24k | 0.0251 | 2.16 | 86x |
| `radon_county` | 4.12x | 48.8k | 1.01 | 5.98 | 5.9x |
| `aalto_lin_std` | 4.12x | 11k | 0.0105 | 2.28 | 216x |
| `seeds_centered_model` | 4.12x | 41.5k | 0.0293 | 2.75 | 93.9x |
| `sw_acat_cs` | 4.09x | 18.3k | 0.792 | 7.03 | 8.88x |
| `nn_rbm1bJ100` † | 4.08x | 5k | 581 | 2.36e+03 | 4.06x |
| `sw_re_slope` | 4.08x | 53.4k | 0.0492 | 5.9 | 120x |
| `ldaK2` | 4.06x | 19.8k | 0.543 | 4.75 | 8.75x |
| `s2_dist_sigma_re` | 3.94x | 29.4k | 0.0293 | 3.83 | 131x |
| `aalto_lin` | 3.93x | 18.2k | 0.0104 | 2.04 | 196x |
| `sw_re_bern` | 3.92x | 27.4k | 0.0269 | 3.54 | 131x |
| `ch15_m15_6` | 3.91x | 15.6k | 0.0121 | 1.92 | 158x |
| `sw_mixture` | 3.91x | 303k | 0.519 | 5.67 | 10.9x |
| `kilpisjarvi` | 3.89x | 1.12M | 0.211 | 2.34 | 11.1x |
| `logmesquite_logvolume` | 3.84x | 12.4k | 0.00992 | 1.8 | 182x |
| `s2_s_by` | 3.83x | 70.7k | 0.107 | 5.09 | 47.4x |
| `ch12_m12_6` | 3.8x | 111k | 80.6 | 310 | 3.84x |
| `s2_hurdle_cumulative` | 3.78x | 11.2k | 0.0337 | 3.06 | 90.7x |
| `ch09_mp` | 3.76x | 38.9k | 0.00819 | 1.16 | 142x |
| `s2_nlf` | 3.69x | 9.42k | 0.0176 | 2.82 | 160x |
| `sw_hurdle_lognormal` | 3.65x | 12.5k | 0.0209 | 2.42 | 116x |
| `i320_mi_nhanes` | 3.6x | 312k | 0.177 | 4.15 | 23.5x |
| `s2_cox_cens` | 3.6x | 22.1k | 0.0307 | 4.03 | 131x |
| `dogs_nonhierarchical` | 3.59x | 56.4k | 0.707 | 8.84 | 12.5x |
| `rstanarm_glm_gaussian` | 3.58x | 14.9k | 0.0825 | 23.6 | 286x |
| `sw_mono` | 3.54x | 20.4k | 0.0255 | 2.85 | 112x |
| `cm_bisa` | 3.53x | 27.9k | 0.383 | 4.46 | 11.6x |
| `sw_hurdle_pois` | 3.53x | 10.4k | 0.0235 | 2.21 | 94.4x |
| `s2_mo_simo_prior` | 3.52x | 21.3k | 0.0265 | 2.88 | 109x |
| `sw_dist_sigma` | 3.5x | 10.7k | 0.0166 | 2.68 | 162x |
| `s2_mixture_theta` | 3.48x | 80.4k | 0.207 | 4.06 | 19.6x |
| `seeds_model` | 3.46x | 38.4k | 0.0282 | 2.49 | 88.5x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 3.46x | 34.3k | 0.231 | 13 | 56.4x |
| `sw_weights` | 3.45x | 9.98k | 0.015 | 2.33 | 155x |
| `hmm_drive_1` | 3.45x | 39.6k | 1.8 | 10.1 | 5.59x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.44x | 1.45M | 2.46 | 11 | 4.45x |
| `seeds_stanified_model` | 3.44x | 42.2k | 0.0285 | 2.41 | 84.6x |
| `aalto_grp_aov` | 3.42x | 12.5k | 0.00973 | 2.03 | 209x |
| `s2_gr_student` | 3.41x | 52.2k | 0.0399 | 4.14 | 104x |
| `cm_exgaussian` | 3.39x | 14k | 0.17 | 3.25 | 19.2x |
| `bayesdfa_dfa` | 3.38x | 171k | 0.214 | 32.2 | 151x |
| `s2_cumulative_probit` | 3.38x | 13.7k | 0.0308 | 2.63 | 85.2x |
| `examplemodels_kidney` | 3.37x | 183k | 0.537 | 4.63 | 8.62x |
| `i319_negbin_re` | 3.3x | 66.7k | 0.269 | 4.8 | 17.8x |
| `s2_sar` | 3.3x | 10.9k | 0.04 | 3 | 75x |
| `GLM_Binomial_model` | 3.25x | 13.3k | 0.0149 | 2.3 | 154x |
| `sw_re_negbin` | 3.24x | 30.3k | 0.0376 | 3.68 | 97.7x |
| `sw_cumulative` | 3.21x | 9.89k | 0.0774 | 2.82 | 36.4x |
| `ch15_m15_9` | 3.21x | 11.3k | 0.0405 | 2.01 | 49.7x |
| `s2_sar_error` | 3.17x | 11.4k | 0.0429 | 3.06 | 71.4x |
| `accel_gp` | 3.16x | 1.5M | 4.4 | 18.6 | 4.23x |
| `s2_mi_trunc_lb` | 3.15x | 37.9k | 0.0809 | 3.52 | 43.5x |
| `ch15_m15_8` | 3.15x | 10.7k | 0.0396 | 1.84 | 46.6x |
| `ch13_m13_4nc` | 3.15x | 75.5k | 0.58 | 4.09 | 7.05x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.12x | 163k | 14.6 | 65.6 | 4.49x |
| `s2_gp_by_approx` | 3.1x | 37.2k | 0.0523 | 5.01 | 95.8x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.1x | 192k | 17.7 | 75.1 | 4.23x |
| `s2_cox` | 3.09x | 30.6k | 0.0333 | 3.08 | 92.3x |
| `eight_schools_centered` | 3.04x | 32.4k | 0.0124 | 1.92 | 155x |
| `sw_poisson` | 3.03x | 9.85k | 0.0117 | 1.91 | 164x |
| `ch09_m9_1_chains4` | 3.02x | 11.3k | 0.0182 | 2.04 | 112x |
| `ldaK5` † | 2.98x | 5k | 10.2 | 32.8 | 3.21x |
| `hier_2pl` | 2.98x | 59.4k | 8.8 | 32.5 | 3.69x |
| `ch09_m9_1` | 2.97x | 11.3k | 0.0181 | 2.04 | 113x |
| `hmm_example` | 2.96x | 25.1k | 0.247 | 3.86 | 15.6x |
| `ch14_m14_10` | 2.93x | 11.2k | 1.85 | 8.55 | 4.63x |
| `hmm_drive_0` | 2.91x | 24.5k | 1.21 | 7.44 | 6.14x |
| `low_dim_gauss_mix` | 2.91x | 14k | 0.502 | 3.47 | 6.92x |
| `i320_gp_matern32` | 2.91x | 133k | 1.34 | 10.3 | 7.71x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.88x | 44.4k | 1.59 | 6.47 | 4.07x |
| `lsat_model` | 2.86x | 40.8k | 1.41 | 6.45 | 4.58x |
| `s2_me2` | 2.86x | 71.6k | 0.12 | 5.99 | 49.9x |
| `bmgarch_bekk_arma` † | 2.86x | 5k | 0.822 | 17.6 | 21.4x |
| `accel_splines` | 2.86x | 1.86M | 6.24 | 21.5 | 3.45x |
| `aalto_grp_prior_mean_var` | 2.85x | 59.3k | 0.0255 | 3.03 | 119x |
| `s2_rate` | 2.83x | 7.8k | 0.0142 | 2.46 | 173x |
| `hierarchical_gp` | 2.8x | 352k | 5.54 | 24.3 | 4.39x |
| `soil_incubation` | 2.78x | 203k | 3.41 | 11.6 | 3.42x |
| `s2_categorical_re` | 2.77x | 34.6k | 0.105 | 4.63 | 44x |
| `sw_ar` | 2.77x | 10.4k | 0.022 | 3.12 | 142x |
| `ch13_m13_7` | 2.77x | 19.9k | 0.00748 | 1.18 | 157x |
| `bym2_offset_only` | 2.76x | 202k | 7.98 | 25.3 | 3.17x |
| `cm_exwald` | 2.76x | 68k | 3.31 | 12.5 | 3.76x |
| `ch14_m14_9` | 2.74x | 12.5k | 2.01 | 8.63 | 4.3x |
| `hmm_gaussian` | 2.73x | 63.9k | 6.73 | 22.2 | 3.3x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 2.72x | 5k | 0.0535 | 4.21 | 78.5x |
| `ch14_m14_3` | 2.71x | 65.2k | 0.532 | 6.66 | 12.5x |
| `cm_logweibull` | 2.7x | 90.4k | 1.26 | 6.44 | 5.1x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.69x | 47.5k | 4.73 | 16.5 | 3.48x |
| `cm_logstudent` | 2.69x | 2.02M | 19.1 | 54.8 | 2.87x |
| `stanguide_cjs_history` | 2.69x | 60.8k | 0.0188 | 1.86 | 98.8x |
| `ctsem_ctsm_post4_100` | 2.66x | 616k | 1e+04 | 2.69e+04 | 2.68x |
| `sw_hurdle_gamma` | 2.65x | 13.3k | 0.0292 | 2.42 | 82.7x |
| `diamonds` | 2.65x | 1.51M | 18.9 | 52.6 | 2.78x |
| `ch14_m14_11` | 2.62x | 12.7k | 3.38 | 12 | 3.54x |
| `s2_t2_by` | 2.61x | 36.4k | 0.087 | 4.89 | 56.2x |
| `lotka_volterra` | 2.61x | 75.1k | 1.79 | 7.74 | 4.34x |
| `sw_cens` | 2.61x | 10.8k | 0.0204 | 3.17 | 156x |
| `rstanarm_glmer_bernoulli` | 2.6x | 57.3k | 0.436 | 15.4 | 35.4x |
| `sw_spline_t2` | 2.6x | 38.1k | 0.0572 | 3.88 | 67.9x |
| `Mh_model` | 2.59x | 53.8k | 0.809 | 4.34 | 5.36x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.59x | 33.5k | 0.912 | 14.6 | 16x |
| `s2_zoi_beta` | 2.58x | 12.1k | 0.042 | 2.57 | 61.2x |
| `normal_mixture` | 2.57x | 7.96k | 0.272 | 2.03 | 7.45x |
| `wells_dist` | 2.56x | 26.5k | 0.439 | 2.8 | 6.39x |
| `covid19imperial_v2` | 2.56x | 473k | 67.8 | 179 | 2.64x |
| `sw_me` | 2.55x | 57.9k | 0.0563 | 3.07 | 54.5x |
| `walker_rw1_model` | 2.55x | 16.9k | 0.584 | 5.99 | 10.3x |
| `losscurve_sislob` | 2.54x | 21.3k | 0.0348 | 3.18 | 91.4x |
| `2pl_latent_reg_irt` | 2.54x | 51.2k | 2.88 | 12.6 | 4.36x |
| `covid19imperial_v3` | 2.54x | 473k | 68 | 178 | 2.61x |
| `cm_geg` | 2.52x | 54k | 1.42 | 6.48 | 4.56x |
| `cm_loggamma` | 2.52x | 226k | 5.13 | 16 | 3.12x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.5x | 99.2k | 0.903 | 4.65 | 5.15x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.49x | 887k | 2.77 | 9.86 | 3.55x |
| `sw_arma` | 2.48x | 42.2k | 0.0808 | 3.36 | 41.6x |
| `rmsb_ormcon_logistic` | 2.47x | 30.8k | 1.84 | 14 | 7.61x |
| `i319_negbin_fixed` | 2.46x | 19.4k | 0.0812 | 2.59 | 31.9x |
| `pilots` | 2.45x | 551k | 0.223 | 2.69 | 12.1x |
| `sw_cratio_cs` | 2.44x | 13.7k | 0.59 | 5.01 | 8.5x |
| `GLMM_Poisson_model` | 2.43x | 75.6k | 0.0646 | 3.02 | 46.8x |
| `sir` | 2.43x | 127k | 13.3 | 35.3 | 2.66x |
| `Mtbh_model` | 2.41x | 34.3k | 0.653 | 5.8 | 8.87x |
| `ch15_m15_3` | 2.41x | 7.74k | 0.103 | 1.75 | 17x |
| `s2_zi_beta` | 2.41x | 10.2k | 0.0374 | 2.53 | 67.7x |
| `prophet` | 2.39x | 1.66M | 52.1 | 126 | 2.43x |
| `ch11_m_pois` | 2.39x | 6.85k | 0.00798 | 1.4 | 175x |
| `GLMM1_model` | 2.38x | 32.8k | 0.473 | 3.32 | 7.02x |
| `sw_negbinomial` | 2.37x | 1.49M | 0.938 | 4.43 | 4.72x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.37x | 244k | 0.709 | 4.31 | 6.08x |
| `sw_mi` | 2.36x | 15.1k | 0.0176 | 2.72 | 155x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 2.35x | 63.3k | 2.75 | 13.7 | 4.99x |
| `s2_cens_interval` | 2.34x | 8.94k | 0.0266 | 2.61 | 98.1x |
| `dugongs_model` | 2.33x | 33.4k | 0.0234 | 2.01 | 85.9x |
| `logistic_regression_rhs` | 2.33x | 137k | 6.12 | 17.9 | 2.93x |
| `s2_shifted_lognormal` | 2.33x | 15.1k | 0.0213 | 2.79 | 131x |
| `ch11_m11_5` | 2.32x | 29.3k | 0.194 | 2.48 | 12.8x |
| `ch15_m15_4` | 2.32x | 8.81k | 0.0977 | 1.74 | 17.8x |
| `sw_sratio` | 2.32x | 10.4k | 0.352 | 3.23 | 9.17x |
| `i320_sratio_plain` | 2.31x | 15.4k | 0.5 | 3.72 | 7.44x |
| `sw_gamma` | 2.29x | 9.45k | 0.0166 | 2.6 | 156x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.28x | 51k | 0.0383 | 2.82 | 73.4x |
| `sw_ma` | 2.28x | 11.1k | 0.0336 | 3.14 | 93.2x |
| `surgical_model` | 2.27x | 22.2k | 0.0168 | 2.23 | 133x |
| `hbayesdm_gng_m4` | 2.26x | 67.7k | 11.5 | 32.9 | 2.87x |
| `sw_cumulative_cs` | 2.26x | 22.3k | 0.614 | 4.99 | 8.12x |
| `i320_sratio_cs` | 2.26x | 20.4k | 0.924 | 5.95 | 6.44x |
| `sw_student` | 2.24x | 12.7k | 0.0192 | 2.71 | 141x |
| `ch13_m13_4` | 2.23x | 34.4k | 0.24 | 2.92 | 12.2x |
| `cm_choco` | 2.22x | 15.1k | 0.542 | 4.8 | 8.86x |
| `ch13_m13_4b` | 2.21x | 34.4k | 0.241 | 2.79 | 11.6x |
| `Mth_model` | 2.2x | 33.9k | 1.51 | 6.76 | 4.46x |
| `rmsb_ormcon_probit` | 2.2x | 31.9k | 2.69 | 15.4 | 5.74x |
| `s2_mi_lognormal` | 2.18x | 14.8k | 0.025 | 3.47 | 139x |
| `ch13_m13_6` | 2.17x | 36.1k | 0.252 | 2.93 | 11.6x |
| `sw_cratio` | 2.16x | 10.4k | 0.349 | 3.16 | 9.06x |
| `aalto_grp_prior_mean` | 2.15x | 19.3k | 0.0128 | 2.14 | 167x |
| `aalto_binomb` | 2.13x | 5.61k | 0.00747 | 1.28 | 171x |
| `ch16_m16_4` | 2.13x | 35.3k | 0.0985 | 2.03 | 20.6x |
| `cm_gamma` | 2.13x | 2.01M | 32.7 | 72.2 | 2.21x |
| `sw_weibull` | 2.13x | 10.3k | 0.0236 | 2.76 | 117x |
| `cm_lognormal` | 2.12x | 68k | 2.5 | 8.66 | 3.46x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.11x | 27.9k | 0.205 | 3.85 | 18.8x |
| `s2_frechet` | 2.11x | 33.2k | 0.057 | 2.9 | 50.9x |
| `iohmm_reg` | 2.11x | 462k | 76.1 | 166 | 2.18x |
| `sw_mv_norescor` | 2.1x | 11.6k | 0.0164 | 2.3 | 140x |
| `ch11_m11_8` | 2.09x | 50.9k | 0.0218 | 1.89 | 86.8x |
| `examplemodels_mr_ss` | 2.09x | 9.59k | 2.67 | 7.68 | 2.87x |
| `GLM_Poisson_model` | 2.08x | 29.5k | 0.024 | 2.31 | 96.4x |
| `cm_lnr_bench` | 2.08x | 40.1k | 7.98 | 20.7 | 2.6x |
| `blr` | 2.07x | 32.4k | 0.0237 | 2.14 | 90.3x |
| `ch11_m11_6` | 2.07x | 16.7k | 0.0172 | 1.98 | 115x |
| `bones_model` | 2.06x | 14.7k | 0.388 | 3.27 | 8.43x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 2.06x | 5k | 0.0716 | 3.7 | 51.6x |
| `ch11_m11_4` | 2.06x | 16.5k | 0.104 | 2.17 | 20.9x |
| `one_comp_mm_elim_abs` | 2.06x | 18.9k | 4.34 | 11.1 | 2.56x |
| `cm_lba1` | 2.04x | 145k | 6.49 | 16.6 | 2.56x |
| `s2_discrete_weibull` | 2.04x | 31.8k | 0.0709 | 2.41 | 34x |
| `s2_mv_subset` | 2.02x | 12.1k | 0.0157 | 2.3 | 147x |
| `arma11` | 2.01x | 11.2k | 0.0395 | 1.96 | 49.7x |
| `ch13_m13_5` | 2.01x | 18.9k | 0.119 | 2.45 | 20.6x |
| `kronecker_gp` | 2x | 2M | 238 | 486 | 2.04x |
| `cm_weibull` | 1.98x | 2.03M | 33.1 | 67.8 | 2.05x |
| `ch11_m11_7` | 1.98x | 7.03k | 0.00959 | 1.77 | 185x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 1.97x | 27.3k | 0.0639 | 2.35 | 36.8x |
| `garch11` | 1.97x | 23.3k | 0.109 | 2.08 | 19x |
| `s2_gp_by_gr` | 1.96x | 59.6k | 0.329 | 8.66 | 26.3x |
| `ch11_m11_10` | 1.94x | 10.7k | 0.0127 | 2.24 | 177x |
| `s2_hurdle_negbin` | 1.94x | 15.2k | 0.0667 | 2.39 | 35.8x |
| `cm_invgamma` | 1.91x | 79k | 1.43 | 5.87 | 4.1x |
| `s2_threading` | 1.91x | 11.8k | 0.0138 | 2.22 | 161x |
| `s2_cumulative_cloglog` | 1.89x | 20.3k | 0.046 | 2.53 | 55x |
| `ch09_m9_3` | 1.88x | 10.8k | 0.00845 | 1.41 | 167x |
| `ch13_m13_1` | 1.88x | 18.5k | 0.0203 | 1.92 | 94.8x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.85x | 21.6k | 2.62 | 7.35 | 2.81x |
| `multinma_smoking_re` | 1.84x | 120k | 0.235 | 16.5 | 70.2x |
| `Survey_model` | 1.84x | 11.1k | 0.409 | 2.64 | 6.47x |
| `ch09_m9_2` | 1.83x | 46.7k | 0.0115 | 1.41 | 123x |
| `wells_dae_model` | 1.83x | 24.2k | 0.286 | 2.55 | 8.9x |
| `s2_fcor` | 1.82x | 9.87k | 0.0819 | 3.93 | 48x |
| `s2_unstr` | 1.82x | 46.4k | 0.181 | 6.77 | 37.4x |
| `wells_interaction_model` | 1.82x | 32.1k | 0.38 | 2.7 | 7.12x |
| `sw_bernoulli` | 1.81x | 8.63k | 0.0114 | 2.07 | 181x |
| `ch13_m13_2` | 1.8x | 22.9k | 0.0268 | 2.11 | 78.8x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.8x | 11.2k | 0.137 | 2.36 | 17.3x |
| `extra_hurdle_poisson` | 1.78x | 8.4k | 0.0109 | 1.47 | 134x |
| `sw_zi_poisson` | 1.78x | 11.5k | 0.0261 | 2.2 | 84.4x |
| `aalto_lin_std_t` | 1.78x | 13k | 0.0131 | 2.52 | 192x |
| `sw_vonmises` | 1.77x | 730k | 0.628 | 3.62 | 5.76x |
| `aalto_gpareto` | 1.76x | 9.37k | 0.0119 | 1.81 | 152x |
| `s2_weights_trunc` | 1.75x | 25.1k | 0.117 | 2.65 | 22.7x |
| `beeguts_guts_sd` | 1.75x | 18.9k | 10.8 | 23.5 | 2.18x |
| `s2_cosy` | 1.73x | 14.7k | 0.0638 | 5.53 | 86.7x |
| `irt_2pl` | 1.73x | 61.4k | 1.27 | 5.15 | 4.06x |
| `ch13_m13_3` | 1.72x | 27.8k | 0.0342 | 2.01 | 58.8x |
| `wells_dist100ars_model` | 1.72x | 19.1k | 0.221 | 2.4 | 10.9x |
| `sw_gaussian` | 1.72x | 10.9k | 0.0129 | 2.11 | 164x |
| `sw_trunc` | 1.72x | 27.2k | 0.121 | 2.59 | 21.4x |
| `wells_dae_c_model` | 1.72x | 16.5k | 0.196 | 2.51 | 12.8x |
| `ch11_m11_9` | 1.7x | 5.08k | 0.00818 | 1.49 | 182x |
| `normal_mixture_k` | 1.7x | 243k | 55.8 | 96.7 | 1.73x |
| `cm_lba2` | 1.69x | 140k | 12.2 | 24.2 | 1.99x |
| `Rate_5_model` | 1.69x | 5.33k | 0.00794 | 1.38 | 174x |
| `ch14_m14_2` | 1.68x | 135k | 1.92 | 9.82 | 5.11x |
| `gp_pois_regr` | 1.67x | 396k | 0.686 | 6.2 | 9.04x |
| `rstanarm_polr` | 1.66x | 15.2k | 0.0865 | 4.92 | 57x |
| `s2_ar_cov` | 1.66x | 11.2k | 0.0592 | 6.2 | 105x |
| `cm_betagate` | 1.64x | 11.8k | 0.418 | 3.71 | 8.89x |
| `cm_invweibull` | 1.63x | 87.1k | 1.93 | 6.27 | 3.24x |
| `wells_daae_c_model` | 1.63x | 17.6k | 0.241 | 2.58 | 10.7x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.62x | 42.6k | 0.605 | 9.47 | 15.7x |
| `ch14_m14_7` | 1.62x | 143k | 2.99 | 13.3 | 4.46x |
| `ch14_m14_1` | 1.6x | 37.6k | 0.172 | 6.71 | 39x |
| `s2_dirichlet` | 1.59x | 12.6k | 0.114 | 3.38 | 29.6x |
| `ch14_m14_8` | 1.59x | 204k | 0.438 | 4.37 | 9.99x |
| `wells_dae_inter_model` | 1.58x | 12.8k | 0.186 | 2.45 | 13.2x |
| `gp_regr` | 1.57x | 8.82k | 0.0283 | 4.79 | 169x |
| `sw_categorical` | 1.57x | 11k | 0.0195 | 3.17 | 162x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.57x | 87.8k | 2.89 | 17.5 | 6.06x |
| `cm_lnr` | 1.55x | 41.9k | 5.68 | 12.6 | 2.22x |
| `stanguide_changepoint` | 1.54x | 7.05k | 1.14 | 3.88 | 3.4x |
| `Rate_3_model` | 1.53x | 5.2k | 0.00861 | 1.28 | 149x |
| `rstanarm_glmer_nb_count` | 1.52x | 221k | 1.54 | 17.7 | 11.5x |
| `ch09_m5_8s2` | 1.52x | 1.11M | 1.6 | 4.2 | 2.62x |
| `sw_zi_negbin` | 1.52x | 20.5k | 0.0713 | 2.37 | 33.3x |
| `cm_rdm` | 1.51x | 67.7k | 11.1 | 20.2 | 1.82x |
| `sw_skewnormal` | 1.5x | 15.5k | 0.0339 | 2.85 | 84x |
| `ch14_m14_8nc` | 1.5x | 263k | 0.652 | 5.97 | 9.16x |
| `ch09_m9_5` | 1.5x | 398k | 0.0893 | 1.57 | 17.5x |
| `i320_gp_expquad` | 1.49x | 52.4k | 0.54 | 7.37 | 13.6x |
| `Rate_1_model` | 1.47x | 4.69k | 0.00748 | 1.25 | 168x |
| `aalto_binom` | 1.46x | 5.11k | 0.00751 | 1.25 | 167x |
| `Mb_model` | 1.44x | 11k | 0.41 | 2.82 | 6.88x |
| `ch14_m14_6` | 1.44x | 21.6k | 1.64 | 8.49 | 5.19x |
| `ch11_m11_11` | 1.43x | 143k | 0.0768 | 2.67 | 34.8x |
| `aalto_bern` | 1.43x | 5.11k | 0.00821 | 1.44 | 175x |
| `sw_mv_rescor` | 1.43x | 13.3k | 0.0784 | 5.25 | 66.9x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.41x | 5k | 1.35 | 7.14 | 5.31x |
| `ch14_m14_6x` | 1.41x | 21.6k | 1.64 | 8.46 | 5.15x |
| `s2_custom_vint` | 1.4x | 10.5k | 0.0545 | 2.41 | 44.2x |
| `hbayesdm_igt_pvl_delta` | 1.39x | 112k | 4.14 | 9.83 | 2.37x |
| `sw_gp` | 1.39x | 47.3k | 0.848 | 7.17 | 8.45x |
| `wells_dist100_model` | 1.38x | 11.5k | 0.158 | 2.19 | 13.8x |
| `hbayesdm_prl_rp` | 1.38x | 49.6k | 7.52 | 13.9 | 1.85x |
| `stanguide_ode_adjoint` | 1.37x | 23.4k | 4.67 | 9.6 | 2.06x |
| `ch12_m12_1` | 1.37x | 11.8k | 0.0203 | 2.21 | 108x |
| `ch12_m12_2` | 1.37x | 64.2k | 0.0643 | 3.14 | 48.8x |
| `i320_pois_trunc_ub` | 1.36x | 21.9k | 0.434 | 2.88 | 6.65x |
| `sw_beta` | 1.36x | 8.99k | 0.0323 | 2.74 | 84.8x |
| `ch09_m9_4` | 1.36x | 1.55M | 0.36 | 1.92 | 5.34x |
| `bmgarch_ccc` † | 1.35x | 5k | 0.623 | 14.8 | 23.7x |
| `nes_logit_model` | 1.35x | 17.8k | 0.0989 | 2.06 | 20.9x |
| `ch15_m15_7` | 1.34x | 28k | 0.278 | 7.08 | 25.4x |
| `s2_beta_binomial` | 1.34x | 10.4k | 0.0529 | 2.6 | 49.1x |
| `bayesdfa_dfa_gp` † | 1.34x | 5k | 0.0799 | 31.7 | 397x |
| `Rate_4_model` | 1.33x | 8.3k | 0.00908 | 1.39 | 153x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.32x | 334k | 41.1 | 60.7 | 1.48x |
| `Rate_2_model` | 1.31x | 7.31k | 0.00967 | 1.42 | 147x |
| `cm_invgaussian` † | 1.31x | 5k | 0.467 | 4.42 | 9.46x |
| `stanguide_copula` | 1.29x | 13.5k | 0.274 | 4.19 | 15.3x |
| `aalto_binom2` | 1.27x | 7.7k | 0.00924 | 1.39 | 150x |
| `hdbayes_lm_npp` | 1.27x | 88.7k | 0.174 | 6.48 | 37.2x |
| `nn_rbm1bJ10` | 1.22x | 2.03M | 336 | 414 | 1.23x |
| `i320_pois_trunc_both` | 1.2x | 21.9k | 0.602 | 3.26 | 5.43x |
| `sw_exgaussian` | 1.11x | 25.1k | 0.0504 | 2.8 | 55.6x |
| `examplemodels_sur` | 1.05x | 30.2k | 0.632 | 4.81 | 7.61x |
| `cm_ddm` † | 1.01x | 5k | 818 | 838 | 1.02x |
| `cm_betadiscrete` | 1.01x | 9.91k | 23.1 | 26.6 | 1.15x |
| `examplemodels_ssm` | 0.996x | 186k | 0.163 | 2.32 | 14.2x |
| `s2_wiener` | 0.98x | 14.7k | 0.373 | 2.85 | 7.64x |
| `examplemodels_stagnant2` | 0.742x | 56.7k | 0.0734 | 2.05 | 28x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `bba9ed730071cf9e` (2026-12-13).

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
With loop vectorization on, the median model's gradient is 2.56x faster in Stanli than in CmdStan, against 2.76x for default CmdStan. The speedup changes by more than 10% on 141 of 362 models: it shrinks on 130 and grows on 11. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 28.6x | 6.95x |
| `sw_nonlinear` | 5.92x | 2.46x |
| `dogs` | 9.08x | 3.99x |
| `ch14_m14_5` | 7.38x | 3.26x |
| `blr` | 2.07x | 0.972x |
| `election88_full` | 5.51x | 2.68x |
| `s2_nl_noloop` | 4.46x | 2.19x |
| `logistic_regression_rhs` | 2.33x | 1.16x |
| `ch14_m14_4` | 7.49x | 3.93x |
| `ch14_m14_4x` | 7.43x | 3.97x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 54 models were measured while the 1-minute load average was above 6 and timed again. `nn_rbm1bJ100`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_hierarchical_intercept_noncentered`, `radon_partially_pooled_centered`, `radon_partially_pooled_noncentered`, `radon_pooled`, `radon_variable_intercept_centered`, `radon_variable_intercept_noncentered`, `radon_variable_intercept_slope_centered`, `radon_variable_intercept_slope_noncentered`, `radon_variable_slope_centered`, `radon_variable_slope_noncentered`, `s2_car_esicar`, `s2_car_icar`, `s2_categorical_re`, `s2_cens_interval`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson`, `walker_rw1_model`, `walker_rw1_model_naive`, `wells_daae_c_model`, `wells_dae_c_model`, `wells_dae_inter_model`, `wells_dae_model`, `wells_dist`, `wells_dist100_model`, `wells_dist100ars_model`, `wells_interaction_c_model`, `wells_interaction_model` are from run `4807ad039ba5b53d` (2026-12-13).

Stanli timings in the loop-vectorization comparison are from the default run (363 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`7ae88bc232da987a9430e85b94f160985e75a45c`<!--/gen-->; tracked differences and executable hashes in manifests |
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
compiler. Stanli uses the `stanli-vectorize-probe` in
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

A default run can also replace the models that were timed while the machine
was busy. The recorded load alone decides which models are replaced.
`tools/loaded_models.py` lists the models whose 1-minute load
average went above the threshold (default 6) at the start of any Stanli
compile, gradient or preparation command. Time exactly those models again
from the same checkout, binaries and settings as the first run, then publish
both runs:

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
exactly the loaded models, and its results are used even when they are
slower or failed. A model whose rerun was loaded again is noted in the
report. A further `--rerun` may time only those models. `substitutions.json`
records the threshold and which run supplied each model, and each rerun is
kept under `reruns/RUN_ID/`. The renderer checks the load rule again from
the published events. Run each rerun once and publish what it measured.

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
