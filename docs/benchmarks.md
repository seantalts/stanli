# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->402<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.32x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->24x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-bound-operation-graph)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->397<!--/gen--> of the <!--gen:corpus_n_grad-->398<!--/gen--> models
  that pass the numerical check.
- Linear and multilevel regressions gain the most
  ([chart by kind of model](#by-kind)). Their observations are
  independent, so Stanli can batch them into vector operations
  ([loop recovery](how-it-works.md#recovering-vector-operations-from-scalar-loops),
  [optimization details](../runtime/src/OPTIMIZATIONS.md)).
- Models with dense linear algebra, ODE solvers or sequential recurrences
  spend much of their time in Stan Math in both engines, so they gain less.
  Most of them are still faster than CmdStan.
- [Fast mode](#fast-mode) is <!--gen:fast_cmdstan_fast-->4.29x<!--/gen--> faster than CmdStan in geometric mean.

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
| `ch12_m12_4` | 3.52e+03x | 18.6k | 0.0361 | 44 | 1.22e+03x |
| `aalto_poisson_hurdle` | 180x | 6.92k | 0.0142 | 2.16 | 152x |
| `ch12_m12_3` | 84.8x | 10.8k | 0.0113 | 1.46 | 129x |
| `ch12_m12_3_alt` | 81.6x | 11k | 0.0109 | 1.46 | 135x |
| `examplemodels_dlm_nile` | 75.1x | 10.1k | 0.0307 | 9.77 | 319x |
| `M0_model` | 57.6x | 7.46k | 0.0117 | 1.59 | 136x |
| `Mt_model` | 49.6x | 11k | 0.0138 | 2.47 | 179x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.8x | 19k | 3.23 | 93.5 | 28.9x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.8x | 28.5k | 12.9 | 252 | 19.5x |
| `radon_pooled` | 13.7x | 9.33k | 0.246 | 4.66 | 18.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.9x | 68.5k | 1.58 | 22.1 | 14x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.8x | 47.3k | 1.08 | 15.4 | 14.3x |
| `radon_county_intercept` | 12.7x | 62.8k | 2.23 | 29.8 | 13.4x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 12.6x | 81.2k | 2.96 | 39.4 | 13.3x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 12.6x | 50.6k | 1.84 | 24.9 | 13.5x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.6x | 52.9k | 1.89 | 25.5 | 13.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.6x | 102k | 3.69 | 48.1 | 13x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 12.3x | 77.7k | 3.89 | 48.5 | 12.5x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 12.1x | 100k | 5.04 | 62.9 | 12.5x |
| `gpcm_latent_reg_irt` | 11.8x | 69k | 8.52 | 103 | 12.1x |
| `grsm_latent_reg_irt` | 11.5x | 63.1k | 4.47 | 54.9 | 12.3x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 10x | 59.7k | 2.82 | 30.1 | 10.7x |
| `arK` | 9.97x | 59.1k | 0.0839 | 2.39 | 28.5x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.94x | 125k | 5.94 | 61.4 | 10.3x |
| `dogs` | 9.18x | 20.7k | 0.17 | 3.81 | 22.4x |
| `s2_custom_vreal` | 8.29x | 10.2k | 0.0109 | 2.29 | 211x |
| `ch16_m16_1` | 7.61x | 301k | 1.09 | 9.94 | 9.13x |
| `hbayesdm_dd_hyperbolic` | 7.49x | 54.2k | 1.64 | 15 | 9.1x |
| `rats_model` | 7.27x | 54.5k | 0.049 | 2.14 | 43.8x |
| `ch14_m14_5` | 6.62x | 12k | 0.0267 | 1.73 | 65x |
| `sw_nonlinear` | 5.94x | 10.9k | 0.013 | 2.71 | 208x |
| `ch14_m14_4x` | 5.88x | 9.05k | 0.017 | 1.62 | 95.1x |
| `ch14_m14_4` | 5.8x | 9.05k | 0.0178 | 1.61 | 90.6x |
| `ch09_m5_8s` | 5.66x | 1.37M | 0.54 | 4.62 | 8.57x |
| `nes` | 5.58x | 90.8k | 1.21 | 8.65 | 7.15x |
| `dogs_log` | 5.5x | 12.1k | 0.113 | 2.52 | 22.4x |
| `sw_weights` | 5.43x | 9.98k | 0.0126 | 2.3 | 182x |
| `ch09_m5_8s2` | 5.41x | 1.11M | 0.461 | 4.06 | 8.81x |
| `s2_multinomial` | 5.4x | 12.9k | 0.0334 | 2.93 | 87.7x |
| `s2_logistic_normal` | 5.21x | 13.6k | 0.0624 | 5.74 | 92x |
| `kidscore_interaction_z` | 5.11x | 24k | 0.0517 | 2.06 | 39.9x |
| `kidscore_interaction` | 5.11x | 178k | 0.338 | 3.44 | 10.2x |
| `ctsem_ctsm_400` † | 5.09x | 5k | 20.1 | 187 | 9.3x |
| `ch12_m12_7` | 5.07x | 48.6k | 25.2 | 130 | 5.17x |
| `ctsem_ctsm` | 5.07x | 1.08M | 434 | 2.28e+03 | 5.25x |
| `kidscore_interaction_c2` | 5.04x | 17.7k | 0.0406 | 1.91 | 46.9x |
| `kidscore_mom_work` | 5x | 40.5k | 0.0826 | 2.06 | 25x |
| `kidscore_interaction_c` | 4.99x | 15.2k | 0.0363 | 1.92 | 52.7x |
| `ch12_m12_5` | 4.89x | 37.4k | 20.2 | 101 | 5x |
| `logearn_interaction` | 4.8x | 322k | 1.79 | 10.4 | 5.78x |
| `logearn_interaction_z` | 4.78x | 22k | 0.133 | 2.47 | 18.6x |
| `dogs_hierarchical` | 4.75x | 9.37k | 0.0904 | 1.87 | 20.6x |
| `logearn_logheight_male` | 4.73x | 715k | 2.83 | 14.9 | 5.28x |
| `s2_invgaussian` | 4.69x | 16.3k | 0.0149 | 2.63 | 177x |
| `logearn_height_male` | 4.66x | 189k | 0.755 | 5.19 | 6.88x |
| `kidscore_momhsiq` | 4.56x | 90.5k | 0.131 | 2.27 | 17.3x |
| `election88_full` | 4.45x | 429k | 91.2 | 412 | 4.51x |
| `logearn_height` | 4.36x | 138k | 0.346 | 3.09 | 8.93x |
| `s2_cumulative_cauchit` | 4.34x | 20.7k | 0.0276 | 2.53 | 91.5x |
| `Mth_model` | 4.34x | 33.9k | 0.796 | 6.54 | 8.22x |
| `ch15_m15_2` | 4.33x | 32.4k | 0.0253 | 2.26 | 89.3x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 4.32x | 8.49k | 0.0106 | 2.2 | 208x |
| `log10earn_height` | 4.31x | 143k | 0.359 | 3.08 | 8.57x |
| `ch15_m15_1` | 4.29x | 30.7k | 0.0193 | 2.01 | 104x |
| `s2_nl_noloop` | 4.28x | 52.6k | 0.0326 | 2.83 | 86.9x |
| `logmesquite_logvas` | 4.28x | 92.3k | 0.0509 | 2.31 | 45.5x |
| `earn_height` | 4.27x | 150k | 0.376 | 3.12 | 8.29x |
| `kidscore_momiq` | 4.19x | 60.1k | 0.0624 | 1.84 | 29.5x |
| `s2_car_icar` | 4.15x | 1.7M | 0.704 | 6.07 | 8.62x |
| `logmesquite_logvash` | 4.14x | 93.7k | 0.0453 | 2.23 | 49.4x |
| `mesquite` | 4.06x | 160k | 0.0829 | 2.16 | 26x |
| `s2_categorical_re` | 4.06x | 34.6k | 0.0745 | 4.51 | 60.5x |
| `multinma_ndmm_mspline` | 4.06x | 35.4k | 0.289 | 27.8 | 96.2x |
| `logmesquite` | 4.02x | 56.4k | 0.0346 | 2 | 57.9x |
| `sesame_one_pred_a` | 3.99x | 15.5k | 0.0157 | 1.57 | 100x |
| `kidscore_momhs` | 3.97x | 24.8k | 0.0311 | 1.7 | 54.8x |
| `sw_spline_s` | 3.97x | 37.6k | 0.0252 | 3.31 | 131x |
| `s2_nlf` | 3.95x | 9.42k | 0.0147 | 2.79 | 190x |
| `ch15_m15_9` | 3.93x | 11.3k | 0.03 | 1.85 | 61.4x |
| `logmesquite_logva` | 3.92x | 58.7k | 0.0239 | 2 | 83.8x |
| `ch15_m15_8` | 3.91x | 10.7k | 0.0289 | 1.68 | 58.3x |
| `s2_s_cc` | 3.86x | 30.5k | 0.0202 | 3.14 | 156x |
| `sw_dist_sigma` | 3.86x | 10.7k | 0.0149 | 2.63 | 177x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 3.86x | 1.03M | 5.58 | 25.2 | 4.52x |
| `s2_gp_approx` | 3.82x | 34k | 0.0276 | 4.1 | 149x |
| `radon_county` | 3.76x | 48.8k | 1.11 | 5.97 | 5.4x |
| `s2_dist_sigma_re` | 3.74x | 29.4k | 0.0284 | 3.8 | 134x |
| `s2_car_esicar` | 3.69x | 28.9k | 0.0253 | 3.36 | 133x |
| `sw_me` | 3.58x | 57.9k | 0.0417 | 3.02 | 72.6x |
| `kilpisjarvi` | 3.57x | 1.12M | 0.225 | 2.34 | 10.4x |
| `hdbayes_pwe_npp` | 3.56x | 28.1k | 0.0813 | 3.8 | 46.7x |
| `i319_gauss_re` | 3.53x | 41.3k | 0.0646 | 3.55 | 55x |
| `s2_shifted_lognormal` | 3.52x | 15.1k | 0.0156 | 2.77 | 178x |
| `s2_me2_nomecor` | 3.5x | 50.4k | 0.0569 | 3.34 | 58.8x |
| `sw_lognormal` | 3.5x | 8.28k | 0.0113 | 2.51 | 222x |
| `sw_se` | 3.49x | 7.2k | 0.0103 | 2.3 | 223x |
| `s2_gp_by_approx` | 3.49x | 37.2k | 0.0453 | 4.94 | 109x |
| `s2_cox_cens` | 3.45x | 22.1k | 0.0294 | 3.95 | 135x |
| `logmesquite_logvolume` | 3.43x | 12.4k | 0.00899 | 1.75 | 195x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 3.43x | 5k | 0.0444 | 4.14 | 93.2x |
| `s2_gev` | 3.41x | 12.2k | 0.0279 | 2.65 | 95.1x |
| `s2_mm_weights` | 3.4x | 27.8k | 0.0258 | 3.53 | 137x |
| `ch16_m16_4` | 3.38x | 35.3k | 0.064 | 1.86 | 29x |
| `i320_gp_matern32` | 3.38x | 133k | 1.15 | 9.62 | 8.39x |
| `s2_mm` | 3.33x | 26.6k | 0.026 | 3.53 | 136x |
| `s2_s_by` | 3.31x | 70.7k | 0.109 | 5.03 | 46x |
| `walker_rw1_model_naive` | 3.3x | 453k | 2.3 | 11.1 | 4.8x |
| `cm_exwald` | 3.26x | 68k | 2.78 | 12.1 | 4.33x |
| `s2_sar` | 3.26x | 10.9k | 0.0388 | 2.95 | 76.2x |
| `sw_spline_t2` | 3.22x | 38.1k | 0.0439 | 3.84 | 87.4x |
| `GLMM1_model` | 3.22x | 32.8k | 0.346 | 3.12 | 9x |
| `bym2_offset_only` | 3.21x | 202k | 6.9 | 24.8 | 3.59x |
| `s2_index_mi` | 3.21x | 18.6k | 0.0196 | 3.03 | 155x |
| `s2_sar_error` | 3.21x | 11.4k | 0.0416 | 3.03 | 72.8x |
| `sw_cumulative` | 3.19x | 9.89k | 0.0765 | 2.8 | 36.6x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.19x | 163k | 14.3 | 65.5 | 4.58x |
| `s2_car` | 3.18x | 30.6k | 0.0285 | 3.25 | 114x |
| `oncobayes2_blrm_exnex_sa` | 3.18x | 25.3k | 0.0626 | 11.9 | 190x |
| `aalto_grp_aov` | 3.17x | 12.5k | 0.00778 | 1.86 | 239x |
| `ch15_m15_5` | 3.17x | 21.5k | 0.0167 | 2.01 | 121x |
| `s2_cumulative_probit` | 3.16x | 13.7k | 0.0311 | 2.56 | 82.4x |
| `ch13_m13_4nc` | 3.16x | 75.5k | 0.569 | 3.86 | 6.78x |
| <code>eight_schools_</code><br><code>noncentered</code> | 3.15x | 17.3k | 0.00895 | 2.05 | 230x |
| `s2_t2_by` | 3.12x | 36.4k | 0.0668 | 4.82 | 72.2x |
| `sw_asymlaplace` | 3.09x | 23.4k | 0.0344 | 2.43 | 70.4x |
| `ch09_m9_1` | 3.08x | 11.3k | 0.0163 | 1.87 | 115x |
| `ch09_m9_1_chains4` | 3.08x | 11.3k | 0.0164 | 1.87 | 114x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.07x | 192k | 17.6 | 74.1 | 4.21x |
| `s2_cox` | 3.04x | 30.6k | 0.0323 | 3.03 | 93.8x |
| `cm_geg` | 3.02x | 54k | 1.18 | 6.2 | 5.27x |
| `s2_mmc` | 3.02x | 35.4k | 0.055 | 5.99 | 109x |
| `s2_gr_by` | 3.02x | 33.2k | 0.0263 | 3.8 | 144x |
| `sw_re_gauss` | 3x | 29.1k | 0.0224 | 3.4 | 152x |
| `cm_exgaussian` | 2.99x | 14k | 0.188 | 2.99 | 15.9x |
| `ch11_m11_10` | 2.99x | 10.7k | 0.00846 | 2.01 | 238x |
| `stanguide_changepoint` | 2.98x | 7.05k | 0.652 | 3.36 | 5.15x |
| `Mtbh_model` | 2.97x | 34.3k | 0.527 | 5.35 | 10.2x |
| `rstanarm_glmer_bernoulli` | 2.97x | 57.3k | 0.381 | 15.5 | 40.5x |
| `aalto_lin_std` | 2.95x | 11k | 0.00931 | 2.09 | 224x |
| `sw_hurdle_lognormal` | 2.93x | 12.5k | 0.0222 | 2.41 | 109x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 2.9x | 34.3k | 0.258 | 12.4 | 48.2x |
| `ch14_m14_10` | 2.9x | 11.2k | 1.8 | 8.09 | 4.49x |
| `s2_hurdle_cumulative` | 2.88x | 11.2k | 0.038 | 3.02 | 79.3x |
| `aalto_lin` | 2.87x | 18.2k | 0.0102 | 1.87 | 183x |
| `sw_acat` | 2.85x | 12.2k | 0.63 | 4.43 | 7.04x |
| `s2_mi_lognormal` | 2.85x | 14.8k | 0.0196 | 3.44 | 175x |
| `s2_cumulative_cloglog` | 2.84x | 20.3k | 0.0325 | 2.53 | 77.9x |
| `hierarchical_gp` | 2.83x | 352k | 5.49 | 23.4 | 4.26x |
| `sw_student` | 2.81x | 12.7k | 0.0145 | 2.67 | 185x |
| `s2_gr_student` | 2.8x | 52.2k | 0.0432 | 4.06 | 94x |
| `normal_mixture` | 2.79x | 7.96k | 0.254 | 2 | 7.86x |
| `dogs_nonhierarchical` | 2.76x | 56.4k | 0.896 | 8.14 | 9.08x |
| `ch14_m14_9` | 2.75x | 12.5k | 2.01 | 8.31 | 4.14x |
| `sw_gamma` | 2.74x | 9.45k | 0.014 | 2.56 | 183x |
| `sw_acat_cs` | 2.73x | 18.3k | 1.19 | 6.96 | 5.85x |
| `aalto_grp_prior_mean` | 2.73x | 19.3k | 0.0102 | 1.94 | 191x |
| `bayesdfa_dfa` | 2.71x | 171k | 0.25 | 27.5 | 110x |
| `sw_hurdle_pois` | 2.69x | 10.4k | 0.0257 | 2.19 | 85.4x |
| `multi_occupancy` | 2.68x | 98.9k | 2.3 | 11.1 | 4.81x |
| `ch15_m15_6` | 2.68x | 15.6k | 0.011 | 1.74 | 158x |
| `blr` | 2.66x | 32.4k | 0.0188 | 1.94 | 104x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.62x | 27.9k | 0.16 | 3.78 | 23.7x |
| `s2_me2` | 2.61x | 71.6k | 0.124 | 6.26 | 50.6x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.58x | 44.4k | 1.81 | 6.48 | 3.57x |
| `logistic_regression_rhs` | 2.58x | 137k | 5.48 | 18 | 3.28x |
| `low_dim_gauss_mix` | 2.58x | 14k | 0.589 | 3.47 | 5.89x |
| `accel_gp` | 2.58x | 1.5M | 5.39 | 18.1 | 3.37x |
| `GLMM_Poisson_model` | 2.56x | 75.6k | 0.0576 | 2.79 | 48.4x |
| `eight_schools_centered` | 2.56x | 32.4k | 0.0108 | 1.74 | 161x |
| `bmgarch_bekk_arma` † | 2.56x | 5k | 0.879 | 16.3 | 18.6x |
| `ch14_m14_3` | 2.55x | 65.2k | 0.571 | 6.13 | 10.7x |
| `i319_pois_re2` | 2.55x | 173k | 0.785 | 5.57 | 7.09x |
| `i320_mi_nhanes` | 2.54x | 312k | 0.241 | 3.79 | 15.7x |
| `ch15_m15_3` | 2.54x | 7.74k | 0.0972 | 1.6 | 16.5x |
| `pilots` | 2.54x | 551k | 0.212 | 2.65 | 12.5x |
| `ldaK5` † | 2.54x | 5k | 12.4 | 32.9 | 2.65x |
| `aalto_grp_prior_mean_var` | 2.52x | 59.3k | 0.0245 | 2.77 | 113x |
| `examplemodels_ms` | 2.5x | 27.4k | 30.1 | 79.1 | 2.63x |
| `accel_splines` | 2.48x | 1.86M | 7.23 | 21 | 2.91x |
| `s2_rate` | 2.47x | 7.8k | 0.0116 | 2.42 | 208x |
| `ch11_m11_5` | 2.47x | 29.3k | 0.18 | 2.28 | 12.7x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.46x | 887k | 2.78 | 9.82 | 3.53x |
| `Mh_model` | 2.46x | 53.8k | 0.861 | 4.21 | 4.89x |
| `s2_mv_shared_re` | 2.46x | 36.8k | 0.0572 | 6.08 | 106x |
| `GLM_Poisson_model` | 2.45x | 29.5k | 0.0211 | 2.1 | 99.4x |
| `ch12_m12_6` | 2.45x | 111k | 128 | 314 | 2.46x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.45x | 33.5k | 0.932 | 14 | 15x |
| `ldaK2` | 2.44x | 19.8k | 0.902 | 4.67 | 5.17x |
| `diamonds` | 2.41x | 1.51M | 21 | 52.8 | 2.51x |
| `ch15_m15_4` | 2.41x | 8.81k | 0.0924 | 1.62 | 17.5x |
| `losscurve_sislob` | 2.39x | 21.3k | 0.0318 | 3.14 | 98.6x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 2.39x | 23.8k | 0.165 | 2.57 | 15.5x |
| `sw_re_slope` | 2.38x | 53.4k | 0.0621 | 5.76 | 92.7x |
| `ch13_m13_4b` | 2.38x | 34.4k | 0.221 | 2.6 | 11.8x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.38x | 244k | 0.717 | 4.3 | 6x |
| `sw_skewnormal` | 2.37x | 15.5k | 0.0236 | 2.8 | 119x |
| `lsat_model` | 2.37x | 40.8k | 1.63 | 6.37 | 3.9x |
| `sw_re_bern` | 2.34x | 27.4k | 0.027 | 3.48 | 129x |
| `ch13_m13_6` | 2.32x | 36.1k | 0.237 | 2.69 | 11.3x |
| `hier_2pl` | 2.32x | 59.4k | 11.2 | 31.6 | 2.81x |
| `ch13_m13_4` | 2.31x | 34.4k | 0.229 | 2.7 | 11.8x |
| `cm_bisa` | 2.29x | 27.9k | 0.58 | 4.12 | 7.1x |
| `ch11_m11_4` | 2.28x | 16.5k | 0.0924 | 1.97 | 21.4x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 2.26x | 1.45M | 3.88 | 11.2 | 2.88x |
| `sw_vonmises` | 2.26x | 730k | 0.521 | 3.65 | 7x |
| `iohmm_reg` | 2.26x | 462k | 71.1 | 165 | 2.32x |
| `ch13_m13_5` | 2.25x | 18.9k | 0.107 | 2.23 | 20.7x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.24x | 27.3k | 0.0524 | 2.35 | 44.8x |
| `sw_zi_poisson` | 2.23x | 11.5k | 0.0217 | 2.2 | 102x |
| `cm_rdm` | 2.22x | 67.7k | 7.42 | 19.8 | 2.66x |
| `irt_2pl` | 2.21x | 61.4k | 0.997 | 5.04 | 5.05x |
| `cm_lnr` | 2.2x | 41.9k | 4.09 | 12.3 | 3.01x |
| `ch14_m14_7` | 2.2x | 143k | 2.17 | 12.5 | 5.73x |
| `bones_model` | 2.19x | 14.7k | 0.378 | 3.03 | 8.04x |
| `ch09_mp` | 2.19x | 38.9k | 0.00802 | 1.07 | 133x |
| `cm_lognormal` | 2.18x | 68k | 2.41 | 8.23 | 3.41x |
| `ch09_m9_5` | 2.18x | 398k | 0.0633 | 1.44 | 22.8x |
| `ch09_m9_2` | 2.17x | 46.7k | 0.00987 | 1.27 | 128x |
| `ch09_m9_3` | 2.16x | 10.8k | 0.00789 | 1.29 | 163x |
| `2pl_latent_reg_irt` | 2.14x | 51.2k | 3.39 | 12.2 | 3.59x |
| `prophet` | 2.14x | 1.66M | 60 | 130 | 2.17x |
| `sw_re_pois` | 2.14x | 30k | 0.0323 | 3.36 | 104x |
| `walker_rw1_model` | 2.14x | 16.9k | 0.706 | 5.96 | 8.44x |
| `cm_loggamma` | 2.14x | 226k | 6.03 | 15.8 | 2.63x |
| `extra_hurdle_poisson` | 2.13x | 8.4k | 0.00876 | 1.35 | 155x |
| `normal_mixture_k` | 2.12x | 243k | 45.1 | 97.7 | 2.17x |
| `ch09_m9_4` | 2.1x | 1.55M | 0.231 | 1.78 | 7.74x |
| `sw_exgaussian` | 2.1x | 25.1k | 0.0304 | 2.74 | 90x |
| `aalto_lin_std_t` | 2.09x | 13k | 0.0112 | 2.3 | 204x |
| `ch13_m13_7` | 2.09x | 19.9k | 0.00764 | 1.08 | 141x |
| `cm_logstudent` | 2.08x | 2.02M | 25.4 | 55.9 | 2.2x |
| `ch11_m11_8` | 2.07x | 50.9k | 0.02 | 1.73 | 86.6x |
| `dugongs_model` | 2.06x | 33.4k | 0.0243 | 1.81 | 74.7x |
| `seeds_centered_model` | 2.05x | 41.5k | 0.0397 | 2.68 | 67.4x |
| `examplemodels_stagnant2` | 2.04x | 56.7k | 0.0312 | 2.04 | 65.4x |
| `ch11_m11_6` | 2.03x | 16.7k | 0.0154 | 1.79 | 117x |
| `sw_cens` | 2.02x | 10.8k | 0.0223 | 3.13 | 140x |
| `cm_logweibull` | 2.01x | 90.4k | 1.62 | 6.04 | 3.72x |
| `cm_lnr_bench` | 2x | 40.1k | 8.44 | 20.1 | 2.38x |
| `sw_hurdle_gamma` | 1.98x | 13.3k | 0.0337 | 2.38 | 70.7x |
| `cm_weibull` | 1.98x | 2.03M | 32.4 | 66.4 | 2.05x |
| `multinma_smoking_re` | 1.95x | 120k | 0.219 | 16.4 | 74.8x |
| `ch13_m13_7nc` | 1.94x | 7.88k | 0.00717 | 1.12 | 156x |
| `sw_ma` | 1.94x | 11.1k | 0.0265 | 3.1 | 117x |
| `i319_pois_re` | 1.91x | 192k | 0.682 | 4.59 | 6.74x |
| `s2_cens_interval` | 1.91x | 8.94k | 0.0225 | 2.62 | 116x |
| `cm_gamma` | 1.89x | 2.01M | 36.3 | 71.4 | 1.97x |
| `wells_dist` | 1.89x | 26.5k | 0.589 | 2.79 | 4.74x |
| `s2_zi_asymlaplace` | 1.89x | 28.3k | 0.0733 | 2.52 | 34.4x |
| `cm_choco` | 1.88x | 15.1k | 0.631 | 4.4 | 6.98x |
| `s2_gp_by_gr` | 1.88x | 59.6k | 0.328 | 8.46 | 25.8x |
| `s2_fcor` | 1.86x | 9.87k | 0.0796 | 3.88 | 48.7x |
| `soil_incubation` | 1.86x | 203k | 4.94 | 11.6 | 2.34x |
| `s2_mixture_theta` | 1.85x | 80.4k | 0.384 | 4.03 | 10.5x |
| `ch11_m11_7` | 1.83x | 7.03k | 0.00865 | 1.61 | 186x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 1.82x | 99.2k | 1.26 | 4.69 | 3.73x |
| `cm_lba1` | 1.82x | 145k | 7.42 | 16.3 | 2.19x |
| `cm_invweibull` | 1.81x | 87.1k | 1.75 | 5.97 | 3.4x |
| `sw_mi` | 1.81x | 15.1k | 0.0172 | 2.65 | 153x |
| `ch13_m13_2` | 1.79x | 22.9k | 0.0246 | 1.92 | 78.1x |
| `ch13_m13_3` | 1.79x | 27.8k | 0.0316 | 1.84 | 58.4x |
| `sw_zi_binomial` | 1.78x | 10.2k | 0.0312 | 2.23 | 71.5x |
| `sw_beta` | 1.78x | 8.99k | 0.0238 | 2.71 | 114x |
| `gp_pois_regr` | 1.78x | 396k | 0.644 | 5.67 | 8.81x |
| `i320_gp_expquad` | 1.77x | 52.4k | 0.459 | 6.7 | 14.6x |
| `cm_betagate` | 1.77x | 11.8k | 0.383 | 3.41 | 8.9x |
| `s2_zoi_beta` | 1.76x | 12.1k | 0.0526 | 2.55 | 48.5x |
| `cm_invgamma` | 1.76x | 79k | 1.59 | 5.59 | 3.52x |
| `ch13_m13_1` | 1.75x | 18.5k | 0.0197 | 1.75 | 88.7x |
| `seeds_stanified_model` | 1.74x | 42.2k | 0.0393 | 2.4 | 61.1x |
| `Mb_model` | 1.74x | 11k | 0.358 | 2.67 | 7.45x |
| `s2_mv_subset` | 1.73x | 12.1k | 0.0148 | 2.28 | 154x |
| `rstanarm_glm_gaussian` | 1.72x | 14.9k | 0.0803 | 23.7 | 295x |
| `sw_arma` | 1.72x | 42.2k | 0.109 | 3.31 | 30.4x |
| `seeds_model` | 1.71x | 38.4k | 0.0367 | 2.47 | 67.5x |
| `s2_zi_beta` | 1.71x | 10.2k | 0.0458 | 2.49 | 54.3x |
| `s2_threading` | 1.7x | 11.8k | 0.0113 | 2.17 | 193x |
| `ch14_m14_11` | 1.7x | 12.7k | 5.27 | 11.6 | 2.21x |
| `s2_com_poisson` | 1.69x | 42.5k | 0.783 | 3.73 | 4.77x |
| `s2_unstr` | 1.68x | 46.4k | 0.188 | 6.65 | 35.4x |
| `s2_dirichlet` | 1.67x | 12.6k | 0.109 | 3.33 | 30.6x |
| `sir` | 1.65x | 127k | 19.6 | 35.3 | 1.8x |
| `lotka_volterra` | 1.64x | 75.1k | 2.76 | 7.64 | 2.77x |
| `cm_lba2` | 1.64x | 140k | 12.4 | 23.8 | 1.92x |
| `ch11_m11_11` | 1.63x | 143k | 0.065 | 2.43 | 37.3x |
| `i320_sratio_cs` | 1.63x | 20.4k | 1.29 | 5.88 | 4.54x |
| `sw_ar` | 1.63x | 10.4k | 0.0273 | 3.08 | 113x |
| `hmm_example` | 1.62x | 25.1k | 0.446 | 3.54 | 7.93x |
| `gp_regr` | 1.62x | 8.82k | 0.0254 | 4.32 | 170x |
| `sw_mv_norescor` | 1.61x | 11.6k | 0.0143 | 2.27 | 158x |
| `covid19imperial_v2` | 1.61x | 473k | 107 | 179 | 1.66x |
| `sw_gaussian` | 1.61x | 10.9k | 0.011 | 2.1 | 191x |
| `covid19imperial_v3` | 1.6x | 473k | 107 | 177 | 1.66x |
| `s2_ar_cov` | 1.6x | 11.2k | 0.0574 | 6.05 | 105x |
| `sw_mixture` | 1.58x | 303k | 1.3 | 5.63 | 4.34x |
| `sw_sratio` | 1.57x | 10.4k | 0.509 | 3.16 | 6.2x |
| `sw_cratio_cs` | 1.57x | 13.7k | 0.899 | 4.92 | 5.48x |
| `ch14_m14_2` | 1.56x | 135k | 2.11 | 9.18 | 4.35x |
| `mlumr_survival_relaxed` | 1.54x | 96.9k | 8.5 | 18.7 | 2.2x |
| `sw_mono` | 1.54x | 20.4k | 0.0369 | 2.81 | 76.2x |
| `s2_frechet` | 1.53x | 33.2k | 0.0723 | 2.85 | 39.4x |
| `sw_cratio` | 1.53x | 10.4k | 0.501 | 3.16 | 6.3x |
| `s2_mo_simo_prior` | 1.52x | 21.3k | 0.0383 | 2.84 | 74x |
| `s2_cosy` | 1.52x | 14.7k | 0.0678 | 5.42 | 79.9x |
| `rbioacc_odetk` | 1.49x | 20.4k | 3.45 | 10.5 | 3.04x |
| `i320_sratio_plain` | 1.49x | 15.4k | 0.764 | 3.66 | 4.79x |
| `sw_zi_negbin` | 1.48x | 20.5k | 0.0727 | 2.34 | 32.2x |
| `sw_weibull` | 1.48x | 10.3k | 0.0292 | 2.7 | 92.6x |
| `sw_re_negbin` | 1.47x | 30.3k | 0.066 | 3.64 | 55.1x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 1.47x | 51k | 0.0512 | 2.79 | 54.4x |
| `examplemodels_arch1` | 1.46x | 13.8k | 0.0543 | 1.34 | 24.8x |
| `sw_gp` | 1.46x | 47.3k | 0.791 | 7.02 | 8.87x |
| `kronecker_gp` | 1.45x | 2M | 314 | 469 | 1.49x |
| `ch14_m14_6` | 1.45x | 21.6k | 1.61 | 7.87 | 4.9x |
| `ch14_m14_6x` | 1.44x | 21.6k | 1.63 | 7.84 | 4.82x |
| `surgical_model` | 1.43x | 22.2k | 0.0173 | 2.19 | 127x |
| `ch15_m15_7` | 1.43x | 28k | 0.257 | 6.35 | 24.7x |
| `examplemodels_mr_ss` | 1.43x | 9.59k | 4.02 | 7.78 | 1.93x |
| `ch11_m11_9` | 1.42x | 5.08k | 0.00694 | 1.36 | 195x |
| `ch14_m14_1` | 1.41x | 37.6k | 0.183 | 6.01 | 32.9x |
| `rstanarm_glmer_nb_count` | 1.39x | 221k | 1.66 | 17.6 | 10.6x |
| `examplemodels_ssm` | 1.39x | 186k | 0.119 | 2.32 | 19.5x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.39x | 87.8k | 3.17 | 17.5 | 5.51x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 1.39x | 5k | 0.0916 | 3.7 | 40.4x |
| `hmm_gaussian` | 1.39x | 63.9k | 13.3 | 21.7 | 1.63x |
| `sw_mv_rescor` | 1.38x | 13.3k | 0.0784 | 5.14 | 65.6x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 1.38x | 47.5k | 9.4 | 15.8 | 1.68x |
| `ch11_m_pois` | 1.37x | 6.85k | 0.00787 | 1.27 | 162x |
| `beeguts_guts_sd` | 1.36x | 18.9k | 13.6 | 22.6 | 1.67x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.35x | 42.6k | 0.691 | 9.41 | 13.6x |
| `GLM_Binomial_model` | 1.34x | 13.3k | 0.0214 | 2.11 | 98.4x |
| `ch12_m12_1` | 1.34x | 11.8k | 0.02 | 1.98 | 98.9x |
| `i319_negbin_re` | 1.34x | 66.7k | 0.648 | 4.41 | 6.79x |
| `stanguide_cjs_history` | 1.34x | 60.8k | 0.0266 | 1.86 | 69.9x |
| `examplemodels_kidney` | 1.34x | 183k | 1.33 | 3.83 | 2.88x |
| `ch14_m14_8nc` | 1.32x | 263k | 0.735 | 5.47 | 7.44x |
| `hmm_drive_1` | 1.31x | 39.6k | 4.67 | 9.73 | 2.08x |
| `Rate_1_model` | 1.31x | 4.69k | 0.00658 | 1.16 | 177x |
| `aalto_binomb` | 1.31x | 5.61k | 0.00717 | 1.17 | 164x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 1.3x | 63.3k | 5.02 | 13.7 | 2.74x |
| `one_comp_mm_elim_abs` | 1.3x | 18.9k | 6.73 | 10.9 | 1.61x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.3x | 5k | 1.51 | 6.02 | 4x |
| `aalto_binom` | 1.29x | 5.11k | 0.00649 | 1.15 | 178x |
| `sw_cumulative_cs` | 1.29x | 22.3k | 1.09 | 4.95 | 4.54x |
| `Rate_4_model` | 1.29x | 8.3k | 0.00755 | 1.3 | 172x |
| `nn_rbm1bJ10` | 1.28x | 2.03M | 319 | 412 | 1.29x |
| `s2_beta_binomial` | 1.28x | 10.4k | 0.0527 | 2.54 | 48.2x |
| `sw_binomial` | 1.28x | 7.52k | 0.0229 | 2.36 | 103x |
| `stanguide_copula` | 1.28x | 13.5k | 0.274 | 4.18 | 15.3x |
| `Rate_5_model` | 1.27x | 5.33k | 0.00782 | 1.28 | 164x |
| `aalto_bern` | 1.27x | 5.11k | 0.00746 | 1.32 | 176x |
| `s2_discrete_weibull` | 1.25x | 31.8k | 0.109 | 2.38 | 21.7x |
| `bayesdfa_dfa_gp` † | 1.25x | 5k | 0.0814 | 27 | 332x |
| `rstanarm_polr` | 1.25x | 15.2k | 0.11 | 4.94 | 45x |
| `Rate_3_model` | 1.24x | 5.2k | 0.00745 | 1.16 | 156x |
| `hbayesdm_prl_rp` | 1.24x | 49.6k | 8.32 | 13.9 | 1.67x |
| `s2_weights_trunc` | 1.22x | 25.1k | 0.151 | 2.59 | 17.2x |
| `s2_custom_vint` | 1.21x | 10.5k | 0.0584 | 2.4 | 41.1x |
| `hdbayes_lm_npp` | 1.21x | 88.7k | 0.181 | 6.47 | 35.8x |
| `ch12_m12_2` | 1.2x | 64.2k | 0.0691 | 2.83 | 41x |
| `ch14_m14_8` | 1.19x | 204k | 0.584 | 3.98 | 6.81x |
| `sw_trunc` | 1.19x | 27.2k | 0.161 | 2.57 | 15.9x |
| `sw_bernoulli` | 1.18x | 8.63k | 0.0112 | 2.08 | 185x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.18x | 21.6k | 4.07 | 7.24 | 1.78x |
| `hmm_drive_0` | 1.18x | 24.5k | 3 | 7.05 | 2.35x |
| `Rate_2_model` | 1.18x | 7.31k | 0.00873 | 1.31 | 150x |
| `aalto_binom2` | 1.17x | 7.7k | 0.00816 | 1.28 | 157x |
| `cm_invgaussian` † | 1.17x | 5k | 0.516 | 4.02 | 7.79x |
| `sw_poisson` | 1.14x | 9.85k | 0.0133 | 1.89 | 142x |
| `hbayesdm_igt_pvl_delta` | 1.14x | 112k | 5.03 | 9.73 | 1.94x |
| `s2_hurdle_negbin` | 1.14x | 15.2k | 0.103 | 2.37 | 23x |
| `Survey_model` | 1.14x | 11.1k | 0.642 | 2.47 | 3.85x |
| `bmgarch_ccc` † | 1.13x | 5k | 0.734 | 14.1 | 19.2x |
| `i320_pois_trunc_ub` | 1.11x | 21.9k | 0.536 | 2.84 | 5.31x |
| `hbayesdm_gng_m4` | 1.11x | 67.7k | 23.9 | 32.6 | 1.36x |
| `i320_pois_trunc_both` | 1.09x | 21.9k | 0.662 | 3.08 | 4.66x |
| `sw_categorical` | 1.08x | 11k | 0.0219 | 3.15 | 144x |
| `examplemodels_sur` | 1.07x | 30.2k | 0.619 | 4.8 | 7.75x |
| `s2_mi_trunc_lb` | 1.07x | 37.9k | 0.196 | 3.48 | 17.8x |
| `sw_negbinomial` | 1.06x | 1.49M | 2.1 | 4.33 | 2.07x |
| `aalto_gpareto` | 1.04x | 9.37k | 0.0129 | 1.66 | 129x |
| `cm_ddm` † | 1.03x | 5k | 807 | 835 | 1.03x |
| `wells_dist100ars_model` | 1.03x | 19.1k | 0.366 | 2.35 | 6.43x |
| `wells_dist100_model` | 1.03x | 11.5k | 0.206 | 2.18 | 10.6x |
| `i319_pois_fixed` | 1.03x | 24k | 0.0744 | 1.94 | 26.1x |
| `nes_logit_model` | 1.03x | 17.8k | 0.127 | 2.04 | 16x |
| `wells_daae_c_model` | 1.03x | 17.6k | 0.374 | 2.54 | 6.79x |
| `arma11` | 1.02x | 11.2k | 0.0691 | 1.8 | 26x |
| `wells_dae_inter_model` | 1.02x | 12.8k | 0.28 | 2.41 | 8.61x |
| `wells_interaction_model` | 1.02x | 32.1k | 0.668 | 2.71 | 4.06x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.02x | 11.2k | 0.237 | 2.34 | 9.87x |
| `wells_dae_model` | 1.01x | 24.2k | 0.506 | 2.51 | 4.96x |
| `i319_negbin_fixed` | 1.01x | 19.4k | 0.187 | 2.35 | 12.6x |
| `wells_dae_c_model` | 1.01x | 16.5k | 0.326 | 2.48 | 7.62x |
| `cm_betadiscrete` | 1.01x | 9.91k | 23 | 26 | 1.13x |
| `garch11` | 1x | 23.3k | 0.205 | 1.89 | 9.2x |
| `aalto_poisson_simple` | 1x | 5.02k | 0.0127 | 1.41 | 111x |
| `s2_wiener` | 0.994x | 14.7k | 0.367 | 2.81 | 7.64x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `381ae87745a4b2b0` (2026-12-06).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Fails the numerical check

These models are left out of every speedup on this page. The limit is 1e-9 scaled error unless the model has its own limit ([details](#numerical-gate)).

- `ctsem_ctsm_post4_100`: point 4: density/gradient mismatch: scaled error 1.39e-09
- `examplemodels_gp_fit_multi_output`: point 0: density/gradient mismatch: scaled error 1.93e-05
- `nn_rbm1bJ100`: point 1: density/gradient mismatch: scaled error 2.19e-09
- `stanguide_ode_adjoint`: point 0: density/gradient mismatch: scaled error 6.38e-06
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 2.13x faster in Stanli than in CmdStan, against 2.37x for default CmdStan. The speedup changes by more than 10% on 139 of 360 models: it shrinks on 129 and grows on 10. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 13.7x | 3.38x |
| `sw_nonlinear` | 5.94x | 2.44x |
| `dogs` | 9.18x | 4.04x |
| `blr` | 2.66x | 1.27x |
| `ch14_m14_5` | 6.62x | 3.19x |
| `s2_nl_noloop` | 4.28x | 2.07x |
| `election88_full` | 4.45x | 2.21x |
| `logistic_regression_rhs` | 2.58x | 1.3x |
| `ch14_m14_4x` | 5.88x | 3.04x |
| `ch14_m14_4` | 5.8x | 3.03x |
<!--/gen-->

## Fast mode

<!--gen:fast_lead-->
The fast mode run is from 2026-11-13 (Stanli source `b4247512`), with models
compiled and run in fast mode (`corpus_bench.py --fast-math`). The default
mode run is from 2026-12-06 (Stanli source `368985f1`). The two runs used
different binaries, so the comparison below is between runs.
<!--/gen-->

| Fast mode | Result |
| --- | ---: |
| Models with paired gradient timings | <!--gen:fast_population-->345<!--/gen--> |
| Median speedup over default mode | <!--gen:fast_median-->1.02x<!--/gen--> |
| Geometric-mean speedup over default mode | <!--gen:fast_geomean-->1.61x<!--/gen--> |
| Models at least 2x faster than default mode | <!--gen:fast_ge_two-->74<!--/gen--> |
| Models at least 10x faster | <!--gen:fast_ge_ten-->30<!--/gen--> |
| Models at least 100x faster | <!--gen:fast_ge_hundred-->4<!--/gen--> |
| Models faster than CmdStan in fast mode | <!--gen:fast_beats_fast-->337<!--/gen--> |
| Models faster than CmdStan in default mode | <!--gen:fast_beats_default-->343<!--/gen--> |

The large gains come from models whose likelihood repeats over the data. Fast
mode evaluates such a term once per distinct row or group.
In fast mode, <!--gen:fast_slowest-->the slowest model, `s2_multinomial`, is 5.07x slower.<!--/gen-->

The largest gains, gradient time in microseconds:

<!--gen:fast_top_table-->
| model | default | fast | fast vs default |
| --- | ---: | ---: | ---: |
| `radon_pooled` | 25.2 | 0.0754 | 334x faster |
| `nes` | 13.2 | 0.0727 | 182x faster |
| `logearn_interaction_z` | 5.68 | 0.0509 | 112x faster |
| `logearn_interaction` | 5.53 | 0.0511 | 108x faster |
| `logearn_logheight_male` | 3.94 | 0.0446 | 88x faster |
| `logearn_height_male` | 3.95 | 0.0448 | 88x faster |
| `nes_logit_model` | 6.75 | 0.101 | 67x faster |
| `log10earn_height` | 2.47 | 0.0383 | 64x faster |
<!--/gen-->

The fast-mode table for each model, the raw observations and the build
identity are in
[`output/corpus-performance-fast/`](../output/corpus-performance-fast/README.md).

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
`abs(a-b) / max(abs(a), abs(b), 1) <= 1e-9`.

The models below have their own gate. For some, the harness compares only
the log density, because CmdStan's gradient is no reference for them. Some
have a larger limit, about 4x the largest difference that we measured
between the engines. The table is in
[`numerical_gates.py`](../tools/numerical_gates.py).

<!--gen:benchmark_gates-->
| Model | Checked | Limit | Why |
| --- | --- | ---: | --- |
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
CmdStan stanc and build times for 402 of 402 models were reused from the build cache and not remeasured.

Stanli timings in the loop-vectorization comparison are from the default run (363 of 402 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace`, `sw_bernoulli`, `sw_beta`, `sw_binomial`, `sw_categorical`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian`, `sw_gp`, `sw_hurdle_gamma`, `sw_hurdle_lognormal`, `sw_hurdle_pois`, `sw_lognormal`, `sw_ma`, `sw_me`, `sw_mi`, `sw_mixture`, `sw_mono`, `sw_mv_norescor`, `sw_mv_rescor`, `sw_negbinomial`, `sw_nonlinear`, `sw_poisson`, `sw_re_bern`, `sw_re_gauss`, `sw_re_negbin`, `sw_re_pois`, `sw_re_slope`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `i320_gp_expquad`, `i320_gp_matern32`, `i320_mi_nhanes`, `i320_pois_trunc_both`, `i320_pois_trunc_ub`, `i320_sratio_cs`, `i320_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->402<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`368985f1791dc85e0f9942fc806b51bab94b0d62`<!--/gen-->; tracked differences and executable hashes in manifests |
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

A change to graph passes, lowering, preparation or kernels (`runtime/`), or to
the stanc3 pin (`STANC3_SRC_SHA` in `deps/pins.env`), may time a selected set
of models. Build `bench_grad`, `dump_ops` and
`dump_islands` with the shipped configuration for both revisions, then run:

```sh
python3 tools/bench_select.py deps/posteriordb build/select \
  --base ../main/build-bench --candidate build-bench --opcodes OP_CATEGORICAL
```

The tool reads the same corpus and data as the benchmark. It compiles every
model with each revision's own compiler, prepares it with each revision's
runtime, and selects these models:

- Every model whose prepared program differs: the MIR, the `dump_ops` op list
  of the log-density graph or of the `write_array` graph (`dump_ops
  --write-array`; each list includes the ops inside each retained loop body),
  or the `dump_islands` output. Some models keep their retained loops only in
  the `write_array` graph, for example `covid19imperial_v2`,
  `covid19imperial_v3` and `iohmm_reg`.
- Every model that runs an opcode named with `--opcodes` in either graph or
  an island. Name each opcode
  whose kernel the change edits. A kernel change leaves the program as it
  was, and a tool cannot tell reliably which opcodes a source change touches.
  Opcodes match by exact name. A retained loop runs some ops under their
  `_DYNAMIC` names, for example `MATRIX_EXP_DYNAMIC` in the ctsem models, so
  name those as well.
- Every model whose preparation gets slower by more than 2% or 5 ms. The
  tool times preparation for every model in both revisions, one process at a
  time with the revisions alternating, and keeps the best of three. A pass
  can get slower without changing its output.
- Every model that fails to compile, dump or prepare in either revision. It is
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
| `i319_pois_re` | brms Poisson model with random effects; slowed in PR #600 with an identical program | 0.99% |
| `sw_ar` | brms autoregressive model; a short loop in which each step reads the previous residuals | 0.83% |
| `eight_schools_noncentered` | tiny model, where fixed per-gradient costs dominate | 2.07% |
| `hmm_example` | hidden Markov model with a forward-algorithm loop | 1.99% |
| `one_comp_mm_elim_abs` | ODE solver | 0.75% |
| `gpcm_latent_reg_irt` | 530 parameters and large data | 0.44% |
| `cm_lba2` | cogmod model that runs as a region map | 0.16% |
| `mlumr_survival_mspline_relaxed` | mlumr model with two retained loops (`OP_LOOP`) | 0.18% |
| `hierarchical_gp` | Gaussian process covariance with Cholesky factors, 933 parameters | 3.59% |
| `kronecker_gp` | dense linear algebra: symmetric eigendecomposition and matrix products | 0.37% |
| `oncobayes2_blrm_exnex_combo3` | oncobayes2 model: CRAN package code with `multi_normal_cholesky` | 0.30% |

A control is only useful if its own timing is steadier than the shift it has
to expose. The first version of this table used `arma11`, a short scalar
time-series loop. In the initial run it had the largest spread of the 362 timed
models, 7.6% against a median of 0.62%, so it could not show a 2% to 4% change.
`sw_ar` replaces it with a model of the same kind. The additional rows fill the
paths that no earlier control reached: the region map, retained loops, Gaussian
processes, dense linear algebra and a CRAN package. `tests/test_bench_select.py`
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

### Corpus benchmark build cache

The key for a cache entry covers the `.stan` bytes, the stanc binary and
flags, the gradient driver and timer sources, the CmdStan checkout, library,
compiler and environment identity, and the CmdStan path. So worktrees share
entries. An entry holds the model header, the gradient driver, the ordinary
executable and the original stanc and build durations. Stanli compilation,
preparation and every gradient are always measured fresh. The run directory
records the cache location and each model's hit or miss in
`build-prepass.jsonl` and `*.result.json`.
