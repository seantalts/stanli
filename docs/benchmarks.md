# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->402<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.22x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->21x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-bound-operation-graph)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->374<!--/gen--> of the <!--gen:corpus_n_grad-->398<!--/gen--> models
  that pass the numerical check.
- Regressions, GLMs and IRT models gain the most. Their observations are
  independent, so Stanli can batch them into vector operations
  ([loop recovery](how-it-works.md#recovering-vector-operations-from-scalar-loops),
  [optimization details](../runtime/src/OPTIMIZATIONS.md)).
- Models with dense linear algebra, ODE solvers or sequential recurrences
  spend their time in Stan Math in both engines. Stanli is about as fast as
  CmdStan on these models, or slower.
- [Fast mode](#fast-mode) is <!--gen:fast_cmdstan_fast-->4.29x<!--/gen--> faster than CmdStan in geometric mean.

All timings were measured on <!--gen:benchmark_hardware-->Apple M3 Ultra<!--/gen-->.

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
| `ch12_m12_4` | 3.48e+03x | 18.6k | 0.039 | 43.6 | 1.12e+03x |
| `aalto_poisson_hurdle` | 178x | 6.92k | 0.0152 | 2.16 | 142x |
| `ch12_m12_3` | 85x | 10.8k | 0.0103 | 1.46 | 142x |
| `ch12_m12_3_alt` | 82.5x | 11k | 0.011 | 1.46 | 133x |
| `M0_model` | 56.8x | 7.46k | 0.012 | 1.59 | 132x |
| `Mt_model` | 49.8x | 11k | 0.0138 | 2.47 | 180x |
| `radon_pooled` | 14x | 9.33k | 0.243 | 4.68 | 19.2x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.3x | 47.3k | 1.05 | 15.7 | 14.9x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 12.9x | 50.6k | 1.79 | 24.8 | 13.9x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.9x | 68.5k | 1.58 | 22.2 | 14.1x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 12.7x | 81.2k | 2.94 | 39.1 | 13.3x |
| `radon_county_intercept` | 12.6x | 62.8k | 2.23 | 29.6 | 13.3x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.5x | 52.9k | 1.89 | 25.5 | 13.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.4x | 102k | 3.69 | 47.2 | 12.8x |
| `gpcm_latent_reg_irt` | 12.3x | 69k | 8.3 | 105 | 12.6x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 12.2x | 77.7k | 3.83 | 48.9 | 12.8x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 12.2x | 100k | 4.97 | 62.6 | 12.6x |
| `grsm_latent_reg_irt` | 11.4x | 63.1k | 4.43 | 54.3 | 12.3x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 10x | 59.7k | 2.79 | 29.8 | 10.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.98x | 125k | 5.93 | 61.6 | 10.4x |
| `arK` | 9.53x | 59.1k | 0.0858 | 2.37 | 27.7x |
| `dogs` | 9.05x | 20.7k | 0.18 | 3.84 | 21.4x |
| `ch16_m16_1` | 7.67x | 301k | 1.08 | 9.98 | 9.23x |
| `hbayesdm_dd_hyperbolic` | 7.64x | 54.2k | 1.6 | 14.9 | 9.28x |
| `s2_custom_vreal` | 7.55x | 10.2k | 0.0118 | 2.29 | 194x |
| `rats_model` | 7.15x | 54.5k | 0.0499 | 2.14 | 43x |
| `ch14_m14_5` | 6.78x | 12k | 0.0267 | 1.73 | 64.9x |
| `ch14_m14_4` | 5.86x | 9.05k | 0.0165 | 1.61 | 98x |
| `ch14_m14_4x` | 5.79x | 9.05k | 0.0164 | 1.61 | 98.4x |
| `ch09_m5_8s` | 5.69x | 1.37M | 0.532 | 4.6 | 8.65x |
| `nes` | 5.52x | 90.8k | 1.22 | 8.64 | 7.07x |
| `dogs_log` | 5.43x | 12.1k | 0.116 | 2.52 | 21.7x |
| `ch09_m5_8s2` | 5.41x | 1.11M | 0.459 | 4.06 | 8.85x |
| `s2_multinomial` | 5.34x | 12.9k | 0.0343 | 2.93 | 85.4x |
| `sw_nonlinear` | 5.33x | 10.9k | 0.0142 | 2.71 | 191x |
| `ctsem_ctsm_400` † | 5.26x | 5k | 19.8 | 188 | 9.47x |
| `ch12_m12_7` | 5.21x | 48.6k | 24.6 | 131 | 5.31x |
| `kidscore_interaction_c2` | 5.13x | 17.7k | 0.0398 | 1.91 | 48x |
| `ctsem_ctsm` | 5.12x | 1.08M | 428 | 2.28e+03 | 5.33x |
| `kidscore_interaction_c` | 5.04x | 15.2k | 0.0349 | 1.92 | 54.9x |
| `kidscore_interaction` | 5.04x | 178k | 0.338 | 3.42 | 10.1x |
| `logearn_height_male` | 4.99x | 189k | 0.76 | 5.44 | 7.15x |
| `sw_weights` | 4.99x | 9.98k | 0.0121 | 2.3 | 190x |
| `s2_logistic_normal` | 4.98x | 13.6k | 0.0658 | 5.74 | 87.3x |
| `kidscore_mom_work` | 4.97x | 40.5k | 0.0828 | 2.06 | 24.9x |
| `kidscore_interaction_z` | 4.96x | 24k | 0.0521 | 2.06 | 39.5x |
| `ch12_m12_5` | 4.93x | 37.4k | 20.2 | 101 | 5.02x |
| `log10earn_height` | 4.87x | 143k | 0.357 | 3.25 | 9.11x |
| `logearn_interaction_z` | 4.84x | 22k | 0.131 | 2.47 | 18.8x |
| `dogs_hierarchical` | 4.8x | 9.37k | 0.0907 | 1.87 | 20.6x |
| `logearn_interaction` | 4.78x | 322k | 1.79 | 10.3 | 5.75x |
| `logearn_logheight_male` | 4.7x | 715k | 2.83 | 15.1 | 5.36x |
| `kidscore_momhsiq` | 4.6x | 90.5k | 0.133 | 2.27 | 17.1x |
| `s2_invgaussian` | 4.59x | 16.3k | 0.0152 | 2.64 | 173x |
| `election88_full` | 4.44x | 429k | 91.3 | 408 | 4.47x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 4.44x | 8.49k | 0.0105 | 2.2 | 210x |
| `logearn_height` | 4.42x | 138k | 0.343 | 3.09 | 9.01x |
| `earn_height` | 4.36x | 150k | 0.375 | 3.16 | 8.42x |
| `ch15_m15_2` | 4.28x | 32.4k | 0.0262 | 2.26 | 86x |
| `ch15_m15_1` | 4.27x | 30.7k | 0.0192 | 2.01 | 105x |
| `s2_cumulative_cauchit` | 4.21x | 20.7k | 0.0279 | 2.53 | 90.5x |
| `Mth_model` | 4.21x | 33.9k | 0.794 | 6.51 | 8.19x |
| `kidscore_momiq` | 4.18x | 60.1k | 0.0642 | 1.84 | 28.7x |
| `logmesquite_logvas` | 4.11x | 92.3k | 0.0506 | 2.31 | 45.6x |
| `mesquite` | 4.11x | 160k | 0.0813 | 2.15 | 26.5x |
| `multinma_ndmm_mspline` | 4.08x | 35.4k | 0.285 | 27.8 | 97.5x |
| `logmesquite` | 4.07x | 56.4k | 0.034 | 2 | 59x |
| `s2_categorical_re` | 4.05x | 34.6k | 0.0746 | 4.51 | 60.5x |
| `s2_car_icar` | 4x | 1.7M | 0.72 | 6.05 | 8.4x |
| `logmesquite_logvash` | 4x | 93.7k | 0.046 | 2.23 | 48.6x |
| `sesame_one_pred_a` | 4x | 15.5k | 0.0149 | 1.57 | 106x |
| `ch15_m15_8` | 3.98x | 10.7k | 0.0284 | 1.68 | 59.2x |
| `ch15_m15_9` | 3.95x | 11.3k | 0.0292 | 1.85 | 63.1x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 3.94x | 1.03M | 5.56 | 25.4 | 4.57x |
| `s2_nl_noloop` | 3.94x | 52.6k | 0.0342 | 2.83 | 82.7x |
| `kidscore_momhs` | 3.93x | 24.8k | 0.0301 | 1.7 | 56.7x |
| `logmesquite_logva` | 3.88x | 58.7k | 0.0249 | 2 | 80.3x |
| `s2_s_cc` | 3.78x | 30.5k | 0.0208 | 3.14 | 151x |
| `s2_nlf` | 3.73x | 9.42k | 0.0162 | 2.79 | 172x |
| `radon_county` | 3.73x | 48.8k | 1.12 | 6.01 | 5.38x |
| `sw_spline_s` | 3.73x | 37.6k | 0.0263 | 3.31 | 126x |
| `s2_gp_approx` | 3.72x | 34k | 0.0291 | 4.1 | 141x |
| `kilpisjarvi` | 3.67x | 1.12M | 0.222 | 2.34 | 10.6x |
| `sw_dist_sigma` | 3.65x | 10.7k | 0.0154 | 2.63 | 171x |
| `sw_me` | 3.63x | 57.9k | 0.0408 | 3.03 | 74.3x |
| `s2_car_esicar` | 3.57x | 28.9k | 0.0253 | 3.36 | 133x |
| `s2_dist_sigma_re` | 3.55x | 29.4k | 0.0293 | 3.8 | 129x |
| `logmesquite_logvolume` | 3.5x | 12.4k | 0.00989 | 1.75 | 177x |
| `i319_gauss_re` | 3.49x | 41.3k | 0.0645 | 3.56 | 55.1x |
| `s2_mm_weights` | 3.43x | 27.8k | 0.0263 | 3.53 | 134x |
| `s2_me2_nomecor` | 3.42x | 50.4k | 0.0568 | 3.34 | 58.8x |
| `s2_gev` | 3.41x | 12.2k | 0.0284 | 2.65 | 93.4x |
| `s2_cox_cens` | 3.41x | 22.1k | 0.03 | 3.95 | 132x |
| `s2_mm` | 3.4x | 26.6k | 0.0253 | 3.53 | 139x |
| `s2_gp_by_approx` | 3.4x | 37.2k | 0.0471 | 4.94 | 105x |
| `ch16_m16_4` | 3.4x | 35.3k | 0.0635 | 1.86 | 29.3x |
| `s2_shifted_lognormal` | 3.39x | 15.1k | 0.0152 | 2.77 | 182x |
| `i320_gp_matern32` | 3.36x | 133k | 1.15 | 9.62 | 8.38x |
| `walker_rw1_model_naive` | 3.35x | 453k | 2.32 | 11.2 | 4.81x |
| `ch15_m15_5` | 3.34x | 21.5k | 0.0167 | 2.02 | 121x |
| `s2_s_by` | 3.3x | 70.7k | 0.11 | 5.04 | 45.7x |
| `s2_sar` | 3.24x | 10.9k | 0.0387 | 2.96 | 76.5x |
| `cm_exwald` | 3.24x | 68k | 2.78 | 12 | 4.31x |
| `ch13_m13_4nc` | 3.24x | 75.5k | 0.558 | 3.87 | 6.94x |
| `sw_se` | 3.21x | 7.2k | 0.00998 | 2.3 | 231x |
| `s2_index_mi` | 3.21x | 18.6k | 0.0192 | 3.03 | 158x |
| `ch09_m9_1_chains4` | 3.2x | 11.3k | 0.0163 | 1.87 | 115x |
| `sw_lognormal` | 3.18x | 8.28k | 0.0109 | 2.51 | 229x |
| `aalto_grp_aov` | 3.18x | 12.5k | 0.00797 | 1.86 | 234x |
| `GLMM1_model` | 3.18x | 32.8k | 0.348 | 3.11 | 8.94x |
| `ch09_m9_1` | 3.17x | 11.3k | 0.0158 | 1.87 | 118x |
| `s2_car` | 3.16x | 30.6k | 0.0287 | 3.25 | 113x |
| `bym2_offset_only` | 3.12x | 202k | 6.88 | 24.5 | 3.57x |
| `s2_t2_by` | 3.1x | 36.4k | 0.0679 | 4.82 | 71.1x |
| <code>eight_schools_</code><br><code>noncentered</code> | 3.08x | 17.3k | 0.0093 | 2.05 | 221x |
| `sw_spline_t2` | 3.07x | 38.1k | 0.0465 | 3.83 | 82.5x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.05x | 163k | 15 | 65.2 | 4.36x |
| `cm_exgaussian` | 3.05x | 14k | 0.186 | 2.99 | 16x |
| `sw_asymlaplace` | 3.04x | 23.4k | 0.0341 | 2.43 | 71.2x |
| `cm_geg` | 3.04x | 54k | 1.19 | 6.25 | 5.27x |
| `s2_gr_by` | 3.04x | 33.2k | 0.0265 | 3.8 | 143x |
| `s2_sar_error` | 3.03x | 11.4k | 0.0425 | 3.03 | 71.3x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.01x | 192k | 17.7 | 73.5 | 4.14x |
| `Mtbh_model` | 3x | 34.3k | 0.523 | 5.37 | 10.3x |
| `sw_re_gauss` | 2.97x | 29.1k | 0.023 | 3.4 | 148x |
| `hdbayes_pwe_npp` | 2.97x | 28.1k | 0.0939 | 3.79 | 40.4x |
| `ch11_m11_10` | 2.97x | 10.7k | 0.0089 | 2.01 | 226x |
| `stanguide_changepoint` | 2.96x | 7.05k | 0.657 | 3.36 | 5.12x |
| `rstanarm_glmer_bernoulli` | 2.94x | 57.3k | 0.39 | 15.5 | 39.7x |
| `s2_cox` | 2.93x | 30.6k | 0.0341 | 3.03 | 88.8x |
| `aalto_lin_std` | 2.92x | 11k | 0.00838 | 2.09 | 249x |
| `sw_hurdle_lognormal` | 2.9x | 12.5k | 0.0217 | 2.41 | 111x |
| `sw_acat` | 2.9x | 12.2k | 0.618 | 4.43 | 7.17x |
| `aalto_lin` | 2.89x | 18.2k | 0.00929 | 1.87 | 201x |
| `normal_mixture` | 2.87x | 7.96k | 0.252 | 2 | 7.93x |
| `ch14_m14_10` | 2.86x | 11.2k | 1.79 | 7.97 | 4.44x |
| `s2_hurdle_cumulative` | 2.83x | 11.2k | 0.0377 | 3.02 | 79.9x |
| `s2_gr_student` | 2.81x | 52.2k | 0.0432 | 4.06 | 94.1x |
| `hierarchical_gp` | 2.81x | 352k | 5.51 | 23.4 | 4.24x |
| `oncobayes2_blrm_exnex_sa` | 2.79x | 25.3k | 0.0711 | 11.9 | 167x |
| `aalto_grp_prior_mean` | 2.78x | 19.3k | 0.0103 | 1.94 | 189x |
| `s2_mi_lognormal` | 2.78x | 14.8k | 0.0203 | 3.44 | 170x |
| `s2_cumulative_cloglog` | 2.77x | 20.3k | 0.0331 | 2.53 | 76.4x |
| `ch14_m14_9` | 2.73x | 12.5k | 2 | 8.29 | 4.14x |
| `bayesdfa_dfa` | 2.7x | 171k | 0.253 | 27.5 | 109x |
| `dogs_nonhierarchical` | 2.68x | 56.4k | 0.91 | 8.12 | 8.93x |
| `sw_hurdle_pois` | 2.68x | 10.4k | 0.025 | 2.19 | 87.5x |
| `blr` | 2.68x | 32.4k | 0.0192 | 1.94 | 102x |
| `low_dim_gauss_mix` | 2.67x | 14k | 0.564 | 3.46 | 6.14x |
| `multi_occupancy` | 2.67x | 98.9k | 2.32 | 11.1 | 4.77x |
| `s2_mmc` | 2.66x | 35.4k | 0.0592 | 5.99 | 101x |
| `sw_student` | 2.66x | 12.7k | 0.0157 | 2.67 | 170x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.64x | 27.9k | 0.155 | 3.78 | 24.3x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.64x | 44.4k | 1.75 | 6.46 | 3.69x |
| `diamonds` | 2.63x | 1.51M | 20.1 | 55 | 2.73x |
| `sw_gamma` | 2.62x | 9.45k | 0.014 | 2.56 | 183x |
| `i320_mi_nhanes` | 2.62x | 312k | 0.239 | 3.79 | 15.9x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 2.61x | 34.3k | 0.281 | 12.4 | 44.2x |
| `accel_gp` | 2.59x | 1.5M | 5.46 | 18.3 | 3.34x |
| `logistic_regression_rhs` | 2.58x | 137k | 5.49 | 18.1 | 3.29x |
| `ch15_m15_6` | 2.57x | 15.6k | 0.0114 | 1.74 | 153x |
| `sw_acat_cs` | 2.56x | 18.3k | 1.23 | 6.91 | 5.6x |
| `ldaK5` † | 2.54x | 5k | 12.3 | 32.8 | 2.67x |
| `pilots` | 2.54x | 551k | 0.214 | 2.65 | 12.4x |
| `aalto_grp_prior_mean_var` | 2.54x | 59.3k | 0.0245 | 2.76 | 113x |
| `eight_schools_centered` | 2.54x | 32.4k | 0.0112 | 1.74 | 155x |
| `ch11_m11_5` | 2.53x | 29.3k | 0.18 | 2.28 | 12.7x |
| `ch15_m15_3` | 2.53x | 7.74k | 0.0961 | 1.6 | 16.7x |
| `GLMM_Poisson_model` | 2.52x | 75.6k | 0.0581 | 2.79 | 48x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.48x | 244k | 0.689 | 4.3 | 6.25x |
| `ch15_m15_4` | 2.47x | 8.81k | 0.0923 | 1.62 | 17.6x |
| `i319_pois_re2` | 2.46x | 173k | 0.792 | 5.56 | 7.02x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.45x | 887k | 2.77 | 9.81 | 3.54x |
| `ch14_m14_3` | 2.44x | 65.2k | 0.585 | 6.12 | 10.4x |
| `s2_me2` | 2.44x | 71.6k | 0.132 | 6.26 | 47.6x |
| `GLM_Poisson_model` | 2.43x | 29.5k | 0.0209 | 2.1 | 100x |
| `ldaK2` | 2.43x | 19.8k | 0.907 | 4.65 | 5.13x |
| `accel_splines` | 2.42x | 1.86M | 7.34 | 21.1 | 2.88x |
| `lsat_model` | 2.41x | 40.8k | 1.62 | 6.41 | 3.94x |
| `s2_rate` | 2.41x | 7.8k | 0.0119 | 2.42 | 203x |
| `Mh_model` | 2.4x | 53.8k | 0.866 | 4.15 | 4.79x |
| `ch13_m13_6` | 2.38x | 36.1k | 0.235 | 2.7 | 11.5x |
| `losscurve_sislob` | 2.38x | 21.3k | 0.032 | 3.14 | 98x |
| `sw_re_bern` | 2.37x | 27.4k | 0.0269 | 3.48 | 129x |
| `hier_2pl` | 2.33x | 59.4k | 11.1 | 31.7 | 2.86x |
| `sw_skewnormal` | 2.33x | 15.5k | 0.0238 | 2.8 | 118x |
| `ch13_m13_4` | 2.32x | 34.4k | 0.227 | 2.69 | 11.8x |
| `ch13_m13_4b` | 2.31x | 34.4k | 0.222 | 2.58 | 11.6x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.29x | 33.5k | 1.01 | 14 | 13.9x |
| `s2_mv_shared_re` | 2.28x | 36.8k | 0.0607 | 6.08 | 100x |
| `cm_bisa` | 2.27x | 27.9k | 0.576 | 4.11 | 7.13x |
| `ch13_m13_7` | 2.26x | 19.9k | 0.00748 | 1.08 | 144x |
| `ch09_mp` | 2.26x | 38.9k | 0.00829 | 1.07 | 129x |
| `ch11_m11_4` | 2.25x | 16.5k | 0.0945 | 1.97 | 20.9x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 2.24x | 1.45M | 3.87 | 11.3 | 2.91x |
| `cm_rdm` | 2.24x | 67.7k | 7.34 | 19.9 | 2.7x |
| `cm_lognormal` | 2.24x | 68k | 2.39 | 8.37 | 3.51x |
| `ch09_m9_3` | 2.23x | 10.8k | 0.00698 | 1.29 | 184x |
| `iohmm_reg` | 2.22x | 462k | 72.3 | 165 | 2.28x |
| `ch12_m12_6` | 2.21x | 111k | 139 | 310 | 2.23x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.2x | 27.3k | 0.0532 | 2.35 | 44.1x |
| `ch14_m14_7` | 2.2x | 143k | 2.2 | 12.5 | 5.69x |
| `irt_2pl` | 2.19x | 61.4k | 0.978 | 5.02 | 5.14x |
| `cm_lnr` | 2.19x | 41.9k | 4.07 | 12.2 | 3.01x |
| `sw_vonmises` | 2.18x | 730k | 0.523 | 3.62 | 6.92x |
| `ch13_m13_7nc` | 2.17x | 7.88k | 0.00695 | 1.12 | 161x |
| `ch13_m13_5` | 2.16x | 18.9k | 0.109 | 2.22 | 20.4x |
| `sw_re_slope` | 2.16x | 53.4k | 0.0671 | 5.76 | 85.8x |
| `ch09_m9_5` | 2.14x | 398k | 0.0642 | 1.44 | 22.5x |
| `extra_hurdle_poisson` | 2.14x | 8.4k | 0.00852 | 1.35 | 159x |
| `ch09_m9_2` | 2.14x | 46.7k | 0.00978 | 1.27 | 130x |
| `walker_rw1_model` | 2.13x | 16.9k | 0.693 | 5.94 | 8.58x |
| `sw_zi_poisson` | 2.13x | 11.5k | 0.0225 | 2.2 | 97.6x |
| `ch09_m9_4` | 2.13x | 1.55M | 0.232 | 1.79 | 7.72x |
| `cm_logstudent` | 2.12x | 2.02M | 25.3 | 57 | 2.25x |
| `prophet` | 2.12x | 1.66M | 57.9 | 128 | 2.21x |
| `aalto_lin_std_t` | 2.12x | 13k | 0.0106 | 2.3 | 217x |
| `cm_loggamma` | 2.11x | 226k | 6.05 | 15.7 | 2.59x |
| `sw_re_pois` | 2.11x | 30k | 0.0328 | 3.36 | 102x |
| `normal_mixture_k` | 2.11x | 243k | 45.3 | 97.5 | 2.15x |
| `cm_logweibull` | 2.1x | 90.4k | 1.62 | 6.15 | 3.81x |
| `dugongs_model` | 2.1x | 33.4k | 0.0234 | 1.81 | 77.5x |
| `2pl_latent_reg_irt` | 2.08x | 51.2k | 3.46 | 12 | 3.47x |
| `seeds_centered_model` | 2.07x | 41.5k | 0.0398 | 2.68 | 67.3x |
| `ch11_m11_8` | 2.05x | 50.9k | 0.0207 | 1.73 | 84x |
| `ch11_m11_6` | 2.02x | 16.7k | 0.016 | 1.79 | 112x |
| `sw_exgaussian` | 1.98x | 25.1k | 0.0316 | 2.74 | 86.8x |
| `sw_cens` | 1.97x | 10.8k | 0.023 | 3.13 | 136x |
| `cm_lnr_bench` | 1.96x | 40.1k | 8.44 | 20.2 | 2.39x |
| `cm_weibull` | 1.96x | 2.03M | 32.7 | 66.2 | 2.02x |
| `sw_hurdle_gamma` | 1.95x | 13.3k | 0.0335 | 2.38 | 71.2x |
| `multinma_smoking_re` | 1.95x | 120k | 0.224 | 16.4 | 73.2x |
| `sw_ma` | 1.89x | 11.1k | 0.0265 | 3.1 | 117x |
| `i319_pois_re` | 1.89x | 192k | 0.695 | 4.6 | 6.62x |
| `wells_dist` | 1.89x | 26.5k | 0.592 | 2.8 | 4.74x |
| `s2_cens_interval` | 1.89x | 8.94k | 0.0227 | 2.62 | 115x |
| `s2_zi_asymlaplace` | 1.89x | 28.3k | 0.0726 | 2.52 | 34.7x |
| `soil_incubation` | 1.87x | 203k | 4.97 | 11.6 | 2.33x |
| `cm_choco` | 1.86x | 15.1k | 0.635 | 4.4 | 6.93x |
| `cm_gamma` | 1.85x | 2.01M | 36.6 | 70.3 | 1.92x |
| `s2_mixture_theta` | 1.84x | 80.4k | 0.385 | 4.03 | 10.5x |
| `s2_gp_by_gr` | 1.82x | 59.6k | 0.337 | 8.45 | 25.1x |
| `cm_lba1` | 1.82x | 145k | 7.36 | 16.5 | 2.24x |
| `cm_invweibull` | 1.81x | 87.1k | 1.75 | 5.97 | 3.41x |
| `ch13_m13_3` | 1.81x | 27.8k | 0.0315 | 1.85 | 58.5x |
| `ch13_m13_2` | 1.78x | 22.9k | 0.0248 | 1.92 | 77.5x |
| `sw_mi` | 1.78x | 15.1k | 0.0183 | 2.65 | 145x |
| `ch11_m11_7` | 1.78x | 7.03k | 0.00843 | 1.61 | 191x |
| `cm_betagate` | 1.76x | 11.8k | 0.385 | 3.41 | 8.85x |
| `s2_zoi_beta` | 1.76x | 12.1k | 0.0529 | 2.55 | 48.3x |
| `sw_zi_binomial` | 1.75x | 10.2k | 0.0305 | 2.23 | 73.1x |
| `seeds_model` | 1.74x | 38.4k | 0.0374 | 2.48 | 66.2x |
| `ch14_m14_11` | 1.74x | 12.7k | 4.92 | 11.2 | 2.28x |
| `rstanarm_glm_gaussian` | 1.74x | 14.9k | 0.0846 | 23.7 | 280x |
| `seeds_stanified_model` | 1.74x | 42.2k | 0.0382 | 2.4 | 62.8x |
| `gp_pois_regr` | 1.73x | 396k | 0.654 | 5.67 | 8.66x |
| `s2_mv_subset` | 1.73x | 12.1k | 0.0153 | 2.28 | 149x |
| `sw_arma` | 1.73x | 42.2k | 0.106 | 3.31 | 31.2x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 1.72x | 99.2k | 1.33 | 4.67 | 3.51x |
| `sw_beta` | 1.71x | 8.99k | 0.0242 | 2.71 | 112x |
| `s2_zi_beta` | 1.7x | 10.2k | 0.0465 | 2.49 | 53.5x |
| `ch13_m13_1` | 1.7x | 18.5k | 0.0206 | 1.75 | 85.1x |
| `cm_invgamma` | 1.69x | 79k | 1.59 | 5.53 | 3.48x |
| `bmgarch_bekk_arma` † | 1.68x | 5k | 1.35 | 16.4 | 12.1x |
| `s2_threading` | 1.68x | 11.8k | 0.0124 | 2.17 | 176x |
| `ch11_m11_11` | 1.66x | 143k | 0.0646 | 2.43 | 37.6x |
| `s2_dirichlet` | 1.65x | 12.6k | 0.109 | 3.33 | 30.6x |
| `gp_regr` | 1.63x | 8.82k | 0.0257 | 4.32 | 168x |
| `lotka_volterra` | 1.63x | 75.1k | 2.69 | 7.61 | 2.83x |
| `cm_lba2` | 1.62x | 140k | 12.5 | 23.7 | 1.9x |
| `hmm_example` | 1.6x | 25.1k | 0.451 | 3.55 | 7.86x |
| `i320_gp_expquad` | 1.59x | 52.4k | 0.503 | 6.69 | 13.3x |
| `sw_mv_norescor` | 1.59x | 11.6k | 0.0157 | 2.27 | 144x |
| `sw_ar` | 1.58x | 10.4k | 0.0279 | 3.08 | 110x |
| `sw_gaussian` | 1.58x | 10.9k | 0.0112 | 2.1 | 186x |
| `i320_sratio_cs` | 1.55x | 20.4k | 1.35 | 5.84 | 4.31x |
| `s2_com_poisson` | 1.55x | 42.5k | 0.771 | 3.59 | 4.66x |
| `sw_mono` | 1.54x | 20.4k | 0.0361 | 2.81 | 77.8x |
| `s2_mo_simo_prior` | 1.54x | 21.3k | 0.0388 | 2.84 | 73.1x |
| `sw_cratio_cs` | 1.54x | 13.7k | 0.932 | 4.95 | 5.31x |
| `Mb_model` | 1.52x | 11k | 0.411 | 2.66 | 6.47x |
| `sw_mixture` | 1.51x | 303k | 1.32 | 5.61 | 4.25x |
| `sir` | 1.51x | 127k | 21.2 | 35.1 | 1.66x |
| `sw_gp` | 1.51x | 47.3k | 0.79 | 7.02 | 8.89x |
| `sw_sratio` | 1.51x | 10.4k | 0.537 | 3.17 | 5.91x |
| `sw_zi_negbin` | 1.5x | 20.5k | 0.0708 | 2.34 | 33.1x |
| `sw_re_negbin` | 1.49x | 30.3k | 0.0658 | 3.64 | 55.3x |
| `s2_frechet` | 1.49x | 33.2k | 0.0728 | 2.85 | 39.2x |
| `sw_weibull` | 1.49x | 10.3k | 0.0288 | 2.7 | 93.7x |
| `ch11_m11_9` | 1.48x | 5.08k | 0.00738 | 1.36 | 184x |
| `covid19imperial_v2` | 1.47x | 473k | 116 | 175 | 1.51x |
| `sw_cratio` | 1.46x | 10.4k | 0.523 | 3.16 | 6.03x |
| `ch14_m14_2` | 1.46x | 135k | 2.21 | 9.11 | 4.12x |
| `s2_unstr` | 1.46x | 46.4k | 0.212 | 6.65 | 31.4x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 1.46x | 51k | 0.0513 | 2.79 | 54.4x |
| `examplemodels_arch1` | 1.46x | 13.8k | 0.0551 | 1.34 | 24.4x |
| `covid19imperial_v3` | 1.46x | 473k | 117 | 174 | 1.49x |
| `kronecker_gp` | 1.45x | 2M | 316 | 471 | 1.49x |
| `ch14_m14_6` | 1.45x | 21.6k | 1.63 | 7.84 | 4.8x |
| `surgical_model` | 1.42x | 22.2k | 0.0179 | 2.19 | 123x |
| `bones_model` | 1.42x | 14.7k | 0.571 | 3.03 | 5.31x |
| `ch14_m14_6x` | 1.4x | 21.6k | 1.65 | 7.81 | 4.72x |
| `ch14_m14_1` | 1.38x | 37.6k | 0.194 | 6.02 | 31.1x |
| `rstanarm_glmer_nb_count` | 1.38x | 221k | 1.65 | 17.6 | 10.6x |
| `ch15_m15_7` | 1.38x | 28k | 0.267 | 6.35 | 23.8x |
| `i320_sratio_plain` | 1.37x | 15.4k | 0.804 | 3.65 | 4.54x |
| `GLM_Binomial_model` | 1.37x | 13.3k | 0.0208 | 2.11 | 101x |
| `examplemodels_ssm` | 1.37x | 186k | 0.123 | 2.32 | 18.8x |
| `stanguide_cjs_history` | 1.36x | 60.8k | 0.0268 | 1.86 | 69.5x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.35x | 87.8k | 3.19 | 17.4 | 5.47x |
| `examplemodels_kidney` | 1.35x | 183k | 1.31 | 3.82 | 2.92x |
| `hmm_gaussian` | 1.34x | 63.9k | 13.6 | 21.5 | 1.59x |
| `ch14_m14_8nc` | 1.34x | 263k | 0.727 | 5.47 | 7.53x |
| `ch11_m_pois` | 1.34x | 6.85k | 0.00748 | 1.27 | 170x |
| `sw_mv_rescor` | 1.32x | 13.3k | 0.0802 | 5.14 | 64.1x |
| `Rate_4_model` | 1.32x | 8.3k | 0.00806 | 1.3 | 161x |
| `aalto_binom` | 1.31x | 5.11k | 0.00702 | 1.15 | 164x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.31x | 5k | 1.51 | 6.01 | 3.98x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.31x | 42.6k | 0.711 | 9.4 | 13.2x |
| `i319_negbin_re` | 1.31x | 66.7k | 0.653 | 4.39 | 6.73x |
| `aalto_bern` | 1.3x | 5.11k | 0.00753 | 1.32 | 175x |
| `aalto_binomb` | 1.3x | 5.61k | 0.00709 | 1.17 | 166x |
| `ch12_m12_1` | 1.29x | 11.8k | 0.0203 | 1.98 | 97.5x |
| `Rate_1_model` | 1.29x | 4.69k | 0.00662 | 1.16 | 175x |
| `hmm_drive_1` | 1.29x | 39.6k | 4.82 | 9.73 | 2.02x |
| `nn_rbm1bJ10` | 1.28x | 2.03M | 313 | 407 | 1.3x |
| `rstanarm_polr` | 1.27x | 15.2k | 0.111 | 4.94 | 44.4x |
| `sw_cumulative_cs` | 1.27x | 22.3k | 1.09 | 4.92 | 4.51x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 1.27x | 47.5k | 10.2 | 15.6 | 1.54x |
| `Rate_5_model` | 1.26x | 5.33k | 0.00674 | 1.28 | 191x |
| `s2_beta_binomial` | 1.26x | 10.4k | 0.0531 | 2.54 | 47.8x |
| `Rate_3_model` | 1.26x | 5.2k | 0.00747 | 1.16 | 156x |
| `sw_binomial` | 1.24x | 7.52k | 0.0232 | 2.36 | 102x |
| `hbayesdm_prl_rp` | 1.22x | 49.6k | 9.73 | 13.9 | 1.43x |
| `aalto_binom2` | 1.22x | 7.7k | 0.00825 | 1.28 | 155x |
| `s2_weights_trunc` | 1.21x | 25.1k | 0.153 | 2.59 | 16.9x |
| `ch12_m12_2` | 1.21x | 64.2k | 0.0678 | 2.83 | 41.8x |
| `s2_discrete_weibull` | 1.21x | 31.8k | 0.115 | 2.38 | 20.7x |
| `Rate_2_model` | 1.2x | 7.31k | 0.00855 | 1.31 | 153x |
| `sw_bernoulli` | 1.2x | 8.63k | 0.0121 | 2.08 | 172x |
| `ch14_m14_8` | 1.18x | 204k | 0.583 | 3.97 | 6.81x |
| `sw_trunc` | 1.17x | 27.2k | 0.162 | 2.57 | 15.9x |
| `s2_custom_vint` | 1.16x | 10.5k | 0.0604 | 2.4 | 39.7x |
| `s2_hurdle_negbin` | 1.16x | 15.2k | 0.101 | 2.37 | 23.4x |
| `hmm_drive_0` | 1.15x | 24.5k | 3.06 | 7.04 | 2.3x |
| `sw_poisson` | 1.14x | 9.85k | 0.0142 | 1.89 | 134x |
| `Survey_model` | 1.13x | 11.1k | 0.649 | 2.47 | 3.81x |
| `hbayesdm_igt_pvl_delta` | 1.13x | 112k | 5.13 | 9.73 | 1.9x |
| `hbayesdm_gng_m4` | 1.1x | 67.7k | 23.8 | 32.3 | 1.36x |
| `i320_pois_trunc_ub` | 1.07x | 21.9k | 0.543 | 2.84 | 5.23x |
| `sw_negbinomial` | 1.06x | 1.49M | 2.09 | 4.36 | 2.08x |
| `sw_categorical` | 1.06x | 11k | 0.0223 | 3.15 | 141x |
| `i320_pois_trunc_both` | 1.05x | 21.9k | 0.665 | 3.06 | 4.61x |
| `mlumr_survival_relaxed` | 1.04x | 96.9k | 12.7 | 18.6 | 1.47x |
| `s2_mi_trunc_lb` | 1.04x | 37.9k | 0.201 | 3.48 | 17.3x |
| `wells_interaction_model` | 1.04x | 32.1k | 0.656 | 2.72 | 4.14x |
| `i319_pois_fixed` | 1.04x | 24k | 0.0735 | 1.94 | 26.4x |
| `wells_dist100_model` | 1.04x | 11.5k | 0.204 | 2.18 | 10.7x |
| `nes_logit_model` | 1.03x | 17.8k | 0.127 | 2.04 | 16.1x |
| `garch11` | 1.03x | 23.3k | 0.204 | 1.89 | 9.26x |
| `wells_dae_c_model` | 1.02x | 16.5k | 0.326 | 2.48 | 7.63x |
| `wells_dae_inter_model` | 1.02x | 12.8k | 0.283 | 2.41 | 8.51x |
| `s2_fcor` | 1.02x | 9.87k | 0.138 | 3.88 | 28.1x |
| `cm_ddm` † | 1.02x | 5k | 808 | 826 | 1.02x |
| `wells_dae_model` | 1.02x | 24.2k | 0.503 | 2.51 | 4.98x |
| `wells_dist100ars_model` | 1.01x | 19.1k | 0.365 | 2.35 | 6.43x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.01x | 11.2k | 0.238 | 2.34 | 9.83x |
| `arma11` | 1.01x | 11.2k | 0.07 | 1.8 | 25.7x |
| `wells_daae_c_model` | 1.01x | 17.6k | 0.378 | 2.54 | 6.7x |
| `s2_ar_cov` | 1.01x | 11.2k | 0.0822 | 6.05 | 73.6x |
| `s2_wiener` | 1.01x | 14.7k | 0.364 | 2.81 | 7.71x |
| `examplemodels_sur` | 1.01x | 30.2k | 0.64 | 4.79 | 7.48x |
| `cm_betadiscrete` | 1x | 9.91k | 23.1 | 26.1 | 1.13x |
| `i319_negbin_fixed` | 1x | 19.4k | 0.188 | 2.35 | 12.5x |
| `aalto_poisson_simple` | 0.999x | 5.02k | 0.0126 | 1.41 | 112x |
| `sw_cumulative` | 0.987x | 9.89k | 0.228 | 2.8 | 12.3x |
| `s2_cosy` | 0.982x | 14.7k | 0.0992 | 5.42 | 54.6x |
| `one_comp_mm_elim_abs` | 0.974x | 18.9k | 8.75 | 10.8 | 1.23x |
| `hdbayes_lm_npp` | 0.912x | 88.7k | 0.235 | 6.47 | 27.6x |
| `bayesdfa_dfa_gp` † | 0.91x | 5k | 0.0965 | 27 | 280x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 0.906x | 63.3k | 7.07 | 13.6 | 1.93x |
| `rbioacc_odetk` | 0.9x | 20.4k | 5.6 | 10.4 | 1.85x |
| `examplemodels_ms` | 0.887x | 27.4k | 83.8 | 78.8 | 0.94x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 0.866x | 21.6k | 5.37 | 7.17 | 1.34x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 0.827x | 5k | 0.157 | 4.14 | 26.5x |
| `beeguts_guts_sd` | 0.8x | 18.9k | 23.1 | 22.7 | 0.982x |
| `stanguide_copula` | 0.798x | 13.5k | 0.424 | 4.18 | 9.85x |
| `cm_invgaussian` † | 0.781x | 5k | 0.75 | 4.02 | 5.37x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 0.748x | 19k | 116 | 93.7 | 0.808x |
| `bmgarch_ccc` † | 0.668x | 5k | 1.22 | 14.1 | 11.5x |
| `aalto_gpareto` | 0.633x | 9.37k | 0.0138 | 1.66 | 120x |
| `examplemodels_dlm_nile` | 0.631x | 10.1k | 2.81 | 9.77 | 3.47x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 0.617x | 28.5k | 393 | 253 | 0.644x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 0.59x | 5k | 0.197 | 3.7 | 18.8x |
| `examplemodels_mr_ss` | 0.502x | 9.59k | 15.7 | 7.74 | 0.492x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 0.444x | 23.8k | 0.847 | 2.57 | 3.04x |
| `s2_cumulative_probit` | 0.427x | 13.7k | 0.172 | 2.56 | 14.9x |
| `examplemodels_stagnant2` | 0.408x | 56.7k | 0.124 | 2.04 | 16.4x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `7ef7852b6476e031` (2026-11-30).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Fails the numerical check

These models are left out of every speedup on this page. The gate is 1e-9 scaled error ([details](#numerical-gate)).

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
With loop vectorization on, the median model's gradient is 2.11x faster in Stanli than in CmdStan, against 2.29x for default CmdStan. The speedup changes by more than 10% on 140 of 360 models: it shrinks on 128 and grows on 12. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 14x | 3.43x |
| `sw_nonlinear` | 5.33x | 2.19x |
| `dogs` | 9.05x | 3.85x |
| `blr` | 2.68x | 1.28x |
| `ch14_m14_5` | 6.78x | 3.29x |
| `s2_nl_noloop` | 3.94x | 1.92x |
| `election88_full` | 4.44x | 2.21x |
| `logistic_regression_rhs` | 2.58x | 1.3x |
| `sw_dist_sigma` | 3.65x | 1.9x |
| `ch14_m14_4` | 5.86x | 3.08x |
<!--/gen-->

## Fast mode

<!--gen:fast_lead-->
The fast mode run is from 2026-11-13 (Stanli source `b4247512`), with models
compiled and run in fast mode (`corpus_bench.py --fast-math`). The default
mode run is from 2026-11-30 (Stanli source `43d722b1`). The two runs used
different binaries, so the comparison below is between runs.
<!--/gen-->

| Fast mode | Result |
| --- | ---: |
| Models with paired gradient timings | <!--gen:fast_population-->345<!--/gen--> |
| Median speedup over default mode | <!--gen:fast_median-->1.04x<!--/gen--> |
| Geometric-mean speedup over default mode | <!--gen:fast_geomean-->1.65x<!--/gen--> |
| Models at least 2x faster than default mode | <!--gen:fast_ge_two-->74<!--/gen--> |
| Models at least 10x faster | <!--gen:fast_ge_ten-->30<!--/gen--> |
| Models at least 100x faster | <!--gen:fast_ge_hundred-->4<!--/gen--> |
| Models faster than CmdStan in fast mode | <!--gen:fast_beats_fast-->337<!--/gen--> |
| Models faster than CmdStan in default mode | <!--gen:fast_beats_default-->337<!--/gen--> |

The large gains come from models whose likelihood repeats over the data. Fast
mode evaluates such a term once per distinct row or group.
In fast mode, <!--gen:fast_slowest-->the slowest model, `s2_multinomial`, is 4.98x slower.<!--/gen-->

The largest gains, gradient time in microseconds:

<!--gen:fast_top_table-->
| model | default | fast | fast vs default |
| --- | ---: | ---: | ---: |
| `radon_pooled` | 24.9 | 0.0754 | 330x faster |
| `nes` | 13.3 | 0.0727 | 183x faster |
| `logearn_interaction_z` | 5.6 | 0.0509 | 110x faster |
| `logearn_interaction` | 5.55 | 0.0511 | 109x faster |
| `logearn_height_male` | 3.97 | 0.0448 | 89x faster |
| `logearn_logheight_male` | 3.94 | 0.0446 | 88x faster |
| `nes_logit_model` | 6.71 | 0.101 | 67x faster |
| `earn_height` | 2.45 | 0.0382 | 64x faster |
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

A model uses fixed points instead if the reference run fails, times out after
30 minutes, or selects a point with a non-finite density or gradient. In
point 0 of the fixed points, coordinate `i` is
`0.1 + 0.05 * (i % 7) - 0.15 * (i % 3)`. For points 1 to 9, each coordinate
is drawn uniformly from (-2, 2) by a fixed integer generator, seeded from the
point and coordinate. The vectors, the counts and the reason for each
fallback are in
[`benchmark-points.json.gz`](internal/artifacts/benchmark-points.json.gz).
Both engines read the same vectors. The tables mark fallback models with †.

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

`ctsem_ctsm_post4_100` fails the check at one of its points with a scaled
error of about 1.4e-9, above the 1e-9 limit. Its reference run timed out, so it
uses the fixed points, and this run is its first measurement.
[TESTING.md](../TESTING.md#comparison-with-cmdstan-on-complete-models)
lists the numerical exceptions.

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
CmdStan stanc and build times for 402 of 402 models were reused from the build cache and not remeasured. 8 models were measured while the 1-minute load average was above 6 and timed again. `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed`, `multi_occupancy`, `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace` are from run `d601f3619b260b78` (2026-11-30).

Stanli timings in the loop-vectorization comparison are from the default run (363 of 402 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace`, `sw_bernoulli`, `sw_beta`, `sw_binomial`, `sw_categorical`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian`, `sw_gp`, `sw_hurdle_gamma`, `sw_hurdle_lognormal`, `sw_hurdle_pois`, `sw_lognormal`, `sw_ma`, `sw_me`, `sw_mi`, `sw_mixture`, `sw_mono`, `sw_mv_norescor`, `sw_mv_rescor`, `sw_negbinomial`, `sw_nonlinear`, `sw_poisson`, `sw_re_bern`, `sw_re_gauss`, `sw_re_negbin`, `sw_re_pois`, `sw_re_slope`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `i320_gp_expquad`, `i320_gp_matern32`, `i320_mi_nhanes`, `i320_pois_trunc_both`, `i320_pois_trunc_ub`, `i320_sratio_cs`, `i320_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->402<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`43d722b1cde643311ebcb8853d032bb44ef3dbca`<!--/gen-->; tracked differences and executable hashes in manifests |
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
`--timeout` set the parallelism and the limit for each model. Use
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
| `i319_pois_re` | brms Poisson model with random effects; slowed in PR #600 with an identical program | 2.16% |
| `sw_ar` | brms autoregressive model; a short loop in which each step reads the previous residuals | 1.46% |
| `eight_schools_noncentered` | tiny model, where fixed per-gradient costs dominate | 0.74% |
| `hmm_example` | hidden Markov model with a forward-algorithm loop | 2.10% |
| `one_comp_mm_elim_abs` | ODE solver | 1.55% |
| `gpcm_latent_reg_irt` | 530 parameters and large data | 1.09% |
| `cm_lba2` | cogmod model that runs as a region map | 2.56% |
| `mlumr_survival_mspline_relaxed` | mlumr model with two retained loops (`OP_LOOP`) | 1.10% |
| `hierarchical_gp` | Gaussian process covariance with Cholesky factors, 933 parameters | 3.27% |
| `kronecker_gp` | dense linear algebra: symmetric eigendecomposition and matrix products | 1.62% |
| `oncobayes2_blrm_exnex_combo3` | oncobayes2 model: CRAN package code with `multi_normal_cholesky` | 1.45% |

A control is only useful if its own timing is steadier than the shift it has
to expose. The first version of this table used `arma11`, a short scalar
time-series loop. In the initial run it had the largest spread of the 362 timed
models, 7.6% against a median of 0.62%, so it could not show a 2% to 4% change.
`sw_ar` replaces it with a model of the same kind. The additional rows fill the
paths that no earlier control reached: the region map, retained loops, Gaussian
processes, dense linear algebra and a CRAN package. `tests/test_bench_select.py`
fails if any control's spread in the published run exceeds
`max(1.5%, 2.5 × corpus median spread)`.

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
