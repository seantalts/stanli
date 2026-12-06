# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->402<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.31x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->24x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-bound-operation-graph)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->400<!--/gen--> of the <!--gen:corpus_n_grad-->402<!--/gen--> models
  that pass the numerical check.
- Linear and multilevel regressions gain the most
  ([chart by kind of model](#by-kind)). Their observations are
  independent, so Stanli can batch them into vector operations
  ([loop recovery](how-it-works.md#recovering-vector-operations-from-scalar-loops),
  [optimization details](../runtime/src/OPTIMIZATIONS.md)).
- Models with dense linear algebra, ODE solvers or sequential recurrences
  spend much of their time in Stan Math in both engines, so they gain less.
  Most of them are still faster than CmdStan.
- [Fast mode](#fast-mode) is <!--gen:fast_cmdstan_fast-->4.27x<!--/gen--> faster than CmdStan in geometric mean.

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
| `ch12_m12_4` | 3.5e+03x | 18.6k | 0.037 | 45.5 | 1.23e+03x |
| `aalto_poisson_hurdle` | 174x | 6.92k | 0.0151 | 2.31 | 154x |
| `ch12_m12_3` | 84.9x | 10.8k | 0.0114 | 1.6 | 141x |
| `ch12_m12_3_alt` | 81.9x | 11k | 0.0108 | 1.58 | 147x |
| `examplemodels_dlm_nile` | 78.6x | 10.1k | 0.0304 | 9.95 | 328x |
| `M0_model` | 57.9x | 7.46k | 0.012 | 1.71 | 142x |
| `Mt_model` | 50.2x | 11k | 0.0147 | 2.69 | 183x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.4x | 19k | 3.28 | 95.8 | 29.2x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 19.5x | 28.5k | 12.7 | 259 | 20.4x |
| `radon_pooled` | 13.7x | 9.33k | 0.232 | 4.5 | 19.4x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.9x | 68.5k | 1.49 | 21.1 | 14.1x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.8x | 47.3k | 1.02 | 14.7 | 14.5x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 12.7x | 50.6k | 1.72 | 23.6 | 13.7x |
| `radon_county_intercept` | 12.7x | 62.8k | 2.11 | 28.4 | 13.4x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 12.7x | 81.2k | 2.78 | 37.2 | 13.4x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.6x | 52.9k | 1.79 | 24.3 | 13.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.5x | 102k | 3.48 | 45.4 | 13x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 12.2x | 77.7k | 3.64 | 46.6 | 12.8x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 12.2x | 100k | 4.72 | 59.5 | 12.6x |
| `gpcm_latent_reg_irt` | 11.8x | 69k | 8.09 | 98.7 | 12.2x |
| `grsm_latent_reg_irt` | 11.2x | 63.1k | 4.28 | 52 | 12.1x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 9.99x | 59.7k | 2.65 | 28.3 | 10.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.96x | 125k | 5.63 | 58.3 | 10.3x |
| `arK` | 9.39x | 59.1k | 0.0875 | 2.54 | 29x |
| `dogs` | 9.25x | 20.7k | 0.167 | 4.02 | 24x |
| `s2_custom_vreal` | 8.24x | 10.2k | 0.0119 | 2.34 | 196x |
| `ch16_m16_1` | 7.96x | 301k | 1.06 | 10.3 | 9.7x |
| `hbayesdm_dd_hyperbolic` | 7.43x | 54.2k | 1.56 | 14.3 | 9.14x |
| `rats_model` | 7.24x | 54.5k | 0.0465 | 2.12 | 45.7x |
| `ch14_m14_5` | 6.77x | 12k | 0.0268 | 1.88 | 70.3x |
| `sw_nonlinear` | 5.9x | 10.9k | 0.0127 | 2.74 | 216x |
| `ch14_m14_4x` | 5.8x | 9.05k | 0.0172 | 1.76 | 102x |
| `ch14_m14_4` | 5.79x | 9.05k | 0.0166 | 1.76 | 107x |
| `ch09_m5_8s` | 5.63x | 1.37M | 0.548 | 4.84 | 8.84x |
| `nes` | 5.58x | 90.8k | 1.22 | 8.71 | 7.16x |
| `sw_weights` | 5.51x | 9.98k | 0.0118 | 2.33 | 198x |
| `s2_multinomial` | 5.41x | 12.9k | 0.0346 | 3.03 | 87.4x |
| `ch09_m5_8s2` | 5.35x | 1.11M | 0.472 | 4.26 | 9.03x |
| `kidscore_interaction` | 5.25x | 178k | 0.328 | 3.47 | 10.6x |
| `dogs_log` | 5.24x | 12.1k | 0.115 | 2.72 | 23.7x |
| `s2_logistic_normal` | 5.23x | 13.6k | 0.0639 | 5.57 | 87.2x |
| `ctsem_ctsm_400` † | 5.22x | 5k | 19.8 | 199 | 10x |
| `ch12_m12_7` | 5.17x | 48.6k | 25.3 | 134 | 5.27x |
| `ctsem_ctsm` | 5.12x | 1.08M | 431 | 2.3e+03 | 5.33x |
| `kidscore_interaction_z` | 5.11x | 24k | 0.0505 | 2.09 | 41.3x |
| `kidscore_interaction_c2` | 5.03x | 17.7k | 0.0395 | 1.94 | 49.2x |
| `ch12_m12_5` | 4.99x | 37.4k | 20.4 | 104 | 5.11x |
| `kidscore_mom_work` | 4.94x | 40.5k | 0.0816 | 2.07 | 25.4x |
| `logearn_height_male` | 4.94x | 189k | 0.725 | 5.28 | 7.28x |
| `kidscore_interaction_c` | 4.89x | 15.2k | 0.0358 | 1.94 | 54.1x |
| `logearn_logheight_male` | 4.88x | 715k | 2.78 | 15.1 | 5.43x |
| `logearn_interaction` | 4.88x | 322k | 1.79 | 10.5 | 5.9x |
| `s2_invgaussian` | 4.74x | 16.3k | 0.0142 | 2.55 | 180x |
| `logearn_interaction_z` | 4.74x | 22k | 0.13 | 2.5 | 19.3x |
| `dogs_hierarchical` | 4.7x | 9.37k | 0.0891 | 2.02 | 22.7x |
| `kidscore_momhsiq` | 4.62x | 90.5k | 0.133 | 2.32 | 17.4x |
| `election88_full` | 4.52x | 429k | 90.9 | 416 | 4.57x |
| `logearn_height` | 4.41x | 138k | 0.339 | 3.09 | 9.1x |
| `earn_height` | 4.37x | 150k | 0.383 | 3.36 | 8.77x |
| `log10earn_height` | 4.37x | 143k | 0.35 | 3.1 | 8.85x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 4.34x | 8.49k | 0.0099 | 2.54 | 257x |
| `s2_nl_noloop` | 4.31x | 52.6k | 0.0327 | 2.87 | 87.7x |
| `s2_cumulative_cauchit` | 4.27x | 20.7k | 0.0276 | 2.56 | 93x |
| `kidscore_momiq` | 4.27x | 60.1k | 0.0607 | 1.86 | 30.7x |
| `Mth_model` | 4.24x | 33.9k | 0.839 | 6.94 | 8.27x |
| `ch15_m15_1` | 4.24x | 30.7k | 0.0195 | 2.21 | 113x |
| `logmesquite` | 4.2x | 56.4k | 0.0338 | 2.02 | 59.8x |
| `multinma_ndmm_mspline` | 4.17x | 35.4k | 0.276 | 27.7 | 100x |
| `mesquite` | 4.16x | 160k | 0.0803 | 2.17 | 27x |
| `ch15_m15_2` | 4.16x | 32.4k | 0.0273 | 2.48 | 90.9x |
| `logmesquite_logvash` | 4.16x | 93.7k | 0.0452 | 2.3 | 50.8x |
| `logmesquite_logvas` | 4.12x | 92.3k | 0.0515 | 2.35 | 45.7x |
| `s2_car_icar` | 4.11x | 1.7M | 0.722 | 6.17 | 8.55x |
| `kidscore_momhs` | 4.01x | 24.8k | 0.0292 | 1.73 | 59.2x |
| `s2_categorical_re` | 4x | 34.6k | 0.074 | 4.62 | 62.4x |
| `sesame_one_pred_a` | 3.99x | 15.5k | 0.0152 | 1.61 | 106x |
| `nn_rbm1bJ100` † | 3.96x | 5k | 573 | 2.26e+03 | 3.95x |
| `sw_dist_sigma` | 3.92x | 10.7k | 0.0149 | 2.68 | 180x |
| `s2_gp_approx` | 3.91x | 34k | 0.0281 | 4.15 | 148x |
| `s2_nlf` | 3.9x | 9.42k | 0.0151 | 2.82 | 187x |
| `sw_spline_s` | 3.9x | 37.6k | 0.0256 | 3.36 | 131x |
| `logmesquite_logva` | 3.89x | 58.7k | 0.0245 | 2.02 | 82.6x |
| `s2_s_cc` | 3.88x | 30.5k | 0.0209 | 3.19 | 153x |
| `ch15_m15_9` | 3.84x | 11.3k | 0.0315 | 2.01 | 63.9x |
| `ch15_m15_8` | 3.81x | 10.7k | 0.0287 | 1.84 | 64.2x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 3.79x | 1.03M | 5.74 | 25.5 | 4.44x |
| `sw_me` | 3.77x | 57.9k | 0.0412 | 3.07 | 74.4x |
| `radon_county` | 3.71x | 48.8k | 1.06 | 5.78 | 5.47x |
| `s2_dist_sigma_re` | 3.71x | 29.4k | 0.0293 | 3.83 | 131x |
| `s2_car_esicar` | 3.68x | 28.9k | 0.0256 | 3.4 | 133x |
| `logmesquite_logvolume` | 3.66x | 12.4k | 0.00954 | 1.8 | 189x |
| `s2_shifted_lognormal` | 3.59x | 15.1k | 0.0158 | 2.79 | 176x |
| `s2_me2_nomecor` | 3.52x | 50.4k | 0.0571 | 3.41 | 59.8x |
| `s2_gp_by_approx` | 3.51x | 37.2k | 0.0457 | 5.01 | 110x |
| `s2_cox_cens` | 3.49x | 22.1k | 0.0295 | 4.03 | 136x |
| `hdbayes_pwe_npp` | 3.48x | 28.1k | 0.0787 | 3.77 | 47.9x |
| `kilpisjarvi` | 3.46x | 1.12M | 0.23 | 2.33 | 10.2x |
| `sw_se` | 3.46x | 7.2k | 0.0104 | 2.33 | 224x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 3.43x | 5k | 0.0459 | 4.21 | 91.7x |
| `s2_gev` | 3.42x | 12.2k | 0.0286 | 2.68 | 93.6x |
| `sw_lognormal` | 3.38x | 8.28k | 0.0119 | 2.55 | 214x |
| `i319_gauss_re` | 3.38x | 41.3k | 0.0639 | 3.94 | 61.7x |
| `s2_s_by` | 3.35x | 70.7k | 0.111 | 5.09 | 45.9x |
| `s2_mm` | 3.34x | 26.6k | 0.027 | 3.57 | 132x |
| `s2_mm_weights` | 3.33x | 27.8k | 0.0281 | 3.57 | 127x |
| `s2_sar` | 3.31x | 10.9k | 0.0383 | 3 | 78.3x |
| `walker_rw1_model_naive` | 3.31x | 453k | 2.34 | 11.1 | 4.74x |
| `ch16_m16_4` | 3.27x | 35.3k | 0.0643 | 2.02 | 31.5x |
| `s2_index_mi` | 3.26x | 18.6k | 0.0204 | 3.08 | 151x |
| `sw_spline_t2` | 3.25x | 38.1k | 0.045 | 3.89 | 86.4x |
| `ch15_m15_5` | 3.24x | 21.5k | 0.0167 | 2.23 | 134x |
| `s2_car` | 3.24x | 30.6k | 0.0298 | 3.27 | 110x |
| `bym2_offset_only` | 3.23x | 202k | 6.91 | 25.5 | 3.69x |
| `cm_exwald` | 3.23x | 68k | 2.82 | 12.4 | 4.39x |
| `oncobayes2_blrm_exnex_sa` | 3.21x | 25.3k | 0.0681 | 12.5 | 184x |
| `i320_gp_matern32` | 3.19x | 133k | 1.18 | 10.2 | 8.61x |
| `aalto_grp_aov` | 3.18x | 12.5k | 0.00846 | 2.03 | 240x |
| `sw_cumulative` | 3.17x | 9.89k | 0.0768 | 2.82 | 36.7x |
| `GLMM1_model` | 3.16x | 32.8k | 0.366 | 3.36 | 9.19x |
| `s2_cumulative_probit` | 3.16x | 13.7k | 0.0307 | 2.63 | 85.8x |
| `s2_sar_error` | 3.16x | 11.4k | 0.0419 | 3.06 | 73.1x |
| `ch09_m9_1_chains4` | 3.14x | 11.3k | 0.017 | 2.04 | 120x |
| `ch09_m9_1` | 3.13x | 11.3k | 0.0174 | 2.04 | 117x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.09x | 163k | 15 | 66.5 | 4.43x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.09x | 192k | 17.8 | 74.7 | 4.2x |
| <code>eight_schools_</code><br><code>noncentered</code> | 3.08x | 17.3k | 0.0098 | 2.27 | 231x |
| `sw_asymlaplace` | 3.08x | 23.4k | 0.0349 | 2.44 | 70x |
| `s2_t2_by` | 3.08x | 36.4k | 0.0686 | 4.89 | 71.3x |
| `ch13_m13_4nc` | 3.07x | 75.5k | 0.584 | 4.04 | 6.92x |
| `s2_cox` | 3.06x | 30.6k | 0.0375 | 3.08 | 82.2x |
| `cm_geg` | 3.05x | 54k | 1.19 | 6.54 | 5.48x |
| `s2_gr_by` | 3.03x | 33.2k | 0.0267 | 3.85 | 144x |
| `sw_re_gauss` | 3.02x | 29.1k | 0.0232 | 3.46 | 150x |
| `Mtbh_model` | 3.02x | 34.3k | 0.548 | 5.86 | 10.7x |
| `s2_mmc` | 2.99x | 35.4k | 0.055 | 6.06 | 110x |
| `normal_mixture` | 2.93x | 7.96k | 0.228 | 1.99 | 8.7x |
| `rstanarm_glmer_bernoulli` | 2.92x | 57.3k | 0.367 | 15.4 | 41.9x |
| `cm_exgaussian` | 2.91x | 14k | 0.194 | 3.25 | 16.8x |
| `ch14_m14_10` | 2.9x | 11.2k | 1.79 | 8.33 | 4.66x |
| `ch11_m11_10` | 2.9x | 10.7k | 0.00893 | 2.24 | 251x |
| `s2_mi_lognormal` | 2.9x | 14.8k | 0.0202 | 3.47 | 172x |
| `s2_hurdle_cumulative` | 2.89x | 11.2k | 0.0385 | 3.06 | 79.4x |
| `sw_hurdle_lognormal` | 2.89x | 12.5k | 0.0223 | 2.42 | 109x |
| `aalto_lin` | 2.88x | 18.2k | 0.0101 | 2.04 | 202x |
| `sw_gamma` | 2.86x | 9.45k | 0.0138 | 2.6 | 188x |
| `aalto_lin_std` | 2.85x | 11k | 0.00977 | 2.28 | 233x |
| `sw_student` | 2.85x | 12.7k | 0.0161 | 2.71 | 169x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 2.85x | 34.3k | 0.249 | 13 | 52.2x |
| `s2_cumulative_cloglog` | 2.85x | 20.3k | 0.0338 | 2.53 | 74.8x |
| `ch14_m14_9` | 2.84x | 12.5k | 1.94 | 8.65 | 4.45x |
| `stanguide_changepoint` | 2.82x | 7.05k | 0.67 | 3.86 | 5.76x |
| `sw_acat` | 2.82x | 12.2k | 0.638 | 4.47 | 7.01x |
| `bmgarch_bekk_arma` † | 2.8x | 5k | 0.875 | 17.6 | 20.2x |
| `s2_gr_student` | 2.78x | 52.2k | 0.0449 | 4.14 | 92.2x |
| `dogs_nonhierarchical` | 2.78x | 56.4k | 0.877 | 8.81 | 10x |
| `hierarchical_gp` | 2.77x | 352k | 5.46 | 23.9 | 4.37x |
| `bayesdfa_dfa` | 2.76x | 171k | 0.254 | 32.2 | 127x |
| `aalto_grp_prior_mean` | 2.75x | 19.3k | 0.0112 | 2.14 | 191x |
| `blr` | 2.74x | 32.4k | 0.0195 | 2.14 | 110x |
| `ch15_m15_6` | 2.7x | 15.6k | 0.0116 | 1.92 | 166x |
| `sw_hurdle_pois` | 2.67x | 10.4k | 0.0261 | 2.21 | 84.9x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.65x | 27.9k | 0.149 | 3.82 | 25.6x |
| `sw_acat_cs` | 2.65x | 18.3k | 1.22 | 7.05 | 5.8x |
| `multi_occupancy` | 2.65x | 98.9k | 2.28 | 11 | 4.84x |
| `s2_me2` | 2.64x | 71.6k | 0.125 | 5.99 | 48x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.6x | 44.4k | 1.71 | 6.33 | 3.69x |
| `low_dim_gauss_mix` | 2.59x | 14k | 0.576 | 3.47 | 6.03x |
| `ldaK5` † | 2.56x | 5k | 12.1 | 32.4 | 2.69x |
| `accel_gp` | 2.56x | 1.5M | 5.58 | 18.9 | 3.39x |
| `eight_schools_centered` | 2.55x | 32.4k | 0.0111 | 1.92 | 173x |
| `GLMM_Poisson_model` | 2.55x | 75.6k | 0.069 | 3.03 | 43.9x |
| `s2_mv_shared_re` | 2.54x | 36.8k | 0.0565 | 6.17 | 109x |
| `i319_pois_re2` | 2.54x | 173k | 0.756 | 5.92 | 7.84x |
| `pilots` | 2.53x | 551k | 0.202 | 2.66 | 13.2x |
| `i320_mi_nhanes` | 2.52x | 312k | 0.239 | 4.14 | 17.3x |
| `aalto_grp_prior_mean_var` | 2.51x | 59.3k | 0.026 | 3.03 | 117x |
| `logistic_regression_rhs` | 2.49x | 137k | 5.6 | 17.6 | 3.14x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.48x | 887k | 2.73 | 9.71 | 3.55x |
| `lsat_model` | 2.47x | 40.8k | 1.59 | 6.46 | 4.07x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.47x | 33.5k | 0.925 | 14.6 | 15.8x |
| `ldaK2` | 2.47x | 19.8k | 0.876 | 4.73 | 5.4x |
| `s2_rate` | 2.47x | 7.8k | 0.0129 | 2.46 | 191x |
| `ch11_m11_5` | 2.46x | 29.3k | 0.186 | 2.49 | 13.4x |
| `ch14_m14_3` | 2.46x | 65.2k | 0.575 | 6.66 | 11.6x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 2.46x | 23.8k | 0.164 | 2.61 | 16x |
| `ch12_m12_6` | 2.46x | 111k | 129 | 319 | 2.47x |
| `accel_splines` | 2.45x | 1.86M | 7.51 | 22 | 2.92x |
| `sw_re_slope` | 2.45x | 53.4k | 0.0613 | 5.88 | 96x |
| `diamonds` | 2.45x | 1.51M | 19.9 | 51.1 | 2.57x |
| `GLM_Poisson_model` | 2.44x | 29.5k | 0.022 | 2.32 | 105x |
| `ch15_m15_3` | 2.42x | 7.74k | 0.0997 | 1.75 | 17.5x |
| `Mh_model` | 2.42x | 53.8k | 0.909 | 4.46 | 4.91x |
| `sw_skewnormal` | 2.4x | 15.5k | 0.0252 | 2.85 | 113x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.39x | 244k | 0.683 | 4.26 | 6.23x |
| `hier_2pl` | 2.39x | 59.4k | 10.8 | 32 | 2.98x |
| `examplemodels_ms` | 2.38x | 27.4k | 30.1 | 76.5 | 2.54x |
| `irt_2pl` | 2.37x | 61.4k | 0.958 | 5.22 | 5.45x |
| `losscurve_sislob` | 2.37x | 21.3k | 0.0319 | 3.18 | 99.8x |
| `ch13_m13_4b` | 2.34x | 34.4k | 0.229 | 2.8 | 12.3x |
| `ch15_m15_4` | 2.34x | 8.81k | 0.0973 | 1.74 | 17.9x |
| `cm_bisa` | 2.33x | 27.9k | 0.581 | 4.45 | 7.67x |
| `ch13_m13_4` | 2.3x | 34.4k | 0.232 | 2.93 | 12.6x |
| `ch09_mp` | 2.29x | 38.9k | 0.0078 | 1.16 | 149x |
| `sw_vonmises` | 2.29x | 730k | 0.501 | 3.65 | 7.3x |
| `ctsem_ctsm_post4_100` | 2.29x | 616k | 1.18e+04 | 2.72e+04 | 2.3x |
| `ch13_m13_6` | 2.29x | 36.1k | 0.243 | 2.94 | 12.1x |
| `cm_lognormal` | 2.28x | 68k | 2.33 | 8.69 | 3.73x |
| `sw_re_bern` | 2.28x | 27.4k | 0.0275 | 3.54 | 128x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.28x | 27.3k | 0.0521 | 2.35 | 45.2x |
| `sw_zi_poisson` | 2.25x | 11.5k | 0.0223 | 2.2 | 98.5x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 2.25x | 1.45M | 3.8 | 11.2 | 2.93x |
| `ch14_m14_7` | 2.24x | 143k | 2.16 | 13.5 | 6.23x |
| `cm_rdm` | 2.23x | 67.7k | 7.36 | 19.8 | 2.69x |
| `iohmm_reg` | 2.2x | 462k | 72.1 | 163 | 2.26x |
| `ch11_m11_4` | 2.19x | 16.5k | 0.0976 | 2.17 | 22.2x |
| `bones_model` | 2.17x | 14.7k | 0.38 | 3.28 | 8.63x |
| `ch13_m13_7` | 2.15x | 19.9k | 0.00722 | 1.18 | 163x |
| `ch09_m9_5` | 2.15x | 398k | 0.0641 | 1.57 | 24.5x |
| `ch13_m13_5` | 2.15x | 18.9k | 0.112 | 2.45 | 21.9x |
| `ch09_m9_3` | 2.14x | 10.8k | 0.00762 | 1.41 | 185x |
| `ch09_m9_4` | 2.14x | 1.55M | 0.233 | 1.92 | 8.26x |
| `extra_hurdle_poisson` | 2.14x | 8.4k | 0.00852 | 1.47 | 172x |
| `ch09_m9_2` | 2.13x | 46.7k | 0.0103 | 1.41 | 137x |
| `walker_rw1_model` | 2.13x | 16.9k | 0.702 | 6 | 8.54x |
| `ch11_m11_8` | 2.12x | 50.9k | 0.0203 | 1.89 | 93.1x |
| `seeds_centered_model` | 2.12x | 41.5k | 0.0402 | 2.75 | 68.6x |
| `2pl_latent_reg_irt` | 2.11x | 51.2k | 3.61 | 12.9 | 3.58x |
| `normal_mixture_k` | 2.1x | 243k | 42.8 | 92.2 | 2.15x |
| `cm_lnr` | 2.1x | 41.9k | 4.18 | 12.5 | 2.98x |
| `aalto_lin_std_t` | 2.1x | 13k | 0.0112 | 2.53 | 226x |
| `ch13_m13_7nc` | 2.1x | 7.88k | 0.00765 | 1.21 | 159x |
| `cm_loggamma` | 2.09x | 226k | 5.98 | 15.8 | 2.64x |
| `prophet` | 2.08x | 1.66M | 56 | 120 | 2.14x |
| `sw_re_pois` | 2.08x | 30k | 0.0327 | 3.4 | 104x |
| `kronecker_gp` | 2.07x | 2M | 217 | 457 | 2.11x |
| `examplemodels_stagnant2` | 2.06x | 56.7k | 0.0303 | 2.05 | 67.8x |
| `cm_logstudent` | 2.06x | 2.02M | 25.5 | 55.6 | 2.18x |
| `cm_logweibull` | 2.04x | 90.4k | 1.57 | 6.29 | 4x |
| `sw_exgaussian` | 2.04x | 25.1k | 0.0309 | 2.8 | 90.8x |
| `dugongs_model` | 2.02x | 33.4k | 0.024 | 2.01 | 83.8x |
| `sw_hurdle_gamma` | 2.01x | 13.3k | 0.0333 | 2.42 | 72.5x |
| `sw_cens` | 2x | 10.8k | 0.0225 | 3.17 | 141x |
| `ch11_m11_6` | 1.97x | 16.7k | 0.0157 | 1.98 | 126x |
| `cm_lnr_bench` | 1.97x | 40.1k | 8.34 | 20.3 | 2.43x |
| `multinma_smoking_re` | 1.93x | 120k | 0.225 | 16.5 | 73x |
| `s2_cens_interval` | 1.93x | 8.94k | 0.0231 | 2.61 | 113x |
| `cm_weibull` | 1.93x | 2.03M | 32.6 | 65.8 | 2.02x |
| `i319_pois_re` | 1.91x | 192k | 0.673 | 4.94 | 7.35x |
| `wells_dist` | 1.89x | 26.5k | 0.594 | 2.81 | 4.74x |
| `s2_gp_by_gr` | 1.88x | 59.6k | 0.338 | 8.66 | 25.6x |
| `s2_fcor` | 1.87x | 9.87k | 0.0797 | 3.93 | 49.3x |
| `cm_gamma` | 1.86x | 2.01M | 36.7 | 71.5 | 1.95x |
| `s2_zi_asymlaplace` | 1.85x | 28.3k | 0.0745 | 2.54 | 34.1x |
| `soil_incubation` | 1.85x | 203k | 5.1 | 11.6 | 2.29x |
| `ch11_m11_7` | 1.84x | 7.03k | 0.00862 | 1.77 | 206x |
| `s2_mixture_theta` | 1.84x | 80.4k | 0.389 | 4.07 | 10.5x |
| `sw_mi` | 1.84x | 15.1k | 0.0187 | 2.72 | 145x |
| `cm_choco` | 1.84x | 15.1k | 0.63 | 4.8 | 7.61x |
| `cm_invweibull` | 1.83x | 87.1k | 1.74 | 6.32 | 3.62x |
| `cm_lba1` | 1.82x | 145k | 7.43 | 16.9 | 2.27x |
| `sw_ma` | 1.81x | 11.1k | 0.0281 | 3.14 | 112x |
| `sw_beta` | 1.8x | 8.99k | 0.0243 | 2.74 | 113x |
| `gp_pois_regr` | 1.78x | 396k | 0.613 | 6.14 | 10x |
| `sw_zi_binomial` | 1.77x | 10.2k | 0.0307 | 2.24 | 73x |
| `ch13_m13_1` | 1.77x | 18.5k | 0.0207 | 1.93 | 93.1x |
| `ch13_m13_3` | 1.76x | 27.8k | 0.0341 | 2.02 | 59.2x |
| `cm_betagate` | 1.76x | 11.8k | 0.385 | 3.71 | 9.64x |
| `cm_invgamma` | 1.76x | 79k | 1.57 | 5.89 | 3.76x |
| `s2_zoi_beta` | 1.76x | 12.1k | 0.0533 | 2.57 | 48.2x |
| `seeds_model` | 1.75x | 38.4k | 0.0373 | 2.5 | 66.9x |
| `ch13_m13_2` | 1.75x | 22.9k | 0.0262 | 2.11 | 80.5x |
| `ch14_m14_11` | 1.75x | 12.7k | 4.95 | 11.6 | 2.34x |
| `Mb_model` | 1.73x | 11k | 0.374 | 2.85 | 7.63x |
| `s2_zi_beta` | 1.73x | 10.2k | 0.0464 | 2.53 | 54.6x |
| `sw_arma` | 1.73x | 42.2k | 0.108 | 3.36 | 31.1x |
| `s2_threading` | 1.7x | 11.8k | 0.0123 | 2.22 | 181x |
| `s2_unstr` | 1.7x | 46.4k | 0.188 | 6.76 | 35.9x |
| `seeds_stanified_model` | 1.7x | 42.2k | 0.0394 | 2.41 | 61x |
| `s2_mv_subset` | 1.7x | 12.1k | 0.0145 | 2.3 | 159x |
| `i320_gp_expquad` | 1.69x | 52.4k | 0.47 | 7.37 | 15.7x |
| `rstanarm_glm_gaussian` | 1.68x | 14.9k | 0.0784 | 23.6 | 301x |
| `s2_dirichlet` | 1.67x | 12.6k | 0.109 | 3.38 | 31x |
| `lotka_volterra` | 1.67x | 75.1k | 2.68 | 7.66 | 2.86x |
| `s2_com_poisson` | 1.64x | 42.5k | 0.777 | 3.72 | 4.79x |
| `cm_lba2` | 1.64x | 140k | 12.6 | 24.1 | 1.92x |
| `ch11_m11_11` | 1.64x | 143k | 0.0663 | 2.68 | 40.3x |
| `i320_sratio_cs` | 1.63x | 20.4k | 1.25 | 5.9 | 4.73x |
| `sw_cratio_cs` | 1.63x | 13.7k | 0.878 | 5.01 | 5.71x |
| `gp_regr` | 1.63x | 8.82k | 0.0244 | 4.79 | 196x |
| `hmm_example` | 1.62x | 25.1k | 0.441 | 3.85 | 8.74x |
| `sw_ar` | 1.61x | 10.4k | 0.0275 | 3.12 | 114x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 1.6x | 99.2k | 1.34 | 4.53 | 3.39x |
| `s2_ar_cov` | 1.6x | 11.2k | 0.055 | 6.19 | 113x |
| `sw_mv_norescor` | 1.6x | 11.6k | 0.016 | 2.3 | 144x |
| `covid19imperial_v2` | 1.6x | 473k | 104 | 172 | 1.65x |
| `sir` | 1.59x | 127k | 20.5 | 35.3 | 1.72x |
| `covid19imperial_v3` | 1.59x | 473k | 104 | 173 | 1.66x |
| `sw_mixture` | 1.57x | 303k | 1.3 | 5.68 | 4.39x |
| `s2_cosy` | 1.56x | 14.7k | 0.0698 | 5.53 | 79.3x |
| `sw_sratio` | 1.55x | 10.4k | 0.504 | 3.2 | 6.35x |
| `s2_mo_simo_prior` | 1.55x | 21.3k | 0.0389 | 2.88 | 74.1x |
| `ch14_m14_2` | 1.55x | 135k | 2.1 | 9.85 | 4.69x |
| `s2_frechet` | 1.55x | 33.2k | 0.0722 | 2.9 | 40.2x |
| `sw_gaussian` | 1.54x | 10.9k | 0.0119 | 2.11 | 177x |
| `sw_cratio` | 1.53x | 10.4k | 0.497 | 3.17 | 6.37x |
| `sw_mono` | 1.52x | 20.4k | 0.0363 | 2.85 | 78.4x |
| `i320_sratio_plain` | 1.51x | 15.4k | 0.743 | 3.7 | 4.98x |
| `sw_re_negbin` | 1.5x | 30.3k | 0.0652 | 3.68 | 56.4x |
| `mlumr_survival_relaxed` | 1.48x | 96.9k | 8.59 | 18.2 | 2.12x |
| `sw_gp` | 1.48x | 47.3k | 0.787 | 7.17 | 9.11x |
| `rbioacc_odetk` | 1.48x | 20.4k | 3.26 | 10.2 | 3.12x |
| `ch14_m14_6x` | 1.47x | 21.6k | 1.61 | 8.51 | 5.3x |
| `ch14_m14_6` | 1.47x | 21.6k | 1.65 | 8.55 | 5.2x |
| `sw_weibull` | 1.47x | 10.3k | 0.0279 | 2.75 | 98.9x |
| `sw_zi_negbin` | 1.46x | 20.5k | 0.0711 | 2.37 | 33.4x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 1.45x | 51k | 0.0531 | 2.82 | 53.1x |
| `ch15_m15_7` | 1.45x | 28k | 0.261 | 7.09 | 27.1x |
| `beeguts_guts_sd` | 1.44x | 18.9k | 13.3 | 23.8 | 1.79x |
| `ch14_m14_1` | 1.44x | 37.6k | 0.187 | 6.71 | 35.9x |
| `examplemodels_arch1` | 1.42x | 13.8k | 0.0545 | 1.33 | 24.4x |
| `ch11_m11_9` | 1.42x | 5.08k | 0.00771 | 1.49 | 193x |
| `surgical_model` | 1.42x | 22.2k | 0.0178 | 2.23 | 125x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 1.4x | 5k | 0.089 | 3.69 | 41.5x |
| `rstanarm_glmer_nb_count` | 1.4x | 221k | 1.57 | 17.6 | 11.2x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.39x | 87.8k | 3.07 | 17.3 | 5.64x |
| `stanguide_cjs_history` | 1.39x | 60.8k | 0.0272 | 1.86 | 68.6x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 1.38x | 47.5k | 9.09 | 16.2 | 1.78x |
| `sw_mv_rescor` | 1.38x | 13.3k | 0.0777 | 5.25 | 67.6x |
| `examplemodels_ssm` | 1.38x | 186k | 0.119 | 2.32 | 19.4x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.37x | 334k | 39.1 | 59.7 | 1.53x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.36x | 42.6k | 0.665 | 9.43 | 14.2x |
| `i319_negbin_re` | 1.36x | 66.7k | 0.633 | 4.79 | 7.57x |
| `ch11_m_pois` | 1.35x | 6.85k | 0.00722 | 1.4 | 193x |
| `hmm_gaussian` | 1.35x | 63.9k | 13.4 | 22 | 1.64x |
| `ch14_m14_8nc` | 1.35x | 263k | 0.714 | 5.96 | 8.35x |
| `examplemodels_mr_ss` | 1.34x | 9.59k | 4.16 | 7.64 | 1.84x |
| `GLM_Binomial_model` | 1.34x | 13.3k | 0.0228 | 2.3 | 101x |
| `ch12_m12_1` | 1.32x | 11.8k | 0.0204 | 2.21 | 108x |
| `Rate_4_model` | 1.31x | 8.3k | 0.00827 | 1.39 | 168x |
| `one_comp_mm_elim_abs` | 1.3x | 18.9k | 6.48 | 10.7 | 1.66x |
| `examplemodels_kidney` | 1.3x | 183k | 1.31 | 4.57 | 3.5x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 1.3x | 63.3k | 4.91 | 13.7 | 2.78x |
| `Rate_1_model` | 1.29x | 4.69k | 0.00707 | 1.25 | 177x |
| `aalto_binomb` | 1.29x | 5.61k | 0.00746 | 1.28 | 172x |
| `sw_binomial` | 1.29x | 7.52k | 0.0229 | 2.42 | 106x |
| `s2_beta_binomial` | 1.29x | 10.4k | 0.0493 | 2.6 | 52.7x |
| `sw_cumulative_cs` | 1.29x | 22.3k | 1.09 | 5 | 4.59x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.28x | 5k | 1.48 | 7 | 4.72x |
| `nn_rbm1bJ10` | 1.28x | 2.03M | 321 | 414 | 1.29x |
| `aalto_binom` | 1.28x | 5.11k | 0.00747 | 1.25 | 168x |
| `rstanarm_polr` | 1.27x | 15.2k | 0.104 | 4.92 | 47.3x |
| `aalto_bern` | 1.26x | 5.11k | 0.00791 | 1.44 | 182x |
| `stanguide_copula` | 1.25x | 13.5k | 0.272 | 4.19 | 15.4x |
| `hmm_drive_1` | 1.25x | 39.6k | 4.86 | 9.99 | 2.06x |
| `bayesdfa_dfa_gp` † | 1.25x | 5k | 0.0801 | 31.7 | 396x |
| `s2_discrete_weibull` | 1.24x | 31.8k | 0.109 | 2.41 | 22x |
| `hdbayes_lm_npp` | 1.24x | 88.7k | 0.167 | 6.47 | 38.7x |
| `Rate_3_model` | 1.24x | 5.2k | 0.00786 | 1.28 | 163x |
| `Rate_5_model` | 1.23x | 5.33k | 0.00866 | 1.38 | 160x |
| `ch12_m12_2` | 1.22x | 64.2k | 0.0688 | 3.14 | 45.7x |
| `hbayesdm_prl_rp` | 1.22x | 49.6k | 8.06 | 13.4 | 1.66x |
| `s2_weights_trunc` | 1.21x | 25.1k | 0.152 | 2.65 | 17.4x |
| `s2_custom_vint` | 1.21x | 10.5k | 0.0599 | 2.41 | 40.3x |
| `aalto_binom2` | 1.2x | 7.7k | 0.00896 | 1.39 | 155x |
| `ch14_m14_8` | 1.2x | 204k | 0.584 | 4.38 | 7.49x |
| `sw_trunc` | 1.19x | 27.2k | 0.16 | 2.59 | 16.3x |
| `sw_bernoulli` | 1.18x | 8.63k | 0.0118 | 2.07 | 176x |
| `Rate_2_model` | 1.18x | 7.31k | 0.00841 | 1.42 | 169x |
| `s2_hurdle_negbin` | 1.18x | 15.2k | 0.102 | 2.39 | 23.5x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.18x | 21.6k | 3.94 | 7.08 | 1.8x |
| `cm_invgaussian` † | 1.16x | 5k | 0.516 | 4.42 | 8.57x |
| `hmm_drive_0` | 1.15x | 24.5k | 3 | 7.42 | 2.47x |
| `hbayesdm_igt_pvl_delta` | 1.15x | 112k | 4.81 | 9.51 | 1.98x |
| `sw_poisson` | 1.13x | 9.85k | 0.0147 | 1.91 | 130x |
| `Survey_model` | 1.13x | 11.1k | 0.676 | 2.67 | 3.95x |
| `bmgarch_ccc` † | 1.12x | 5k | 0.754 | 14.8 | 19.6x |
| `i320_pois_trunc_ub` | 1.1x | 21.9k | 0.524 | 2.87 | 5.48x |
| `sw_categorical` | 1.08x | 11k | 0.0218 | 3.17 | 145x |
| `hbayesdm_gng_m4` | 1.07x | 67.7k | 22.6 | 31.5 | 1.4x |
| `i320_pois_trunc_both` | 1.07x | 21.9k | 0.647 | 3.25 | 5.02x |
| `sw_negbinomial` | 1.06x | 1.49M | 2.1 | 4.42 | 2.11x |
| `i319_pois_fixed` | 1.05x | 24k | 0.0728 | 2.16 | 29.7x |
| `arma11` | 1.05x | 11.2k | 0.07 | 1.97 | 28.1x |
| `examplemodels_sur` | 1.04x | 30.2k | 0.597 | 4.77 | 8x |
| `wells_dist100_model` | 1.04x | 11.5k | 0.204 | 2.19 | 10.7x |
| `s2_mi_trunc_lb` | 1.04x | 37.9k | 0.199 | 3.51 | 17.7x |
| `cm_ddm` † | 1.04x | 5k | 781 | 818 | 1.05x |
| `garch11` | 1.03x | 23.3k | 0.19 | 2.07 | 10.9x |
| `wells_dae_c_model` | 1.03x | 16.5k | 0.327 | 2.52 | 7.69x |
| `nes_logit_model` | 1.03x | 17.8k | 0.128 | 2.06 | 16.2x |
| `wells_interaction_model` | 1.02x | 32.1k | 0.661 | 2.7 | 4.09x |
| `wells_dae_model` | 1.02x | 24.2k | 0.504 | 2.55 | 5.06x |
| `aalto_poisson_simple` | 1.02x | 5.02k | 0.0131 | 1.56 | 119x |
| `wells_daae_c_model` | 1.01x | 17.6k | 0.379 | 2.58 | 6.8x |
| `s2_wiener` | 1.01x | 14.7k | 0.362 | 2.85 | 7.88x |
| `wells_dae_inter_model` | 1.01x | 12.8k | 0.283 | 2.45 | 8.65x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.01x | 11.2k | 0.237 | 2.37 | 9.96x |
| `wells_dist100ars_model` | 1.01x | 19.1k | 0.365 | 2.4 | 6.56x |
| `aalto_gpareto` | 1.01x | 9.37k | 0.0132 | 1.81 | 137x |
| `i319_negbin_fixed` | 1x | 19.4k | 0.19 | 2.59 | 13.6x |
| `cm_betadiscrete` | 0.984x | 9.91k | 23.1 | 25.9 | 1.12x |
| `stanguide_ode_adjoint` | 0.802x | 23.4k | 7.88 | 9.6 | 1.22x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `80a3424aedae8479` (2026-12-06).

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
With loop vectorization on, the median model's gradient is 2.12x faster in Stanli than in CmdStan, against 2.37x for default CmdStan. The speedup changes by more than 10% on 139 of 362 models: it shrinks on 129 and grows on 10. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 13.7x | 3.6x |
| `sw_nonlinear` | 5.9x | 2.42x |
| `dogs` | 9.25x | 4.11x |
| `blr` | 2.74x | 1.25x |
| `s2_nl_noloop` | 4.31x | 2.07x |
| `ch14_m14_5` | 6.77x | 3.25x |
| `election88_full` | 4.52x | 2.22x |
| `logistic_regression_rhs` | 2.49x | 1.27x |
| `sw_dist_sigma` | 3.92x | 2.06x |
| `ch14_m14_4` | 5.79x | 3.09x |
<!--/gen-->

## Fast mode

<!--gen:fast_lead-->
The fast mode run is from 2026-11-13 (Stanli source `b4247512`), with models
compiled and run in fast mode (`corpus_bench.py --fast-math`). The default
mode run is from 2026-12-06 (Stanli source `f32ed2f3`). The two runs used
different binaries, so the comparison below is between runs.
<!--/gen-->

| Fast mode | Result |
| --- | ---: |
| Models with paired gradient timings | <!--gen:fast_population-->346<!--/gen--> |
| Median speedup over default mode | <!--gen:fast_median-->1.03x<!--/gen--> |
| Geometric-mean speedup over default mode | <!--gen:fast_geomean-->1.60x<!--/gen--> |
| Models at least 2x faster than default mode | <!--gen:fast_ge_two-->76<!--/gen--> |
| Models at least 10x faster | <!--gen:fast_ge_ten-->29<!--/gen--> |
| Models at least 100x faster | <!--gen:fast_ge_hundred-->4<!--/gen--> |
| Models faster than CmdStan in fast mode | <!--gen:fast_beats_fast-->338<!--/gen--> |
| Models faster than CmdStan in default mode | <!--gen:fast_beats_default-->344<!--/gen--> |

The large gains come from models whose likelihood repeats over the data. Fast
mode evaluates such a term once per distinct row or group.
In fast mode, <!--gen:fast_slowest-->the slowest model, `s2_multinomial`, is 5.01x slower.<!--/gen-->

The largest gains, gradient time in microseconds:

<!--gen:fast_top_table-->
| model | default | fast | fast vs default |
| --- | ---: | ---: | ---: |
| `radon_pooled` | 23.7 | 0.0754 | 314x faster |
| `nes` | 13.3 | 0.0727 | 183x faster |
| `logearn_interaction_z` | 5.55 | 0.0509 | 109x faster |
| `logearn_interaction` | 5.53 | 0.0511 | 108x faster |
| `logearn_logheight_male` | 3.88 | 0.0446 | 87x faster |
| `logearn_height_male` | 3.79 | 0.0448 | 85x faster |
| `nes_logit_model` | 6.76 | 0.101 | 67x faster |
| `earn_height` | 2.5 | 0.0382 | 66x faster |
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
CmdStan stanc and build times for 402 of 402 models were reused from the build cache and not remeasured. 45 models were measured while the 1-minute load average was above 6 and timed again. `examplemodels_stochvol_optimized`, `examplemodels_sum_to_zero_binomial`, `examplemodels_sur`, `extra_hurdle_poisson`, `garch11`, `gp_pois_regr`, `gp_regr`, `gpcm_latent_reg_irt`, `grsm_latent_reg_irt`, `hbayesdm_dd_hyperbolic`, `hbayesdm_gng_m4`, `hbayesdm_igt_pvl_delta`, `hbayesdm_prl_rp`, `hdbayes_lm_npp`, `hdbayes_pwe_npp`, `nn_rbm1bJ100`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `radon_partially_pooled_centered`, `radon_partially_pooled_noncentered`, `radon_pooled`, `radon_variable_intercept_centered`, `radon_variable_intercept_noncentered`, `radon_variable_intercept_slope_centered`, `radon_variable_intercept_slope_noncentered`, `radon_variable_slope_centered`, `radon_variable_slope_noncentered`, `rats_model`, `rbioacc_odetk`, `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr`, `s2_ar_cov`, `s2_beta_binomial` are from run `59032de750b6a393` (2026-12-06).

Stanli timings in the loop-vectorization comparison are from the default run (363 of 402 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace`, `sw_bernoulli`, `sw_beta`, `sw_binomial`, `sw_categorical`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian`, `sw_gp`, `sw_hurdle_gamma`, `sw_hurdle_lognormal`, `sw_hurdle_pois`, `sw_lognormal`, `sw_ma`, `sw_me`, `sw_mi`, `sw_mixture`, `sw_mono`, `sw_mv_norescor`, `sw_mv_rescor`, `sw_negbinomial`, `sw_nonlinear`, `sw_poisson`, `sw_re_bern`, `sw_re_gauss`, `sw_re_negbin`, `sw_re_pois`, `sw_re_slope`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `i320_gp_expquad`, `i320_gp_matern32`, `i320_mi_nhanes`, `i320_pois_trunc_both`, `i320_pois_trunc_ub`, `i320_sratio_cs`, `i320_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->402<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`f32ed2f317c6f17fc8192928d4b784122daae8db`<!--/gen-->; tracked differences and executable hashes in manifests |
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
