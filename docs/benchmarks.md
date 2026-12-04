# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->402<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.31x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->24x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-bound-operation-graph)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->390<!--/gen--> of the <!--gen:corpus_n_grad-->398<!--/gen--> models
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
| `ch12_m12_4` | 3.51e+03x | 18.6k | 0.034 | 41.7 | 1.23e+03x |
| `aalto_poisson_hurdle` | 177x | 6.92k | 0.0136 | 2.04 | 150x |
| `ch12_m12_3` | 84.8x | 10.8k | 0.0104 | 1.4 | 134x |
| `ch12_m12_3_alt` | 82.4x | 11k | 0.0103 | 1.39 | 135x |
| `examplemodels_dlm_nile` | 76x | 10.1k | 0.0289 | 9.27 | 321x |
| `M0_model` | 58.2x | 7.46k | 0.0109 | 1.5 | 138x |
| `Mt_model` | 52.5x | 11k | 0.0134 | 2.38 | 178x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.8x | 19k | 3.08 | 88.9 | 28.8x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.6x | 28.5k | 12.3 | 237 | 19.3x |
| `radon_pooled` | 14.4x | 9.33k | 0.232 | 4.58 | 19.8x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.9x | 47.3k | 1.02 | 14.7 | 14.4x |
| `radon_county_intercept` | 12.9x | 62.8k | 2.11 | 28.6 | 13.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 12.7x | 50.6k | 1.72 | 23.4 | 13.6x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.7x | 102k | 3.49 | 46 | 13.2x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.6x | 52.9k | 1.79 | 24.2 | 13.5x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.6x | 68.5k | 1.5 | 20.5 | 13.7x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 12.5x | 81.2k | 2.79 | 36.7 | 13.2x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 12.3x | 77.7k | 3.64 | 46.3 | 12.7x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 12.1x | 100k | 4.72 | 59.4 | 12.6x |
| `gpcm_latent_reg_irt` | 11.8x | 69k | 7.97 | 97.8 | 12.3x |
| `grsm_latent_reg_irt` | 11.4x | 63.1k | 4.21 | 51.7 | 12.3x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 10x | 59.7k | 2.65 | 28.2 | 10.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.96x | 125k | 5.65 | 58.4 | 10.3x |
| `arK` | 9.88x | 59.1k | 0.0791 | 2.27 | 28.7x |
| `dogs` | 9.21x | 20.7k | 0.162 | 3.61 | 22.3x |
| `s2_custom_vreal` | 8.28x | 10.2k | 0.0107 | 2.18 | 203x |
| `ch16_m16_1` | 7.66x | 301k | 1.02 | 9.46 | 9.23x |
| `rats_model` | 7.36x | 54.5k | 0.0463 | 2.03 | 43.9x |
| `hbayesdm_dd_hyperbolic` | 7.2x | 54.2k | 1.59 | 14 | 8.82x |
| `ch14_m14_5` | 6.67x | 12k | 0.0254 | 1.64 | 64.8x |
| `sw_nonlinear` | 5.95x | 10.9k | 0.012 | 2.57 | 215x |
| `ch14_m14_4` | 5.78x | 9.05k | 0.0159 | 1.53 | 96.2x |
| `ch14_m14_4x` | 5.73x | 9.05k | 0.0158 | 1.53 | 96.4x |
| `sw_weights` | 5.62x | 9.98k | 0.0114 | 2.21 | 193x |
| `ch09_m5_8s` | 5.59x | 1.37M | 0.511 | 4.35 | 8.5x |
| `nes` | 5.58x | 90.8k | 1.15 | 8.25 | 7.17x |
| `dogs_log` | 5.46x | 12.1k | 0.107 | 2.4 | 22.4x |
| `ch09_m5_8s2` | 5.44x | 1.11M | 0.434 | 3.86 | 8.88x |
| `s2_multinomial` | 5.44x | 12.9k | 0.033 | 2.78 | 84.2x |
| `kidscore_interaction` | 5.14x | 178k | 0.319 | 3.3 | 10.3x |
| `ctsem_ctsm_400` † | 5.12x | 5k | 18.6 | 177 | 9.52x |
| `kidscore_interaction_c` | 5.1x | 15.2k | 0.0335 | 1.83 | 54.6x |
| `ch12_m12_7` | 5.07x | 48.6k | 23.7 | 122 | 5.15x |
| `ctsem_ctsm` | 5.02x | 1.08M | 410 | 2.14e+03 | 5.22x |
| `kidscore_mom_work` | 5.01x | 40.5k | 0.0776 | 1.96 | 25.3x |
| `kidscore_interaction_c2` | 5.01x | 17.7k | 0.038 | 1.83 | 48.2x |
| `logearn_height_male` | 4.99x | 189k | 0.704 | 5.09 | 7.23x |
| `kidscore_interaction_z` | 4.99x | 24k | 0.0492 | 1.97 | 40x |
| `ch12_m12_5` | 4.99x | 37.4k | 19.2 | 97.7 | 5.09x |
| `s2_logistic_normal` | 4.96x | 13.6k | 0.0627 | 5.17 | 82.4x |
| `s2_invgaussian` | 4.95x | 16.3k | 0.0137 | 2.41 | 176x |
| `logearn_logheight_male` | 4.86x | 715k | 2.65 | 14.4 | 5.43x |
| `dogs_hierarchical` | 4.79x | 9.37k | 0.0848 | 1.78 | 21.1x |
| `logearn_interaction` | 4.77x | 322k | 1.72 | 9.85 | 5.72x |
| `logearn_interaction_z` | 4.77x | 22k | 0.124 | 2.35 | 18.9x |
| `kidscore_momhsiq` | 4.59x | 90.5k | 0.125 | 2.16 | 17.2x |
| `election88_full` | 4.51x | 429k | 86.1 | 391 | 4.54x |
| `logearn_height` | 4.5x | 138k | 0.326 | 2.96 | 9.07x |
| `log10earn_height` | 4.4x | 143k | 0.336 | 2.94 | 8.74x |
| `earn_height` | 4.4x | 150k | 0.354 | 3 | 8.5x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 4.35x | 8.49k | 0.00919 | 2.11 | 230x |
| `Mth_model` | 4.35x | 33.9k | 0.753 | 6.25 | 8.31x |
| `kidscore_momiq` | 4.3x | 60.1k | 0.0593 | 1.76 | 29.8x |
| `s2_cumulative_cauchit` | 4.28x | 20.7k | 0.0259 | 2.41 | 93x |
| `logmesquite_logvas` | 4.26x | 92.3k | 0.0475 | 2.22 | 46.7x |
| `ch15_m15_1` | 4.25x | 30.7k | 0.018 | 1.9 | 106x |
| `s2_nl_noloop` | 4.25x | 52.6k | 0.0303 | 2.68 | 88.5x |
| `mesquite` | 4.21x | 160k | 0.0768 | 2.05 | 26.8x |
| `ch15_m15_2` | 4.16x | 32.4k | 0.0245 | 2.14 | 87.4x |
| `logmesquite_logvash` | 4.14x | 93.7k | 0.0429 | 2.13 | 49.8x |
| `logmesquite` | 4.12x | 56.4k | 0.0323 | 1.91 | 59.1x |
| `multinma_ndmm_mspline` | 4.09x | 35.4k | 0.27 | 26.5 | 98.2x |
| `s2_categorical_re` | 4.07x | 34.6k | 0.0694 | 4.28 | 61.7x |
| `sesame_one_pred_a` | 4.07x | 15.5k | 0.0143 | 1.51 | 106x |
| `s2_car_icar` | 4.06x | 1.7M | 0.672 | 5.75 | 8.55x |
| `s2_nlf` | 4.05x | 9.42k | 0.0144 | 2.65 | 184x |
| `kidscore_momhs` | 3.97x | 24.8k | 0.0282 | 1.62 | 57.3x |
| `ch15_m15_9` | 3.95x | 11.3k | 0.0281 | 1.75 | 62.3x |
| `logmesquite_logva` | 3.94x | 58.7k | 0.0223 | 1.9 | 85.1x |
| `s2_s_cc` | 3.92x | 30.5k | 0.0188 | 2.98 | 158x |
| `sw_dist_sigma` | 3.92x | 10.7k | 0.0134 | 2.51 | 187x |
| `ch15_m15_8` | 3.9x | 10.7k | 0.0268 | 1.6 | 59.7x |
| `sw_spline_s` | 3.89x | 37.6k | 0.0243 | 3.17 | 130x |
| `s2_gp_approx` | 3.87x | 34k | 0.0265 | 3.88 | 146x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 3.82x | 1.03M | 5.4 | 24.1 | 4.46x |
| `radon_county` | 3.73x | 48.8k | 1.05 | 5.68 | 5.4x |
| `kilpisjarvi` | 3.71x | 1.12M | 0.209 | 2.24 | 10.7x |
| `s2_dist_sigma_re` | 3.7x | 29.4k | 0.0268 | 3.61 | 135x |
| `sw_me` | 3.61x | 57.9k | 0.0391 | 2.9 | 74.1x |
| `s2_car_esicar` | 3.57x | 28.9k | 0.0236 | 3.17 | 135x |
| `s2_shifted_lognormal` | 3.53x | 15.1k | 0.014 | 2.65 | 189x |
| `s2_cox_cens` | 3.51x | 22.1k | 0.028 | 3.74 | 134x |
| `logmesquite_logvolume` | 3.47x | 12.4k | 0.00851 | 1.67 | 196x |
| `s2_gp_by_approx` | 3.45x | 37.2k | 0.043 | 4.7 | 109x |
| `s2_me2_nomecor` | 3.44x | 50.4k | 0.054 | 3.21 | 59.4x |
| `s2_gev` | 3.43x | 12.2k | 0.0272 | 2.52 | 92.9x |
| `sw_se` | 3.42x | 7.2k | 0.01 | 2.19 | 219x |
| `sw_lognormal` | 3.4x | 8.28k | 0.0106 | 2.39 | 226x |
| `s2_mm` | 3.36x | 26.6k | 0.0244 | 3.35 | 137x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 3.36x | 5k | 0.0429 | 3.95 | 92.1x |
| `ch16_m16_4` | 3.33x | 35.3k | 0.0605 | 1.77 | 29.2x |
| `s2_mm_weights` | 3.33x | 27.8k | 0.0255 | 3.35 | 131x |
| `s2_s_by` | 3.32x | 70.7k | 0.103 | 4.79 | 46.6x |
| `i319_gauss_re` | 3.3x | 41.3k | 0.0631 | 3.38 | 53.6x |
| `cm_exwald` | 3.3x | 68k | 2.6 | 11.6 | 4.47x |
| `s2_index_mi` | 3.29x | 18.6k | 0.0182 | 2.89 | 159x |
| `i320_gp_matern32` | 3.28x | 133k | 1.15 | 9.17 | 7.98x |
| `s2_sar` | 3.27x | 10.9k | 0.0364 | 2.83 | 77.6x |
| `GLMM1_model` | 3.25x | 32.8k | 0.324 | 2.97 | 9.18x |
| `ch15_m15_5` | 3.23x | 21.5k | 0.0153 | 1.91 | 125x |
| `walker_rw1_model_naive` | 3.23x | 453k | 2.32 | 10.5 | 4.54x |
| `sw_spline_t2` | 3.22x | 38.1k | 0.0419 | 3.64 | 87x |
| `s2_car` | 3.18x | 30.6k | 0.0274 | 3.08 | 113x |
| `sw_cumulative` | 3.18x | 9.89k | 0.0723 | 2.65 | 36.6x |
| `bym2_offset_only` | 3.17x | 202k | 6.57 | 23.6 | 3.59x |
| `s2_sar_error` | 3.17x | 11.4k | 0.0392 | 2.86 | 73.1x |
| `s2_cumulative_probit` | 3.17x | 13.7k | 0.0288 | 2.46 | 85.2x |
| <code>eight_schools_</code><br><code>noncentered</code> | 3.16x | 17.3k | 0.00872 | 1.95 | 223x |
| `s2_t2_by` | 3.14x | 36.4k | 0.0638 | 4.61 | 72.3x |
| `ch13_m13_4nc` | 3.13x | 75.5k | 0.535 | 3.63 | 6.79x |
| `aalto_grp_aov` | 3.09x | 12.5k | 0.00785 | 1.76 | 224x |
| `ch09_m9_1` | 3.09x | 11.3k | 0.0151 | 1.76 | 117x |
| `cm_exgaussian` | 3.08x | 14k | 0.176 | 3.08 | 17.5x |
| `ch09_m9_1_chains4` | 3.07x | 11.3k | 0.0158 | 1.76 | 111x |
| `Mtbh_model` | 3.07x | 34.3k | 0.491 | 5.15 | 10.5x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.07x | 163k | 14.1 | 62.4 | 4.44x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.07x | 192k | 16.7 | 70.3 | 4.22x |
| `sw_asymlaplace` | 3.05x | 23.4k | 0.033 | 2.3 | 69.8x |
| `s2_gr_by` | 3.05x | 33.2k | 0.0247 | 3.59 | 145x |
| `s2_cox` | 3.05x | 30.6k | 0.0308 | 2.87 | 93.1x |
| `sw_re_gauss` | 3.04x | 29.1k | 0.0216 | 3.25 | 150x |
| `hdbayes_pwe_npp` | 3.03x | 28.1k | 0.0878 | 3.62 | 41.2x |
| `cm_geg` | 3x | 54k | 1.12 | 5.87 | 5.22x |
| `normal_mixture` | 3x | 7.96k | 0.227 | 1.92 | 8.48x |
| `rstanarm_glmer_bernoulli` | 3x | 57.3k | 0.366 | 14.7 | 40.2x |
| `stanguide_changepoint` | 2.99x | 7.05k | 0.614 | 3.21 | 5.23x |
| `sw_hurdle_lognormal` | 2.92x | 12.5k | 0.0207 | 2.29 | 111x |
| `sw_acat` | 2.9x | 12.2k | 0.593 | 4.22 | 7.12x |
| `aalto_lin_std` | 2.88x | 11k | 0.00837 | 1.99 | 237x |
| `s2_hurdle_cumulative` | 2.88x | 11.2k | 0.0355 | 2.88 | 81.1x |
| `hierarchical_gp` | 2.88x | 352k | 5.14 | 22.2 | 4.31x |
| `s2_mi_lognormal` | 2.86x | 14.8k | 0.0183 | 3.25 | 178x |
| `ch11_m11_10` | 2.86x | 10.7k | 0.00849 | 1.92 | 226x |
| `aalto_lin` | 2.86x | 18.2k | 0.00916 | 1.78 | 195x |
| `oncobayes2_blrm_exnex_sa` | 2.85x | 25.3k | 0.0647 | 11.3 | 175x |
| `s2_cumulative_cloglog` | 2.83x | 20.3k | 0.0309 | 2.4 | 77.5x |
| `ch14_m14_10` | 2.83x | 11.2k | 1.73 | 7.58 | 4.38x |
| `sw_student` | 2.82x | 12.7k | 0.0145 | 2.55 | 177x |
| `s2_gr_student` | 2.81x | 52.2k | 0.0419 | 3.87 | 92.3x |
| `blr` | 2.75x | 32.4k | 0.0174 | 1.85 | 106x |
| `bayesdfa_dfa` | 2.74x | 171k | 0.237 | 26.2 | 111x |
| `dogs_nonhierarchical` | 2.73x | 56.4k | 0.848 | 7.74 | 9.13x |
| `sw_gamma` | 2.73x | 9.45k | 0.0133 | 2.44 | 184x |
| `s2_mmc` | 2.73x | 35.4k | 0.0554 | 5.67 | 102x |
| `ch15_m15_6` | 2.72x | 15.6k | 0.0108 | 1.66 | 154x |
| `aalto_grp_prior_mean` | 2.71x | 19.3k | 0.00976 | 1.85 | 190x |
| `multi_occupancy` | 2.7x | 98.9k | 2.18 | 10.5 | 4.81x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.69x | 27.9k | 0.147 | 3.64 | 24.7x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 2.68x | 34.3k | 0.258 | 11.8 | 45.8x |
| `sw_acat_cs` | 2.67x | 18.3k | 1.14 | 6.61 | 5.8x |
| `sw_hurdle_pois` | 2.66x | 10.4k | 0.0241 | 2.1 | 87x |
| `ch14_m14_9` | 2.65x | 12.5k | 1.93 | 7.81 | 4.05x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.64x | 44.4k | 1.65 | 6.1 | 3.69x |
| `low_dim_gauss_mix` | 2.61x | 14k | 0.542 | 3.27 | 6.03x |
| `ch15_m15_3` | 2.58x | 7.74k | 0.0906 | 1.54 | 17x |
| `pilots` | 2.58x | 551k | 0.198 | 2.54 | 12.9x |
| `logistic_regression_rhs` | 2.57x | 137k | 5.29 | 17.1 | 3.23x |
| `accel_gp` | 2.56x | 1.5M | 5.13 | 17.2 | 3.36x |
| `ldaK5` † | 2.55x | 5k | 11.6 | 31.3 | 2.69x |
| `i320_mi_nhanes` | 2.55x | 312k | 0.231 | 3.62 | 15.7x |
| `GLM_Poisson_model` | 2.54x | 29.5k | 0.0195 | 2.03 | 104x |
| `aalto_grp_prior_mean_var` | 2.53x | 59.3k | 0.0235 | 2.62 | 112x |
| `eight_schools_centered` | 2.53x | 32.4k | 0.0104 | 1.67 | 160x |
| `GLMM_Poisson_model` | 2.5x | 75.6k | 0.0552 | 2.65 | 48.1x |
| `lsat_model` | 2.49x | 40.8k | 1.57 | 6.25 | 3.99x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.49x | 887k | 2.62 | 9.35 | 3.56x |
| `ch11_m11_5` | 2.48x | 29.3k | 0.169 | 2.17 | 12.8x |
| `s2_rate` | 2.47x | 7.8k | 0.012 | 2.3 | 191x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 2.47x | 23.8k | 0.153 | 2.48 | 16.2x |
| `ch15_m15_4` | 2.47x | 8.81k | 0.0866 | 1.52 | 17.6x |
| `i319_pois_re2` | 2.47x | 173k | 0.749 | 5.27 | 7.03x |
| `ch14_m14_3` | 2.47x | 65.2k | 0.552 | 5.82 | 10.6x |
| `Mh_model` | 2.46x | 53.8k | 0.82 | 4.02 | 4.9x |
| `s2_me2` | 2.46x | 71.6k | 0.124 | 5.56 | 44.8x |
| `accel_splines` | 2.44x | 1.86M | 6.92 | 19.9 | 2.88x |
| `ldaK2` | 2.42x | 19.8k | 0.858 | 4.4 | 5.13x |
| `sw_skewnormal` | 2.42x | 15.5k | 0.0229 | 2.67 | 117x |
| `losscurve_sislob` | 2.4x | 21.3k | 0.0297 | 2.97 | 100x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 2.38x | 1.45M | 3.6 | 10.9 | 3.04x |
| `sw_re_bern` | 2.37x | 27.4k | 0.0258 | 3.33 | 129x |
| `ch13_m13_4` | 2.37x | 34.4k | 0.212 | 2.58 | 12.2x |
| `diamonds` | 2.36x | 1.51M | 20 | 49.2 | 2.47x |
| `examplemodels_ms` | 2.36x | 27.4k | 29.7 | 73.9 | 2.49x |
| `ch13_m13_4b` | 2.36x | 34.4k | 0.211 | 2.46 | 11.7x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.35x | 244k | 0.678 | 4.06 | 6x |
| `cm_bisa` | 2.33x | 27.9k | 0.543 | 3.91 | 7.21x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.33x | 33.5k | 0.921 | 13.3 | 14.4x |
| `hier_2pl` | 2.33x | 59.4k | 10.5 | 29.9 | 2.84x |
| `ch13_m13_6` | 2.32x | 36.1k | 0.222 | 2.56 | 11.5x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.3x | 27.3k | 0.0496 | 2.23 | 45.1x |
| `cm_lognormal` | 2.29x | 68k | 2.24 | 7.94 | 3.54x |
| `s2_mv_shared_re` | 2.28x | 36.8k | 0.0579 | 5.78 | 100x |
| `sw_vonmises` | 2.27x | 730k | 0.479 | 3.44 | 7.18x |
| `iohmm_reg` | 2.26x | 462k | 68.4 | 158 | 2.31x |
| `cm_rdm` | 2.25x | 67.7k | 6.97 | 18.7 | 2.69x |
| `sw_zi_poisson` | 2.24x | 11.5k | 0.0207 | 2.09 | 101x |
| `ch11_m11_4` | 2.22x | 16.5k | 0.0886 | 1.87 | 21.1x |
| `ch13_m13_5` | 2.21x | 18.9k | 0.102 | 2.12 | 20.8x |
| `irt_2pl` | 2.19x | 61.4k | 0.942 | 4.83 | 5.12x |
| `ch09_mp` | 2.19x | 38.9k | 0.0076 | 1.02 | 135x |
| `ch14_m14_7` | 2.18x | 143k | 2.1 | 11.9 | 5.65x |
| `ch12_m12_6` | 2.18x | 111k | 134 | 298 | 2.22x |
| `sw_re_slope` | 2.18x | 53.4k | 0.0634 | 5.5 | 86.6x |
| `bones_model` | 2.18x | 14.7k | 0.356 | 2.9 | 8.15x |
| `ch13_m13_7` | 2.17x | 19.9k | 0.00659 | 1.03 | 157x |
| `ch09_m9_5` | 2.17x | 398k | 0.0601 | 1.36 | 22.6x |
| `cm_lnr` | 2.17x | 41.9k | 3.9 | 11.6 | 2.99x |
| `ch09_m9_4` | 2.14x | 1.55M | 0.217 | 1.7 | 7.81x |
| `ch09_m9_2` | 2.13x | 46.7k | 0.00945 | 1.22 | 130x |
| `2pl_latent_reg_irt` | 2.13x | 51.2k | 3.55 | 11.5 | 3.24x |
| `extra_hurdle_poisson` | 2.12x | 8.4k | 0.00839 | 1.28 | 153x |
| `walker_rw1_model` | 2.12x | 16.9k | 0.664 | 5.66 | 8.52x |
| `aalto_lin_std_t` | 2.12x | 13k | 0.0102 | 2.2 | 216x |
| `normal_mixture_k` | 2.12x | 243k | 42.9 | 92.5 | 2.16x |
| `ch09_m9_3` | 2.1x | 10.8k | 0.0069 | 1.22 | 177x |
| `dugongs_model` | 2.1x | 33.4k | 0.0228 | 1.73 | 75.7x |
| `cm_loggamma` | 2.1x | 226k | 5.74 | 14.8 | 2.58x |
| `sw_re_pois` | 2.08x | 30k | 0.0307 | 3.19 | 104x |
| `prophet` | 2.08x | 1.66M | 56 | 120 | 2.14x |
| `sw_exgaussian` | 2.07x | 25.1k | 0.0288 | 2.62 | 91.1x |
| `cm_logweibull` | 2.07x | 90.4k | 1.52 | 5.81 | 3.82x |
| `ch11_m11_8` | 2.06x | 50.9k | 0.0191 | 1.63 | 85.4x |
| `seeds_centered_model` | 2.05x | 41.5k | 0.0378 | 2.56 | 67.8x |
| `ch13_m13_7nc` | 2.04x | 7.88k | 0.00635 | 1.07 | 168x |
| `sw_cens` | 2.02x | 10.8k | 0.0212 | 2.97 | 140x |
| `cm_logstudent` | 2.01x | 2.02M | 23.9 | 50.8 | 2.13x |
| `ch11_m11_6` | 2.01x | 16.7k | 0.0143 | 1.71 | 119x |
| `cm_lnr_bench` | 1.99x | 40.1k | 7.93 | 19.1 | 2.41x |
| `cm_weibull` | 1.96x | 2.03M | 30.6 | 62.7 | 2.05x |
| `multinma_smoking_re` | 1.94x | 120k | 0.213 | 15.7 | 73.6x |
| `bmgarch_bekk_arma` † | 1.92x | 5k | 1.15 | 15.6 | 13.6x |
| `soil_incubation` | 1.91x | 203k | 4.62 | 11 | 2.38x |
| `s2_gp_by_gr` | 1.91x | 59.6k | 0.309 | 8.08 | 26.2x |
| `s2_cens_interval` | 1.91x | 8.94k | 0.0214 | 2.48 | 116x |
| `sw_hurdle_gamma` | 1.91x | 13.3k | 0.0324 | 2.27 | 70.1x |
| `wells_dist` | 1.91x | 26.5k | 0.55 | 2.64 | 4.81x |
| `i319_pois_re` | 1.88x | 192k | 0.648 | 4.35 | 6.71x |
| `s2_zi_asymlaplace` | 1.87x | 28.3k | 0.0705 | 2.41 | 34.2x |
| `cm_gamma` | 1.87x | 2.01M | 34.3 | 67 | 1.95x |
| `sw_mi` | 1.86x | 15.1k | 0.0164 | 2.55 | 155x |
| `s2_mixture_theta` | 1.86x | 80.4k | 0.363 | 3.83 | 10.5x |
| `cm_choco` | 1.85x | 15.1k | 0.594 | 4.23 | 7.12x |
| `sw_ma` | 1.85x | 11.1k | 0.0262 | 2.94 | 112x |
| `cm_lba1` | 1.83x | 145k | 6.96 | 15.7 | 2.25x |
| `cm_invweibull` | 1.82x | 87.1k | 1.66 | 5.67 | 3.42x |
| `ch11_m11_7` | 1.8x | 7.03k | 0.00755 | 1.53 | 202x |
| `ch13_m13_3` | 1.79x | 27.8k | 0.0299 | 1.73 | 58x |
| `ch13_m13_2` | 1.79x | 22.9k | 0.0233 | 1.84 | 79x |
| `sw_zi_binomial` | 1.79x | 10.2k | 0.029 | 2.12 | 73.3x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 1.78x | 99.2k | 1.23 | 4.48 | 3.66x |
| `ch13_m13_1` | 1.76x | 18.5k | 0.0189 | 1.66 | 88x |
| `s2_zoi_beta` | 1.76x | 12.1k | 0.0504 | 2.42 | 48x |
| `cm_invgamma` | 1.76x | 79k | 1.49 | 5.31 | 3.57x |
| `gp_pois_regr` | 1.75x | 396k | 0.613 | 5.37 | 8.76x |
| `s2_zi_beta` | 1.74x | 10.2k | 0.0437 | 2.37 | 54.3x |
| `cm_betagate` | 1.74x | 11.8k | 0.363 | 3.22 | 8.88x |
| `seeds_model` | 1.73x | 38.4k | 0.0349 | 2.38 | 68x |
| `sw_beta` | 1.73x | 8.99k | 0.0257 | 2.58 | 101x |
| `lotka_volterra` | 1.73x | 75.1k | 2.53 | 7.23 | 2.86x |
| `seeds_stanified_model` | 1.72x | 42.2k | 0.0368 | 2.29 | 62.1x |
| `Mb_model` | 1.72x | 11k | 0.34 | 2.51 | 7.38x |
| `ch14_m14_11` | 1.71x | 12.7k | 4.78 | 10.7 | 2.24x |
| `s2_com_poisson` | 1.71x | 42.5k | 0.735 | 3.55 | 4.83x |
| `s2_threading` | 1.71x | 11.8k | 0.0113 | 2.09 | 185x |
| `s2_mv_subset` | 1.7x | 12.1k | 0.0138 | 2.16 | 156x |
| `rstanarm_glm_gaussian` | 1.69x | 14.9k | 0.0773 | 22.5 | 291x |
| `sw_arma` | 1.69x | 42.2k | 0.104 | 3.16 | 30.4x |
| `sw_ar` | 1.67x | 10.4k | 0.0263 | 2.94 | 112x |
| `gp_regr` | 1.66x | 8.82k | 0.0246 | 4.1 | 166x |
| `s2_dirichlet` | 1.65x | 12.6k | 0.103 | 3.16 | 30.7x |
| `covid19imperial_v3` | 1.64x | 473k | 99.9 | 169 | 1.69x |
| `covid19imperial_v2` | 1.64x | 473k | 100 | 169 | 1.69x |
| `sw_gaussian` | 1.63x | 10.9k | 0.0105 | 1.99 | 190x |
| `ch11_m11_11` | 1.62x | 143k | 0.0614 | 2.3 | 37.4x |
| `sw_mv_norescor` | 1.62x | 11.6k | 0.0143 | 2.16 | 151x |
| `hmm_example` | 1.62x | 25.1k | 0.423 | 3.38 | 8x |
| `sw_cratio_cs` | 1.61x | 13.7k | 0.834 | 4.67 | 5.61x |
| `cm_lba2` | 1.61x | 140k | 11.9 | 22.3 | 1.88x |
| `i320_sratio_cs` | 1.61x | 20.4k | 1.24 | 5.58 | 4.5x |
| `i320_gp_expquad` | 1.6x | 52.4k | 0.476 | 6.37 | 13.4x |
| `sw_mixture` | 1.59x | 303k | 1.23 | 5.37 | 4.37x |
| `sir` | 1.56x | 127k | 19.5 | 33.3 | 1.7x |
| `s2_frechet` | 1.55x | 33.2k | 0.0687 | 2.7 | 39.4x |
| `sw_gp` | 1.54x | 47.3k | 0.726 | 6.7 | 9.23x |
| `s2_unstr` | 1.53x | 46.4k | 0.195 | 6.37 | 32.7x |
| `i320_sratio_plain` | 1.52x | 15.4k | 0.717 | 3.49 | 4.87x |
| `sw_cratio` | 1.51x | 10.4k | 0.477 | 2.99 | 6.27x |
| `sw_sratio` | 1.51x | 10.4k | 0.486 | 3 | 6.17x |
| `s2_mo_simo_prior` | 1.51x | 21.3k | 0.0361 | 2.68 | 74.2x |
| `sw_re_negbin` | 1.51x | 30.3k | 0.0619 | 3.46 | 56x |
| `sw_mono` | 1.5x | 20.4k | 0.0345 | 2.68 | 77.8x |
| `rbioacc_odetk` | 1.5x | 20.4k | 3.22 | 9.91 | 3.08x |
| `sw_weibull` | 1.49x | 10.3k | 0.0264 | 2.59 | 98x |
| `sw_zi_negbin` | 1.49x | 20.5k | 0.0663 | 2.24 | 33.8x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 1.47x | 51k | 0.0492 | 2.67 | 54.3x |
| `ch14_m14_2` | 1.45x | 135k | 2.1 | 8.64 | 4.12x |
| `kronecker_gp` | 1.45x | 2M | 302 | 444 | 1.47x |
| `ch14_m14_6` | 1.44x | 21.6k | 1.54 | 7.41 | 4.81x |
| `ch11_m11_9` | 1.44x | 5.08k | 0.00699 | 1.28 | 184x |
| `surgical_model` | 1.43x | 22.2k | 0.0165 | 2.1 | 127x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 1.43x | 5k | 0.0849 | 3.5 | 41.2x |
| `examplemodels_arch1` | 1.43x | 13.8k | 0.0525 | 1.26 | 24x |
| `examplemodels_mr_ss` | 1.43x | 9.59k | 3.81 | 7.36 | 1.93x |
| `ch14_m14_6x` | 1.42x | 21.6k | 1.58 | 7.41 | 4.7x |
| `stanguide_cjs_history` | 1.41x | 60.8k | 0.0253 | 1.77 | 69.8x |
| `examplemodels_ssm` | 1.4x | 186k | 0.112 | 2.2 | 19.6x |
| `rstanarm_glmer_nb_count` | 1.39x | 221k | 1.56 | 16.8 | 10.7x |
| `ch15_m15_7` | 1.39x | 28k | 0.248 | 6.06 | 24.4x |
| `hmm_gaussian` | 1.38x | 63.9k | 12.6 | 20.6 | 1.64x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.38x | 87.8k | 3.01 | 16.6 | 5.51x |
| `ch11_m_pois` | 1.38x | 6.85k | 0.00724 | 1.21 | 167x |
| `ch14_m14_1` | 1.38x | 37.6k | 0.182 | 5.76 | 31.6x |
| `beeguts_guts_sd` | 1.37x | 18.9k | 12.9 | 21.4 | 1.67x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 1.37x | 47.5k | 8.93 | 14.9 | 1.67x |
| `GLM_Binomial_model` | 1.36x | 13.3k | 0.0201 | 2.02 | 101x |
| `examplemodels_kidney` | 1.35x | 183k | 1.24 | 3.63 | 2.92x |
| `sw_mv_rescor` | 1.34x | 13.3k | 0.0748 | 4.89 | 65.4x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.34x | 42.6k | 0.655 | 8.96 | 13.7x |
| `Rate_4_model` | 1.33x | 8.3k | 0.00727 | 1.23 | 169x |
| `i319_negbin_re` | 1.33x | 66.7k | 0.615 | 4.18 | 6.81x |
| `ch12_m12_1` | 1.33x | 11.8k | 0.0187 | 1.89 | 101x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.31x | 5k | 1.42 | 5.71 | 4.04x |
| `hmm_drive_1` | 1.31x | 39.6k | 4.6 | 9.25 | 2.01x |
| `Rate_1_model` | 1.31x | 4.69k | 0.00646 | 1.12 | 173x |
| `aalto_binomb` | 1.3x | 5.61k | 0.00661 | 1.13 | 171x |
| `sw_cumulative_cs` | 1.3x | 22.3k | 1.03 | 4.69 | 4.56x |
| `sw_binomial` | 1.29x | 7.52k | 0.0209 | 2.26 | 108x |
| `s2_beta_binomial` | 1.29x | 10.4k | 0.0493 | 2.43 | 49.3x |
| `aalto_binom` | 1.28x | 5.11k | 0.0067 | 1.1 | 164x |
| `one_comp_mm_elim_abs` | 1.28x | 18.9k | 6.36 | 10.2 | 1.61x |
| `nn_rbm1bJ10` | 1.28x | 2.03M | 299 | 387 | 1.29x |
| `s2_discrete_weibull` | 1.27x | 31.8k | 0.103 | 2.28 | 22.2x |
| `aalto_bern` | 1.26x | 5.11k | 0.00665 | 1.26 | 190x |
| `rstanarm_polr` | 1.25x | 15.2k | 0.105 | 4.69 | 44.5x |
| `Rate_5_model` | 1.24x | 5.33k | 0.00672 | 1.22 | 181x |
| `Rate_3_model` | 1.24x | 5.2k | 0.00694 | 1.14 | 164x |
| `ch12_m12_2` | 1.24x | 64.2k | 0.064 | 2.69 | 42x |
| `hbayesdm_prl_rp` | 1.22x | 49.6k | 7.96 | 13.1 | 1.65x |
| `ch14_m14_8nc` | 1.22x | 263k | 0.765 | 5.2 | 6.79x |
| `s2_weights_trunc` | 1.22x | 25.1k | 0.144 | 2.46 | 17.1x |
| `aalto_binom2` | 1.22x | 7.7k | 0.00734 | 1.23 | 167x |
| `s2_custom_vint` | 1.21x | 10.5k | 0.0564 | 2.27 | 40.3x |
| `sw_trunc` | 1.21x | 27.2k | 0.149 | 2.43 | 16.3x |
| `Rate_2_model` | 1.2x | 7.31k | 0.00767 | 1.26 | 165x |
| `sw_bernoulli` | 1.19x | 8.63k | 0.0114 | 1.96 | 172x |
| `s2_hurdle_negbin` | 1.17x | 15.2k | 0.0962 | 2.26 | 23.5x |
| `hmm_drive_0` | 1.17x | 24.5k | 2.86 | 6.68 | 2.33x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.16x | 21.6k | 3.83 | 6.81 | 1.78x |
| `hbayesdm_igt_pvl_delta` | 1.16x | 112k | 4.79 | 9.34 | 1.95x |
| `sw_poisson` | 1.15x | 9.85k | 0.0126 | 1.8 | 143x |
| `Survey_model` | 1.14x | 11.1k | 0.611 | 2.37 | 3.88x |
| `arma11` | 1.1x | 11.2k | 0.0651 | 1.71 | 26.3x |
| `hbayesdm_gng_m4` | 1.09x | 67.7k | 22.4 | 30.7 | 1.37x |
| `ch14_m14_8` | 1.08x | 204k | 0.608 | 3.77 | 6.2x |
| `sw_categorical` | 1.08x | 11k | 0.0212 | 2.98 | 141x |
| `i320_pois_trunc_ub` | 1.08x | 21.9k | 0.508 | 2.7 | 5.31x |
| `s2_mi_trunc_lb` | 1.07x | 37.9k | 0.187 | 3.3 | 17.7x |
| `i320_pois_trunc_both` | 1.07x | 21.9k | 0.626 | 2.89 | 4.62x |
| `sw_negbinomial` | 1.07x | 1.49M | 1.96 | 4.16 | 2.13x |
| `examplemodels_sur` | 1.06x | 30.2k | 0.594 | 4.61 | 7.76x |
| `wells_dist100_model` | 1.04x | 11.5k | 0.195 | 2.08 | 10.7x |
| `i319_pois_fixed` | 1.04x | 24k | 0.0694 | 1.86 | 26.9x |
| `cm_ddm` † | 1.04x | 5k | 760 | 796 | 1.05x |
| `wells_dist100ars_model` | 1.03x | 19.1k | 0.346 | 2.26 | 6.54x |
| `mlumr_survival_relaxed` | 1.03x | 96.9k | 12 | 17.6 | 1.47x |
| `nes_logit_model` | 1.03x | 17.8k | 0.12 | 1.94 | 16.2x |
| `wells_dae_c_model` | 1.02x | 16.5k | 0.307 | 2.36 | 7.68x |
| `wells_interaction_model` | 1.02x | 32.1k | 0.628 | 2.57 | 4.09x |
| `wells_daae_c_model` | 1.02x | 17.6k | 0.357 | 2.42 | 6.78x |
| `s2_ar_cov` | 1.02x | 11.2k | 0.077 | 5.77 | 75x |
| `wells_dae_inter_model` | 1.02x | 12.8k | 0.266 | 2.29 | 8.61x |
| `wells_dae_model` | 1.02x | 24.2k | 0.476 | 2.4 | 5.04x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.02x | 11.2k | 0.224 | 2.22 | 9.89x |
| `garch11` | 1.02x | 23.3k | 0.192 | 1.81 | 9.39x |
| `i319_negbin_fixed` | 1.01x | 19.4k | 0.177 | 2.24 | 12.7x |
| `aalto_poisson_simple` | 1.01x | 5.02k | 0.0124 | 1.35 | 108x |
| `s2_fcor` | 1.01x | 9.87k | 0.132 | 3.68 | 27.9x |
| `s2_cosy` | 1.01x | 14.7k | 0.0929 | 5.15 | 55.5x |
| `s2_wiener` | 1x | 14.7k | 0.344 | 2.68 | 7.8x |
| `cm_betadiscrete` | 1x | 9.91k | 21.8 | 24.6 | 1.13x |
| `hdbayes_lm_npp` | 0.942x | 88.7k | 0.217 | 6.16 | 28.3x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 0.903x | 63.3k | 6.74 | 13 | 1.93x |
| `bayesdfa_dfa_gp` † | 0.895x | 5k | 0.0888 | 25.7 | 290x |
| `stanguide_copula` | 0.808x | 13.5k | 0.401 | 4 | 9.98x |
| `cm_invgaussian` † | 0.774x | 5k | 0.715 | 3.81 | 5.33x |
| `bmgarch_ccc` † | 0.746x | 5k | 1.04 | 13.3 | 12.9x |
| `aalto_gpareto` | 0.645x | 9.37k | 0.0129 | 1.6 | 124x |
| `examplemodels_stagnant2` | 0.427x | 56.7k | 0.113 | 1.96 | 17.4x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `9bd8984cbd8ae7f0` (2026-12-03).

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
With loop vectorization on, the median model's gradient is 2.24x faster in Stanli than in CmdStan, against 2.33x for default CmdStan. The speedup changes by more than 10% on 123 of 360 models: it shrinks on 102 and grows on 21. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 14.4x | 3.6x |
| `sw_nonlinear` | 5.95x | 2.59x |
| `dogs` | 9.21x | 4.25x |
| `blr` | 2.75x | 1.36x |
| `ch14_m14_5` | 6.67x | 3.42x |
| `s2_nl_noloop` | 4.25x | 2.19x |
| `election88_full` | 4.51x | 2.35x |
| `logistic_regression_rhs` | 2.57x | 1.35x |
| `multinma_ndmm_mspline` | 4.09x | 7.55x |
| `sw_dist_sigma` | 3.92x | 2.16x |
<!--/gen-->

## Fast mode

<!--gen:fast_lead-->
The fast mode run is from 2026-11-13 (Stanli source `b4247512`), with models
compiled and run in fast mode (`corpus_bench.py --fast-math`). The default
mode run is from 2026-12-03 (Stanli source `1ac9b401`). The two runs used
different binaries, so the comparison below is between runs.
<!--/gen-->

| Fast mode | Result |
| --- | ---: |
| Models with paired gradient timings | <!--gen:fast_population-->345<!--/gen--> |
| Median speedup over default mode | <!--gen:fast_median-->0.97x<!--/gen--> |
| Geometric-mean speedup over default mode | <!--gen:fast_geomean-->1.54x<!--/gen--> |
| Models at least 2x faster than default mode | <!--gen:fast_ge_two-->69<!--/gen--> |
| Models at least 10x faster | <!--gen:fast_ge_ten-->29<!--/gen--> |
| Models at least 100x faster | <!--gen:fast_ge_hundred-->4<!--/gen--> |
| Models faster than CmdStan in fast mode | <!--gen:fast_beats_fast-->337<!--/gen--> |
| Models faster than CmdStan in default mode | <!--gen:fast_beats_default-->343<!--/gen--> |

The large gains come from models whose likelihood repeats over the data. Fast
mode evaluates such a term once per distinct row or group.
In fast mode, <!--gen:fast_slowest-->the slowest model, `s2_multinomial`, is 5.32x slower.<!--/gen-->

The largest gains, gradient time in microseconds:

<!--gen:fast_top_table-->
| model | default | fast | fast vs default |
| --- | ---: | ---: | ---: |
| `radon_pooled` | 23.7 | 0.0754 | 314x faster |
| `nes` | 12.6 | 0.0727 | 173x faster |
| `logearn_interaction_z` | 5.32 | 0.0509 | 104x faster |
| `logearn_interaction` | 5.32 | 0.0511 | 104x faster |
| `logearn_logheight_male` | 3.69 | 0.0446 | 83x faster |
| `logearn_height_male` | 3.68 | 0.0448 | 82x faster |
| `nes_logit_model` | 6.36 | 0.101 | 63x faster |
| `earn_height` | 2.31 | 0.0382 | 60x faster |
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
CmdStan stanc and build times for 11 of 402 models were reused from the build cache and not remeasured.

Stanli timings in the loop-vectorization comparison are from the default run (363 of 402 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace`, `sw_bernoulli`, `sw_beta`, `sw_binomial`, `sw_categorical`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian`, `sw_gp`, `sw_hurdle_gamma`, `sw_hurdle_lognormal`, `sw_hurdle_pois`, `sw_lognormal`, `sw_ma`, `sw_me`, `sw_mi`, `sw_mixture`, `sw_mono`, `sw_mv_norescor`, `sw_mv_rescor`, `sw_negbinomial`, `sw_nonlinear`, `sw_poisson`, `sw_re_bern`, `sw_re_gauss`, `sw_re_negbin`, `sw_re_pois`, `sw_re_slope`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `i320_gp_expquad`, `i320_gp_matern32`, `i320_mi_nhanes`, `i320_pois_trunc_both`, `i320_pois_trunc_ub`, `i320_sratio_cs`, `i320_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->402<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`1ac9b401a306c55f89fe487a309d24abb0a69522`<!--/gen-->; tracked differences and executable hashes in manifests |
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
