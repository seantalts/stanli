# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->3.60x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->4.43x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->39x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->32x<!--/gen-->), mostly because CmdStan builds C++ code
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
| `ch12_m12_4` | 4.07e+03x | 18.6k | 0.0278 | 43.6 | 1.57e+03x |
| `aalto_poisson_hurdle` | 418x | 6.92k | 0.0149 | 2.31 | 155x |
| `ch12_m12_3` | 156x | 10.8k | 0.0119 | 1.59 | 133x |
| `ch12_m12_3_alt` | 148x | 11k | 0.0118 | 1.58 | 134x |
| `M0_model` | 102x | 7.46k | 0.0129 | 1.7 | 132x |
| `examplemodels_dlm_nile` | 77.4x | 10.1k | 0.031 | 9.94 | 320x |
| `nes_logit_model` | 60.1x | 17.8k | 0.0094 | 2.06 | 219x |
| `Mt_model` | 44x | 11k | 0.0171 | 2.68 | 156x |
| `radon_pooled` | 33.2x | 9.33k | 0.113 | 4.7 | 41.5x |
| `arK` | 30.8x | 59.1k | 0.0355 | 2.53 | 71.3x |
| `aalto_poisson_simple` | 29.2x | 5.02k | 0.00861 | 1.56 | 181x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.8x | 19k | 3.28 | 94.2 | 28.7x |
| `s2_com_poisson` | 23.5x | 42.5k | 0.0678 | 3.65 | 53.8x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.8x | 77.7k | 2.18 | 48.8 | 22.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.3x | 100k | 2.8 | 62.2 | 22.2x |
| `ch12_m12_7` | 18.8x | 48.6k | 6.8 | 131 | 19.2x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.54 | 30.1 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.4x | 50.6k | 1.26 | 24.6 | 19.5x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.4x | 28.5k | 13.2 | 253 | 19.1x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.2x | 81.2k | 2.05 | 39 | 19x |
| `ch12_m12_5` | 18x | 37.4k | 5.65 | 103 | 18.2x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18x | 52.9k | 1.33 | 25.5 | 19.2x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 17.6x | 102k | 2.61 | 47.9 | 18.4x |
| `s2_zi_asymlaplace` | 16.4x | 28.3k | 0.0198 | 2.54 | 129x |
| `ctsem_ctsm` | 16.1x | 1.08M | 137 | 2.28e+03 | 16.7x |
| `ctsem_ctsm_400` | 15.8x | 1.89M | 2.37e+03 | 3.76e+04 | 15.9x |
| `logearn_interaction` | 15.5x | 322k | 0.577 | 10.4 | 18x |
| `logearn_interaction_z` | 15.2x | 22k | 0.0476 | 2.51 | 52.6x |
| `gpcm_latent_reg_irt` | 15.1x | 69k | 6.7 | 104 | 15.5x |
| `sw_asymlaplace` | 14.7x | 23.4k | 0.0184 | 2.45 | 133x |
| `s2_custom_vreal` | 14.2x | 10.2k | 0.0127 | 2.34 | 184x |
| `ch12_m12_6` | 14.1x | 111k | 22.4 | 312 | 13.9x |
| `ch16_m16_1` | 14.1x | 301k | 0.598 | 10.2 | 17.1x |
| `grsm_latent_reg_irt` | 14x | 63.1k | 3.59 | 54.6 | 15.2x |
| `logearn_height_male` | 13.4x | 189k | 0.279 | 5.31 | 19x |
| `ch14_m14_5` | 13.2x | 12k | 0.0187 | 1.88 | 100x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.1x | 68.5k | 1.56 | 22.2 | 14.2x |
| `logearn_logheight_male` | 12.9x | 715k | 1.04 | 15 | 14.5x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.8x | 47.3k | 1.07 | 15.3 | 14.3x |
| `cm_betadiscrete` | 12.7x | 9.91k | 1.83 | 26.4 | 14.4x |
| `rbioacc_odetk` | 12.3x | 20.4k | 0.439 | 10.5 | 24x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.02 | 14.9 | 14.7x |
| `ch14_m14_6x` | 12.3x | 21.6k | 0.206 | 8.48 | 41.1x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.2x | 59.7k | 2.3 | 30 | 13.1x |
| `ch14_m14_6` | 12.1x | 21.6k | 0.207 | 8.46 | 40.8x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 11.9x | 125k | 4.88 | 60.7 | 12.4x |
| `sw_hurdle_lognormal` | 11.2x | 12.5k | 0.0165 | 2.42 | 147x |
| `ch09_m5_8s` | 10.8x | 1.37M | 0.28 | 4.7 | 16.8x |
| `kidscore_interaction_z` | 10.8x | 24k | 0.0302 | 2.08 | 69.1x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.238 | 4.2 | 17.7x |
| `walker_rw1_model` | 10.4x | 16.9k | 0.155 | 6 | 38.6x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0228 | 1.94 | 85.1x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0249 | 1.95 | 78.1x |
| `kidscore_mom_work` | 10.3x | 40.5k | 0.0456 | 2.08 | 45.6x |
| `nes` | 10.3x | 90.8k | 0.655 | 8.55 | 13.1x |
| `kidscore_interaction` | 10.2x | 178k | 0.173 | 3.43 | 19.8x |
| `s2_logistic_normal` | 10x | 13.6k | 0.042 | 5.57 | 132x |
| `ch14_m14_4` | 9.88x | 9.05k | 0.0148 | 1.76 | 119x |
| `ch14_m14_4x` | 9.72x | 9.05k | 0.0147 | 1.76 | 120x |
| `log10earn_height` | 9.52x | 143k | 0.169 | 3.13 | 18.4x |
| `logearn_height` | 9.52x | 138k | 0.166 | 3.12 | 18.8x |
| `sw_se` | 9.39x | 7.2k | 0.0116 | 2.33 | 201x |
| `multi_occupancy` | 9.21x | 98.9k | 0.694 | 11.1 | 16x |
| `earn_height` | 9.2x | 150k | 0.182 | 3.31 | 18.2x |
| `normal_mixture_k` | 9.19x | 243k | 10.3 | 97.4 | 9.48x |
| `rats_model` | 8.83x | 54.5k | 0.0437 | 2.14 | 48.9x |
| `kidscore_momhsiq` | 8.83x | 90.5k | 0.0753 | 2.32 | 30.8x |
| `rstanarm_glm_gaussian` | 8.74x | 14.9k | 0.0593 | 23.6 | 398x |
| `dogs` | 8.73x | 20.7k | 0.178 | 4.02 | 22.6x |
| `cm_ddm` | 8.7x | 44.5k | 314 | 2.73e+03 | 8.67x |
| `sw_binomial` | 8.35x | 7.52k | 0.0129 | 2.42 | 188x |
| `logmesquite_logvash` | 8.15x | 93.7k | 0.0293 | 2.3 | 78.2x |
| `sw_weights` | 8.01x | 9.98k | 0.0142 | 2.33 | 164x |
| `sw_mono` | 7.97x | 20.4k | 0.0194 | 2.85 | 147x |
| `examplemodels_arch1` | 7.93x | 13.8k | 0.0172 | 1.33 | 77.4x |
| `logmesquite` | 7.93x | 56.4k | 0.0246 | 2.02 | 82.3x |
| `sw_nonlinear` | 7.92x | 10.9k | 0.0141 | 2.74 | 194x |
| `s2_mo_simo_prior` | 7.9x | 21.3k | 0.0199 | 2.88 | 145x |
| `logmesquite_logvas` | 7.85x | 92.3k | 0.0336 | 2.35 | 70x |
| `sw_mv_rescor` | 7.78x | 13.3k | 0.0284 | 5.25 | 185x |
| `mesquite` | 7.75x | 160k | 0.0493 | 2.17 | 44x |
| `s2_car_icar` | 7.62x | 1.7M | 0.392 | 6.14 | 15.7x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.49x | 8.49k | 0.0119 | 2.54 | 215x |
| `sesame_one_pred_a` | 7.47x | 15.5k | 0.0138 | 1.62 | 117x |
| `hdbayes_pwe_npp` | 7.4x | 28.1k | 0.0497 | 3.78 | 76.1x |
| `s2_car_esicar` | 7.34x | 28.9k | 0.0205 | 3.4 | 166x |
| `sw_spline_s` | 7.22x | 37.6k | 0.0214 | 3.36 | 157x |
| `logmesquite_logva` | 7.12x | 58.7k | 0.0196 | 2.02 | 103x |
| `s2_gp_approx` | 7.08x | 34k | 0.0227 | 4.15 | 183x |
| `ch13_m13_7nc` | 7x | 7.88k | 0.00781 | 1.21 | 155x |
| `examplemodels_ms` | 6.97x | 27.4k | 10.8 | 77.5 | 7.2x |
| `ch15_m15_9` | 6.8x | 11.3k | 0.0257 | 2.01 | 78.3x |
| `mlumr_survival_relaxed` | 6.74x | 96.9k | 1.98 | 18.6 | 9.41x |
| `ch15_m15_8` | 6.73x | 10.7k | 0.0258 | 1.84 | 71.4x |
| `kidscore_momiq` | 6.71x | 60.1k | 0.0441 | 1.87 | 42.5x |
| `sw_hurdle_gamma` | 6.7x | 13.3k | 0.02 | 2.42 | 121x |
| `sw_lognormal` | 6.63x | 8.28k | 0.0127 | 2.55 | 200x |
| `sw_spline_t2` | 6.63x | 38.1k | 0.0315 | 3.88 | 123x |
| `s2_s_by` | 6.62x | 70.7k | 0.069 | 5.09 | 73.7x |
| `s2_nl_noloop` | 6.6x | 52.6k | 0.026 | 2.87 | 110x |
| `s2_wiener` | 6.57x | 14.7k | 0.0667 | 2.84 | 42.6x |
| `i319_pois_re` | 6.35x | 192k | 0.214 | 4.93 | 23.1x |
| `s2_mm_weights` | 6.31x | 27.8k | 0.0206 | 3.57 | 174x |
| `s2_mm` | 6.3x | 26.6k | 0.0206 | 3.57 | 173x |
| `s2_s_cc` | 6.29x | 30.5k | 0.0185 | 3.19 | 173x |
| `kidscore_momhs` | 6.24x | 24.8k | 0.0235 | 1.73 | 73.6x |
| `multinma_ndmm_mspline` | 6.23x | 35.4k | 0.205 | 27.7 | 135x |
| `sw_zi_binomial` | 6.2x | 10.2k | 0.0188 | 2.24 | 119x |
| `sw_re_pois` | 6.17x | 30k | 0.0191 | 3.4 | 178x |
| `i319_pois_fixed` | 6.06x | 24k | 0.0204 | 2.16 | 106x |
| `s2_t2_by` | 6.05x | 36.4k | 0.0474 | 4.89 | 103x |
| `sw_me` | 6.03x | 57.9k | 0.0316 | 3.07 | 97x |
| `sw_acat` | 5.98x | 12.2k | 0.305 | 4.48 | 14.7x |
| `ch09_mp` | 5.97x | 38.9k | 0.00842 | 1.16 | 138x |
| `s2_car` | 5.97x | 30.6k | 0.0231 | 3.27 | 142x |
| `beeguts_guts_sd` | 5.96x | 18.9k | 3.16 | 23.2 | 7.37x |
| `walker_rw1_model_naive` | 5.96x | 453k | 1.28 | 11 | 8.54x |
| `i319_pois_re2` | 5.91x | 173k | 0.342 | 5.98 | 17.5x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.88x | 23.8k | 0.0741 | 2.61 | 35.2x |
| `s2_cumulative_cauchit` | 5.82x | 20.7k | 0.0248 | 2.56 | 103x |
| `seeds_centered_model` | 5.78x | 41.5k | 0.025 | 2.75 | 110x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.73x | 17.3k | 0.0099 | 2.27 | 229x |
| `election88_full` | 5.65x | 429k | 73.3 | 415 | 5.66x |
| `oncobayes2_blrm_exnex_sa` | 5.64x | 25.3k | 0.0566 | 12.5 | 221x |
| `s2_me2_nomecor` | 5.63x | 50.4k | 0.0422 | 3.41 | 80.9x |
| `s2_invgaussian` | 5.61x | 16.3k | 0.0167 | 2.55 | 153x |
| `sw_re_gauss` | 5.55x | 29.1k | 0.0195 | 3.46 | 178x |
| `s2_dist_sigma_re` | 5.47x | 29.4k | 0.0256 | 3.83 | 150x |
| `bmgarch_bekk_arma` | 5.42x | 414k | 34.4 | 201 | 5.85x |
| `aalto_lin` | 5.42x | 18.2k | 0.0102 | 2.04 | 200x |
| `aalto_lin_std` | 5.41x | 11k | 0.0107 | 2.28 | 214x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.39x | 1.03M | 4.01 | 25.4 | 6.33x |
| `s2_gr_by` | 5.37x | 33.2k | 0.0216 | 3.85 | 178x |
| `GLM_Binomial_model` | 5.35x | 13.3k | 0.0127 | 2.3 | 181x |
| `ch15_m15_1` | 5.29x | 30.7k | 0.0201 | 2.21 | 110x |
| `sw_mixture` | 5.27x | 303k | 0.4 | 5.71 | 14.3x |
| `dogs_hierarchical` | 5.26x | 9.37k | 0.088 | 2.03 | 23.1x |
| `sw_re_slope` | 5.26x | 53.4k | 0.0385 | 5.88 | 153x |
| `s2_gp_by_approx` | 5.2x | 37.2k | 0.0384 | 5.01 | 131x |
| `i319_gauss_re` | 5.15x | 41.3k | 0.0486 | 3.95 | 81.2x |
| `sw_dist_sigma` | 5.15x | 10.7k | 0.0154 | 2.68 | 174x |
| `s2_mmc` | 5.14x | 35.4k | 0.0419 | 6.06 | 145x |
| `s2_mv_shared_re` | 5.04x | 36.8k | 0.0392 | 6.17 | 157x |
| `ch15_m15_5` | 5.03x | 21.5k | 0.0159 | 2.23 | 141x |
| `low_dim_gauss_mix` | 5.01x | 14k | 0.306 | 3.49 | 11.4x |
| `s2_cox_cens` | 5.01x | 22.1k | 0.0258 | 4.03 | 156x |
| `s2_hurdle_cumulative` | 4.99x | 11.2k | 0.0283 | 3.06 | 108x |
| `ch15_m15_6` | 4.99x | 15.6k | 0.0121 | 1.92 | 159x |
| `s2_index_mi` | 4.96x | 18.6k | 0.019 | 3.08 | 163x |
| `ch15_m15_2` | 4.86x | 32.4k | 0.0256 | 2.48 | 97x |
| `ldaK2` | 4.86x | 19.8k | 0.466 | 4.76 | 10.2x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 4.78x | 192k | 11.4 | 74.2 | 6.51x |
| `s2_cumulative_probit` | 4.77x | 13.7k | 0.0249 | 2.63 | 106x |
| `sw_acat_cs` | 4.77x | 18.3k | 0.673 | 7.01 | 10.4x |
| `seeds_model` | 4.72x | 38.4k | 0.0231 | 2.49 | 108x |
| `s2_gr_student` | 4.7x | 52.2k | 0.0322 | 4.14 | 129x |
| `extra_hurdle_poisson` | 4.69x | 8.4k | 0.0099 | 1.47 | 148x |
| `dogs_log` | 4.69x | 12.1k | 0.139 | 2.73 | 19.6x |
| `sw_zi_poisson` | 4.69x | 11.5k | 0.0178 | 2.2 | 123x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 4.64x | 163k | 9.81 | 65.9 | 6.72x |
| `seeds_stanified_model` | 4.62x | 42.2k | 0.024 | 2.41 | 100x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.62x | 44.4k | 0.992 | 6.4 | 6.45x |
| `hbayesdm_gng_m4` | 4.59x | 67.7k | 5.77 | 33.3 | 5.78x |
| `ch13_m13_7` | 4.59x | 19.9k | 0.00819 | 1.18 | 144x |
| `GLMM1_model` | 4.53x | 32.8k | 0.249 | 3.31 | 13.3x |
| `ch11_m_pois` | 4.53x | 6.85k | 0.009 | 1.4 | 155x |
| `sw_hurdle_pois` | 4.48x | 10.4k | 0.0214 | 2.21 | 104x |
| `s2_cox` | 4.48x | 30.6k | 0.0279 | 3.08 | 110x |
| `s2_mi_trunc_lb` | 4.48x | 37.9k | 0.0666 | 3.51 | 52.8x |
| `kilpisjarvi` | 4.47x | 1.12M | 0.186 | 2.35 | 12.7x |
| `s2_gev` | 4.47x | 12.2k | 0.0263 | 2.68 | 102x |
| `sw_re_bern` | 4.47x | 27.4k | 0.0205 | 3.54 | 173x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.42x | 34.3k | 0.187 | 13 | 69.8x |
| `ldaK5` | 4.37x | 1.76M | 2.47e+03 | 1.07e+04 | 4.32x |
| `ch14_m14_1` | 4.32x | 37.6k | 0.0751 | 6.71 | 89.4x |
| `s2_categorical_re` | 4.29x | 34.6k | 0.0734 | 4.63 | 63x |
| `s2_nlf` | 4.27x | 9.42k | 0.0171 | 2.82 | 165x |
| `logmesquite_logvolume` | 4.27x | 12.4k | 0.0109 | 1.8 | 165x |
| `normal_mixture` | 4.27x | 7.96k | 0.169 | 2.02 | 12x |
| `s2_mixture_theta` | 4.25x | 80.4k | 0.174 | 4.07 | 23.4x |
| `s2_rate` | 4.24x | 7.8k | 0.0126 | 2.46 | 195x |
| `s2_sar` | 4.24x | 10.9k | 0.0343 | 3 | 87.5x |
| `aalto_grp_prior_mean` | 4.13x | 19.3k | 0.0113 | 2.14 | 189x |
| `s2_sar_error` | 4.03x | 11.4k | 0.037 | 3.06 | 82.6x |
| `nn_rbm1bJ100` † | 4.02x | 5k | 592 | 2.37e+03 | 4x |
| `cm_exgaussian` | 3.98x | 14k | 0.146 | 3.26 | 22.3x |
| `radon_county` | 3.94x | 48.8k | 1.07 | 6.02 | 5.64x |
| `ctsem_ctsm_post4_100` | 3.92x | 616k | 6.9e+03 | 2.72e+04 | 3.94x |
| `stanguide_copula` | 3.89x | 13.5k | 0.0959 | 4.19 | 43.6x |
| `s2_me2` | 3.89x | 71.6k | 0.0904 | 5.98 | 66.2x |
| `i320_gp_matern32` | 3.87x | 133k | 1.01 | 10.3 | 10.2x |
| `eight_schools_centered` | 3.85x | 32.4k | 0.0114 | 1.92 | 168x |
| `aalto_grp_aov` | 3.81x | 12.5k | 0.00976 | 2.03 | 208x |
| `s2_multinomial` | 3.81x | 12.9k | 0.0484 | 3.02 | 62.5x |
| `Mth_model` | 3.71x | 33.9k | 0.931 | 6.81 | 7.31x |
| `lsat_model` | 3.71x | 40.8k | 1.07 | 6.48 | 6.07x |
| `blr` | 3.7x | 32.4k | 0.0171 | 2.14 | 125x |
| `ch11_m11_9` | 3.69x | 5.08k | 0.00877 | 1.49 | 170x |
| `sw_cens` | 3.68x | 10.8k | 0.0226 | 3.17 | 140x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 3.68x | 33.7k | 0.233 | 4.89 | 21x |
| `s2_zoi_beta` | 3.66x | 12.1k | 0.0344 | 2.57 | 74.8x |
| `sir` | 3.6x | 127k | 8.97 | 35.2 | 3.93x |
| `bym2_offset_only` | 3.6x | 202k | 6.09 | 24.9 | 4.09x |
| `Mh_model` | 3.57x | 53.8k | 0.597 | 4.35 | 7.29x |
| `ch09_m9_2` | 3.52x | 46.7k | 0.0102 | 1.41 | 139x |
| `ch09_m9_3` | 3.48x | 10.8k | 0.00861 | 1.41 | 163x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.46x | 1.45M | 2.46 | 11.2 | 4.55x |
| `accel_gp` | 3.46x | 1.5M | 4.03 | 18.5 | 4.59x |
| `Survey_model` | 3.45x | 11.1k | 0.224 | 2.63 | 11.8x |
| `soil_incubation` | 3.44x | 203k | 2.76 | 11.7 | 4.23x |
| `sw_re_negbin` | 3.44x | 30.3k | 0.0368 | 3.68 | 100x |
| `ch16_m16_4` | 3.44x | 35.3k | 0.0645 | 2.03 | 31.5x |
| `examplemodels_kidney` | 3.42x | 183k | 0.519 | 4.62 | 8.9x |
| `s2_zi_beta` | 3.42x | 10.2k | 0.0309 | 2.53 | 81.9x |
| `Mtbh_model` | 3.42x | 34.3k | 0.475 | 5.79 | 12.2x |
| `dogs_nonhierarchical` | 3.4x | 56.4k | 0.737 | 8.81 | 12x |
| `ch14_m14_7` | 3.4x | 143k | 1.44 | 13.5 | 9.37x |
| `bayesdfa_dfa_gp` | 3.37x | 86.1k | 0.287 | 32.5 | 113x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0226 | 3.03 | 134x |
| `i319_negbin_re` | 3.36x | 66.7k | 0.272 | 4.82 | 17.7x |
| `hmm_drive_1` | 3.36x | 39.6k | 1.84 | 10.1 | 5.48x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.35x | 63.3k | 1.94 | 13.7 | 7.06x |
| `i320_mi_nhanes` | 3.34x | 312k | 0.191 | 4.15 | 21.8x |
| `sw_student` | 3.29x | 12.7k | 0.0178 | 2.71 | 152x |
| `cm_exwald` | 3.28x | 68k | 2.81 | 12.6 | 4.47x |
| `s2_shifted_lognormal` | 3.27x | 15.1k | 0.0187 | 2.79 | 149x |
| `pilots` | 3.24x | 551k | 0.17 | 2.69 | 15.8x |
| `sw_gamma` | 3.24x | 9.45k | 0.0155 | 2.6 | 168x |
| `accel_splines` | 3.24x | 1.86M | 5.55 | 21.5 | 3.88x |
| `aalto_binomb` | 3.23x | 5.61k | 0.00775 | 1.28 | 165x |
| `bayesdfa_dfa` | 3.23x | 171k | 0.213 | 32.2 | 151x |
| `stanguide_cjs_history` | 3.22x | 60.8k | 0.0175 | 1.86 | 107x |
| `ch09_m9_1_chains4` | 3.19x | 11.3k | 0.0183 | 2.04 | 112x |
| `ch09_m9_1` | 3.12x | 11.3k | 0.018 | 2.04 | 114x |
| `i320_pois_trunc_ub` | 3.1x | 21.9k | 0.197 | 2.89 | 14.7x |
| `s2_cens_interval` | 3.09x | 8.94k | 0.0229 | 2.61 | 114x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.09x | 33.5k | 0.762 | 14.6 | 19.2x |
| `hierarchical_gp` | 3.09x | 352k | 4.96 | 24.1 | 4.87x |
| `wells_dist` | 3.09x | 26.5k | 0.366 | 2.8 | 7.65x |
| `lotka_volterra` | 3.08x | 75.1k | 1.48 | 7.76 | 5.23x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.06x | 887k | 2.26 | 9.89 | 4.38x |
| `sw_poisson` | 3.04x | 9.85k | 0.0119 | 1.91 | 161x |
| `s2_unstr` | 3.03x | 46.4k | 0.116 | 6.77 | 58.1x |
| `hier_2pl` | 3.03x | 59.4k | 8.55 | 32 | 3.74x |
| `irt_2pl` | 3.03x | 61.4k | 0.732 | 5.13 | 7x |
| `cm_bisa` | 3.01x | 27.9k | 0.44 | 4.42 | 10x |
| `ch13_m13_4nc` | 2.99x | 75.5k | 0.601 | 4.06 | 6.76x |
| `sw_cumulative` | 2.99x | 9.89k | 0.083 | 2.82 | 33.9x |
| `covid19imperial_v3` | 2.95x | 473k | 57.9 | 178 | 3.07x |
| `ch14_m14_10` | 2.93x | 11.2k | 1.77 | 8.34 | 4.7x |
| `covid19imperial_v2` | 2.93x | 473k | 58.6 | 178 | 3.04x |
| `prophet` | 2.93x | 1.66M | 42.2 | 126 | 2.99x |
| `hmm_gaussian` | 2.91x | 63.9k | 6.32 | 22.4 | 3.55x |
| `s2_mi_lognormal` | 2.89x | 14.8k | 0.0223 | 3.47 | 156x |
| `GLMM_Poisson_model` | 2.88x | 75.6k | 0.0553 | 3.02 | 54.7x |
| `surgical_model` | 2.87x | 22.2k | 0.0149 | 2.23 | 149x |
| `ch14_m14_3` | 2.84x | 65.2k | 0.511 | 6.66 | 13x |
| `ch11_m11_10` | 2.84x | 10.7k | 0.0114 | 2.24 | 197x |
| `cm_geg` | 2.84x | 54k | 1.27 | 6.48 | 5.1x |
| `sw_arma` | 2.83x | 42.2k | 0.0727 | 3.37 | 46.3x |
| `ch14_m14_9` | 2.82x | 12.5k | 1.96 | 8.7 | 4.44x |
| `rmsb_ormcon_probit` | 2.8x | 31.9k | 2.1 | 15.4 | 7.32x |
| `cm_logstudent` | 2.79x | 2.02M | 18.4 | 54.6 | 2.97x |
| `s2_hurdle_negbin` | 2.78x | 15.2k | 0.0519 | 2.39 | 46x |
| `sw_ar` | 2.75x | 10.4k | 0.0221 | 3.12 | 142x |
| `iohmm_reg` | 2.75x | 462k | 58.1 | 164 | 2.82x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.75x | 27.9k | 0.156 | 3.84 | 24.6x |
| `cm_lba2` | 2.75x | 140k | 7.34 | 24 | 3.26x |
| `nn_rbm1bJ10` | 2.74x | 2.03M | 146 | 405 | 2.78x |
| `ch15_m15_7` | 2.73x | 28k | 0.141 | 7.08 | 50.1x |
| `rmsb_ormcon_logistic` | 2.73x | 30.8k | 1.65 | 14 | 8.48x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.71x | 51k | 0.0349 | 2.82 | 80.6x |
| `rstanarm_glmer_bernoulli` | 2.71x | 57.3k | 0.407 | 15.4 | 37.9x |
| `hmm_drive_0` | 2.69x | 24.5k | 1.31 | 7.49 | 5.7x |
| `s2_gp_by_gr` | 2.68x | 59.6k | 0.243 | 8.66 | 35.7x |
| `diamonds` | 2.68x | 1.51M | 18.5 | 51.9 | 2.81x |
| `bmgarch_ccc` | 2.66x | 62.2k | 3.74 | 23.8 | 6.37x |
| `logistic_regression_rhs` | 2.66x | 137k | 5.53 | 18.2 | 3.3x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.65x | 99.2k | 0.854 | 4.68 | 5.48x |
| `ch14_m14_11` | 2.65x | 12.7k | 3.22 | 11.6 | 3.61x |
| `hmm_example` | 2.65x | 25.1k | 0.276 | 3.86 | 14x |
| `ch14_m14_8nc` | 2.63x | 263k | 0.379 | 5.99 | 15.8x |
| `aalto_lin_std_t` | 2.62x | 13k | 0.0131 | 2.53 | 193x |
| `i320_pois_trunc_both` | 2.62x | 21.9k | 0.28 | 3.27 | 11.7x |
| `GLM_Poisson_model` | 2.61x | 29.5k | 0.0215 | 2.31 | 108x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.61x | 47.5k | 4.87 | 16.4 | 3.38x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.59x | 27.3k | 0.0527 | 2.35 | 44.7x |
| `arma11` | 2.57x | 11.2k | 0.034 | 1.96 | 57.9x |
| `cm_logweibull` | 2.56x | 90.4k | 1.3 | 6.44 | 4.93x |
| `stanguide_changepoint` | 2.54x | 7.05k | 0.702 | 3.86 | 5.5x |
| `2pl_latent_reg_irt` | 2.53x | 51.2k | 2.85 | 12.5 | 4.38x |
| `losscurve_sislob` | 2.52x | 21.3k | 0.0337 | 3.18 | 94.5x |
| `hdbayes_lm_npp` | 2.52x | 88.7k | 0.096 | 6.49 | 67.5x |
| `i319_negbin_fixed` | 2.51x | 19.4k | 0.0823 | 2.59 | 31.5x |
| `examplemodels_stagnant2` | 2.49x | 56.7k | 0.0291 | 2.05 | 70.6x |
| `sw_ma` | 2.47x | 11.1k | 0.0251 | 3.14 | 125x |
| `cm_loggamma` | 2.45x | 226k | 5.18 | 16 | 3.09x |
| `sw_zi_negbin` | 2.45x | 20.5k | 0.0502 | 2.37 | 47.3x |
| `sw_mi` | 2.42x | 15.1k | 0.018 | 2.72 | 151x |
| `s2_frechet` | 2.42x | 33.2k | 0.0512 | 2.9 | 56.7x |
| `sw_cumulative_cs` | 2.42x | 22.3k | 0.583 | 4.99 | 8.57x |
| `sw_cratio_cs` | 2.41x | 13.7k | 0.587 | 5.01 | 8.53x |
| `cm_gamma` | 2.4x | 2.01M | 28.7 | 71.3 | 2.49x |
| `gp_pois_regr` | 2.38x | 396k | 0.484 | 6.19 | 12.8x |
| `sw_negbinomial` | 2.37x | 1.49M | 0.929 | 4.39 | 4.73x |
| `ch09_m9_4` | 2.36x | 1.55M | 0.213 | 1.92 | 9.03x |
| `ch09_m9_5` | 2.36x | 398k | 0.0609 | 1.57 | 25.8x |
| `sw_weibull` | 2.34x | 10.3k | 0.0236 | 2.76 | 117x |
| `ch14_m14_2` | 2.34x | 135k | 1.39 | 9.79 | 7.05x |
| `i320_sratio_cs` | 2.34x | 20.4k | 0.899 | 5.94 | 6.61x |
| `hbayesdm_prl_rp` | 2.33x | 49.6k | 4.37 | 13.9 | 3.19x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.0214 | 1.89 | 88.2x |
| `ch11_m11_5` | 2.31x | 29.3k | 0.197 | 2.48 | 12.6x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.3x | 244k | 0.735 | 4.3 | 5.85x |
| `s2_dirichlet` | 2.3x | 12.6k | 0.0844 | 3.38 | 40x |
| `Mb_model` | 2.29x | 11k | 0.269 | 2.82 | 10.5x |
| `sw_sratio` | 2.29x | 10.4k | 0.351 | 3.21 | 9.17x |
| `cm_lba1` | 2.26x | 145k | 5.89 | 16.7 | 2.83x |
| `bones_model` | 2.25x | 14.7k | 0.358 | 3.28 | 9.17x |
| `examplemodels_mr_ss` | 2.25x | 9.59k | 2.52 | 7.79 | 3.09x |
| `aalto_gpareto` | 2.25x | 9.37k | 0.011 | 1.81 | 165x |
| `i320_sratio_plain` | 2.24x | 15.4k | 0.501 | 3.72 | 7.42x |
| `examplemodels_sur` | 2.23x | 30.2k | 0.309 | 4.82 | 15.6x |
| `Rate_5_model` | 2.21x | 5.33k | 0.00891 | 1.38 | 155x |
| `one_comp_mm_elim_abs` | 2.2x | 18.9k | 4.04 | 11 | 2.73x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.2x | 87.8k | 2.03 | 17.4 | 8.56x |
| `Rate_3_model` | 2.19x | 5.2k | 0.00815 | 1.28 | 157x |
| `sw_cratio` | 2.17x | 10.4k | 0.35 | 3.17 | 9.04x |
| `cm_invgaussian` | 2.16x | 68.7k | 321 | 697 | 2.17x |
| `garch11` | 2.15x | 23.3k | 0.101 | 2.08 | 20.6x |
| `cm_choco` | 2.15x | 15.1k | 0.563 | 4.82 | 8.56x |
| `ch13_m13_4` | 2.15x | 34.4k | 0.25 | 2.92 | 11.7x |
| `ch13_m13_6` | 2.15x | 36.1k | 0.263 | 2.94 | 11.2x |
| `cm_lnr` | 2.13x | 41.9k | 4.17 | 12.6 | 3.02x |
| `s2_custom_vint` | 2.13x | 10.5k | 0.0406 | 2.41 | 59.4x |
| `cm_weibull` | 2.13x | 2.03M | 29.7 | 66.3 | 2.23x |
| `sw_mv_norescor` | 2.12x | 11.6k | 0.0162 | 2.3 | 142x |
| `s2_weights_trunc` | 2.12x | 25.1k | 0.0977 | 2.64 | 27.1x |
| `cm_lognormal` | 2.11x | 68k | 2.52 | 8.56 | 3.4x |
| `s2_cosy` | 2.1x | 14.7k | 0.0522 | 5.53 | 106x |
| `cm_invgamma` | 2.1x | 79k | 1.3 | 5.86 | 4.5x |
| `ch15_m15_3` | 2.09x | 7.74k | 0.116 | 1.75 | 15.1x |
| `sw_skewnormal` | 2.09x | 15.5k | 0.0297 | 2.85 | 95.8x |
| `s2_ar_cov` | 2.08x | 11.2k | 0.0467 | 6.2 | 133x |
| `cm_rdm` | 2.07x | 67.7k | 8.01 | 20.1 | 2.51x |
| `sw_trunc` | 2.06x | 27.2k | 0.104 | 2.59 | 25x |
| `wells_interaction_model` | 2.05x | 32.1k | 0.336 | 2.7 | 8.05x |
| `multinma_smoking_re` | 2.05x | 120k | 0.218 | 16.5 | 75.6x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.05x | 30.9k | 0.342 | 4.24 | 12.4x |
| `ch11_m11_7` | 2.05x | 7.03k | 0.00994 | 1.77 | 178x |
| `ch13_m13_4b` | 2.04x | 34.4k | 0.252 | 2.79 | 11x |
| `s2_threading` | 2.04x | 11.8k | 0.0129 | 2.22 | 172x |
| `kronecker_gp` | 2.04x | 2M | 225 | 466 | 2.07x |
| `ch15_m15_4` | 2.04x | 8.81k | 0.112 | 1.74 | 15.6x |
| `ch13_m13_5` | 2.04x | 18.9k | 0.12 | 2.45 | 20.4x |
| `s2_mv_subset` | 2.04x | 12.1k | 0.0161 | 2.3 | 143x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.03x | 11.2k | 0.122 | 2.37 | 19.3x |
| `wells_dae_model` | 2.02x | 24.2k | 0.258 | 2.55 | 9.87x |
| `ch11_m11_4` | 1.99x | 16.5k | 0.104 | 2.16 | 20.8x |
| `rstanarm_glmer_nb_count` | 1.98x | 221k | 1.15 | 17.7 | 15.4x |
| `i320_gp_expquad` | 1.98x | 52.4k | 0.411 | 7.37 | 17.9x |
| `aalto_binom2` | 1.98x | 7.7k | 0.00889 | 1.39 | 156x |
| `gp_regr` | 1.97x | 8.82k | 0.0248 | 4.79 | 193x |
| `sw_bernoulli` | 1.97x | 8.63k | 0.0121 | 2.07 | 171x |
| `s2_cumulative_cloglog` | 1.96x | 20.3k | 0.0449 | 2.53 | 56.3x |
| `Rate_1_model` | 1.95x | 4.69k | 0.00874 | 1.25 | 144x |
| `sw_vonmises` | 1.94x | 730k | 0.584 | 3.63 | 6.21x |
| `dugongs_model` | 1.93x | 33.4k | 0.0268 | 2.01 | 75.2x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.93x | 21.6k | 2.45 | 7.22 | 2.95x |
| `cm_lnr_bench` | 1.91x | 40.1k | 8.63 | 20.5 | 2.38x |
| `ch11_m11_6` | 1.91x | 16.7k | 0.0175 | 1.98 | 113x |
| `aalto_binom` | 1.91x | 5.11k | 0.00757 | 1.25 | 165x |
| `sw_gaussian` | 1.9x | 10.9k | 0.0125 | 2.11 | 169x |
| `wells_dist100_model` | 1.88x | 11.5k | 0.118 | 2.19 | 18.5x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.87x | 42.6k | 0.502 | 9.45 | 18.8x |
| `Rate_2_model` | 1.86x | 7.31k | 0.00956 | 1.42 | 148x |
| `sw_beta` | 1.86x | 8.99k | 0.0276 | 2.74 | 99.3x |
| `wells_dist100ars_model` | 1.85x | 19.1k | 0.202 | 2.39 | 11.9x |
| `ch11_m11_11` | 1.84x | 143k | 0.0631 | 2.67 | 42.4x |
| `s2_beta_binomial` | 1.84x | 10.4k | 0.0425 | 2.6 | 61.1x |
| `Rate_4_model` | 1.84x | 8.3k | 0.00903 | 1.39 | 154x |
| `wells_dae_c_model` | 1.83x | 16.5k | 0.185 | 2.51 | 13.5x |
| `rstanarm_polr` | 1.82x | 15.2k | 0.0779 | 4.93 | 63.2x |
| `ch13_m13_1` | 1.82x | 18.5k | 0.0217 | 1.92 | 88.7x |
| `cm_invweibull` | 1.82x | 87.1k | 1.77 | 6.31 | 3.57x |
| `s2_discrete_weibull` | 1.79x | 31.8k | 0.0807 | 2.41 | 29.9x |
| `sw_categorical` | 1.79x | 11k | 0.0188 | 3.17 | 168x |
| `ch13_m13_2` | 1.77x | 22.9k | 0.0265 | 2.11 | 79.4x |
| `ch14_m14_8` | 1.75x | 204k | 0.399 | 4.37 | 10.9x |
| `cm_betagate` | 1.73x | 11.8k | 0.392 | 3.71 | 9.46x |
| `stanguide_ode_adjoint` | 1.72x | 23.4k | 3.67 | 9.62 | 2.62x |
| `ch13_m13_3` | 1.72x | 27.8k | 0.0344 | 2.02 | 58.6x |
| `ch12_m12_1` | 1.7x | 11.8k | 0.0187 | 2.21 | 118x |
| `aalto_bern` | 1.69x | 5.11k | 0.00907 | 1.44 | 159x |
| `s2_fcor` | 1.69x | 9.87k | 0.0882 | 3.93 | 44.6x |
| `examplemodels_ssm` | 1.67x | 186k | 0.102 | 2.32 | 22.7x |
| `sw_exgaussian` | 1.67x | 25.1k | 0.0392 | 2.8 | 71.4x |
| `hbayesdm_igt_pvl_delta` | 1.66x | 112k | 3.52 | 9.78 | 2.78x |
| `wells_daae_c_model` | 1.63x | 17.6k | 0.24 | 2.58 | 10.7x |
| `wells_dae_inter_model` | 1.6x | 12.8k | 0.183 | 2.45 | 13.4x |
| `sw_gp` | 1.6x | 47.3k | 0.731 | 7.14 | 9.77x |
| `ch12_m12_2` | 1.58x | 64.2k | 0.0567 | 3.14 | 55.3x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.55x | 334k | 34.8 | 60.2 | 1.73x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 1.43x | 71.2k | 20 | 33.7 | 1.69x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `ec2bd0340bf6417c` (2026-12-23).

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
With loop vectorization on, the median model's gradient is 3.39x faster in Stanli than in CmdStan, against 3.70x for default CmdStan. The speedup changes by more than 10% on 134 of 357 models: it shrinks on 126 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 33.2x | 8.16x |
| `sw_nonlinear` | 7.92x | 3.26x |
| `dogs` | 8.73x | 3.93x |
| `blr` | 3.7x | 1.76x |
| `logistic_regression_rhs` | 2.66x | 1.29x |
| `election88_full` | 5.65x | 2.76x |
| `ch14_m14_5` | 13.2x | 6.47x |
| `s2_nl_noloop` | 6.6x | 3.24x |
| `ch14_m14_4` | 9.88x | 5.14x |
| `ch14_m14_4x` | 9.72x | 5.1x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured. 15 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `ch09_m9_2`, `irt_2pl`, `kidscore_interaction`, `kidscore_interaction_c`, `kidscore_interaction_c2`, `kidscore_interaction_z`, `kidscore_mom_work`, `kidscore_momhs`, `kidscore_momhsiq`, `logearn_height`, `nes`, `nes_logit_model`, `nn_rbm1bJ10`, `nn_rbm1bJ100` are from run `5bcb60d3b536aa77` (2026-12-23). `arma11` is from run `4630d3c13c227a3c` (2026-12-23). The rerun was flagged again for `arma11`.

Stanli timings in the loop-vectorization comparison are from the default run (358 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`2441f8e575e3ae3b90c467b5a3a873239183ea32`<!--/gen-->; tracked differences and executable hashes in manifests |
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
