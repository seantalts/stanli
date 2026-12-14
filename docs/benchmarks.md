# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->404<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.79x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->30x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->403<!--/gen--> of the <!--gen:corpus_n_grad-->404<!--/gen--> models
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
| `ch12_m12_4` | 4.05e+03x | 18.6k | 0.0532 | 44.3 | 832x |
| `aalto_poisson_hurdle` | 230x | 6.92k | 0.017 | 2.31 | 136x |
| `ch12_m12_3` | 101x | 10.8k | 0.012 | 1.6 | 133x |
| `ch12_m12_3_alt` | 94x | 11k | 0.0113 | 1.58 | 140x |
| `examplemodels_dlm_nile` | 75x | 10.1k | 0.0309 | 9.91 | 320x |
| `M0_model` | 74.7x | 7.46k | 0.0128 | 1.71 | 134x |
| `Mt_model` | 36.9x | 11k | 0.0173 | 2.68 | 154x |
| `radon_pooled` | 28.1x | 9.33k | 0.129 | 4.69 | 36.3x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 26.7x | 19k | 3.29 | 93.9 | 28.6x |
| `s2_com_poisson` | 21.2x | 42.5k | 0.0757 | 3.72 | 49.1x |
| `arK` | 19.4x | 59.1k | 0.0485 | 2.54 | 52.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 19.1x | 100k | 3.21 | 62.9 | 19.6x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 19x | 77.7k | 2.48 | 48.3 | 19.5x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.7x | 28.5k | 13.2 | 257 | 19.4x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 17.6x | 50.6k | 1.33 | 24.9 | 18.8x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.5x | 52.9k | 1.37 | 25.5 | 18.7x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 17.3x | 81.2k | 2.18 | 39.3 | 18x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 16.9x | 102k | 2.74 | 48.1 | 17.6x |
| `radon_county_intercept` | 16.8x | 62.8k | 1.68 | 29.8 | 17.7x |
| `ch12_m12_7` | 16.3x | 48.6k | 7.82 | 129 | 16.5x |
| `ch12_m12_5` | 15.6x | 37.4k | 6.37 | 100 | 15.8x |
| `aalto_poisson_simple` | 14.7x | 5.02k | 0.00814 | 1.56 | 191x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 14x | 47.3k | 1 | 15.6 | 15.5x |
| `gpcm_latent_reg_irt` | 13.9x | 69k | 7.3 | 104 | 14.3x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.2x | 68.5k | 1.56 | 21.9 | 14x |
| `ch16_m16_1` | 13x | 301k | 0.647 | 10.3 | 15.9x |
| `grsm_latent_reg_irt` | 12.6x | 63.1k | 4.03 | 54.4 | 13.5x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.1x | 59.7k | 2.3 | 29.7 | 12.9x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 4.91 | 62.1 | 12.7x |
| `logearn_interaction` | 11.9x | 322k | 0.739 | 10.5 | 14.2x |
| `logearn_interaction_z` | 11.9x | 22k | 0.0582 | 2.5 | 43x |
| `hbayesdm_dd_hyperbolic` | 11.1x | 54.2k | 1.13 | 15.1 | 13.3x |
| `s2_zi_asymlaplace` | 10.8x | 28.3k | 0.0235 | 2.54 | 108x |
| `logearn_height_male` | 10.6x | 189k | 0.342 | 5.3 | 15.5x |
| `logearn_logheight_male` | 10.5x | 715k | 1.29 | 15.3 | 11.9x |
| `ch14_m14_5` | 10.5x | 12k | 0.0221 | 1.88 | 85.2x |
| `sw_asymlaplace` | 9.98x | 23.4k | 0.0187 | 2.45 | 131x |
| `s2_custom_vreal` | 9.95x | 10.2k | 0.0128 | 2.34 | 182x |
| `dogs` | 9x | 20.7k | 0.177 | 4.05 | 22.9x |
| `kidscore_interaction_z` | 8.26x | 24k | 0.0359 | 2.08 | 58.1x |
| `kidscore_interaction` | 8.23x | 178k | 0.213 | 3.45 | 16.2x |
| `kidscore_interaction_c2` | 8.22x | 17.7k | 0.0286 | 1.95 | 68x |
| `kidscore_mom_work` | 8.14x | 40.5k | 0.0544 | 2.08 | 38.2x |
| `kidscore_interaction_c` | 8.13x | 15.2k | 0.0259 | 1.94 | 74.8x |
| `logearn_height` | 7.85x | 138k | 0.202 | 3.13 | 15.5x |
| `mesquite` | 7.83x | 160k | 0.0484 | 2.17 | 44.8x |
| `logmesquite_logvas` | 7.8x | 92.3k | 0.0331 | 2.35 | 71x |
| `rbioacc_odetk` | 7.76x | 20.4k | 0.676 | 10.4 | 15.4x |
| `logmesquite_logvash` | 7.73x | 93.7k | 0.0294 | 2.29 | 78x |
| `logmesquite` | 7.72x | 56.4k | 0.0239 | 2.02 | 84.5x |
| `ctsem_ctsm_400` † | 7.67x | 5k | 13.5 | 198 | 14.7x |
| `ctsem_ctsm` | 7.62x | 1.08M | 288 | 2.31e+03 | 8.02x |
| `earn_height` | 7.61x | 150k | 0.221 | 3.33 | 15.1x |
| `log10earn_height` | 7.51x | 143k | 0.209 | 3.11 | 14.9x |
| `nes` | 7.48x | 90.8k | 0.91 | 8.71 | 9.58x |
| `ch14_m14_4x` | 7.45x | 9.05k | 0.016 | 1.76 | 111x |
| `ch14_m14_4` | 7.41x | 9.05k | 0.0165 | 1.76 | 107x |
| `ch12_m12_6` | 7.19x | 111k | 43.6 | 313 | 7.18x |
| `rats_model` | 7.18x | 54.5k | 0.0502 | 2.14 | 42.5x |
| `ch09_m5_8s` | 6.94x | 1.37M | 0.434 | 4.74 | 10.9x |
| `examplemodels_arch1` | 6.92x | 13.8k | 0.0179 | 1.33 | 74.6x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 6.68x | 8.49k | 0.0109 | 2.54 | 234x |
| `kidscore_momhsiq` | 6.63x | 90.5k | 0.094 | 2.32 | 24.6x |
| `ch09_m5_8s2` | 6.6x | 1.11M | 0.38 | 4.25 | 11.2x |
| `sw_binomial` | 6.49x | 7.52k | 0.0127 | 2.42 | 191x |
| `logmesquite_logva` | 6.36x | 58.7k | 0.0189 | 2.02 | 107x |
| `i319_pois_re` | 6.34x | 192k | 0.209 | 4.93 | 23.5x |
| `sw_se` | 6.2x | 7.2k | 0.0114 | 2.33 | 204x |
| `sw_nonlinear` | 5.86x | 10.9k | 0.0145 | 2.74 | 189x |
| `s2_logistic_normal` | 5.85x | 13.6k | 0.0612 | 5.57 | 90.9x |
| `sw_re_pois` | 5.84x | 30k | 0.0189 | 3.4 | 179x |
| `s2_mm` | 5.81x | 26.6k | 0.0214 | 3.57 | 166x |
| `dogs_hierarchical` | 5.74x | 9.37k | 0.0828 | 2.03 | 24.5x |
| `i319_gauss_re` | 5.69x | 41.3k | 0.0444 | 3.95 | 89.1x |
| `s2_mm_weights` | 5.69x | 27.8k | 0.0217 | 3.57 | 165x |
| `walker_rw1_model_naive` | 5.58x | 453k | 1.38 | 11.1 | 8.04x |
| `election88_full` | 5.54x | 429k | 75.1 | 417 | 5.55x |
| `s2_car_icar` | 5.43x | 1.7M | 0.54 | 6.12 | 11.3x |
| `mlumr_survival_relaxed` | 5.41x | 96.9k | 2.45 | 18.6 | 7.6x |
| `i319_pois_re2` | 5.32x | 173k | 0.381 | 5.98 | 15.7x |
| `s2_gp_approx` | 5.22x | 34k | 0.0259 | 4.15 | 160x |
| `kidscore_momiq` | 5.19x | 60.1k | 0.0541 | 1.87 | 34.5x |
| `sw_acat` | 5.17x | 12.2k | 0.35 | 4.46 | 12.8x |
| `s2_hurdle_cumulative` | 5.17x | 11.2k | 0.0275 | 3.06 | 111x |
| `ch15_m15_1` | 5.13x | 30.7k | 0.02 | 2.21 | 111x |
| `s2_car_esicar` | 5.13x | 28.9k | 0.0234 | 3.4 | 145x |
| `oncobayes2_blrm_exnex_sa` | 5.12x | 25.3k | 0.058 | 12.5 | 216x |
| `multinma_ndmm_mspline` | 5.08x | 35.4k | 0.252 | 27.7 | 110x |
| `examplemodels_ms` | 4.99x | 27.4k | 15.2 | 78.3 | 5.14x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 4.96x | 1.03M | 4.35 | 25.3 | 5.83x |
| `sw_me` | 4.91x | 57.9k | 0.0363 | 3.07 | 84.5x |
| `kidscore_momhs` | 4.9x | 24.8k | 0.0272 | 1.73 | 63.6x |
| `sw_re_gauss` | 4.89x | 29.1k | 0.0199 | 3.46 | 174x |
| `s2_invgaussian` | 4.85x | 16.3k | 0.0152 | 2.55 | 168x |
| `sesame_one_pred_a` | 4.83x | 15.5k | 0.0147 | 1.61 | 110x |
| `ch15_m15_5` | 4.83x | 21.5k | 0.0152 | 2.23 | 146x |
| `ch13_m13_7nc` | 4.82x | 7.88k | 0.00672 | 1.21 | 180x |
| `s2_me2_nomecor` | 4.81x | 50.4k | 0.0467 | 3.41 | 73x |
| `sw_zi_binomial` | 4.71x | 10.2k | 0.0192 | 2.24 | 117x |
| `s2_gr_by` | 4.71x | 33.2k | 0.0227 | 3.85 | 169x |
| `sw_lognormal` | 4.7x | 8.28k | 0.0121 | 2.55 | 211x |
| `s2_nl_noloop` | 4.63x | 52.6k | 0.0331 | 2.87 | 86.7x |
| `dogs_log` | 4.63x | 12.1k | 0.142 | 2.74 | 19.2x |
| `ch15_m15_2` | 4.62x | 32.4k | 0.0259 | 2.49 | 95.8x |
| `s2_s_cc` | 4.58x | 30.5k | 0.0194 | 3.19 | 165x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 4.58x | 23.8k | 0.0889 | 2.59 | 29.1x |
| `sw_spline_s` | 4.54x | 37.6k | 0.0253 | 3.36 | 133x |
| `s2_index_mi` | 4.54x | 18.6k | 0.0189 | 3.08 | 163x |
| `multi_occupancy` | 4.49x | 98.9k | 1.38 | 11.1 | 8.07x |
| <code>eight_schools_</code><br><code>noncentered</code> | 4.46x | 17.3k | 0.011 | 2.27 | 206x |
| `s2_car` | 4.36x | 30.6k | 0.0259 | 3.27 | 126x |
| `s2_mmc` | 4.35x | 35.4k | 0.044 | 6.06 | 138x |
| `ch15_m15_6` | 4.35x | 15.6k | 0.012 | 1.92 | 160x |
| `s2_gp_by_approx` | 4.32x | 37.2k | 0.0417 | 5.01 | 120x |
| `s2_dist_sigma_re` | 4.3x | 29.4k | 0.0283 | 3.83 | 135x |
| `s2_gev` | 4.25x | 12.2k | 0.0259 | 2.68 | 103x |
| `GLMM1_model` | 4.21x | 32.8k | 0.275 | 3.31 | 12.1x |
| `sw_acat_cs` | 4.15x | 18.3k | 0.782 | 7.05 | 9.02x |
| `radon_county` | 4.15x | 48.8k | 1.01 | 6 | 5.94x |
| `i319_pois_fixed` | 4.15x | 24k | 0.0249 | 2.16 | 86.8x |
| `ldaK2` | 4.14x | 19.8k | 0.538 | 4.76 | 8.83x |
| `kilpisjarvi` | 4.12x | 1.12M | 0.201 | 2.36 | 11.7x |
| `sw_re_slope` | 4.11x | 53.4k | 0.0444 | 5.88 | 133x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 584 | 2.37e+03 | 4.06x |
| `s2_mv_shared_re` | 4.04x | 36.8k | 0.0441 | 6.17 | 140x |
| `aalto_lin_std` | 4.01x | 11k | 0.0102 | 2.28 | 224x |
| `seeds_centered_model` | 3.98x | 41.5k | 0.0292 | 2.75 | 94.2x |
| `sw_re_bern` | 3.98x | 27.4k | 0.0205 | 3.54 | 173x |
| `s2_cumulative_cauchit` | 3.94x | 20.7k | 0.0299 | 2.56 | 85.6x |
| `sw_spline_t2` | 3.93x | 38.1k | 0.0418 | 3.88 | 92.9x |
| `aalto_lin` | 3.93x | 18.2k | 0.0112 | 2.04 | 181x |
| `sw_mixture` | 3.9x | 303k | 0.539 | 5.71 | 10.6x |
| `logmesquite_logvolume` | 3.89x | 12.4k | 0.00988 | 1.8 | 183x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 3.84x | 34.3k | 0.208 | 13 | 62.7x |
| `s2_nlf` | 3.82x | 9.42k | 0.0165 | 2.82 | 171x |
| `s2_s_by` | 3.78x | 70.7k | 0.106 | 5.08 | 48.1x |
| `sw_hurdle_lognormal` | 3.78x | 12.5k | 0.0205 | 2.42 | 118x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.77x | 1.45M | 2.46 | 11.7 | 4.77x |
| `s2_mixture_theta` | 3.71x | 80.4k | 0.195 | 4.06 | 20.8x |
| `sw_mono` | 3.69x | 20.4k | 0.023 | 2.85 | 124x |
| `rstanarm_glm_gaussian` | 3.67x | 14.9k | 0.074 | 23.6 | 319x |
| `sw_dist_sigma` | 3.66x | 10.7k | 0.016 | 2.68 | 168x |
| `s2_mo_simo_prior` | 3.65x | 21.3k | 0.0248 | 2.88 | 116x |
| `ch15_m15_9` | 3.64x | 11.3k | 0.037 | 2.01 | 54.4x |
| `ch15_m15_8` | 3.64x | 10.7k | 0.0362 | 1.84 | 50.9x |
| `s2_t2_by` | 3.6x | 36.4k | 0.0684 | 4.89 | 71.5x |
| `i320_mi_nhanes` | 3.58x | 312k | 0.177 | 4.15 | 23.5x |
| `dogs_nonhierarchical` | 3.58x | 56.4k | 0.712 | 8.85 | 12.4x |
| `hdbayes_pwe_npp` | 3.54x | 28.1k | 0.0825 | 3.78 | 45.9x |
| `seeds_model` | 3.54x | 38.4k | 0.0271 | 2.49 | 91.9x |
| `s2_cox_cens` | 3.5x | 22.1k | 0.0305 | 4.03 | 132x |
| `i319_negbin_re` | 3.48x | 66.7k | 0.265 | 4.81 | 18.2x |
| `s2_gr_student` | 3.48x | 52.2k | 0.0386 | 4.14 | 107x |
| `sw_weights` | 3.47x | 9.98k | 0.0156 | 2.33 | 149x |
| `s2_me2` | 3.47x | 71.6k | 0.102 | 5.99 | 58.8x |
| `sw_cumulative` | 3.46x | 9.89k | 0.072 | 2.82 | 39.2x |
| `sw_hurdle_pois` | 3.46x | 10.4k | 0.0238 | 2.21 | 93.1x |
| `ch09_mp` | 3.45x | 38.9k | 0.0079 | 1.16 | 147x |
| `s2_mi_trunc_lb` | 3.41x | 37.9k | 0.0741 | 3.51 | 47.4x |
| `seeds_stanified_model` | 3.4x | 42.2k | 0.0285 | 2.41 | 84.4x |
| `bayesdfa_dfa` | 3.38x | 171k | 0.217 | 32.2 | 148x |
| `bmgarch_bekk_arma` † | 3.33x | 5k | 0.721 | 17.6 | 24.5x |
| `s2_cumulative_probit` | 3.33x | 13.7k | 0.0307 | 2.63 | 85.7x |
| `examplemodels_kidney` | 3.3x | 183k | 0.536 | 4.6 | 8.59x |
| `hmm_drive_1` | 3.29x | 39.6k | 1.87 | 10.1 | 5.39x |
| `sw_re_negbin` | 3.27x | 30.3k | 0.0371 | 3.68 | 99x |
| `aalto_grp_aov` | 3.26x | 12.5k | 0.0098 | 2.03 | 207x |
| `s2_sar` | 3.23x | 10.9k | 0.0394 | 3 | 76.3x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.22x | 163k | 14.2 | 65.8 | 4.62x |
| `ch13_m13_7` | 3.21x | 19.9k | 0.00773 | 1.18 | 152x |
| `GLM_Binomial_model` | 3.19x | 13.3k | 0.0146 | 2.3 | 157x |
| `accel_gp` | 3.17x | 1.5M | 4.41 | 18.7 | 4.24x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.17x | 192k | 17 | 73.7 | 4.35x |
| `s2_sar_error` | 3.17x | 11.4k | 0.0427 | 3.06 | 71.6x |
| `bym2_offset_only` | 3.14x | 202k | 6.97 | 25.3 | 3.63x |
| `s2_multinomial` | 3.12x | 12.9k | 0.0545 | 3.02 | 55.5x |
| `eight_schools_centered` | 3.1x | 32.4k | 0.0116 | 1.92 | 166x |
| `aalto_grp_prior_mean` | 3.1x | 19.3k | 0.0112 | 2.14 | 191x |
| `sw_poisson` | 3.07x | 9.85k | 0.0116 | 1.91 | 165x |
| `ch13_m13_4nc` | 3.03x | 75.5k | 0.592 | 4.05 | 6.84x |
| `ch09_m9_1_chains4` | 3.03x | 11.3k | 0.0181 | 2.04 | 113x |
| `s2_cox` | 3.02x | 30.6k | 0.0345 | 3.08 | 89.3x |
| `sw_zi_poisson` | 3.02x | 11.5k | 0.0201 | 2.2 | 110x |
| `ch09_m9_1` | 3.01x | 11.3k | 0.0178 | 2.04 | 114x |
| `i320_gp_matern32` | 2.99x | 133k | 1.31 | 10.3 | 7.91x |
| `ldaK5` † | 2.98x | 5k | 10.3 | 33.1 | 3.21x |
| `cm_bisa` | 2.97x | 27.9k | 0.448 | 4.43 | 9.9x |
| `low_dim_gauss_mix` | 2.96x | 14k | 0.501 | 3.48 | 6.95x |
| `hmm_drive_0` | 2.94x | 24.5k | 1.19 | 7.46 | 6.25x |
| `hier_2pl` | 2.89x | 59.4k | 8.88 | 32.3 | 3.64x |
| `ch14_m14_10` | 2.88x | 11.2k | 1.8 | 8.34 | 4.64x |
| `hmm_example` | 2.88x | 25.1k | 0.253 | 3.86 | 15.2x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.87x | 44.4k | 1.61 | 6.49 | 4.03x |
| `aalto_grp_prior_mean_var` | 2.86x | 59.3k | 0.025 | 3.03 | 121x |
| `sw_ar` | 2.84x | 10.4k | 0.0211 | 3.12 | 148x |
| `accel_splines` | 2.82x | 1.86M | 6.4 | 21.5 | 3.36x |
| `s2_categorical_re` | 2.82x | 34.6k | 0.104 | 4.63 | 44.6x |
| `cm_exgaussian` | 2.82x | 14k | 0.203 | 3.26 | 16x |
| `lsat_model` | 2.81x | 40.8k | 1.41 | 6.46 | 4.59x |
| `hierarchical_gp` | 2.8x | 352k | 5.58 | 24.3 | 4.36x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 2.8x | 5k | 0.0522 | 4.21 | 80.6x |
| `ch14_m14_9` | 2.8x | 12.5k | 2.02 | 8.78 | 4.35x |
| `soil_incubation` | 2.77x | 203k | 3.39 | 11.6 | 3.42x |
| `hmm_gaussian` | 2.75x | 63.9k | 6.67 | 22.2 | 3.33x |
| `ctsem_ctsm_post4_100` | 2.74x | 616k | 9.89e+03 | 2.71e+04 | 2.74x |
| `pilots` | 2.7x | 551k | 0.201 | 2.69 | 13.4x |
| `stanguide_cjs_history` | 2.69x | 60.8k | 0.0186 | 1.86 | 100x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.67x | 33.5k | 0.872 | 14.6 | 16.8x |
| `ch14_m14_3` | 2.66x | 65.2k | 0.54 | 6.66 | 12.3x |
| `lotka_volterra` | 2.66x | 75.1k | 1.74 | 7.77 | 4.46x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.66x | 47.5k | 4.83 | 16.5 | 3.42x |
| `Mh_model` | 2.64x | 53.8k | 0.808 | 4.36 | 5.39x |
| `diamonds` | 2.64x | 1.51M | 19 | 52.5 | 2.76x |
| `sw_arma` | 2.63x | 42.2k | 0.0759 | 3.36 | 44.3x |
| `ch14_m14_11` | 2.63x | 12.7k | 3.27 | 11.7 | 3.59x |
| `rstanarm_glmer_bernoulli` | 2.62x | 57.3k | 0.437 | 15.4 | 35.4x |
| `sw_hurdle_gamma` | 2.61x | 13.3k | 0.028 | 2.42 | 86.1x |
| `rmsb_ormcon_logistic` | 2.6x | 30.8k | 1.74 | 14 | 8.04x |
| `sw_cens` | 2.59x | 10.8k | 0.0208 | 3.17 | 153x |
| `wells_dist` | 2.58x | 26.5k | 0.432 | 2.8 | 6.48x |
| `walker_rw1_model` | 2.58x | 16.9k | 0.577 | 6 | 10.4x |
| `normal_mixture` | 2.57x | 7.96k | 0.272 | 2.03 | 7.44x |
| `losscurve_sislob` | 2.56x | 21.3k | 0.0339 | 3.18 | 93.8x |
| `cm_logweibull` | 2.53x | 90.4k | 1.33 | 6.48 | 4.86x |
| `i319_negbin_fixed` | 2.52x | 19.4k | 0.0806 | 2.59 | 32.1x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 2.51x | 63.3k | 2.6 | 13.8 | 5.31x |
| `cm_logstudent` | 2.51x | 2.02M | 21 | 55 | 2.62x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.5x | 887k | 2.75 | 9.87 | 3.59x |
| `cm_exwald` | 2.5x | 68k | 3.63 | 12.5 | 3.44x |
| `Mtbh_model` | 2.5x | 34.3k | 0.639 | 5.79 | 9.06x |
| `covid19imperial_v3` | 2.49x | 473k | 68.7 | 177 | 2.58x |
| `covid19imperial_v2` | 2.48x | 473k | 68.3 | 176 | 2.58x |
| `2pl_latent_reg_irt` | 2.46x | 51.2k | 2.97 | 12.6 | 4.25x |
| `s2_zoi_beta` | 2.45x | 12.1k | 0.0425 | 2.57 | 60.5x |
| `cm_geg` | 2.45x | 54k | 1.46 | 6.54 | 4.46x |
| `sir` | 2.44x | 127k | 13.2 | 35.3 | 2.68x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.44x | 244k | 0.688 | 4.3 | 6.26x |
| `s2_zi_beta` | 2.42x | 10.2k | 0.0369 | 2.53 | 68.4x |
| `s2_rate` | 2.41x | 7.8k | 0.0153 | 2.46 | 161x |
| `logistic_regression_rhs` | 2.4x | 137k | 6.04 | 18.1 | 2.99x |
| `sw_gamma` | 2.39x | 9.45k | 0.0173 | 2.6 | 150x |
| `ch09_m9_3` | 2.38x | 10.8k | 0.00892 | 1.41 | 158x |
| `sw_ma` | 2.38x | 11.1k | 0.0236 | 3.14 | 133x |
| `s2_shifted_lognormal` | 2.38x | 15.1k | 0.0211 | 2.79 | 132x |
| `ch09_m9_2` | 2.37x | 46.7k | 0.0104 | 1.41 | 136x |
| `sw_negbinomial` | 2.37x | 1.49M | 0.932 | 4.4 | 4.72x |
| `prophet` | 2.36x | 1.66M | 52.3 | 128 | 2.44x |
| `ch11_m_pois` | 2.35x | 6.85k | 0.00849 | 1.4 | 164x |
| `iohmm_reg` | 2.35x | 462k | 68.1 | 164 | 2.41x |
| `s2_cens_interval` | 2.35x | 8.94k | 0.026 | 2.61 | 101x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.34x | 99.2k | 0.963 | 4.68 | 4.86x |
| `ch11_m11_5` | 2.34x | 29.3k | 0.197 | 2.49 | 12.6x |
| `dugongs_model` | 2.34x | 33.4k | 0.0252 | 2.01 | 79.9x |
| `sw_mi` | 2.33x | 15.1k | 0.0181 | 2.72 | 150x |
| `examplemodels_stagnant2` | 2.33x | 56.7k | 0.0288 | 2.05 | 71.2x |
| `ch15_m15_3` | 2.32x | 7.74k | 0.106 | 1.75 | 16.6x |
| `cm_loggamma` | 2.29x | 226k | 5.52 | 15.9 | 2.89x |
| `surgical_model` | 2.27x | 22.2k | 0.0153 | 2.23 | 146x |
| `ch15_m15_4` | 2.26x | 8.81k | 0.102 | 1.74 | 17.1x |
| `sw_sratio` | 2.24x | 10.4k | 0.355 | 3.21 | 9.04x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.24x | 51k | 0.0406 | 2.82 | 69.4x |
| `ch16_m16_4` | 2.22x | 35.3k | 0.096 | 2.03 | 21.2x |
| `cm_choco` | 2.19x | 15.1k | 0.554 | 4.81 | 8.69x |
| `sw_student` | 2.19x | 12.7k | 0.0186 | 2.71 | 145x |
| `sw_cumulative_cs` | 2.18x | 22.3k | 0.642 | 5 | 7.8x |
| `ch13_m13_4b` | 2.18x | 34.4k | 0.245 | 2.79 | 11.4x |
| `Mth_model` | 2.17x | 33.9k | 1.57 | 6.77 | 4.31x |
| `ch13_m13_6` | 2.16x | 36.1k | 0.255 | 2.94 | 11.5x |
| `i320_sratio_plain` | 2.16x | 15.4k | 0.528 | 3.72 | 7.05x |
| `ch13_m13_4` | 2.16x | 34.4k | 0.245 | 2.92 | 11.9x |
| `s2_frechet` | 2.15x | 33.2k | 0.0553 | 2.9 | 52.5x |
| `sw_weibull` | 2.13x | 10.3k | 0.0232 | 2.76 | 119x |
| `sw_cratio` | 2.12x | 10.4k | 0.357 | 3.16 | 8.85x |
| `s2_mi_lognormal` | 2.12x | 14.8k | 0.0247 | 3.47 | 141x |
| `cm_gamma` | 2.12x | 2.01M | 33.6 | 73.2 | 2.18x |
| `bones_model` | 2.09x | 14.7k | 0.386 | 3.28 | 8.5x |
| `s2_threading` | 2.08x | 11.8k | 0.0127 | 2.22 | 175x |
| `aalto_binomb` | 2.08x | 5.61k | 0.00811 | 1.28 | 158x |
| `rmsb_ormcon_probit` | 2.08x | 31.9k | 2.8 | 15.3 | 5.48x |
| `GLM_Poisson_model` | 2.08x | 29.5k | 0.0235 | 2.31 | 98.3x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.07x | 27.9k | 0.208 | 3.84 | 18.5x |
| `ch11_m11_6` | 2.06x | 16.7k | 0.0158 | 1.98 | 125x |
| `sw_mv_norescor` | 2.06x | 11.6k | 0.0151 | 2.3 | 152x |
| `garch11` | 2.06x | 23.3k | 0.106 | 2.08 | 19.7x |
| `GLMM_Poisson_model` | 2.06x | 75.6k | 0.0722 | 3.02 | 41.8x |
| `one_comp_mm_elim_abs` | 2.06x | 18.9k | 4.29 | 11.1 | 2.58x |
| `blr` | 2.04x | 32.4k | 0.0242 | 2.14 | 88.2x |
| `cm_lba1` | 2.04x | 145k | 6.55 | 16.8 | 2.57x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.04x | 27.3k | 0.0619 | 2.35 | 38x |
| `kronecker_gp` | 2.03x | 2M | 225 | 469 | 2.08x |
| `ch11_m11_8` | 2.02x | 50.9k | 0.022 | 1.89 | 86.1x |
| `s2_discrete_weibull` | 2.02x | 31.8k | 0.0712 | 2.41 | 33.8x |
| `ch13_m13_5` | 2.01x | 18.9k | 0.12 | 2.45 | 20.4x |
| `ch11_m11_4` | 2.01x | 16.5k | 0.104 | 2.17 | 20.8x |
| `s2_mv_subset` | 2x | 12.1k | 0.016 | 2.3 | 144x |
| `s2_hurdle_negbin` | 2x | 15.2k | 0.066 | 2.39 | 36.2x |
| `cm_lognormal` | 1.98x | 68k | 2.69 | 8.58 | 3.2x |
| `examplemodels_mr_ss` | 1.95x | 9.59k | 2.92 | 7.76 | 2.66x |
| `cm_lnr_bench` | 1.94x | 40.1k | 8.42 | 20.6 | 2.44x |
| `cm_invgamma` | 1.93x | 79k | 1.44 | 5.87 | 4.08x |
| `s2_gp_by_gr` | 1.92x | 59.6k | 0.334 | 8.66 | 25.9x |
| `sw_cratio_cs` | 1.91x | 13.7k | 0.747 | 5.02 | 6.73x |
| `ch13_m13_1` | 1.88x | 18.5k | 0.0204 | 1.92 | 94.3x |
| `sw_gaussian` | 1.88x | 10.9k | 0.0121 | 2.11 | 175x |
| `cm_weibull` | 1.88x | 2.03M | 33.7 | 66 | 1.96x |
| `ch11_m11_10` | 1.87x | 10.7k | 0.0113 | 2.24 | 198x |
| `aalto_gpareto` | 1.85x | 9.37k | 0.0115 | 1.81 | 157x |
| `s2_fcor` | 1.85x | 9.87k | 0.0809 | 3.93 | 48.6x |
| `s2_unstr` | 1.84x | 46.4k | 0.177 | 6.76 | 38.1x |
| `s2_cumulative_cloglog` | 1.83x | 20.3k | 0.0466 | 2.53 | 54.3x |
| `wells_interaction_model` | 1.83x | 32.1k | 0.379 | 2.71 | 7.16x |
| `sw_bernoulli` | 1.83x | 8.63k | 0.0117 | 2.07 | 176x |
| `i320_sratio_cs` | 1.83x | 20.4k | 1.13 | 5.96 | 5.25x |
| `ch14_m14_7` | 1.83x | 143k | 2.62 | 13.4 | 5.12x |
| `wells_dae_model` | 1.82x | 24.2k | 0.287 | 2.55 | 8.87x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.81x | 11.2k | 0.138 | 2.37 | 17.2x |
| `ch11_m11_7` | 1.81x | 7.03k | 0.00952 | 1.77 | 186x |
| `arma11` | 1.79x | 11.2k | 0.0426 | 1.96 | 46.1x |
| `beeguts_guts_sd` | 1.79x | 18.9k | 10.6 | 23.4 | 2.2x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.78x | 21.6k | 2.64 | 7.21 | 2.73x |
| `ch14_m14_8nc` | 1.78x | 263k | 0.564 | 5.99 | 10.6x |
| `Survey_model` | 1.78x | 11.1k | 0.419 | 2.63 | 6.28x |
| `s2_weights_trunc` | 1.78x | 25.1k | 0.113 | 2.64 | 23.4x |
| `extra_hurdle_poisson` | 1.78x | 8.4k | 0.0109 | 1.47 | 134x |
| `ch13_m13_2` | 1.77x | 22.9k | 0.0271 | 2.11 | 77.9x |
| `cm_invweibull` | 1.76x | 87.1k | 1.82 | 6.32 | 3.48x |
| `sw_trunc` | 1.76x | 27.2k | 0.119 | 2.59 | 21.7x |
| `cm_lba2` | 1.74x | 140k | 12 | 24.5 | 2.04x |
| `wells_dae_c_model` | 1.74x | 16.5k | 0.194 | 2.51 | 12.9x |
| `Rate_5_model` | 1.74x | 5.33k | 0.00803 | 1.38 | 172x |
| `normal_mixture_k` | 1.73x | 243k | 54.9 | 96.9 | 1.77x |
| `multinma_smoking_re` | 1.72x | 120k | 0.242 | 16.5 | 68x |
| `sw_vonmises` | 1.72x | 730k | 0.659 | 3.63 | 5.51x |
| `aalto_lin_std_t` | 1.72x | 13k | 0.0132 | 2.52 | 191x |
| `ch13_m13_3` | 1.71x | 27.8k | 0.0343 | 2.02 | 58.8x |
| `s2_cosy` | 1.71x | 14.7k | 0.0643 | 5.53 | 86.1x |
| `ch11_m11_9` | 1.7x | 5.08k | 0.00821 | 1.49 | 181x |
| `irt_2pl` | 1.7x | 61.4k | 1.29 | 5.13 | 3.98x |
| `wells_dist100ars_model` | 1.69x | 19.1k | 0.222 | 2.4 | 10.8x |
| `s2_ar_cov` | 1.68x | 11.2k | 0.0574 | 6.2 | 108x |
| `ch14_m14_2` | 1.64x | 135k | 1.98 | 9.81 | 4.95x |
| `sw_zi_negbin` | 1.63x | 20.5k | 0.0677 | 2.37 | 35.1x |
| `gp_regr` | 1.63x | 8.82k | 0.0272 | 4.79 | 176x |
| `gp_pois_regr` | 1.63x | 396k | 0.695 | 6.19 | 8.91x |
| `wells_daae_c_model` | 1.61x | 17.6k | 0.243 | 2.58 | 10.6x |
| `s2_dirichlet` | 1.61x | 12.6k | 0.113 | 3.38 | 30x |
| `cm_betagate` | 1.6x | 11.8k | 0.431 | 3.71 | 8.62x |
| `ch14_m14_8` | 1.6x | 204k | 0.438 | 4.37 | 9.99x |
| `ch14_m14_1` | 1.59x | 37.6k | 0.172 | 6.71 | 39x |
| `wells_dae_inter_model` | 1.59x | 12.8k | 0.186 | 2.45 | 13.2x |
| `rstanarm_polr` | 1.59x | 15.2k | 0.0884 | 4.92 | 55.7x |
| `rstanarm_glmer_nb_count` | 1.58x | 221k | 1.45 | 17.7 | 12.2x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 1.58x | 5k | 0.0892 | 3.7 | 41.5x |
| `Rate_3_model` | 1.58x | 5.2k | 0.00759 | 1.28 | 169x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.58x | 42.6k | 0.597 | 9.46 | 15.8x |
| `sw_categorical` | 1.57x | 11k | 0.0197 | 3.17 | 161x |
| `cm_lnr` | 1.55x | 41.9k | 5.75 | 12.7 | 2.21x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.54x | 87.8k | 2.87 | 17.4 | 6.06x |
| `sw_skewnormal` | 1.53x | 15.5k | 0.034 | 2.85 | 83.8x |
| `stanguide_changepoint` | 1.53x | 7.05k | 1.18 | 3.9 | 3.32x |
| `i320_gp_expquad` | 1.52x | 52.4k | 0.531 | 7.37 | 13.9x |
| `bmgarch_ccc` † | 1.5x | 5k | 0.569 | 14.8 | 25.9x |
| `examplemodels_ssm` | 1.5x | 186k | 0.111 | 2.32 | 20.9x |
| `aalto_binom` | 1.48x | 5.11k | 0.0073 | 1.25 | 172x |
| `Rate_1_model` | 1.47x | 4.69k | 0.0072 | 1.25 | 174x |
| `sw_mv_rescor` | 1.46x | 13.3k | 0.0779 | 5.25 | 67.4x |
| `cm_rdm` | 1.46x | 67.7k | 11.2 | 20.1 | 1.8x |
| `hdbayes_lm_npp` | 1.45x | 88.7k | 0.155 | 6.48 | 41.9x |
| `ch14_m14_6` | 1.43x | 21.6k | 1.64 | 8.48 | 5.17x |
| `ch09_m9_5` | 1.43x | 398k | 0.093 | 1.57 | 16.9x |
| `aalto_bern` | 1.42x | 5.11k | 0.00771 | 1.44 | 187x |
| `ch14_m14_6x` | 1.42x | 21.6k | 1.66 | 8.5 | 5.12x |
| `Mb_model` | 1.41x | 11k | 0.425 | 2.83 | 6.66x |
| `s2_custom_vint` | 1.4x | 10.5k | 0.0538 | 2.41 | 44.9x |
| `ch11_m11_11` | 1.4x | 143k | 0.0787 | 2.67 | 34x |
| `ch12_m12_1` | 1.39x | 11.8k | 0.0205 | 2.21 | 108x |
| `sw_beta` | 1.38x | 8.99k | 0.0313 | 2.74 | 87.5x |
| `sw_gp` | 1.38x | 47.3k | 0.852 | 7.17 | 8.41x |
| `hbayesdm_gng_m4` | 1.37x | 67.7k | 19.1 | 33.2 | 1.74x |
| `i320_pois_trunc_ub` | 1.37x | 21.9k | 0.43 | 2.88 | 6.69x |
| `ch12_m12_2` | 1.36x | 64.2k | 0.0657 | 3.14 | 47.8x |
| `wells_dist100_model` | 1.35x | 11.5k | 0.158 | 2.19 | 13.9x |
| `hbayesdm_igt_pvl_delta` | 1.34x | 112k | 4.32 | 9.83 | 2.28x |
| `stanguide_ode_adjoint` | 1.34x | 23.4k | 4.69 | 9.6 | 2.05x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.34x | 334k | 41 | 61.1 | 1.49x |
| `nes_logit_model` | 1.34x | 17.8k | 0.0988 | 2.06 | 20.9x |
| `s2_beta_binomial` | 1.34x | 10.4k | 0.0516 | 2.6 | 50.5x |
| `aalto_binom2` | 1.33x | 7.7k | 0.00923 | 1.39 | 150x |
| `ch09_m9_4` | 1.32x | 1.55M | 0.366 | 1.92 | 5.24x |
| `stanguide_copula` | 1.32x | 13.5k | 0.264 | 4.19 | 15.9x |
| `Rate_4_model` | 1.32x | 8.3k | 0.00897 | 1.39 | 155x |
| `ch15_m15_7` | 1.32x | 28k | 0.28 | 7.08 | 25.3x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.31x | 5k | 1.44 | 7.02 | 4.87x |
| `hbayesdm_prl_rp` | 1.29x | 49.6k | 7.92 | 14 | 1.76x |
| `Rate_2_model` | 1.28x | 7.31k | 0.00893 | 1.42 | 159x |
| `bayesdfa_dfa_gp` † | 1.27x | 5k | 0.0789 | 31.7 | 402x |
| `nn_rbm1bJ10` | 1.23x | 2.03M | 325 | 405 | 1.25x |
| `i320_pois_trunc_both` | 1.22x | 21.9k | 0.595 | 3.28 | 5.51x |
| `cm_invgaussian` † | 1.13x | 5k | 0.53 | 4.42 | 8.35x |
| `sw_exgaussian` | 1.13x | 25.1k | 0.0492 | 2.8 | 56.9x |
| `examplemodels_sur` | 1.05x | 30.2k | 0.639 | 4.82 | 7.55x |
| `cm_ddm` † | 1.03x | 5k | 802 | 827 | 1.03x |
| `cm_betadiscrete` | 1x | 9.91k | 22.8 | 26.2 | 1.15x |
| `s2_wiener` | 0.991x | 14.7k | 0.37 | 2.85 | 7.71x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `2e8a294bd7f1d68b` (2026-12-14).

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
With loop vectorization on, the median model's gradient is 2.58x faster in Stanli than in CmdStan, against 2.83x for default CmdStan. The speedup changes by more than 10% on 135 of 362 models: it shrinks on 125 and grows on 10. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 28.1x | 6.98x |
| `sw_nonlinear` | 5.86x | 2.47x |
| `dogs` | 9x | 3.95x |
| `blr` | 2.04x | 0.957x |
| `ch14_m14_5` | 10.5x | 5.06x |
| `election88_full` | 5.54x | 2.69x |
| `s2_nl_noloop` | 4.63x | 2.25x |
| `logistic_regression_rhs` | 2.4x | 1.18x |
| `ch14_m14_4x` | 7.45x | 3.95x |
| `ch14_m14_4` | 7.41x | 3.93x |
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
CmdStan stanc and build times for 404 of 404 models were reused from the build cache and not remeasured.

Stanli timings in the loop-vectorization comparison are from the default run (363 of 404 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->404<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`5f0d612489535a772244884e6edaf6d9e043e565`<!--/gen-->; tracked differences and executable hashes in manifests |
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
