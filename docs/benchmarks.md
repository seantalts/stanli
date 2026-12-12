# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->402<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->2.69x<!--/gen--> faster** than CmdStan.
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->28x<!--/gen--> faster**, mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->397<!--/gen--> of the <!--gen:corpus_n_grad-->401<!--/gen--> models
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
| `ch12_m12_4` | 3.32e+03x | 18.6k | 0.0573 | 45 | 786x |
| `aalto_poisson_hurdle` | 229x | 6.92k | 0.0194 | 2.32 | 120x |
| `ch12_m12_3` | 105x | 10.8k | 0.012 | 1.6 | 133x |
| `ch12_m12_3_alt` | 98.2x | 11k | 0.0117 | 1.58 | 135x |
| `M0_model` | 83x | 7.46k | 0.0131 | 1.71 | 131x |
| `examplemodels_dlm_nile` | 77.5x | 10.1k | 0.0317 | 9.98 | 315x |
| `Mt_model` | 34.9x | 11k | 0.0178 | 2.68 | 151x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.2x | 19k | 3.28 | 95.9 | 29.2x |
| `s2_com_poisson` | 19.9x | 42.5k | 0.0781 | 3.7 | 47.4x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.8x | 28.5k | 13.4 | 262 | 19.5x |
| `radon_pooled` | 14.8x | 9.33k | 0.236 | 4.76 | 20.2x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 14x | 100k | 4.46 | 64.3 | 14.4x |
| `gpcm_latent_reg_irt` | 13.9x | 69k | 7.35 | 105 | 14.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 13.9x | 77.7k | 3.45 | 49.8 | 14.4x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 13.4x | 50.6k | 1.76 | 25.2 | 14.3x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 13.3x | 81.2k | 2.87 | 40 | 13.9x |
| `radon_county_intercept` | 13.1x | 62.8k | 2.21 | 30.7 | 13.9x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.8x | 52.9k | 1.92 | 26.1 | 13.6x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.6x | 102k | 3.66 | 48.5 | 13.2x |
| `grsm_latent_reg_irt` | 12.6x | 63.1k | 4.11 | 56.5 | 13.8x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.6x | 68.5k | 1.68 | 22.8 | 13.6x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.5x | 47.3k | 1.14 | 15.9 | 13.9x |
| `ch16_m16_1` | 10.9x | 301k | 0.779 | 10.4 | 13.3x |
| `arK` | 10.9x | 59.1k | 0.0769 | 2.54 | 33x |
| `s2_zi_asymlaplace` | 10.7x | 28.3k | 0.0234 | 2.54 | 109x |
| `sw_asymlaplace` | 10.2x | 23.4k | 0.0195 | 2.45 | 125x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 10.1x | 59.7k | 2.85 | 30.8 | 10.8x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.78x | 125k | 6.12 | 62.8 | 10.3x |
| `dogs` | 9.65x | 20.7k | 0.159 | 4.07 | 25.7x |
| `s2_custom_vreal` | 9.35x | 10.2k | 0.0122 | 2.34 | 192x |
| `rats_model` | 8.15x | 54.5k | 0.0464 | 2.14 | 46.2x |
| `examplemodels_arch1` | 8.07x | 13.8k | 0.0169 | 1.34 | 79.1x |
| `ctsem_ctsm_400` † | 7.75x | 5k | 13.6 | 201 | 14.8x |
| `ctsem_ctsm` | 7.72x | 1.08M | 295 | 2.38e+03 | 8.06x |
| `ch14_m14_5` | 7.72x | 12k | 0.0254 | 1.88 | 74x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.68x | 8.49k | 0.0103 | 2.54 | 246x |
| `nes` | 7.45x | 90.8k | 0.927 | 8.79 | 9.48x |
| `rbioacc_odetk` | 7.16x | 20.4k | 0.741 | 10.6 | 14.2x |
| `ch09_m5_8s` | 6.87x | 1.37M | 0.449 | 4.82 | 10.7x |
| `ch09_m5_8s2` | 6.7x | 1.11M | 0.38 | 4.25 | 11.2x |
| `ch14_m14_4x` | 6.64x | 9.05k | 0.017 | 1.77 | 104x |
| `ch14_m14_4` | 6.57x | 9.05k | 0.0172 | 1.76 | 102x |
| `i319_pois_re` | 6.53x | 192k | 0.211 | 4.95 | 23.5x |
| `logearn_interaction` | 6.44x | 322k | 1.38 | 10.6 | 7.7x |
| `logearn_interaction_z` | 6.37x | 22k | 0.103 | 2.52 | 24.5x |
| `kidscore_interaction_z` | 6.34x | 24k | 0.0446 | 2.09 | 46.8x |
| `Survey_model` | 6.28x | 11.1k | 0.131 | 2.66 | 20.4x |
| `kidscore_interaction_c` | 6.23x | 15.2k | 0.0316 | 1.94 | 61.4x |
| `kidscore_interaction` | 6.22x | 178k | 0.281 | 3.5 | 12.4x |
| `kidscore_mom_work` | 6.14x | 40.5k | 0.0703 | 2.08 | 29.6x |
| `kidscore_interaction_c2` | 6.14x | 17.7k | 0.0348 | 1.95 | 56x |
| `logearn_height_male` | 6.01x | 189k | 0.623 | 5.37 | 8.61x |
| `logearn_logheight_male` | 5.85x | 715k | 2.37 | 15.4 | 6.52x |
| `sw_nonlinear` | 5.79x | 10.9k | 0.0145 | 2.74 | 189x |
| `walker_rw1_model_naive` | 5.76x | 453k | 1.39 | 11.3 | 8.15x |
| `sw_weights` | 5.74x | 9.98k | 0.0135 | 2.33 | 173x |
| `dogs_hierarchical` | 5.72x | 9.37k | 0.0846 | 2.04 | 24.1x |
| `s2_mm` | 5.63x | 26.6k | 0.0219 | 3.57 | 163x |
| `sw_re_pois` | 5.59x | 30k | 0.0198 | 3.4 | 172x |
| `mlumr_survival_relaxed` | 5.58x | 96.9k | 2.46 | 19 | 7.73x |
| `s2_mm_weights` | 5.51x | 27.8k | 0.0225 | 3.57 | 159x |
| `s2_car_icar` | 5.39x | 1.7M | 0.561 | 6.21 | 11.1x |
| `i319_gauss_re` | 5.36x | 41.3k | 0.0471 | 3.95 | 83.8x |
| `ch12_m12_7` | 5.34x | 48.6k | 24.8 | 135 | 5.43x |
| `kidscore_momhsiq` | 5.32x | 90.5k | 0.117 | 2.32 | 19.8x |
| `s2_gp_approx` | 5.3x | 34k | 0.0265 | 4.15 | 157x |
| `hbayesdm_dd_hyperbolic` | 5.29x | 54.2k | 2.32 | 15.3 | 6.58x |
| `s2_multinomial` | 5.27x | 12.9k | 0.0381 | 3.03 | 79.4x |
| `ch12_m12_5` | 5.25x | 37.4k | 19.8 | 106 | 5.37x |
| `s2_logistic_normal` | 5.11x | 13.6k | 0.0685 | 5.57 | 81.4x |
| `examplemodels_ms` | 5.11x | 27.4k | 15.2 | 79.1 | 5.2x |
| `logmesquite_logvas` | 5.1x | 92.3k | 0.0441 | 2.36 | 53.4x |
| `logmesquite` | 5.07x | 56.4k | 0.0305 | 2.02 | 66.2x |
| `i319_pois_re2` | 5.05x | 173k | 0.407 | 6.01 | 14.8x |
| `s2_car_esicar` | 5.04x | 28.9k | 0.0238 | 3.4 | 143x |
| `sw_acat` | 5.03x | 12.2k | 0.381 | 4.57 | 12x |
| `s2_invgaussian` | 5.03x | 16.3k | 0.016 | 2.55 | 160x |
| `election88_full` | 5.02x | 429k | 83.4 | 422 | 5.06x |
| `mesquite` | 5x | 160k | 0.0704 | 2.18 | 30.9x |
| `hdbayes_pwe_npp` | 4.99x | 28.1k | 0.0636 | 3.78 | 59.5x |
| `multinma_ndmm_mspline` | 4.93x | 35.4k | 0.259 | 27.7 | 107x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 4.86x | 1.03M | 4.68 | 26.4 | 5.64x |
| `logmesquite_logvash` | 4.84x | 93.7k | 0.0412 | 2.3 | 55.8x |
| `ch15_m15_1` | 4.81x | 30.7k | 0.0194 | 2.21 | 114x |
| `logearn_height` | 4.8x | 138k | 0.325 | 3.13 | 9.63x |
| `ch13_m13_7nc` | 4.76x | 7.88k | 0.00775 | 1.21 | 156x |
| `sw_re_gauss` | 4.75x | 29.1k | 0.0205 | 3.46 | 169x |
| `earn_height` | 4.71x | 150k | 0.352 | 3.34 | 9.48x |
| `log10earn_height` | 4.69x | 143k | 0.335 | 3.14 | 9.38x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 4.63x | 23.8k | 0.0945 | 2.62 | 27.8x |
| `s2_s_cc` | 4.58x | 30.5k | 0.0204 | 3.19 | 156x |
| `sw_spline_s` | 4.53x | 37.6k | 0.0263 | 3.36 | 128x |
| `s2_gp_by_approx` | 4.52x | 37.2k | 0.0419 | 5.02 | 120x |
| `s2_index_mi` | 4.51x | 18.6k | 0.0191 | 3.09 | 162x |
| `ch15_m15_2` | 4.46x | 32.4k | 0.0264 | 2.49 | 94.3x |
| `s2_rate` | 4.45x | 7.8k | 0.012 | 2.46 | 205x |
| `s2_gr_by` | 4.45x | 33.2k | 0.0238 | 3.85 | 162x |
| `logmesquite_logva` | 4.43x | 58.7k | 0.0231 | 2.02 | 87.5x |
| `sw_mono` | 4.42x | 20.4k | 0.0224 | 2.85 | 127x |
| `sw_hurdle_lognormal` | 4.4x | 12.5k | 0.0197 | 2.42 | 123x |
| `kidscore_momiq` | 4.4x | 60.1k | 0.0597 | 1.86 | 31.1x |
| `s2_mo_simo_prior` | 4.39x | 21.3k | 0.0235 | 2.88 | 123x |
| `kidscore_momhs` | 4.39x | 24.8k | 0.0292 | 1.73 | 59.3x |
| `sesame_one_pred_a` | 4.29x | 15.5k | 0.0167 | 1.62 | 96.7x |
| `s2_car` | 4.29x | 30.6k | 0.0268 | 3.28 | 122x |
| `s2_cumulative_cauchit` | 4.28x | 20.7k | 0.029 | 2.56 | 88.5x |
| `s2_nl_noloop` | 4.22x | 52.6k | 0.0346 | 2.87 | 83x |
| `s2_dist_sigma_re` | 4.21x | 29.4k | 0.0285 | 3.83 | 134x |
| `ldaK2` | 4.2x | 19.8k | 0.55 | 4.84 | 8.79x |
| `multi_occupancy` | 4.18x | 98.9k | 1.55 | 11.3 | 7.31x |
| `s2_gev` | 4.17x | 12.2k | 0.0274 | 2.68 | 97.8x |
| `nn_rbm1bJ100` † | 4.16x | 5k | 594 | 2.49e+03 | 4.19x |
| `oncobayes2_blrm_exnex_sa` | 4.15x | 25.3k | 0.066 | 12.5 | 190x |
| `sw_acat_cs` | 4.13x | 18.3k | 0.823 | 7.21 | 8.76x |
| `i319_pois_fixed` | 4.13x | 24k | 0.0257 | 2.16 | 84.1x |
| `ch15_m15_5` | 4.1x | 21.5k | 0.016 | 2.23 | 139x |
| `dogs_log` | 4.1x | 12.1k | 0.147 | 2.74 | 18.6x |
| `Mth_model` | 4.01x | 33.9k | 0.883 | 6.88 | 7.79x |
| `sw_me` | 3.99x | 57.9k | 0.0407 | 3.07 | 75.5x |
| `sw_dist_sigma` | 3.98x | 10.7k | 0.016 | 2.68 | 167x |
| `sw_mixture` | 3.97x | 303k | 0.534 | 5.73 | 10.7x |
| `kilpisjarvi` | 3.96x | 1.12M | 0.209 | 2.36 | 11.3x |
| `sw_binomial` | 3.96x | 7.52k | 0.0146 | 2.42 | 166x |
| `sw_lognormal` | 3.96x | 8.28k | 0.0127 | 2.55 | 200x |
| `ch12_m12_6` | 3.93x | 111k | 81.7 | 324 | 3.97x |
| `ch15_m15_8` | 3.89x | 10.7k | 0.0343 | 1.85 | 53.7x |
| `sw_re_bern` | 3.89x | 27.4k | 0.0213 | 3.54 | 166x |
| `ch15_m15_9` | 3.85x | 11.3k | 0.0365 | 2.02 | 55.2x |
| `sw_spline_t2` | 3.82x | 38.1k | 0.0418 | 3.89 | 93x |
| `s2_s_by` | 3.8x | 70.7k | 0.105 | 5.1 | 48.5x |
| `GLMM1_model` | 3.76x | 32.8k | 0.31 | 3.35 | 10.8x |
| `s2_me2_nomecor` | 3.73x | 50.4k | 0.0569 | 3.41 | 60x |
| `s2_cox_cens` | 3.72x | 22.1k | 0.0305 | 4.03 | 132x |
| `logmesquite_logvolume` | 3.71x | 12.4k | 0.00984 | 1.8 | 183x |
| `s2_nlf` | 3.7x | 9.42k | 0.0168 | 2.82 | 168x |
| `s2_t2_by` | 3.58x | 36.4k | 0.0642 | 4.9 | 76.4x |
| `s2_mixture_theta` | 3.58x | 80.4k | 0.21 | 4.08 | 19.4x |
| `s2_mmc` | 3.56x | 35.4k | 0.0502 | 6.07 | 121x |
| `ch09_mp` | 3.56x | 38.9k | 0.00819 | 1.16 | 142x |
| `sw_hurdle_pois` | 3.56x | 10.4k | 0.023 | 2.22 | 96.2x |
| `Mtbh_model` | 3.54x | 34.3k | 0.462 | 5.83 | 12.6x |
| `radon_county` | 3.52x | 48.8k | 1.19 | 6.04 | 5.07x |
| `i320_mi_nhanes` | 3.51x | 312k | 0.184 | 4.16 | 22.7x |
| `dogs_nonhierarchical` | 3.51x | 56.4k | 0.73 | 8.9 | 12.2x |
| `rstanarm_glm_gaussian` | 3.47x | 14.9k | 0.0822 | 23.6 | 287x |
| `sw_se` | 3.46x | 7.2k | 0.0117 | 2.33 | 199x |
| `s2_gr_student` | 3.44x | 52.2k | 0.0414 | 4.14 | 100x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 3.43x | 1.45M | 2.56 | 11.3 | 4.43x |
| `bayesdfa_dfa` | 3.42x | 171k | 0.218 | 32.2 | 148x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> † | 3.37x | 5k | 0.0463 | 4.21 | 91x |
| `cm_exgaussian` | 3.36x | 14k | 0.173 | 3.26 | 18.8x |
| `ch15_m15_6` | 3.35x | 15.6k | 0.0121 | 1.92 | 159x |
| `i319_negbin_re` | 3.34x | 66.7k | 0.275 | 4.82 | 17.5x |
| `hmm_drive_1` | 3.34x | 39.6k | 1.87 | 10.1 | 5.39x |
| `s2_mv_shared_re` | 3.31x | 36.8k | 0.0492 | 6.17 | 125x |
| `sw_zi_binomial` | 3.29x | 10.2k | 0.023 | 2.24 | 97.5x |
| `s2_sar` | 3.28x | 10.9k | 0.0404 | 3.01 | 74.4x |
| `examplemodels_kidney` | 3.26x | 183k | 0.558 | 4.65 | 8.33x |
| `sw_zi_poisson` | 3.24x | 11.5k | 0.0199 | 2.2 | 110x |
| `s2_cox` | 3.21x | 30.6k | 0.0336 | 3.08 | 91.7x |
| `s2_sar_error` | 3.2x | 11.4k | 0.0431 | 3.06 | 71.1x |
| `sw_re_negbin` | 3.19x | 30.3k | 0.0379 | 3.68 | 97x |
| `cm_bisa` | 3.19x | 27.9k | 0.434 | 4.46 | 10.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 3.18x | 34.3k | 0.253 | 13.1 | 51.6x |
| `sw_cumulative` | 3.18x | 9.89k | 0.0786 | 2.82 | 35.9x |
| `ch09_m9_1` | 3.17x | 11.3k | 0.0171 | 2.04 | 119x |
| `bym2_offset_only` | 3.14x | 202k | 7.03 | 25.3 | 3.6x |
| `s2_hurdle_cumulative` | 3.14x | 11.2k | 0.0387 | 3.06 | 79.3x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.13x | 163k | 14.9 | 66.7 | 4.48x |
| `ch09_m9_1_chains4` | 3.12x | 11.3k | 0.0174 | 2.04 | 117x |
| `sw_student` | 3.12x | 12.7k | 0.0164 | 2.71 | 165x |
| `ldaK5` † | 3.12x | 5k | 9.96 | 33.4 | 3.35x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.11x | 192k | 17.6 | 75.2 | 4.27x |
| `s2_cumulative_probit` | 3.1x | 13.7k | 0.0326 | 2.63 | 80.6x |
| `hmm_example` | 3.1x | 25.1k | 0.239 | 3.86 | 16.2x |
| `seeds_centered_model` | 3.09x | 41.5k | 0.0327 | 2.76 | 84.3x |
| `sw_re_slope` | 3.06x | 53.4k | 0.0535 | 5.88 | 110x |
| `ch13_m13_4nc` | 3.04x | 75.5k | 0.602 | 4.1 | 6.81x |
| `i320_gp_matern32` | 3.01x | 133k | 1.31 | 10.4 | 7.92x |
| `sw_ar` | 3.01x | 10.4k | 0.0212 | 3.13 | 148x |
| `aalto_lin` | 2.99x | 18.2k | 0.0105 | 2.04 | 194x |
| `aalto_lin_std` | 2.99x | 11k | 0.00986 | 2.28 | 231x |
| `cm_exwald` | 2.98x | 68k | 3.1 | 12.5 | 4.02x |
| `accel_gp` | 2.96x | 1.5M | 4.75 | 18.8 | 3.94x |
| `sw_poisson` | 2.95x | 9.85k | 0.0116 | 1.91 | 165x |
| `ch14_m14_10` | 2.94x | 11.2k | 1.81 | 8.49 | 4.7x |
| <code>eight_schools_</code><br><code>noncentered</code> | 2.91x | 17.3k | 0.0108 | 2.27 | 210x |
| `hmm_drive_0` | 2.9x | 24.5k | 1.24 | 7.5 | 6.03x |
| `sw_hurdle_gamma` | 2.82x | 13.3k | 0.028 | 2.42 | 86.3x |
| `ch14_m14_9` | 2.81x | 12.5k | 2.08 | 8.99 | 4.32x |
| `hierarchical_gp` | 2.81x | 352k | 5.59 | 24.4 | 4.36x |
| `ch13_m13_7` | 2.8x | 19.9k | 0.00884 | 1.18 | 133x |
| `soil_incubation` | 2.8x | 203k | 3.54 | 12.1 | 3.43x |
| `aalto_grp_prior_mean` | 2.8x | 19.3k | 0.0114 | 2.14 | 187x |
| `s2_categorical_re` | 2.78x | 34.6k | 0.107 | 4.63 | 43.2x |
| `bmgarch_bekk_arma` † | 2.77x | 5k | 0.867 | 17.6 | 20.3x |
| `stanguide_cjs_history` | 2.72x | 60.8k | 0.0193 | 1.86 | 96.8x |
| `rstanarm_glmer_bernoulli` | 2.71x | 57.3k | 0.426 | 15.4 | 36.2x |
| `accel_splines` | 2.7x | 1.86M | 6.77 | 21.9 | 3.24x |
| `hmm_gaussian` | 2.7x | 63.9k | 6.9 | 22.5 | 3.26x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.69x | 47.5k | 4.84 | 16.7 | 3.44x |
| `pilots` | 2.69x | 551k | 0.207 | 2.7 | 13x |
| `diamonds` | 2.68x | 1.51M | 18.9 | 53 | 2.8x |
| `sw_arma` | 2.64x | 42.2k | 0.0787 | 3.37 | 42.8x |
| `ch16_m16_4` | 2.64x | 35.3k | 0.0845 | 2.04 | 24.1x |
| `ch14_m14_11` | 2.64x | 12.7k | 3.31 | 11.9 | 3.6x |
| `ctsem_ctsm_post4_100` | 2.63x | 616k | 1.04e+04 | 2.75e+04 | 2.64x |
| `seeds_model` | 2.63x | 38.4k | 0.0303 | 2.5 | 82.5x |
| `lotka_volterra` | 2.63x | 75.1k | 1.78 | 7.81 | 4.4x |
| `walker_rw1_model` | 2.6x | 16.9k | 0.59 | 6.04 | 10.2x |
| `GLMM_Poisson_model` | 2.6x | 75.6k | 0.059 | 3.02 | 51.3x |
| `ch14_m14_3` | 2.59x | 65.2k | 0.565 | 6.7 | 11.8x |
| `blr` | 2.58x | 32.4k | 0.0207 | 2.14 | 103x |
| `cm_logstudent` | 2.57x | 2.02M | 21 | 56.7 | 2.7x |
| `seeds_stanified_model` | 2.57x | 42.2k | 0.0317 | 2.41 | 76x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.57x | 99.2k | 0.889 | 4.67 | 5.25x |
| `ch09_m9_4` | 2.56x | 1.55M | 0.199 | 1.93 | 9.7x |
| `s2_me2` | 2.56x | 71.6k | 0.131 | 5.99 | 45.8x |
| `sw_gamma` | 2.56x | 9.45k | 0.0163 | 2.6 | 159x |
| `covid19imperial_v2` | 2.54x | 473k | 68.9 | 182 | 2.65x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 2.53x | 887k | 2.74 | 9.93 | 3.62x |
| `aalto_grp_aov` | 2.53x | 12.5k | 0.00945 | 2.03 | 215x |
| `ch09_m9_5` | 2.52x | 398k | 0.0584 | 1.57 | 26.9x |
| `i319_negbin_fixed` | 2.52x | 19.4k | 0.0825 | 2.59 | 31.4x |
| <code>examplemodels_radon_</code><br><code>group</code> | 2.51x | 244k | 0.687 | 4.35 | 6.33x |
| `covid19imperial_v3` | 2.5x | 473k | 69.4 | 181 | 2.6x |
| `cm_geg` | 2.5x | 54k | 1.45 | 6.54 | 4.5x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.49x | 33.5k | 0.954 | 14.7 | 15.4x |
| `ch09_m9_3` | 2.48x | 10.8k | 0.00835 | 1.41 | 169x |
| `eight_schools_centered` | 2.48x | 32.4k | 0.0123 | 1.92 | 157x |
| `sw_ma` | 2.47x | 11.1k | 0.0241 | 3.14 | 130x |
| `ch09_m9_2` | 2.47x | 46.7k | 0.0106 | 1.41 | 133x |
| `sir` | 2.47x | 127k | 13.6 | 36.8 | 2.7x |
| `cm_logweibull` | 2.46x | 90.4k | 1.37 | 6.45 | 4.69x |
| `lsat_model` | 2.45x | 40.8k | 1.64 | 6.55 | 4.01x |
| `aalto_grp_prior_mean_var` | 2.45x | 59.3k | 0.0276 | 3.03 | 110x |
| `s2_zoi_beta` | 2.44x | 12.1k | 0.0436 | 2.57 | 59x |
| `examplemodels_stagnant2` | 2.43x | 56.7k | 0.0289 | 2.05 | 71.2x |
| `GLM_Poisson_model` | 2.42x | 29.5k | 0.0221 | 2.31 | 104x |
| `sw_cratio_cs` | 2.41x | 13.7k | 0.6 | 5.03 | 8.39x |
| `cm_loggamma` | 2.4x | 226k | 5.34 | 16.1 | 3.02x |
| `losscurve_sislob` | 2.4x | 21.3k | 0.0356 | 3.18 | 89.2x |
| `s2_zi_beta` | 2.4x | 10.2k | 0.0376 | 2.53 | 67.2x |
| `i320_sratio_cs` | 2.39x | 20.4k | 0.894 | 5.98 | 6.7x |
| `sw_negbinomial` | 2.39x | 1.49M | 0.949 | 4.45 | 4.69x |
| `normal_mixture` | 2.38x | 7.96k | 0.298 | 2.03 | 6.83x |
| `sw_mi` | 2.36x | 15.1k | 0.0176 | 2.72 | 155x |
| `logistic_regression_rhs` | 2.35x | 137k | 6.21 | 18.3 | 2.94x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 2.33x | 63.3k | 2.8 | 13.8 | 4.93x |
| `irt_2pl` | 2.33x | 61.4k | 0.957 | 5.18 | 5.41x |
| `ch15_m15_3` | 2.32x | 7.74k | 0.107 | 1.76 | 16.4x |
| `hier_2pl` | 2.32x | 59.4k | 11.3 | 32.8 | 2.89x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.3x | 27.3k | 0.0547 | 2.36 | 43.1x |
| `GLM_Binomial_model` | 2.27x | 13.3k | 0.0173 | 2.3 | 133x |
| `ch15_m15_4` | 2.24x | 8.81k | 0.104 | 1.74 | 16.8x |
| `low_dim_gauss_mix` | 2.24x | 14k | 0.677 | 3.52 | 5.2x |
| `Mh_model` | 2.23x | 53.8k | 0.954 | 4.37 | 4.58x |
| `ch11_m11_5` | 2.23x | 29.3k | 0.206 | 2.49 | 12.1x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 2.22x | 44.4k | 2.1 | 6.53 | 3.11x |
| `i320_sratio_plain` | 2.22x | 15.4k | 0.517 | 3.73 | 7.22x |
| `garch11` | 2.2x | 23.3k | 0.0989 | 2.08 | 21.1x |
| `sw_sratio` | 2.2x | 10.4k | 0.356 | 3.21 | 9.03x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.2x | 27.9k | 0.192 | 3.84 | 20x |
| `examplemodels_mr_ss` | 2.19x | 9.59k | 2.63 | 7.88 | 3x |
| `aalto_lin_std_t` | 2.19x | 13k | 0.012 | 2.53 | 211x |
| `dugongs_model` | 2.19x | 33.4k | 0.0244 | 2.01 | 82.5x |
| `sw_cratio` | 2.17x | 10.4k | 0.355 | 3.18 | 8.95x |
| `ch13_m13_6` | 2.16x | 36.1k | 0.265 | 2.95 | 11.2x |
| `ch13_m13_4` | 2.15x | 34.4k | 0.253 | 2.93 | 11.6x |
| `2pl_latent_reg_irt` | 2.13x | 51.2k | 3.52 | 12.8 | 3.63x |
| `cm_lba2` | 2.13x | 140k | 9.8 | 24.7 | 2.52x |
| `s2_frechet` | 2.12x | 33.2k | 0.0575 | 2.9 | 50.5x |
| `iohmm_reg` | 2.12x | 462k | 77.5 | 169 | 2.19x |
| `prophet` | 2.12x | 1.66M | 59.8 | 131 | 2.19x |
| `aalto_binomb` | 2.12x | 5.61k | 0.00761 | 1.28 | 168x |
| `sw_mv_norescor` | 2.1x | 11.6k | 0.0156 | 2.3 | 148x |
| `ch13_m13_4b` | 2.1x | 34.4k | 0.252 | 2.8 | 11.1x |
| `cm_lognormal` | 2.08x | 68k | 2.58 | 8.68 | 3.36x |
| `s2_shifted_lognormal` | 2.08x | 15.1k | 0.0218 | 2.79 | 128x |
| `cm_invgaussian` † | 2.07x | 5k | 0.312 | 4.44 | 14.2x |
| `bones_model` | 2.07x | 14.7k | 0.395 | 3.29 | 8.33x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> † | 2.07x | 5k | 0.0741 | 3.7 | 49.9x |
| `one_comp_mm_elim_abs` | 2.06x | 18.9k | 4.44 | 11.3 | 2.54x |
| `s2_discrete_weibull` | 2.04x | 31.8k | 0.0722 | 2.41 | 33.4x |
| `s2_mi_lognormal` | 2.04x | 14.8k | 0.0253 | 3.47 | 138x |
| `cm_gamma` | 2.04x | 2.01M | 35.2 | 74.8 | 2.13x |
| `s2_threading` | 2.02x | 11.8k | 0.0133 | 2.22 | 167x |
| `cm_lnr_bench` | 2.02x | 40.1k | 8.35 | 20.8 | 2.49x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.02x | 51k | 0.043 | 2.82 | 65.5x |
| `cm_choco` | 2.02x | 15.1k | 0.595 | 4.81 | 8.1x |
| `s2_mv_subset` | 2.01x | 12.1k | 0.0159 | 2.31 | 145x |
| `sw_cens` | 2.01x | 10.8k | 0.0236 | 3.18 | 134x |
| `kronecker_gp` | 2x | 2M | 234 | 479 | 2.04x |
| `sw_weibull` | 1.99x | 10.3k | 0.0248 | 2.76 | 111x |
| `sw_vonmises` | 1.97x | 730k | 0.585 | 3.65 | 6.24x |
| `ch13_m13_5` | 1.97x | 18.9k | 0.125 | 2.45 | 19.6x |
| `ch11_m11_4` | 1.96x | 16.5k | 0.108 | 2.17 | 20x |
| `ch14_m14_7` | 1.95x | 143k | 2.52 | 13.4 | 5.34x |
| `wells_dist` | 1.94x | 26.5k | 0.597 | 2.86 | 4.79x |
| `normal_mixture_k` | 1.94x | 243k | 49.9 | 99.1 | 1.99x |
| `cm_lba1` | 1.94x | 145k | 6.88 | 16.8 | 2.45x |
| `surgical_model` | 1.91x | 22.2k | 0.0174 | 2.23 | 128x |
| `s2_gp_by_gr` | 1.91x | 59.6k | 0.347 | 8.68 | 25.1x |
| `sw_gaussian` | 1.87x | 10.9k | 0.0124 | 2.11 | 170x |
| `s2_hurdle_negbin` | 1.87x | 15.2k | 0.0725 | 2.4 | 33x |
| `s2_cumulative_cloglog` | 1.86x | 20.3k | 0.0459 | 2.53 | 55.1x |
| `arma11` | 1.85x | 11.2k | 0.0435 | 1.97 | 45.2x |
| `s2_fcor` | 1.85x | 9.87k | 0.0828 | 3.93 | 47.5x |
| `cm_weibull` | 1.84x | 2.03M | 35.6 | 68.3 | 1.92x |
| `aalto_gpareto` | 1.83x | 9.37k | 0.012 | 1.81 | 151x |
| `wells_interaction_model` | 1.82x | 32.1k | 0.395 | 2.74 | 6.93x |
| `wells_dae_model` | 1.82x | 24.2k | 0.302 | 2.58 | 8.53x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.82x | 11.2k | 0.144 | 2.38 | 16.5x |
| `sw_bernoulli` | 1.81x | 8.63k | 0.0119 | 2.07 | 174x |
| `cm_invgamma` | 1.8x | 79k | 1.55 | 5.9 | 3.81x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 1.8x | 21.6k | 2.7 | 7.32 | 2.72x |
| `extra_hurdle_poisson` | 1.78x | 8.4k | 0.0115 | 1.47 | 127x |
| `s2_cens_interval` | 1.75x | 8.94k | 0.0258 | 2.61 | 101x |
| `Rate_5_model` | 1.74x | 5.33k | 0.00829 | 1.38 | 167x |
| `wells_dae_c_model` | 1.74x | 16.5k | 0.207 | 2.53 | 12.2x |
| `ch14_m14_8nc` | 1.73x | 263k | 0.577 | 5.99 | 10.4x |
| `s2_beta_binomial` | 1.73x | 10.4k | 0.0433 | 2.6 | 60.1x |
| `s2_cosy` | 1.72x | 14.7k | 0.0657 | 5.53 | 84.2x |
| `wells_dist100ars_model` | 1.72x | 19.1k | 0.231 | 2.42 | 10.5x |
| `beeguts_guts_sd` | 1.69x | 18.9k | 11.3 | 23.9 | 2.11x |
| `s2_custom_vint` | 1.68x | 10.5k | 0.0474 | 2.41 | 50.9x |
| `s2_unstr` | 1.66x | 46.4k | 0.197 | 6.77 | 34.3x |
| `rstanarm_polr` | 1.66x | 15.2k | 0.0879 | 4.93 | 56.1x |
| `s2_ar_cov` | 1.64x | 11.2k | 0.0595 | 6.2 | 104x |
| `ch11_m11_10` | 1.63x | 10.7k | 0.0114 | 2.24 | 196x |
| `gp_pois_regr` | 1.63x | 396k | 0.708 | 6.21 | 8.77x |
| `cm_lnr` | 1.63x | 41.9k | 5.53 | 12.8 | 2.31x |
| `wells_daae_c_model` | 1.62x | 17.6k | 0.255 | 2.6 | 10.2x |
| `sw_cumulative_cs` | 1.62x | 22.3k | 0.879 | 5.03 | 5.72x |
| `gp_regr` | 1.62x | 8.82k | 0.0279 | 4.79 | 172x |
| `s2_dirichlet` | 1.62x | 12.6k | 0.114 | 3.38 | 29.5x |
| `hbayesdm_gng_m4` | 1.61x | 67.7k | 16.4 | 33.7 | 2.06x |
| `stanguide_changepoint` | 1.6x | 7.05k | 1.15 | 3.96 | 3.45x |
| `cm_invweibull` | 1.58x | 87.1k | 2.05 | 6.35 | 3.1x |
| `wells_dae_inter_model` | 1.58x | 12.8k | 0.196 | 2.46 | 12.6x |
| `examplemodels_ssm` | 1.58x | 186k | 0.108 | 2.32 | 21.5x |
| `sw_categorical` | 1.58x | 11k | 0.0196 | 3.17 | 161x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> † | 1.58x | 5k | 1.26 | 7.06 | 5.6x |
| `cm_betagate` | 1.57x | 11.8k | 0.436 | 3.72 | 8.53x |
| `cm_rdm` | 1.57x | 67.7k | 10.7 | 20.3 | 1.91x |
| `ch14_m14_8` | 1.57x | 204k | 0.457 | 4.39 | 9.61x |
| `ch14_m14_2` | 1.56x | 135k | 2.09 | 9.88 | 4.73x |
| `Rate_3_model` | 1.56x | 5.2k | 0.00802 | 1.28 | 160x |
| `i320_gp_expquad` | 1.55x | 52.4k | 0.523 | 7.38 | 14.1x |
| `sw_skewnormal` | 1.54x | 15.5k | 0.0345 | 2.85 | 82.6x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 1.53x | 87.8k | 2.91 | 17.5 | 6.01x |
| `ch14_m14_1` | 1.51x | 37.6k | 0.184 | 6.72 | 36.6x |
| `Rate_1_model` | 1.5x | 4.69k | 0.00767 | 1.25 | 164x |
| `rstanarm_glmer_nb_count` | 1.48x | 221k | 1.61 | 17.7 | 11x |
| `sw_zi_negbin` | 1.46x | 20.5k | 0.0742 | 2.38 | 32x |
| `aalto_binom` | 1.46x | 5.11k | 0.00787 | 1.25 | 159x |
| `ch11_m11_8` | 1.46x | 50.9k | 0.0278 | 1.89 | 68x |
| `ch14_m14_6x` | 1.44x | 21.6k | 1.67 | 8.56 | 5.13x |
| `ch14_m14_6` | 1.44x | 21.6k | 1.67 | 8.54 | 5.11x |
| `multinma_smoking_re` | 1.43x | 120k | 0.292 | 16.5 | 56.4x |
| `ch11_m11_6` | 1.42x | 16.7k | 0.0195 | 1.98 | 101x |
| `hbayesdm_igt_pvl_delta` | 1.41x | 112k | 4.22 | 9.94 | 2.36x |
| `aalto_bern` | 1.39x | 5.11k | 0.00845 | 1.44 | 170x |
| `s2_weights_trunc` | 1.38x | 25.1k | 0.139 | 2.65 | 19.1x |
| `i320_pois_trunc_ub` | 1.37x | 21.9k | 0.435 | 2.89 | 6.65x |
| `sw_gp` | 1.37x | 47.3k | 0.881 | 7.19 | 8.16x |
| `sw_mv_rescor` | 1.37x | 13.3k | 0.0808 | 5.25 | 65x |
| `Rate_4_model` | 1.37x | 8.3k | 0.00892 | 1.39 | 156x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 1.37x | 334k | 40.8 | 61.7 | 1.51x |
| `Mb_model` | 1.36x | 11k | 0.449 | 2.84 | 6.32x |
| `sw_beta` | 1.35x | 8.99k | 0.0317 | 2.74 | 86.4x |
| `ch13_m13_2` | 1.35x | 22.9k | 0.0326 | 2.11 | 64.7x |
| `ch12_m12_1` | 1.35x | 11.8k | 0.021 | 2.21 | 105x |
| `sw_trunc` | 1.34x | 27.2k | 0.147 | 2.6 | 17.7x |
| `bmgarch_ccc` † | 1.34x | 5k | 0.65 | 14.8 | 22.8x |
| `hbayesdm_prl_rp` | 1.33x | 49.6k | 7.83 | 14 | 1.79x |
| `ch11_m11_11` | 1.32x | 143k | 0.0816 | 2.68 | 32.8x |
| `wells_dist100_model` | 1.32x | 11.5k | 0.174 | 2.2 | 12.7x |
| `ch11_m11_7` | 1.32x | 7.03k | 0.0105 | 1.77 | 169x |
| `stanguide_ode_adjoint` | 1.31x | 23.4k | 5.02 | 9.94 | 1.98x |
| `s2_mi_trunc_lb` | 1.3x | 37.9k | 0.169 | 3.52 | 20.8x |
| `ch15_m15_7` | 1.3x | 28k | 0.294 | 7.09 | 24.1x |
| `ch13_m13_3` | 1.29x | 27.8k | 0.043 | 2.02 | 46.9x |
| `bayesdfa_dfa_gp` † | 1.29x | 5k | 0.0845 | 31.7 | 375x |
| `nes_logit_model` | 1.29x | 17.8k | 0.104 | 2.06 | 19.8x |
| `Rate_2_model` | 1.29x | 7.31k | 0.00935 | 1.42 | 152x |
| `hdbayes_lm_npp` | 1.29x | 88.7k | 0.177 | 6.49 | 36.7x |
| `ch13_m13_1` | 1.28x | 18.5k | 0.0265 | 1.93 | 72.6x |
| `stanguide_copula` | 1.26x | 13.5k | 0.287 | 4.2 | 14.7x |
| `aalto_binom2` | 1.26x | 7.7k | 0.00915 | 1.39 | 151x |
| `nn_rbm1bJ10` | 1.23x | 2.03M | 334 | 414 | 1.24x |
| `i320_pois_trunc_both` | 1.2x | 21.9k | 0.608 | 3.27 | 5.39x |
| `ch12_m12_2` | 1.18x | 64.2k | 0.0737 | 3.14 | 42.6x |
| `sw_exgaussian` | 1.13x | 25.1k | 0.0516 | 2.8 | 54.3x |
| `examplemodels_sur` | 1.07x | 30.2k | 0.645 | 4.84 | 7.5x |
| `cm_ddm` † | 1.03x | 5k | 832 | 863 | 1.04x |
| `cm_betadiscrete` | 1x | 9.91k | 23.2 | 26.6 | 1.14x |
| `s2_wiener` | 0.979x | 14.7k | 0.38 | 2.86 | 7.52x |
| `ch11_m11_9` | 0.478x | 5.08k | 0.00854 | 1.49 | 174x |
| `ch11_m_pois` | 0.424x | 6.85k | 0.00989 | 1.4 | 141x |
| `aalto_poisson_simple` | 0.199x | 5.02k | 0.0312 | 1.56 | 50x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `550da35dfac9fc6c` (2026-12-11).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Fails the numerical check

These models are left out of every speedup on this page. The limit is 1e-9 scaled error unless the model has its own limit ([details](#numerical-gate)).

- `epinow2_estimate_secondary`: point 3: density/gradient mismatch: scaled error 5.23e-08 > 1e-09
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 2.46x faster in Stanli than in CmdStan, against 2.78x for default CmdStan. The speedup changes by more than 10% on 149 of 361 models: it shrinks on 141 and grows on 8. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 14.8x | 3.57x |
| `sw_nonlinear` | 5.79x | 2.36x |
| `dogs` | 9.65x | 4.17x |
| `blr` | 2.58x | 1.19x |
| `s2_nl_noloop` | 4.22x | 1.97x |
| `ch14_m14_5` | 7.72x | 3.71x |
| `election88_full` | 5.02x | 2.42x |
| `logistic_regression_rhs` | 2.35x | 1.15x |
| `ch14_m14_4x` | 6.64x | 3.41x |
| `sw_dist_sigma` | 3.98x | 2.08x |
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
`abs(a-b) / max(abs(a), abs(b), 1) <= 1e-9`.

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
CmdStan stanc and build times for 402 of 402 models were reused from the build cache and not remeasured. 41 models were measured while the 1-minute load average was above 6 and timed again. `ch14_m14_9`, `ch15_m15_1`, `ch15_m15_2`, `ch15_m15_3`, `ch15_m15_4`, `ch15_m15_9`, `ch16_m16_1`, `ch16_m16_4`, `cm_betadiscrete`, `cm_betagate`, `cm_bisa`, `cm_choco`, `cm_ddm`, `cm_lnr_bench`, `cm_loggamma`, `cm_lognormal`, `cm_logstudent`, `cm_logweibull`, `cm_rdm`, `cm_weibull`, `covid19imperial_v2`, `covid19imperial_v3`, `ctsem_ctsm`, `nn_rbm1bJ100`, `normal_mixture`, `normal_mixture_k`, `oncobayes2_blrm_exnex_combo2`, `oncobayes2_blrm_exnex_combo3`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `radon_partially_pooled_centered`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs` are from run `3c45268978ffa560` (2026-12-12). The load was above 6 again in the rerun of `ch14_m14_9`, `ch15_m15_1`, `ch15_m15_2`, `ch15_m15_3`, `ch15_m15_4`, `ch15_m15_9`, `nn_rbm1bJ100`, `oncobayes2_blrm_exnex_sa`, `one_comp_mm_elim_abs`, `pilots`, `prophet`, `radon_county`, `radon_county_intercept`, `radon_hierarchical_intercept_centered`, `radon_hierarchical_intercept_noncentered`, `radon_partially_pooled_centered`, `sw_cratio`.

Stanli timings in the loop-vectorization comparison are from the default run (363 of 402 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `937801ca404cae01` (2026-11-13). `sw_acat`, `sw_acat_cs`, `sw_ar`, `sw_arma`, `sw_asymlaplace`, `sw_bernoulli`, `sw_beta`, `sw_binomial`, `sw_categorical`, `sw_cens`, `sw_cratio`, `sw_cratio_cs`, `sw_cumulative`, `sw_cumulative_cs`, `sw_dist_sigma`, `sw_exgaussian`, `sw_gamma`, `sw_gaussian`, `sw_gp`, `sw_hurdle_gamma`, `sw_hurdle_lognormal`, `sw_hurdle_pois`, `sw_lognormal`, `sw_ma`, `sw_me`, `sw_mi`, `sw_mixture`, `sw_mono`, `sw_mv_norescor`, `sw_mv_rescor`, `sw_negbinomial`, `sw_nonlinear`, `sw_poisson`, `sw_re_bern`, `sw_re_gauss`, `sw_re_negbin`, `sw_re_pois`, `sw_re_slope`, `sw_se`, `sw_skewnormal`, `sw_spline_s`, `sw_spline_t2`, `sw_sratio`, `sw_student`, `sw_trunc`, `sw_vonmises`, `sw_weibull`, `sw_weights`, `sw_zi_binomial`, `sw_zi_negbin`, `sw_zi_poisson` is from run `927990d5d0dcee9d` (2026-11-14). `i320_gp_expquad`, `i320_gp_matern32`, `i320_mi_nhanes`, `i320_pois_trunc_both`, `i320_pois_trunc_ub`, `i320_sratio_cs`, `i320_sratio_plain` is from run `729e8433e40e69a9` (2026-11-15). `i319_gauss_re`, `i319_negbin_fixed`, `i319_negbin_re`, `i319_pois_fixed`, `i319_pois_re`, `i319_pois_re2` is from run `ada72c9096a10e01` (2026-11-15). `s2_cumulative_cauchit`, `s2_cumulative_cloglog`, `s2_cumulative_probit`, `s2_custom_vint`, `s2_custom_vreal` is from run `68c1ac87a5835bac` (2026-11-15). `rstanarm_glm_gaussian`, `rstanarm_glmer_bernoulli`, `rstanarm_glmer_nb_count`, `rstanarm_polr` is from run `6cb802c3e1828d7c` (2026-11-18). `multinma_ndmm_mspline`, `multinma_smoking_re` is from run `1d3344852145733c` (2026-11-18). `epinow2_estimate_infections`, `epinow2_estimate_secondary` is from run `94ef8fbc3a96310a` (2026-11-18). `mlumr_survival_mspline_relaxed`, `mlumr_survival_relaxed` is from run `961cf306ead263d9` (2026-11-18). `hdbayes_lm_npp`, `hdbayes_pwe_npp` is from run `9cfb9c596b1b7957` (2026-11-18). `ecoensemble_hierarchical_withdrivers`, `ecoensemble_hierarchical_withdrivers_conj` is from run `c71256c7674389d0` (2026-11-18). `beeguts_guts_sd` is from run `43bf029f4b84140f` (2026-11-18). `rbioacc_odetk` is from run `75e50003f2ef32db` (2026-11-18). `ctsem_ctsm_post4_100` is from run `caf3b9d763c10d99` (2026-12-06).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->402<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`5d29285d29bd60c01565e7b28ba283a3a80248f8`<!--/gen-->; tracked differences and executable hashes in manifests |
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
| `i319_pois_re` | brms Poisson model with random effects; slowed in PR #600 with an identical program | 0.99% |
| `sw_ar` | brms autoregressive model; a short loop in which each step reads the previous residuals | 0.83% |
| `eight_schools_noncentered` | tiny model, where fixed per-gradient costs dominate | 2.07% |
| `hmm_example` | hidden Markov model with a forward-algorithm loop | 1.99% |
| `one_comp_mm_elim_abs` | ODE solver | 0.75% |
| `gpcm_latent_reg_irt` | 530 parameters and large data | 0.44% |
| `cm_lba2` | cogmod model whose user functions branch on parameters | 0.16% |
| `mlumr_survival_mspline_relaxed` | mlumr model whose user functions run loops of 300 trips | 0.18% |
| `hierarchical_gp` | Gaussian process covariance with Cholesky factors, 933 parameters | 3.59% |
| `kronecker_gp` | dense linear algebra: symmetric eigendecomposition and matrix products | 0.37% |
| `oncobayes2_blrm_exnex_combo3` | oncobayes2 model: CRAN package code with `multi_normal_cholesky` | 0.30% |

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
