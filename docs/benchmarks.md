# Benchmarks

## TL;DR

- For the median of <!--gen:benchmark_models-->441<!--/gen--> application models, Stanli computes
  gradients **<!--gen:corpus_median-->4.73x<!--/gen--> faster** than CmdStan
  (geometric mean <!--gen:corpus_geomean-->5.63x<!--/gen-->).
- For the median model, [total sampling](#full-corpus) is
  **<!--gen:corpus_total_median-->33x<!--/gen--> faster**
  (geometric mean <!--gen:corpus_total_geomean-->35x<!--/gen-->), mostly because CmdStan builds C++ code
  for each model. Stanli prepares the structure that depends on the data
  once, then reuses that plan and its buffers
  ([how it works](how-it-works.md#from-stan-source-to-a-stanlir-program)).
- Stanli is as fast as CmdStan, or faster, on <!--gen:corpus_at_par-->435<!--/gen--> of the <!--gen:corpus_n_grad-->435<!--/gen--> models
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
| `ch12_m12_4` | 4.21e+03x | 18.6k | 0.0215 | 43.9 | 2.04e+03x |
| `aalto_poisson_hurdle` | 429x | 6.92k | 0.0157 | 2.32 | 147x |
| `ch12_m12_3` | 219x | 10.8k | 0.0121 | 1.52 | 125x |
| `ch12_m12_3_alt` | 189x | 11k | 0.0112 | 1.5 | 134x |
| `M0_model` | 146x | 7.46k | 0.0134 | 1.66 | 124x |
| `examplemodels_dlm_nile` | 110x | 10.1k | 0.0291 | 8.05 | 277x |
| `Mt_model` | 68.5x | 11k | 0.0191 | 2.69 | 141x |
| `nes_logit_model` | 61.5x | 17.8k | 0.00894 | 2.13 | 238x |
| `radon_pooled` | 37.9x | 9.33k | 0.115 | 5.19 | 45.3x |
| `arK` | 37.6x | 59.1k | 0.0337 | 2.56 | 75.9x |
| `brms_com_poisson` | 31.4x | 42.5k | 0.0556 | 3.82 | 68.6x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 31.1x | 19k | 2.9 | 96.1 | 33.1x |
| `aalto_poisson_simple` | 30.3x | 5.02k | 0.0091 | 1.57 | 173x |
| <code>casestudies_stanecon_</code><br><code>joint_iv</code> | 29.9x | 28.4k | 0.108 | 10.4 | 95.9x |
| `dogs_hierarchical` | 29.1x | 9.37k | 0.049 | 1.96 | 39.9x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 27.8x | 77.7k | 1.89 | 53.5 | 28.3x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 27.8x | 100k | 2.46 | 69.7 | 28.3x |
| `radon_county_intercept` | 23.7x | 62.8k | 1.33 | 32.5 | 24.4x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 23.3x | 52.9k | 1.15 | 27.8 | 24.2x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 23.3x | 50.6k | 1.09 | 26.6 | 24.4x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 23x | 102k | 2.19 | 52.4 | 23.9x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 22.9x | 81.2k | 1.75 | 41.7 | 23.8x |
| `ch12_m12_7` | 22.8x | 48.6k | 5.67 | 131 | 23.1x |
| `ch12_m12_6` | 22.5x | 111k | 14 | 311 | 22.2x |
| `ch12_m12_5` | 21.7x | 37.4k | 4.71 | 104 | 22.2x |
| `brms_zi_asymlaplace` | 21.2x | 28.3k | 0.0192 | 2.62 | 136x |
| `ctsem_ctsm_400` | 19.7x | 1.89M | 1.89e+03 | 3.76e+04 | 19.9x |
| `gpcm_latent_reg_irt` | 19.7x | 69k | 5.2 | 104 | 20x |
| `ctsem_ctsm` | 19.7x | 1.08M | 110 | 2.25e+03 | 20.5x |
| `logearn_interaction` | 19.7x | 322k | 0.587 | 13.1 | 22.3x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 19.6x | 28.5k | 13.2 | 266 | 20.2x |
| `logearn_interaction_z` | 19.3x | 22k | 0.0477 | 2.72 | 57.1x |
| `cm_ddm` | 18.3x | 44.5k | 149 | 2.73e+03 | 18.4x |
| `ch16_m16_1` | 18x | 301k | 0.513 | 11 | 21.4x |
| `logearn_height_male` | 17.6x | 189k | 0.284 | 6.49 | 22.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 17.3x | 47.3k | 0.876 | 16.6 | 19x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 17.2x | 68.5k | 1.27 | 23.6 | 18.5x |
| `logearn_logheight_male` | 16.5x | 715k | 1.04 | 18.9 | 18.2x |
| `brms_custom_vreal` | 16.2x | 10.2k | 0.0123 | 2.36 | 192x |
| `brms_asymlaplace` | 16.2x | 23.4k | 0.0176 | 2.54 | 144x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 15.9x | 125k | 4.05 | 66.5 | 16.4x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 15.9x | 59.7k | 1.91 | 32.1 | 16.8x |
| `hbayesdm_dd_hyperbolic` | 15.4x | 54.2k | 0.945 | 16.6 | 17.6x |
| `grsm_latent_reg_irt` | 15.1x | 63.1k | 3.41 | 55.3 | 16.2x |
| `nes` | 14.7x | 90.8k | 0.597 | 10.7 | 17.9x |
| `rbioacc_odetk` | 14.7x | 20.4k | 0.411 | 11.2 | 27.3x |
| `ch14_m14_5` | 14.7x | 12k | 0.0184 | 1.79 | 97x |
| `brms_logistic_normal` | 14.5x | 13.6k | 0.032 | 5.42 | 170x |
| `dogs` | 14x | 20.7k | 0.121 | 3.85 | 31.8x |
| `brms_hurdle_lognormal` | 13.9x | 12.5k | 0.0155 | 2.6 | 168x |
| `brms_acat` | 13.8x | 12.2k | 0.142 | 4.5 | 31.7x |
| `kidscore_interaction_c` | 13.7x | 15.2k | 0.0218 | 2.02 | 92.7x |
| `earn_height` | 13.7x | 150k | 0.18 | 4 | 22.3x |
| `kidscore_interaction_z` | 13.6x | 24k | 0.0298 | 2.22 | 74.5x |
| `kidscore_mom_work` | 13.6x | 40.5k | 0.0443 | 2.27 | 51.2x |
| `cm_betadiscrete` | 13.5x | 9.91k | 1.72 | 26.1 | 15.1x |
| `kidscore_interaction_c2` | 13.4x | 17.7k | 0.0241 | 2.06 | 85.1x |
| `multi_occupancy` | 13.4x | 98.9k | 0.533 | 11.5 | 21.6x |
| `kidscore_interaction` | 13x | 178k | 0.172 | 4.01 | 23.3x |
| `brms_acat_cs` | 12.9x | 18.3k | 0.269 | 7.12 | 26.5x |
| `ch09_m5_8s` | 12.5x | 1.37M | 0.281 | 5.05 | 18x |
| `ch09_m5_8s2` | 12x | 1.11M | 0.241 | 4.5 | 18.7x |
| `log10earn_height` | 11.9x | 143k | 0.171 | 3.58 | 20.9x |
| `logearn_height` | 11.4x | 138k | 0.166 | 3.49 | 21x |
| `ch14_m14_6` | 11.2x | 21.6k | 0.237 | 7.56 | 31.9x |
| `walker_rw1_model` | 11.1x | 16.9k | 0.152 | 6.19 | 40.9x |
| `ch14_m14_6x` | 11x | 21.6k | 0.238 | 7.54 | 31.6x |
| `kidscore_momhsiq` | 10.8x | 90.5k | 0.0775 | 2.51 | 32.5x |
| `examplemodels_ms` | 10.8x | 27.4k | 7.67 | 83.3 | 10.9x |
| `brms_se` | 10.6x | 7.2k | 0.0107 | 2.34 | 219x |
| `brms_weights` | 10.6x | 9.98k | 0.0124 | 2.42 | 194x |
| `rats_model` | 10.6x | 54.5k | 0.042 | 2.23 | 53.1x |
| `logmesquite_logvash` | 10.5x | 93.7k | 0.0284 | 2.35 | 82.8x |
| `ch14_m14_4` | 10.4x | 9.05k | 0.015 | 1.67 | 111x |
| `ch14_m14_4x` | 10.3x | 9.05k | 0.0155 | 1.67 | 108x |
| `brms_zi_poisson` | 10.2x | 11.5k | 0.0189 | 2.24 | 118x |
| `logmesquite` | 10.2x | 56.4k | 0.0225 | 2.11 | 93.9x |
| `logmesquite_logvas` | 10.1x | 92.3k | 0.0306 | 2.4 | 78.5x |
| `brms_nonlinear` | 10.1x | 10.9k | 0.0142 | 2.75 | 194x |
| `mesquite` | 10x | 160k | 0.0472 | 2.33 | 49.3x |
| `brms_mono` | 10x | 20.4k | 0.0181 | 2.88 | 159x |
| <code>quad_joint_longitudinal_</code><br><code>surv</code> | 9.82x | 93.9k | 17.4 | 178 | 10.2x |
| `normal_mixture_k` | 9.69x | 243k | 10.5 | 103 | 9.86x |
| `brms_binomial` | 9.67x | 7.52k | 0.0116 | 2.4 | 207x |
| `brms_mo_simo_prior` | 9.65x | 21.3k | 0.0207 | 2.84 | 137x |
| `examplemodels_arch1` | 9.33x | 13.8k | 0.0167 | 1.37 | 81.9x |
| `hdbayes_pwe_npp` | 9.33x | 28.1k | 0.0451 | 3.89 | 86.4x |
| `bmgarch_bekk_arma` | 9.19x | 414k | 21.4 | 210 | 9.82x |
| `brms_fcor` | 9.14x | 9.87k | 0.0285 | 3.95 | 139x |
| `sesame_one_pred_a` | 9.05x | 15.5k | 0.0133 | 1.77 | 134x |
| `rstanarm_glm_gaussian` | 8.93x | 14.9k | 0.0341 | 23.3 | 683x |
| `brms_car_icar` | 8.78x | 1.7M | 0.388 | 6.69 | 17.2x |
| `logmesquite_logva` | 8.74x | 58.7k | 0.0182 | 2.09 | 115x |
| `brms_spline_s` | 8.69x | 37.6k | 0.0198 | 3.35 | 170x |
| `brms_nl_noloop` | 8.6x | 52.6k | 0.0243 | 2.86 | 118x |
| `brms_hurdle_gamma` | 8.56x | 13.3k | 0.0169 | 2.44 | 144x |
| `low_dim_gauss_mix` | 8.53x | 14k | 0.194 | 3.64 | 18.7x |
| `brms_gp_matern32` | 8.45x | 133k | 0.543 | 10.3 | 19x |
| `brms_wiener` | 8.39x | 14.7k | 0.0651 | 2.97 | 45.6x |
| `brms_lognormal` | 8.36x | 8.28k | 0.0116 | 2.56 | 220x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 8.34x | 44.4k | 0.596 | 6.93 | 11.6x |
| <code>casestudies_scr_</code><br><code>marginalized</code> | 8.33x | 15.7k | 3.46 | 31.5 | 9.09x |
| `cm_exgaussian` | 8.3x | 14k | 0.0854 | 3.15 | 36.9x |
| `brms_car_esicar` | 8.29x | 28.9k | 0.0196 | 3.43 | 175x |
| `ch15_m15_8` | 8.16x | 10.7k | 0.0242 | 1.68 | 69.6x |
| `brms_pois_re` | 8.05x | 192k | 0.199 | 4.9 | 24.6x |
| `brms_pois_re2` | 8.03x | 173k | 0.301 | 5.97 | 19.8x |
| `brms_mv_rescor` | 8x | 13.3k | 0.0268 | 5.28 | 197x |
| `brms_mm_weights` | 7.98x | 27.8k | 0.0194 | 3.61 | 186x |
| `ch15_m15_9` | 7.91x | 11.3k | 0.0244 | 1.85 | 75.6x |
| `brms_mm` | 7.91x | 26.6k | 0.0185 | 3.61 | 195x |
| `kidscore_momhs` | 7.88x | 24.8k | 0.0233 | 1.79 | 76.9x |
| `brms_gp_approx` | 7.87x | 34k | 0.0221 | 4.21 | 190x |
| `kidscore_momiq` | 7.84x | 60.1k | 0.0449 | 1.99 | 44.4x |
| `brms_invgaussian` | 7.79x | 16.3k | 0.0134 | 2.62 | 196x |
| `brms_re_pois` | 7.76x | 30k | 0.0179 | 3.4 | 190x |
| `mlumr_survival_relaxed` | 7.7x | 96.9k | 1.9 | 20.2 | 10.7x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.7x | 8.49k | 0.0112 | 2.36 | 211x |
| `brms_spline_t2` | 7.69x | 38.1k | 0.0288 | 3.84 | 133x |
| `oncobayes2_blrm_exnex_sa` | 7.67x | 25.3k | 0.0394 | 12.2 | 309x |
| `normal_mixture` | 7.64x | 7.96k | 0.107 | 2.1 | 19.7x |
| `brms_zi_binomial` | 7.64x | 10.2k | 0.0159 | 2.29 | 144x |
| `brms_s_by` | 7.6x | 70.7k | 0.0648 | 5.03 | 77.6x |
| `brms_cumulative_cauchit` | 7.46x | 20.7k | 0.0223 | 2.6 | 116x |
| `election88_full` | 7.4x | 429k | 65.3 | 489 | 7.49x |
| <code>casestudies_gumbel_</code><br><code>copula</code> | 7.35x | 14.4k | 0.0891 | 2.35 | 26.3x |
| `brms_pois_fixed` | 7.33x | 24k | 0.0181 | 2.06 | 114x |
| `brms_car` | 7.24x | 30.6k | 0.0221 | 3.34 | 151x |
| `brms_s_cc` | 7.24x | 30.5k | 0.0188 | 3.16 | 168x |
| `hbayesdm_gng_m4` | 7.21x | 67.7k | 4.19 | 35.6 | 8.51x |
| `bmm_sdt_owens_map_rect` | 7.17x | 52.7k | 2.5 | 20.6 | 8.27x |
| `brms_re_gauss` | 7.17x | 29.1k | 0.0178 | 3.47 | 195x |
| `brms_gauss_re` | 7.13x | 41.3k | 0.0455 | 3.69 | 81.1x |
| `dogs_log` | 7.13x | 12.1k | 0.0999 | 2.62 | 26.2x |
| `brms_t2_by` | 7.05x | 36.4k | 0.0417 | 4.78 | 115x |
| `brms_re_slope` | 7.03x | 53.4k | 0.0344 | 5.94 | 172x |
| `brms_me` | 7.03x | 57.9k | 0.0297 | 3.06 | 103x |
| `brms_mv_shared_re` | 7.03x | 36.8k | 0.0331 | 6.16 | 186x |
| `multinma_ndmm_mspline` | 6.94x | 35.4k | 0.174 | 27.6 | 158x |
| `brms_mmc` | 6.86x | 35.4k | 0.0376 | 5.99 | 159x |
| `brms_gr_by` | 6.78x | 33.2k | 0.0197 | 3.88 | 197x |
| `ch13_m13_7nc` | 6.69x | 7.88k | 0.00897 | 1.14 | 127x |
| <code>flocker_nmixture_pois_</code><br><code>binom</code> | 6.67x | 45k | 12.3 | 84.7 | 6.86x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 6.66x | 34.3k | 0.149 | 12.7 | 85.4x |
| `ldaK5` | 6.66x | 1.76M | 1.78e+03 | 1.18e+04 | 6.63x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 6.63x | 163k | 7.88 | 72.1 | 9.15x |
| `rec_free_knot_bspline` | 6.62x | 47.8k | 0.237 | 5.47 | 23.1x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 6.59x | 192k | 9.37 | 81 | 8.64x |
| `brms_me2_nomecor` | 6.57x | 50.4k | 0.0412 | 3.39 | 82.3x |
| `brms_gev` | 6.55x | 12.2k | 0.023 | 2.77 | 121x |
| `walker_rw1_model_naive` | 6.49x | 453k | 1.22 | 11.5 | 9.38x |
| `dyn_ragged_mmrm_subset` | 6.49x | 29.6k | 1.17 | 14.4 | 12.3x |
| `brms_cox_cens` | 6.46x | 22.1k | 0.0231 | 4.23 | 183x |
| `brms_gp_by_approx` | 6.44x | 37.2k | 0.034 | 5 | 147x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 6.44x | 23.8k | 0.0747 | 2.74 | 36.7x |
| `brms_hurdle_pois` | 6.41x | 10.4k | 0.0182 | 2.28 | 125x |
| `brms_index_mi` | 6.36x | 18.6k | 0.0176 | 3.14 | 178x |
| `brms_dist_sigma` | 6.31x | 10.7k | 0.0136 | 2.71 | 200x |
| <code>map_rect_ragged_dyn_</code><br><code>views</code> | 6.31x | 15.8k | 0.0792 | 4.52 | 57x |
| `ch15_m15_1` | 6.28x | 30.7k | 0.0181 | 2.07 | 114x |
| `seeds_centered_model` | 6.27x | 41.5k | 0.0215 | 2.96 | 138x |
| `brms_dist_sigma_re` | 6.27x | 29.4k | 0.0243 | 3.85 | 158x |
| `brms_zi_negbin` | 6.19x | 20.5k | 0.0406 | 2.42 | 59.6x |
| `GLM_Binomial_model` | 6.15x | 13.3k | 0.0122 | 2.18 | 179x |
| <code>eight_schools_</code><br><code>noncentered</code> | 6.13x | 17.3k | 0.00975 | 2.11 | 216x |
| `cm_logstudent` | 6.13x | 2.02M | 9.76 | 63.1 | 6.46x |
| `ch09_mp` | 6.09x | 38.9k | 0.00829 | 1.09 | 132x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 6.06x | 1.03M | 3.93 | 27.3 | 6.94x |
| `brms_gr_student` | 5.93x | 52.2k | 0.0307 | 4.15 | 135x |
| `brms_mi_trunc_lb` | 5.85x | 37.9k | 0.0553 | 3.53 | 63.9x |
| `brms_mixture_theta` | 5.84x | 80.4k | 0.144 | 4.07 | 28.3x |
| `brms_cox` | 5.8x | 30.6k | 0.0253 | 3.12 | 123x |
| `aalto_lin` | 5.78x | 18.2k | 0.0102 | 2.05 | 202x |
| `ch15_m15_5` | 5.71x | 21.5k | 0.0156 | 2.21 | 142x |
| `ch15_m15_6` | 5.68x | 15.6k | 0.0114 | 1.8 | 158x |
| `brms_sar` | 5.67x | 10.9k | 0.0314 | 3.08 | 98.1x |
| <code>examplemodels_reduce_</code><br><code>sum_redcard</code> | 5.66x | 9.7k | 0.102 | 2.39 | 23.4x |
| `brms_nlf` | 5.66x | 9.42k | 0.0161 | 2.98 | 184x |
| `extra_hurdle_poisson` | 5.6x | 8.4k | 0.0101 | 1.41 | 140x |
| `brms_sar_error` | 5.57x | 11.4k | 0.033 | 3.14 | 95.2x |
| `seeds_model` | 5.57x | 38.4k | 0.0209 | 2.58 | 123x |
| `seeds_stanified_model` | 5.55x | 42.2k | 0.0213 | 2.59 | 122x |
| `brms_arma` | 5.55x | 42.2k | 0.0459 | 3.51 | 76.4x |
| `ch13_m13_4nc` | 5.52x | 75.5k | 0.395 | 4.27 | 10.8x |
| `aalto_lin_std` | 5.49x | 11k | 0.0103 | 2.35 | 227x |
| `brms_cumulative_probit` | 5.46x | 13.7k | 0.023 | 2.68 | 117x |
| `kilpisjarvi` | 5.4x | 1.12M | 0.184 | 2.62 | 14.2x |
| `ch14_m14_1` | 5.39x | 37.6k | 0.0647 | 5.78 | 89.2x |
| `soil_incubation` | 5.38x | 203k | 2.88 | 17.5 | 6.09x |
| `GLMM1_model` | 5.35x | 32.8k | 0.235 | 3.29 | 14x |
| `rstanarm_polr` | 5.34x | 15.2k | 0.0373 | 5.15 | 138x |
| <code>examplemodels_hmm_</code><br><code>marginal</code> | 5.33x | 33.7k | 0.179 | 5.02 | 28x |
| `ch11_m_pois` | 5.28x | 6.85k | 0.00817 | 1.31 | 160x |
| `brms_ar` | 5.27x | 10.4k | 0.0164 | 3.22 | 196x |
| `examplemodels_sur` | 5.26x | 30.2k | 0.138 | 4.89 | 35.4x |
| `ch15_m15_2` | 5.26x | 32.4k | 0.0254 | 2.34 | 92.1x |
| `Mh_model` | 5.24x | 53.8k | 0.527 | 4.87 | 9.24x |
| <code>cens_actuarial_nb2_</code><br><code>pareto2</code> | 5.21x | 62.8k | 15.3 | 83.2 | 5.42x |
| `bmgarch_ccc` | 5.18x | 62.2k | 2.13 | 23.5 | 11x |
| `brms_hurdle_cumulative` | 5.18x | 11.2k | 0.0277 | 3.07 | 111x |
| `ldaK2` | 5.17x | 19.8k | 0.449 | 4.82 | 10.7x |
| `brms_re_bern` | 5.14x | 27.4k | 0.0198 | 3.55 | 180x |
| `brms_me2` | 5.1x | 71.6k | 0.0823 | 5.92 | 72x |
| `examplemodels_sir_negbin` | 5.07x | 11.7k | 0.291 | 4.62 | 15.9x |
| `ctsem_ctsm_post4_100` | 5.07x | 616k | 4.82e+03 | 2.45e+04 | 5.09x |
| `radon_county` | 5.06x | 48.8k | 1.04 | 6.3 | 6.06x |
| `ch13_m13_7` | 5.05x | 19.9k | 0.00853 | 1.12 | 131x |
| <code>examplemodels_bym2_</code><br><code>islands</code> | 5.05x | 474k | 0.563 | 6.45 | 11.5x |
| `logmesquite_logvolume` | 5.02x | 12.4k | 0.0105 | 1.82 | 174x |
| `brms_multinomial` | 5.02x | 12.9k | 0.0398 | 3.13 | 78.7x |
| <code>casestudies_mixedsolver_</code><br><code>twocpt</code> † | 4.98x | 5k | 44.1 | 225 | 5.11x |
| `stanguide_copula` | 4.98x | 13.5k | 0.0756 | 4.31 | 57x |
| `brms_mixture` | 4.97x | 303k | 0.452 | 5.79 | 12.8x |
| `brms_zoi_beta` | 4.88x | 12.1k | 0.0288 | 2.62 | 90.9x |
| `brms_categorical_re` | 4.81x | 34.6k | 0.068 | 4.6 | 67.7x |
| <code>examplemodels_roaches_</code><br><code>overdispersion</code> | 4.79x | 1.45M | 2.19 | 13 | 5.94x |
| `brms_zi_beta` | 4.78x | 10.2k | 0.0257 | 2.54 | 98.9x |
| `lotka_volterra` | 4.73x | 75.1k | 1.71 | 11.1 | 6.5x |
| `brms_rate` | 4.69x | 7.8k | 0.0113 | 2.48 | 219x |
| `bayesdfa_dfa` | 4.68x | 171k | 0.158 | 25.1 | 159x |
| `cm_geg` | 4.67x | 54k | 0.865 | 6.71 | 7.76x |
| <code>casestudies_splines_b_</code><br><code>spline</code> | 4.67x | 120k | 0.0743 | 3.47 | 46.7x |
| `brms_cumulative` | 4.66x | 9.89k | 0.0558 | 2.86 | 51.3x |
| `brms_cens` | 4.66x | 10.8k | 0.0191 | 3.29 | 172x |
| `bayesdfa_dfa_gp` | 4.65x | 86.1k | 0.231 | 25.4 | 110x |
| `brms_mi_nhanes` | 4.61x | 312k | 0.159 | 3.94 | 24.9x |
| `rstanarm_glmer_nb_count` | 4.58x | 221k | 0.54 | 17.6 | 32.7x |
| `ch15_m15_3` | 4.58x | 7.74k | 0.0674 | 1.7 | 25.2x |
| `hierarchical_gp` | 4.57x | 352k | 3.9 | 25.5 | 6.54x |
| `lsat_model` | 4.55x | 40.8k | 1.05 | 7.14 | 6.83x |
| `hmm_gaussian` | 4.52x | 63.9k | 4.26 | 22.7 | 5.33x |
| `brms_re_negbin` | 4.5x | 30.3k | 0.0339 | 3.68 | 109x |
| `brms_negbin_re` | 4.5x | 66.7k | 0.222 | 4.55 | 20.5x |
| `ch15_m15_4` | 4.48x | 8.81k | 0.0629 | 1.71 | 27.2x |
| `ch11_m11_5` | 4.47x | 29.3k | 0.133 | 2.46 | 18.5x |
| `hbayesdm_prl_rp` | 4.46x | 49.6k | 2.55 | 14.8 | 5.83x |
| `brms_sratio_cs` | 4.43x | 20.4k | 0.512 | 6.08 | 11.9x |
| `brms_cratio_cs` | 4.43x | 13.7k | 0.348 | 4.99 | 14.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 4.41x | 33.5k | 0.588 | 14.3 | 24.3x |
| `ch14_m14_3` | 4.41x | 65.2k | 0.377 | 6.31 | 16.8x |
| `ch14_m14_10` | 4.4x | 11.2k | 1.26 | 8.35 | 6.63x |
| `ch13_m13_4b` | 4.4x | 34.4k | 0.163 | 2.84 | 17.5x |
| `sir` | 4.38x | 127k | 10.7 | 50.3 | 4.71x |
| `brms_ma` | 4.38x | 11.1k | 0.0202 | 3.14 | 155x |
| `brms_gp_by_gr` | 4.37x | 59.6k | 0.161 | 8.4 | 52.3x |
| `brms_hurdle_negbin` | 4.36x | 15.2k | 0.0522 | 2.46 | 47.1x |
| `examplemodels_kidney` | 4.36x | 183k | 0.448 | 4 | 8.93x |
| `bym2_offset_only` | 4.34x | 202k | 6.05 | 29.3 | 4.84x |
| `blr` | 4.33x | 32.4k | 0.0174 | 2.05 | 117x |
| `ch13_m13_6` | 4.32x | 36.1k | 0.173 | 2.92 | 16.9x |
| `ch13_m13_4` | 4.31x | 34.4k | 0.163 | 2.94 | 18x |
| `ch14_m14_11` | 4.3x | 12.7k | 2.21 | 12.3 | 5.56x |
| `ch11_m11_9` | 4.29x | 5.08k | 0.0085 | 1.38 | 163x |
| `brms_gp_expquad` | 4.22x | 52.4k | 0.215 | 6.76 | 31.5x |
| `ch14_m14_7` | 4.22x | 143k | 1.3 | 12.7 | 9.77x |
| `ch09_m9_1_chains4` | 4.21x | 11.3k | 0.0164 | 1.97 | 120x |
| `rstanarm_glmer_bernoulli` | 4.21x | 57.3k | 0.282 | 15.5 | 55.1x |
| `prophet` | 4.19x | 1.66M | 36.4 | 156 | 4.29x |
| `ch16_m16_4` | 4.18x | 35.3k | 0.0629 | 1.95 | 31.1x |
| `ch09_m9_1` | 4.16x | 11.3k | 0.0163 | 1.97 | 121x |
| `aalto_binomb` | 4.15x | 5.61k | 0.00798 | 1.23 | 154x |
| `brms_gamma` | 4.14x | 9.45k | 0.0129 | 2.7 | 209x |
| `aalto_grp_aov` | 4.12x | 12.5k | 0.00893 | 1.92 | 215x |
| `ch14_m14_9` | 4.11x | 12.5k | 1.39 | 8.54 | 6.14x |
| `cm_bisa` | 4.08x | 27.9k | 0.375 | 4.34 | 11.6x |
| `aalto_grp_prior_mean` | 4.07x | 19.3k | 0.0108 | 2.08 | 194x |
| `brms_cumulative_cs` | 4.06x | 22.3k | 0.389 | 5.09 | 13.1x |
| `brms_pois_trunc_ub` | 4.05x | 21.9k | 0.162 | 3.14 | 19.3x |
| `brms_poisson` | 4.05x | 9.85k | 0.0103 | 2.01 | 194x |
| `Mth_model` | 4.04x | 33.9k | 0.886 | 6.67 | 7.53x |
| `cm_exwald` | 4.02x | 68k | 2.58 | 13.3 | 5.16x |
| `stanguide_cjs_history` | 4.02x | 60.8k | 0.0157 | 1.96 | 125x |
| `nn_rbm1bJ100` † | 4x | 5k | 607 | 2.43e+03 | 4x |
| `accel_gp` | 4x | 1.5M | 3.97 | 20.2 | 5.09x |
| <code>casestudies_mvgam_beta_</code><br><code>var</code> | 4x | 630k | 7.77 | 44.4 | 5.72x |
| `eight_schools_centered` | 3.96x | 32.4k | 0.0109 | 1.79 | 164x |
| `solver_mvchol_dists` | 3.96x | 69k | 0.953 | 12.2 | 12.8x |
| `irt_2pl` | 3.95x | 61.4k | 0.692 | 5.61 | 8.11x |
| `cm_lba2` | 3.92x | 140k | 5.99 | 26.9 | 4.49x |
| `brms_shifted_lognormal` | 3.91x | 15.1k | 0.0182 | 2.81 | 154x |
| `Mtbh_model` | 3.88x | 34.3k | 0.449 | 5.53 | 12.3x |
| `brms_pois_trunc_both` | 3.85x | 21.9k | 0.209 | 3.15 | 15.1x |
| `covid19imperial_v3` | 3.85x | 473k | 43.1 | 171 | 3.97x |
| `brms_cens_interval` | 3.81x | 8.94k | 0.0213 | 2.75 | 129x |
| `dogs_nonhierarchical` | 3.8x | 56.4k | 0.668 | 8.35 | 12.5x |
| `covid19imperial_v2` | 3.79x | 473k | 43.9 | 171 | 3.89x |
| `glm_mrp_binomial_logit` | 3.78x | 157k | 10.8 | 44.7 | 4.12x |
| `aalto_grp_prior_mean_var` | 3.76x | 59.3k | 0.0218 | 2.96 | 136x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 3.76x | 27.9k | 0.137 | 3.96 | 28.8x |
| `ch14_m14_2` | 3.74x | 135k | 1.01 | 9.19 | 9.1x |
| `accel_splines` | 3.74x | 1.86M | 5.59 | 24.1 | 4.32x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.73x | 63.3k | 1.81 | 14.1 | 7.77x |
| `Survey_model` | 3.72x | 11.1k | 0.215 | 2.59 | 12x |
| `cm_loggamma` | 3.72x | 226k | 4.1 | 18.1 | 4.41x |
| `ch15_m15_7` | 3.72x | 28k | 0.11 | 6.06 | 55.2x |
| `complex_spatial_fft2_gp` | 3.72x | 58.7k | 3.05 | 15.3 | 5.04x |
| `cm_choco` | 3.7x | 15.1k | 0.379 | 4.63 | 12.2x |
| `brms_sratio` | 3.68x | 10.4k | 0.23 | 3.24 | 14.1x |
| `brms_student` | 3.68x | 12.7k | 0.016 | 2.73 | 171x |
| `occrs_gp_periodic_tuple` | 3.67x | 142k | 7.97 | 35.3 | 4.43x |
| <code>examplemodels_irt_</code><br><code>multilevel</code> | 3.66x | 887k | 2.14 | 10.8 | 5.06x |
| `brms_cratio` | 3.66x | 10.4k | 0.227 | 3.27 | 14.4x |
| `wells_dist` | 3.64x | 26.5k | 0.364 | 3.02 | 8.31x |
| `hmm_drive_0` | 3.64x | 24.5k | 0.987 | 7.09 | 7.19x |
| `brms_sratio_plain` | 3.62x | 15.4k | 0.343 | 3.78 | 11x |
| `gp_pois_regr` | 3.61x | 396k | 0.348 | 5.83 | 16.8x |
| `GLMM_Poisson_model` | 3.59x | 75.6k | 0.0538 | 2.9 | 53.9x |
| `diamonds` | 3.57x | 1.51M | 14.2 | 53 | 3.73x |
| `surgical_model` | 3.56x | 22.2k | 0.0143 | 2.27 | 158x |
| `rmsb_ormcon_logistic` | 3.56x | 30.8k | 1.41 | 14 | 9.99x |
| `ch13_m13_1` | 3.56x | 18.5k | 0.0166 | 1.79 | 108x |
| `hier_2pl` | 3.55x | 59.4k | 7.88 | 33.6 | 4.27x |
| `ch09_m9_2` | 3.53x | 46.7k | 0.00952 | 1.4 | 147x |
| `rmsb_ormcon_probit` | 3.52x | 31.9k | 1.77 | 15.3 | 8.65x |
| `ch13_m13_5` | 3.51x | 18.9k | 0.0824 | 2.33 | 28.3x |
| `brms_mi_lognormal` | 3.51x | 14.8k | 0.0206 | 3.46 | 168x |
| `brms_negbin_fixed` | 3.51x | 19.4k | 0.065 | 2.44 | 37.6x |
| `ch14_m14_8nc` | 3.5x | 263k | 0.308 | 5.58 | 18.1x |
| `pilots` | 3.46x | 551k | 0.171 | 2.79 | 16.3x |
| <code>examplemodels_radon_</code><br><code>group</code> | 3.45x | 244k | 0.516 | 4.48 | 8.68x |
| `cm_lba1` | 3.45x | 145k | 4.47 | 18.5 | 4.15x |
| `cm_logweibull` | 3.44x | 90.4k | 1.09 | 6.63 | 6.09x |
| `brms_trunc` | 3.44x | 27.2k | 0.0784 | 2.66 | 33.9x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 3.43x | 47.5k | 4.65 | 18.7 | 4.01x |
| `ch09_m9_3` | 3.43x | 10.8k | 0.00792 | 1.33 | 168x |
| `ch11_m11_4` | 3.43x | 16.5k | 0.071 | 2.04 | 28.7x |
| `iohmm_reg` | 3.41x | 462k | 48 | 168 | 3.51x |
| `hdbayes_lm_npp` | 3.4x | 88.7k | 0.0756 | 6.68 | 88.3x |
| `ch13_m13_2` | 3.38x | 22.9k | 0.0203 | 1.98 | 98x |
| `brms_frechet` | 3.32x | 33.2k | 0.0424 | 2.95 | 69.6x |
| `cm_gamma` | 3.3x | 2.01M | 23 | 79.1 | 3.43x |
| `stanguide_changepoint` | 3.3x | 7.05k | 0.621 | 3.68 | 5.92x |
| `brms_mi` | 3.27x | 15.1k | 0.0157 | 2.74 | 175x |
| `brms_gp` | 3.26x | 47.3k | 0.411 | 7.18 | 17.5x |
| `brms_weights_trunc` | 3.25x | 25.1k | 0.0783 | 2.69 | 34.4x |
| `ch13_m13_3` | 3.25x | 27.8k | 0.0254 | 1.92 | 75.6x |
| `hmm_example` | 3.21x | 25.1k | 0.232 | 3.55 | 15.3x |
| `brms_cumulative_cloglog` | 3.16x | 20.3k | 0.0343 | 2.59 | 75.5x |
| `GLM_Poisson_model` | 3.16x | 29.5k | 0.0211 | 2.18 | 103x |
| `cm_lognormal` | 3.16x | 68k | 1.98 | 9.23 | 4.67x |
| `brms_weibull` | 3.13x | 10.3k | 0.0201 | 2.79 | 139x |
| `brms_unstr` | 3.12x | 46.4k | 0.118 | 6.68 | 56.6x |
| `ch11_m11_10` | 3.11x | 10.7k | 0.0107 | 2.08 | 195x |
| `cm_lnr` | 3.1x | 41.9k | 3.37 | 13.8 | 4.08x |
| `cm_weibull` | 3.04x | 2.03M | 24.2 | 76.1 | 3.15x |
| `bones_model` | 3.04x | 14.7k | 0.313 | 3.18 | 10.2x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 3.04x | 99.2k | 0.863 | 5.1 | 5.91x |
| `cm_invgaussian` | 2.99x | 68.7k | 257 | 773 | 3x |
| `brms_negbinomial` | 2.98x | 16.3k | 0.0221 | 2.26 | 102x |
| `examplemodels_stagnant2` | 2.96x | 56.7k | 0.0276 | 2.12 | 76.8x |
| `ctmc_hmm_capture_panel` | 2.96x | 51.3k | 54.6 | 173 | 3.17x |
| <code>examplemodels_probit_</code><br><code>multi_good</code> | 2.92x | 71.2k | 10.6 | 34.8 | 3.3x |
| `arma11` | 2.92x | 11.2k | 0.0331 | 1.88 | 56.7x |
| `logistic_regression_rhs` | 2.91x | 137k | 5.71 | 20.3 | 3.55x |
| `hbayesdm_igt_pvl_delta` | 2.91x | 112k | 2.18 | 10.1 | 4.64x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.88x | 87.8k | 1.59 | 17.6 | 11x |
| `2pl_latent_reg_irt` | 2.87x | 51.2k | 2.8 | 12.9 | 4.62x |
| `gp_regr` | 2.85x | 8.82k | 0.0202 | 4.45 | 221x |
| `nn_rbm1bJ10` | 2.85x | 2.03M | 149 | 431 | 2.9x |
| `brms_ar_cov` | 2.84x | 11.2k | 0.0376 | 6.1 | 162x |
| `brms_cosy` | 2.84x | 14.7k | 0.0436 | 5.39 | 124x |
| <code>examplemodels_irt_1pl_</code><br><code>hier</code> | 2.84x | 27.3k | 0.0506 | 2.39 | 47.2x |
| `losscurve_sislob` | 2.83x | 21.3k | 0.0301 | 3.39 | 113x |
| `brms_mv_norescor` | 2.82x | 11.6k | 0.014 | 2.39 | 171x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.82x | 30.9k | 0.283 | 4.32 | 15.3x |
| `dugongs_model` | 2.79x | 33.4k | 0.0218 | 1.9 | 87.3x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.77x | 51k | 0.0356 | 2.86 | 80.3x |
| `brms_vonmises` | 2.75x | 730k | 0.498 | 3.9 | 7.84x |
| `aalto_lin_std_t` | 2.75x | 13k | 0.013 | 2.51 | 193x |
| `Mb_model` | 2.74x | 11k | 0.253 | 2.77 | 10.9x |
| `cm_invgamma` | 2.73x | 79k | 1.16 | 6.02 | 5.18x |
| `examplemodels_mr_ss` | 2.72x | 9.59k | 2.24 | 8.25 | 3.69x |
| `ch11_m11_8` | 2.71x | 50.9k | 0.0199 | 1.76 | 88.2x |
| `brms_mv_subset` | 2.71x | 12.1k | 0.0144 | 2.4 | 167x |
| `brms_categorical` | 2.69x | 11k | 0.0143 | 3.05 | 214x |
| `brms_threading` | 2.66x | 11.8k | 0.0119 | 2.27 | 191x |
| <code>casestudies_birthdays_</code><br><code>hsgp</code> | 2.64x | 269k | 3.8 | 14.8 | 3.89x |
| `cm_lnr_bench` | 2.64x | 40.1k | 7.28 | 23.1 | 3.17x |
| `brms_exgaussian` | 2.63x | 25.1k | 0.0313 | 2.81 | 89.8x |
| `cm_rdm` | 2.63x | 67.7k | 7.1 | 22 | 3.1x |
| `aalto_gpareto` | 2.61x | 9.37k | 0.0103 | 1.79 | 173x |
| `multinma_smoking_re` | 2.6x | 120k | 0.175 | 16.3 | 93x |
| `ch11_m11_7` | 2.57x | 7.03k | 0.0103 | 1.65 | 161x |
| `brms_gaussian` | 2.52x | 10.9k | 0.0111 | 2.19 | 198x |
| `brms_beta` | 2.5x | 8.99k | 0.0221 | 2.78 | 126x |
| `cm_betagate` | 2.48x | 11.8k | 0.311 | 3.61 | 11.6x |
| <code>examplemodels_planetary_</code><br><code>motion</code> | 2.44x | 5.15k | 0.355 | 3.74 | 10.5x |
| `brms_skewnormal` | 2.4x | 15.5k | 0.0289 | 2.86 | 98.9x |
| `brms_dirichlet` | 2.37x | 12.6k | 0.0834 | 3.37 | 40.5x |
| `one_comp_mm_elim_abs` | 2.36x | 18.9k | 3.88 | 11.6 | 2.99x |
| `ch09_m9_5` | 2.35x | 398k | 0.0629 | 1.49 | 23.6x |
| `complex_circulant_gp_fft` | 2.34x | 16.1k | 0.198 | 4.57 | 23.1x |
| `aalto_binom2` | 2.33x | 7.7k | 0.00868 | 1.33 | 153x |
| `brms_custom_vint` | 2.3x | 10.5k | 0.0388 | 2.44 | 63x |
| `brms_bernoulli` | 2.3x | 8.63k | 0.0103 | 2.16 | 210x |
| `ch09_m9_4` | 2.28x | 1.55M | 0.222 | 1.86 | 8.39x |
| `ch14_m14_8` | 2.23x | 204k | 0.343 | 4.09 | 11.9x |
| <code>examplemodels_gp_fit_</code><br><code>multi_output</code> | 2.22x | 334k | 26.7 | 65.2 | 2.44x |
| `cm_invweibull` | 2.21x | 87.1k | 1.61 | 6.42 | 3.99x |
| `garch11` | 2.21x | 23.3k | 0.112 | 2.13 | 19.1x |
| `Rate_3_model` | 2.19x | 5.2k | 0.00843 | 1.23 | 146x |
| `Rate_5_model` | 2.19x | 5.33k | 0.0081 | 1.31 | 162x |
| `ch11_m11_6` | 2.19x | 16.7k | 0.0173 | 1.84 | 106x |
| `kronecker_gp` | 2.18x | 2M | 222 | 493 | 2.22x |
| `measr_dina_dcm` | 2.15x | 26.3k | 3.82 | 12.1 | 3.16x |
| `brms_discrete_weibull` | 2.14x | 31.8k | 0.0741 | 2.47 | 33.4x |
| `wells_dae_model` | 2.12x | 24.2k | 0.249 | 2.66 | 10.7x |
| <code>wells_interaction_c_</code><br><code>model</code> | 2.12x | 11.2k | 0.119 | 2.42 | 20.3x |
| `wells_interaction_model` | 2.12x | 32.1k | 0.328 | 2.8 | 8.55x |
| `dyn_2d_panel_matrix` | 2.11x | 23.1k | 0.71 | 5.44 | 7.66x |
| <code>examplemodels_ode_one_</code><br><code>comp_mm</code> | 2.09x | 21.6k | 2.34 | 7.48 | 3.19x |
| `Rate_2_model` | 2.08x | 7.31k | 0.00884 | 1.37 | 155x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 2.08x | 42.6k | 0.476 | 9.37 | 19.7x |
| `ch12_m12_1` | 2.06x | 11.8k | 0.0173 | 2.05 | 119x |
| `ch11_m11_11` | 2.05x | 143k | 0.0608 | 2.48 | 40.8x |
| `wells_dist100ars_model` | 2.05x | 19.1k | 0.188 | 2.46 | 13.1x |
| `wells_daae_c_model` | 2.04x | 17.6k | 0.196 | 2.62 | 13.3x |
| `brms_beta_binomial` | 2.01x | 10.4k | 0.0403 | 2.64 | 65.4x |
| `wells_dae_inter_model` | 1.98x | 12.8k | 0.152 | 2.48 | 16.3x |
| `wells_dist100_model` | 1.97x | 11.5k | 0.112 | 2.28 | 20.3x |
| `ode_seir_seasonal_bdf` | 1.96x | 58.4k | 257 | 508 | 1.98x |
| `Rate_4_model` | 1.95x | 8.3k | 0.01 | 1.34 | 134x |
| `wells_dae_c_model` | 1.89x | 16.5k | 0.183 | 2.55 | 13.9x |
| `Rate_1_model` | 1.87x | 4.69k | 0.00744 | 1.21 | 163x |
| `examplemodels_ssm` | 1.86x | 186k | 0.102 | 2.38 | 23.4x |
| `aalto_binom` | 1.86x | 5.11k | 0.00822 | 1.21 | 147x |
| `laplace_gp_poisson` | 1.83x | 12.1k | 1.76 | 11.8 | 6.69x |
| `aalto_bern` | 1.79x | 5.11k | 0.00847 | 1.41 | 167x |
| `comp_dirichlet_mult_csr` | 1.79x | 66.2k | 4.99 | 13.5 | 2.7x |
| `ch12_m12_2` | 1.77x | 64.2k | 0.0544 | 2.87 | 52.8x |
| `stanguide_ode_adjoint` | 1.76x | 23.4k | 3.51 | 9.09 | 2.59x |
| `spatial_car_sem_factors` | 1.63x | 137k | 37.4 | 69.4 | 1.86x |
| `spectral_special_linalg` | 1.53x | 27.2k | 1.83 | 24 | 13.1x |
| <code>dyn_segmented_threshold_</code><br><code>reg</code> | 1.09x | 25k | 0.223 | 3.43 | 15.4x |
| `unwrap_circular_bessel` | 1.01x | 122k | 1.7 | 4.32 | 2.55x |
<!--/gen-->

<!--gen:benchmark_table_notes-->
Run `5a71d1ce8a7a46d1` (2027-01-01).

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
<!--/gen-->

<!--gen:benchmark_failures-->
### Fails the numerical check

These models are left out of every speedup on this page. The limit is 1e-9 scaled error unless the model has its own limit ([details](#numerical-gate)).

- `dae_kinetics_alg_ss`: point 2: density/gradient mismatch: scaled error 4.4e-09 > 1e-09
- `hmm_drive_1`: point 9: density/gradient mismatch: scaled error 1.04e-09 > 1e-09
- `laplace_ard_matern52_udf`: point 0: density/gradient mismatch: scaled error 1.38e-09 > 1e-09
- `ode_poppk_mm_reduce_sum`: point 0: density/gradient mismatch: scaled error 1.38e-09 > 1e-09
- `ode_seir_timevarying_adjoint`: point 5: density/gradient mismatch: scaled error 1.33e-09 > 1e-09

### Not measured

- `beeguts_guts_sd`: failed; beeguts_guts_sd/gradient/0/stanli: failed (event 1972)
<!--/gen-->

### CmdStan with loop vectorization

stanc3 can vectorize loops at `--O1`, but CmdStan leaves this off by default.
This comparison turns it on for CmdStan. Stanli is unchanged
([how it is built](#loop-vectorization-comparison)). The table for each model
is in the [evidence README](../output/corpus-performance-vectorized/README.md).

<!--gen:benchmark_vectorized_summary-->
With loop vectorization on, the median model's gradient is 4.38x faster in Stanli than in CmdStan, against 4.88x for default CmdStan. The speedup changes by more than 10% on 161 of 413 models: it shrinks on 160 and grows on 1. These 10 models change most, in how many times faster Stanli's gradient is:

| Model | Default CmdStan | Vectorized CmdStan |
| --- | ---: | ---: |
| `radon_pooled` | 37.9x | 9.42x |
| `brms_nonlinear` | 10.1x | 3.67x |
| `brms_nl_noloop` | 8.6x | 3.64x |
| `blr` | 4.33x | 1.85x |
| `dogs` | 14x | 6.06x |
| `casestudies_splines_b_spline` | 4.67x | 2.08x |
| `election88_full` | 7.4x | 3.54x |
| `brms_dist_sigma` | 6.31x | 3.03x |
| `examplemodels_sum_to_zero_binomial` | 3.76x | 1.8x |
| `ch14_m14_5` | 14.7x | 7.42x |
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
CmdStan stanc and build times for 61 of 441 models were reused from the build cache and not remeasured. 49 models were timed again because the 1-minute load average was above 6, or because the slowest paired round took more than 1.25 times as long as the fastest. `arma11`, `ch09_m9_3`, `diamonds`, `dogs`, `dogs_hierarchical`, `dogs_log`, `dogs_nonhierarchical`, `dugongs_model`, `dyn_2d_panel_matrix`, `dyn_ragged_mmrm_subset`, `earn_height`, `examplemodels_stochvol_optimized`, `hbayesdm_gng_m4`, `hbayesdm_igt_pvl_delta`, `hbayesdm_prl_rp`, `hdbayes_lm_npp`, `hdbayes_pwe_npp`, `hier_2pl`, `hierarchical_gp`, `hmm_drive_0`, `hmm_drive_1`, `hmm_example`, `hmm_gaussian`, `iohmm_reg`, `irt_2pl`, `kidscore_interaction`, `kidscore_interaction_c`, `kidscore_interaction_c2`, `kidscore_interaction_z`, `kidscore_mom_work`, `kidscore_momhs`, `kidscore_momhsiq`, `kilpisjarvi`, `kronecker_gp`, `laplace_ard_matern52_udf`, `laplace_gp_poisson`, `ldaK2`, `ldaK5`, `log10earn_height`, `logearn_height`, `logearn_height_male`, `logearn_interaction`, `logearn_interaction_z`, `logearn_logheight_male`, `logistic_regression_rhs`, `logmesquite`, `logmesquite_logva`, `logmesquite_logvas` are from run `f98bbe6db7c612ad` (2027-01-01). `kidscore_momiq` is from run `7577c929c8254720` (2027-01-01).

Stanli timings in the loop-vectorization comparison are from the default run (415 of 441 models covered by the earlier vectorized CmdStan runs). The CmdStan timings with loop vectorization are reused from run `5a2416a79cc988ea` (2027-01-01).
<!--/gen-->

<a id="reproduction"></a>

## Appendix: reproduction

| Item | Configuration |
| --- | --- |
| Scope | All <!--gen:benchmark_models-->441<!--/gen--> application models, `--corpus all` |
| Stanli build | Release clang++, `-O3 -DNDEBUG`; full runtime, threads enabled |
| Measured source | <!--gen:benchmark_source-->`1df548c4af7d6673d09ceec8cf8f5f41dbc6ca85`<!--/gen-->; tracked differences and executable hashes in manifests |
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
