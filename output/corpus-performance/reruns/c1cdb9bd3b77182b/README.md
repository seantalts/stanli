# Corpus benchmark evidence

Run `c1cdb9bd3b77182b`, started 2026-12-26T21:36:58Z, records 83 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave-d-m3-r2.tsv.run`; these larger artifacts are not hosted with this report.

Run `c1cdb9bd3b77182b` (2026-12-26): 83 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 83 of 83 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `radon_pooled` | 33.7x | 9.33k | 0.116 | 4.79 | 41.4x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22.4x | 77.7k | 2.16 | 49.7 | 23x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 22.3x | 100k | 2.79 | 64.1 | 23x |
| `radon_county_intercept` | 19x | 62.8k | 1.54 | 30.7 | 19.9x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 19x | 50.6k | 1.26 | 25.3 | 20x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.6x | 81.2k | 2.09 | 40 | 19.2x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.5x | 52.9k | 1.33 | 26 | 19.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 18.3x | 102k | 2.57 | 48.6 | 18.9x |
| `brms_asymlaplace` | 15.6x | 23.4k | 0.0154 | 2.45 | 159x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.5x | 68.5k | 1.57 | 22.7 | 14.5x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.3x | 47.3k | 1.08 | 16.1 | 14.8x |
| `dogs` | 12.5x | 20.7k | 0.133 | 4.08 | 30.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.4x | 125k | 4.89 | 62.7 | 12.8x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.35 | 30.5 | 13x |
| `multi_occupancy` | 12.2x | 98.9k | 0.571 | 11.2 | 19.7x |
| `brms_hurdle_lognormal` | 11.7x | 12.5k | 0.0149 | 2.42 | 163x |
| `kidscore_interaction_c2` | 10.8x | 17.7k | 0.0245 | 1.95 | 79.9x |
| `walker_rw1_model` | 9.98x | 16.9k | 0.163 | 6.05 | 37.2x |
| `logearn_height` | 9.4x | 138k | 0.168 | 3.11 | 18.5x |
| `rats_model` | 9.4x | 54.5k | 0.0417 | 2.14 | 51.4x |
| `earn_height` | 9.36x | 150k | 0.182 | 3.35 | 18.4x |
| `normal_mixture_k` | 8.63x | 243k | 11.2 | 99 | 8.82x |
| `cm_ddm` | 8.56x | 44.5k | 319 | 2.72e+03 | 8.53x |
| `logmesquite_logvash` | 8.27x | 93.7k | 0.0283 | 2.3 | 81.4x |
| `logmesquite` | 8.07x | 56.4k | 0.0228 | 2.02 | 88.8x |
| `logmesquite_logvas` | 7.99x | 92.3k | 0.0339 | 2.36 | 69.6x |
| `mesquite` | 7.97x | 160k | 0.0492 | 2.18 | 44.4x |
| `sesame_one_pred_a` | 7.59x | 15.5k | 0.0122 | 1.62 | 132x |
| `brms_gp_approx` | 7.25x | 34k | 0.0215 | 4.15 | 193x |
| `brms_hurdle_gamma` | 7.13x | 13.3k | 0.0184 | 2.42 | 131x |
| `logmesquite_logva` | 7.06x | 58.7k | 0.0189 | 2.02 | 107x |
| `mlumr_survival_relaxed` | 6.93x | 96.9k | 1.95 | 19 | 9.7x |
| `multinma_ndmm_mspline` | 6.86x | 35.4k | 0.182 | 27.7 | 153x |
| `walker_rw1_model_naive` | 6.42x | 453k | 1.26 | 11.4 | 9.03x |
| `oncobayes2_blrm_exnex_sa` | 6.31x | 25.3k | 0.0436 | 12.5 | 287x |
| `brms_gp_by_approx` | 5.95x | 37.2k | 0.0334 | 5.01 | 150x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.85x | 17.3k | 0.00913 | 2.27 | 249x |
| `brms_dist_sigma_re` | 5.68x | 29.4k | 0.0251 | 3.84 | 153x |
| `brms_dist_sigma` | 5.65x | 10.7k | 0.0137 | 2.68 | 195x |
| `election88_full` | 5.58x | 429k | 75.2 | 423 | 5.62x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.56x | 1.03M | 3.99 | 25.8 | 6.48x |
| `brms_arma` | 5.45x | 42.2k | 0.0424 | 3.37 | 79.4x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.45x | 192k | 10.2 | 75.9 | 7.41x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.41x | 163k | 8.64 | 67.2 | 7.77x |
| `brms_gr_by` | 5.41x | 33.2k | 0.0201 | 3.85 | 192x |
| `brms_hurdle_cumulative` | 5.21x | 11.2k | 0.0273 | 3.06 | 112x |
| `brms_gev` | 4.95x | 12.2k | 0.0235 | 2.68 | 114x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.94x | 34.3k | 0.184 | 13.1 | 71x |
| `brms_gp_matern32` | 4.87x | 133k | 0.813 | 10.4 | 12.8x |
| `brms_gr_student` | 4.85x | 52.2k | 0.0316 | 4.14 | 131x |
| `hbayesdm_gng_m4` | 4.64x | 67.7k | 5.77 | 33.6 | 5.83x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.62x | 44.4k | 1.02 | 6.58 | 6.44x |
| `logmesquite_logvolume` | 4.57x | 12.4k | 0.00996 | 1.8 | 181x |
| `ch11_m_pois` | 4.55x | 6.85k | 0.00809 | 1.4 | 173x |
| `normal_mixture` | 4.35x | 7.96k | 0.18 | 2.05 | 11.4x |
| `nn_rbm1bJ100` † | 4.13x | 5k | 586 | 2.43e+03 | 4.14x |
| `eight_schools_centered` | 4.02x | 32.4k | 0.012 | 1.92 | 160x |
| `radon_county` | 3.92x | 48.8k | 1.26 | 6.03 | 4.79x |
| `ch09_m9_3` | 3.82x | 10.8k | 0.00816 | 1.41 | 172x |
| `brms_hurdle_negbin` | 3.8x | 15.2k | 0.0488 | 2.39 | 48.9x |
| `brms_gp_by_gr` | 3.78x | 59.6k | 0.177 | 8.67 | 49.1x |
| `ch09_m9_2` | 3.65x | 46.7k | 0.00993 | 1.41 | 142x |
| `lsat_model` | 3.65x | 40.8k | 1.11 | 6.57 | 5.93x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.55x | 63.3k | 1.87 | 13.9 | 7.47x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.26x | 33.5k | 0.782 | 14.7 | 18.8x |
| `pilots` | 3.25x | 551k | 0.174 | 2.71 | 15.5x |
| `prophet` | 3.17x | 1.66M | 39.8 | 130 | 3.27x |
| `covid19imperial_v3` | 3.04x | 473k | 57.5 | 181 | 3.14x |
| `surgical_model` | 2.91x | 22.2k | 0.0146 | 2.23 | 153x |
| `cm_lba2` | 2.86x | 140k | 7.18 | 24.4 | 3.4x |
| `dugongs_model` | 2.71x | 33.4k | 0.0224 | 2.01 | 90x |
| `arma11` | 2.66x | 11.2k | 0.0332 | 1.97 | 59.3x |
| `losscurve_sislob` | 2.61x | 21.3k | 0.0302 | 3.18 | 105x |
| `brms_gp_expquad` | 2.53x | 52.4k | 0.327 | 7.39 | 22.6x |
| `ch11_m11_8` | 2.29x | 50.9k | 0.0206 | 1.89 | 91.8x |
| `one_comp_mm_elim_abs` | 2.29x | 18.9k | 4 | 11.3 | 2.81x |
| `brms_ar_cov` | 2.26x | 11.2k | 0.0427 | 6.2 | 145x |
| `cm_lnr` | 2.2x | 41.9k | 4.12 | 12.7 | 3.09x |
| `brms_gp` | 1.96x | 47.3k | 0.624 | 7.18 | 11.5x |
| `cm_lnr_bench` | 1.93x | 40.1k | 8.78 | 20.9 | 2.38x |
| `wells_daae_c_model` | 1.93x | 17.6k | 0.206 | 2.58 | 12.5x |
| `brms_discrete_weibull` | 1.85x | 31.8k | 0.0789 | 2.41 | 30.6x |
| `hbayesdm_igt_pvl_delta` | 1.68x | 112k | 3.58 | 9.98 | 2.79x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
