# Corpus benchmark evidence

Run `8bea4d8abb38f9eb`, started 2026-12-25T19:38:19Z, records 148 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/rel045-final-m3/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `8bea4d8abb38f9eb` (2026-12-25): 148 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 148 of 148 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 408x | 6.92k | 0.017 | 2.31 | 136x |
| `ch12_m12_3` | 202x | 10.8k | 0.0126 | 1.6 | 127x |
| `M0_model` | 129x | 7.46k | 0.0127 | 1.71 | 134x |
| `Mt_model` | 60.5x | 11k | 0.0189 | 2.68 | 142x |
| `aalto_poisson_simple` | 30.6x | 5.02k | 0.00955 | 1.56 | 163x |
| `arK` | 30.5x | 59.1k | 0.0353 | 2.54 | 72x |
| `gpcm_latent_reg_irt` | 22.5x | 69k | 5.2 | 107 | 20.5x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0545 | 2.04 | 37.3x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.26 | 50.4 | 22.3x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.6x | 100k | 2.89 | 63.7 | 22x |
| `radon_county_intercept` | 18.5x | 62.8k | 1.55 | 30.3 | 19.5x |
| `ctsem_ctsm_400` | 17x | 1.89M | 2.25e+03 | 3.84e+04 | 17.1x |
| `ctsem_ctsm` | 16.9x | 1.08M | 133 | 2.33e+03 | 17.6x |
| `grsm_latent_reg_irt` | 14.8x | 63.1k | 3.57 | 56.6 | 15.8x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.05 | 15.1 | 14.4x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.32 | 30.3 | 13x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 4.91 | 62.3 | 12.7x |
| `brms_hurdle_lognormal` | 11.6x | 12.5k | 0.0146 | 2.42 | 166x |
| `brms_logistic_normal` | 11x | 13.6k | 0.0375 | 5.58 | 149x |
| `brms_mv_rescor` | 10x | 13.3k | 0.023 | 5.25 | 229x |
| `logearn_height` | 9.52x | 138k | 0.168 | 3.13 | 18.6x |
| `dogs` | 9.47x | 20.7k | 0.167 | 4.06 | 24.4x |
| `earn_height` | 9.17x | 150k | 0.182 | 3.32 | 18.2x |
| `kidscore_momhsiq` | 8.68x | 90.5k | 0.0761 | 2.33 | 30.6x |
| `normal_mixture_k` | 8.54x | 243k | 11.2 | 97.4 | 8.73x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.94x | 8.49k | 0.0106 | 2.54 | 240x |
| `brms_mo_simo_prior` | 7.91x | 21.3k | 0.0183 | 2.88 | 157x |
| `brms_mono` | 7.81x | 20.4k | 0.0177 | 2.85 | 161x |
| `brms_nl_noloop` | 7.44x | 52.6k | 0.0238 | 2.87 | 120x |
| `brms_gp_approx` | 7.35x | 34k | 0.0214 | 4.15 | 194x |
| `hdbayes_pwe_npp` | 7.28x | 28.1k | 0.0472 | 3.78 | 80.1x |
| `brms_hurdle_gamma` | 7.05x | 13.3k | 0.018 | 2.42 | 134x |
| `brms_lognormal` | 6.95x | 8.28k | 0.0113 | 2.55 | 226x |
| `brms_invgaussian` | 6.68x | 16.3k | 0.0149 | 2.55 | 172x |
| `kidscore_momiq` | 6.62x | 60.1k | 0.0455 | 1.87 | 41.1x |
| `brms_mm_weights` | 6.32x | 27.8k | 0.019 | 3.57 | 188x |
| `brms_me` | 6.29x | 57.9k | 0.0298 | 3.07 | 103x |
| `brms_mm` | 6.28x | 26.6k | 0.0187 | 3.57 | 190x |
| `oncobayes2_blrm_exnex_sa` | 6.25x | 25.3k | 0.0481 | 12.5 | 260x |
| <code>eight_schools_</code><br><code>noncentered</code> | 6.03x | 17.3k | 0.00955 | 2.27 | 238x |
| `brms_gp_by_approx` | 5.95x | 37.2k | 0.0333 | 5.01 | 150x |
| `ch09_mp` | 5.87x | 38.9k | 0.00896 | 1.16 | 130x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.77x | 23.8k | 0.0741 | 2.6 | 35.1x |
| `brms_mixture` | 5.75x | 303k | 0.372 | 5.74 | 15.4x |
| `brms_mv_shared_re` | 5.72x | 36.8k | 0.0345 | 6.17 | 179x |
| `brms_me2_nomecor` | 5.7x | 50.4k | 0.041 | 3.41 | 83.3x |
| `brms_mmc` | 5.67x | 35.4k | 0.0357 | 6.07 | 170x |
| `election88_full` | 5.6x | 429k | 75.1 | 421 | 5.61x |
| `GLM_Binomial_model` | 5.51x | 13.3k | 0.0125 | 2.3 | 184x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.49x | 1.03M | 3.98 | 25.7 | 6.46x |
| `aalto_lin` | 5.49x | 18.2k | 0.0103 | 2.04 | 197x |
| `aalto_lin_std` | 5.46x | 11k | 0.0105 | 2.28 | 217x |
| `brms_gr_by` | 5.41x | 33.2k | 0.0196 | 3.85 | 196x |
| `brms_gauss_re` | 5.41x | 41.3k | 0.0462 | 3.95 | 85.4x |
| `brms_hurdle_cumulative` | 5.3x | 11.2k | 0.0266 | 3.06 | 115x |
| `brms_mixture_theta` | 5.12x | 80.4k | 0.146 | 4.07 | 27.8x |
| `brms_index_mi` | 5.07x | 18.6k | 0.0176 | 3.09 | 175x |
| `brms_gr_student` | 4.97x | 52.2k | 0.0313 | 4.14 | 132x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.92x | 34.3k | 0.183 | 13.1 | 71.2x |
| `brms_mi_trunc_lb` | 4.9x | 37.9k | 0.0637 | 3.52 | 55.2x |
| `brms_gp_matern32` | 4.87x | 133k | 0.81 | 10.3 | 12.7x |
| `brms_gev` | 4.85x | 12.2k | 0.0239 | 2.68 | 112x |
| `brms_hurdle_pois` | 4.78x | 10.4k | 0.0204 | 2.22 | 109x |
| `brms_re_bern` | 4.66x | 27.4k | 0.0198 | 3.54 | 178x |
| `GLMM1_model` | 4.64x | 32.8k | 0.247 | 3.32 | 13.5x |
| `brms_nlf` | 4.62x | 9.42k | 0.0156 | 2.82 | 181x |
| `hbayesdm_gng_m4` | 4.58x | 67.7k | 5.78 | 33.2 | 5.75x |
| `brms_multinomial` | 4.58x | 12.9k | 0.0401 | 3.03 | 75.6x |
| `ch11_m_pois` | 4.53x | 6.85k | 0.00819 | 1.4 | 171x |
| `brms_me2` | 4.51x | 71.6k | 0.0818 | 5.99 | 73.2x |
| `normal_mixture` | 4.37x | 7.96k | 0.177 | 2.03 | 11.5x |
| `stanguide_copula` | 4.25x | 13.5k | 0.0893 | 4.19 | 46.9x |
| `aalto_grp_prior_mean` | 4.17x | 19.3k | 0.0107 | 2.14 | 200x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 584 | 2.39e+03 | 4.1x |
| `ch09_m9_2` | 4.07x | 46.7k | 0.00985 | 1.41 | 143x |
| `aalto_grp_aov` | 4.04x | 12.5k | 0.00895 | 2.03 | 227x |
| `eight_schools_centered` | 4.02x | 32.4k | 0.0117 | 1.92 | 165x |
| `Mh_model` | 3.95x | 53.8k | 0.548 | 4.41 | 8.04x |
| `radon_county` | 3.91x | 48.8k | 1.26 | 6.05 | 4.82x |
| `Mth_model` | 3.87x | 33.9k | 0.907 | 6.88 | 7.58x |
| `brms_ma` | 3.84x | 11.1k | 0.019 | 3.14 | 165x |
| `ctsem_ctsm_post4_100` | 3.78x | 616k | 7.39e+03 | 2.8e+04 | 3.78x |
| `brms_hurdle_negbin` | 3.75x | 15.2k | 0.0494 | 2.39 | 48.4x |
| `dogs_log` | 3.72x | 12.1k | 0.158 | 2.74 | 17.3x |
| `ch11_m11_9` | 3.72x | 5.08k | 0.00821 | 1.49 | 181x |
| `brms_gp_by_gr` | 3.69x | 59.6k | 0.181 | 8.66 | 47.8x |
| `brms_mi_nhanes` | 3.59x | 312k | 0.18 | 4.17 | 23.2x |
| `dogs_nonhierarchical` | 3.54x | 56.4k | 0.711 | 8.87 | 12.5x |
| `accel_gp` | 3.52x | 1.5M | 4 | 18.7 | 4.68x |
| `Survey_model` | 3.51x | 11.1k | 0.224 | 2.66 | 11.9x |
| `Mtbh_model` | 3.49x | 34.3k | 0.471 | 5.82 | 12.4x |
| `pilots` | 3.38x | 551k | 0.174 | 2.7 | 15.6x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0233 | 3.03 | 130x |
| `brms_negbin_re` | 3.35x | 66.7k | 0.27 | 4.81 | 17.8x |
| `stanguide_cjs_history` | 3.27x | 60.8k | 0.0157 | 1.86 | 119x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.27x | 33.5k | 0.789 | 14.7 | 18.6x |
| `aalto_binomb` | 3.25x | 5.61k | 0.00788 | 1.28 | 162x |
| `accel_splines` | 3.23x | 1.86M | 5.62 | 21.8 | 3.88x |
| `prophet` | 3.19x | 1.66M | 39.7 | 129 | 3.25x |
| `covid19imperial_v3` | 3.07x | 473k | 56.2 | 178 | 3.17x |
| `covid19imperial_v2` | 3.05x | 473k | 56.4 | 179 | 3.17x |
| `arma11` | 2.95x | 11.2k | 0.0305 | 1.96 | 64.3x |
| `GLMM_Poisson_model` | 2.92x | 75.6k | 0.0543 | 3.02 | 55.7x |
| `brms_mi_lognormal` | 2.91x | 14.8k | 0.0221 | 3.47 | 157x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.85x | 99.2k | 0.802 | 4.68 | 5.84x |
| `ch11_m11_10` | 2.77x | 10.7k | 0.0125 | 2.24 | 179x |
| `diamonds` | 2.75x | 1.51M | 18.4 | 52.7 | 2.87x |
| `stanguide_changepoint` | 2.7x | 7.05k | 0.709 | 4.03 | 5.68x |
| `aalto_lin_std_t` | 2.66x | 13k | 0.0121 | 2.53 | 209x |
| `cm_logstudent` | 2.65x | 2.02M | 20.2 | 57 | 2.82x |
| `hdbayes_lm_npp` | 2.65x | 88.7k | 0.0934 | 6.49 | 69.5x |
| `GLM_Poisson_model` | 2.6x | 29.5k | 0.0207 | 2.31 | 112x |
| `brms_gp_expquad` | 2.58x | 52.4k | 0.321 | 7.38 | 23x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.87 | 12.7 | 4.41x |
| `brms_negbin_fixed` | 2.47x | 19.4k | 0.0829 | 2.59 | 31.3x |
| `cm_logweibull` | 2.45x | 90.4k | 1.42 | 6.5 | 4.57x |
| `brms_mi` | 2.44x | 15.1k | 0.0156 | 2.72 | 174x |
| `Mb_model` | 2.43x | 11k | 0.257 | 2.84 | 11x |
| `hbayesdm_prl_rp` | 2.4x | 49.6k | 4.39 | 14.1 | 3.22x |
| `ch09_m9_5` | 2.4x | 398k | 0.0607 | 1.57 | 25.9x |
| `brms_negbinomial` | 2.37x | 1.49M | 0.951 | 4.45 | 4.68x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.0213 | 1.89 | 89.1x |
| `one_comp_mm_elim_abs` | 2.3x | 18.9k | 3.96 | 11.3 | 2.85x |
| `Rate_5_model` | 2.28x | 5.33k | 0.00884 | 1.38 | 157x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0105 | 1.81 | 172x |
| `Rate_3_model` | 2.19x | 5.2k | 0.00803 | 1.28 | 160x |
| `brms_mv_norescor` | 2.17x | 11.6k | 0.0143 | 2.3 | 160x |
| `gp_regr` | 2.16x | 8.82k | 0.0227 | 4.79 | 211x |
| `dugongs_model` | 2.16x | 33.4k | 0.0255 | 2.01 | 78.8x |
| `cm_rdm` | 2.12x | 67.7k | 7.95 | 20.3 | 2.55x |
| `cm_weibull` | 2.1x | 2.03M | 31.1 | 68.7 | 2.21x |
| `ch11_m11_7` | 2.09x | 7.03k | 0.00914 | 1.77 | 194x |
| `brms_mv_subset` | 2.07x | 12.1k | 0.014 | 2.31 | 165x |
| `ch11_m11_5` | 2.01x | 29.3k | 0.229 | 2.49 | 10.8x |
| `ch11_m11_6` | 1.98x | 16.7k | 0.0167 | 1.98 | 119x |
| `aalto_binom2` | 1.97x | 7.7k | 0.00859 | 1.39 | 161x |
| `Rate_2_model` | 1.95x | 7.31k | 0.00904 | 1.42 | 157x |
| `Rate_1_model` | 1.94x | 4.69k | 0.00836 | 1.25 | 150x |
| `brms_gp` | 1.92x | 47.3k | 0.622 | 7.18 | 11.6x |
| `aalto_binom` | 1.91x | 5.11k | 0.00761 | 1.25 | 165x |
| `brms_gaussian` | 1.89x | 10.9k | 0.0109 | 2.11 | 193x |
| `stanguide_ode_adjoint` | 1.87x | 23.4k | 3.38 | 9.66 | 2.85x |
| `ch11_m11_11` | 1.87x | 143k | 0.0609 | 2.68 | 43.9x |
| `Rate_4_model` | 1.78x | 8.3k | 0.0085 | 1.39 | 164x |
| `ch11_m11_4` | 1.75x | 16.5k | 0.122 | 2.17 | 17.8x |
| `aalto_bern` | 1.73x | 5.11k | 0.00881 | 1.44 | 163x |
| `hbayesdm_igt_pvl_delta` | 1.6x | 112k | 3.64 | 9.86 | 2.71x |
| `ch12_m12_2` | 1.59x | 64.2k | 0.0565 | 3.14 | 55.6x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
