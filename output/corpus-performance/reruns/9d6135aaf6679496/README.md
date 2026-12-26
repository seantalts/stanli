# Corpus benchmark evidence

Run `9d6135aaf6679496`, started 2026-12-26T21:18:56Z, records 146 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave-d-m3-r1.tsv.run`; these larger artifacts are not hosted with this report.

Run `9d6135aaf6679496` (2026-12-26): 146 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 146 of 146 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 403x | 6.92k | 0.0179 | 2.31 | 129x |
| `nes_logit_model` | 58.4x | 17.8k | 0.00975 | 2.06 | 212x |
| `radon_pooled` | 33.7x | 9.33k | 0.118 | 4.85 | 41.2x |
| `arK` | 30.5x | 59.1k | 0.0348 | 2.54 | 72.9x |
| `aalto_poisson_simple` | 30.4x | 5.02k | 0.00866 | 1.56 | 180x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 22.6x | 100k | 2.81 | 64.9 | 23.1x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22.4x | 77.7k | 2.19 | 50.4 | 23x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 18.9x | 50.6k | 1.29 | 25.7 | 20x |
| `radon_county_intercept` | 18.8x | 62.8k | 1.58 | 31 | 19.6x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 18.5x | 81.2k | 2.08 | 40.2 | 19.3x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 18.5x | 52.9k | 1.33 | 26.1 | 19.6x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 18.3x | 102k | 2.59 | 49.4 | 19.1x |
| `brms_asymlaplace` | 15.7x | 23.4k | 0.0169 | 2.45 | 145x |
| `brms_custom_vreal` | 14.8x | 10.2k | 0.0114 | 2.34 | 205x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.5x | 68.5k | 1.58 | 23 | 14.6x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.5x | 47.3k | 1.08 | 16 | 14.8x |
| `dogs` | 12.6x | 20.7k | 0.132 | 4.09 | 30.8x |
| `multi_occupancy` | 12.3x | 98.9k | 0.564 | 11.3 | 20.1x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.2x | 125k | 5.01 | 63.4 | 12.7x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.2x | 59.7k | 2.4 | 31 | 12.9x |
| `brms_hurdle_lognormal` | 11.8x | 12.5k | 0.0151 | 2.42 | 160x |
| `brms_logistic_normal` | 11.1x | 13.6k | 0.0382 | 5.58 | 146x |
| `kidscore_interaction_c2` | 10.6x | 17.7k | 0.0252 | 1.95 | 77.3x |
| `nes` | 10.6x | 90.8k | 0.669 | 8.84 | 13.2x |
| `walker_rw1_model` | 9.94x | 16.9k | 0.163 | 6.05 | 37.1x |
| `logearn_height` | 9.5x | 138k | 0.169 | 3.15 | 18.6x |
| `rats_model` | 9.29x | 54.5k | 0.0422 | 2.15 | 50.8x |
| `earn_height` | 9.23x | 150k | 0.18 | 3.31 | 18.4x |
| `normal_mixture_k` | 8.66x | 243k | 11.3 | 101 | 8.88x |
| `cm_ddm` | 8.65x | 44.5k | 315 | 2.72e+03 | 8.65x |
| `logmesquite_logvash` | 8.08x | 93.7k | 0.0285 | 2.3 | 80.6x |
| `logmesquite` | 8.03x | 56.4k | 0.0241 | 2.02 | 83.9x |
| `logmesquite_logvas` | 8x | 92.3k | 0.0327 | 2.36 | 72.2x |
| `mesquite` | 7.95x | 160k | 0.0496 | 2.18 | 44x |
| `brms_fcor` | 7.92x | 9.87k | 0.0267 | 3.93 | 147x |
| `sesame_one_pred_a` | 7.6x | 15.5k | 0.0134 | 1.62 | 121x |
| `brms_gp_approx` | 7.29x | 34k | 0.0215 | 4.15 | 193x |
| `brms_hurdle_gamma` | 7.09x | 13.3k | 0.0174 | 2.42 | 139x |
| `brms_lognormal` | 6.97x | 8.28k | 0.0113 | 2.55 | 226x |
| `logmesquite_logva` | 6.91x | 58.7k | 0.0189 | 2.02 | 107x |
| `multinma_ndmm_mspline` | 6.88x | 35.4k | 0.179 | 27.7 | 155x |
| `mlumr_survival_relaxed` | 6.84x | 96.9k | 1.99 | 19.1 | 9.57x |
| `brms_invgaussian` | 6.62x | 16.3k | 0.015 | 2.55 | 170x |
| `walker_rw1_model_naive` | 6.36x | 453k | 1.27 | 11.4 | 9.02x |
| `brms_me` | 6.34x | 57.9k | 0.03 | 3.07 | 102x |
| `oncobayes2_blrm_exnex_sa` | 6.19x | 25.3k | 0.0441 | 12.5 | 283x |
| <code>eight_schools_</code><br><code>noncentered</code> | 6.04x | 17.3k | 0.00991 | 2.27 | 229x |
| `ch09_mp` | 6.01x | 38.9k | 0.00839 | 1.16 | 139x |
| `brms_me2_nomecor` | 6.01x | 50.4k | 0.0413 | 3.42 | 82.7x |
| `brms_gp_by_approx` | 6x | 37.2k | 0.034 | 5.01 | 147x |
| `brms_dist_sigma_re` | 5.83x | 29.4k | 0.0235 | 3.84 | 163x |
| `brms_mixture` | 5.76x | 303k | 0.373 | 5.74 | 15.4x |
| `aalto_lin` | 5.69x | 18.2k | 0.00934 | 2.04 | 218x |
| `brms_arma` | 5.69x | 42.2k | 0.0414 | 3.37 | 81.4x |
| `brms_dist_sigma` | 5.67x | 10.7k | 0.0131 | 2.68 | 205x |
| `aalto_lin_std` | 5.66x | 11k | 0.00939 | 2.28 | 243x |
| `election88_full` | 5.58x | 429k | 74.5 | 420 | 5.64x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.55x | 1.03M | 4.03 | 25.9 | 6.44x |
| `brms_gauss_re` | 5.53x | 41.3k | 0.0468 | 3.95 | 84.4x |
| `brms_gr_by` | 5.44x | 33.2k | 0.0209 | 3.85 | 185x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.41x | 163k | 8.61 | 66.7 | 7.75x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.37x | 192k | 10.2 | 75.1 | 7.35x |
| `brms_hurdle_cumulative` | 5.31x | 11.2k | 0.0269 | 3.06 | 114x |
| `brms_index_mi` | 5x | 18.6k | 0.0191 | 3.09 | 161x |
| `brms_gev` | 4.99x | 12.2k | 0.0235 | 2.68 | 114x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.94x | 34.3k | 0.185 | 13.1 | 70.7x |
| `brms_mi_trunc_lb` | 4.92x | 37.9k | 0.0613 | 3.51 | 57.3x |
| `brms_gr_student` | 4.89x | 52.2k | 0.0313 | 4.14 | 132x |
| `brms_gp_matern32` | 4.87x | 133k | 0.808 | 10.4 | 12.8x |
| `brms_hurdle_pois` | 4.79x | 10.4k | 0.0208 | 2.22 | 107x |
| `ch11_m_pois` | 4.68x | 6.85k | 0.0085 | 1.4 | 164x |
| `hbayesdm_gng_m4` | 4.62x | 67.7k | 5.72 | 33.3 | 5.82x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.61x | 44.4k | 1.01 | 6.51 | 6.44x |
| `brms_me2` | 4.51x | 71.6k | 0.0817 | 5.99 | 73.4x |
| `logmesquite_logvolume` | 4.46x | 12.4k | 0.00998 | 1.8 | 181x |
| `normal_mixture` | 4.31x | 7.96k | 0.183 | 2.05 | 11.2x |
| `ch09_m9_2` | 4.31x | 46.7k | 0.00978 | 1.41 | 144x |
| `ch09_m9_3` | 4.2x | 10.8k | 0.00815 | 1.41 | 173x |
| `nn_rbm1bJ100` † | 4.19x | 5k | 612 | 2.56e+03 | 4.18x |
| `aalto_grp_prior_mean` | 4.19x | 19.3k | 0.0118 | 2.14 | 182x |
| `brms_ma` | 4.08x | 11.1k | 0.0183 | 3.14 | 172x |
| `eight_schools_centered` | 4x | 32.4k | 0.011 | 1.92 | 175x |
| `aalto_grp_aov` | 3.95x | 12.5k | 0.00954 | 2.03 | 213x |
| `radon_county` | 3.94x | 48.8k | 1.27 | 6.1 | 4.81x |
| `brms_hurdle_negbin` | 3.77x | 15.2k | 0.0498 | 2.39 | 48x |
| `lsat_model` | 3.7x | 40.8k | 1.1 | 6.6 | 6.01x |
| `brms_gp_by_gr` | 3.67x | 59.6k | 0.182 | 8.67 | 47.7x |
| `brms_gamma` | 3.65x | 9.45k | 0.0133 | 2.6 | 196x |
| `accel_gp` | 3.57x | 1.5M | 4.02 | 19 | 4.72x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.55x | 63.3k | 1.88 | 13.9 | 7.41x |
| `brms_mi_nhanes` | 3.54x | 312k | 0.181 | 4.17 | 23.1x |
| `Survey_model` | 3.52x | 11.1k | 0.226 | 2.66 | 11.8x |
| `aalto_grp_prior_mean_var` | 3.36x | 59.3k | 0.0229 | 3.03 | 133x |
| `aalto_binomb` | 3.3x | 5.61k | 0.00858 | 1.28 | 149x |
| `ch09_m9_1_chains4` | 3.27x | 11.3k | 0.0182 | 2.04 | 112x |
| `accel_splines` | 3.27x | 1.86M | 5.6 | 22 | 3.93x |
| `ch09_m9_1` | 3.25x | 11.3k | 0.018 | 2.04 | 113x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.23x | 33.5k | 0.798 | 14.7 | 18.4x |
| `pilots` | 3.22x | 551k | 0.182 | 2.72 | 15x |
| `prophet` | 3.15x | 1.66M | 41.8 | 135 | 3.23x |
| `cm_bisa` | 3.04x | 27.9k | 0.443 | 4.45 | 10x |
| `covid19imperial_v3` | 3x | 473k | 56.9 | 177 | 3.12x |
| `brms_mi_lognormal` | 2.93x | 14.8k | 0.0209 | 3.47 | 166x |
| `surgical_model` | 2.9x | 22.2k | 0.0135 | 2.23 | 166x |
| `arma11` | 2.86x | 11.2k | 0.0311 | 1.97 | 63.3x |
| `ch11_m11_10` | 2.85x | 10.7k | 0.0112 | 2.24 | 199x |
| `cm_lba2` | 2.82x | 140k | 7.23 | 24.1 | 3.33x |
| `nn_rbm1bJ10` | 2.79x | 2.03M | 148 | 418 | 2.82x |
| `cm_logstudent` | 2.71x | 2.02M | 19.5 | 56.3 | 2.89x |
| `losscurve_sislob` | 2.67x | 21.3k | 0.0315 | 3.18 | 101x |
| `aalto_lin_std_t` | 2.66x | 13k | 0.0118 | 2.53 | 214x |
| `dugongs_model` | 2.6x | 33.4k | 0.0217 | 2.01 | 92.8x |
| `brms_frechet` | 2.58x | 33.2k | 0.0486 | 2.9 | 59.7x |
| `cm_loggamma` | 2.56x | 226k | 5 | 16.1 | 3.21x |
| `brms_gp_expquad` | 2.54x | 52.4k | 0.33 | 7.39 | 22.4x |
| `ch09_m9_5` | 2.43x | 398k | 0.0614 | 1.57 | 25.6x |
| `brms_mi` | 2.41x | 15.1k | 0.0169 | 2.72 | 161x |
| `cm_logweibull` | 2.41x | 90.4k | 1.39 | 6.39 | 4.59x |
| `ch09_m9_4` | 2.39x | 1.55M | 0.213 | 1.93 | 9.06x |
| `brms_exgaussian` | 2.35x | 25.1k | 0.0319 | 2.8 | 87.9x |
| `brms_dirichlet` | 2.32x | 12.6k | 0.0836 | 3.38 | 40.4x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.0208 | 1.89 | 90.9x |
| `brms_ar_cov` | 2.29x | 11.2k | 0.0421 | 6.2 | 147x |
| `one_comp_mm_elim_abs` | 2.26x | 18.9k | 4.13 | 11.7 | 2.82x |
| `aalto_gpareto` | 2.24x | 9.37k | 0.0101 | 1.81 | 179x |
| `cm_choco` | 2.23x | 15.1k | 0.543 | 4.83 | 8.89x |
| `cm_lnr` | 2.19x | 41.9k | 4.09 | 12.7 | 3.1x |
| `cm_rdm` | 2.17x | 67.7k | 7.75 | 20.2 | 2.61x |
| `ch11_m11_7` | 2.1x | 7.03k | 0.00914 | 1.77 | 194x |
| `cm_weibull` | 2.07x | 2.03M | 30.9 | 66.8 | 2.16x |
| `multinma_smoking_re` | 2.06x | 120k | 0.201 | 16.5 | 82.1x |
| `aalto_binom2` | 2.04x | 7.7k | 0.00979 | 1.39 | 142x |
| `ch11_m11_5` | 2x | 29.3k | 0.23 | 2.49 | 10.8x |
| `ch11_m11_6` | 1.99x | 16.7k | 0.0164 | 1.98 | 121x |
| `cm_lognormal` | 1.98x | 68k | 2.71 | 8.67 | 3.2x |
| `cm_lnr_bench` | 1.97x | 40.1k | 8.47 | 20.6 | 2.44x |
| `wells_daae_c_model` | 1.94x | 17.6k | 0.204 | 2.58 | 12.6x |
| `aalto_binom` | 1.92x | 5.11k | 0.00797 | 1.25 | 157x |
| `brms_gaussian` | 1.92x | 10.9k | 0.0114 | 2.11 | 185x |
| `brms_gp` | 1.91x | 47.3k | 0.624 | 7.17 | 11.5x |
| `ch11_m11_11` | 1.9x | 143k | 0.0609 | 2.68 | 43.9x |
| `brms_discrete_weibull` | 1.86x | 31.8k | 0.0789 | 2.41 | 30.6x |
| `cm_betagate` | 1.8x | 11.8k | 0.38 | 3.72 | 9.78x |
| `aalto_bern` | 1.76x | 5.11k | 0.00856 | 1.44 | 168x |
| `ch11_m11_4` | 1.72x | 16.5k | 0.123 | 2.17 | 17.7x |
| `hbayesdm_igt_pvl_delta` | 1.66x | 112k | 3.54 | 9.86 | 2.79x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
