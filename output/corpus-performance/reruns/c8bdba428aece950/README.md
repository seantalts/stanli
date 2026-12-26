# Corpus benchmark evidence

Run `c8bdba428aece950`, started 2026-12-26T03:13:21Z, records 164 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/v045-final-m3/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `c8bdba428aece950` (2026-12-26): 164 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 164 of 164 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 409x | 6.92k | 0.0177 | 2.31 | 130x |
| `M0_model` | 128x | 7.46k | 0.0124 | 1.7 | 137x |
| `Mt_model` | 60.1x | 11k | 0.0188 | 2.68 | 142x |
| `dogs_hierarchical` | 21.8x | 9.37k | 0.0557 | 2.03 | 36.5x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.21 | 49.4 | 22.3x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.3x | 100k | 2.87 | 62.8 | 21.9x |
| `ch12_m12_6` | 19x | 111k | 17.7 | 316 | 17.9x |
| `ch12_m12_7` | 18.8x | 48.6k | 6.82 | 131 | 19.2x |
| `radon_county_intercept` | 18.4x | 62.8k | 1.55 | 29.9 | 19.3x |
| `ch12_m12_5` | 17.9x | 37.4k | 5.66 | 104 | 18.4x |
| `brms_zi_asymlaplace` | 17.4x | 28.3k | 0.0178 | 2.54 | 142x |
| `ctsem_ctsm_400` | 17.1x | 1.89M | 2.25e+03 | 3.8e+04 | 16.9x |
| `ctsem_ctsm` | 16.8x | 1.08M | 132 | 2.32e+03 | 17.6x |
| `brms_custom_vreal` | 14.4x | 10.2k | 0.012 | 2.34 | 195x |
| `ch14_m14_5` | 13.4x | 12k | 0.0195 | 1.88 | 96.7x |
| `dogs` | 12.2x | 20.7k | 0.131 | 4.05 | 31x |
| `ch09_m5_8s` | 11.3x | 1.37M | 0.278 | 4.81 | 17.3x |
| `kidscore_interaction_z` | 10.8x | 24k | 0.0302 | 2.08 | 69.1x |
| `ch09_m5_8s2` | 10.7x | 1.11M | 0.238 | 4.21 | 17.7x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0234 | 1.94 | 83x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0245 | 1.95 | 79.6x |
| `kidscore_mom_work` | 10.2x | 40.5k | 0.0449 | 2.08 | 46.3x |
| `kidscore_interaction` | 10.1x | 178k | 0.172 | 3.44 | 20x |
| `walker_rw1_model` | 9.8x | 16.9k | 0.163 | 6.01 | 37x |
| `ch14_m14_4` | 9.67x | 9.05k | 0.0146 | 1.76 | 120x |
| `ch14_m14_4x` | 9.63x | 9.05k | 0.0154 | 1.76 | 114x |
| `logearn_height` | 9.48x | 138k | 0.17 | 3.13 | 18.5x |
| `log10earn_height` | 9.38x | 143k | 0.172 | 3.13 | 18.1x |
| `brms_fcor` | 9.1x | 9.87k | 0.0251 | 3.93 | 156x |
| `kidscore_momhsiq` | 8.59x | 90.5k | 0.0755 | 2.31 | 30.6x |
| `normal_mixture_k` | 8.53x | 243k | 11.1 | 97.2 | 8.73x |
| `brms_weights` | 8.35x | 9.98k | 0.0134 | 2.33 | 174x |
| `brms_zi_poisson` | 8.3x | 11.5k | 0.0206 | 2.2 | 107x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.55x | 8.49k | 0.0107 | 2.54 | 239x |
| `sesame_one_pred_a` | 7.37x | 15.5k | 0.0138 | 1.62 | 117x |
| `brms_gp_approx` | 7.36x | 34k | 0.0211 | 4.15 | 197x |
| `hdbayes_pwe_npp` | 7.33x | 28.1k | 0.0496 | 3.78 | 76.3x |
| `ch13_m13_7nc` | 7.01x | 7.88k | 0.00716 | 1.21 | 169x |
| `brms_wiener` | 6.81x | 14.7k | 0.0659 | 2.86 | 43.3x |
| `brms_zi_binomial` | 6.64x | 10.2k | 0.0164 | 2.24 | 136x |
| `brms_zi_negbin` | 6.23x | 20.5k | 0.0358 | 2.37 | 66.3x |
| `walker_rw1_model_naive` | 6.2x | 453k | 1.27 | 11.1 | 8.76x |
| `kidscore_momhs` | 6.19x | 24.8k | 0.0233 | 1.73 | 74.4x |
| `oncobayes2_blrm_exnex_sa` | 6.13x | 25.3k | 0.0412 | 12.5 | 303x |
| `brms_cumulative_cauchit` | 6.04x | 20.7k | 0.0229 | 2.56 | 112x |
| `ch09_mp` | 5.97x | 38.9k | 0.00859 | 1.16 | 135x |
| `brms_gp_by_approx` | 5.91x | 37.2k | 0.033 | 5.01 | 152x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.79x | 23.8k | 0.0744 | 2.6 | 35x |
| `seeds_centered_model` | 5.68x | 41.5k | 0.0239 | 2.75 | 115x |
| `GLM_Binomial_model` | 5.62x | 13.3k | 0.0123 | 2.3 | 186x |
| `aalto_lin` | 5.53x | 18.2k | 0.0101 | 2.04 | 202x |
| `aalto_lin_std` | 5.53x | 11k | 0.00962 | 2.28 | 237x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.51x | 1.03M | 3.99 | 25.6 | 6.4x |
| `brms_cox_cens` | 5.43x | 22.1k | 0.0236 | 4.03 | 171x |
| `brms_gauss_re` | 5.43x | 41.3k | 0.0455 | 3.94 | 86.7x |
| `dogs_log` | 5.3x | 12.1k | 0.116 | 2.73 | 23.5x |
| `brms_gev` | 5.06x | 12.2k | 0.0236 | 2.68 | 114x |
| `ldaK2` | 4.97x | 19.8k | 0.461 | 4.8 | 10.4x |
| `ch13_m13_7` | 4.96x | 19.9k | 0.00815 | 1.18 | 144x |
| `brms_gp_matern32` | 4.87x | 133k | 0.808 | 10.3 | 12.8x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.87x | 34.3k | 0.185 | 13 | 70.4x |
| `brms_cumulative_probit` | 4.83x | 13.7k | 0.0234 | 2.63 | 112x |
| `seeds_model` | 4.83x | 38.4k | 0.0225 | 2.49 | 111x |
| `seeds_stanified_model` | 4.7x | 42.2k | 0.0247 | 2.41 | 97.4x |
| `ch14_m14_1` | 4.66x | 37.6k | 0.0675 | 6.71 | 99.4x |
| `GLMM1_model` | 4.59x | 32.8k | 0.247 | 3.33 | 13.5x |
| `kilpisjarvi` | 4.49x | 1.12M | 0.186 | 2.34 | 12.6x |
| `normal_mixture` | 4.29x | 7.96k | 0.178 | 2.03 | 11.4x |
| `stanguide_copula` | 4.27x | 13.5k | 0.091 | 4.19 | 46x |
| `ldaK5` | 4.15x | 1.76M | 2.58e+03 | 1.08e+04 | 4.17x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 582 | 2.38e+03 | 4.1x |
| `aalto_grp_prior_mean` | 4.07x | 19.3k | 0.011 | 2.14 | 194x |
| `Mh_model` | 3.97x | 53.8k | 0.537 | 4.37 | 8.13x |
| `radon_county` | 3.91x | 48.8k | 1.25 | 6.06 | 4.84x |
| `ch11_m11_9` | 3.83x | 5.08k | 0.00847 | 1.49 | 175x |
| `Mth_model` | 3.82x | 33.9k | 0.899 | 6.81 | 7.57x |
| `ch09_m9_3` | 3.74x | 10.8k | 0.00854 | 1.41 | 165x |
| `ctsem_ctsm_post4_100` | 3.7x | 616k | 7.39e+03 | 2.74e+04 | 3.71x |
| `ch09_m9_2` | 3.65x | 46.7k | 0.011 | 1.41 | 128x |
| `hierarchical_gp` | 3.61x | 352k | 4.31 | 24.2 | 5.63x |
| `bym2_offset_only` | 3.61x | 202k | 6.08 | 25.2 | 4.14x |
| `sir` | 3.57x | 127k | 9.16 | 35.4 | 3.87x |
| `Survey_model` | 3.54x | 11.1k | 0.222 | 2.66 | 11.9x |
| `Mtbh_model` | 3.5x | 34.3k | 0.469 | 5.8 | 12.4x |
| `brms_gamma` | 3.49x | 9.45k | 0.0142 | 2.6 | 183x |
| `soil_incubation` | 3.46x | 203k | 2.73 | 11.7 | 4.29x |
| `dogs_nonhierarchical` | 3.41x | 56.4k | 0.732 | 8.82 | 12.1x |
| `brms_zoi_beta` | 3.39x | 12.1k | 0.035 | 2.57 | 73.5x |
| `hmm_drive_1` | 3.33x | 39.6k | 1.86 | 10.1 | 5.41x |
| `stanguide_cjs_history` | 3.3x | 60.8k | 0.0157 | 1.86 | 119x |
| `brms_zi_beta` | 3.29x | 10.2k | 0.0313 | 2.53 | 80.9x |
| `aalto_binomb` | 3.28x | 5.61k | 0.00836 | 1.28 | 153x |
| `pilots` | 3.26x | 551k | 0.171 | 2.69 | 15.8x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.16x | 33.5k | 0.777 | 14.6 | 18.8x |
| `ch09_m9_1` | 3.16x | 11.3k | 0.018 | 2.04 | 114x |
| `ch09_m9_1_chains4` | 3.12x | 11.3k | 0.0179 | 2.04 | 114x |
| `prophet` | 3.12x | 1.66M | 39.7 | 126 | 3.18x |
| `hier_2pl` | 3.06x | 59.4k | 8.52 | 32.2 | 3.78x |
| `covid19imperial_v2` | 3.05x | 473k | 56.4 | 178 | 3.16x |
| `covid19imperial_v3` | 3.04x | 473k | 57 | 180 | 3.15x |
| `irt_2pl` | 3.02x | 61.4k | 0.743 | 5.16 | 6.95x |
| `ch14_m14_10` | 2.97x | 11.2k | 1.75 | 8.33 | 4.77x |
| `hmm_gaussian` | 2.96x | 63.9k | 6.34 | 22.2 | 3.51x |
| `brms_cumulative` | 2.94x | 9.89k | 0.0822 | 2.82 | 34.3x |
| `GLMM_Poisson_model` | 2.89x | 75.6k | 0.055 | 3.02 | 54.9x |
| `surgical_model` | 2.89x | 22.2k | 0.0144 | 2.23 | 154x |
| `cm_logstudent` | 2.81x | 2.02M | 20.2 | 60.1 | 2.97x |
| `ch14_m14_11` | 2.81x | 12.7k | 3.07 | 11.8 | 3.83x |
| `ch11_m11_10` | 2.76x | 10.7k | 0.0111 | 2.24 | 202x |
| `diamonds` | 2.76x | 1.51M | 18.5 | 53.3 | 2.88x |
| `iohmm_reg` | 2.71x | 462k | 59.3 | 165 | 2.78x |
| `hmm_drive_0` | 2.67x | 24.5k | 1.3 | 7.43 | 5.73x |
| `ch13_m13_4nc` | 2.67x | 75.5k | 0.679 | 4.05 | 5.97x |
| `hmm_example` | 2.64x | 25.1k | 0.278 | 3.86 | 13.9x |
| `aalto_lin_std_t` | 2.62x | 13k | 0.0125 | 2.53 | 202x |
| `ch14_m14_3` | 2.62x | 65.2k | 0.554 | 6.66 | 12x |
| `hdbayes_lm_npp` | 2.57x | 88.7k | 0.0927 | 6.48 | 69.9x |
| `brms_frechet` | 2.57x | 33.2k | 0.0483 | 2.9 | 60.1x |
| `GLM_Poisson_model` | 2.57x | 29.5k | 0.0205 | 2.31 | 113x |
| `2pl_latent_reg_irt` | 2.55x | 51.2k | 2.9 | 12.6 | 4.36x |
| `stanguide_changepoint` | 2.5x | 7.05k | 0.708 | 3.88 | 5.49x |
| `brms_cumulative_cs` | 2.48x | 22.3k | 0.563 | 5 | 8.88x |
| `cm_logweibull` | 2.43x | 90.4k | 1.43 | 6.47 | 4.53x |
| `brms_weights_trunc` | 2.4x | 25.1k | 0.0852 | 2.65 | 31x |
| `Mb_model` | 2.4x | 11k | 0.258 | 2.83 | 11x |
| `brms_cratio_cs` | 2.39x | 13.7k | 0.587 | 5 | 8.53x |
| `ch13_m13_1` | 2.34x | 18.5k | 0.0211 | 1.93 | 91.5x |
| `ch09_m9_4` | 2.34x | 1.55M | 0.214 | 1.92 | 8.96x |
| `hbayesdm_prl_rp` | 2.34x | 49.6k | 4.38 | 13.9 | 3.17x |
| `one_comp_mm_elim_abs` | 2.32x | 18.9k | 3.88 | 11.1 | 2.86x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.021 | 1.89 | 90.2x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.083 | 3.38 | 40.7x |
| `brms_cratio` | 2.3x | 10.4k | 0.329 | 3.17 | 9.61x |
| `ch09_m9_5` | 2.29x | 398k | 0.0623 | 1.57 | 25.2x |
| `ch14_m14_2` | 2.25x | 135k | 1.45 | 9.79 | 6.74x |
| `Rate_3_model` | 2.24x | 5.2k | 0.0088 | 1.28 | 146x |
| `ch13_m13_2` | 2.22x | 22.9k | 0.0248 | 2.11 | 85.2x |
| `garch11` | 2.21x | 23.3k | 0.101 | 2.08 | 20.7x |
| `Rate_5_model` | 2.19x | 5.33k | 0.00909 | 1.38 | 152x |
| `ch13_m13_3` | 2.19x | 27.8k | 0.0307 | 2.02 | 65.7x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.0391 | 2.41 | 61.7x |
| `cm_rdm` | 2.12x | 67.7k | 8.04 | 20.5 | 2.55x |
| `kronecker_gp` | 2.1x | 2M | 221 | 469 | 2.13x |
| `ch11_m11_7` | 2.05x | 7.03k | 0.00989 | 1.77 | 179x |
| `cm_weibull` | 2.03x | 2.03M | 31.5 | 66.6 | 2.12x |
| `aalto_binom2` | 2.03x | 7.7k | 0.00952 | 1.39 | 146x |
| `ch11_m11_5` | 2.02x | 29.3k | 0.226 | 2.49 | 11x |
| `brms_cumulative_cloglog` | 2.02x | 20.3k | 0.0421 | 2.53 | 60.1x |
| `brms_gp` | 1.94x | 47.3k | 0.612 | 7.17 | 11.7x |
| `Rate_1_model` | 1.93x | 4.69k | 0.00797 | 1.25 | 157x |
| `ch11_m11_6` | 1.93x | 16.7k | 0.0173 | 1.98 | 114x |
| `ch13_m13_6` | 1.91x | 36.1k | 0.299 | 2.95 | 9.86x |
| `aalto_binom` | 1.89x | 5.11k | 0.00755 | 1.25 | 166x |
| `Rate_2_model` | 1.89x | 7.31k | 0.0089 | 1.42 | 159x |
| `brms_gaussian` | 1.86x | 10.9k | 0.0113 | 2.11 | 187x |
| `stanguide_ode_adjoint` | 1.85x | 23.4k | 3.4 | 9.62 | 2.83x |
| `ch13_m13_4b` | 1.85x | 34.4k | 0.289 | 2.8 | 9.69x |
| `ch13_m13_4` | 1.84x | 34.4k | 0.288 | 2.92 | 10.1x |
| `ch11_m11_11` | 1.83x | 143k | 0.0605 | 2.67 | 44.2x |
| `aalto_bern` | 1.76x | 5.11k | 0.00865 | 1.44 | 166x |
| `Rate_4_model` | 1.74x | 8.3k | 0.009 | 1.39 | 155x |
| `ch13_m13_5` | 1.72x | 18.9k | 0.141 | 2.45 | 17.4x |
| `ch11_m11_4` | 1.7x | 16.5k | 0.123 | 2.17 | 17.6x |
| `hbayesdm_igt_pvl_delta` | 1.62x | 112k | 3.61 | 9.83 | 2.72x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
