# Corpus benchmark evidence

Run `d2b7008b34b9ffd4`, started 2026-12-26T13:09:49Z, records 137 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wb-corpus/rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `d2b7008b34b9ffd4` (2026-12-26): 137 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 137 of 137 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 417x | 6.92k | 0.0173 | 2.32 | 134x |
| `M0_model` | 131x | 7.46k | 0.012 | 1.71 | 142x |
| `examplemodels_dlm_nile` | 78.1x | 10.1k | 0.0302 | 9.95 | 329x |
| `Mt_model` | 60x | 11k | 0.0187 | 2.68 | 143x |
| `nes_logit_model` | 58.9x | 17.8k | 0.00902 | 2.06 | 229x |
| `aalto_poisson_simple` | 30x | 5.02k | 0.00858 | 1.56 | 181x |
| <code>examplemodels_dlm_fx_</code><br><code>factor</code> | 27.7x | 19k | 3.26 | 95.8 | 29.4x |
| `dogs_hierarchical` | 21.7x | 9.37k | 0.0549 | 2.03 | 37x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 21.7x | 77.7k | 2.2 | 49.2 | 22.3x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.55 | 30 | 19.4x |
| <code>examplemodels_dlm_fx_</code><br><code>equicorr</code> | 18.1x | 28.5k | 13.8 | 258 | 18.7x |
| `ctsem_ctsm` | 17x | 1.08M | 132 | 2.34e+03 | 17.8x |
| `ctsem_ctsm_400` | 17x | 1.89M | 2.23e+03 | 3.79e+04 | 17x |
| `logearn_interaction_z` | 15.3x | 22k | 0.0483 | 2.51 | 51.9x |
| `logearn_interaction` | 15.1x | 322k | 0.582 | 10.4 | 17.8x |
| `logearn_height_male` | 13.4x | 189k | 0.281 | 5.35 | 19x |
| `logearn_logheight_male` | 13.2x | 715k | 1.08 | 15.6 | 14.4x |
| `multi_occupancy` | 12.2x | 98.9k | 0.549 | 11.1 | 20.3x |
| `dogs` | 12.1x | 20.7k | 0.132 | 4.06 | 30.6x |
| `brms_logistic_normal` | 10.8x | 13.6k | 0.0377 | 5.57 | 148x |
| `nes` | 10.6x | 90.8k | 0.656 | 8.73 | 13.3x |
| `kidscore_interaction_z` | 10.6x | 24k | 0.0299 | 2.08 | 69.6x |
| `kidscore_interaction_c` | 10.6x | 15.2k | 0.0219 | 1.94 | 88.6x |
| `kidscore_interaction` | 10.5x | 178k | 0.172 | 3.52 | 20.5x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0244 | 1.95 | 79.8x |
| `logearn_height` | 9.52x | 138k | 0.166 | 3.12 | 18.8x |
| `log10earn_height` | 9.28x | 143k | 0.172 | 3.13 | 18.2x |
| `earn_height` | 9.2x | 150k | 0.182 | 3.31 | 18.2x |
| `cm_ddm` | 8.6x | 44.5k | 314 | 2.71e+03 | 8.63x |
| `normal_mixture_k` | 8.58x | 243k | 11 | 96.8 | 8.77x |
| `examplemodels_arch1` | 8.39x | 13.8k | 0.0167 | 1.34 | 79.8x |
| `logmesquite_logvash` | 8.22x | 93.7k | 0.0284 | 2.3 | 80.9x |
| `logmesquite_logvas` | 8.14x | 92.3k | 0.0324 | 2.36 | 72.8x |
| `mesquite` | 8.02x | 160k | 0.0472 | 2.18 | 46.1x |
| `logmesquite` | 7.91x | 56.4k | 0.0244 | 2.02 | 82.8x |
| `brms_mo_simo_prior` | 7.89x | 21.3k | 0.0173 | 2.88 | 167x |
| `brms_mono` | 7.85x | 20.4k | 0.0171 | 2.85 | 166x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.74x | 8.49k | 0.0109 | 2.54 | 234x |
| `hdbayes_pwe_npp` | 7.59x | 28.1k | 0.0469 | 3.78 | 80.6x |
| `brms_lognormal` | 6.95x | 8.28k | 0.0116 | 2.55 | 220x |
| `multinma_ndmm_mspline` | 6.93x | 35.4k | 0.173 | 27.7 | 160x |
| `logmesquite_logva` | 6.92x | 58.7k | 0.018 | 2.02 | 112x |
| `mlumr_survival_relaxed` | 6.8x | 96.9k | 1.96 | 18.8 | 9.61x |
| `brms_mm` | 6.27x | 26.6k | 0.0191 | 3.57 | 187x |
| `brms_me` | 6.24x | 57.9k | 0.0291 | 3.07 | 105x |
| `brms_mm_weights` | 6.21x | 27.8k | 0.0194 | 3.57 | 184x |
| `oncobayes2_blrm_exnex_sa` | 6.07x | 25.3k | 0.0419 | 12.5 | 298x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.98x | 17.3k | 0.00938 | 2.27 | 242x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.77x | 23.8k | 0.0742 | 2.61 | 35.1x |
| `brms_mmc` | 5.74x | 35.4k | 0.036 | 6.06 | 168x |
| `aalto_lin_std` | 5.71x | 11k | 0.00981 | 2.28 | 232x |
| `brms_mixture` | 5.69x | 303k | 0.371 | 5.71 | 15.4x |
| `aalto_lin` | 5.67x | 18.2k | 0.0103 | 2.04 | 199x |
| `brms_me2_nomecor` | 5.57x | 50.4k | 0.0409 | 3.41 | 83.3x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.56x | 163k | 8.38 | 66.3 | 7.92x |
| `GLM_Binomial_model` | 5.54x | 13.3k | 0.0121 | 2.3 | 189x |
| `election88_full` | 5.48x | 429k | 74.6 | 412 | 5.52x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.46x | 192k | 9.89 | 74.5 | 7.53x |
| `dogs_log` | 5.28x | 12.1k | 0.115 | 2.73 | 23.7x |
| `brms_mixture_theta` | 5.22x | 80.4k | 0.144 | 4.07 | 28.2x |
| `brms_mi_trunc_lb` | 4.91x | 37.9k | 0.062 | 3.52 | 56.7x |
| `low_dim_gauss_mix` | 4.89x | 14k | 0.308 | 3.49 | 11.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.88x | 34.3k | 0.184 | 13.1 | 70.8x |
| `brms_multinomial` | 4.68x | 12.9k | 0.0396 | 3.03 | 76.5x |
| <code>low_dim_gauss_mix_</code><br><code>collapse</code> | 4.56x | 44.4k | 1.01 | 6.44 | 6.4x |
| `GLMM1_model` | 4.53x | 32.8k | 0.248 | 3.3 | 13.3x |
| `brms_me2` | 4.49x | 71.6k | 0.081 | 5.99 | 73.9x |
| `normal_mixture` | 4.32x | 7.96k | 0.178 | 2.03 | 11.4x |
| `logmesquite_logvolume` | 4.32x | 12.4k | 0.0148 | 1.8 | 122x |
| `stanguide_copula` | 4.21x | 13.5k | 0.0881 | 4.18 | 47.5x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 585 | 2.4e+03 | 4.11x |
| `eight_schools_centered` | 4.11x | 32.4k | 0.0116 | 1.92 | 166x |
| `aalto_grp_prior_mean` | 4.09x | 19.3k | 0.0112 | 2.14 | 191x |
| `cm_exgaussian` | 4.05x | 14k | 0.142 | 3.25 | 22.9x |
| `aalto_grp_aov` | 4.01x | 12.5k | 0.00895 | 2.03 | 227x |
| `Mh_model` | 3.94x | 53.8k | 0.539 | 4.36 | 8.09x |
| `brms_ma` | 3.88x | 11.1k | 0.0188 | 3.14 | 167x |
| `ctsem_ctsm_post4_100` | 3.76x | 616k | 7.31e+03 | 2.75e+04 | 3.76x |
| `lsat_model` | 3.69x | 40.8k | 1.09 | 6.53 | 6.01x |
| `sir` | 3.61x | 127k | 9.32 | 36.8 | 3.95x |
| `brms_mi_nhanes` | 3.61x | 312k | 0.178 | 4.17 | 23.5x |
| `Mtbh_model` | 3.57x | 34.3k | 0.46 | 5.81 | 12.6x |
| `hierarchical_gp` | 3.56x | 352k | 4.36 | 24.2 | 5.55x |
| `dogs_nonhierarchical` | 3.56x | 56.4k | 0.714 | 8.86 | 12.4x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 3.49x | 63.3k | 1.86 | 13.8 | 7.42x |
| `ch09_m9_2` | 3.45x | 46.7k | 0.00986 | 1.41 | 143x |
| `soil_incubation` | 3.42x | 203k | 2.79 | 11.7 | 4.19x |
| `aalto_grp_prior_mean_var` | 3.39x | 59.3k | 0.0228 | 3.03 | 133x |
| `aalto_binomb` | 3.27x | 5.61k | 0.00773 | 1.28 | 166x |
| `hmm_drive_1` | 3.27x | 39.6k | 1.87 | 10 | 5.36x |
| `stanguide_cjs_history` | 3.23x | 60.8k | 0.0151 | 1.86 | 123x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.21x | 33.5k | 0.775 | 14.6 | 18.8x |
| `cm_exwald` | 3.19x | 68k | 2.88 | 12.5 | 4.36x |
| `lotka_volterra` | 3.16x | 75.1k | 1.49 | 7.81 | 5.25x |
| `hier_2pl` | 3.06x | 59.4k | 8.47 | 32.3 | 3.81x |
| `covid19imperial_v3` | 3.06x | 473k | 56 | 178 | 3.17x |
| `irt_2pl` | 3.05x | 61.4k | 0.741 | 5.15 | 6.95x |
| `covid19imperial_v2` | 3.04x | 473k | 56.6 | 178 | 3.15x |
| `hmm_gaussian` | 2.94x | 63.9k | 6.34 | 22.2 | 3.5x |
| `cm_geg` | 2.94x | 54k | 1.22 | 6.49 | 5.31x |
| `GLMM_Poisson_model` | 2.9x | 75.6k | 0.0543 | 3.02 | 55.7x |
| `brms_mi_lognormal` | 2.89x | 14.8k | 0.0197 | 3.47 | 177x |
| `nn_rbm1bJ10` | 2.83x | 2.03M | 141 | 405 | 2.86x |
| `cm_lba2` | 2.81x | 140k | 7.2 | 24.2 | 3.36x |
| <code>examplemodels_covid_</code><br><code>sens_spec</code> | 2.8x | 51k | 0.0338 | 2.82 | 83.3x |
| `iohmm_reg` | 2.78x | 462k | 58.3 | 166 | 2.85x |
| `diamonds` | 2.76x | 1.51M | 18.6 | 53.7 | 2.89x |
| `hmm_drive_0` | 2.7x | 24.5k | 1.31 | 7.46 | 5.69x |
| `logistic_regression_rhs` | 2.68x | 137k | 5.37 | 18.1 | 3.37x |
| `hmm_example` | 2.62x | 25.1k | 0.28 | 3.86 | 13.8x |
| `losscurve_sislob` | 2.62x | 21.3k | 0.0301 | 3.18 | 106x |
| `aalto_lin_std_t` | 2.62x | 13k | 0.0122 | 2.53 | 206x |
| `arma11` | 2.6x | 11.2k | 0.0328 | 1.96 | 60x |
| `dugongs_model` | 2.57x | 33.4k | 0.0223 | 2.01 | 90.3x |
| <code>examplemodels_cjs_cov_</code><br><code>raneff</code> | 2.57x | 47.5k | 5.03 | 16.4 | 3.25x |
| `2pl_latent_reg_irt` | 2.57x | 51.2k | 2.87 | 12.7 | 4.42x |
| `GLM_Poisson_model` | 2.56x | 29.5k | 0.0205 | 2.31 | 113x |
| `stanguide_changepoint` | 2.53x | 7.05k | 0.716 | 3.92 | 5.48x |
| `cm_invgaussian` | 2.51x | 68.7k | 277 | 699 | 2.53x |
| `brms_mi` | 2.46x | 15.1k | 0.0159 | 2.72 | 171x |
| `Mb_model` | 2.4x | 11k | 0.261 | 2.83 | 10.9x |
| <code>epinow2_estimate_</code><br><code>infections</code> | 2.35x | 87.8k | 1.88 | 17.5 | 9.27x |
| `one_comp_mm_elim_abs` | 2.33x | 18.9k | 3.89 | 11.2 | 2.88x |
| `cm_gamma` | 2.28x | 2.01M | 30.4 | 71.3 | 2.35x |
| `aalto_gpareto` | 2.22x | 9.37k | 0.00966 | 1.81 | 187x |
| `cm_lba1` | 2.17x | 145k | 6.07 | 16.8 | 2.77x |
| `wells_dae_model` | 2.16x | 24.2k | 0.245 | 2.55 | 10.4x |
| `cm_rdm` | 2.12x | 67.7k | 7.86 | 20.3 | 2.58x |
| <code>examplemodels_cjs_mnl_</code><br><code>ran</code> | 2.1x | 30.9k | 0.335 | 4.25 | 12.7x |
| `cm_weibull` | 2.08x | 2.03M | 31 | 68.8 | 2.22x |
| `multinma_smoking_re` | 2.05x | 120k | 0.195 | 16.5 | 84.4x |
| `wells_dae_c_model` | 1.95x | 16.5k | 0.175 | 2.51 | 14.4x |
| `wells_dae_inter_model` | 1.91x | 12.8k | 0.158 | 2.45 | 15.5x |
| <code>epinow2_estimate_</code><br><code>secondary</code> | 1.91x | 42.6k | 0.49 | 9.46 | 19.3x |
| `stanguide_ode_adjoint` | 1.88x | 23.4k | 3.38 | 9.64 | 2.85x |
| `cm_invgamma` | 1.87x | 79k | 1.46 | 5.85 | 4.02x |
| `cm_invweibull` | 1.75x | 87.1k | 1.82 | 6.3 | 3.45x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
