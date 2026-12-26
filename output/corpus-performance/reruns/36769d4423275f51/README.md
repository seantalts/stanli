# Corpus benchmark evidence

Run `36769d4423275f51`, started 2026-12-26T13:27:14Z, records 46 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wb-corpus/rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `36769d4423275f51` (2026-12-26): 46 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 46 of 46 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 405x | 6.92k | 0.0176 | 2.31 | 131x |
| `aalto_poisson_simple` | 30.5x | 5.02k | 0.00863 | 1.56 | 180x |
| `dogs_hierarchical` | 22x | 9.37k | 0.0561 | 2.04 | 36.3x |
| `dogs` | 12.2x | 20.7k | 0.133 | 4.06 | 30.5x |
| `brms_logistic_normal` | 10.9x | 13.6k | 0.0383 | 5.57 | 146x |
| `kidscore_interaction` | 10.5x | 178k | 0.172 | 3.5 | 20.3x |
| `logearn_height` | 9.35x | 138k | 0.168 | 3.11 | 18.5x |
| `earn_height` | 9.21x | 150k | 0.188 | 3.37 | 17.9x |
| `logmesquite_logvas` | 8.07x | 92.3k | 0.0321 | 2.35 | 73.2x |
| `logmesquite_logvash` | 7.96x | 93.7k | 0.0293 | 2.3 | 78.3x |
| `logmesquite` | 7.87x | 56.4k | 0.0232 | 2.02 | 87x |
| `logmesquite_logva` | 7.06x | 58.7k | 0.0182 | 2.02 | 112x |
| `brms_lognormal` | 6.78x | 8.28k | 0.0114 | 2.55 | 223x |
| `brms_me` | 6.2x | 57.9k | 0.0291 | 3.07 | 105x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.9x | 17.3k | 0.00925 | 2.27 | 245x |
| `aalto_lin_std` | 5.82x | 11k | 0.00939 | 2.28 | 243x |
| `aalto_lin` | 5.62x | 18.2k | 0.0103 | 2.04 | 199x |
| `brms_me2_nomecor` | 5.57x | 50.4k | 0.0412 | 3.41 | 82.8x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.56x | 163k | 8.52 | 67.2 | 7.88x |
| `election88_full` | 5.48x | 429k | 74.9 | 415 | 5.54x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.44x | 192k | 10.2 | 75.6 | 7.42x |
| `dogs_log` | 5.27x | 12.1k | 0.116 | 2.73 | 23.6x |
| `low_dim_gauss_mix` | 4.91x | 14k | 0.31 | 3.49 | 11.3x |
| `brms_me2` | 4.49x | 71.6k | 0.0797 | 5.99 | 75.1x |
| `logmesquite_logvolume` | 4.27x | 12.4k | 0.0105 | 1.8 | 173x |
| `aalto_grp_prior_mean` | 4.16x | 19.3k | 0.0106 | 2.14 | 203x |
| `eight_schools_centered` | 4.13x | 32.4k | 0.0112 | 1.92 | 172x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 583 | 2.39e+03 | 4.1x |
| `aalto_grp_aov` | 3.98x | 12.5k | 0.00997 | 2.03 | 204x |
| `brms_ma` | 3.84x | 11.1k | 0.0187 | 3.14 | 168x |
| `ctsem_ctsm_post4_100` | 3.74x | 616k | 7.32e+03 | 2.75e+04 | 3.76x |
| `dogs_nonhierarchical` | 3.5x | 56.4k | 0.724 | 8.86 | 12.2x |
| `ch09_m9_2` | 3.45x | 46.7k | 0.00934 | 1.41 | 151x |
| `aalto_grp_prior_mean_var` | 3.37x | 59.3k | 0.023 | 3.03 | 132x |
| `lotka_volterra` | 3.19x | 75.1k | 1.5 | 7.8 | 5.21x |
| `irt_2pl` | 3.03x | 61.4k | 0.738 | 5.15 | 6.97x |
| `hmm_gaussian` | 2.92x | 63.9k | 6.38 | 22.4 | 3.51x |
| `diamonds` | 2.72x | 1.51M | 18.5 | 53 | 2.86x |
| `iohmm_reg` | 2.71x | 462k | 59.4 | 166 | 2.8x |
| `logistic_regression_rhs` | 2.7x | 137k | 5.44 | 18.2 | 3.35x |
| `aalto_lin_std_t` | 2.67x | 13k | 0.012 | 2.53 | 210x |
| `hmm_example` | 2.64x | 25.1k | 0.278 | 3.86 | 13.9x |
| `arma11` | 2.62x | 11.2k | 0.0323 | 1.96 | 60.8x |
| `losscurve_sislob` | 2.57x | 21.3k | 0.031 | 3.18 | 102x |
| `dugongs_model` | 2.53x | 33.4k | 0.0229 | 2.01 | 88x |
| `brms_mi` | 2.46x | 15.1k | 0.0161 | 2.72 | 169x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
