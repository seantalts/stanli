# Corpus benchmark evidence

Run `f98bbe6db7c612ad`, started 2027-01-01T21:21:46Z, records 49 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build-rel/bench-runs/def-rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `f98bbe6db7c612ad` (2027-01-01): 49 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 49 of 49 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dogs_hierarchical` | 29.1x | 9.37k | 0.049 | 1.96 | 39.9x |
| `logearn_interaction` | 19.7x | 322k | 0.587 | 13.1 | 22.3x |
| `logearn_interaction_z` | 19.3x | 22k | 0.0477 | 2.72 | 57.1x |
| `logearn_height_male` | 17.6x | 189k | 0.284 | 6.49 | 22.9x |
| `logearn_logheight_male` | 16.5x | 715k | 1.04 | 18.9 | 18.2x |
| `dogs` | 14x | 20.7k | 0.121 | 3.85 | 31.8x |
| `kidscore_interaction_c` | 13.7x | 15.2k | 0.0218 | 2.02 | 92.7x |
| `earn_height` | 13.7x | 150k | 0.18 | 4 | 22.3x |
| `kidscore_interaction_z` | 13.6x | 24k | 0.0298 | 2.22 | 74.5x |
| `kidscore_mom_work` | 13.6x | 40.5k | 0.0443 | 2.27 | 51.2x |
| `kidscore_interaction_c2` | 13.4x | 17.7k | 0.0241 | 2.06 | 85.1x |
| `kidscore_interaction` | 13x | 178k | 0.172 | 4.01 | 23.3x |
| `log10earn_height` | 11.9x | 143k | 0.171 | 3.58 | 20.9x |
| `logearn_height` | 11.4x | 138k | 0.166 | 3.49 | 21x |
| `kidscore_momhsiq` | 10.8x | 90.5k | 0.0775 | 2.51 | 32.5x |
| `logmesquite` | 10.2x | 56.4k | 0.0225 | 2.11 | 93.9x |
| `logmesquite_logvas` | 10.1x | 92.3k | 0.0306 | 2.4 | 78.5x |
| `hdbayes_pwe_npp` | 9.33x | 28.1k | 0.0451 | 3.89 | 86.4x |
| `logmesquite_logva` | 8.74x | 58.7k | 0.0182 | 2.09 | 115x |
| `kidscore_momiq` | 7.92x | 60.1k | 0.0442 | 2 | 45.2x |
| `kidscore_momhs` | 7.88x | 24.8k | 0.0233 | 1.79 | 76.9x |
| `hbayesdm_gng_m4` | 7.21x | 67.7k | 4.19 | 35.6 | 8.51x |
| `dogs_log` | 7.13x | 12.1k | 0.0999 | 2.62 | 26.2x |
| `ldaK5` | 6.66x | 1.76M | 1.78e+03 | 1.18e+04 | 6.63x |
| `dyn_ragged_mmrm_subset` | 6.49x | 29.6k | 1.17 | 14.4 | 12.3x |
| `kilpisjarvi` | 5.4x | 1.12M | 0.184 | 2.62 | 14.2x |
| `ldaK2` | 5.17x | 19.8k | 0.449 | 4.82 | 10.7x |
| `hierarchical_gp` | 4.57x | 352k | 3.9 | 25.5 | 6.54x |
| `hmm_gaussian` | 4.52x | 63.9k | 4.26 | 22.7 | 5.33x |
| `hbayesdm_prl_rp` | 4.46x | 49.6k | 2.55 | 14.8 | 5.83x |
| `irt_2pl` | 3.95x | 61.4k | 0.692 | 5.61 | 8.11x |
| `dogs_nonhierarchical` | 3.8x | 56.4k | 0.668 | 8.35 | 12.5x |
| `hmm_drive_0` | 3.64x | 24.5k | 0.987 | 7.09 | 7.19x |
| `diamonds` | 3.57x | 1.51M | 14.2 | 53 | 3.73x |
| `hier_2pl` | 3.55x | 59.4k | 7.88 | 33.6 | 4.27x |
| `ch09_m9_3` | 3.43x | 10.8k | 0.00792 | 1.33 | 168x |
| `iohmm_reg` | 3.41x | 462k | 48 | 168 | 3.51x |
| `hdbayes_lm_npp` | 3.4x | 88.7k | 0.0756 | 6.68 | 88.3x |
| `hmm_example` | 3.21x | 25.1k | 0.232 | 3.55 | 15.3x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 3.04x | 99.2k | 0.863 | 5.1 | 5.91x |
| `arma11` | 2.92x | 11.2k | 0.0331 | 1.88 | 56.7x |
| `logistic_regression_rhs` | 2.91x | 137k | 5.71 | 20.3 | 3.55x |
| `hbayesdm_igt_pvl_delta` | 2.91x | 112k | 2.18 | 10.1 | 4.64x |
| `dugongs_model` | 2.79x | 33.4k | 0.0218 | 1.9 | 87.3x |
| `kronecker_gp` | 2.18x | 2M | 222 | 493 | 2.22x |
| `dyn_2d_panel_matrix` | 2.11x | 23.1k | 0.71 | 5.44 | 7.66x |
| `laplace_gp_poisson` | 1.83x | 12.1k | 1.76 | 11.8 | 6.69x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

**Incomplete results**

Missing measurements are —; available timings are retained.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling | Reason |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hmm_drive_1` | — | — | — | — | — | failed; point 9: density/gradient mismatch: scaled error 1.04e-09 > 1e-09 |
| `laplace_ard_matern52_udf` | — | — | — | — | — | failed; point 0: density/gradient mismatch: scaled error 1.38e-09 > 1e-09 |
