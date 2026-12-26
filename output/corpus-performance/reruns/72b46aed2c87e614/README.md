# Corpus benchmark evidence

Run `72b46aed2c87e614`, started 2026-12-26T03:33:19Z, records 53 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/v045-final-m3/rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `72b46aed2c87e614` (2026-12-26): 53 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 53 of 53 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 408x | 6.92k | 0.0172 | 2.31 | 134x |
| `dogs_hierarchical` | 22.1x | 9.37k | 0.0596 | 2.03 | 34.2x |
| `ctsem_ctsm` | 16.8x | 1.08M | 130 | 2.29e+03 | 17.7x |
| `ctsem_ctsm_400` | 16.6x | 1.89M | 2.27e+03 | 3.79e+04 | 16.7x |
| `brms_custom_vreal` | 14.9x | 10.2k | 0.011 | 2.34 | 212x |
| `ch14_m14_5` | 13.2x | 12k | 0.0191 | 1.88 | 98.7x |
| `dogs` | 12.2x | 20.7k | 0.132 | 4.05 | 30.7x |
| `kidscore_interaction_z` | 10.6x | 24k | 0.0306 | 2.09 | 68.4x |
| `kidscore_interaction` | 10.4x | 178k | 0.172 | 3.48 | 20.2x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0247 | 1.95 | 78.9x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0222 | 1.94 | 87.4x |
| `kidscore_mom_work` | 10.2x | 40.5k | 0.0464 | 2.08 | 44.9x |
| `brms_fcor` | 9x | 9.87k | 0.0249 | 3.93 | 158x |
| `hdbayes_pwe_npp` | 7.4x | 28.1k | 0.0469 | 3.78 | 80.7x |
| `ch13_m13_7nc` | 7.01x | 7.88k | 0.00783 | 1.21 | 155x |
| `kidscore_momhs` | 6.28x | 24.8k | 0.0318 | 1.73 | 54.5x |
| `brms_cumulative_cauchit` | 6.01x | 20.7k | 0.0225 | 2.56 | 114x |
| `brms_cox_cens` | 5.44x | 22.1k | 0.0234 | 4.03 | 172x |
| `brms_cumulative_probit` | 4.91x | 13.7k | 0.0238 | 2.63 | 110x |
| `ch14_m14_1` | 4.65x | 37.6k | 0.0682 | 6.71 | 98.4x |
| `ch09_m9_3` | 4.26x | 10.8k | 0.00802 | 1.41 | 175x |
| `ctsem_ctsm_post4_100` | 3.73x | 616k | 7.4e+03 | 2.77e+04 | 3.74x |
| `hierarchical_gp` | 3.59x | 352k | 4.33 | 24.4 | 5.62x |
| `ch09_m9_2` | 3.53x | 46.7k | 0.00929 | 1.41 | 152x |
| `hmm_drive_1` | 3.38x | 39.6k | 1.84 | 10.1 | 5.47x |
| `ch09_m9_1_chains4` | 3.15x | 11.3k | 0.0176 | 2.04 | 116x |
| `hier_2pl` | 3.05x | 59.4k | 8.56 | 32.3 | 3.77x |
| `covid19imperial_v2` | 3.04x | 473k | 56.3 | 178 | 3.16x |
| `covid19imperial_v3` | 3.03x | 473k | 57.1 | 178 | 3.12x |
| `irt_2pl` | 3.01x | 61.4k | 0.745 | 5.16 | 6.92x |
| `ch14_m14_10` | 3x | 11.2k | 1.75 | 8.39 | 4.8x |
| `hmm_gaussian` | 2.95x | 63.9k | 6.27 | 22.3 | 3.55x |
| `brms_cumulative` | 2.94x | 9.89k | 0.0824 | 2.82 | 34.2x |
| `ch14_m14_11` | 2.75x | 12.7k | 3.08 | 11.7 | 3.78x |
| `diamonds` | 2.74x | 1.51M | 18.5 | 52.9 | 2.86x |
| `cm_logstudent` | 2.73x | 2.02M | 19.4 | 56.7 | 2.92x |
| `hmm_drive_0` | 2.72x | 24.5k | 1.3 | 7.49 | 5.75x |
| `iohmm_reg` | 2.71x | 462k | 59.4 | 166 | 2.8x |
| `hmm_example` | 2.62x | 25.1k | 0.278 | 3.86 | 13.9x |
| `hdbayes_lm_npp` | 2.6x | 88.7k | 0.0928 | 6.49 | 69.9x |
| `aalto_lin_std_t` | 2.58x | 13k | 0.0118 | 2.53 | 213x |
| `brms_cratio_cs` | 2.5x | 13.7k | 0.577 | 5.03 | 8.71x |
| `cm_logweibull` | 2.49x | 90.4k | 1.35 | 6.42 | 4.75x |
| `brms_cumulative_cs` | 2.48x | 22.3k | 0.558 | 5 | 8.95x |
| `hbayesdm_prl_rp` | 2.35x | 49.6k | 4.39 | 14 | 3.18x |
| `brms_dirichlet` | 2.28x | 12.6k | 0.0842 | 3.38 | 40.1x |
| `ch14_m14_2` | 2.26x | 135k | 1.43 | 9.81 | 6.86x |
| `brms_cratio` | 2.25x | 10.4k | 0.341 | 3.17 | 9.28x |
| `ch13_m13_3` | 2.13x | 27.8k | 0.0306 | 2.02 | 65.9x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.0398 | 2.41 | 60.5x |
| `cm_rdm` | 2.12x | 67.7k | 7.88 | 20.3 | 2.58x |
| `cm_weibull` | 2.08x | 2.03M | 31.1 | 67.7 | 2.18x |
| `brms_cumulative_cloglog` | 2.06x | 20.3k | 0.042 | 2.53 | 60.2x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
