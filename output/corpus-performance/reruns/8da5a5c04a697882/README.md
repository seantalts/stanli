# Corpus benchmark evidence

Run `8da5a5c04a697882`, started 2026-12-26T03:38:58Z, records 20 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/v045-final-m3/rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `8da5a5c04a697882` (2026-12-26): 20 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 20 of 20 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_hurdle` | 414x | 6.92k | 0.0186 | 2.32 | 125x |
| `brms_custom_vreal` | 14.6x | 10.2k | 0.0189 | 2.34 | 123x |
| `brms_fcor` | 9.04x | 9.87k | 0.0251 | 3.93 | 157x |
| `hdbayes_pwe_npp` | 7.46x | 28.1k | 0.0528 | 3.78 | 71.6x |
| `ch13_m13_7nc` | 7.05x | 7.88k | 0.00779 | 1.21 | 156x |
| `brms_cumulative_cauchit` | 6.16x | 20.7k | 0.0228 | 2.56 | 113x |
| `brms_cox_cens` | 5.44x | 22.1k | 0.0285 | 4.03 | 142x |
| `brms_cumulative_probit` | 4.89x | 13.7k | 0.0235 | 2.63 | 112x |
| `ch09_m9_3` | 3.65x | 10.8k | 0.00869 | 1.41 | 162x |
| `ch09_m9_2` | 3.51x | 46.7k | 0.00988 | 1.41 | 143x |
| `brms_cumulative` | 2.97x | 9.89k | 0.088 | 2.82 | 32x |
| `hdbayes_lm_npp` | 2.63x | 88.7k | 0.0915 | 6.49 | 70.9x |
| `aalto_lin_std_t` | 2.6x | 13k | 0.0143 | 2.53 | 177x |
| `brms_cumulative_cs` | 2.5x | 22.3k | 0.561 | 4.99 | 8.9x |
| `brms_cratio_cs` | 2.44x | 13.7k | 0.589 | 5.02 | 8.52x |
| `brms_dirichlet` | 2.31x | 12.6k | 0.0844 | 3.38 | 40x |
| `brms_cratio` | 2.28x | 10.4k | 0.335 | 3.17 | 9.44x |
| `brms_custom_vint` | 2.13x | 10.5k | 0.0393 | 2.41 | 61.3x |
| `ch13_m13_3` | 2.11x | 27.8k | 0.0305 | 2.02 | 66.2x |
| `brms_cumulative_cloglog` | 2.07x | 20.3k | 0.042 | 2.53 | 60.2x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
