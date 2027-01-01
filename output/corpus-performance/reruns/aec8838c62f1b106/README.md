# Corpus benchmark evidence

Run `aec8838c62f1b106`, started 2027-01-01T01:09:01Z, records 11 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/m3-bench-runs/default-rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `aec8838c62f1b106` (2027-01-01): 11 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 11 of 11 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `brms_logistic_normal` | 14.1x | 13.6k | 0.0331 | 5.44 | 164x |
| `brms_hurdle_lognormal` | 13.9x | 12.5k | 0.0153 | 2.47 | 161x |
| `logearn_height` | 11.6x | 138k | 0.169 | 3.5 | 20.8x |
| `brms_hurdle_gamma` | 8.45x | 13.3k | 0.0178 | 2.45 | 138x |
| `brms_invgaussian` | 7.69x | 16.3k | 0.014 | 2.7 | 192x |
| `brms_index_mi` | 6.52x | 18.6k | 0.0177 | 3.1 | 175x |
| `brms_hurdle_pois` | 6.34x | 10.4k | 0.0187 | 2.26 | 121x |
| `brms_gr_student` | 5.98x | 52.2k | 0.0297 | 4.15 | 140x |
| `brms_hurdle_cumulative` | 5.12x | 11.2k | 0.0276 | 3.05 | 110x |
| `brms_hurdle_negbin` | 4.36x | 15.2k | 0.0519 | 2.43 | 46.8x |
| `arma11` | 2.98x | 11.2k | 0.0326 | 1.86 | 57x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
