# Corpus benchmark evidence

Run `a0fdf6541e9d61af`, started 2026-12-25T02:05:04Z, records 9 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/stanli-m3-wave3/rerun_load8.tsv.run`; these larger artifacts are not hosted with this report.

Run `a0fdf6541e9d61af` (2026-12-25): 9 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 9 of 9 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.57x | 138k | 0.172 | 3.17 | 18.4x |
| `aalto_lin` | 5.76x | 18.2k | 0.0117 | 2.04 | 174x |
| `aalto_lin_std` | 5.74x | 11k | 0.0109 | 2.28 | 209x |
| `aalto_grp_prior_mean` | 4.12x | 19.3k | 0.0131 | 2.15 | 164x |
| `arma11` | 3.95x | 11.2k | 0.026 | 1.97 | 75.6x |
| `aalto_grp_aov` | 3.91x | 12.5k | 0.0112 | 2.03 | 181x |
| `ch09_m9_3` | 3.74x | 10.8k | 0.009 | 1.41 | 156x |
| `aalto_grp_prior_mean_var` | 3.35x | 59.3k | 0.0254 | 3.03 | 119x |
| `aalto_lin_std_t` | 2.62x | 13k | 0.0136 | 2.53 | 185x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
