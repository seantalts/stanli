# Corpus benchmark evidence

Run `44ef88c3b62ea7dd`, started 2026-12-25T02:06:30Z, records 2 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/stanli-m3-wave3/rerun_load8_3.tsv.run`; these larger artifacts are not hosted with this report.

Run `44ef88c3b62ea7dd` (2026-12-25): 2 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 2 of 2 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch09_m9_3` | 4.24x | 10.8k | 0.00892 | 1.41 | 158x |
| `arma11` | 2.61x | 11.2k | 0.0347 | 1.97 | 56.7x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
