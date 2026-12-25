# Corpus benchmark evidence

Run `7a67971e251f8e9e`, started 2026-12-25T02:06:04Z, records 2 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/stanli-m3-wave3/rerun_load8_2.tsv.run`; these larger artifacts are not hosted with this report.

Run `7a67971e251f8e9e` (2026-12-25): 2 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 2 of 2 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch09_m9_3` | 4.04x | 10.8k | 0.00845 | 1.41 | 167x |
| `arma11` | 2.94x | 11.2k | 0.0323 | 1.97 | 61x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
