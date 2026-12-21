# Corpus benchmark evidence

Run `9e3a59b1378b7bfb`, started 2026-12-21T15:53:34Z, records 3 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0440/corpus-0440-rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `9e3a59b1378b7bfb` (2026-12-21): 3 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 3 of 3 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.47x | 138k | 0.167 | 3.12 | 18.7x |
| `sesame_one_pred_a` | 7.51x | 15.5k | 0.0118 | 1.61 | 137x |
| `arma11` | 2.6x | 11.2k | 0.0331 | 1.96 | 59.4x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
