# Corpus benchmark evidence

Run `0ab18e370f0c8df5`, started 2026-12-19T21:43:16Z, records 1 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0400/corpus-0400-rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `0ab18e370f0c8df5` (2026-12-19): 1 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 1 of 1 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arma11` | 2.87x | 11.2k | 0.0309 | 1.96 | 63.5x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
