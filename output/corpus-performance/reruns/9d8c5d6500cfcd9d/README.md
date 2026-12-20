# Corpus benchmark evidence

Run `9d8c5d6500cfcd9d`, started 2026-12-20T17:27:48Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0410-final/corpus-0410-rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `9d8c5d6500cfcd9d` (2026-12-20): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.67x | 138k | 0.165 | 3.12 | 18.9x |
| `log10earn_height` | 9.43x | 143k | 0.171 | 3.12 | 18.3x |
| `ch09_m9_2` | 3.29x | 46.7k | 0.00939 | 1.41 | 150x |
| `arma11` | 2.83x | 11.2k | 0.0309 | 1.96 | 63.6x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
