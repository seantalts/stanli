# Corpus benchmark evidence

Run `b08b93e31dce6c7c`, started 2026-12-21T15:53:02Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0440/corpus-0440-rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `b08b93e31dce6c7c` (2026-12-21): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 10.6x | 138k | 0.164 | 3.29 | 20.1x |
| `log10earn_height` | 9.1x | 143k | 0.172 | 3.09 | 17.9x |
| `sesame_one_pred_a` | 7.39x | 15.5k | 0.0128 | 1.62 | 126x |
| `arma11` | 2.58x | 11.2k | 0.0336 | 1.96 | 58.5x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
