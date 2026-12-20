# Corpus benchmark evidence

Run `64aa179d215f1913`, started 2026-12-20T17:27:10Z, records 5 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0410-final/corpus-0410-rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `64aa179d215f1913` (2026-12-20): 5 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 5 of 5 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.82x | 138k | 0.163 | 3.13 | 19.2x |
| `log10earn_height` | 9.4x | 143k | 0.171 | 3.12 | 18.2x |
| `kidscore_momiq` | 6.44x | 60.1k | 0.0442 | 1.86 | 42.2x |
| `ch09_m9_2` | 3.54x | 46.7k | 0.00933 | 1.41 | 151x |
| `arma11` | 3.27x | 11.2k | 0.0275 | 1.96 | 71.3x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
