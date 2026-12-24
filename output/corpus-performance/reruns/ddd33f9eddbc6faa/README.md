# Corpus benchmark evidence

Run `ddd33f9eddbc6faa`, started 2026-12-24T04:17:10Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/corpus-refresh-precran/rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `ddd33f9eddbc6faa` (2026-12-24): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sesame_one_pred_a` | 7.22x | 15.5k | 0.0122 | 1.61 | 132x |
| `kidscore_momiq` | 6.64x | 60.1k | 0.0441 | 1.87 | 42.4x |
| `arma11` | 2.65x | 11.2k | 0.0331 | 1.97 | 59.3x |
| `one_comp_mm_elim_abs` | 2.2x | 18.9k | 4.04 | 11 | 2.73x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
