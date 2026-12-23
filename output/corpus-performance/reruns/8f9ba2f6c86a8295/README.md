# Corpus benchmark evidence

Run `8f9ba2f6c86a8295`, started 2026-12-23T22:23:49Z, records 2 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave4_clean_rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `8f9ba2f6c86a8295` (2026-12-23): 2 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 2 of 2 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `log10earn_height` | 9.24x | 143k | 0.173 | 3.12 | 18x |
| `arma11` | 2.88x | 11.2k | 0.0314 | 1.96 | 62.5x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
