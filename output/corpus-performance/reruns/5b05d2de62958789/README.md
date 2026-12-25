# Corpus benchmark evidence

Run `5b05d2de62958789`, started 2026-12-25T05:04:50Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/w4-m3-bench/rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `5b05d2de62958789` (2026-12-25): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.84x | 138k | 0.167 | 3.15 | 18.9x |
| `sesame_one_pred_a` | 7.42x | 15.5k | 0.0126 | 1.62 | 128x |
| `kidscore_momiq` | 6.88x | 60.1k | 0.0437 | 1.87 | 42.9x |
| `arma11` | 2.65x | 11.2k | 0.0324 | 1.96 | 60.6x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
