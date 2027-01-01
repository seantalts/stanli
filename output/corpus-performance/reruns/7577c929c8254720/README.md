# Corpus benchmark evidence

Run `7577c929c8254720`, started 2027-01-01T21:26:35Z, records 1 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build-rel/bench-runs/def-rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `7577c929c8254720` (2027-01-01): 1 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 1 of 1 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kidscore_momiq` | 7.84x | 60.1k | 0.0449 | 1.99 | 44.4x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
