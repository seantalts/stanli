# Corpus benchmark evidence

Run `3baaa92e74309d7a`, started 2026-12-26T13:45:32Z, records 2 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wb-corpus/rerun5.tsv.run`; these larger artifacts are not hosted with this report.

Run `3baaa92e74309d7a` (2026-12-26): 2 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 2 of 2 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nn_rbm1bJ100` † | 4.09x | 5k | 588 | 2.38e+03 | 4.05x |
| `ch09_m9_2` | 3.84x | 46.7k | 0.012 | 1.41 | 117x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
