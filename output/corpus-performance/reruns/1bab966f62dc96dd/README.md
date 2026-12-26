# Corpus benchmark evidence

Run `1bab966f62dc96dd`, started 2026-12-26T21:59:09Z, records 5 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave-d-m3-r5.tsv.run`; these larger artifacts are not hosted with this report.

Run `1bab966f62dc96dd` (2026-12-26): 5 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 5 of 5 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch09_m9_2` | 4.34x | 46.7k | 0.0105 | 1.41 | 134x |
| `nn_rbm1bJ100` † | 4.1x | 5k | 587 | 2.39e+03 | 4.08x |
| `radon_county` | 3.93x | 48.8k | 1.24 | 5.98 | 4.84x |
| `arma11` | 3.35x | 11.2k | 0.0285 | 1.97 | 68.9x |
| `prophet` | 3.17x | 1.66M | 39.7 | 129 | 3.25x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
