# Corpus benchmark evidence

Run `37d43bbb0fdf554e`, started 2026-12-26T13:41:13Z, records 8 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wb-corpus/rerun4.tsv.run`; these larger artifacts are not hosted with this report.

Run `37d43bbb0fdf554e` (2026-12-26): 8 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 8 of 8 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logmesquite_logvas` | 8.08x | 92.3k | 0.0313 | 2.36 | 75.2x |
| `logmesquite` | 7.94x | 56.4k | 0.0224 | 2.02 | 90.3x |
| `logmesquite_logva` | 6.99x | 58.7k | 0.0175 | 2.02 | 116x |
| `low_dim_gauss_mix` | 4.9x | 14k | 0.309 | 3.49 | 11.3x |
| `nn_rbm1bJ100` † | 4.07x | 5k | 591 | 2.4e+03 | 4.07x |
| `ch09_m9_2` | 3.59x | 46.7k | 0.0102 | 1.41 | 139x |
| `lotka_volterra` | 3.12x | 75.1k | 1.5 | 7.82 | 5.21x |
| `arma11` | 2.54x | 11.2k | 0.0362 | 1.96 | 54.3x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
