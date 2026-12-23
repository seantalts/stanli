# Corpus benchmark evidence

Run `5bcb60d3b536aa77`, started 2026-12-23T18:05:52Z, records 15 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build/corpus-current/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `5bcb60d3b536aa77` (2026-12-23): 15 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 15 of 15 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nes_logit_model` | 60.1x | 17.8k | 0.0094 | 2.06 | 219x |
| `kidscore_interaction_z` | 10.8x | 24k | 0.0302 | 2.08 | 69.1x |
| `kidscore_interaction_c` | 10.4x | 15.2k | 0.0228 | 1.94 | 85.1x |
| `kidscore_interaction_c2` | 10.4x | 17.7k | 0.0249 | 1.95 | 78.1x |
| `kidscore_mom_work` | 10.3x | 40.5k | 0.0456 | 2.08 | 45.6x |
| `nes` | 10.3x | 90.8k | 0.655 | 8.55 | 13.1x |
| `kidscore_interaction` | 10.2x | 178k | 0.173 | 3.43 | 19.8x |
| `logearn_height` | 9.52x | 138k | 0.166 | 3.12 | 18.8x |
| `kidscore_momhsiq` | 8.83x | 90.5k | 0.0753 | 2.32 | 30.8x |
| `kidscore_momhs` | 6.24x | 24.8k | 0.0235 | 1.73 | 73.6x |
| `nn_rbm1bJ100` † | 4.02x | 5k | 592 | 2.37e+03 | 4x |
| `ch09_m9_2` | 3.52x | 46.7k | 0.0102 | 1.41 | 139x |
| `irt_2pl` | 3.03x | 61.4k | 0.732 | 5.13 | 7x |
| `nn_rbm1bJ10` | 2.74x | 2.03M | 146 | 405 | 2.78x |
| `arma11` | 2.56x | 11.2k | 0.0346 | 1.96 | 56.7x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
