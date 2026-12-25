# Corpus benchmark evidence

Run `4a1df73a5f617d37`, started 2026-12-25T20:02:39Z, records 5 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/rel045-final-m3/rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `4a1df73a5f617d37` (2026-12-25): 5 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 5 of 5 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `brms_lognormal` | 6.98x | 8.28k | 0.0107 | 2.55 | 238x |
| `nn_rbm1bJ100` † | 4.1x | 5k | 584 | 2.39e+03 | 4.09x |
| `brms_ma` | 3.75x | 11.1k | 0.0189 | 3.14 | 166x |
| `ch09_m9_2` | 3.61x | 46.7k | 0.00974 | 1.41 | 145x |
| `arma11` | 3.26x | 11.2k | 0.0286 | 1.96 | 68.6x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
