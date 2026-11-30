# Corpus benchmark evidence

Run `d601f3619b260b78`, started 2026-11-30T22:17:25Z, records 8 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build/corpus-refresh-v2/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `d601f3619b260b78` (2026-11-30): 8 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 8 of 8 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sw_asymlaplace` | 3.04x | 23.4k | 0.0341 | 2.43 | 71.2x |
| `sw_acat` | 2.9x | 12.2k | 0.618 | 4.43 | 7.17x |
| `multi_occupancy` | 2.67x | 98.9k | 2.32 | 11.1 | 4.77x |
| `sw_acat_cs` | 2.56x | 18.3k | 1.23 | 6.91 | 5.6x |
| `sw_arma` | 1.73x | 42.2k | 0.106 | 3.31 | 31.2x |
| `sw_ar` | 1.58x | 10.4k | 0.0279 | 3.08 | 110x |
| `mlumr_survival_relaxed` | 1.04x | 96.9k | 12.7 | 18.6 | 1.47x |
| <code>mlumr_survival_mspline_</code><br><code>relaxed</code> | 0.906x | 63.3k | 7.07 | 13.6 | 1.93x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
