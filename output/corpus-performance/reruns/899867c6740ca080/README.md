# Corpus benchmark evidence

Run `899867c6740ca080`, started 2026-12-20T17:26:01Z, records 11 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/Users/xitrium/claud/stanli-lir/logs/bench-v0410-final/corpus-0410-rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `899867c6740ca080` (2026-12-20): 11 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 11 of 11 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s2_custom_vreal` | 13.2x | 10.2k | 0.0116 | 2.34 | 202x |
| `logearn_height` | 9.55x | 138k | 0.165 | 3.12 | 18.9x |
| `log10earn_height` | 9.4x | 143k | 0.168 | 3.12 | 18.6x |
| `sesame_one_pred_a` | 7.47x | 15.5k | 0.0124 | 1.61 | 131x |
| `kidscore_momiq` | 6.6x | 60.1k | 0.0438 | 1.87 | 42.7x |
| `s2_cumulative_probit` | 3.88x | 13.7k | 0.0276 | 2.63 | 95.3x |
| `ch09_m9_2` | 3.37x | 46.7k | 0.00989 | 1.41 | 143x |
| `arma11` | 2.59x | 11.2k | 0.033 | 1.96 | 59.5x |
| `s2_custom_vint` | 2.12x | 10.5k | 0.0395 | 2.41 | 61.1x |
| `s2_dirichlet` | 2.07x | 12.6k | 0.092 | 3.38 | 36.7x |
| `s2_discrete_weibull` | 2.06x | 31.8k | 0.0717 | 2.41 | 33.6x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
