# Corpus benchmark evidence

Run `1562c06e8949b1ac`, started 2026-12-18T14:38:03Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/bench-0380/corpus-0380-404-rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `1562c06e8949b1ac` (2026-12-18): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arK` | 21.8x | 59.1k | 0.0443 | 2.53 | 57.1x |
| `bayesdfa_dfa` | 3.31x | 171k | 0.213 | 32.2 | 151x |
| `accel_splines` | 2.79x | 1.86M | 6.42 | 21.5 | 3.35x |
| `arma11` | 2.21x | 11.2k | 0.0379 | 1.97 | 51.8x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
