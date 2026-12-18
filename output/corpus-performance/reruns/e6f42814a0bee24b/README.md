# Corpus benchmark evidence

Run `e6f42814a0bee24b`, started 2026-12-18T14:35:23Z, records 26 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/bench-0380/corpus-0380-404-rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `e6f42814a0bee24b` (2026-12-18): 26 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 26 of 26 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `arK` | 22.2x | 59.1k | 0.0456 | 2.55 | 55.9x |
| `walker_rw1_model` | 10.2x | 16.9k | 0.155 | 5.99 | 38.6x |
| `sw_weights` | 6.85x | 9.98k | 0.0131 | 2.33 | 178x |
| `walker_rw1_model_naive` | 6.28x | 453k | 1.26 | 11.2 | 8.89x |
| `sw_zi_binomial` | 5.48x | 10.2k | 0.0188 | 2.24 | 119x |
| `sw_zi_poisson` | 4.09x | 11.5k | 0.018 | 2.2 | 122x |
| `blr` | 3.76x | 32.4k | 0.0168 | 2.14 | 127x |
| `bayesdfa_dfa` | 3.22x | 171k | 0.215 | 32.2 | 150x |
| `wells_dist` | 3.02x | 26.5k | 0.368 | 2.79 | 7.58x |
| `accel_splines` | 2.8x | 1.86M | 6.7 | 22.3 | 3.32x |
| `sw_weibull` | 2.42x | 10.3k | 0.0226 | 2.76 | 122x |
| `ch09_m9_5` | 2.31x | 398k | 0.0614 | 1.57 | 25.5x |
| `arma11` | 2.22x | 11.2k | 0.0384 | 1.97 | 51.2x |
| `sw_zi_negbin` | 2.12x | 20.5k | 0.0554 | 2.37 | 42.8x |
| `wells_interaction_model` | 1.86x | 32.1k | 0.375 | 2.72 | 7.23x |
| `beeguts_guts_sd` | 1.82x | 18.9k | 10.3 | 23.4 | 2.28x |
| `wells_dae_model` | 1.82x | 24.2k | 0.29 | 2.56 | 8.83x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.81x | 11.2k | 0.137 | 2.37 | 17.3x |
| `wells_dae_c_model` | 1.73x | 16.5k | 0.197 | 2.51 | 12.8x |
| `sw_vonmises` | 1.72x | 730k | 0.649 | 3.62 | 5.59x |
| `wells_dist100ars_model` | 1.7x | 19.1k | 0.221 | 2.4 | 10.9x |
| `wells_daae_c_model` | 1.61x | 17.6k | 0.242 | 2.58 | 10.7x |
| `wells_dae_inter_model` | 1.58x | 12.8k | 0.186 | 2.45 | 13.2x |
| `ch12_m12_1` | 1.51x | 11.8k | 0.0201 | 2.21 | 110x |
| `wells_dist100_model` | 1.38x | 11.5k | 0.156 | 2.19 | 14.1x |
| `bayesdfa_dfa_gp` | 1.35x | 86.1k | 0.657 | 32.5 | 49.4x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
