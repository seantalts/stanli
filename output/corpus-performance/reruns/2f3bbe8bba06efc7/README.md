# Corpus benchmark evidence

Run `2f3bbe8bba06efc7`, started 2026-12-26T21:54:20Z, records 13 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave-d-m3-r4.tsv.run`; these larger artifacts are not hosted with this report.

Run `2f3bbe8bba06efc7` (2026-12-26): 13 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 13 of 13 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 22.2x | 100k | 2.79 | 63.2 | 22.7x |
| `radon_county_intercept` | 18.5x | 62.8k | 1.54 | 29.9 | 19.4x |
| `normal_mixture_k` | 8.63x | 243k | 11.2 | 98.9 | 8.8x |
| `oncobayes2_blrm_exnex_sa` | 6.21x | 25.3k | 0.0426 | 12.5 | 294x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.94x | 34.3k | 0.183 | 13.1 | 71.3x |
| `ch09_m9_2` | 4.2x | 46.7k | 0.00944 | 1.41 | 150x |
| `nn_rbm1bJ100` † | 4.11x | 5k | 585 | 2.4e+03 | 4.1x |
| `radon_county` | 3.89x | 48.8k | 1.25 | 6.03 | 4.81x |
| `pilots` | 3.33x | 551k | 0.168 | 2.7 | 16.1x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.25x | 33.5k | 0.774 | 14.7 | 18.9x |
| `arma11` | 3.23x | 11.2k | 0.0291 | 1.97 | 67.6x |
| `prophet` | 3.2x | 1.66M | 39.5 | 132 | 3.33x |
| `one_comp_mm_elim_abs` | 2.25x | 18.9k | 4 | 11.3 | 2.82x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
