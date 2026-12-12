# Corpus benchmark evidence

Run `3c45268978ffa560`, started 2026-12-12T00:30:55Z, records 41 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/post789_corpus_def_rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `3c45268978ffa560` (2026-12-12): 41 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 41 of 41 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 14x | 100k | 4.46 | 64.3 | 14.4x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 13.9x | 77.7k | 3.45 | 49.8 | 14.4x |
| `radon_county_intercept` | 13.1x | 62.8k | 2.21 | 30.7 | 13.9x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.5x | 47.3k | 1.14 | 15.9 | 13.9x |
| `ch16_m16_1` | 10.9x | 301k | 0.779 | 10.4 | 13.3x |
| `ctsem_ctsm` | 7.72x | 1.08M | 295 | 2.38e+03 | 8.06x |
| `ch15_m15_1` | 4.81x | 30.7k | 0.0194 | 2.21 | 114x |
| `ch15_m15_2` | 4.46x | 32.4k | 0.0264 | 2.49 | 94.3x |
| `nn_rbm1bJ100` † | 4.16x | 5k | 594 | 2.49e+03 | 4.19x |
| `oncobayes2_blrm_exnex_sa` | 4.15x | 25.3k | 0.066 | 12.5 | 190x |
| `ch15_m15_9` | 3.85x | 11.3k | 0.0365 | 2.02 | 55.2x |
| `radon_county` | 3.52x | 48.8k | 1.19 | 6.04 | 5.07x |
| `cm_bisa` | 3.19x | 27.9k | 0.434 | 4.46 | 10.3x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 3.18x | 34.3k | 0.253 | 13.1 | 51.6x |
| `sw_cumulative` | 3.18x | 9.89k | 0.0786 | 2.82 | 35.9x |
| `ch14_m14_9` | 2.81x | 12.5k | 2.08 | 8.99 | 4.32x |
| `pilots` | 2.69x | 551k | 0.207 | 2.7 | 13x |
| `ch16_m16_4` | 2.64x | 35.3k | 0.0845 | 2.04 | 24.1x |
| `cm_logstudent` | 2.57x | 2.02M | 21 | 56.7 | 2.7x |
| `covid19imperial_v2` | 2.54x | 473k | 68.9 | 182 | 2.65x |
| `covid19imperial_v3` | 2.5x | 473k | 69.4 | 181 | 2.6x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.49x | 33.5k | 0.954 | 14.7 | 15.4x |
| `cm_logweibull` | 2.46x | 90.4k | 1.37 | 6.45 | 4.69x |
| `sw_cratio_cs` | 2.41x | 13.7k | 0.6 | 5.03 | 8.39x |
| `cm_loggamma` | 2.4x | 226k | 5.34 | 16.1 | 3.02x |
| `normal_mixture` | 2.38x | 7.96k | 0.298 | 2.03 | 6.83x |
| `ch15_m15_3` | 2.32x | 7.74k | 0.107 | 1.76 | 16.4x |
| `ch15_m15_4` | 2.24x | 8.81k | 0.104 | 1.74 | 16.8x |
| `sw_cratio` | 2.17x | 10.4k | 0.355 | 3.18 | 8.95x |
| `prophet` | 2.12x | 1.66M | 59.8 | 131 | 2.19x |
| `cm_lognormal` | 2.08x | 68k | 2.58 | 8.68 | 3.36x |
| `one_comp_mm_elim_abs` | 2.06x | 18.9k | 4.44 | 11.3 | 2.54x |
| `cm_lnr_bench` | 2.02x | 40.1k | 8.35 | 20.8 | 2.49x |
| `cm_choco` | 2.02x | 15.1k | 0.595 | 4.81 | 8.1x |
| `normal_mixture_k` | 1.94x | 243k | 49.9 | 99.1 | 1.99x |
| `cm_weibull` | 1.84x | 2.03M | 35.6 | 68.3 | 1.92x |
| `sw_cumulative_cs` | 1.62x | 22.3k | 0.879 | 5.03 | 5.72x |
| `cm_betagate` | 1.57x | 11.8k | 0.436 | 3.72 | 8.53x |
| `cm_rdm` | 1.57x | 67.7k | 10.7 | 20.3 | 1.91x |
| `cm_ddm` † | 1.03x | 5k | 832 | 863 | 1.04x |
| `cm_betadiscrete` | 1x | 9.91k | 23.2 | 26.6 | 1.14x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
