# Corpus benchmark evidence

Run `0a41d94363fd5821`, started 2026-12-26T21:48:51Z, records 20 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave-d-m3-r3.tsv.run`; these larger artifacts are not hosted with this report.

Run `0a41d94363fd5821` (2026-12-26): 20 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 20 of 20 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22.6x | 77.7k | 2.14 | 50.1 | 23.4x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 22.2x | 100k | 2.8 | 63.2 | 22.6x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.55 | 30.1 | 19.4x |
| `brms_asymlaplace` | 15.6x | 23.4k | 0.0156 | 2.45 | 157x |
| `normal_mixture_k` | 8.7x | 243k | 11.1 | 98.8 | 8.9x |
| `oncobayes2_blrm_exnex_sa` | 6.15x | 25.3k | 0.0419 | 12.5 | 298x |
| `brms_dist_sigma` | 5.64x | 10.7k | 0.0136 | 2.68 | 197x |
| `brms_arma` | 5.63x | 42.2k | 0.0415 | 3.37 | 81.1x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 4.98x | 34.3k | 0.18 | 13.1 | 72.5x |
| `ch09_m9_2` | 4.27x | 46.7k | 0.0103 | 1.41 | 137x |
| `ch09_m9_3` | 4.16x | 10.8k | 0.00822 | 1.41 | 171x |
| `nn_rbm1bJ100` † | 4.12x | 5k | 586 | 2.4e+03 | 4.09x |
| `radon_county` | 3.93x | 48.8k | 1.23 | 5.97 | 4.84x |
| `pilots` | 3.32x | 551k | 0.17 | 2.7 | 15.9x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 3.27x | 33.5k | 0.775 | 14.7 | 18.9x |
| `prophet` | 3.19x | 1.66M | 40.1 | 134 | 3.34x |
| `arma11` | 3.07x | 11.2k | 0.0311 | 1.97 | 63.3x |
| `one_comp_mm_elim_abs` | 2.28x | 18.9k | 3.98 | 11.3 | 2.84x |
| `brms_ar_cov` | 2.26x | 11.2k | 0.0422 | 6.2 | 147x |
| `brms_discrete_weibull` | 1.84x | 31.8k | 0.0784 | 2.41 | 30.8x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
