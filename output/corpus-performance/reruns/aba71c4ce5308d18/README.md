# Corpus benchmark evidence

Run `aba71c4ce5308d18`, started 2026-12-26T13:35:22Z, records 24 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wb-corpus/rerun3.tsv.run`; these larger artifacts are not hosted with this report.

Run `aba71c4ce5308d18` (2026-12-26): 24 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 24 of 24 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `aalto_poisson_simple` | 31.2x | 5.02k | 0.0115 | 1.56 | 136x |
| `kidscore_interaction` | 10.2x | 178k | 0.172 | 3.47 | 20.2x |
| `logearn_height` | 9.5x | 138k | 0.167 | 3.13 | 18.7x |
| `logmesquite_logvas` | 8.14x | 92.3k | 0.0326 | 2.35 | 72.2x |
| `logmesquite_logvash` | 8.03x | 93.7k | 0.0282 | 2.3 | 81.4x |
| `logmesquite` | 7.98x | 56.4k | 0.0235 | 2.02 | 85.9x |
| `logmesquite_logva` | 7.07x | 58.7k | 0.0176 | 2.02 | 115x |
| <code>eight_schools_</code><br><code>noncentered</code> | 5.99x | 17.3k | 0.00924 | 2.27 | 245x |
| `election88_full` | 5.59x | 429k | 73.8 | 418 | 5.66x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 5.48x | 163k | 8.41 | 66.1 | 7.86x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 5.45x | 192k | 10 | 75 | 7.5x |
| `low_dim_gauss_mix` | 4.91x | 14k | 0.311 | 3.5 | 11.2x |
| `logmesquite_logvolume` | 4.4x | 12.4k | 0.00989 | 1.8 | 182x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 585 | 2.38e+03 | 4.07x |
| `eight_schools_centered` | 4.05x | 32.4k | 0.0115 | 1.92 | 168x |
| `ch09_m9_2` | 3.67x | 46.7k | 0.00951 | 1.41 | 148x |
| `lotka_volterra` | 3.09x | 75.1k | 1.51 | 7.84 | 5.18x |
| `irt_2pl` | 3.08x | 61.4k | 0.775 | 5.23 | 6.75x |
| `hmm_gaussian` | 2.97x | 63.9k | 6.28 | 22.4 | 3.56x |
| `iohmm_reg` | 2.78x | 462k | 58.6 | 167 | 2.85x |
| `arma11` | 2.73x | 11.2k | 0.032 | 1.96 | 61.5x |
| `logistic_regression_rhs` | 2.71x | 137k | 5.44 | 18.5 | 3.4x |
| `hmm_example` | 2.64x | 25.1k | 0.275 | 3.86 | 14x |
| `losscurve_sislob` | 2.55x | 21.3k | 0.0306 | 3.18 | 104x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
