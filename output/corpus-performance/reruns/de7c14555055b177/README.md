# Corpus benchmark evidence

Run `de7c14555055b177`, started 2026-12-23T22:22:15Z, records 14 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/wave4_clean_rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `de7c14555055b177` (2026-12-23): 14 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 14 of 14 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gpcm_latent_reg_irt` | 22.4x | 69k | 4.59 | 104 | 22.8x |
| `grsm_latent_reg_irt` | 14.4x | 63.1k | 3.53 | 55.5 | 15.7x |
| `hbayesdm_dd_hyperbolic` | 12.3x | 54.2k | 1.02 | 14.9 | 14.6x |
| `log10earn_height` | 10.6x | 143k | 0.171 | 3.29 | 19.2x |
| `logearn_height` | 9.35x | 138k | 0.167 | 3.1 | 18.6x |
| `ldaK2` | 4.86x | 19.8k | 0.462 | 4.75 | 10.3x |
| `kilpisjarvi` | 4.48x | 1.12M | 0.185 | 2.34 | 12.6x |
| `ldaK5` | 4.18x | 1.76M | 2.52e+03 | 1.05e+04 | 4.18x |
| `ch09_m9_2` | 3.74x | 46.7k | 0.00938 | 1.41 | 151x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.83x | 99.2k | 0.816 | 4.66 | 5.72x |
| `arma11` | 2.64x | 11.2k | 0.0333 | 1.96 | 58.9x |
| `gp_pois_regr` | 2.49x | 396k | 0.464 | 6.19 | 13.4x |
| `kronecker_gp` | 2.1x | 2M | 219 | 467 | 2.13x |
| `gp_regr` | 2.02x | 8.82k | 0.0241 | 4.79 | 199x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
