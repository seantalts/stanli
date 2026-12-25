# Corpus benchmark evidence

Run `9d814572eee3adf2`, started 2026-12-25T05:03:32Z, records 12 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/w4-m3-bench/rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `9d814572eee3adf2` (2026-12-25): 12 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 12 of 12 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `logearn_height` | 9.7x | 138k | 0.164 | 3.12 | 19.1x |
| `sesame_one_pred_a` | 7.58x | 15.5k | 0.0125 | 1.62 | 129x |
| `kidscore_momiq` | 6.77x | 60.1k | 0.044 | 1.87 | 42.6x |
| `GLM_Binomial_model` | 5.61x | 13.3k | 0.0132 | 2.3 | 174x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.6x | 23.8k | 0.0761 | 2.6 | 34.2x |
| `GLMM1_model` | 4.57x | 32.8k | 0.248 | 3.31 | 13.3x |
| `brms_ma` | 3.94x | 11.1k | 0.0199 | 3.14 | 158x |
| `ch09_m9_2` | 3.44x | 46.7k | 0.0101 | 1.41 | 140x |
| `GLMM_Poisson_model` | 2.92x | 75.6k | 0.0549 | 3.02 | 55.1x |
| `arma11` | 2.71x | 11.2k | 0.0331 | 1.96 | 59.3x |
| `2pl_latent_reg_irt` | 2.62x | 51.2k | 2.82 | 12.6 | 4.49x |
| `garch11` | 1.95x | 23.3k | 0.109 | 2.08 | 19.1x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
