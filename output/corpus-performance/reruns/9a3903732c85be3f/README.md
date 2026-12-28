# Corpus benchmark evidence

Run `9a3903732c85be3f`, started 2026-12-28T12:14:06Z, records 8 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/stanli-bench-415/rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `9a3903732c85be3f` (2026-12-28): 8 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 8 of 8 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `kidscore_momhs` | 6.22x | 24.8k | 0.023 | 1.73 | 75.3x |
| `GLM_Binomial_model` | 5.51x | 13.3k | 0.0122 | 2.3 | 188x |
| `GLMM1_model` | 4.48x | 32.8k | 0.246 | 3.3 | 13.4x |
| `ch09_m9_2` | 3.81x | 46.7k | 0.00971 | 1.41 | 145x |
| `arma11` | 2.9x | 11.2k | 0.0309 | 1.97 | 63.7x |
| `GLMM_Poisson_model` | 2.89x | 75.6k | 0.0541 | 3.02 | 55.8x |
| `2pl_latent_reg_irt` | 2.56x | 51.2k | 2.86 | 12.6 | 4.42x |
| `GLM_Poisson_model` | 2.54x | 29.5k | 0.0212 | 2.31 | 109x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
