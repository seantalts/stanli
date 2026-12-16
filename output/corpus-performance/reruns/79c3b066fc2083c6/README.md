# Corpus benchmark evidence

Run `79c3b066fc2083c6`, started 2026-12-16T01:46:35Z, records 4 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build/corpus-current/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `79c3b066fc2083c6` (2026-12-16): 4 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 4 of 4 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| <code>eight_schools_</code><br><code>noncentered</code> | 4.74x | 17.3k | 0.00947 | 2.27 | 239x |
| <code>ecoensemble_</code><br><code>hierarchical_</code><br><code>withdrivers_conj</code> | 3.23x | 192k | 17 | 74.9 | 4.4x |
| <code>ecoensemble_</code><br><code>hierarchical_withdrivers</code> | 3.16x | 163k | 14.4 | 65.8 | 4.55x |
| `eight_schools_centered` | 3.11x | 32.4k | 0.0113 | 1.92 | 171x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
