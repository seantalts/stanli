# Corpus benchmark evidence

Run `9208f8eed7faee74`, started 2026-12-25T19:56:39Z, records 26 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/rel045-final-m3/rerun2.tsv.run`; these larger artifacts are not hosted with this report.

Run `9208f8eed7faee74` (2026-12-25): 26 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 26 of 26 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 22x | 77.7k | 2.21 | 49.7 | 22.5x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 21.4x | 100k | 2.88 | 63.1 | 21.9x |
| `radon_county_intercept` | 18.6x | 62.8k | 1.55 | 30 | 19.3x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12.3x | 59.7k | 2.34 | 30.5 | 13x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 12.1x | 125k | 5.02 | 62.4 | 12.4x |
| <code>stanguide_map_rect_</code><br><code>logistic</code> | 7.84x | 8.49k | 0.011 | 2.54 | 231x |
| `brms_lognormal` | 7.04x | 8.28k | 0.0114 | 2.55 | 223x |
| `brms_me` | 6.29x | 57.9k | 0.035 | 3.07 | 87.6x |
| <code>stanguide_integrate_1d_</code><br><code>normal</code> | 5.91x | 23.8k | 0.0746 | 2.61 | 35x |
| `brms_mixture` | 5.69x | 303k | 0.374 | 5.7 | 15.2x |
| `brms_me2_nomecor` | 5.65x | 50.4k | 0.0416 | 3.41 | 82.1x |
| <code>state_space_stochastic_</code><br><code>level_stochastic_</code><br><code>seasonal</code> | 5.59x | 1.03M | 3.97 | 25.9 | 6.53x |
| `brms_mi_trunc_lb` | 4.82x | 37.9k | 0.061 | 3.51 | 57.6x |
| `brms_me2` | 4.48x | 71.6k | 0.0805 | 5.99 | 74.4x |
| `stanguide_copula` | 4.33x | 13.5k | 0.0879 | 4.19 | 47.7x |
| `nn_rbm1bJ100` † | 4.09x | 5k | 586 | 2.38e+03 | 4.07x |
| `ch09_m9_2` | 3.9x | 46.7k | 0.0153 | 1.41 | 92.4x |
| `brms_ma` | 3.83x | 11.1k | 0.0188 | 3.14 | 167x |
| `brms_mi_nhanes` | 3.59x | 312k | 0.186 | 4.18 | 22.5x |
| `stanguide_cjs_history` | 3.3x | 60.8k | 0.0154 | 1.86 | 121x |
| `brms_mi_lognormal` | 2.93x | 14.8k | 0.0214 | 3.47 | 162x |
| `arma11` | 2.64x | 11.2k | 0.0368 | 1.97 | 53.5x |
| `stanguide_changepoint` | 2.62x | 7.05k | 0.717 | 3.98 | 5.55x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.53x | 99.2k | 0.886 | 4.63 | 5.22x |
| `brms_mi` | 2.42x | 15.1k | 0.0165 | 2.72 | 165x |
| `stanguide_ode_adjoint` | 1.87x | 23.4k | 3.44 | 9.67 | 2.81x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
