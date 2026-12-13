# Corpus benchmark evidence

Run `4807ad039ba5b53d`, started 2026-12-13T05:05:08Z, records 54 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/vff/corpus_vff_rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `4807ad039ba5b53d` (2026-12-13): 54 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 54 of 54 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `radon_pooled` | 28.6x | 9.33k | 0.13 | 4.71 | 36.2x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 19.3x | 100k | 3.15 | 62.6 | 19.9x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 17.2x | 52.9k | 1.4 | 25.7 | 18.3x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 16.9x | 102k | 2.72 | 47.8 | 17.6x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 16.8x | 50.6k | 1.4 | 24.9 | 17.9x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 16.7x | 81.2k | 2.24 | 39.2 | 17.5x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 13.7x | 47.3k | 1.02 | 15.5 | 15.1x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 13.3x | 68.5k | 1.55 | 22.2 | 14.3x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 12x | 59.7k | 2.31 | 29.3 | 12.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 11.9x | 125k | 4.93 | 61 | 12.4x |
| `sw_se` | 6.13x | 7.2k | 0.0116 | 2.33 | 200x |
| `walker_rw1_model_naive` | 5.41x | 453k | 1.44 | 11.2 | 7.72x |
| `s2_car_esicar` | 5.25x | 28.9k | 0.0231 | 3.4 | 147x |
| `s2_car_icar` | 5.13x | 1.7M | 0.575 | 6.12 | 10.7x |
| `oncobayes2_blrm_exnex_sa` | 4.72x | 25.3k | 0.0627 | 12.5 | 200x |
| `sw_spline_s` | 4.56x | 37.6k | 0.0256 | 3.36 | 131x |
| `sw_zi_binomial` | 4.31x | 10.2k | 0.0194 | 2.24 | 115x |
| `radon_county` | 4.12x | 48.8k | 1.01 | 5.98 | 5.9x |
| `nn_rbm1bJ100` † | 4.08x | 5k | 581 | 2.36e+03 | 4.06x |
| `sw_dist_sigma` | 3.5x | 10.7k | 0.0166 | 2.68 | 162x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 3.46x | 34.3k | 0.231 | 13 | 56.4x |
| `sw_weights` | 3.45x | 9.98k | 0.015 | 2.33 | 155x |
| `sw_cumulative` | 3.21x | 9.89k | 0.0774 | 2.82 | 36.4x |
| `s2_categorical_re` | 2.77x | 34.6k | 0.105 | 4.63 | 44x |
| `sw_cens` | 2.61x | 10.8k | 0.0204 | 3.17 | 156x |
| `sw_spline_t2` | 2.6x | 38.1k | 0.0572 | 3.88 | 67.9x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.59x | 33.5k | 0.912 | 14.6 | 16x |
| `normal_mixture` | 2.57x | 7.96k | 0.272 | 2.03 | 7.45x |
| `wells_dist` | 2.56x | 26.5k | 0.439 | 2.8 | 6.39x |
| `walker_rw1_model` | 2.55x | 16.9k | 0.584 | 5.99 | 10.3x |
| `pilots` | 2.45x | 551k | 0.223 | 2.69 | 12.1x |
| `sw_cratio_cs` | 2.44x | 13.7k | 0.59 | 5.01 | 8.5x |
| `prophet` | 2.39x | 1.66M | 52.1 | 126 | 2.43x |
| `s2_cens_interval` | 2.34x | 8.94k | 0.0266 | 2.61 | 98.1x |
| `sw_sratio` | 2.32x | 10.4k | 0.352 | 3.23 | 9.17x |
| `sw_cumulative_cs` | 2.26x | 22.3k | 0.614 | 4.99 | 8.12x |
| `sw_student` | 2.24x | 12.7k | 0.0192 | 2.71 | 141x |
| `sw_cratio` | 2.16x | 10.4k | 0.349 | 3.16 | 9.06x |
| `sw_weibull` | 2.13x | 10.3k | 0.0236 | 2.76 | 117x |
| `one_comp_mm_elim_abs` | 2.06x | 18.9k | 4.34 | 11.1 | 2.56x |
| `wells_dae_model` | 1.83x | 24.2k | 0.286 | 2.55 | 8.9x |
| `wells_interaction_model` | 1.82x | 32.1k | 0.38 | 2.7 | 7.12x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.8x | 11.2k | 0.137 | 2.36 | 17.3x |
| `sw_zi_poisson` | 1.78x | 11.5k | 0.0261 | 2.2 | 84.4x |
| `sw_vonmises` | 1.77x | 730k | 0.628 | 3.62 | 5.76x |
| `wells_dist100ars_model` | 1.72x | 19.1k | 0.221 | 2.4 | 10.9x |
| `sw_trunc` | 1.72x | 27.2k | 0.121 | 2.59 | 21.4x |
| `wells_dae_c_model` | 1.72x | 16.5k | 0.196 | 2.51 | 12.8x |
| `normal_mixture_k` | 1.7x | 243k | 55.8 | 96.7 | 1.73x |
| `wells_daae_c_model` | 1.63x | 17.6k | 0.241 | 2.58 | 10.7x |
| `wells_dae_inter_model` | 1.58x | 12.8k | 0.186 | 2.45 | 13.2x |
| `sw_zi_negbin` | 1.52x | 20.5k | 0.0713 | 2.37 | 33.3x |
| `sw_skewnormal` | 1.5x | 15.5k | 0.0339 | 2.85 | 84x |
| `wells_dist100_model` | 1.38x | 11.5k | 0.158 | 2.19 | 13.8x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
