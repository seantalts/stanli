# Corpus benchmark evidence

Run `59032de750b6a393`, started 2026-12-06T17:05:19Z, records 45 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `build/corpus-current/rerun.tsv.run`; these larger artifacts are not hosted with this report.

Run `59032de750b6a393` (2026-12-06): 45 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 45 of 45 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `radon_pooled` | 13.7x | 9.33k | 0.232 | 4.5 | 19.4x |
| <code>radon_partially_pooled_</code><br><code>noncentered</code> | 12.9x | 68.5k | 1.49 | 21.1 | 14.1x |
| <code>radon_partially_pooled_</code><br><code>centered</code> | 12.8x | 47.3k | 1.02 | 14.7 | 14.5x |
| <code>radon_variable_</code><br><code>intercept_centered</code> | 12.7x | 50.6k | 1.72 | 23.6 | 13.7x |
| `radon_county_intercept` | 12.7x | 62.8k | 2.11 | 28.4 | 13.4x |
| <code>radon_variable_</code><br><code>intercept_noncentered</code> | 12.7x | 81.2k | 2.78 | 37.2 | 13.4x |
| <code>radon_variable_slope_</code><br><code>centered</code> | 12.6x | 52.9k | 1.79 | 24.3 | 13.5x |
| <code>radon_variable_slope_</code><br><code>noncentered</code> | 12.5x | 102k | 3.48 | 45.4 | 13x |
| <code>radon_hierarchical_</code><br><code>intercept_centered</code> | 12.2x | 77.7k | 3.64 | 46.6 | 12.8x |
| <code>radon_hierarchical_</code><br><code>intercept_noncentered</code> | 12.2x | 100k | 4.72 | 59.5 | 12.6x |
| `gpcm_latent_reg_irt` | 11.8x | 69k | 8.09 | 98.7 | 12.2x |
| `grsm_latent_reg_irt` | 11.2x | 63.1k | 4.28 | 52 | 12.1x |
| <code>radon_variable_</code><br><code>intercept_slope_centered</code> | 9.99x | 59.7k | 2.65 | 28.3 | 10.7x |
| <code>radon_variable_</code><br><code>intercept_slope_</code><br><code>noncentered</code> | 9.96x | 125k | 5.63 | 58.3 | 10.3x |
| `hbayesdm_dd_hyperbolic` | 7.43x | 54.2k | 1.56 | 14.3 | 9.14x |
| `rats_model` | 7.24x | 54.5k | 0.0465 | 2.12 | 45.7x |
| `nn_rbm1bJ100` † | 3.96x | 5k | 573 | 2.26e+03 | 3.95x |
| `radon_county` | 3.71x | 48.8k | 1.06 | 5.78 | 5.47x |
| `hdbayes_pwe_npp` | 3.48x | 28.1k | 0.0787 | 3.77 | 47.9x |
| `oncobayes2_blrm_exnex_sa` | 3.21x | 25.3k | 0.0681 | 12.5 | 184x |
| `normal_mixture` | 2.93x | 7.96k | 0.228 | 1.99 | 8.7x |
| `rstanarm_glmer_bernoulli` | 2.92x | 57.3k | 0.367 | 15.4 | 41.9x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo2</code> | 2.85x | 34.3k | 0.249 | 13 | 52.2x |
| <code>examplemodels_sum_to_</code><br><code>zero_binomial</code> | 2.65x | 27.9k | 0.149 | 3.82 | 25.6x |
| `pilots` | 2.53x | 551k | 0.202 | 2.66 | 13.2x |
| <code>oncobayes2_blrm_exnex_</code><br><code>combo3</code> | 2.47x | 33.5k | 0.925 | 14.6 | 15.8x |
| `extra_hurdle_poisson` | 2.14x | 8.4k | 0.00852 | 1.47 | 172x |
| `normal_mixture_k` | 2.1x | 243k | 42.8 | 92.2 | 2.15x |
| `prophet` | 2.08x | 1.66M | 56 | 120 | 2.14x |
| `gp_pois_regr` | 1.78x | 396k | 0.613 | 6.14 | 10x |
| `rstanarm_glm_gaussian` | 1.68x | 14.9k | 0.0784 | 23.6 | 301x |
| `gp_regr` | 1.63x | 8.82k | 0.0244 | 4.79 | 196x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 1.6x | 99.2k | 1.34 | 4.53 | 3.39x |
| `s2_ar_cov` | 1.6x | 11.2k | 0.055 | 6.19 | 113x |
| `rbioacc_odetk` | 1.48x | 20.4k | 3.26 | 10.2 | 3.12x |
| `rstanarm_glmer_nb_count` | 1.4x | 221k | 1.57 | 17.6 | 11.2x |
| `one_comp_mm_elim_abs` | 1.3x | 18.9k | 6.48 | 10.7 | 1.66x |
| `s2_beta_binomial` | 1.29x | 10.4k | 0.0493 | 2.6 | 52.7x |
| `rstanarm_polr` | 1.27x | 15.2k | 0.104 | 4.92 | 47.3x |
| `hdbayes_lm_npp` | 1.24x | 88.7k | 0.167 | 6.47 | 38.7x |
| `hbayesdm_prl_rp` | 1.22x | 49.6k | 8.06 | 13.4 | 1.66x |
| `hbayesdm_igt_pvl_delta` | 1.15x | 112k | 4.81 | 9.51 | 1.98x |
| `hbayesdm_gng_m4` | 1.07x | 67.7k | 22.6 | 31.5 | 1.4x |
| `examplemodels_sur` | 1.04x | 30.2k | 0.597 | 4.77 | 8x |
| `garch11` | 1.03x | 23.3k | 0.19 | 2.07 | 10.9x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
