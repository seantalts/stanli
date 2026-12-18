# Corpus benchmark evidence

Run `55185cab71dda432`, started 2026-12-18T14:26:43Z, records 88 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/bench-0380/corpus-0380-404-rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `55185cab71dda432` (2026-12-18): 88 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 88 of 88 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch12_m12_4` | 4.08e+03x | 18.6k | 0.0549 | 45.1 | 823x |
| `ch12_m12_3` | 150x | 10.8k | 0.0121 | 1.59 | 132x |
| `ch12_m12_3_alt` | 141x | 11k | 0.0121 | 1.58 | 131x |
| `arK` | 21.9x | 59.1k | 0.0443 | 2.54 | 57.2x |
| `ch12_m12_7` | 19.5x | 48.6k | 6.68 | 131 | 19.7x |
| `ch12_m12_5` | 18.1x | 37.4k | 5.6 | 103 | 18.4x |
| `ch12_m12_6` | 14.2x | 111k | 22.6 | 315 | 14x |
| `ch09_m5_8s` | 11.6x | 1.37M | 0.272 | 4.85 | 17.8x |
| `ch09_m5_8s2` | 11.1x | 1.11M | 0.234 | 4.26 | 18.2x |
| `kidscore_interaction_z` | 10.7x | 24k | 0.0297 | 2.08 | 70.2x |
| `kidscore_interaction_c2` | 10.5x | 17.7k | 0.0252 | 1.95 | 77.4x |
| `kidscore_interaction_c` | 10.5x | 15.2k | 0.0217 | 1.94 | 89.2x |
| `kidscore_mom_work` | 10.4x | 40.5k | 0.045 | 2.08 | 46.2x |
| `walker_rw1_model` | 10.4x | 16.9k | 0.154 | 6.02 | 39.1x |
| `kidscore_interaction` | 10.3x | 178k | 0.171 | 3.46 | 20.2x |
| `log10earn_height` | 9.17x | 143k | 0.172 | 3.12 | 18.1x |
| `kidscore_momhsiq` | 8.49x | 90.5k | 0.0764 | 2.31 | 30.3x |
| `sw_se` | 7.13x | 7.2k | 0.0103 | 2.33 | 227x |
| `sw_weights` | 7.1x | 9.98k | 0.0189 | 2.33 | 123x |
| `sw_nonlinear` | 6.72x | 10.9k | 0.0138 | 2.74 | 199x |
| `sw_spline_t2` | 6.66x | 38.1k | 0.0299 | 3.89 | 130x |
| `sw_spline_s` | 6.26x | 37.6k | 0.0218 | 3.36 | 154x |
| `walker_rw1_model_naive` | 6.26x | 453k | 1.25 | 11.1 | 8.93x |
| `kidscore_momhs` | 6.23x | 24.8k | 0.0232 | 1.73 | 74.5x |
| `sw_re_pois` | 6.13x | 30k | 0.0214 | 3.4 | 159x |
| `sw_mv_rescor` | 5.82x | 13.3k | 0.0316 | 5.25 | 166x |
| `sw_re_gauss` | 5.6x | 29.1k | 0.0185 | 3.46 | 187x |
| `sw_zi_binomial` | 5.33x | 10.2k | 0.0318 | 2.24 | 70.6x |
| `bmgarch_bekk_arma` | 5.19x | 414k | 36.6 | 204 | 5.58x |
| `ch09_mp` | 5.01x | 38.9k | 0.0077 | 1.16 | 151x |
| `sw_re_slope` | 5.01x | 53.4k | 0.039 | 5.88 | 151x |
| `sw_mono` | 4.95x | 20.4k | 0.0219 | 2.85 | 130x |
| `sw_re_bern` | 4.35x | 27.4k | 0.0205 | 3.54 | 173x |
| `sw_zi_poisson` | 4.18x | 11.5k | 0.019 | 2.2 | 116x |
| `blr` | 3.81x | 32.4k | 0.0171 | 2.14 | 125x |
| `bym2_offset_only` | 3.55x | 202k | 6.19 | 25.3 | 4.08x |
| `ch09_m9_3` | 3.53x | 10.8k | 0.00803 | 1.41 | 175x |
| `ch09_m9_1_chains4` | 3.51x | 11.3k | 0.0169 | 2.04 | 121x |
| `ch09_m9_2` | 3.49x | 46.7k | 0.00976 | 1.41 | 145x |
| `ch09_m9_1` | 3.48x | 11.3k | 0.0175 | 2.04 | 117x |
| `ch11_m_pois` | 3.45x | 6.85k | 0.00807 | 1.4 | 173x |
| `i320_gp_matern32` | 3.39x | 133k | 1.15 | 10.3 | 8.94x |
| `sw_re_negbin` | 3.35x | 30.3k | 0.0393 | 3.68 | 93.6x |
| `i320_mi_nhanes` | 3.29x | 312k | 0.19 | 4.16 | 21.9x |
| `bayesdfa_dfa` | 3.25x | 171k | 0.217 | 32.2 | 149x |
| `wells_dist` | 3.06x | 26.5k | 0.366 | 2.81 | 7.67x |
| `sw_student` | 3.01x | 12.7k | 0.0176 | 2.71 | 154x |
| `sw_poisson` | 2.94x | 9.85k | 0.011 | 1.91 | 173x |
| <code>examplemodels_stochvol_</code><br><code>optimized</code> | 2.81x | 99.2k | 0.793 | 4.66 | 5.88x |
| `ch11_m11_9` | 2.8x | 5.08k | 0.00879 | 1.49 | 169x |
| `accel_splines` | 2.79x | 1.86M | 6.45 | 21.5 | 3.33x |
| `irt_2pl` | 2.77x | 61.4k | 0.795 | 5.13 | 6.45x |
| `ch11_m11_10` | 2.62x | 10.7k | 0.0109 | 2.24 | 206x |
| `arma11` | 2.58x | 11.2k | 0.0338 | 1.96 | 58.1x |
| `bmgarch_ccc` | 2.47x | 62.2k | 4.03 | 23.8 | 5.91x |
| `sw_weibull` | 2.45x | 10.3k | 0.0303 | 2.76 | 90.9x |
| `sw_negbinomial` | 2.42x | 1.49M | 0.932 | 4.43 | 4.75x |
| `iohmm_reg` | 2.41x | 462k | 65.9 | 165 | 2.5x |
| `ch09_m9_4` | 2.37x | 1.55M | 0.21 | 1.92 | 9.13x |
| `ch09_m9_5` | 2.37x | 398k | 0.0599 | 1.57 | 26.2x |
| `ch11_m11_8` | 2.32x | 50.9k | 0.0209 | 1.89 | 90.7x |
| `ch11_m11_5` | 2.26x | 29.3k | 0.197 | 2.48 | 12.6x |
| `i320_sratio_plain` | 2.26x | 15.4k | 0.506 | 3.72 | 7.34x |
| `sw_sratio` | 2.2x | 10.4k | 0.357 | 3.21 | 9.01x |
| `sw_mv_norescor` | 2.18x | 11.6k | 0.0152 | 2.3 | 151x |
| `sw_zi_negbin` | 2.17x | 20.5k | 0.0556 | 2.37 | 42.7x |
| `bones_model` | 2.12x | 14.7k | 0.385 | 3.28 | 8.53x |
| `ch11_m11_6` | 2.06x | 16.7k | 0.0159 | 1.98 | 124x |
| `ch11_m11_4` | 2.03x | 16.5k | 0.104 | 2.16 | 20.8x |
| `ch13_m13_1` | 2.01x | 18.5k | 0.0205 | 1.93 | 93.8x |
| `ch11_m11_7` | 1.98x | 7.03k | 0.0098 | 1.77 | 181x |
| `ch13_m13_2` | 1.95x | 22.9k | 0.0251 | 2.11 | 84x |
| `sw_trunc` | 1.95x | 27.2k | 0.107 | 2.59 | 24.3x |
| `beeguts_guts_sd` | 1.84x | 18.9k | 10.1 | 23.3 | 2.31x |
| `ch11_m11_11` | 1.84x | 143k | 0.0609 | 2.67 | 43.9x |
| `wells_interaction_model` | 1.83x | 32.1k | 0.38 | 2.71 | 7.14x |
| <code>wells_interaction_c_</code><br><code>model</code> | 1.8x | 11.2k | 0.138 | 2.37 | 17.2x |
| `wells_dae_model` | 1.79x | 24.2k | 0.29 | 2.55 | 8.8x |
| `sw_skewnormal` | 1.79x | 15.5k | 0.0321 | 2.85 | 88.7x |
| `sw_vonmises` | 1.77x | 730k | 0.722 | 3.77 | 5.22x |
| `wells_dae_c_model` | 1.73x | 16.5k | 0.197 | 2.51 | 12.8x |
| `wells_dist100ars_model` | 1.7x | 19.1k | 0.22 | 2.4 | 10.9x |
| `wells_daae_c_model` | 1.61x | 17.6k | 0.243 | 2.58 | 10.6x |
| `wells_dae_inter_model` | 1.59x | 12.8k | 0.185 | 2.45 | 13.3x |
| `ch12_m12_2` | 1.53x | 64.2k | 0.0582 | 3.14 | 53.9x |
| `ch12_m12_1` | 1.46x | 11.8k | 0.02 | 2.21 | 110x |
| `wells_dist100_model` | 1.36x | 11.5k | 0.159 | 2.19 | 13.7x |
| `bayesdfa_dfa_gp` | 1.31x | 86.1k | 0.673 | 32.5 | 48.3x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.
