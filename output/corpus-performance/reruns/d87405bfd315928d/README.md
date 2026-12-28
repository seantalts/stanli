# Corpus benchmark evidence

Run `d87405bfd315928d`, started 2026-12-28T14:29:39Z, records 42 application models.

The manifest identifies the exact sources, inputs, binaries and settings. The summary, raw paired observations and command events are retained here. The table below gives each model's setup time plus its gradient count times its measured gradient time. Full sampling is not run. Failures remain in the inventory.

Full inputs, generated code and command logs remain locally at `/tmp/stanli-bench-415-final/rerun1.tsv.run`; these larger artifacts are not hosted with this report.

Run `d87405bfd315928d` (2026-12-28): 42 models, 6 alternating gradient pairs.

CmdStan stanc and build times for 42 of 42 models were reused from the build cache and not remeasured in this run.

| Model | CmdStan / Stanli<br>gradient | Gradients | Stanli total<br>sampling (s) | CmdStan total<br>sampling (s) | CmdStan / Stanli<br>total sampling |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ch12_m12_4` | 4.19e+03x | 18.6k | 0.0221 | 44.5 | 2.01e+03x |
| `ch12_m12_3` | 203x | 10.8k | 0.0123 | 1.6 | 130x |
| `ch12_m12_3_alt` | 185x | 11k | 0.0119 | 1.58 | 134x |
| <code>casestudies_stanecon_</code><br><code>joint_iv</code> | 28.5x | 28.4k | 0.111 | 10.7 | 95.9x |
| `ch12_m12_7` | 23x | 48.6k | 5.56 | 130 | 23.3x |
| `ch12_m12_6` | 22.6x | 111k | 14 | 315 | 22.5x |
| `ch12_m12_5` | 21.4x | 37.4k | 4.68 | 103 | 22x |
| `ch09_m5_8s` | 11x | 1.37M | 0.278 | 4.78 | 17.2x |
| `ch09_m5_8s2` | 10.8x | 1.11M | 0.237 | 4.21 | 17.8x |
| `log10earn_height` | 9.32x | 143k | 0.172 | 3.12 | 18.1x |
| <code>casestudies_scr_</code><br><code>marginalized</code> | 8.28x | 15.7k | 3.54 | 31.4 | 8.89x |
| `sesame_one_pred_a` | 7.35x | 15.5k | 0.0127 | 1.61 | 128x |
| <code>casestudies_gumbel_</code><br><code>copula</code> | 6.33x | 14.4k | 0.0915 | 2.21 | 24.1x |
| `ch09_mp` | 6.32x | 38.9k | 0.00856 | 1.16 | 136x |
| <code>casestudies_splines_b_</code><br><code>spline</code> | 4.71x | 120k | 0.074 | 3.34 | 45.1x |
| `brms_zoi_beta` | 4.57x | 12.1k | 0.0312 | 2.57 | 82.5x |
| `ch11_m_pois` | 4.39x | 6.85k | 0.00885 | 1.4 | 158x |
| `brms_ma` | 4.28x | 11.1k | 0.0185 | 3.14 | 170x |
| `ch09_m9_1` | 4.02x | 11.3k | 0.0167 | 2.04 | 122x |
| `ch09_m9_1_chains4` | 4.01x | 11.3k | 0.0161 | 2.04 | 127x |
| <code>casestudies_mvgam_beta_</code><br><code>var</code> | 3.88x | 630k | 8.02 | 44.1 | 5.5x |
| `bym2_offset_only` | 3.61x | 202k | 6.22 | 26.1 | 4.19x |
| `ch09_m9_2` | 3.6x | 46.7k | 0.00976 | 1.41 | 145x |
| <code>casestudies_mixedsolver_</code><br><code>twocpt</code> † | 3.58x | 5k | 59.9 | 222 | 3.71x |
| `ch11_m11_5` | 3.52x | 29.3k | 0.132 | 2.48 | 18.8x |
| `aalto_binomb` | 3.46x | 5.61k | 0.00856 | 1.28 | 150x |
| `ch11_m11_9` | 3.46x | 5.08k | 0.00915 | 1.49 | 163x |
| `ch09_m9_3` | 3.41x | 10.8k | 0.00878 | 1.41 | 160x |
| `ch13_m13_1` | 3.18x | 18.5k | 0.0174 | 1.92 | 110x |
| `ch11_m11_4` | 3.16x | 16.5k | 0.0707 | 2.17 | 30.6x |
| `ch13_m13_2` | 2.93x | 22.9k | 0.021 | 2.11 | 100x |
| <code>casestudies_birthdays_</code><br><code>hsgp</code> | 2.72x | 269k | 3.67 | 15.1 | 4.13x |
| `ch11_m11_10` | 2.72x | 10.7k | 0.0112 | 2.24 | 201x |
| `arma11` | 2.55x | 11.2k | 0.0329 | 1.96 | 59.7x |
| `ch11_m11_8` | 2.47x | 50.9k | 0.0199 | 1.89 | 94.9x |
| `ch09_m9_4` | 2.33x | 1.55M | 0.213 | 1.92 | 9.01x |
| `ch11_m11_7` | 2.3x | 7.03k | 0.00949 | 1.77 | 187x |
| `ch09_m9_5` | 2.28x | 398k | 0.061 | 1.57 | 25.7x |
| `ch11_m11_6` | 1.95x | 16.7k | 0.017 | 1.98 | 116x |
| `ch12_m12_1` | 1.95x | 11.8k | 0.0179 | 2.21 | 123x |
| `ch11_m11_11` | 1.83x | 143k | 0.0609 | 2.67 | 43.9x |
| `ch12_m12_2` | 1.6x | 64.2k | 0.0564 | 3.14 | 55.7x |

Total sampling is an estimate: each engine's measured setup time + the number of gradients a 1,000 warmup + 1,000 draw run takes (measured once per model) × its warm gradient time, averaged over 10 points of that run. The same gradient count is used for both engines. Full sampling is not run.

† The reference run did not finish, so this model uses 5,000 gradients at the fixed points.
