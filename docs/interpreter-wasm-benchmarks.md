# StanLIR Interpreter & Browser WASM Benchmarks

This document tracks repeatable performance benchmarks for:

1. **Native StanLIR bytecode interpreter** (`STANLI_DISABLE_JIT=1`), which also determines first-gradient latency before the JIT finishes compiling in the background.
2. **Browser WebAssembly runtime** (`build-wasm/stanli.js` + `build-wasm/stanli.wasm`, executed under Node via [`tools/bench_wasm.cjs`](../tools/bench_wasm.cjs)), using the default WebAssembly SIMD128 JIT with bytecode-interpreter fallback.
3. **WASM artifact size** (`stanli.wasm` and `stanli.js`, raw and level-9 gzip bytes).

All measurements use Stanli's default compiler mode (`stanli-compile`).

## Prerequisites

- A local `posteriordb` checkout at `deps/posteriordb` (or passed via `--pdb PATH`).
- A built `stanli-compile` binary (auto-detected beside `--native-bench` / `--base-native`, in `deps/stanc3/stanli-compile`, or `build-rel/stanli-compile`; override with `--compiler PATH`).
- For native runs: a release `bench_grad` binary (`build-rel/bench_grad`).
- For WASM runs: Node.js (`node`) and a release WASM build directory (`build-wasm/` containing `stanli.js` and `stanli.wasm`).

## Curated Suite

[`tools/bench_interp_wasm.py`](../tools/bench_interp_wasm.py) runs a fixed 13-model `posteriordb` suite spanning three JIT latency tiers so regressions and interpreter optimizations (such as bytecode VM work) can be measured in under two minutes:

- **Tiny (`< 5 µs` JIT):** `eight_schools-eight_schools_noncentered`, `eight_schools-eight_schools_centered`, `kidiq-kidscore_momhs`, `arK-arK`, `earnings-logearn_interaction`, `radon_mn-radon_variable_intercept_noncentered`
- **Medium (`5–50 µs` JIT):** `nes1972-nes`, `wells_data-wells_daae_c_model`, `butterfly-multi_occupancy`, `radon_all-radon_pooled`
- **Large (`> 50 µs` JIT):** `science_irt-grsm_latent_reg_irt`, `ecdc0401-covid19imperial_v2`, `election88-election88_full`

## How to Run

### Single-build baseline (all 13 models)

```sh
python3 tools/bench_interp_wasm.py \
  --native-bench build-rel/bench_grad \
  --wasm-dir build-wasm \
  --rounds 5 \
  --warmup-ms 150 \
  --measure-ms 200 \
  --json-out /tmp/interp_wasm_baseline.json \
  --tsv-out /tmp/interp_wasm_baseline.tsv
```

Omit `--wasm-dir` to measure native JIT + native interpreter + `--prep` only, or omit `--native-bench` to measure WASM only.

### Paired ABBA comparison

```sh
python3 tools/bench_interp_wasm.py \
  --base-native /path/to/base/bench_grad \
  --new-native /path/to/new/bench_grad \
  --base-wasm /path/to/base/build-wasm \
  --new-wasm /path/to/new/build-wasm \
  --rounds 5 \
  --regression-threshold 5.0 \
  --fail-on-regression
```

Each round runs fresh single-threaded processes (`STAN_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, etc.) in interleaved AB / BA order, reporting per-model medians, `min..max` ranges across rounds, exact `base / new` speedups, WASM binary size deltas, and regression flags.

## Recorded Baseline (`9a021d748`)

- **Commit:** `9a021d748` (`v0.40.0`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Node v26.15.0, Emscripten 4.0.8)
- **Builds:** `build-rel` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_DEBUG_SWITCHES=OFF -DSTANLI_EMBED_STANC=ON`; `build-wasm` configured as in the `wheels.yml` browser job. `--compiler` named the `stanli-compile` in `deps/stanc3/embed/<key>/`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`9a021d748`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 7,713,810 B (7.36 MiB) | 2,659,217 B (2.54 MiB) |
| `stanli.js` | 82,210 B (0.08 MiB) | 21,711 B (0.02 MiB) |

`stanli.wasm` is 2,894,043 B (27.3%) smaller than at `ffb6ee3a9` (`0.38.0`, 10,607,853 B), and its gzipped size fell by 545,811 B (17.0%). The reduction comes from eliminating `stan::math::var` and reverse-mode Stan Math templates from all runtime kernels (pure-`double` analytic pullbacks everywhere, deleting `legacy.hpp`). It is 12,716,656 B (62.2%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B).

### Per-Model Latencies (`9a021d748`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.062 (0.059..0.066) | 0.413 (0.398..0.420) | 6.68x | 2.08 | 53.92 | 0.182 (0.179..0.189) | 0.44x | 42.39 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.072 (0.071..0.077) | 0.491 (0.480..0.550) | 6.79x | 2.02 | 70.33 | 0.215 (0.213..0.226) | 0.44x | 42.27 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.601 (0.561..0.615) | 2.135 (1.993..2.233) | 3.55x | 2.09 | 72.71 | 0.790 (0.787..0.861) | 0.37x | 44.96 |
| tiny | `arK-arK` | 7 | 0.450 (0.420..0.462) | 2.123 (1.967..2.182) | 4.71x | 4.81 | 104.7 | 0.686 (0.668..0.737) | 0.32x | 60.09 |
| tiny | `earnings-logearn_interaction` | 5 | 1.822 (1.803..1.979) | 6.390 (6.306..6.839) | 3.51x | 2.33 | 86.25 | 2.303 (2.270..2.482) | 0.36x | 45.20 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.243 (2.079..2.303) | 5.512 (5.333..5.797) | 2.46x | 3.30 | 95.58 | 4.013 (3.955..4.226) | 0.73x | 50.92 |
| medium | `nes1972-nes` | 10 | 7.689 (7.152..7.929) | 16.09 (14.80..16.38) | 2.09x | 7.24 | 116.7 | 9.926 (9.751..10.64) | 0.62x | 61.60 |
| medium | `wells_data-wells_daae_c_model` | 6 | 12.78 (12.61..14.12) | 13.29 (12.91..14.08) | 1.04x | 2.10 | 27.50 | 27.02 (26.48..29.44) | 2.03x | 40.61 |
| medium | `butterfly-multi_occupancy` | 106 | 6.842 (6.525..7.073) | 19.01 (18.16..20.20) | 2.78x | 17.51 | 4166.4 | 13.82 (13.17..14.44) | 0.73x | 123.72 |
| medium | `radon_all-radon_pooled` | 3 | 10.24 (9.696..10.84) | 43.77 (40.13..45.00) | 4.27x | 8.74 | 114.9 | 14.54 (14.53..15.74) | 0.33x | 63.34 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 55.17 (52.56..58.83) | 58.09 (54.86..60.74) | 1.05x | 10.27 | 158.3 | 117.9 (112.8..123.2) | 2.03x | 76.31 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 122.0 (115.8..128.2) | 332.3 (308.8..346.8) | 2.72x | 47.35 | 2359.5 | 273.7 (272.6..286.8) | 0.82x | 234.65 |
| large | `election88-election88_full` | 90 | 179.4 (164.3..183.9) | 251.1 (237.4..257.6) | 1.40x | 28.32 | 500.0 | 247.0 (230.1..253.6) | 0.98x | 112.00 |
| **geomean** |  |  | **3.853** | **10.82** | **2.81x** | - | - | **6.923** | **0.64x** | - |

### Key Takeaways

These numbers come from a separate run from the `ffb6ee3a9` (`0.38.0`) numbers in Git history; the two builds were not timed in pairs. Treat changes of a few percent as noise. Both native JIT and browser WASM run on stanli's pure-C++17 `veclift` JIT, now with inline table-driven scalar `exp`/`log`/`log1p`/`expm1`, persistent `IrFrame` arenas, and zero-`var` pure-double kernels.

- **Browser WASM gradients are 1.09x faster than in `0.38.0`** (suite geomean `7.556 → 6.923 µs/grad`, **1.35x** faster than `0.37.0`, and **1.74x** faster than `0.36.0`'s `12.03 µs/grad`). Browser WASM is now within **1.80x** of the native `veclift` JIT and **36% faster than the native C++ bytecode interpreter** (`WASM/Interp = 0.64x`). Notable WASM gains vs `0.38.0`: `arK-arK` **1.35x** (`0.925 → 0.686 µs`), `eight_schools_noncentered` **1.30x** (`0.237 → 0.182 µs`), `eight_schools_centered` **1.20x** (`0.259 → 0.215 µs`), `radon_mn-radon_variable_intercept_noncentered` **1.11x** (`4.459 → 4.013 µs`), and `ecdc0401-covid19imperial_v2` **1.11x** (`303.2 → 273.7 µs`).
- **Native `veclift` JIT is 1.03x faster on this suite than `0.38.0`** (suite geomean `3.958 → 3.853 µs/grad`, **1.19x** faster than `0.37.0`'s Cranelift JIT), led by `arK-arK` **1.26x** (`0.567 → 0.450 µs`), `eight_schools_noncentered` **1.16x** (`0.072 → 0.062 µs`), and `eight_schools_centered` **1.14x** (`0.082 → 0.072 µs`).
- **Native bytecode interpreter (`STANLI_DISABLE_JIT=1`)** improved slightly (`10.93 → 10.82 µs/grad` geomean; `Interp/JIT = 2.81x`).
- **`stanli.wasm` shrank 27.3%** (`10.12 → 7.36 MiB` raw, `3.06 → 2.54 MiB` gzipped) after removing all `stan::math::var` reverse-mode templates from the runtime.
- The webR side module (`build-wasm-side`), which shares the `veclift` WASM SIMD128 JIT, is not part of this suite.
