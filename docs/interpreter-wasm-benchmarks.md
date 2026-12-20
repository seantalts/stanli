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

## Recorded Baseline (`4ec1b9def`)

- **Commit:** `4ec1b9def` (`v0.41.0`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Node v26.15.0, Emscripten 6.0.6)
- **Builds:** native `build` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_DEBUG_SWITCHES=OFF`; `build-wasm` configured as in the `wheels.yml` browser job (`-DSTANLI_STAN_DENSITY_ORACLE=OFF -DSTANLI_DEBUG_SWITCHES=OFF -DSTANLI_ENABLE_JIT=OFF`). `--compiler` named the `stanli-compile` in `deps/stanc3/embed/<key>/`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`4ec1b9def`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 8,822,076 B (8.41 MiB) | 2,892,637 B (2.76 MiB) |
| `stanli.js` | 83,979 B (0.08 MiB) | 21,953 B (0.02 MiB) |

`stanli.wasm` is 1,785,777 B (16.8%) smaller than at `ffb6ee3a9` (`0.38.0`, 10,607,853 B), and 11,608,390 B (56.8%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B).

### Per-Model Latencies (`4ec1b9def`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.060 (0.058..0.064) | 0.410 (0.394..0.429) | 6.78x | 1.92 | 54.88 | 0.180 (0.179..0.188) | 0.44x | 39.10 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.075 (0.070..0.078) | 0.504 (0.492..0.530) | 6.76x | 2.18 | 77.79 | 0.220 (0.210..0.246) | 0.44x | 40.04 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.580 (0.555..0.603) | 2.160 (2.094..2.257) | 3.72x | 2.11 | 77.33 | 0.800 (0.785..0.855) | 0.37x | 40.42 |
| tiny | `arK-arK` | 7 | 0.453 (0.437..0.465) | 1.965 (1.954..2.180) | 4.34x | 4.86 | 107.7 | 0.692 (0.675..0.729) | 0.35x | 58.07 |
| tiny | `earnings-logearn_interaction` | 5 | 1.932 (1.792..1.985) | 6.446 (6.084..6.530) | 3.34x | 2.14 | 86.21 | 2.426 (2.260..2.464) | 0.38x | 45.12 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.271 (2.067..2.312) | 5.650 (5.248..5.844) | 2.49x | 3.04 | 92.96 | 4.206 (4.012..4.241) | 0.74x | 46.74 |
| medium | `nes1972-nes` | 10 | 7.484 (6.979..7.602) | 15.30 (14.61..15.64) | 2.04x | 6.66 | 116.3 | 9.982 (9.441..10.12) | 0.65x | 59.94 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.52 (12.81..13.95) | 13.82 (12.91..13.93) | 1.02x | 2.10 | 28.00 | 27.34 (26.29..29.15) | 1.98x | 38.30 |
| medium | `butterfly-multi_occupancy` | 106 | 6.873 (6.610..7.278) | 19.16 (18.33..20.25) | 2.79x | 17.59 | 4567.0 | 14.17 (14.08..14.78) | 0.74x | 110.74 |
| medium | `radon_all-radon_pooled` | 3 | 10.18 (9.695..10.81) | 41.44 (40.30..44.44) | 4.07x | 8.78 | 118.6 | 15.43 (14.72..15.87) | 0.37x | 57.60 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 56.77 (52.96..58.96) | 57.43 (54.92..60.63) | 1.01x | 9.45 | 151.0 | 101.8 (100.3..108.2) | 1.77x | 75.58 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 120.9 (114.9..128.1) | 323.2 (306.9..341.8) | 2.67x | 50.88 | 2618.9 | 286.7 (269.1..288.9) | 0.89x | 214.19 |
| large | `election88-election88_full` | 90 | 168.5 (166.7..183.2) | 242.8 (234.8..260.2) | 1.44x | 28.35 | 507.1 | 241.6 (219.4..243.2) | 1.00x | 108.67 |
| **geomean** |  |  | **3.863** | **10.70** | **2.77x** | - | - | **6.982** | **0.65x** | - |

### Key Takeaways

These numbers come from a separate run from earlier releases in Git history; the builds were not timed in pairs, so treat changes of a few percent as noise. Both native JIT and browser WASM run on stanli's pure-C++17 `veclift` JIT, with inline table-driven scalar `exp`/`log`/`log1p`/`expm1`, persistent `IrFrame` arenas, zero-`var` pure-double kernels, and within-chain loop parallelization (`OP_PAR_FOR`, single-threaded here).

- **Browser WASM gradients are 1.08x faster than in `0.38.0`** (suite geomean `7.556 → 6.982 µs/grad`, **1.34x** faster than `0.37.0`, and **1.72x** faster than `0.36.0`'s `12.03 µs/grad`). Browser WASM is within **1.81x** of the native `veclift` JIT and **35% faster than the native C++ bytecode interpreter** (`WASM/Interp = 0.65x`). Notable WASM gains vs `0.38.0`: `arK-arK` **1.34x** (`0.925 → 0.692 µs`), `eight_schools_noncentered` **1.32x** (`0.237 → 0.180 µs`), `eight_schools_centered` **1.18x** (`0.259 → 0.220 µs`), and `science_irt-grsm_latent_reg_irt` **1.16x** faster than `0.40.0` (`117.9 → 101.8 µs`).
- **Native `veclift` JIT** matches `0.40.0` (`3.853 → 3.863 µs/grad` geomean, **1.19x** faster than `0.37.0`'s Cranelift JIT), with `election88-election88_full` improving to `168.5 µs` (`1.06x` vs `0.40.0`).
- **Native bytecode interpreter (`STANLI_DISABLE_JIT=1`)** improved slightly (`10.82 → 10.70 µs/grad` geomean; `Interp/JIT = 2.77x`).
- **`stanli.wasm` is 8.41 MiB raw / 2.76 MiB gzipped** (16.8% smaller than `0.38.0` and 56.8% smaller than pre-StanLIR), reflecting the new `0.41.0` runtime features (WALNUTS, Pathfinder, within-chain `OP_PAR_FOR`, `@grad`, and `veclift` small-matrix kernels) while keeping all kernels free of `stan::math::var`.
- The webR side module (`build-wasm-side`), which shares the `veclift` WASM SIMD128 JIT, is not part of this suite.
