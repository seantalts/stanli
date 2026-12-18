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

## Recorded Baseline (`ffb6ee3a9`)

- **Commit:** `ffb6ee3a9` (`v0.38.0`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Node v26.15.0, Emscripten 6.0.6)
- **Builds:** `build-rel` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_DEBUG_SWITCHES=OFF -DSTANLI_EMBED_STANC=ON`; `build-wasm` configured as in the `wheels.yml` browser job. `--compiler` named the `stanli-compile` in `deps/stanc3/embed/<key>/`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`ffb6ee3a9`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 10,607,853 B (10.12 MiB) | 3,205,028 B (3.06 MiB) |
| `stanli.js` | 83,634 B (0.08 MiB) | 21,895 B (0.02 MiB) |

`stanli.wasm` is 2,968,591 B (21.9%) smaller than at `f56b37071` (`0.37.0`, 13,576,444 B), and its gzipped size fell by 247,070 B (7.2%). The reduction comes from unifying the browser JIT on `veclift` (`-9.3K` LOC), LZ77-packing `stdlib_mir.inc` (`-679 KB`), and migrating additional C++ density templates (`multi_normal`, `dirichlet`, array `categorical`/ordered, pure-double Wiener) out of the runtime. It is 9,822,613 B (48.1%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B).

### Per-Model Latencies (`ffb6ee3a9`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.072 (0.067..0.072) | 0.443 (0.403..0.459) | 6.18x | 2.10 | 55.33 | 0.237 (0.228..0.244) | 0.54x | 42.18 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.082 (0.078..0.085) | 0.524 (0.512..0.552) | 6.38x | 2.21 | 81.04 | 0.259 (0.247..0.259) | 0.49x | 42.06 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.562 (0.554..0.620) | 2.132 (1.982..2.190) | 3.80x | 1.94 | 72.75 | 0.824 (0.781..0.850) | 0.39x | 42.27 |
| tiny | `arK-arK` | 7 | 0.567 (0.525..0.591) | 2.211 (2.096..2.315) | 3.90x | 4.44 | 103.5 | 0.925 (0.871..0.934) | 0.42x | 55.86 |
| tiny | `earnings-logearn_interaction` | 5 | 1.893 (1.834..1.918) | 6.238 (6.013..6.722) | 3.29x | 2.39 | 95.58 | 2.493 (2.383..2.547) | 0.40x | 44.96 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.004 (1.949..2.139) | 5.506 (5.308..5.773) | 2.75x | 3.43 | 102.8 | 4.459 (4.293..4.517) | 0.81x | 46.44 |
| medium | `nes1972-nes` | 10 | 7.458 (7.208..7.865) | 15.84 (14.96..16.01) | 2.12x | 6.73 | 113.3 | 10.22 (9.556..10.62) | 0.65x | 61.39 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.15 (12.43..13.84) | 13.16 (12.88..13.93) | 1.00x | 2.09 | 29.29 | 28.60 (26.90..29.50) | 2.17x | 37.64 |
| medium | `butterfly-multi_occupancy` | 106 | 7.007 (6.764..7.263) | 20.34 (18.25..20.56) | 2.90x | 18.95 | 172.7 | 13.18 (12.86..13.95) | 0.65x | 119.60 |
| medium | `radon_all-radon_pooled` | 3 | 10.34 (9.807..10.87) | 41.56 (39.80..43.46) | 4.02x | 8.88 | 121.7 | 15.09 (14.90..16.06) | 0.36x | 59.92 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 55.86 (53.05..59.20) | 58.08 (54.78..61.20) | 1.04x | 10.57 | 160.2 | 118.4 (115.8..120.7) | 2.04x | 75.11 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 115.3 (111.2..120.8) | 348.0 (314.2..349.0) | 3.02x | 53.97 | 2671.7 | 303.2 (294.2..309.9) | 0.87x | 228.71 |
| large | `election88-election88_full` | 90 | 180.0 (162.7..182.0) | 237.7 (236.6..245.6) | 1.32x | 28.68 | 500.8 | 241.4 (224.4..246.1) | 1.02x | 112.57 |
| **geomean** |  |  | **3.958** | **10.93** | **2.76x** | - | - | **7.556** | **0.69x** | - |

### Key Takeaways

These numbers come from a separate run from the `f56b37071` (`0.37.0`) numbers in Git history; the two builds were not timed in pairs. Treat changes of a few percent as noise. Both native JIT and browser WASM now run on stanli's pure-C++17 `veclift` JIT (replacing Cranelift on native and the legacy `wasm_jit` emitter in the browser).

- **Browser WASM gradients are 1.24x faster than in `0.37.0`** (suite geomean `9.349 → 7.556 µs/grad`, and **1.59x** faster than `0.36.0`'s `12.03 µs/grad`). Browser WASM is now within **1.91x** of the faster native `veclift` JIT and **31% faster than the native C++ bytecode interpreter** (`WASM/Interp = 0.69x`). Largest WASM gains vs `0.37.0`: `butterfly-multi_occupancy` **1.81x** (`23.92 → 13.18 µs`), `eight_schools_noncentered` **1.43x** (`0.339 → 0.237 µs`), `ecdc0401-covid19imperial_v2` **1.37x** (`415.5 → 303.2 µs`), `nes1972-nes` **1.35x** (`13.82 → 10.22 µs`), `eight_schools_centered` **1.32x** (`0.343 → 0.259 µs`), and `earnings-logearn_interaction` **1.27x** (`3.178 → 2.493 µs`).
- **Native `veclift` JIT is 1.16x faster than `0.37.0`'s Cranelift JIT** (suite geomean `4.599 → 3.958 µs/grad`). Largest gains: `butterfly-multi_occupancy` **1.80x** (`12.60 → 7.007 µs`), `kidiq-kidscore_momhs` **1.32x** (`0.741 → 0.562 µs`), `nes1972-nes` **1.27x** (`9.468 → 7.458 µs`), `radon_mn-radon_variable_intercept_noncentered` **1.18x** (`2.368 → 2.004 µs`), `radon_all-radon_pooled` **1.17x** (`12.12 → 10.34 µs`), `earnings-logearn_interaction` **1.14x** (`2.153 → 1.893 µs`), and `science_irt-grsm_latent_reg_irt` **1.11x** (`62.07 → 55.86 µs`).
- **Native bytecode interpreter (`STANLI_DISABLE_JIT=1`)** is flat overall (`10.89 → 10.93 µs/grad` geomean; `Interp/JIT` widens `2.37x → 2.76x` because the native JIT got faster).
- First-gradient latency (`1st-grad µs`) includes lazy `VmFunc` bytecode compilation on the first call (`29–501 µs` on 12 of 13 models; `2.67 ms` on `ecdc0401-covid19imperial_v2`).
- The webR side module (`build-wasm-side`), which shares the `veclift` WASM SIMD128 JIT, is not part of this suite.
