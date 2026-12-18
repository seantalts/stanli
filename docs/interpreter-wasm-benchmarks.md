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

## Recorded Baseline (`f56b37071`)

- **Commit:** `f56b37071` (`v0.37.0`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Node v26.15.0, Emscripten 6.0.6)
- **Builds:** `build-rel` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_EMBED_STANC=ON`; `build-wasm` configured as in the `wheels.yml` browser job. `--compiler` named the `stanli-compile` in `deps/stanc3/embed/<key>/`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`f56b37071`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 13,576,444 B (12.95 MiB) | 3,452,098 B (3.29 MiB) |
| `stanli.js` | 84,263 B (0.08 MiB) | 22,092 B (0.02 MiB) |

`stanli.wasm` is 2,364,225 B (14.8%) smaller than at `5f0d61248` (`0.36.0`, 15,940,669 B), and its gzipped size fell by 552,203 B (13.8%). Most of the reduction comes from retiring the ahead-of-time C++ density kernels that the stdlib MIR now covers. It is 6,854,022 B (33.5%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B).

### Per-Model Latencies (`f56b37071`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.078 (0.073..0.082) | 0.467 (0.444..0.480) | 6.00x | 1.78 | 58.54 | 0.339 (0.327..0.349) | 0.73x | 41.14 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.095 (0.092..0.104) | 0.546 (0.511..0.599) | 5.72x | 1.82 | 80.79 | 0.343 (0.342..0.361) | 0.63x | 38.48 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.741 (0.686..0.754) | 2.127 (2.028..2.196) | 2.87x | 1.69 | 81.21 | 1.002 (0.946..1.027) | 0.47x | 41.42 |
| tiny | `arK-arK` | 7 | 0.614 (0.601..0.669) | 2.190 (2.147..2.359) | 3.57x | 4.08 | 113.6 | 1.087 (1.069..1.152) | 0.50x | 55.11 |
| tiny | `earnings-logearn_interaction` | 5 | 2.153 (2.026..2.272) | 6.138 (5.951..6.780) | 2.85x | 1.83 | 88.29 | 3.178 (2.962..3.221) | 0.52x | 43.85 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.368 (2.216..2.455) | 5.383 (5.045..5.667) | 2.27x | 3.01 | 101.0 | 5.216 (5.089..5.662) | 0.97x | 45.45 |
| medium | `nes1972-nes` | 10 | 9.468 (9.246..10.18) | 15.16 (14.71..16.16) | 1.60x | 6.98 | 125.4 | 13.82 (12.96..14.75) | 0.91x | 60.78 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.27 (12.45..13.87) | 13.27 (12.55..13.95) | 1.00x | 2.08 | 27.88 | 27.29 (26.83..29.39) | 2.06x | 37.73 |
| medium | `butterfly-multi_occupancy` | 106 | 12.60 (12.06..13.14) | 20.29 (19.38..21.84) | 1.61x | 14.37 | 168.7 | 23.92 (23.34..24.93) | 1.18x | 100.96 |
| medium | `radon_all-radon_pooled` | 3 | 12.12 (11.63..12.29) | 40.76 (38.56..43.38) | 3.36x | 7.60 | 111.8 | 17.94 (16.79..19.25) | 0.44x | 59.09 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 62.07 (59.63..65.65) | 62.69 (60.39..66.57) | 1.01x | 9.42 | 167.4 | 113.2 (110.8..117.3) | 1.81x | 74.28 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 118.1 (114.9..123.1) | 318.4 (311.0..332.6) | 2.70x | 52.37 | 2702.8 | 415.5 (409.6..424.7) | 1.30x | 233.06 |
| large | `election88-election88_full` | 90 | 170.1 (169.5..184.4) | 233.2 (230.3..255.3) | 1.37x | 28.13 | 500.8 | 261.1 (251.1..268.8) | 1.12x | 106.58 |
| **geomean** |  |  | **4.599** | **10.89** | **2.37x** | - | - | **9.349** | **0.86x** | - |

### Key Takeaways

These numbers come from a separate run from the `5f0d61248` numbers in Git history; the two builds were not timed in pairs. Treat changes of a few percent as noise. Both runs predate stanli's C++ JIT: their native JIT columns measure the Cranelift JIT that stanli used then.

- **Browser WASM gradients are 1.29x faster than in `0.36.0`** (suite geomean `12.03 → 9.349 µs/grad`), and WASM is now within **2.03x** of the native Cranelift JIT across the 13-model suite (was 2.53x). The largest gains: `butterfly-multi_occupancy` **1.92x** (`45.93 → 23.92 µs`), `arK` **1.72x** (`1.874 → 1.087 µs`), `earnings-logearn_interaction` **1.70x** (`5.400 → 3.178 µs`), `radon_all-radon_pooled` **1.48x** (`26.56 → 17.94 µs`) and both `eight_schools` models (**1.42x** and **1.45x**). `wells_data-wells_daae_c_model` and `election88_full` are unchanged.
- **Native Cranelift JIT** is about flat (`4.748 → 4.599 µs/grad` geomean); `ecdc0401-covid19imperial_v2` is 1.21x faster (`142.4 → 118.1 µs`).
- **Native bytecode interpreter (`STANLI_DISABLE_JIT=1`)** is about 3% slower (`10.59 → 10.89 µs/grad`, `Interp/JIT` `2.23x → 2.37x`). `butterfly-multi_occupancy` is 1.21x slower (`16.80 → 20.29 µs`, with ranges that do not overlap) and `radon_all-radon_pooled` is 1.07x slower (`37.98 → 40.76 µs`).
- First-gradient latency (`1st-grad µs`) includes lazy `VmFunc` bytecode compilation on the first call (`28–501 µs` on 12 of 13 models; `2.70 ms` on `ecdc0401-covid19imperial_v2`, down from `4.85 ms`).
- The webR side module (`build-wasm-side`), which gained the WASM SIMD128 JIT in `0.37.0`, is not part of this suite.
