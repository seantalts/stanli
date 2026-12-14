# StanLIR Interpreter & Browser WASM Benchmarks

This document tracks repeatable performance benchmarks for:

1. **Native StanLIR bytecode interpreter** (`STANLI_DISABLE_JIT=1`), which also determines first-gradient latency before background Cranelift JIT compilation finishes.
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

## Recorded Baseline (`5f0d61248`)

- **Commit:** `5f0d61248` (`origin/main`; runtime identical to `286cfbeff`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Node v26.15.0, Emscripten 6.0.6)
- **Builds:** `build-rel` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_EMBED_STANC=ON`; `build-wasm` configured as in the `wheels.yml` browser job. That native build embeds stanc3, so it has no `stanli-compile`. `--compiler` named a wrapper that runs the build's `stanli-vectorize-probe --vectorize-loops on`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`5f0d61248`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 15,940,669 B (15.20 MiB) | 4,004,301 B (3.82 MiB) |
| `stanli.js` | 85,708 B (0.08 MiB) | 22,233 B (0.02 MiB) |

`stanli.wasm` is 2,445,457 B (13.3%) smaller than at `790f84676` (18,386,126 B) and 4,489,797 B (22.0%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B). Compared to `7ae88bc23` (15,684,330 B), it grew by +256,339 B (+1.6%) from adding the WebAssembly SIMD128 JIT emitter, partially offset by retiring the legacy recursive `Exec` tree-walker (−40,550 B).

### Per-Model Latencies (`5f0d61248`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.083 (0.075..0.086) | 0.443 (0.415..0.462) | 5.37x | 1.76 | 64.00 | 0.480 (0.471..0.508) | 1.08x | 46.14 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.094 (0.094..0.104) | 0.541 (0.513..0.583) | 5.76x | 1.81 | 81.25 | 0.497 (0.491..0.528) | 0.92x | 44.82 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.746 (0.703..0.785) | 2.105 (1.936..2.189) | 2.82x | 1.62 | 70.62 | 1.178 (1.117..1.212) | 0.56x | 48.36 |
| tiny | `arK-arK` | 7 | 0.656 (0.603..0.676) | 2.136 (2.088..2.212) | 3.26x | 4.10 | 96.79 | 1.874 (1.759..1.957) | 0.88x | 55.93 |
| tiny | `earnings-logearn_interaction` | 5 | 2.183 (2.126..2.336) | 6.119 (5.981..6.536) | 2.80x | 1.82 | 68.46 | 5.400 (5.158..5.515) | 0.88x | 46.41 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.398 (2.272..2.440) | 5.174 (4.954..5.586) | 2.16x | 2.76 | 92.38 | 5.641 (5.421..5.713) | 1.09x | 50.55 |
| medium | `nes1972-nes` | 10 | 9.521 (9.255..10.23) | 15.08 (14.47..15.93) | 1.58x | 6.96 | 101.4 | 15.09 (14.24..16.74) | 1.00x | 52.82 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.64 (12.40..13.86) | 13.28 (12.50..13.91) | 0.97x | 1.85 | 26.29 | 27.25 (27.16..29.70) | 2.05x | 45.20 |
| medium | `butterfly-multi_occupancy` | 106 | 13.23 (12.69..14.04) | 16.80 (16.63..18.57) | 1.27x | 13.46 | 349.1 | 45.93 (45.10..46.09) | 2.73x | 88.12 |
| medium | `radon_all-radon_pooled` | 3 | 12.21 (11.66..12.79) | 37.98 (37.76..41.73) | 3.11x | 7.52 | 95.33 | 26.56 (25.99..27.95) | 0.70x | 60.73 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 60.45 (57.74..64.47) | 61.48 (59.52..66.76) | 1.02x | 9.73 | 163.0 | 123.8 (121.8..124.6) | 2.01x | 80.56 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 142.4 (135.1..150.5) | 333.9 (317.8..347.8) | 2.35x | 50.03 | 4845.4 | 430.1 (422.3..451.7) | 1.29x | 208.21 |
| large | `election88-election88_full` | 90 | 173.7 (168.7..183.4) | 235.2 (228.4..254.3) | 1.35x | 27.92 | 453.3 | 257.5 (244.8..275.3) | 1.09x | 70.96 |
| **geomean** |  |  | **4.748** | **10.59** | **2.23x** | - | - | **12.03** | **1.14x** | - |

### Key Takeaways

- **Native bytecode interpreter (`STANLI_DISABLE_JIT=1`) is 2.76x faster than at `7ae88bc23`** (suite geomean `29.18 → 10.59 µs/grad`), bringing `Interp/JIT` down from **6.07x to 2.23x**. The largest interpreter speedups come from consolidating onto the pre-decoded `VmFunc` bytecode VM + `BlockLoopPlan` loop execution: `radon_all-radon_pooled` **9.74x** (`370.0 → 37.98 µs`), `kidiq-kidscore_momhs` **8.67x** (`18.24 → 2.105 µs`), `earnings-logearn_interaction` **8.34x** (`51.04 → 6.119 µs`), `radon_mn` **6.69x** (`34.63 → 5.174 µs`), `nes1972-nes` **5.56x** (`83.77 → 15.08 µs`), `arK` **4.59x** (`9.805 → 2.136 µs`), and `election88_full` **2.61x** (`613.5 → 235.2 µs`).
- **Browser WASM (with SIMD128 JIT enabled by default) improved from `12.54 → 12.03 µs/grad` geomean** (`butterfly-multi_occupancy` **1.34x**, `61.66 → 45.93 µs`; `covid19imperial_v2` **1.22x**, `526.3 → 430.1 µs`), within **2.53x** of native Cranelift JIT across the 13-model suite.
- **Native Cranelift JIT** edged down from `4.811 → 4.748 µs/grad` geomean (`arK` `0.694 → 0.656 µs`, `nes` `10.12 → 9.521 µs`, `election88_full` `181.7 → 173.7 µs`).
- First-gradient latency (`1st-grad µs`) includes lazy `VmFunc` bytecode compilation on the first call (`26–453 µs` on 12 of 13 models; `4.85 ms` on `ecdc0401-covid19imperial_v2`), after which steady-state interpreter and JIT gradients allocate nothing.
