# StanLIR Interpreter & Browser WASM Benchmarks

This document tracks repeatable performance benchmarks for:

1. **Native StanLIR interpreter** (`STANLI_DISABLE_JIT=1`), which also determines first-gradient latency before background JIT compilation finishes.
2. **Browser WebAssembly runtime** (`build-wasm/stanli.js` + `build-wasm/stanli.wasm`, executed under Node via [`tools/bench_wasm.cjs`](../tools/bench_wasm.cjs)), where the interpreter is the sole execution engine.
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

## Recorded Baseline (`7ae88bc23`)

- **Commit:** `7ae88bc23` (`origin/main`)
- **Host:** Apple M3 Ultra (`arm64`), Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Emscripten 6.0.6)
- **Builds:** `build-rel` configured with `-DSTANLI_ENABLE_JIT=ON -DSTANLI_EMBED_STANC=ON`; `build-wasm` configured as in the `wheels.yml` browser job. That native build embeds stanc3, so it has no `stanli-compile`. `--compiler` named a wrapper that runs the build's `stanli-vectorize-probe --vectorize-loops on`, the compiler that `harnesses/corpus_bench.py` uses.

### WASM Binary Size (`7ae88bc23`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 15,684,330 B (14.96 MiB) | 3,878,255 B (3.70 MiB) |
| `stanli.js` | 79,946 B (0.08 MiB) | 21,052 B (0.02 MiB) |

`stanli.wasm` is 2,701,796 B (14.7%) smaller than at `790f84676` (18,386,126 B) and 4,746,136 B (23.2%) smaller than before StanLIR (`5a5af0e99`, 20,430,466 B).

### Per-Model Latencies (`7ae88bc23`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.078 (0.075..0.084) | 0.539 (0.495..0.563) | 6.89x | 1.70 | 26.12 | 0.498 (0.466..0.502) | 0.92x | 43.63 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.097 (0.095..0.105) | 0.595 (0.550..0.628) | 6.14x | 1.75 | 30.17 | 0.489 (0.473..0.492) | 0.82x | 44.34 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.766 (0.741..0.814) | 18.24 (17.55..19.54) | 23.82x | 1.83 | 57.58 | 1.124 (1.118..1.217) | 0.06x | 42.52 |
| tiny | `arK-arK` | 7 | 0.694 (0.647..0.717) | 9.805 (9.319..10.45) | 14.12x | 4.89 | 53.08 | 2.007 (1.766..2.333) | 0.20x | 51.99 |
| tiny | `earnings-logearn_interaction` | 5 | 2.242 (2.103..2.315) | 51.04 (47.99..52.67) | 22.77x | 1.90 | 81.38 | 5.981 (5.458..6.028) | 0.12x | 44.73 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.318 (2.240..2.481) | 34.63 (33.83..36.79) | 14.94x | 3.19 | 86.08 | 5.327 (5.190..5.428) | 0.15x | 47.80 |
| medium | `nes1972-nes` | 10 | 10.12 (9.710..10.75) | 83.77 (79.85..88.40) | 8.28x | 7.09 | 131.8 | 13.24 (12.93..13.67) | 0.16x | 51.34 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.50 (12.68..13.86) | 12.94 (12.46..13.84) | 0.96x | 1.90 | 29.12 | 29.62 (27.28..29.79) | 2.29x | 46.76 |
| medium | `butterfly-multi_occupancy` | 106 | 13.19 (12.63..13.97) | 17.94 (16.59..18.55) | 1.36x | 13.72 | 127.5 | 61.66 (59.82..73.48) | 3.44x | 88.24 |
| medium | `radon_all-radon_pooled` | 3 | 11.98 (11.45..12.80) | 370.0 (346.0..385.4) | 30.87x | 8.15 | 404.5 | 25.61 (24.22..26.91) | 0.07x | 57.61 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 60.89 (57.70..64.33) | 73.13 (70.97..76.79) | 1.20x | 7.25 | 126.7 | 129.6 (125.7..134.7) | 1.77x | 72.93 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 147.4 (135.6..151.4) | 339.4 (336.4..367.1) | 2.30x | 58.67 | 1142.3 | 526.3 (508.1..568.1) | 1.55x | 199.34 |
| large | `election88-election88_full` | 90 | 181.7 (170.7..186.4) | 613.5 (591.1..647.3) | 3.38x | 29.26 | 736.0 | 256.9 (251.2..264.9) | 0.42x | 72.03 |
| **geomean** |  |  | **4.811** | **29.18** | **6.07x** | - | - | **12.54** | **0.43x** | - |

### Key Takeaways

- Native JIT gradients are 1.30x faster than at `790f84676` (geomean over the suite), and WASM gradients are 1.39x faster.
- With `STANLI_DISABLE_JIT=1`, the native interpreter is 6.07x slower than native JIT (suite geomean 29.18 µs against 4.811 µs). It is slowest relative to JIT on `radon_all-radon_pooled` (30.9x), `kidiq-kidscore_momhs` (23.8x) and `earnings-logearn_interaction` (22.8x). WASM is also interpreted, yet it is faster than the native interpreter on 9 of 13 models.
- The previous version of this report (`790f84676`, in Git history) recorded the interpreter at 1.52x of JIT. Its interpreter and first-gradient figures are not comparable with these. A `5d29285d2` build (the parent of `790f84676`) takes 433 µs per gradient on `radon_all-radon_pooled` with `STANLI_DISABLE_JIT=1`, and that report listed 24.24 µs. `7ae88bc23` takes 346–383 µs. So these runs show no regression in the interpreter. They do show that the native JIT-less path runs much slower than the WASM interpreter on the same MIR.
- First-gradient latency, which falls before background JIT compilation finishes, is 26–1142 µs on this suite. The largest are `ecdc0401-covid19imperial_v2` (1142 µs), `election88-election88_full` (736 µs) and `radon_all-radon_pooled` (404.5 µs).
