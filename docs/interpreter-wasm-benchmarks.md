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

## Recorded Baseline (`790f84676`)

- **Commit:** `790f84676` (`origin/main`)
- **Host:** Apple Silicon `arm64`, Darwin 25.6.0
- **Protocol:** 5 rounds per model, native warmup 150 ms / measure 200 ms (`bench_grad --timed --points 1`), interpreter prep via `bench_grad --prep` (`STANLI_DISABLE_JIT=1`), WASM target window 200 ms (`node tools/bench_wasm.cjs --target-ms 200 --json`, Emscripten 6.0.6)

### WASM Binary Size (`790f84676`)

| Artifact | Raw size | Gzip size (level 9) |
| --- | ---: | ---: |
| `stanli.wasm` | 18,386,126 B (17.53 MiB) | 4,324,414 B (4.12 MiB) |
| `stanli.js` | 79,946 B (0.08 MiB) | 21,052 B (0.02 MiB) |

### Per-Model Latencies (`790f84676`)

| Tier | Model | Params | JIT µs/grad (min..max) | Interp µs/grad (min..max) | Interp/JIT | Prep ms | 1st-grad µs | WASM µs/grad (min..max) | WASM/Interp | WASM prep ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | `eight_schools-eight_schools_noncentered` | 10 | 0.129 (0.128..0.139) | 0.435 (0.428..0.448) | 3.37x | 1.09 | 17.25 | 0.855 (0.853..0.867) | 1.97x | 43.45 |
| tiny | `eight_schools-eight_schools_centered` | 10 | 0.131 (0.129..0.133) | 0.415 (0.412..0.426) | 3.17x | 1.03 | 17.92 | 0.840 (0.823..0.864) | 2.02x | 41.76 |
| tiny | `kidiq-kidscore_momhs` | 3 | 0.881 (0.871..0.888) | 1.141 (1.126..1.152) | 1.30x | 1.07 | 21.08 | 2.100 (2.052..2.112) | 1.84x | 42.16 |
| tiny | `arK-arK` | 7 | 1.157 (1.134..1.177) | 1.903 (1.860..1.921) | 1.64x | 1.86 | 25.42 | 3.268 (3.243..3.322) | 1.72x | 51.17 |
| tiny | `earnings-logearn_interaction` | 5 | 4.266 (4.205..4.323) | 4.814 (4.721..4.841) | 1.13x | 1.02 | 28.12 | 7.438 (7.329..7.606) | 1.55x | 43.02 |
| tiny | `radon_mn-radon_variable_intercept_noncentered` | 89 | 2.865 (2.851..2.883) | 3.629 (3.558..3.649) | 1.27x | 1.83 | 34.92 | 7.197 (7.014..7.459) | 1.98x | 46.67 |
| medium | `nes1972-nes` | 10 | 10.26 (10.18..10.33) | 11.26 (11.02..11.32) | 1.10x | 3.63 | 36.58 | 17.65 (17.43..17.91) | 1.57x | 50.55 |
| medium | `wells_data-wells_daae_c_model` | 6 | 13.81 (13.63..14.15) | 13.90 (13.67..13.96) | 1.01x | 1.86 | 28.71 | 34.09 (34.00..34.69) | 2.45x | 45.04 |
| medium | `butterfly-multi_occupancy` | 106 | 15.47 (14.98..15.74) | 25.70 (25.66..25.95) | 1.66x | 15.24 | 92.00 | 66.21 (66.06..67.51) | 2.58x | 88.69 |
| medium | `radon_all-radon_pooled` | 3 | 23.96 (23.55..24.05) | 24.24 (23.91..24.51) | 1.01x | 5.62 | 43.88 | 40.90 (39.93..41.20) | 1.69x | 53.72 |
| large | `science_irt-grsm_latent_reg_irt` | 408 | 65.00 (63.77..65.06) | 67.27 (66.46..67.97) | 1.03x | 7.04 | 119.7 | 131.6 (129.2..134.5) | 1.96x | 71.80 |
| large | `ecdc0401-covid19imperial_v2` | 51 | 150.6 (150.4..151.1) | 544.7 (538.7..552.4) | 3.62x | 46.19 | 623.4 | 740.0 (736.5..741.9) | 1.36x | 213.65 |
| large | `election88-election88_full` | 90 | 201.4 (199.5..203.6) | 204.2 (202.8..204.8) | 1.01x | 13.36 | 270.8 | 342.1 (338.4..344.1) | 1.68x | 68.29 |
| **geomean** | | | **6.242** | **9.481** | **1.52x** | - | - | **17.49** | **1.84x** | - |

### Key Takeaways

- Across the 13-model suite, the native interpreter is **1.52x** slower than native JIT (geomean), and browser WASM is **1.84x** slower than the native interpreter (**2.80x** slower than native JIT).
- Models with heavy loop/dispatch overhead (`ecdc0401-covid19imperial_v2` at **3.62x**, `eight_schools` at **3.17x–3.37x**, `butterfly-multi_occupancy` at **1.66x**, `arK` at **1.64x**) show the largest gap between interpreter and JIT and are the primary targets for flat pre-decoded bytecode VM improvements.
- Large vectorized models (`radon_all-radon_pooled`, `wells_data-wells_daae_c_model`, `election88-election88_full`) are within **1.01x** of native JIT on the native interpreter, while WASM still pays **1.68x–2.45x** due to scalar/libm execution in WASM.
