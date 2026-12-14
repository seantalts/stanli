# stanli (JavaScript / WebAssembly)

Full [Stan](https://mc-stan.org) in WebAssembly — no server and no C++
toolchain. `stanc3` (compiled to JavaScript) turns your Stan model into
portable MIR, and the WebAssembly build of the StanLIR runtime runs Stan's
samplers using a **WASM SIMD128 JIT** (with a scalar `f64` codegen mode and
`VmFunc` bytecode interpreter fallback). Shipped `stanli.wasm` is compiled with
`-msimd128`, so loading it requires a WebAssembly SIMD128-capable engine. Live demo:
<https://seantalts.github.io/stanli/>.

## Install

```console
npm install @seantalts/stanli
```

The npm package entry point (`js/index.mjs`) targets browsers that support
module Web Workers (`sample()` spawns a browser `Worker` and does not run
directly in stock Node.js). Node.js workflows can invoke the compiled
`stanli.js` / `stanli.wasm` Emscripten module directly (as the WASM test
harness does), and [webR](../r/README.md) builds the WebAssembly runtime with
JIT disabled, executing on the StanLIR bytecode interpreter.

## Quick start

```js
import { sample } from "@seantalts/stanli";

const fit = await sample({
  code: `
    data { int N; array[N] real y; }
    parameters { real mu; real<lower=0> sigma; }
    model { y ~ normal(mu, sigma); }`,
  data: { N: 3, y: [1.1, 0.4, 2.2] },
  seed: 1,
  onProgress: (s) => console.log(s),
});

fit.columns["mu"];     // Float64Array, one entry per draw
fit.names;             // every CSV column CmdStan would write
fit.generatedStart;    // index where generated-quantity columns begin
fit.ms;                // {stanc, lower, sample, total} in milliseconds
```

Columns cover the full CmdStan CSV: parameters, transformed parameters, and
generated quantities, with RNG draws seeded from `seed`. With no generated
quantities, `generatedStart === fit.names.length`.

## Parallel chains and diagnostics

Each `sample()` call runs one chain off the main thread in a worker pool (one
worker per core, up to 8). Compile once and pass `mir` to run chains in
parallel without re-parsing:

```js
import { compile, diagnose, sample } from "@seantalts/stanli";

const { mir } = await compile({ code });
const fits = await Promise.all(
  [1, 2, 3, 4].map((seed) => sample({ mir, data, seed }))
);
console.log(await diagnose(fits));
```

`diagnose()` returns the same native diagnostic report as Python and R
(divergences, treedepth saturation, E-BFMI, rank-normalized R-hat, and bulk /
tail ESS) for one NUTS fit or an array of matching chains.

`fit.samplerStats` holds seven doubles per post-warmup draw (`lp__`,
`accept_stat__`, `stepsize__`, `treedepth__`, `n_leapfrog__`, `divergent__`,
`energy__`), and `fit.maxDepth` is the treedepth limit (10).

## Other samplers

- **WALNUTS (`sampler: "walnuts"`):** NUTS with within-trajectory step-size
  adaptation ([arXiv:2506.18746](https://arxiv.org/abs/2506.18746)). Set
  `maxError` for the maximum log-density drift per macro step (default `0.5`).
- **Pathfinder (`sampler: "pathfinder"`):** Single-path normal approximation
  along an L-BFGS trajectory (`samples` sets the draw count; `warmup` and
  `delta` are ignored). Returns `fit.pathfinder` with `{ path, khat,
  selectedIter, selectedElbo, elapsedMs }`.
- **Pathfinder-initialized NUTS:** Pass `pathfinderInit: {}` (or `{
  numIterations, numElboDraws, historySize, initRadius }`) with NUTS to draw
  the starting point from single-path Pathfinder under the same `seed`.

WALNUTS and Pathfinder return `null` for `samplerStats` and are not accepted
by `diagnose()`.

## API reference

| Function | Description |
| --- | --- |
| `sample({ code \| mir, data, seed, warmup, samples, delta, sampler, maxError, pathfinderInit, onProgress, onLive })` | Compile (unless `mir` is given) and draw. Defaults: `seed: 1`, `warmup: 1000`, `samples: 1000`, `delta: 0.8`, `sampler: "nuts"`. |
| `compile({ code })` | Compile Stan source to portable MIR once for reuse across `sample()` calls. Returns `{ mir, warnings, ms }`. |
| `diagnose(fit \| fits)` | Native text diagnostic report for NUTS fits. |
| `diagnoseReport(fit \| fits)` | `{ text, failed, unavailable }`: the report and check counts. |
| `preload({ chains, onProgress })` | Warm the compiler and WASM runtime workers in the background (default `chains: 2`). |

`data` can be an object or JSON string (`NaN`, `Infinity`, and `-Infinity`
are encoded as Stan expects). `onLive` streams draws during NUTS or L-BFGS
iterates during Pathfinder for live plotting.

## Bundle size and preloading

The JS compiler (~3 MB raw / ~425 KB gzipped) loads only when Stan source is
passed. Call `preload()` while the page is idle to fetch and parse it ahead of
time, or precompile fixed models to `mir` (via `compile()` or Python's
`stanli.stan_to_mir()`) so clients download only the ~1.5 MB gzipped WASM
runtime.

## Limits

- No L-BFGS optimization, ADVI, or Laplace draws yet; the
  [Python](https://github.com/seantalts/stanli/blob/main/python/README.md#other-algorithms)
  and [R](https://github.com/seantalts/stanli/blob/main/r/README.md#other-algorithms)
  packages include all of them.
- NUTS uses the adapted diagonal metric (no custom metric or step-size
  options).
- No within-chain threading; run chains as separate `sample()` calls.
- `wasm32` caps linear memory at 4 GB (sufficient for typical models).

## More

- How stanli works: [docs/how-it-works.md](https://github.com/seantalts/stanli/blob/main/docs/how-it-works.md)
- WASM & interpreter benchmarks: [docs/interpreter-wasm-benchmarks.md](https://github.com/seantalts/stanli/blob/main/docs/interpreter-wasm-benchmarks.md)
- Testing: [TESTING.md](https://github.com/seantalts/stanli/blob/main/TESTING.md)
