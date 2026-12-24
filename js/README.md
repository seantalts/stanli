# stanli

Full [Stan](https://mc-stan.org) in the browser. stanc3, the official Stan
compiler, is built to JavaScript and compiles the model. A WebAssembly build
of the stanli runtime then samples it with Stan's NUTS sampler and
precompiled stan-math kernels. Everything runs in the browser tab, with no
server and no C++ toolchain. Live demo: <https://seantalts.github.io/stanli/>.

## Install

```console
npm install @seantalts/stanli
```

The package runs in browsers that support module Web Workers.

### Updating

```console
npm install @seantalts/stanli@latest
```

## Highlights

- **No compile wait:** sampling starts at once on a bytecode interpreter,
  while a WebAssembly SIMD128 JIT compiles the model. The chain then switches
  to the compiled code with bit-identical finite results.
- **The same model optimizations as native stanli:** sparse and 0/1 design
  matrices, repeated rows, sufficient statistics, and constant terms under `~`
  are handled automatically
  ([optimization passes](https://github.com/seantalts/stanli/blob/main/docs/optimizations.md)).
- **More than NUTS:** WALNUTS, Pathfinder, and NUTS initialized from
  Pathfinder ([other algorithms](https://github.com/seantalts/stanli/blob/main/js/README.md#other-algorithms)).
- **Small downloads:** the compiler loads only when you pass Stan source, so
  an app that ships precompiled MIR downloads only the WASM runtime
  ([platforms](https://github.com/seantalts/stanli/blob/main/js/README.md#platforms)).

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

Columns cover the full CmdStan CSV: parameters, transformed parameters and
generated quantities, with RNG draws seeded from `seed`. With no generated
quantities, `generatedStart === fit.names.length`.

## Sampling and diagnostics

Each `sample()` call runs one chain. stanli separates compilation from sampling:
one lazy singleton compiler worker loads only `stanli-compiler.js` (without the
WASM runtime), and a pool of sampling workers (one per core up to a maximum of
eight) loads only `stanli.js`/`stanli.wasm` (without the compiler).
`configure({maxWorkers})` changes the sampling pool limit. Concurrent identical
`compile()` (or `sample({code})`) calls share one compilation, and recent
results are cached in memory. To run several chains explicitly, compile once and
pass `mir` to each call. Give every chain the same `seed` and its own `chainId`
(1, 2, ...), as CmdStan, Python and R do:

```js
import { compile, diagnose, sample } from "@seantalts/stanli";
const { mir } = await compile({ code });
const fits = await Promise.all([1, 2, 3, 4].map((chainId) =>
  sample({ mir, data, seed: 1, chainId })));
console.log(await diagnose(fits));
```

Each chain then draws from its own random stream, while transformed data
that uses an RNG is drawn once from `seed`, so every chain sees the same
data. `chainId` defaults to 1 and must be an integer from 0 to 2147483647.

Each sampling worker keeps the model of its last run. A later `sample()` with
the same `mir` (or `code`, which resolves to the same cached `mir`) and data
goes to that worker when it is idle and skips building the model again; its
`ms.lower` is 0. A model whose transformed data draws from an RNG is reused only
for the same `seed`. `dispose()` frees the compile cache, the compiler worker,
and every sampling worker with its kept model.

`diagnose()` returns the same text report as the R and Python packages. The
report covers divergences, maximum-treedepth saturation, E-BFMI,
rank-normalized R-hat, and bulk and tail ESS. It takes one NUTS fit, or an
array of chains from the same model and settings.

`fit.samplerStats` holds seven doubles per post-warmup draw, in order:
`lp__`, `accept_stat__`, `stepsize__`, `treedepth__`, `n_leapfrog__`,
`divergent__`, `energy__`. `fit.maxDepth` is the treedepth limit that the run
used (10).

## Other algorithms

`sampler: "walnuts"` runs WALNUTS, NUTS with a step length that adapts within
each trajectory ([arXiv:2506.18746](https://arxiv.org/abs/2506.18746)).
`maxError` sets the largest log-density drift that it allows in each macro
step (default 0.5).

`sampler: "pathfinder"` fits a normal approximation along an L-BFGS path. It
ignores `warmup` and `delta` and treats `samples` as its number of draws. It
returns a `fit.pathfinder` block with the path, the selected iteration, its
ELBO, and the k-hat of the importance weights.

WALNUTS and Pathfinder return `null` for `samplerStats` and `maxDepth`, and
`diagnose()` does not accept them. Both take `seed` and `chainId` as NUTS
does. Pathfinder and a NUTS chain with the same `seed` and `chainId` start
from the same point.

NUTS can also start from single-path Pathfinder. The seed and chain id
control both stages, and `{}` uses the defaults:

```js
const fit = await sample({
  code, data, seed: 303,
  pathfinderInit: { numIterations: 500, numElboDraws: 25 },
});
```

`historySize` and Pathfinder's own `initRadius` are the other options. This
mode does no PSIS resampling.

## API reference

| Function | Does |
| --- | --- |
| `prepare({code \| mir, data, seed, modelOnly, signal})` | Compile (unless `mir` is given) and serialize `data` once, returning a `Model` handle with `{mir, dataJson, seed, disposed, sample(opts), dispose()}`. |
| `createRuntime({maxWorkers})` | Create an isolated runtime with its own compiler worker, sampling pool, and compile cache, returning `{compile, prepare, sample, diagnose, diagnoseReport, preload, configure, dispose}`. |
| `sample({code \| mir, data, seed, warmup, samples, delta, sampler, maxError, pathfinderInit, onProgress, onLive, signal})` | Compile (unless `mir` is given) and draw. Defaults: `seed` 1, `warmup` 1000, `samples` 1000, `delta` 0.8, `sampler` `"nuts"`. |
| `compile({code, signal})` | Compile Stan source to portable MIR once, for reuse across `sample()` calls. Returns `{mir, warnings}`. |
| `diagnose(fit \| fits)` | Text diagnostic report for NUTS fits. |
| `diagnoseReport(fit \| fits)` | `{ text, failed, unavailable }`: the report and its verdict as counts. |
| `preload({chains})` | Warm the compiler worker (without WASM) and `chains` sampling workers (without the compiler) in the background. |
| `configure({maxWorkers})` | Set how many workers the pool may hold (`null` for the default). Returns `{maxWorkers}`. |
| `dispose(reason)` | Terminate every worker and free its memory. Running and queued calls reject with `reason`; the next call starts fresh workers. |

`data` is an object or JSON text. stanli passes `NaN` and infinities through
as Stan expects. For live plots, `onLive` receives draws while NUTS runs, or
each path iterate while Pathfinder runs.

To stop a call early, pass an `AbortSignal` as `signal`. Aborting it rejects
the promise with an `AbortError`, terminates the worker (unless the call is
still queued), and starts a fresh worker on the next call. One controller can
stop every chain of a run:

```js
const stop = new AbortController();
const fits = Promise.all([1, 2, 3, 4].map((c) =>
    sample({ mir, data, seed: c, signal: stop.signal })));
// later, e.g. from a Stop button:
stop.abort();
```

## Platforms

The compiler loads only when a call passes Stan source. It is about 2.8 MiB raw
and 391 KiB gzipped. If you call `preload()` while the page is idle, the first
`sample()` does not wait to fetch and parse it.

An app with a fixed model can save the `mir` that `compile()` returns, or that
`stanli.stan_to_mir()` returns in Python, and pass it to `sample()`. Then the
compiler never loads, and the app downloads only the WASM runtime, which is
about 7.36 MiB raw and 2.54 MiB gzipped (see
[install size](https://github.com/seantalts/stanli/blob/main/docs/install-size.md)).

## Limits

- No optimization, ADVI or Laplace; the
  [R package](https://github.com/seantalts/stanli/blob/main/r/README.md#other-algorithms) has them.
- No metric or step-size options; NUTS uses the adapted diagonal metric.
- No within-chain threading; run chains as separate `sample()` calls.
- `wasm32` limits memory to 4 GB. One corpus model with 79,000 parameters
  needs more than that. Typical models fit.

## More

- How stanli works: [docs/how-it-works.md](https://github.com/seantalts/stanli/blob/main/docs/how-it-works.md).
- How we test it, including inside this WASM build: [TESTING.md](https://github.com/seantalts/stanli/blob/main/TESTING.md).
- How fast it is: [docs/benchmarks.md](https://github.com/seantalts/stanli/blob/main/docs/benchmarks.md).
