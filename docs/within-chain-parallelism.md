# Within-chain parallelism

When you have more CPU cores than chains — or a single long chain — within-chain
parallelism splits heavy log-density evaluations across multiple threads inside
each chain. Every native build of stanli (`-DSTANLI_THREADS=ON`) produces
**bit-identical draws across `auto` and all `threads_per_chain > 1`**
(`2, 4, 8, ...`). Explicitly pinned `threads_per_chain = 1` skips automatic
`OP_PAR_FOR` outlining so loops run inline without child-program compilation
or chunk copy/merge overhead, agreeing to floating-point tolerance on log
density and gradients (sampling the same posterior, though chaotic NUTS
trajectories can diverge). (Explicit `reduce_sum` stays bit-identical across
all thread counts including `1`.)

Most heavy loops parallelize **automatically** with no changes to your `.stan`
file. The browser build always runs each chain on one thread.

## Using it

```python
model = stanli.Model(stan_file="model.stan", data="data.json",
                     threads_per_chain=4)
fit = model.sample(chains=4, parallel_chains=2)
print(model.reduce_sum_count, model.reduce_sum_fallbacks)
```

```r
model <- stanli_model("model.stan", data = data, threads_per_chain = 4)
fit <- sample_model(model, chains = 4, parallel_chains = 2)
fit$model$reduce_sum_count
fit$model$reduce_sum_fallbacks
# cstan_model(code)$sample() also takes threads_per_chain.
```

```sh
stanli model.stan data.json --chains 4 --num-threads 2 --threads-per-chain 4
```

Each example runs up to 2 chains concurrently with 4 threads per chain (up to
8 active threads total). `threads_per_chain` includes the chain's own sampling
thread and accepts a positive integer or auto mode:

- **Python:** default is `1`. Pass `threads_per_chain="auto"` (or `0`) to let
  stanli use spare performance cores for long outlined loops. `continue_from`
  keeps `"auto"` without rebuilding the model.
- **R:** default is `1` (auto is not supported).
- **`stanli` CLI:** default is `0` (auto). Pass `--threads-per-chain 1` to keep
  each chain on one thread, for example when sharing a machine across processes.

In Python and R, set `threads_per_chain` when constructing `stanli.Model()` or
`stanli_model()`; sampling, optimization, approximate methods, and direct
gradients all reuse that setting. Passing a different value to `sample()` or
`sample_model()` is deprecated (it warns and rebuilds the model).

`reduce_sum_count` reports how many explicit `reduce_sum` calls run in
parallel (`0` means every call stayed serial); `reduce_sum_fallbacks` lists why
any call stayed serial. Automatic `OP_PAR_FOR` loop parallelism works even when
`reduce_sum_count == 0`.

## Which models benefit

Native builds parallelize work within a chain in three ways — all through the
same `threads_per_chain` setting:

### 1. Independent `for` loops (automatic, no rewrite)

If your model spends most of its gradient time inside an independent `for` loop
that accumulates into `target` (like a mixture, topic model, or custom
per-observation density), stanli outlines it automatically into `OP_PAR_FOR` —
no `reduce_sum` rewrite required:

```stan
model {
  for (n in 1:N) {
    array[K] real ps;
    for (k in 1:K) {
      ps[k] = log(theta[k]) + normal_lpdf(y[n] | mu[k], sigma[k]);
    }
    target += log_sum_exp(ps);
  }
}
```

The same applies to `y[n] ~ ...` statements, custom per-observation
`_lpdf` / `_lpmf` calls, and helper functions that loop over observations and
return `log_lik` (so `generated quantities` can reuse the same function):

```stan
// 1. Vector overwrite (called as `target += sum(f(...));`)
vector[N] log_lik;
for (n in 1:N) log_lik[n] = lp_n;
return log_lik;

// 2. Vector accumulation (called as `target += sum(f(...));`)
vector[N] log_lik = zeros_vector(N);
for (n in 1:N) log_lik[n] += lp_n;
return log_lik;

// 3. Scalar accumulation (called as `target += f(...);`, including _lpdf/_lpmf)
real log_lik = 0;
for (n in 1:N) log_lik += lp_n;
return log_lik;
```

All four forms (`target +=`, `log_lik[n] =`, `log_lik[n] +=`, and
`real log_lik = 0; log_lik +=`) outline automatically into `OP_PAR_FOR` when
the accumulator starts at `+0.0` (or, for `log_lik[n] =`, covers every element
on every path) and feeds a single unconditional `target += ...` sink with no
other `target +=` statements inside the loop body. Loops qualify when they have
no other loop-carried state, no `print` / RNG / stateful side effects, no
nested parallel reductions, and static estimated work above 200 µs. Inner loops,
local variables, `log_sum_exp`, matrix functions, and density calls are
supported; `while` loops and solver calls (ODEs, DAEs, algebraic solvers,
`integrate_1d`) stay serial. Under `threads_per_chain > 1` (or `auto`), chunk
partials are combined with pairwise summation in a fixed thread-count-independent
order (bit-identical across `auto` and all `threads_per_chain > 1`, agreeing to
floating-point tolerance with pinned `threads_per_chain = 1` on normal finite
likelihoods).

### 2. Resetting-recurrence / per-subject loops (automatic, no rewrite)

Longitudinal, panel, and state-space models (such as `ctsem`) often loop over
all observations in one `for` loop, carrying state from row `i - 1` to row `i`
and resetting it whenever a data-only column starts a new subject or group:

```stan
model {
  vector[D] state;
  for (i in 1:N) {
    if (i == 1 || subject[i] != subject[i - 1]) {
      state = init_state;          // data-determined reset boundary
    } else {
      state = step_state(state, dt[i], theta);
    }
    target += obs_lpdf(y[i] | state, sigma);
  }
}
```

Because the reset boundaries are known once data is bound, stanli decomposes
the loop into independent segments at those boundaries and outlines them into
data-segmented `OP_PAR_FOR` automatically — with zero edits to your `.stan`
file.

### 3. When to still use explicit `reduce_sum` / `reduce_sum_static`

Automatic outlining covers most heavy loops directly. Reach for explicit
`reduce_sum` or `reduce_sum_static` when you want:

- a custom multi-stage partial sum or reduction that isn't a plain top-level
  `target += ...` loop,
- explicit `grainsize` control (`reduce_sum_static` uses chunks of exactly your
  specified grainsize), or
- source compatibility with CmdStan's `reduce_sum` threading model.

```stan
functions {
  real partial_sum_lpdf(array[] real y_slice, int start, int end,
                        real mu, real sigma) {
    return normal_lupdf(y_slice | mu, sigma);
  }
}
model {
  target += reduce_sum(partial_sum_lupdf, y, 256, mu, sigma);
}
```

A `reduce_sum` call runs in parallel when it has fixed shapes, a known positive
grainsize, a pure callback, and statically bounded chunk inputs (including
`brms` `threading()` callbacks). Calls with runtime control flow, dynamic
indexing, opaque/stateful kernels, side effects, nested parallel reductions, or
calls in `generated quantities` stay serial.

## Measured scaling

Within-chain gradient scaling on Mac ARM64 (Apple M3 Ultra, 24 performance
cores, minimum of 21 interleaved rounds, **`bit_diff = 0`** across
`threads_per_chain = 2, 4, 8` and `auto`; pinned `tpc=1` now skips outlining):

| Model | Mechanism | 1T time | 8T time | 1T → 8T speedup | Time reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| `cm_invgaussian` | Automatic `OP_PAR_FOR` (32 chunks) | 4,624 µs | 672 µs | **6.9×** (`6.88×`) | −85.5% |
| `ctsem_ctsm_post4_100` | Data-segmented `OP_PAR_FOR` (32 chunks) | 11,204 µs | 1,947 µs | **5.8×** (`5.75×`) | −82.6% |
| `ctsem_ctsm_400` | Data-segmented `OP_PAR_FOR` (32 chunks; currently serial under `kSegMaxCarried = 64`, `n_out = 76`) | 1,315 µs | 233 µs | **5.6×** (`5.64×`) | −82.3% |
| `normal_mixture_k` | Automatic `OP_PAR_FOR` (22 chunks) | 157.6 µs | 28.5 µs | **5.5×** (`5.53×`) | −81.9% |
| `cm_ddm` | Automatic `OP_PAR_FOR` (32 chunks) | 8,472.2 µs | 1,666.4 µs | **5.1×** (`5.08×`) | −80.3% |
| `ctsem_ctsm` | Data-segmented `OP_PAR_FOR` (6 chunks) | 131.2 µs | 35.2 µs | **3.7×** (`3.73×`) | −73.2% |
| `ldaK5` | Automatic `OP_PAR_FOR` (15 chunks) | 1,443.3 µs | 474.0 µs | **3.0×** (`3.04×`) | −67.2% |

All seven models parallelize automatically with no `reduce_sum` rewrite in the
`.stan` file. The three `ctsem_ctsm*` rows are `ab_quiet` measurements; the
other four were measured at posterior benchmark point 0 (also scaling cleanly
at 2T/4T: `cm_invgaussian` `1.95×`/`3.71×`, `normal_mixture_k` `1.91×`/`3.16×`,
`cm_ddm` `1.84×`/`3.06×`, `ldaK5` `1.56×`/`2.22×`).

These multi-thread speedups stack on top of stanli's single-threaded baseline
against CmdStan (see [benchmarks.md](benchmarks.md)): before adding threads,
`ctsem_ctsm_400` is **18×**, `ctsem_ctsm` **16.7×**, `normal_mixture_k`
**9.09×**, `cm_ddm` **8.57×**, `ldaK5` **4.23×**, `ctsem_ctsm_post4_100`
**3.75×**, and `cm_invgaussian` **2.75×** faster than CmdStan. (Note: the
`normal_mixture_k` 1T/8T scaling row above predates the latest single-thread
speedup, which brought its gradient time below the 50 µs `auto` threshold.)

## How it works under the hood

- **Fixed chunk partitioning:** For both `OP_PAR_FOR` and `reduce_sum`, the
  chunk partition depends only on the model, data, and grainsize — never on
  `threads_per_chain`. Both target ~30 µs per chunk up to 32 chunks
  (`reduce_sum` also enforces a 4,096-element maximum per chunk to stay inside
  macOS's per-thread allocator caches, `reduce_sum_min_chunk_ns = 30 µs`, and
  `reduce_sum_max_chunks = 1,024`). `reduce_sum_static` uses the exact
  requested grainsize.
- **Bit-identical determinism & errors:** Partial sums combine in a fixed
  pairwise tree, and chunk gradients accumulate in fixed chunk order `0..C-1`.
  Each `OP_PAR_FOR` chunk invokes Accelerate on its own thread only, so
  `parallel_blas` preserves bitwise identity. If chunks throw, in-flight chunks
  finish and the error from the lowest failing chunk index is rethrown.
- **Spare cores on `auto`:** With `threads_per_chain` on auto, a chain builds
  with loop outlining enabled and only uses spare performance cores (up to 8
  per chain, respecting `STAN_NUM_THREADS`, CPU affinity masks, and Linux cgroup
  quotas) when a model has an outlined `OP_PAR_FOR` loop whose measured
  single-thread gradient time reaches at least 50 µs. Because auto changes only
  scheduling — never the chunk partition — draws remain bit-identical across
  `auto` and all `threads_per_chain > 1`. Pinning `threads_per_chain = 1` skips
  `OP_PAR_FOR` outlining so the loop runs inline with no child-program or chunk
  copy/merge overhead (agreeing to floating-point tolerance on log density and
  gradients; chaotic NUTS trajectories can diverge).
- **Memory & messages:** Compile-time data is shared across chunks and chain
  clones; parameter-dependent inputs copy only each chunk's slice range, and
  each worker keeps reusable scratch buffers plus the caller's thread-scoped
  message queue so concurrent `print` output never mixes.

For the full compilation and optimization pipeline behind `OP_PAR_FOR` and
data-segmented loop outlining, see [how-it-works.md](how-it-works.md) and
[optimizations.md](optimizations.md).
