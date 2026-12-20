# Within-chain parallelism

Native builds of stanli (`-DSTANLI_THREADS=ON`) can parallelize work within a
chain in three ways:

1. **Explicit `reduce_sum` and `reduce_sum_static`** calls in Stan models.
2. **Automatic `OP_PAR_FOR` outlining**, where StanLIR outlines eligible
   top-level `kParallelSafe` `for` reduction loops into parallel chunked
   execution automatically.
3. **Data-segmented `OP_PAR_FOR` outlining (`v0.41`)**, where StanLIR splits
   loops with resetting carried state (such as multi-subject state-space or
   HMM recurrences) at data-determined reset boundaries and runs the
   independent segments in parallel.

All three work from C++, C, Python, R, and the `stanli` CLI. In Python and R
each chain uses one thread by default (`threads_per_chain = 1`). In C and
`stanli` the default is auto (`STANLI_THREADS_PER_CHAIN_AUTO`,
`--threads-per-chain 0`), which gives a sampling chain spare cores only for
long outlined loops; see [Spare cores on auto](#spare-cores-on-auto). To use
auto in Python, pass `threads_per_chain="auto"` (or `0`). The browser build
always runs each chain on one thread.

## Measured scaling

Within-chain scaling on Mac ARM64 (`ab_quiet` minimum of 21 interleaved rounds,
with `bit_diff_vs_1T = 0` across `threads_per_chain = 1, 2, 4, 8`):

| Model | Workload | 1T time | 8T time | 1T → 8T speedup | Time reduction |
| --- | --- | ---: | ---: | ---: | ---: |
| `ctsem_ctsm_post4_100` | 100-subject continuous-time state-space (segmented) | 11,204 µs | 1,947 µs | **5.8×** (`5.75×`) | −82.6% |
| `ctsem_ctsm_400` | 400-row continuous-time state-space (segmented) | 1,315 µs | 233 µs | **5.6×** (`5.64×`) | −82.3% |
| `ctsem_ctsm` | Continuous-time state-space (segmented) | 131.2 µs | 35.2 µs | **3.7×** (`3.73×`) | −73.2% |

Other heavy-loop models in the corpus also benefit strongly from automatic
staging, SIMD, and parallel-loop infrastructure without `reduce_sum` rewrites.
For single-threaded baseline comparisons against CmdStan (see
[benchmarks.md](benchmarks.md)): `ctsem_ctsm_400` is **15.3×**, `ctsem_ctsm`
**12.7×**, `cm_ddm` **8.43×**, `ldaK5` **3.84×**, `ctsem_ctsm_post4_100`
**3.12×**, and `cm_invgaussian` **2.13×** faster than CmdStan before adding
within-chain threads.

## Using it

```sh
stanli model.stan data.json --chains 4 --num-threads 2 --threads-per-chain 4
```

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
# sample_cstan() and cstan_model(code)$sample() also take threads_per_chain.
```

Each example runs at most 2 chains concurrently with 4 threads per chain (up to
8 active threads). `threads_per_chain` includes the chain's own sampling thread
and must be a positive integer, or auto: `0` in C and `stanli`, `"auto"` or
`0` in Python. R does not take auto.

In Python and R, set `threads_per_chain` when constructing `stanli.Model()` or
`stanli_model()`; sampling, optimization, approximate methods, and direct
gradients all use that setting. Passing a different `threads_per_chain` to
`sample()` / `sample_model()` is deprecated (it warns and rebuilds the model).
R's `sample_nutpie()` runs through BridgeStan and does not use
`threads_per_chain`.

`reduce_sum_count` reports how many `reduce_sum` calls run in parallel (`0`
means every call stayed serial); `reduce_sum_fallbacks` lists why any call
stayed serial. `stanli` prints both, and also prints a hint when a serial
build encounters a large `reduce_sum` that would benefit from
`--threads-per-chain`.

### C and C++ APIs

In C, set `threads_per_chain` in `stanli_model_opts` and pass it to
`stanli_model_new_with_opts` or `stanli_model_new_from_stan_with_opts`. Each
model (and each concurrent chain clone) owns its own worker team. Inspect
diagnostics with `stanli_reduce_sum_count`, `stanli_n_reduce_sum_fallbacks`,
and `stanli_reduce_sum_fallback`.

```cpp
#include <stanli/compile.hpp>
#include <stanli/reduce_sum.hpp>

stanli::CompileOptions options;
options.reduce_sum_threads = 4;
auto model = stanli::compile_model(mir, data, 1, options);
stanli::Executor executor(std::move(model.program));
stanli::ReduceExecutionContext workers(4);
executor.set_reduce_context(&workers);
// Use executor.gradient(...) or pass executor to the native sampler.
```

In C++, the caller owns `ReduceExecutionContext` and must keep it alive across
evaluations. Give each concurrently executing `Executor` its own context; a
clone starts with no context attached.

## Which calls and loops run in parallel

### `reduce_sum` and `reduce_sum_static`

A `reduce_sum` call runs in parallel when it has fixed shapes, a known positive
grainsize, a pure callback, and statically bounded chunk inputs. Callbacks with
immutable bound checks and loops over observations (such as `brms`
`threading()`) qualify. Calls with runtime control flow, dynamic indexing,
opaque/stateful kernels, side effects, nested parallel reductions, or calls in
`generated quantities` stay serial.

- `reduce_sum_static` uses chunks of exactly the specified grainsize.
- `reduce_sum` chooses a fixed chunk count from the slice length `N`, the
  grainsize, and an estimated work cost — never from the thread count:
  - at most `ceil(N / grainsize)` chunks and at most 32;
  - fewer if each chunk would have less than `reduce_sum_min_chunk_ns` of
    estimated work (default 30 µs);
  - at least `ceil(N / 4096)` so no chunk exceeds 4,096 elements (keeping
    per-chunk temporary allocations within macOS's 32 KiB lock-free per-thread
    allocator caches).
- A call stays serial if it has more than `reduce_sum_max_chunks` children
  (default 1,024), only one chunk, or too little estimated work.

### Automatic `OP_PAR_FOR` loop outlining

During StanLIR optimization, top-level `kParallelSafe` `for` loops with no
loop-carried state (pure `TargetAdd` reductions with no `print`, RNG, stateful,
or nested-parallel effects) and static estimated work above 200 µs are outlined
once in high IR into a single child `StanLirProgram` invoked via `OP_PAR_FOR`
(targeting ~30 µs per chunk, up to 32 chunks). Small-N loops stay inline with
zero overhead. A loop body may hold inner loops, per-trip local variables,
`log_sum_exp`, matrix functions and density calls. `while` loops inside
outlined bodies remain refused: parallel chunks run past a trip that rejects or
raises a domain error, so even a parameter-free data-dependent `while` on a
later trip that a serial loop never reaches could loop forever and hang waiting
to join before rethrowing the earlier error. Solver calls (ODEs, DAEs,
algebraic solvers, `integrate_1d`) keep the loop serial too.

When `threads_per_chain > 1`, `OP_PAR_FOR` dispatches chunks across the chain's
worker team (`ParForTeam`); when `threads_per_chain == 1`, it runs the same
chunks serially in the same order. Idle workers spin briefly (up to 200 µs)
before sleeping so back-to-back gradient evaluations avoid OS wake latency.

### Data-segmented `OP_PAR_FOR` for resetting recurrences (`v0.41`)

Many longitudinal and state-space models (such as `ctsem`) iterate over all
rows in a single `for` loop that carries state from row `i - 1` to row `i`,
resetting that state whenever a data-only column signals a new subject or
group (e.g., `if (T0check[i] == 1)`). Because the reset points are known when
data is bound, StanLIR can prove that the loop decomposes into independent
post-prologue segments `[s_lo, s_hi]`:

- `analyze_segmented_parfor_loop` (`runtime/include/stanli/parfor_loop.hpp`)
  finds contiguous independent segments after any optional prologue prefix and
  verifies safe privatization of carried variables.
- `pass_outline_segmented_parfor_loops` outlines the segments into a single
  child `StanLirProgram` invoked via `OP_PAR_FOR`, keeping exact chunk order
  and deterministic error semantics — with no `reduce_sum` rewrite in your
  `.stan` file.
- For whole-binding serial `OP_PAR_FOR` loops, non-row inputs are reused
  across chunks and adjoints accumulate directly in exact chunk order `0..C-1`
  so single-threaded overhead stays minimal and draws remain bit-identical across
  thread counts.

### Spare cores on auto

With `threads_per_chain` on auto, the model is built exactly as with `1`. When
sampling starts, each chain gets spare threads only if all of these hold:

- the build has threads (never in WebAssembly);
- the model has at least one outlined `OP_PAR_FOR` loop (so a model whose
  loops are all below 200 µs of estimated work never builds a team);
- `STAN_NUM_THREADS` is not set in the environment;
- the chains that run at once, counting the chains of other sampling calls in
  the same process, are fewer than the performance cores.

The performance cores are the physical cores of the fastest kind. On Linux
they are also capped by the process's CPU mask and by its cgroup CPU quota
(`cpu.max` in cgroup v2, `cpu.cfs_quota_us` / `cpu.cfs_period_us` in v1), so a
container limited to 2 CPUs counts 2.

Each chain may then use `performance cores / chains running at once` threads,
at most 8, so the chains together never use more threads than there are
cores. Each time a loop dispatches, its team takes no more than the performance
cores divided by the chains running at that moment in the whole process.
Only `OP_PAR_FOR` loops use these threads; `reduce_sum` and row kernels run
their chunks in order on the chain's own thread. A loop uses the threads only
after timing its first gradient evaluations on the chain's own thread: two runs
of generated code (or 16 runs of any kind when no generated code arrives), and
only if the fastest took at least 50 µs. Otherwise the loop stays on the
chain's thread, the team's threads do not start, and those evaluations cost
what they cost with `threads_per_chain = 1`. The first gradients of a chain
can be much cheaper than the later ones, so a loop that stayed on the chain's
thread times itself again after 64 more gradient evaluations, and again after
twice as many each time it stays, up to 8192. A loop that chose the team keeps
it. A loop that chose the team from interpreted runs alone times itself once
more when generated code arrives. Each sampling call chooses afresh. The timing
decides only which thread runs a chunk, never the chunks, so draws are the same
bits as with `threads_per_chain = 1`.

Set `threads_per_chain = 1` (or `STAN_NUM_THREADS`) to keep every chain on one
thread, for example when several sampling processes share the machine.

In Python:

```python
model = stanli.Model(stan_file="model.stan", data="data.json",
                     threads_per_chain="auto")
fit = model.sample(chains=4)
model.threads_per_chain, fit.threads_per_chain   # ("auto", "auto")
```

`threads_per_chain=0` means the same. `continue_from` keeps auto without
rebuilding the model.

## Determinism and thread-scoped messages

- **Bit-identical across thread counts:** For both `reduce_sum` and
  `OP_PAR_FOR`, the chunk partition depends only on the data, model, and
  grainsize — never on `threads_per_chain` or scheduling. Partial sums combine
  in a fixed pairwise order, and chunk gradients accumulate in fixed chunk
  order `0..C-1`. In a thread-safe build, 1 thread per chain and 8 threads per
  chain produce identical bits for log density, gradients, and MCMC draws.
  Every `OP_PAR_FOR` chunk calls Accelerate on its own thread alone, on a team
  or on the chain's thread, so `parallel_blas` does not change this.
- **Deterministic errors:** If one or more chunks throw, all in-flight chunks
  finish and stanli rethrows the error from the lowest failing chunk index. The
  executor remains reusable afterward.
- **Thread-scoped message queues:** Worker threads spawned for multi-chain
  sampling, `reduce_sum`, or `OP_PAR_FOR` inherit the caller's thread-scoped
  message queue (`stanli_message_queue` / `ScopedThreadMessageQueue`). `print`
  output and diagnostics stay isolated to the calling chain or model with no
  cross-talk across concurrent runs.

## Memory

Each child or worker keeps its own values, adjoints, and scratch space, reused
across gradient evaluations. Data arguments known at compile time are stored
once and shared across chunks and chain clones; parameter-dependent inputs copy
only the slice ranges each chunk reads. Each chain retains its worker team for
the lifetime of the model.
