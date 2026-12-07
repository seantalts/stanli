# Native within-chain reductions

Native builds of stanli can run `reduce_sum` and `reduce_sum_static` in
parallel within a chain. This works from C++, C, Python, R and `stanli_run`.
Build with `-DSTANLI_THREADS=ON`. By default each chain uses one thread. The
web build always runs each chain on one thread.

## Using it

```sh
stanli_run model.stan data.json --chains 4 --num-threads 2 --threads-per-chain 4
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

Each example runs at most two chains at once with four threads each, so up to
eight sampling threads are active. The thread count per chain includes the
chain's own sampling thread. Thread counts must be positive integers.

In Python and R, the model is compiled for the count that you give
`stanli.Model()` or `stanli_model()`, and sampling, optimization, the
approximate methods and direct gradients use that count. The default is one.
To use another count, build a new model. R's `sample_nutpie()` builds its own
model through BridgeStan and does not use the count.

Passing `threads_per_chain` to Python's `sample()` is deprecated. A count
that differs from the model's gives a warning and rebuilds that model in
place. Passing it to R's `sample_model()` or `sample_more()` is deprecated
too. A count that differs from the model's gives a warning, and stanli
rebuilds the model for that run only; the fit carries the rebuilt model in
`fit$model`.

A thread count above one needs a thread-safe runtime.

The reduction count is the number of `reduce_sum` calls that stay parallel.
Zero means that every call uses the ordinary serial path. The fallback reasons
say why a call stays serial. Both describe graph lowering only, and
they do not cover opaque runtime regions.

`stanli_run` prints the count and the reasons. If a model with a large
`reduce_sum` runs on one thread, `stanli_run` prints a note that names the
slice length and the chunk count, and that says more threads give the same
results. If the call stayed serial, the note comes from a quick size check,
and the call may still stay serial when you request threads.

In C, set `threads_per_chain` in `stanli_model_opts`. Pass the options to
`stanli_model_new_with_opts` or `stanli_model_new_from_stan_with_opts`, which
also take the construction seed. The default is one thread. Each model owns
its team of worker threads. In multi-chain sampling, each executor clone gets
its own team. `stanli_reduce_sum_count`, `stanli_n_reduce_sum_fallbacks` and
`stanli_reduce_sum_fallback` return the same diagnostics.

```cpp
#include <stanli/compile.hpp>
#include <stanli/reduce_sum.hpp>

stanli::CompileOptions options;
options.reduce_sum_threads = 4;
auto model = stanli::compile_model(mir, data, 1, options);
stanli::Executor executor(std::move(model.graph));
model.bind(executor);
stanli::ReduceExecutionContext workers(4);
executor.set_reduce_context(&workers);
// Use executor.gradient(...) or pass executor to the native sampler.
```

In C++, the caller owns the context. The context must outlive the evaluations
that use it. Give each executor that runs concurrently its own context. A
clone rebuilds its private child state and starts with no context attached.

Without a context, a parallel graph runs its chunks one after another, with
the same partition and summation order. In a thread-safe build, a model that
you compile with one thread keeps the same chunks too, so it gives the same
draws as a model with more threads. A build without threads, such as the web
build, evaluates the whole slice in one call instead, so its draws can
differ from those of a thread-safe build by rounding. C++ callers can read
the fallback reasons from `CompiledModel::reduce_sum_fallbacks`.

## Which calls run in parallel

A call can run in parallel if it has fixed shapes, a known positive grainsize
and a pure callback. Stanli must also be able to bound, before running, the
inputs that each child graph reads.

The callback may contain immutable bound and dimension checks. It may also
contain loops over observations that lower to a region map. Partial sums from
brms `threading()` take this form.

These keep a call serial:

- runtime control flow
- dynamic indexing
- opaque or stateful kernels
- side effects in the callback
- child layouts that stanli does not support

Calls inside retained control-flow regions and in generated quantities also
stay serial. A reduction nested inside a parallel outer child runs serially.
Stanli evaluates the arguments and checks the grainsize once per call.

`reduce_sum_static` uses chunks of exactly the grainsize. For `reduce_sum`,
the number of chunks depends only on the slice length `N`, the grainsize and
the work estimate below, never on the thread count:

- at most `ceil(N / grainsize)` chunks, and at most 32;
- fewer if each chunk would cover less than `reduce_sum_min_chunk_ns` of the
  estimated work (default 30 us);
- but always at least `ceil(N / 4096)`, so that no chunk is longer than 4096
  elements.

Chunk `p` of `P` covers elements `N * p / P` up to `N * (p + 1) / P`. A call
stays serial if it has more than `reduce_sum_max_chunks` children (default
1024), if it has one chunk, or if it has too little work.

The 4096-element bound keeps the temporary arrays that Stan Math allocates
for each chunk at 32 KiB or less. On macOS, the allocator serves blocks of
that size from per-thread caches, while larger blocks take one process-wide
lock. With 4 chains of 4 threads, longer chunks made the allocator the
bottleneck. The bound is part of the partition, so changing it later
changes the summation order and the draws.

Stanli estimates the work from the first child. The estimate is 0.3 ns per
region-map instruction per iteration, plus 0.8 ns for each element that any
other operation touches. So a small slice stays serial, and a moderate one
uses a few chunks.

On the four callbacks used for calibration, the estimate was 0.45x to 1.1x of
the measured serial time. The fallback reason shows the estimate. The speedup
you get depends on the cost of the callback and on memory bandwidth. Sending
work to the threads costs time on every gradient, which we have not measured
separately for the new worker team. Idle workers spin
for up to 200 us before they sleep, so a chain that evaluates gradients back
to back does not wait for the operating system to wake its workers.

## Determinism

The partition sets the summation order. It depends on the data, the model
and the grainsize, but not on the thread count or on thread scheduling. So, in a
thread-safe build, a run with one thread per chain and a run with eight give
the same bits, in the log density, the gradient and the draws. Stanli adds the partial sums
of the chunks in a fixed pairwise order.

As Stan Math does, each chunk computes the gradient of its partial sum
during the forward pass, with a unit incoming adjoint. Stanli adds the chunk
gradients for each input in chunk order. The reverse pass then scales that
sum by the incoming adjoint, so it stays correct inside nonlinear
expressions. Threads merge disjoint ranges of a long input, so the order of
the additions for each element does not change.

If a chunk fails, the other chunks still finish. Stanli then rethrows the
error of the lowest chunk index that failed, which is the error that the
whole-slice call reports. A later gradient can reuse the executor.

## Memory

Each child keeps its own values, adjoints, scratch space and gradient buffer.
Stanli stores data arguments that are known at preparation once, in the
reduction. Every child and every chain clone reads that copy. Stanli also
evaluates, once at preparation, the parts of a child that read only data,
such as `x[start:end]`. Results of 64 elements or more go into the shared
store too. If a child's body lowers to a region map, the child still copies
the ranges that it reads into its own registers when it runs.

Stanli copies inputs that depend on parameters on each evaluation. It copies
only the ranges that a child reads.

Each chain keeps its worker team, even while the chain is idle. Stanli reuses
buffers and threads across gradients. Kernels and error paths may still
allocate memory.
