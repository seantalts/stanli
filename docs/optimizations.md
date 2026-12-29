# How stanli Optimizes Your Model

In MCMC, your Stan model's log-probability and gradient run tens of thousands of
times on the **same data** with **different parameters**. Classic Stan compiles
to C++ and uses runtime **automatic differentiation** (tracking every arithmetic
operation on a dynamic tape of `var` objects so derivatives can be computed
backwards on each leapfrog step).

`stanli` instead lowers your model to a compact intermediate representation
(**StanLIR**), runs a sequence of optimization passes while your data is already
known, differentiates the optimized program once ahead of time, and executes it
via an optional native or WebAssembly JIT (or a direct IR walker when JIT is
disabled). Because these passes see the model's statistical structure—loops,
index vectors, distributions, and parameter bounds—they eliminate work a
general-purpose C++ compiler never could.

This guide covers the **major** optimization families in plain English,
grouped by **what gets faster** rather than strict pass-execution order (for
example, `OP_PAR_FOR` parallel-loop outlining runs before differentiation in
[`ModelPipeline`](../runtime/src/stanlir_pipeline.cpp)). It is not an
exhaustive compiler inventory. Every pass follows stanli's
[numerical accuracy contract](../TESTING.md#numerical-policy): normal
floating-point rounding differences (such as reordered sums or fused
multiply-add) are permitted, while domain checks, rejection behavior, and
`NaN`/infinity semantics are never silently broken.

## What speeds up automatically (no edits to your `.stan` file)

| Model pattern | Optimization | Speedup |
| --- | --- | ---: |
| Discrete outcomes with shared params (`ch12_m12_4`) | Outcome-frequency / sufficient-statistic collapse (`pass_vectorize_for_interp`) | **4,190×** vs. CmdStan (1T) |
| Repeated design-matrix rows (`nes_logit_model`) | Sufficient-statistic / repeated-row GLM collapse (`pass_unique_rows`) | **57.5×** vs. CmdStan (1T) |
| Scalar likelihood loop (`radon_pooled`) | Loop vectorization, stdlib inlining, loop fusion, hoisting & SIMD blocks | **34.1×** vs. CmdStan (1T) |
| User-defined densities (`brms_com_poisson`) | Stan function inlining + hoisting + static AD + `veclift` JIT | **31×** vs. CmdStan (1T) |
| Small fixed-size matrix state-space (`ctsem_ctsm_400`) | Loop-table specialization + inline small-matrix lowering + `veclift` JIT | **18×** vs. CmdStan (1T) |
| Heavy independent per-observation loop (`cm_invgaussian`) | Automatic `OP_PAR_FOR` | **6.9×** (1T → 8T) |
| Multi-subject resetting recurrence (`ctsem_ctsm_post4_100`) | Data-segmented `OP_PAR_FOR` | **5.8×** (1T → 8T) |
| Hand-written scalar likelihood loop (5,000-term Student-t, synthetic) | 64-lane SIMD block loop fusion (`kForBlock` vs. whole-container) | **~1.9×** (46.0 → 23.8 µs) |

All single-threaded ratios match [benchmarks.md](benchmarks.md); 1T → 8T scaling
ratios match [within-chain-parallelism.md](within-chain-parallelism.md#measured-scaling).

## Pipeline at a Glance

| Phase | What gets faster | Key passes |
| --- | --- | --- |
| [1. Prep-time data work](#1-doing-data-only-work-once-before-sampling-starts) | Data-only math, lookup tables, `propto` constants, and sufficient statistics run once at model load. | `pass_loop_data_tables`, `pass_loop_data_hoist_and_spec`, `prune_additive_terms`, `pass_fold_loop_target_terms` |
| [2. Loops to vectors & fused GLMs](#2-turning-scalar-stan-loops-into-vectorized--fused-operations) | Scalar likelihood loops and `brms`-style random-effect GLMs fuse into blocked kernels. | `pass_reroll_densities`, `pass_sum_density_runs`, `pass_vectorize_for_interp`, `pass_unique_rows`, `pass_fuse_glm_gather`, `pass_fuse_categorical_glm`, `pass_fuse_run_dots` |
| [3. Inlining & simplifying densities](#3-opening-up-the-stan-standard-library--simplifying-whats-inside) | Distribution bodies open up so divisions, integer powers, data branches, gathers, and redundant domain checks simplify away. | `pass_inline_stdlib_densities`, `pass_partition_data_select_loops`, `pass_hoist_loop_inv_div`, `pass_hoist_unary_past_gather`, `pass_lower_pow_int`, `pass_fuse_elementwise_into_loops`, `pass_gather_kernels`, `pass_cse`, `pass_dce_and_cleanup` |
| [4. Smarter differentiation & smaller memory](#4-differentiating-smarter--keeping-memory-small) | Static joint forward/backward differentiation eliminates tape nodes and recomputes cheap arithmetic instead of storing it. | Joint `FwdBwd`, `run_post_ad_passes`, `pass_remat_tape`, `coalesce_versions`, `pass_optimize_adj_zeroing` |
| [5. Parallelism & 64-element SIMD blocks](#5-parallelism--simd-vectorization) | Heavy independent loops are outlined before differentiation to split across CPU threads; tight loops run in 64-element SIMD blocks. | `pass_outline_parfor_loops` (`OP_PAR_FOR`), `BlockLoopPlan` (`kForBlock` + `BLOCK_*`) |

---

## 1. Doing Data-Only Work Once Before Sampling Starts

Every value in StanLIR is tagged with **when it becomes known**
([`StageMap`](../runtime/include/stanli/stanlir_stage.hpp)): at build time, when
data is loaded (`Stage::Data`), or only at each gradient evaluation
(`Stage::Gradient`). Work that depends only on constants and data can usually
run once before sampling begins—though data-only expressions can remain inside
parameter-dependent branches when moving them would be unsafe.

### Constant folding & moving invariant math out of loops

```stan
for (n in 1:N)
  y[n] ~ normal(alpha + beta * log(x[n]), sigma);
```

- **Why naive autodiff is slow:** Recomputing `log(x[n])` or `1 / sqrt(2 * pi)`
  on every leapfrog step repeats identical data math thousands of times.
- **What stanli does instead:** **Constant folding** evaluates constant and
  data-only expressions once and replaces them with their numeric results, while
  **loop-invariant code motion (LICM)** moves math that does not change across
  loop iterations out to before the loop (`pass_const_fold_and_licm`,
  `pass_loop_data_hoist_and_spec`).
- **Why it's still safe:** `StageMap` tracks operations that can reject or throw
  (such as out-of-bounds indexing or a domain-checked distribution call, whereas
  plain `log(x)` returns `NaN` or `-inf` for `x <= 0` without throwing). `stanli`
  never hoists a throwing data operation past a parameter-dependent `if` guard
  like `if (theta > 0) target += normal_lpdf(y | data_mu, data_sigma);`.

### Precomputing data-driven loops into lookup tables

```stan
for (n in 1:N)
  if (is_observed[n] == 1)
    y[n] ~ normal(mu[group[n] + offset[n]], sigma);
```

- **Why naive autodiff is slow:** Every leapfrog step re-evaluates data-only
  `if` branches, ragged index arithmetic, and missing-data masks across all `N`
  observations.
- **What stanli does instead:** The **loop-table recorder**
  ([`stanlir_loop_tables.cpp`](../runtime/src/stanlir_loop_tables.cpp),
  `pass_loop_data_tables`) partially evaluates constant-bound loops once at
  preparation time using concrete data and symbolic parameters. Pure-data math
  runs immediately, data branches disappear, and parameter-dependent operations
  read precomputed operands from compact constant tables whenever the recorder's
  cost check says it pays off (capped at a 64 MiB per-function invocation
  budget).
- **Why it's still safe:** Loops where a data-only iteration would throw a
  rejection error stay unrecorded so runtime rejections match CmdStan.

### Automatic `propto` normalizing-constant pruning

```stan
y ~ normal(mu, sigma); // sampling statement drops data-only constants like -0.5 * log(2 * pi)
```

- **Why naive autodiff is slow:** Full densities include constant terms like
  `-0.5 * log(2 * pi)` or `lgamma(y[n] + 1)` that cancel out in MCMC acceptance
  ratios.
- **What stanli does instead:** When lowering Stan-stdlib densities,
  `prune_additive_terms`
  ([`stanlir_lower_mir.cpp`](../runtime/src/stanlir_lower_mir.cpp)) walks the
  top-level additive terms of a `propto` distribution and drops finite, pure
  terms that depend on no parameters—one of the paths `stanli` uses to omit
  normalizing constants (see [`lp-constant.md`](lp-constant.md)).
- **Why it's still safe:** Domain checks still run on all arguments, and terms
  that could produce `NaN` or `-inf` are never dropped.

### Automatic sufficient statistics in `target +=` loops

```stan
for (n in 1:N)
  y[n] ~ poisson(lambda); // lambda is a scalar parameter
```

- **Why naive autodiff is slow:** Summing `y[n] * log(lambda) - lambda` across
  `N` observations repeats `O(N)` work per step even though the likelihood
  depends only on `sum(y)` and `N`.
- **What stanli does instead:** Target-term folding
  (`pass_fold_loop_target_terms`) recognizes loop-invariant and data-weighted
  additive terms inside `target +=` loops and collapses them at prep time into
  `O(1)` sufficient-statistic formulas (such as `sum_y * log(lambda) - N *
  lambda`) across `bernoulli`, `binomial`, `poisson`, `exponential`, `gamma`,
  `beta`, and custom loops.
- **Why it's still safe:** Pure-data validation loops still verify every
  observation once at prep time, and folding can deliberately retain a
  zero-weight term when needed to preserve `NaN` or `-inf` behavior.

### Repeated rows in a data matrix

```stan
y ~ poisson_log_glm(X, alpha, beta); // X has N rows but only U distinct ones
```

- **Why naive autodiff is slow:** Designs built from factors and dummy codes
  often repeat the same row many times. Each evaluation still multiplies all
  `N` rows by `beta` and runs the density `N` times.
- **What stanli does instead:** `pass_unique_rows`
  ([`stanlir_unique_row.cpp`](../runtime/src/stanlir_unique_row.cpp)) groups
  the rows of a finite data matrix by their exact bits when the data is bound.
  When there are few groups, it computes `X_unique * beta` once for each group.
  If a `normal`, `bernoulli_logit`, `binomial_logit` or `poisson_log` term (as
  a density or as a GLM) uses that product, the pass rewrites the term as a sum
  over the groups. Each group's term uses only its count, the sum of its
  outcomes and, for `normal`, its compensated centered sum of squares. Other
  uses of the product get the group values back through a gather.
- **Why it's still safe:** The rewrite applies only when every outcome is in
  the density's support. At run time a guard checks that every group's linear
  predictor is finite and, for `normal`, that the scale is valid and the
  quadratic term is finite. When the guard fails, the original density runs, so
  it rejects the same inputs with the same message. The normalizing constants
  are summed from the same data, and the sums of more than 32 terms use
  compensated addition.

---

## 2. Turning Scalar Stan Loops into Vectorized & Fused Operations

### Rerolling scalar density loops & batching density runs

```stan
for (n in 1:N)
  target += bernoulli_logit_lpmf(y[n] | eta[n]);
```

- **Why naive autodiff is slow:** Calling a density one scalar element at a time
  pays per-element overhead and prevents vector kernels or SIMD loops from
  running.
- **What stanli does instead:** Consecutive identical scalar density calls are
  collapsed into one vectorized call (`pass_reroll_densities`). When a loop had
  to be unrolled (for instance, per-iteration compile-time integer outcomes),
  long `target +=` runs are grouped into a pairwise sum
  (`pass_sum_density_runs`). Simple elementwise `for` loops over containers can
  also be lifted into whole-container operations (`pass_vectorize_for_interp`)
  so later fusion passes match them just like vectorized Stan. A loop that
  only adds elementwise terms to `target`, with no kernel call and a SIMD
  block form for every op and its derivative, stays a loop: the 64-element
  block engines run its forward and reverse passes together, where the
  whole-container form writes and reads a container per op. A hand-written
  Student-t likelihood of 5000 terms runs ~2× faster that way. Such a loop
  must not read a real value defined in an `if` branch or one real
  container at two indices; reverse mode would run either one trip at a
  time.
- **Why it's still safe:** Recurrences where iteration `n` depends on iteration
  `n - 1` (HMMs, AR, GARCH) have increasing dependency depth and stay in exact
  sequential order.

### Fusing GLMs, random-effect gathers, and slice dot products

A **GLM** (*generalized linear model*) pairs a linear predictor `X * beta + mu`
with a likelihood such as logistic, Poisson, or normal regression.

```stan
// Classic brms / rstanarm varying-intercept + varying-slope GLM
mu = rep_vector(0, N) + Intercept;
for (n in 1:N)
  mu[n] += r_1[J_1[n]] * Z_1[n] + r_2[J_2[n]] * Z_2[n];
target += bernoulli_logit_glm_lpmf(Y | X, mu, beta);
```

- **Why naive autodiff is slow:** Building `mu` allocates temporary vectors,
  scatters gradients back into `r_1` and `r_2` in separate passes, and sweeps
  over the design matrix `X` separately in the forward and reverse passes.
- **What stanli does instead:**
  - **Fused GLM + random-effect gather**
    ([`stanlir_fuse_glm.cpp`](../runtime/src/stanlir_fuse_glm.cpp),
    `pass_fuse_glm_gather`) fuses the linear-predictor loop and GLM density
    (`bernoulli_logit`, `normal_id`, `poisson_log`, or `neg_binomial_2_log`)
    into one `OP_FUSED_GLM_GATHER` kernel. It computes `mu`, `eta`, the
    likelihood, and reverse-pass gradient sums in blocked passes over `X`
    (rereading a block of `X` while it is still hot in cache rather than
    streaming the whole matrix again in reverse). For `neg_binomial_2_log` with
    scalar dispersion, it also deduplicates repeated counts `y` so `lgamma` and
    `digamma` run once per distinct value.
  - **Categorical GLM fusion** (`pass_fuse_categorical_glm`) rewrites
    rating-scale / partial-credit `categorical(softmax(cumsum(...)))` rows
    sharing thresholds into `categorical_logit_glm` calls.
  - **Zero-copy slice dot products** (`pass_fuse_run_dots`) fuse contiguous
    slice extractions feeding `dot_product` into a `DotRun` that reads directly
    from the base vector without copying or saving a temporary.
- **Why it's still safe:** GLM fusion requires compile-time in-range `J_1`/`J_2`
  indices and single-use `mu`; all Stan Math finiteness checks remain intact.

---

## 3. Opening Up the Stan Standard Library & Simplifying What's Inside

In `stanli`, most distributions are written in Stan (`.stanfunctions`). After
rerolling and GLM fusion run, `stanli` opens those distributions up so the
optimizer can simplify what is inside.

### Standard-library distribution inlining

```stan
y ~ normal(alpha[group], sigma);
```

- **Why naive autodiff is slow:** Treating `normal_lpdf` as an opaque call hides
  loop-invariant math (`1 / sigma`, `log(sigma)`) and forces temporary arrays
  (`alpha[group]`) to be allocated beforehand.
- **What stanli does instead:** Distribution inlining
  (`pass_inline_stdlib_densities`) expands distribution calls into StanLIR loops
  before differentiation. The scalar densities, CDFs and LPMFs in
  `runtime/stdlib` inline this way on the interpreter, the native JIT and the
  WebAssembly JIT; their generated C++ kernels are gone.
- **Why it's still safe:** Domain checks preserve Stan's exact argument order;
  eligible vector densities run a fast check scan first and only replay checks
  in exact Stan argument order on a cold failure path
  (`emit_speculative_checked_block_loop`).

### Partitioning data-switched `if` / `?:` loops

```stan
y ~ bernoulli(theta); // internally: y[n] == 1 ? log(theta[n]) : log1m(theta[n])
```

- **Why naive autodiff is slow:** Every iteration either branches on `y[n]` or
  evaluates both `log(theta[n])` and `log1m(theta[n])` and discards one result.
- **What stanli does instead:** Data-partitioning
  (`pass_partition_data_select_loops`) evaluates the data-only condition once at
  prep time, splits `[0, N)` into two constant index arrays (`idx_true`,
  `idx_false`), and emits two dense branch-free loops so each observation runs
  only its active arm. Empty partitions fold in place.
- **Why it's still safe:** Partitioning runs only on data-only predicates (and
  permits at most one arm that can throw), so neither arm evaluates observations
  the original loop would have skipped.

### Factoring out divisions, integer powers, repeated unary lookups, and invariant loops

- **Hoisting loop-invariant divisions (`pass_hoist_loop_inv_div`):** Division
  (`x / sigma`) is much slower than multiplication. When `sigma` does not change
  inside a loop and the quotient only flows through eligible smooth arithmetic
  into `target +=`, `stanli` computes `inv_sigma = 1.0 / sigma` once outside the
  loop and multiplies inside. *Guardrail:* runtime denominators check
  `1e-150 < |d| < 1e150`, keeping the exact division path for extreme or
  subnormal scales.
- **Hoisting unary math past indexed lookups (`pass_hoist_unary_past_gather`):**
  For `exp(alpha[group[n]])` over `N = 10,000` observations and `G = 50` groups,
  `stanli` evaluates `exp` once per distinct referenced group element and
  gathers the result. *Guardrail:* unreferenced elements of `alpha` are never
  evaluated (preventing spurious `NaN`s), and active parameters hoist only when
  backward gradient accumulation cannot overflow `DBL_MAX`.
- **Fast small integer powers (`pass_lower_pow_int`):** Elementwise `x^k` on
  vectors (length `>= 4`) for constant integer exponents **0 through 32** lowers
  to `OP_POW_INT`, using rounded binary multiplication in forward and
  division-free `k * x^(k - 1)` in backward instead of general `pow(x, y)`.
- **Collapsing invariant target loops (`pass_guard_inv_target_loops`):** When a
  `target +=` loop body becomes independent of the loop index, `stanli`
  multiplies the term by `N` on the fast path while keeping a guarded fallback
  for edge cases.

### Loop fusion, indexed gather kernels, sharing math, cleanup, and proving checks safe

- **Fusing elementwise math into loops (`pass_fuse_elementwise_into_loops`):**
  Single-use temporary vectors (like `z = y - mu`) feeding an inlined loop are
  substituted directly into the loop body so the temporary buffer disappears.
- **Indexed gather kernels (`pass_gather_kernels`):** After loop cleanup, long
  indexed lookups (`alpha[group]`) with proven in-range constant indices lower
  to a single `OP_GATHER` kernel.
- **Sparse and 0/1 data matrices (`pass_sparse_data_products`):** When `X` in
  `X * beta` or `X * B` is a data matrix with mostly zero entries, `stanli`
  stores its nonzeros in compressed sparse column form, and the product and
  its gradient visit only those entries. A 0/1 design matrix (dummy-coded or
  one-hot, as `model.matrix()`, brms and rstanarm build) keeps only the
  positions of its ones, so its product adds without multiplying. The limits
  on size and on the fraction of nonzeros come from
  `tools/bench_sparse_product.cpp`; they are stricter for the large shapes
  where the dense product calls BLAS. *Guardrail:* IEEE-754 gives
  `0 * inf = NaN` and `0 * NaN = NaN`, so whenever `beta`, `B` or the
  incoming gradient holds a non-finite value, that call runs the dense
  product and returns its exact bits. An `X` with a non-finite entry, or an
  entry above 1e140 in magnitude, is never compressed. Near the largest double
  a different order of adding can overflow where the dense order does not, or
  the other way around, so the dense product also runs when `beta`, `B`, the
  incoming gradient or the gradient it adds to holds a value above 1e150 in
  magnitude. Below those bounds no order of adding can overflow. The dense
  product also runs when a zero sum meets an adjoint of `-0.0`, and when the
  program runs on data other than the data it was prepared with.
- **Common subexpression elimination, or CSE (`pass_cse`):** Reuses an identical
  calculation already computed in an enclosing or earlier scope. Specialized
  passes also share one matrix decomposition between `eigenvalues_sym(A)` and
  `eigenvectors_sym(A)` (`pass_eigen_share`) and fold diagonal jitter
  (`K[i, i] += delta`) directly into GP covariance kernels
  (`pass_fuse_gp_diagonal_updates`).
- **Dead-code elimination, or DCE (`pass_dce_and_cleanup`):** Removes operations
  whose outputs are unused after fusion or branch folding.
- **Proving domain checks redundant (`ValueFacts` +
  `hoist_check_loops_to_leaf_guards`):** `ValueFacts` propagates proven numeric
  intervals (`[lo, hi]`, `not_nan`, `not_inf`) through the program, accounting
  for floating-point underflow (for example, `real<lower=0> sigma;` alone does
  not guarantee `sigma > 0` because `exp(-1000)` underflows to `0.0`). Where
  bounds are genuinely proven, redundant per-iteration checks disappear, or
  `O(N)` checks on `alpha[group[n]]` hoist out to `O(G)` checks on `alpha`.

---

## 4. Differentiating Smarter & Keeping Memory Small

### Static Joint `FwdBwd` differentiation

StanLIR uses **SSA** (*static single assignment*—each intermediate value is
assigned once), making data flow explicit at compile time. Instead of allocating
a dynamic `var`/`vari` tape on every leapfrog step,
[`stanlir_ad.cpp`](../runtime/src/stanlir_ad.cpp) generates a static reverse-AD
program once. For `log_prob`, it emits **Joint `FwdBwd`**—putting forward and
backward into **one function** (keeping split `Fwd`/`Bwd` for multi-sweep
callbacks like ODE solvers). The backward pass reads forward values (`1 /
sigma`, `exp(x)`) directly from registers or stack slots, and post-AD
**cross-sweep CSE** shares math between the two sweeps.

### Tape rematerialization (`pass_remat_tape`)

```stan
for (n in 1:N)
  target += -0.5 * square(y[n] - mu[n]) / square(sigma);
```

- **Why naive autodiff is slow:** Saving every loop intermediate (such as
  `y[n] - mu[n]` or `square(...)`) onto a tape spills past CPU L1/L2 cache and
  turns fast arithmetic into slow RAM traffic.
- **What stanli does instead:** **Rematerialization** (`pass_remat_tape`, run
  inside `run_post_ad_passes`) removes unused tape slots and recomputes cheap
  arithmetic (such as `add`, `sub`, `mul`, `neg`, `fabs`, `square`, `fma`) on
  the backward pass from inputs that are already live, trading a few fast CPU
  instructions for far less memory bandwidth.
- **Why it's still safe:** It checks **aliasing** (whether two variables could
  refer to the same memory buffer) and only rematerializes pure, non-aliased
  arithmetic whose inputs cannot change before the reverse loop reads them.

### Post-AD cleanup, in-place reuse, and derivative-slot zeroing

- **Post-AD cleanup (`run_post_ad_passes`):** Runs cross-sweep CSE, post-AD
  LICM, constant folding, and dead-code / dead-tape pruning.
- **In-place storage reuse (`coalesce_versions`):** Lets sequential container
  updates reuse the same buffer in place instead of copying the whole vector on
  each write.
- **Selective derivative zeroing (`pass_optimize_adj_zeroing`):** Partitions the
  slots holding partial derivatives so slots that are overwritten on their first
  write are not redundantly zeroed at function entry, zeroing only the remaining
  prefix right before derivatives are first accumulated.

---

## 5. Parallelism & SIMD Vectorization

### Automatic within-chain loop parallelization (`OP_PAR_FOR`)

```stan
for (i in 1:N_subjects)
  target += subject_log_lik(y[i], theta[i]); // heavy independent per-subject work
```

- **Why naive autodiff is slow:** Without manually rewriting a model around
  `reduce_sum`, a single MCMC chain uses only one CPU core even when each
  top-level iteration is independent and expensive.
- **What stanli does instead:** Before differentiation,
  `pass_outline_parfor_loops`
  ([`parfor_loop.cpp`](../runtime/src/parfor_loop.cpp)) estimates the forward +
  backward cost of independent top-level `for` loops. Safe loops (no `print`,
  RNG, or loop-carried dependencies) whose estimated work is at least **200 µs**
  (`kLoopChunkCost.split_min_ns = 200,000 ns`)—subject to chunking-overhead limits (up to
  32 chunks)—are outlined into `OP_PAR_FOR` chunks dispatched by `ParForTeam`
  when `threads_per_chain` is `auto` or `> 1` (explicitly pinned
  `threads_per_chain == 1` skips outlining so loops run inline without
  child-program or chunk copy/merge overhead).
  In `v0.41`, `pass_outline_segmented_parfor_loops` also handles loops with
  carried state that resets at data-determined boundaries (such as multi-subject
  state-space or HMM recurrences), splitting them into independent segments
  without rewriting your model around `reduce_sum`. Fast `kForBlock` SIMD loops
  stay inline.
- **Why it's still safe:** Log-density partials always combine in a fixed
  pairwise tree (`parfor_sum`) and gradient partials merge in fixed chunk order,
  giving **byte-identical** draws across `auto` and all `threads_per_chain > 1`
  (pinned `threads_per_chain == 1` executes inline and agrees to floating-point
  tolerance on log density and gradients, though chaotic NUTS trajectories can
  diverge; see [`within-chain-parallelism.md`](within-chain-parallelism.md)).

### Representative speedups on real models

| Model | Optimization family | Speedup |
| --- | --- | ---: |
| `ch12_m12_4` | Outcome-frequency / sufficient-statistic collapse (`pass_vectorize_for_interp`, vs. CmdStan, 1T) | **4,190×** |
| `nes_logit_model` | Sufficient-statistic / repeated-row GLM collapse (`pass_unique_rows`, vs. CmdStan, 1T) | **57.5×** |
| `radon_pooled` | Loop vectorization, stdlib inlining, loop fusion, hoisting & SIMD blocks (vs. CmdStan, 1T) | **34.1×** |
| `brms_com_poisson` | Stan function inlining + hoisting + static AD + `veclift` JIT (vs. CmdStan, 1T) | **31×** |
| `ctsem_ctsm_400` | Loop-table specialization + inline small-matrix lowering + `veclift` JIT (vs. CmdStan, 1T) | **18×** |
| `ctsem_ctsm_post4_100` | Data-segmented `OP_PAR_FOR` (1T → 8T on Mac ARM64) | **5.8×** |
| `ctsem_ctsm_400` | Data-segmented `OP_PAR_FOR` (1T → 8T on Mac ARM64; currently serial under `kSegMaxCarried = 64`, `n_out = 76`) | **5.6×** |
| `ctsem_ctsm` | Data-segmented `OP_PAR_FOR` (1T → 8T on Mac ARM64) | **3.7×** |

Single-threaded vs. CmdStan ratios come from [benchmarks.md](benchmarks.md);
1T → 8T within-chain scaling comes from
[within-chain-parallelism.md](within-chain-parallelism.md#measured-scaling).

### 64-element SIMD block planning (`BlockLoopPlan`)

**SIMD** (*single instruction, multiple data*) lets a CPU run the same
floating-point operation on multiple elements in a single vector register
instruction.

```stan
for (n in 1:N)
  target += -0.5 * square((y[n] - mu[n]) / sigma) - log(sigma);
```

- **Why naive autodiff is slow:** Scalar loops leave CPU vector units idle and
  repeatedly spill intermediate values to memory.
- **What stanli does instead:** The block planner
  ([`stanlir_block_plan.cpp`](../runtime/src/stanlir_block_plan.cpp),
  `plan_block_loop`) plans eligible `kForBlock` loops—including inlined
  densities and reduction/map loops matched by `match_reduce_loop`—into
  **64-element blocks** (with smaller blocks and scalar tails for remainders),
  shared by the native JIT, the WebAssembly SIMD128 JIT, and the interpreter:
  - Inside each 64-element block, arithmetic runs in 2-wide (`f64x2`) or 4-wide
    (AVX2) SIMD registers, keeping forward and backward intermediates hot in
    registers and L1 cache.
  - Expensive math functions like `log`, `exp`, `lgamma`, `digamma`, `erfc`,
    `log1p_exp`, `inv_logit`, `pow`, and `lbeta` dispatch in batches via native
    `BLOCK_*` routines.
- **Why it's still safe:** Within a 64-element block, sums use pairwise SIMD
  accumulation, and eligible compensated reductions use **Knuth `two_sum`
  compensated summation** across blocks to reduce rounding error. Because the
  native JIT and interpreter share one `BlockLoopPlan`, they match bit-for-bit
  on finite values (and by class on `NaN`s) on the same build and machine.

---

## 6. Seeing What Fired on Your Model

With the developer tools built (see [`hacking.md`](hacking.md)), compile your
`.stan` file to Portable MIR (`my_model.mir`) and run `bench_grad` with
diagnostic environment switches:

```bash
# 1. Emit Portable MIR from your Stan model
./build-rel/stanli_check --emit-mir my_model.stan > my_model.mir

# 2. Print JIT compilation and execution totals at exit
STANLI_JIT_STATS=1 ./build-rel/bench_grad my_model.mir my_data.json 100

# 3. Print driver and runtime preparation timings (detailed runtime prep
#    timings require a STANLI_DEBUG_SWITCHES=ON build)
STANLI_PROFILE_PREP=1 ./build-rel/bench_grad my_model.mir my_data.json 20

# 4. Report pass_fuse_glm_gather fusion sites (requires STANLI_DEBUG_SWITCHES=ON)
STANLI_FUSED_GLM_DIAG=1 ./build-rel/bench_grad my_model.mir my_data.json 10
```

For a step-by-step trace of three complete models through every compiler and
runtime layer, see [`lowering-walkthrough.md`](lowering-walkthrough.md).

---

## 7. Optimization ROI (Alternating Paired Corpus Ablation)

To measure how much each optimization contributes relative to its code size,
`stanli` ships a permanent `--ablate-pass <name>` flag (on `bench_grad` and
`stanli_check`, working in shipped `STANLI_DEBUG_SWITCHES=OFF` Release builds
with zero hot-path overhead) and an alternating paired harness
([`harnesses/ablate_roi.py`](../harnesses/ablate_roi.py)).

The table below reports a **leave-one-out, 3-round alternating paired sweep**
(`AB / BA / AB`) across
411 corpus models on Linux x86-64 (`9b38a7c01`, `STANLI_DEBUG_SWITCHES=OFF`,
0 timeouts, 411/411 ok). Ratios are `ablated / baseline` (higher means the
optimization saves more time), `Fam GM` and `v3 Eff %` use the iterative 10%
family-cap weighting in `tools/hillclimb/scorecard.py:compute_family_metrics()`,
and `Own LOC` excludes the shared `libs/veclift/` compiler backend
(`14,195` LOC).

| Optimization | Pass (`--ablate-pass`) | Own LOC | All-411 GM | Fam GM | v3 Eff % | Helped (`>5%` / `>20%` / `>2×`) | Regr (`<0.95` / `<0.80`) | Top 3 Beneficiaries (`off/on`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Whole-model `veclift` JIT | `jit` | 10,860 | **5.787×** | 5.916× | +374.70% | 393 / 384 / 363 | 0 / 0 | `brms_asymlaplace` 37.87×, `brms_zi_asymlaplace` 34.83×, `cm_lba2` 31.13× |
| Constant fold, LICM, CSE, store forward | `algebra` | 2,397 | **1.374×** | 1.361× | +32.43% | 222 / 130 / 64 | 12 / 0 | `aalto_poisson_hurdle` 284.46×, `ch12_m12_3` 110.70×, `aalto_poisson_simple` 72.29× |
| 64-element SIMD block loops | `block_loops` | 5,995 | **1.307×** | 1.308× | +12.90% | 176 / 136 / 61 | 1 / 0 | `radon_pooled` 7.99×, `logearn_logheight_male` 7.83×, `logearn_interaction` 7.59× |
| Stdlib density inlining | `inline_stdlib` | 1,170 | **1.182×** | 1.188× | +14.32% | 170 / 103 / 24 | 8 / 0 | `aalto_poisson_simple` 56.11×, `casestudies_scr_marginalized` 7.29×, `brms_binomial` 7.13× |
| Loop vectorization & stripmine | `vectorize_loops` | 3,560 | **1.175×** | 1.154× | +45.70% | 90 / 68 / 40 | 8 / 0 | `ch12_m12_4` 2,123.48×, `ch12_m12_5` 11.33×, `ch12_m12_7` 11.29× |
| Loop-data hoist & specialize | `loop_data_hoist` | 1,006 | **1.053×** | 1.046× | +10.26% | 117 / 25 / 4 | 3 / 0 | `Survey_model` 4.66×, `casestudies_scr_marginalized` 4.43×, `brms_zi_binomial` 2.76× |
| Fused GLM + gather kernels | `fused_glm` | 4,481 | **1.040×** | 1.039× | +3.43% | 33 / 26 / 12 | 10 / 3 | `gpcm_latent_reg_irt` 4.47×, `wells_dist100_model` 3.20×, `grsm_latent_reg_irt` 2.76× |
| Fold loop target terms | `fold_target_terms` | 1,223 | **1.034×** | 1.038× | +0.33% | 74 / 7 / 3 | 7 / 0 | `aalto_poisson_simple` 54.19×, `ch11_m_pois` 4.64×, `ch11_m11_9` 3.62× |
| Hoist loop-invariant division | `hoist_inv_div` | 311 | **1.032×** | 1.029× | +0.24% | 66 / 29 / 0 | 1 / 0 | `radon_pooled` 1.66×, `log10earn_height` 1.54×, `earn_height` 1.53× |
| Density rerolling & sum runs | `reroll_densities` | 2,283 | **1.027×** | 1.033× | +149.02% | 16 / 12 / 4 | 6 / 1 | `casestudies_scr_marginalized` 84.38×, `gpcm_latent_reg_irt` 10.94×, `dogs` 3.15× |
| Prep-time loop data tables | `loop_data_tables` | 2,814 | **1.026×** | 1.022× | +112.83% | 32 / 17 / 1 | 9 / 1 | `ctsem_ctsm_post4_100` 13.56×, `examplemodels_ms` 1.94×, `brms_cratio_cs` 1.77× |
| Small-matrix scalarization | `small_matrix` | 839 | **1.022×** | 1.020× | +3.03% | 24 / 14 / 5 | 3 / 0 | `bmgarch_bekk_arma` 3.36×, `casestudies_stanecon_joint_iv` 3.27×, `ctsem_ctsm` 2.27× |
| SROA small carried vectors | `sroa` | 2,209 | **1.013×** | 1.012× | +2.89% | 13 / 6 / 3 | 2 / 0 | `normal_mixture_k` 4.88×, `hbayesdm_prl_rp` 2.61×, `brms_acat` 2.19× |
| Repeated-row GLM collapse | `unique_rows` | 989 | **1.010×** | 1.011× | +0.05% | 7 / 3 / 1 | 1 / 0 | `nes_logit_model` 24.56×, `prophet` 1.36×, `brms_pois_fixed` 1.25× |
| AD tape rematerialization | `remat_tape` | 210 | **1.006×** | 1.007× | +2.18% | 23 / 3 / 0 | 3 / 0 | `examplemodels_cjs_cov_raneff` 1.28×, `examplemodels_ms` 1.24×, `irt_2pl` 1.24× |
| Partition data-select loops | `partition_selects` | 517 | **1.003×** | 1.004× | -0.04% | 5 / 2 / 1 | 3 / 0 | `aalto_bern` 3.00×, `Mt_model` 1.42×, `diamonds` 1.15× |
| Sparse data matrix-vector | `sparse_mv` | 164 | **1.002×** | 1.002× | +0.57% | 5 / 2 / 0 | 2 / 0 | `nn_rbm1bJ10` 1.77×, `irt_2pl` 1.24×, `diamonds` 1.13× |
| Selective runtime AVX2 dispatch | `avx2` | 514 | **1.001×** | 1.000× | -0.09% | 4 / 1 / 0 | 1 / 0 | `kronecker_gp` 1.21×, `brms_gp_matern32` 1.10×, `gp_fit_multi_output` 1.06× |
| Hoist unary ops past gather | `hoist_unary_gather` | 540 | **1.000×** | 1.000× | +0.05% | 6 / 1 / 0 | 5 / 0 | `ldaK2` 1.34×, `diamonds` 1.15×, `radon_variable_slope_noncentered` 1.09× |
| Row-panel L1 tiling | `row_panel` | 1,264 | **1.000×** | 1.000× | +0.94% | 4 / 0 / 0 | 2 / 0 | `diamonds` 1.16×, `nn_rbm1bJ100` 1.08×, `arK` 1.06× |

Sorted by `All-411 GM` descending. **`All-411 GM`** is the geometric mean of
`time_off / time_on` across all 411 corpus models (each model gets an equal
`1/411` vote). **`Fam GM`** is the same geometric mean after grouping related
model variants into 342 families. **`v3 Eff %`** is the family-deduplicated
total gradient-time increase when the pass is disabled, with each family
iteratively capped at ≤ 10% of total baseline weight (via
`tools/hillclimb/scorecard.py`), so heavy models count more than tiny ones
without a couple of giants dominating.

### Methodology & Caveats

- **Reproducing:** `python3 harnesses/ablate_roi.py <posteriordb> <out_dir> --bin build-rel/bench_grad --rounds 3` (each arm interleaves baseline and ablated evaluations round-by-round on the same binary, writing full raw per-model JSONL files under `<out_dir>`).
- **Leave-one-out interactions:** Passes interact rather than add independently. `jit` disables whole-model JIT while leaving microkernel JITs active; `inline_stdlib` exposes loops to `block_loops` and `fold_target_terms` (so models like `aalto_poisson_simple` show up in multiple arms); `vectorize_loops` and `reroll_densities` feed downstream `fused_glm` and `unique_rows` passes.
- **LOC accounting:** `Own LOC` counts each pass's own implementation lines (splitting sub-passes inside `stanlir_loop_tables.cpp`, `stanlir_pass_data.cpp`, and `stanlir_pass_loops.cpp`). The shared `libs/veclift/` compiler backend (`14,195` LOC) is reported separately rather than charged to `jit` or `block_loops`.
- **Non-speed goals & multi-threading:** `remat_tape` primarily reduces reverse-AD tape memory rather than warm latency; `loop_data_tables` trades preparation time and table memory for warm-gradient speed. Because `bench_grad` runs single-threaded (`outline_parfor = false`), multi-threaded `OP_PAR_FOR` 1T → 8T scaling is documented separately in [`within-chain-parallelism.md`](within-chain-parallelism.md).
