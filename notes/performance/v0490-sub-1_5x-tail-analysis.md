# Stanli v0.49.0 (`913f7263a`) Sub-1.5× (and Full Sub-2.0× Tail) Bottleneck Analysis

**Target Revision:** `origin/main` = `913f7263ab0228e36506a89e34fa32a13765226f` (Apple M3 Ultra 441-model corpus vs pinned CmdStan v2.40.0 `a170029c`, `output/corpus-performance/benchmark-summary.tsv`, 435 timed + 6 untimed; 4.73× median / 5.63× geomean gradient speedup).  
**Profiling Environment:** Clean Release build of `913f7263a` (matching `build-identity.json`: AppleClang 21 `-O3 -DNDEBUG`, `STANLI_ACCELERATE=ON`, `STANLI_ENABLE_JIT=ON`, `STANLI_THREADS=ON`, pinned `deps/stan` `caa57d6d` & `deps/math` `5263acd3`, `stanli-compile` `4ae5ea7489b1ce19`), paired against cached CmdStan v2.40.0 `gradbench` drivers on exact `benchmark-points.json.gz` points, plus macOS `sample` CPU stacks and `STANLI_JIT_STATS=1` / `STANLI_CPP_JIT_LIST=1` / `STANLI_CPP_JIT_DUMP_IR=1` dumps.

---

## 1. Executive Headline Finding

Across the **entire 441-model corpus** (435 timed + 5 untimed `1–4e-9` models + 1 non-finite):

- **Only 2 timed models** in `output/corpus-performance/benchmark-summary.tsv` are `< 1.5×` faster than default CmdStan v2.40.0 (`unwrap_circular_bessel` at `1.014×`, `dyn_segmented_threshold_reg` at `1.090×`).
- **0 models** in the 413-model `--O1` vectorized overlap (`output/corpus-performance-vectorized/`) are `< 1.5×` (note: the 17 new coverage-gap workloads are not yet in the older 415-model `--O1` baseline).
- **Measuring all 5 untimed `1–4e-9` models** directly on `913f7263a` against the cached CmdStan v2.40.0 `gradbench` drivers on `benchmark-points.json.gz` reveals **2 more `< 1.5×` models** — including **the single sub-1.0× model in the entire 441-model corpus**:
  1. **`laplace_ard_matern52_udf`**: **`0.810×`** (`354.33 µs` vs `286.88 µs`) — **slower than CmdStan** because `GeneralLikelihood` hardcodes `allow_native = false` (`laplace_marginal.cpp:1126,1517-1521`) and executes its entire inner Newton + Hessian + 3rd-order tangent IR in the **bytecode interpreter (`DirectEval`)**!
  2. **`dae_kinetics_alg_ss`**: **`1.236×`** (`2075.10 µs` vs `2565.44 µs`) — because `DaeSolve` (`dae.cpp:168-185`) never installs `use_fixed_length_ops()` or `fast_dense_solve`, AND `fixed_nvector.cpp:356-367` omits `FixedVaOps<1..4>`!
  3. **`ode_seir_timevarying_adjoint`**: **`1.852×`** (`2174.16 µs` vs `4027.30 µs`) — in the `1.5×–2.0×` tier.
  4. **`ode_poppk_mm_reduce_sum`**: **`1.965×`** (`3164.67 µs` vs `6219.25 µs`) — in the `1.5×–2.0×` tier (hits `VaxpyVectorArray_Serial` because `N=3` lacks `FixedVaOps<3>`).
  5. **`hmm_drive_1`**: **`5.250×`** (`30.86 µs` vs `162.01 µs`) — **not slow at all**; well above the corpus median once its `1.04e-09` tolerance gate is resolved.
- **`beeguts_guts_sd`** (the 6th untimed model, failed event 1972): **both Stanli and CmdStan fail** with `benchmark has no point with a finite density and gradient` (all 10 points in `benchmark-points.json.gz` AND `[0,0,0,0]` yield non-finite density in both engines; pure benchmark-point generation issue, not a Stanli perf/correctness bug).

To maximize architectural value beyond the 4 strict `< 1.5×` models, this report covers **all 4 `< 1.5×` models** in full depth AND **the entire remaining `1.5×–2.0×` tail (17 additional models: 15 timed + 2 untimed ODEs)** plus the two notable near-1.5× `--O1` models (`logistic_regression_rhs` `1.51×` O1, `brms_beta_binomial` `1.61×` O1 / `2.009×` default) — **25 models total**.

---

## 2. Complete Inventory of `< 1.5×` Models (+ Untimed & Full `< 2.0×` Tail)

### 2A. Every `< 1.5×` Model in the 441-Model Corpus (2 Timed + 2 Untimed = 4 Models)

Sorted ascending by gradient speedup vs CmdStan v2.40.0:

| # | Model | Category | Status in `913f7263a` | Params | Stanli (µs) | CmdStan (µs) | Grad Speedup | Total Speedup | Root-Cause Family |
|---:|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | `laplace_ard_matern52_udf` | `dense` | Untimed (`1.38e-9` pt 0) | 9 | **354.33** *(measured)* | **286.88** *(measured)* | **0.810×** | — | **F1: Laplace Custom-UDF Interpreter (`allow_native=false`) + Eigen BLAS** |
| 2 | `unwrap_circular_bessel` | `multilevel` | Timed | 18 | **13.85** | **13.81** | **1.014×** | 2.55× | **F2: Circular/Bessel (`von_mises_log_i0` unhoisted `If` + `Sin`/`Cos` cold pullback + duplicate `I0`)** |
| 3 | `dyn_segmented_threshold_reg` | `linear` | Timed | 8 | **8.36** | **9.04** | **1.090×** | 15.35× | **F3: Dynamic-Bound Loops (`block_loops=0`, `TapePushF64`, un-CSE'd dynamic index slices)** |
| 4 | `dae_kinetics_alg_ss` | `ode` | Untimed (`4.4e-9` pt 2) | 10 | **2075.10** *(measured)* | **2565.44** *(measured)* | **1.236×** | — | **F4: SUNDIALS DAE/ODE Small-N `N_Vector` (`dae.cpp` missing `fixed_nvector` + `fast_dense_solve`, `FixedVaOps` missing `N≤4`)** |

### 2B. Remaining Untimed Models (3 Models, ≥ 1.5× or Non-Finite)

| Model | Category | Status in `913f7263a` | Stanli (µs) | CmdStan (µs) | Measured Speedup | Note |
|---|---|---|---:|---:|---:|---|
| `ode_seir_timevarying_adjoint` | `ode` | Untimed (`1.33e-9` pt 5) | 2174.16 | 4027.30 | **1.852×** | **F4: SUNDIALS ODE Adjoint** (`Vaxpy_Serial` / `N_VScaleAddMulti_Serial`) |
| `ode_poppk_mm_reduce_sum` | `ode` | Untimed (`1.38e-9` pt 0) | 3164.67 | 6219.25 | **1.965×** | **F4: SUNDIALS ODE Small-N** (`N=3`, `VaxpyVectorArray_Serial` = 169 samples — missing `FixedVaOps<3>`) |
| `hmm_drive_1` | `sequential` | Untimed (`1.04e-9` pt 9) | 30.86 | 162.01 | **5.250×** | Fast (above corpus median); only untimed due to `1.04e-9` gate |
| `beeguts_guts_sd` | `ode` | Failed (event 1972) | N/A | N/A | N/A | Both Stanli & CmdStan fail: all 10 `benchmark-points` yield non-finite density |

### 2C. Complete `1.5× – 2.0×` Timed Tail (15 Models + 2 Near-1.5× `--O1` Models)

| # | Model | Category | Params | Stanli (µs) | CmdStan (µs) | Default Speedup | `--O1` Speedup | Total Speedup | Root-Cause Family |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 3 | `spectral_special_linalg` | `dense` | 79 | 66.53 | 101.05 | **1.533×** | — | 13.11× | **F7: Boost `hypergeometric_pFq` in `student_t_qf_bwd` (~80% shared)** |
| 4 | `spatial_car_sem_factors` | `dense` | 190 | 272.29 | 438.08 | **1.634×** | — | 1.86× | **F5: Unbatched `multi_normal_cholesky` loop (`120×` `18×18` `inv_L` via unblocked `trsm`)** |
| 5 | `stanguide_ode_adjoint` | `ode` | 5 | 149.39 | 265.52 | **1.758×** | 1.760× | 2.59× | **F4: SUNDIALS ODE Adjoint (`N=2`, `CVode` + `N_VLinearSum_Serial`)** |
| 6 | `ch12_m12_2` | `glm` | 6 | 0.70 | 1.24 | **1.771×** | 1.780× | 52.82× | **F6: `lbeta` / `digamma` + tiny `N=10` `pow`** |
| 7 | `comp_dirichlet_mult_csr` | `glm` | 179 | 75.06 | 134.33 | **1.787×** | — | 2.70× | **F6: `Lbeta` `kMayThrow` blocks `kForBlock` -> scalar `digamma` + `lbeta` (~70% time)** |
| 8 | `aalto_bern` | `other` | 1 | 0.06 | 0.11 | **1.794×** | 1.770× | 166.54× | **F9: Sub-100ns 1-param trivial call-floor** |
| 9 | `laplace_gp_poisson` | `dense` | 3 | 144.44 | 263.58 | **1.830×** | — | 6.69× | **F1: Laplace Eigen `gebp_kernel` / `LLT` / `triangular_solve` (unaccelerated)** |
| 10 | `aalto_binom` | `other` | 1 | 0.06 | 0.10 | **1.857×** | 1.880× | 147.02× | **F9: Sub-100ns 1-param trivial call-floor** |
| 11 | `examplemodels_ssm` | `sequential` | 28 | 0.50 | 0.92 | **1.863×** | 1.900× | 23.44× | **F9: Tiny `T=25` scalar recurrence (500ns)** |
| 12 | `Rate_1_model` | `other` | 1 | 0.06 | 0.11 | **1.865×** | 1.910× | 162.91× | **F9: Sub-100ns 1-param trivial call-floor** |
| 13 | `wells_dae_c_model` | `glm` | 5 | 10.60 | 19.83 | **1.885×** | 1.870× | 13.89× | **F8: `bernoulli_logit_glm` (`bernoulli_block_fused` ~98% time)** |
| 14 | `Rate_4_model` | `other` | 2 | 0.09 | 0.17 | **1.954×** | 1.890× | 133.67× | **F9: Sub-100ns 2-param trivial call-floor** |
| 15 | `ode_seir_seasonal_bdf` | `ode` | 9 | 4406.62 | 8639.43 | **1.959×** | — | 1.98× | **F4: SUNDIALS BDF (`N=16`, `fast_dense_solve` + `FixedVaOps<16>` + `cv_rhs_sens`)** |
| 16 | `wells_dist100_model` | `glm` | 2 | 9.02 | 17.60 | **1.968×** | 1.980× | 20.30× | **F8: `bernoulli_logit_glm` (`bernoulli_block_k1_fused`)** |
| 17 | `wells_dae_inter_model` | `glm` | 7 | 11.11 | 21.89 | **1.981×** | 1.950× | 16.33× | **F8: `bernoulli_logit_glm` (`bernoulli_block_fused<6>`)** |
| *O1* | `logistic_regression_rhs` | `glm` | 3075 | ~285 | ~830 / ~430 | 2.913× | **1.510×** | 2.19× (O1) | **F8: Large-`K` (`K=1536`) `fused_glm_fwd` + `pair_columns<8>`** |
| *O1* | `brms_beta_binomial` | `glm` | 3 | 2.89 | 5.81 | 2.009× | **1.610×** | 65.37× | **F6: `Lbeta` `kMayThrow` blocks `kForBlock` -> scalar `digamma` + `lbeta` (92% time)** |

---

## 3. `--paths` & JIT IR Telemetry Matrix (All 25 Models)

Collected with `stanli_check --paths` and `STANLI_JIT_STATS=1 bench_grad ... 1` on `913f7263a` (`a64-neon/W2`). Every single model compiled with **`fallback_ops = 0`** and **`env_spills = 0`** in the main model function — **except** `laplace_ard_matern52_udf`'s inner `GeneralLikelihood` programs, which bypassed `JitRunner` entirely (`allow_native = false`)!

| Model | `ops` | `native_ops` | `fallback_ops` | `kernel_calls` | `block_loops` | `unrolled_loops` | `code_bytes` | Callbacks / Sub-programs | `direct_rk` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`laplace_ard_matern52_udf`** | 434 | 157 | 0 *(main)* / **INTERP (ll)** | 8 | 1 | 3 | 4,472 | +1 JIT cb (`K_lmn`, 4,956 B); **3 INTERP progs (`primal`, `jvp`, `h2`)** | 0 |
| **`unwrap_circular_bessel`** | 1,532 | 621 | 0 | 14 | 6 *(checks only; main `von_mises` loop = scalar `law=4`)* | 5 | 17,568 | — | 0 |
| **`dyn_segmented_threshold_reg`** | 1,881 | 605 | 0 | 4 | **0** | 2 | 24,256 | — | 0 |
| **`dae_kinetics_alg_ss`** | 2,307 | 687 | 0 | 28 | 2 | 2 | 34,800 | +3 JIT cbs (DAE res 1,228 B + 2 alg solvers 2,632/2,648 B) | 0 |
| `ode_seir_timevarying_adjoint` | 4,719 | 1,479 | 0 | 10 | 2 | 0 | 43,008 | +1 JIT cb (2,976 B) | 0 |
| `ode_poppk_mm_reduce_sum` | 1,027 | 355 | 0 | 16 | 2 | 4 | 15,272 | +1 JIT cb (1,168 B) + 4 `reduce_sum` shard fns (7,024 B ea) | 0 |
| `hmm_drive_1` | 1,322 | 356 | 0 | 12 | 0 | 2 | 13,048 | — | 0 |
| `beeguts_guts_sd` | 3,160 | 826 | 0 | 29 | 12 | 2 | 75,032 | +1 JIT cb; `ode 6 (6 program, 6 direct RK)` | 6 |
| `spectral_special_linalg` | 4,040 | 1,995 | 0 | 82 | 7 | 3 | 45,680 | — | 0 |
| `spatial_car_sem_factors` | 2,003 | 658 | 0 | 37 | 8 | 5 | 36,016 | — | 0 |
| `stanguide_ode_adjoint` | 393 | 189 | 0 | 4 | 0 | 7 | 5,968 | +1 JIT cb | 0 |
| `ch12_m12_2` | 816 | 274 | 0 | 8 | 2 | 4 | 14,832 | — | 0 |
| `comp_dirichlet_mult_csr` | 1,587 | 433 | 0 | 29 | 9 *(inner DM loop = scalar `law=4`)* | 0 | 20,480 | — | 0 |
| `aalto_bern` | 339 | 31 | 0 | 2 | 0 | 0 | 2,184 | — | 0 |
| `laplace_gp_poisson` | 314 | 69 | 0 | 6 | 0 | 0 | 2,760 | +1 JIT cb (`K_fun`) | 0 |
| `aalto_binom` | 252 | 28 | 0 | 2 | 0 | 0 | 1,888 | — | 0 |
| `examplemodels_ssm` | 521 | 262 | 0 | 11 | 6 | 0 | 10,752 | — | 0 |
| `Rate_1_model` | 252 | 27 | 0 | 2 | 0 | 0 | 1,880 | — | 0 |
| `wells_dae_c_model` | 20 | 11 | 0 | 2 | 0 | 0 | 828 | — | 0 |
| `Rate_4_model` | 380 | 54 | 0 | 4 | 0 | 0 | 3,544 | — | 0 |
| `ode_seir_seasonal_bdf` | 11,504 | 3,530 | 0 | 20 | 0 | 2 | 100,136 | +1 JIT cb (4,040 B); `ode 1 (1 program, 1 direct RK)` | 1 |
| `wells_dist100_model` | 20 | 11 | 0 | 2 | 0 | 0 | 644 | — | 0 |
| `wells_dae_inter_model` | 20 | 11 | 0 | 2 | 0 | 0 | 876 | — | 0 |
| `logistic_regression_rhs` | 604 | 157 | 0 | 22 | 4 | 0 | 12,768 | — | 0 |
| `brms_beta_binomial` | 554 | 135 | 0 | 6 | 2 *(checks only; main `lbeta`/`digamma` loop = scalar `law=4`)* | 0 | 5,280 | — | 0 |

---

## 4. Root-Cause Bottleneck Families (Deep Technical Diagnosis & Ranked Fixes)

All proposed optimizations below have been **explicitly cross-checked against [`notes/performance/failed-experiments.md`](failed-experiments.md) (at `913f7263a`)** so no previously rejected experiment is repeated.

---

### Family F1: Laplace Marginal — Custom-UDF Interpreter (`allow_native = false`) + Unaccelerated Eigen Linear Algebra

- **Models Affected:**
  - `laplace_ard_matern52_udf`: **`0.810×`** (`354.33 µs` vs `286.88 µs`) — **the ONLY sub-1.0× model in the 441-model corpus**
  - `laplace_gp_poisson`: **`1.830×`** (`144.44 µs` vs `263.58 µs`)
- **CPU Profile Evidence (macOS `sample`):**
  - `laplace_ard_matern52_udf` (Stanli):
    - `DirectEval::exec_op` (142) + `exec_binary_op` (50) + `exec_adj_accum_fast` (37) + `run_direct_function` (33) + `ColdCtx::exec_kernel_cold` (26) + `ColdCtx::bind_kernel_views` (25) + `exec_unary_op` (21) + `vm_adj_bin_gen` (16) = **~65–70% of total CPU time spent in the StanLIR bytecode interpreter!**
    - `Eigen::internal::gebp_kernel` (36) + `_platform_memset` (28) + `_xzm_free` (16) + `_platform_memmove` (14) = **~20% in Eigen dense math & per-step buffer churn**.
  - `laplace_gp_poisson` (Stanli, builtin Poisson likelihood):
    - `Eigen::internal::gebp_kernel` (237) + `factorize_one` (55) + `Eigen::triangular_solve_matrix` (41 + 33) + `Eigen::LLT::compute` (38) + `_platform_memset` (30) + `Eigen::gemv` (26) = **>80% in raw Eigen BLAS/LAPACK** (not Accelerate / veclift BLAS).
- **Exact Root Causes (`file:line`):**
  1. **`runtime/kernels/laplace_marginal.cpp:1124-1133` & `1513-1521`**: `GeneralLikelihood` and `ensure_ll_runners` hardcode **`allow_native = false`** when creating `StanLirRunner` for `progs.primal`, `progs.jvp`, and `progs.h2`! Every Newton iteration (`value_and_grad`), every block-Hessian JVP sweep (`neg_hessian_blocks`, `block_size=2` runs `jvp` twice per Newton step), and every 3rd-order implicit-diff sweep (`contract_s2_and_arg_hess`, `h2` twice) runs interpreted via `DirectEval`.
  2. **`runtime/kernels/laplace_marginal.cpp:1166-1275`**: Every call to `value_and_grad` / `neg_hessian_blocks` / `contract_s2_and_arg_hess` reallocates or zero-fills `primal_in_`, `primal_grad_`, `jvp_in_`, `jvp_grad_`, `h2_in_`, `h2_grad_`, and rebuilds `Eigen::SparseMatrix<double> W_block` via `setFromTriplets` (`laplace_marginal.cpp:1229`) on every Newton step even though the block-diagonal sparsity structure is invariant across all iterations.
  3. **`runtime/kernels/laplace_marginal.cpp:85-98, 228-355, 438-448, 711-785`**: All Cholesky (`Eigen::LLT`), triangular solves (`triangularView().solve`), and matrix products (`B.noalias() += ...`, `W_r * K`) bypass Stanli's Accelerate / `jit_blas` (`potrf_lower`, `trsm`, `gemm`, `syrk`), running single-threaded unaccelerated Eigen kernels instead.
- **Concrete, General Optimization:**
  1. **Enable JIT (`allow_native = true`) for `LaplaceGeneralPrograms` (`primal`, `jvp`, `h2`)** in `laplace_marginal.cpp:1124-1133, 1513-1521` when `!has_dyn_` (and ensure `JitRunner::compile` runs once per `LaplaceState`, reusing cached JIT code across all Newton/HMC calls).
  2. **Route `laplace_marginal.cpp` Cholesky/TRSM/GEMM/SYRK through `dense_blas` / Accelerate (`jit_blas`)** and reuse pre-allocated dense block-diagonal storage (or in-place sparse value array) instead of `W_block.setFromTriplets` per Newton step.
- **Cross-check vs `failed-experiments.md`:** Zero conflicts (no prior failed Laplace JIT or Laplace BLAS experiments exist).
- **Estimated Speedup Potential:**
  - `laplace_ard_matern52_udf`: **2.5× – 3.5× faster** (`0.81×` -> **`2.0× – 2.8×`** vs CmdStan, eliminating the sole `< 1.0×` model in the entire corpus!).
  - `laplace_gp_poisson`: **1.4× – 1.8× faster** (`1.83×` -> **`2.6× – 3.3×`** vs CmdStan).

---

### Family F2: Circular & Bessel Math (`von_mises_lpdf` / `log_modified_bessel_first_kind` / `Sin` & `Cos` Pullbacks)

- **Models Affected:**
  - `unwrap_circular_bessel`: **`1.014×`** (`13.85 µs` vs `13.81 µs`, total `2.55×`, `N = 120`, `G = 6`)
  - Any model using `von_mises_lpdf`, `log_modified_bessel_first_kind`, or heavy `sin`/`cos` reverse AD.
- **CPU Profile Evidence (macOS `sample`):**
  - Stanli top of stack (`unwrap_circular_bessel`):
    - `stanli::ir::unary_pullback` (62) + `h_unary_pb_of<-1>` (25) = **87 samples (~30% of runtime)** in cold C++ pullback switch dispatch!
    - `stan::math::log_modified_bessel_first_kind` (51) + `log_modified_bessel_first_kind_2bwd` (24) + `log` (26) + `log1p` (16) = **117 samples (~40% of runtime)** in Bessel + Horner polynomial!
    - JIT code (40 samples) + `cos` (12) = ~18%.
- **Exact Root Causes (`file:line`):**
  1. **Un-hoisted group-indexed `von_mises_log_i0(kappa[grp[n]])` (`120×` instead of `6×`!)**:
     - `runtime/stdlib/scalar/von_mises_lpdf.stanfunctions:41` calls `von_mises_log_i0(kappa)` (`runtime/stdlib/common/log_i0_minus_z.stanfunctions:44-49`), which branches `if (kappa >= 7.75) return log_i0_minus_z(kappa); else return log_modified_bessel_first_kind(0, kappa);`.
     - Because of the inner `If` (and `CallKernel`), **`pass_detail::memo_distinct_loop_ops` (`runtime/src/stanlir_pass_algebra.cpp:3021`) CANNOT hoist it** (it only matches unconditional single pure Unary/Binary ops). Consequently, `unwrap_circular_bessel` evaluates the 22-term Horner polynomial + 2 `log`s (or `log_modified_bessel_first_kind`) AND its 22-op taped reverse chain **120 times per gradient instead of 6 times (`G = 6`)** — a **20× redundancy**!
     - Furthermore, the inner `If` prevents the main `1:120` `von_mises_lpdf` loop (`op 1269`, `law=4`) from entering `plan_block_loop` (`kForChunkReduce`), forcing taped reverse AD (`op 1467`, `law=5`) and scalar `cos`/`sin`.
  2. **`UnaryOp::Sin` & `UnaryOp::Cos` missing from inline JIT pullbacks (`87` samples = ~30% of runtime!)**:
     - `runtime/src/jit_veclift_pullbacks.hpp:189-195` (`has_inline_unary_pullback`) and `runtime/src/jit_veclift_ops.cpp:1300-1350` (`has_unary_pullback_into` / `unary_pullback_into`) omit **`UnaryOp::Sin` and `UnaryOp::Cos`**!
     - Every `sin`/`cos` backward in `von_mises_lpdf` (366 scalar trig pullbacks per gradient!) calls the out-of-line C++ helper `h_unary_pb_of<-1> -> stanli::ir::unary_pullback`.
  3. **Duplicate `I_0(z)` evaluation in `log_modified_bessel_first_kind_2bwd`**:
     - `runtime/kernels/scalar_binary.cpp:890, 898` calls `log_bessel_i0_deriv(z)` (`runtime/include/stanli/adjoint_rules.hpp:271-278`), which for `z < 7.75` computes `std::exp(cold_log_modified_bessel_first_kind(1.0, z) - cold_log_modified_bessel_first_kind(0.0, z))` — **recomputing `log I_0(z)` from scratch even though forward already saved `ctx.out.data[i] = log I_0(z)`!**
- **Concrete, General Optimizations:**
  1. **Add inline scalar/vector JIT pullbacks for `UnaryOp::Sin` (`a + s * cos(x)`) and `UnaryOp::Cos` (`a - s * sin(x)`)** in `jit_veclift_pullbacks.hpp:189` / `jit_veclift_ops.cpp:1300` (using `call_nomem` to `cos`/`sin` or fused `sincos`). Immediately eliminates ~30% of `unwrap_circular_bessel` runtime and speeds up all trig-heavy models.
  2. **Extend `memo_distinct_loop_ops` (`stanlir_pass_algebra.cpp:3021`) to hoist pure single-argument `CallKernel`s (such as `log_modified_bessel_first_kind(0, x)`) AND/OR pure single-input `If` value cones / `@vjp` `von_mises_log_i0` calls** over low-cardinality group-indexed inputs (`M * 2 <= N`, here `G = 6`, `N = 120`). Once `von_mises_log_i0(kappa[g])` is hoisted out of the `1:120` loop:
     - Bessel/Horner work drops **20×** (`120 -> 6`), AND
     - The remaining `1:120` `von_mises_lpdf` loop has **zero `If` branches**, so it becomes a **`kForBlock | kForChunkReduce` SIMD loop** with zero reverse tape!
  3. **Reuse forward output `ctx.out.data[i]` in `log_modified_bessel_first_kind_2bwd`** (`scalar_binary.cpp:890-898`, `adjoint_rules.hpp:274`) so `z < 7.75` computes only `log I_1(z) - y` instead of both `log I_1(z)` and `log I_0(z)`.
- **Cross-check vs `failed-experiments.md`:**
  - Checked `dlm_log_det2`/`dlm_log_det3` `@vjp` (`2026-12-31`, `17c8695a5`): rejected because `@vjp` inside a hot loop added call/tape overhead only to save 2 scalar `log`s. Here, hoisting `von_mises_log_i0` moves it **OUT of the `N=120` loop** so it runs only `G=6` times (and removes a 22-term Horner/Bessel branch + reverse tape from the `N=120` loop!).
  - Checked `pass_unswitch_loops` `hoist_shared_select_round` (`2026-12-31`, `b4697404c`): unrelated (that cloned straight-line ops between `Select`s).
- **Estimated Speedup Potential:**
  - `unwrap_circular_bessel`: **2.5× – 4.0× faster** (`1.014×` -> **`2.5× – 4.0×`** vs CmdStan!).

---

### Family F3: Parameter-Dependent Dynamic-Bound Loops & Dynamic Container Materialization

- **Models Affected:**
  - `dyn_segmented_threshold_reg`: **`1.090×`** (`8.36 µs` vs `9.04 µs`, total `15.35×`, `N = 300`, `P = 4`)
  - Any model using runtime/parameter-dependent subsetting `X[keep[1:nk]]`, `y[keep[1:nk]]` inside `if (nk > 0)` (changepoint/regime-switching/censored/masked regressions).
- **CPU Profile Evidence (macOS `sample` & `STANLI_CPP_JIT_DUMP_IR=1`):**
  - Stanli spends **100% of runtime inside JIT-compiled scalar loops** (`code_bytes = 24,256 B`, `5,105` veclift IR lines, **`block_loops = 0`**).
  - Note: we explicitly verified `keep_hi[300]` / `keep_lo[300]` `Insert` ops (`op 1291`, `op 1297`) **ARE aliased in-place** inside `op 1301` (only copied once at loop entry, `L612`/`L619`). The real time sink is the **~10 separate unvectorized scalar dynamic loops** after partitioning:
    - In `if (nlo > 0)`:
      1. `op 1339`: dynamic `For(0..nlo-1)` materializes `keep_lo[1:nlo]` into dynamic array `122` (`Extract -> F64ToI32 -> bounds check -> DynStore`).
      2. `op 1395`: **second** dynamic `For(0..nlo-1)` re-reads `keep_lo[1:nlo]` with duplicate `F64ToI32` + bounds checks to materialize `y[keep_lo[1:nlo]]` into dynamic array `255`.
      3. `op 1440`: **third** dynamic `For(0..nlo-1)` computes scalar `mu_lo = alpha + X[row]*beta` + scalar `normal_lpdf` with **3 per-trip `Reject` checks** and **`op 1438 TapePushF64` (2 doubles/trip)**, accumulating a loop-carried sum (`n_out = 1`).
      4. **Fourth** dynamic taped reverse `For(nlo-1..0)` loop (`TapePopF64` + 4× scalar `X` loads + scalar adjoint updates).
    - In `if (nk > 0)`: **5 more** separate dynamic loops (materializing `z_hi`, slicing `keep_hi` **3 separate times**, scalar `mu_hi` + `normal_lpdf` + `TapePushF64`, plus taped reverse `For`).
- **Exact Root Causes (`file:line`):**
  1. **`runtime/src/stanlir_block_plan.cpp:1470-1472` & `runtime/src/stanlir_pass_loops.cpp:3539-3544`**: Dynamic-bound `normal_lpdf(y[keep[1:n]] | mu, sigma)` is lowered as a loop-carried sum (`op.n_out == 1`) with `TargetAdd` outside the loop, rather than an in-loop `TargetAdd` (`op.n_out == 0`) marked `kForBlock`. Because `op.n_out != 0`, **`plan_block_loop` (`stanlir_block_plan.cpp:1471`) rejects it** — even though `plan_block_loop` ALREADY supports `OpKind::DynLoad` (`stanlir_block_plan.cpp:562-575`)!
  2. **No in-loop forward+backward AD fusion for dynamic-bound `TargetAdd` loops (`stanlir_ad.cpp`)**: Because `op 1440` wasn't `kForBlock`, AD pushes `TapePushF64` per observation and emits a separate reverse-order loop re-reading `X` and `keep_*` from memory.
  3. **Duplicate dynamic slice/gather materializations (`keep_lo[1:nlo]` sliced 2×, `keep_hi[1:nk]` sliced 3×)**: Dynamic slice expressions `keep_lo[1:nlo]` in `X[keep_lo[1:nlo]]` and `y[keep_lo[1:nlo]]` are lowered into independent dynamic `For` loops instead of being CSE'd (or fused directly into the `normal_lpdf` consumer loop, avoiding all 5 intermediate `DynAlloc`/`DynStore` materialization loops!).
- **Concrete, General Optimizations:**
  1. **Lower dynamic-length `normal_lpdf` (and other stdlib densities with dynamic `N`) to in-loop `TargetAdd` (`n_out = 0`) + `kForBlock` (`plan_block_loop` already handles `DynLoad`!)**: Eliminates `TapePushF64`, eliminates the separate reverse loop, hoists the `sigma > 0` check out of the loop, and unlocks 64-lane NEON SIMD on dynamic-bound density loops (`0..nlo-1` and `0..nk-1`).
  2. **CSE / fuse dynamic slice-gather producers (`keep[1:nk]` and `y[keep[1:nk]]` / `z[keep[1:nk]]`) into the consuming dynamic `For` loop**: Cuts the number of dynamic loops in `dyn_segmented_threshold_reg` from **10 -> 3** (1 partition loop + 2 fused SIMD `kForBlock` density loops) and eliminates redundant `F64ToI32` + bounds checks.
- **Cross-check vs `failed-experiments.md`:** Zero conflicts (note: `2026-09-22` identity slice alias was about full-range static `SLICE` adjoint regrouping; dynamic-index gather CSE on immutable data/int index arrays has zero adjoints).
- **Estimated Speedup Potential:**
  - `dyn_segmented_threshold_reg`: **2.5× – 4.0× faster** (`1.090×` -> **`2.7× – 4.4×`** vs CmdStan!).

---

### Family F4: SUNDIALS DAE & ODE Small-N `N_Vector` / Dense Solve Gaps

- **Models Affected (5 models across `< 1.5×` and `1.5×–2.0×`!):**
  - `dae_kinetics_alg_ss`: **`1.236×`** (`2075.10 µs` vs `2565.44 µs`, `N = 3` states) — **`< 1.5×`!**
  - `stanguide_ode_adjoint`: **`1.758×`** (`149.39 µs` vs `265.52 µs`, `N = 2` states)
  - `ode_seir_timevarying_adjoint`: **`1.852×`** (`2174.16 µs` vs `4027.30 µs`, `N = 5` states, `P = 11`)
  - `ode_seir_seasonal_bdf`: **`1.959×`** (`4406.62 µs` vs `8639.43 µs`, `N = 16` states)
  - `ode_poppk_mm_reduce_sum`: **`1.965×`** (`3164.67 µs` vs `6219.25 µs`, `N = 3` states)
- **CPU Profile Evidence (macOS `sample`):**
  - `dae_kinetics_alg_ss` (`N = 3`):
    - `N_VLinearSum_Serial` (206) + `N_VScale_Serial` (84) + `N_VLinearSumVectorArray` (37) + `N_VLinearCombinationVectorArray` (34) + `N_VWrmsNorm_Serial` (21) + `N_VGetArrayPointer*` (36) + `N_VConst_Serial` (10) = **428 samples (~65% of runtime!)** in generic SUNDIALS serial `N_Vector`!
    - `SUNDlsMat_denseGETRS` (59) + `idaLsSolve` (18) = **77 samples (~12%)** in unspecialized SUNDIALS dense LU solve!
  - `ode_poppk_mm_reduce_sum` (`N = 3`):
    - `VaxpyVectorArray_Serial` (169) + `N_VLinearSum_Serial` (50) + `N_VScaleAddMultiVectorArray_Serial` (33) + `N_VLinearSumVectorArray*` (59) + `N_VScale_Serial` (22) = **333 samples (~65% of runtime!)** in generic serial vector-array ops!
  - `stanguide_ode_adjoint` (`N = 2`) & `ode_seir_timevarying_adjoint` (`N = 5`):
    - `CVode` (191 / 94) + `N_VLinearSum_Serial` (104 / 28) + `Vaxpy_Serial` (76) + `N_VScaleAddMulti_Serial` (20 / 52).
  - `ode_seir_seasonal_bdf` (`N = 16`):
    - `fast_dense_solve` (149) + `FixedVaOps<16>::linearsum_va` (103) + `DirectCvodesCallbacks::cv_rhs_sens` (82) + `FixedVaOps<16>::linearcomb_va` (34) + `scaleaddmulti_va` (32) — already on `FixedVaOps<16>` + `fast_dense_solve`, near the SUNDIALS algorithmic ceiling.
- **Exact Root Causes (`file:line`):**
  1. **`runtime/kernels/dae.cpp:168-192`**: `DaeSolve::run` allocates `N_VNew_Serial(n)` and `SUNLinSol_Dense(...)` and **NEVER calls `use_fixed_length_ops()`** on `nv_yy`, `nv_yp`, `nv_yys[i]`, `nv_yps[i]` AND **NEVER wraps `cache_.LS` with `solver_detail::make_fast_dense_solver` (`fast_dense_solve`)** — even though both optimizations already exist in `fixed_nvector.cpp` and `solver_common.hpp:366-459` for CVODES!
  2. **`runtime/kernels/fixed_nvector.cpp:355-370`**: `use_fixed_length_ops(N_Vector v)` installs `FixedVaOps<N>::install(v)` ONLY for **`case 5..16`**, completely skipping **`case 1..4`**!
     ```cpp
     case 3:
       stanli_fixed_nvector_install_3(v);  // <-- FixedVaOps<3>::install(v) MISSING!
     case 4:
       stanli_fixed_nvector_install_4(v);  // <-- FixedVaOps<4>::install(v) MISSING!
     ```
     That single omission causes `ode_poppk_mm_reduce_sum` (`N=3`) and `dae_kinetics_alg_ss` (`N=3`) to hit SUNDIALS's generic `VaxpyVectorArray_Serial` / `N_VLinearSumVectorArray_Serial` / `N_VScaleAddMultiVectorArray_Serial`!
  3. **`runtime/kernels/fixed_nvector_body.h:34-39` & `ode_adjoint.cpp:502-507`**: `fixed_nvector_body.h` calls `N_VEnableFusedOps_Serial(v, SUNTRUE)` on `proto`, and `ode_adjoint.cpp` calls `use_fixed_length_ops(v)` on `y`/`yB`/`qB` — yet `ode_adjoint` still hits `N_VLinearSum_Serial` / `Vaxpy_Serial` / `N_VScaleAddMulti_Serial` because `CVode` internally clones `N_Vector`s (whose `nvclone` copies `ops` only if `proto` overrode `nvclone` with `STANLI_FIXED_INSTALL`, or for `qB` of length `P = 11` / `1` whose fused ops still dispatch to `Vaxpy_Serial`) and `fixed_nvector.cpp` does not override `nvscaleaddmulti` / `nvlinearsum` with NEON-unrolled `N=2..5` loops.
- **Concrete, General Optimizations:**
  1. **Install `use_fixed_length_ops()` + `make_fast_dense_solver()` in `DaeSolve::run` (`runtime/kernels/dae.cpp:168-192`)** — ~15 lines reusing existing `fixed_nvector.hpp` + `solver_common.hpp`!
  2. **Install `FixedVaOps<1..4>::install(v)` in `runtime/kernels/fixed_nvector.cpp:355-368`** (plus fused `VaxpyVectorArray` / `N_VScaleAddMulti_Serial` specializations for `N <= 16`)! Immediately accelerates EVERY small-state (`N ≤ 4`) ODE and DAE model (`dae_kinetics_alg_ss`, `ode_poppk_mm_reduce_sum`, `stanguide_ode_adjoint`, etc.).
  3. **Verify `nvclone` preserves fixed ops + NEON-vectorize `fast_dense_solve` (`solver_common.hpp:366`) for `N=8..16`** (helps `ode_seir_seasonal_bdf`).
- **Cross-check vs `failed-experiments.md`:** Zero conflicts (no prior failed SUNDIALS/DAE/fixed_nvector experiments).
- **Estimated Speedup Potential:**
  - `dae_kinetics_alg_ss`: **1.5× – 2.2× faster** (`1.236×` -> **`1.9× – 2.7×`** vs CmdStan!).
  - `ode_poppk_mm_reduce_sum`: **1.3× – 1.7× faster** (`1.965×` -> **`2.5× – 3.3×`** vs CmdStan!).
  - `stanguide_ode_adjoint` & `ode_seir_timevarying_adjoint`: **1.15× – 1.35× faster** (`1.76×/1.85×` -> **`2.1× – 2.5×`**).

---

### Family F5: Unbatched `multi_normal_cholesky` Loop (`N` Redundant `O(P³)` Cholesky Inversions)

- **Models Affected:**
  - `spatial_car_sem_factors`: **`1.634×`** (`272.29 µs` vs `438.08 µs`, total `1.86×`; `N_sem = 120`, `P_sem = 18`)
  - Any Stan model writing `for (n in 1:N) y[n] ~ multi_normal_cholesky(mu[g[n]], L);` with a loop-invariant `L`.
- **CPU Profile Evidence (macOS `sample`):**
  - `veclift::blas::unblocked::trsm` (167) + `trsm_left_tile<1>` (115) + `trsm_scale_row<8>` (84) + `mnc_fwd` (100) = **466 samples (~75% of total runtime!!)**
  - `Eigen::gebp_kernel` (47) + `log` (35) + `Eigen::triangular_solve_matrix` (26) + `ldlt_inplace` (25) = ~20% (`log_determinant_spd` + `quad_form` on `80×80` CAR matrix).
- **Exact Root Causes (`file:line`):**
  - Look at `spatial_car_sem_factors.stan:55-57`:
    ```stan
    for (n in 1:N_sem) {
      y_sem[n] ~ multi_normal_cholesky(mu_g[g_sem[n]], L_Sigma);
    }
    ```
  - `runtime/kernels/matrix_mvn.cpp:30-33, 573-623`: `mnc_direct_fwd` handles **only a single vector `(y, mu)`**. When `L_Sigma` (`18×18`) is active (`mask & 4`), lines `607-611` run:
    ```cpp
    inv_L.setIdentity();
    dense_blas::portable::trsm(true, true, false, false, n, n, 1.0, Lp, n, inv_L.data(), n);
    ```
    **It inverts the `18 × 18` matrix `L_Sigma` (`O(P³)` full triangular solve) 120 SEPARATE TIMES per gradient** — once per observation — via `veclift::blas::unblocked::trsm`, and computes `sum(log(diag(L)))` 120 times and writes 120 separate `18 × 18` scratch adjoint blocks!
  - Meanwhile, Stanli ALREADY HAS `runtime/stdlib/matrix/multi_normal_cholesky.stanfunctions` for array `y` / `mu` which factors/inverts `L` ONCE and solves all `N` right-hand sides as a single `P × N` matrix `TRSM` — **but Stanli's loop-reroll / density-batching pass does NOT lift `for (n in 1:N) y[n] ~ multi_normal_cholesky(mu_expr(n), L)` into the batched array form!**
- **Concrete, General Optimization:**
  1. **Lift `for (n in 1:N) target += multi_normal_cholesky_lpdf(y[n] | mu_n, L)` (and `multi_normal_lpdf`) with loop-invariant `L`/`Sigma` into a single batched `multi_normal_cholesky_lpdf` call** (collecting `Y - Mu` into a `P × N` matrix, doing **1** `trsm(P, N)` for `H = L⁻¹ (Y - Mu)`, **1** `trsm(P, N)` for `S = L⁻ᵀ H`, **1** `trsm(P, P)` for `inv_L` (or `S * Hᵀ - N * inv_Lᵀ`), and **1** `sum(log(diag(L)))`)!
  2. This eliminates **119 of 120 `18×18` matrix inversions** (`~115k` wasted unblocked-TRSM flops + 119 `sum_log_diag` + 119 scratch writes)!
- **Cross-check vs `failed-experiments.md`:** Zero conflicts (no prior failed MVN batching experiments).
- **Estimated Speedup Potential:**
  - `spatial_car_sem_factors`: **2.5× – 3.5× faster** (`1.634×` -> **`4.1× – 5.7×`** vs CmdStan!).

---

### Family F6: `Lbeta` `kMayThrow` Blocking `kForBlock` SIMD on `beta_binomial` & `dirichlet_multinomial`

- **Models Affected:**
  - `comp_dirichlet_mult_csr`: **`1.787×`** (`75.06 µs` vs `134.33 µs`; `N = 80`, `K = 24`)
  - `ch12_m12_2`: **`1.771×`** (`0.70 µs` vs `1.24 µs`; `N = 10`, `neg_binomial_2`)
  - `brms_beta_binomial`: **`2.009×` default / `1.610×` `--O1`** (`2.89 µs` vs `5.81 µs`; `N = 40`)
- **CPU Profile Evidence (macOS `sample`):**
  - `brms_beta_binomial`: **`pure_u<UnaryOp::Digamma>` (340) + `lbeta_unchecked_scalar_fn` (301) = 641 samples (~92% of total runtime!!)**
  - `comp_dirichlet_mult_csr`: **`lbeta_unchecked_scalar_fn` (242) + `pure_u<UnaryOp::Digamma>` (85) = 327 samples (~70% of total runtime!!)** (Note: `csr_matrix_times_vector` isn't even in the top 8!)
  - `ch12_m12_2`: `block_lbeta` (113) + `block_log` (58) + `pow` (56) + `block_digamma` (38) — already uses `block_lbeta`/`block_digamma`, just tiny `N=10`!
- **Exact Root Causes (`file:line`):**
  1. **`runtime/src/stanlir_block_plan.cpp:501-505` + `runtime/include/stanli/stanlir_ops.hpp:71, 250`**:
     - `BinaryOp::Lbeta` has `kMayThrow` (`fl = 2`) set in the lowered IR of `beta_binomial_lpmf` (`op 477` in `brms_beta_binomial`) and `dirichlet_multinomial_lpmf` (`op 1245` in `comp_dirichlet_mult_csr`) **even though preceding check loops ALREADY proved `alpha > 0, beta > 0, y >= 0, n - y >= 0` (so `y + alpha > 0` and `n - y + beta > 0` cannot throw!)**.
     - `plan_block_loop` (`stanlir_block_plan.cpp:502`) rejects ANY loop containing `Binary` with `(x.flags & kMayThrow) != 0`.
     - As a result, `brms_beta_binomial`'s `op 524` (`For.0 law=4`) and `comp_dirichlet_mult_csr`'s `op 1245` (`For.0 law=4`, run `80 × 24 = 1,920` times!) are **silently dropped from `kForChunkReduce` / SIMD block lowering**, falling back to scalar `pure_u<Digamma>` + `lbeta_unchecked_scalar_fn`!
  2. **Extra algebraic redundancy in `brms_beta_binomial` (`op 490-491`)**: `mu[i]*phi + (1 - mu[i])*phi == phi` (loop-invariant!), yet `digamma(a + b)` is evaluated inside the `N=40` loop 40 times instead of hoisted once, and `digamma(trials[i] + phi)` is not distinct-value memoized across repeated `trials[i]`.
- **Concrete, General Optimizations:**
  1. **Clear `kMayThrow` on `BinaryOp::Lbeta` when domain proofs/stdlib checks already guarantee `a > 0 && b > 0`** (or support guarded `kBlockMayThrowLane` on `BinaryOp::Lbeta` inside `plan_block_loop`, just like `Log1p`/`Log1m`/`Phi`!), immediately unlocking **existing SIMD `block_digamma`** and **existing packed-Stirling `block_lbeta` (`nbig >= 8`)** on `beta_binomial_lpmf` and `dirichlet_multinomial_lpmf`!
  2. **Fuse `dirichlet_multinomial` across the `N=80` rows (or `K=24` categories) with `kForBlock`**: `comp_dirichlet_mult_csr` also has an `80 × 24` matrix `eta = alpha_0 + X * B + G_eff[grp]` currently computed row-by-row inside `op 1269` (`For(1..80)` calling `CallKernel` 5× per row including `1×3 * 3×24` matmul + `softmax(24)`). Lifting `X * B` to a single `80×3 * 3×24` GEMM + enabling `kForBlock` on the `K=24` `dirichlet_multinomial` loop eliminates both the scalar `digamma`/`lbeta` bottleneck AND the 80 tiny `CallKernel` dispatches.
- **Cross-check vs `failed-experiments.md`:**
  - **Critical check (`2027-01-01`, `5c58a557e`)**: `failed-experiments.md` rejected extending `block_lbeta`'s `3x block_lgamma` path to mixed/all-small vectors (`+27%..+64%` slower than `lbeta_unchecked_scalar`). **We explicitly DO NOT touch `block_lbeta`'s small-arg path** — the already-merged `block_lbeta` (`block_math.cpp:925-945`) ALREADY uses `lbeta_unchecked_scalar` for small args and packed `jit_tier1::block_lbeta` (`nbig >= 8`, which won `15%–39%`), AND unlocking `kForBlock` gives **`block_digamma` SIMD** (which alone is **53% of `brms_beta_binomial`** and **20% of `comp_dirichlet_mult_csr`**!).
- **Estimated Speedup Potential:**
  - `brms_beta_binomial`: **1.6× – 2.2× faster** (`2.01×` def / `1.61×` O1 -> **`3.2× – 4.4×` def / `2.6× – 3.5×` O1**).
  - `comp_dirichlet_mult_csr`: **1.6× – 2.4× faster** (`1.787×` -> **`2.9× – 4.3×`** vs CmdStan!).

---

### Family F7: Boost Special Function Ceiling (`student_t_qf` -> `hypergeometric_pFq`)

- **Models Affected:**
  - `spectral_special_linalg`: **`1.533×`** (`66.53 µs` vs `101.05 µs`, total `13.11×`)
- **CPU Profile Evidence (macOS `sample`):**
  - **`boost::math::detail::hypergeometric_pFq_checked_series_impl` = 470 samples (~80% of total runtime!!)**
  - `Eigen::JacobiSVD` (31) + `_xzm_free` (22) + `qr_reverse` (16) = ~12%.
- **Exact Root Cause (`file:line`):**
  - `runtime/kernels/probability_fns.cpp:45-70` (`stq_element_bwd`): `student_t_qf` reverse AD calls `stan::math::inv_inc_beta(...)` (recomputing what forward already computed!), `stan::math::hypergeometric_pFq({0.5, nu/2, nu/2}, {1+nu/2, 1+nu/2}, ibeta_arg)` (which runs Boost's slow checked power series — identical to CmdStan!), and `stan::math::hypergeometric_2F1(...)`.
  - Because `hypergeometric_pFq` alone consumes ~80% of `spectral_special_linalg` in **both** Stanli and CmdStan, Amdahl's Law caps speedup at ~1.5× unless `student_t_qf`'s `d/dnu` partial is accelerated.
- **Concrete, General Optimization (Medium Priority / Lower Corpus Breadth):**
  - In `stq_element_bwd` (`probability_fns.cpp:52-68`), save `ibeta_arg` from forward (minor) and evaluate the specialized `3F2(1/2, a, a; a+1, a+1; z)` series directly with a tight double-precision loop (avoiding Boost's `Eigen::Map` + policy/allocator overhead and `hypergeometric_pFq_checked_series_impl` generic `p,q` inner loops, while keeping exact double termination tolerance).
- **Cross-check vs `failed-experiments.md`:** Zero conflicts.
- **Estimated Speedup Potential:** `spectral_special_linalg`: **2× – 4× faster** (`1.533×` -> **`3.0× – 6.0×`**), though niche corpus breadth.

---

### Family F8: Fused Bernoulli-Logit GLM Ceiling (`wells_*` & `logistic_regression_rhs`)

- **Models Affected:**
  - `wells_dae_c_model` (`1.885×`, `10.60 µs`), `wells_dist100_model` (`1.968×`, `9.02 µs`), `wells_dae_inter_model` (`1.981×`, `11.11 µs`) — plus `wells_daae_c_model` (`2.044×`), `wells_dist100ars_model` (`2.048×`), `wells_interaction*` (`2.12×`)
  - `logistic_regression_rhs` (`2.913×` default / **`1.510×` `--O1`**, `K = 1536`, `N = 54`)
- **CPU Profile Evidence (macOS `sample`):**
  - `wells_dae_c_model`: `bernoulli_block_fused<4, true>` = **677 samples (~98% of runtime!!)** (`N = 3020`, `K = 4`).
  - `logistic_regression_rhs`: `fused_glm_fwd` (206) + `pair_columns<8>` (152) + `exp` (53) + `log1p` (33) + `mul_bwd_vector` (27) = ~85%.
- **Exact Root Cause (`file:line`):**
  - `runtime/kernels/fused_glm_gather.cpp:923-980`: `wells_*` already hit Stanli's hand-tuned NEON `bernoulli_block_fused<Cols, true>`, while CmdStan's `bernoulli_logit_glm_lpmf` is ALSO a dedicated analytic C++ primitive (no per-observation AD tape!). So both engines are near memory/transcendental throughput on `N = 3020` `exp`/`log1p`, giving ~1.9×–2.1× (Stanli's SIMD `exp`/`log1p` + fused dot-product vs CmdStan's scalar `std::exp`/`std::log1p`).
  - In `logistic_regression_rhs` (`N = 54`, `K = 1536`), `fused_glm_fwd` calls `pair_columns<8>` (unblocked column-major dot/gemv) instead of Accelerate/veclift `dgemv` on `54 × 1536`, whereas CmdStan `--O1` calls Eigen vectorized GEMV directly!
- **Concrete, General Optimization:**
  - In `fused_glm_gather.cpp`, for wide matrices (`K >= 64`, `N * K >= 16384`, like `logistic_regression_rhs`'s `54 × 1536`), dispatch the `X * beta` and `Xᵀ * d` projections through `jit_blas::gemv` / Accelerate `cblas_dgemv` instead of `pair_columns<8>`.
  - For `wells_*` (`N = 3020, K = 1..6`), check if `bernoulli_block_fused` can use 2-vector (`4× f64`) unrolled NEON `exp`/`log1p` pipelining to hide M3 Ultra latency (~15–25% potential, already near hardware floor).
- **Cross-check vs `failed-experiments.md`:**
  - **Critical check (`2026-12-31`, `17c8695a5`)**: `failed-experiments.md` rejected extending `small_gemv` to `rows <= 4096` (regressed `236×4`). Our proposal targets the **opposite shape** (`K >= 64`, wide `54 × 1536` `pair_columns<8>` in `fused_glm_gather.cpp`, NOT tall-skinny `236×4` `small_gemv`!). Must still ABBA-verify on both ARM64 & x86-64.
- **Estimated Speedup Potential:** `logistic_regression_rhs`: **1.3× – 1.6× faster** (`1.51×` O1 -> **`2.0× – 2.4×` O1**); `wells_*`: **1.15× – 1.25×** (`1.89×` -> **`2.2× – 2.4×`**).

---

### Family F9: Sub-Microsecond Trivial Call-Overhead Floor (No Action Needed)

- **Models Affected:** `aalto_bern` (`0.06 µs`, `1.794×`, total `166.5×`), `aalto_binom` (`0.06 µs`, `1.857×`, total `147.0×`), `Rate_1_model` (`0.06 µs`, `1.865×`, total `162.9×`), `Rate_4_model` (`0.09 µs`, `1.954×`, total `133.7×`), `examplemodels_ssm` (`0.50 µs`, `1.863×`, total `23.4×`).
- **Root Cause:** 1–2 parameters (`60–90 ns` per gradient!). Dominated by irreducible ABI entry/exit + 1 scalar `log`/`exp`/constraint call. Total sampling is already `133×–167×` faster than CmdStan. Not worth optimizing.

---

## 5. Top Ranked Architectural Wins (Ordered by ROI × Generality)

| Rank | Optimization | Target `file:line` | Primary Models Lifted (Current -> Projected) | Effort | `failed-experiments.md` Status |
|---:|---|---|---|---|---|
| **1** | **Enable JIT (`allow_native = true`) for `LaplaceGeneralPrograms` (`primal`, `jvp`, `h2`) + route Laplace dense ops through `jit_blas`/Accelerate + reuse block-Hessian storage** | `runtime/kernels/laplace_marginal.cpp:1124-1133, 1513-1521, 85-98, 228-355, 711-785, 1229` | `laplace_ard_matern52_udf` (`0.81×` -> **`2.0–2.8×`**), `laplace_gp_poisson` (`1.83×` -> **`2.6–3.3×`**) + all future Laplace models | **Low–Med** | Clear (0 conflicts) |
| **2** | **Wire `use_fixed_length_ops()` + `fast_dense_solve` into `DaeSolve` AND add `FixedVaOps<1..4>`** | `runtime/kernels/dae.cpp:168-192`, `runtime/kernels/fixed_nvector.cpp:355-368` | `dae_kinetics_alg_ss` (`1.24×` -> **`1.9–2.7×`**), `ode_poppk_mm_reduce_sum` (`1.97×` -> **`2.5–3.3×`**), `stanguide_ode_adjoint` (`1.76×` -> **`2.1–2.4×`**) + all `N ≤ 4` ODE/DAE models | **Very Low** (~30 LOC!) | Clear (0 conflicts) |
| **3** | **Inline `Sin`/`Cos` JIT pullbacks + hoist `von_mises_log_i0` (group-indexed `If`/kernel memoization) + reuse `ctx.out` in `log_modified_bessel_first_kind_2bwd`** | `runtime/src/jit_veclift_pullbacks.hpp:189`, `runtime/src/stanlir_pass_algebra.cpp:3021`, `runtime/kernels/scalar_binary.cpp:890-898` | `unwrap_circular_bessel` (`1.014×` -> **`2.5–4.0×`**) + all circular/trig/Bessel models | **Low–Med** | Clear (avoids in-loop `@vjp` pitfall) |
| **4** | **Clear `kMayThrow` on proved-positive `BinaryOp::Lbeta` (or support `kBlockMayThrowLane` for `Lbeta` in `plan_block_loop`)** | `runtime/src/stanlir_block_plan.cpp:502`, `runtime/include/stanli/stanlir_ops.hpp:250` | `comp_dirichlet_mult_csr` (`1.79×` -> **`2.9–4.3×`**), `brms_beta_binomial` (`2.01×`/`1.61×` O1 -> **`3.2–4.4×`**) + all `beta_binomial`/`dirichlet_multinomial` models | **Low** | Clear (keeps scalar small-arg `lbeta`, unlocks SIMD `block_digamma` + packed Stirling `block_lbeta`) |
| **5** | **Dynamic-bound density `kForBlock` (`n_out=0` in-loop `TargetAdd` + `DynLoad`) & dynamic index-slice CSE/fusion** | `runtime/src/stanlir_lower_dyn.cpp`, `runtime/src/stanlir_block_plan.cpp:562,1471`, `runtime/src/stanlir_pass_loops.cpp:3539` | `dyn_segmented_threshold_reg` (`1.09×` -> **`2.7–4.4×`**) + all dynamic-subsetted regressions | **Medium** | Clear (0 conflicts) |
| **6** | **Batch `for (n in 1:N) y[n] ~ multi_normal_cholesky(mu_n, L)` with invariant `L` (1 `inv_L` instead of `N`)** | `runtime/src/stanlir_pass_loops.cpp`, `runtime/kernels/matrix_mvn.cpp:607-611` | `spatial_car_sem_factors` (`1.63×` -> **`4.1–5.7×`**) + all looped MVN models | **Medium** | Clear (0 conflicts) |
| **7** | **Wide-`K` (`K ≥ 64`) BLAS `dgemv` dispatch in `fused_glm_gather.cpp` + specialized `3F2` series in `student_t_qf_bwd`** | `runtime/kernels/fused_glm_gather.cpp`, `runtime/kernels/probability_fns.cpp:60-68` | `logistic_regression_rhs` (`1.51×` O1 -> **`2.0–2.4×`**), `spectral_special_linalg` (`1.53×` -> **`3.0–6.0×`**) | **Low–Med** | Clear (avoids tall-skinny `small_gemv` regression) |

### Projected Impact

Landing **Ranks #1–#5** alone would eliminate **every single `< 1.5×` model** in the entire 441-model corpus (raising the corpus floor from **`0.81×` -> `~1.8×+`** once the 5 `1–4e-9` numerical gates are also resolved) — with **zero** overlap with any failed experiment in [`notes/performance/failed-experiments.md`](failed-experiments.md).
