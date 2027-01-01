# Changelog

## 0.49.0

`0.49.0` expands within-chain parallelism for nested `log_lik`, `reduce_sum`,
and `map_rect` loops, ships native JIT `CallUdf`, general dynamic 2D/matrix
`DynView` optimization, net-growth loop unswitching, and faster dense ODE/DAE,
Laplace, GP, HMM, and GLM kernels, fixes upper-tail `neg_binomial_2_lccdf`,
Windows JIT stack-bank overflow, and Cholesky UBSan edge cases, reaches
100.0% applicable Stan conformance (`20,662` verified, `0` gaps), and refreshes
the M3 Ultra corpus benchmarks across **441 models** (`435/435` timed models
faster than pinned CmdStan v2.40.0 — **`4.73×` median / `5.63×` geomean**
gradient speedup).

### Within-Chain Parallelism

- **Parallel nested `log_lik` & scatter loops (#1056, #1061):**
  - Added tier-1 flat `OP_PAR_FOR` outlining and unified `SumSlotPlan`
    (`ScalarSum`, `ScatterOverwrite`, `ScatterSum`) with strict `+0.0`
    reduction soundness and `RowWindow` chunk slicing (`~3.8×` on 4 threads
    for multistate CJS likelihood loops).
- **Parallel `reduce_sum` over ODE & solver panels (#1061, #1064):**
  - Enabled out-of-the-box parallel `reduce_sum` execution across ODE and
    solver panel callbacks (`3.33×` on 4 threads on PopPK models).
- **Linear-time `map_rect` dynamic concatenation (#1061, #1065):**
  - Replaced quadratic buffer rebuilding with $O(S)$ dynamic output
    concatenation and added pre-`i32_add` overflow guards plus dynamic-return
    handling for ragged `map_rect` shards.

### Compiler & JIT Performance

- **Native JIT `CallUdf` (#1063):**
  - Compiled user-defined functions directly to native JIT code (`16×` faster
    recursive free-knot B-splines) and enforced native JIT callback parity
    checks.
- **Dynamic 2D/matrix & `DynView` optimization (#1062, #1064):**
  - Generalized dynamic 2D/matrix and `col`/`row` `DynView` lowering with
    dynamic 1D loop fusion (`20.6×` on ARM64 / `14.7×` on x86-64, beating
    CmdStan by `2.26×`).
- **Net-growth loop unswitching (#1063, #1065):**
  - Added cost-gated loop unswitching (requiring minimum savings for non-peel
    unswitching and preserving unswitching when folding an `If` lifts a
    `CheckIndex`).
- **ODE, DAE & linear-algebra kernels (#1064, #1065):**
  - Extended `fixed_nvector` to `N=16` with `V2d` ops and matched SUNDIALS
    fused `linearcomb_va` / `linearsum_va` semantics (`1.19×` adjoint ODEs).
  - Added fast dense SUNDIALS linear solver and `OP_MATVEC` direct Jacobian
    support (`~2×` stiff SEIR BDF, `1.55×` DAE+algebra), unified solver
    work/`InvPhi` helpers, and allowed matvec in direct callbacks.
  - Widened `scale_matrix_exp_multiply` Padé caching up to `n=64/128`, unified
    single-LDLT `log_determinant_spd`, and added cached 2D FFT (`1.16×`).
- **Laplace, GP, HMM, GLM & elementwise kernels (#1063, #1064, #1065):**
  - Added $O(n^2)$ diagonal/block Laplace factorization (`1.80×`
    `laplace_gp_poisson`) with `77×` smaller generic-GP callback IR and
    vectorized ARD GP backward passes (`1.3×`).
  - Added native C++ `binomial_logit_glm` fusion, faster `poisson_binomial`
    (`5.38×`), `hmm_marginal` outlier-column scaling (`1.3×` on
    `hmm_drive_*`), and vectorized `block_lbeta` (`-19%` to `-39%`).

### Correctness, Safety & Portability

- **Numerical & memory-safety fixes (#1064, #1065):**
  - Fixed `neg_binomial_2_lccdf` upper-tail cancellation (`5 → 0 ULP` in
    `nb2_log_reverse`), capped per-function JIT stack banks at `128 KiB`
    (fixing Windows `STATUS_STACK_OVERFLOW` on `flocker_nmixture_pois_binom`),
    fixed `chol_bwd_blocked_core` empty-panel UBSan, hardened split-exponent
    `InvPhi` tail stability, and hardened `stanc_process` POSIX pipe FD
    handling (`O_CLOEXEC`/`pipe2`, RAII guards, `move_above_stdio`, spawn
    mutex).
- **Conformance, sanitizers & benchmark workloads (#1058, #1059, #1061, #1064, #1065, #1066):**
  - Refreshed the conformance baseline to **100.0% applicable Stan
    conformance** (`20,662` verified signatures, `0` `generator_gap` entries).
  - Enabled portable-compiler sanitizer suites, split `stanc3-good` ASan
    verification across two shards for reliable CI headroom, tightened
    `stanc3_good` and `ulp_ledger.json` bounds (`testing_truth_over`: `36 → 18`
    across Darwin arm64 and Linux x86-64), and populated JSON data for 39
    inline fixtures.
  - Added 21 new real-world and course benchmark workloads (`457` verified
    models, `441` benchmarkable), with refreshed M3 Ultra results against
    pinned CmdStan v2.40.0 (`435/435` timed models faster, `4.73×` median /
    `5.63×` geomean default; `4.88×` default / `4.38×` vectorized on the
    415-model overlap).

### Docs & Ecosystem

- **Courses & tutorials (`README.md`):** Added a **Courses & tutorials using
  stanli** section highlighting public courses and workshops using stanli.
- **Structural cleanup & docs (#1060, #1061, #1062, #1063, #1065):**
  - Unified frontend/complex, inference/C-API, lowering-contract, and
    read-only `LoopPlan` layers, hardened `ab_bench_corpus` resume/hashing,
    and updated `docs/within-chain-parallelism.md`.

## 0.48.1

`0.48.1` fixes the staged CRAN source package build (missing SUNDIALS ARKODE
headers and cross-platform compiler warnings), falls back automatically from
older incompatible `V8` builds to `QuickJSR` for `stanc.js` (#1014), recovers
post-`v0.48.0` runtime performance across RK45/CKRK ODE solves, AArch64 NB2
GLMs, and Joseph-form `gaussian_dlm_obs`, adds dynamic container callback
support to `ode_adjoint_tol_ctl`, closes all 922 conformance `generator_gap`
entries, and automates changelog-based GitHub release notes.

### Packaging & R

- **Staged CRAN source package ARKODE support & strict `R CMD check` clean-up (#1055):**
  - Staged a minimal SUNDIALS 6.1.1 ARKODE ERKStep subset in the CRAN source
    tarball (`3.12 MB`) with staged-copy C-lexer stdio sanitization,
    `PKG_CFLAGS = $(C_VISIBILITY)` and `attribute_visible` on `R_init_stanli`,
    `SUNDIALS_STATIC_DEFINE` plus a 6.1 version guard, `COPYRIGHTS` /
    `r/cran-comments.md`, and `trace()` / `unstaged_includes()` hardening.
  - Wired `cran-check` into `pr-gate` with object-level `nm -u` symbol audits
    and value-only (`log_prob_batch`), gradient (`log_prob_grad`), and
    error/fallback (`max_steps = 1`) R ODE smoke tests.
  - Fixed five compiler warnings flagged by `R CMD check --as-cran` on macOS
    and Windows (`-Wbitwise-instead-of-logical`, `-Wclass-memaccess`, and
    `-Waddress`) with zero behavioral change.
- **Automatic `V8` → `QuickJSR` fallback for `stanc.js` (#1014, #1055):**
  - Validates newly initialized JS compiler contexts with a trivial init-time
    compilation probe returning valid `STANLI6:` MIR (retaining
    `Object.hasOwn` as a diagnostic hint), caches permanent incompatibilities
    per session while keeping transient stack/memory failures retryable,
    propagates the resolved engine through `mir_from_js()`, and emits clear
    errors with engine version and `QuickJSR` advice on explicit failures or
    missing `stanc.js`.
- **Automated release notes (#1055):**
  - Updated `runtime-release` and `r-release` to extract `## <version>` from
    `CHANGELOG.md` with full tag history (`fetch-depth: 0`) and
    stream-isolated SemVer predecessor comparison links.

### Performance & Numerical Precision

- **Direct RK45/CKRK caching & 0-ULP inlined `ERKStep` fast path (#1055):**
  - Added `DirectArkodeCache` reuse and an inlined zero-allocation `ERKStep`
    fast path (`-41.6%` to `-49.4%` on RK45 models), matching SUNDIALS 0-ULP
    arithmetic (`-ffp-contract=off` on `sundials`, matching evaluation order,
    direct initial-step clipping during `arkInitialSetup`, and pre-eta `h_prev`
    `tstop` scaling on subsequent steps).
- **AArch64 `veclift`, bounds-check dedup, and sorted `lgamma` recurrence (#1055):**
  - Elided `F64ToI64` `INT64_MIN` fixups on guarded index checks,
    rematerialized constant `Vsplat`s via a 128-bit PC-relative literal pool,
    deduplicated static block index bounds checks, and routed small sorted
    `lgamma`/`digamma` recurrences through `h_velem` for JIT/interp bit parity.
- **Joseph-form `gaussian_dlm_obs` optimization (#1055):**
  - Optimized via the envelope theorem (`safe_scalar` identity), canonical
    `op_effects` zero-pullback pruning, scalar adjoint coalescing, and post-AD
    scalar `contract_fma_impl`.

### Features & Conformance

- **Dynamic container callback arguments in `ode_adjoint_tol_ctl` (#1055):**
  - Completed dynamic container callback support across all 6 solvers plus
    Laplace (`is_dyn_solver_opcode`, `DirectAdjoint` owned buffers, shape-aware
    `holds()`, `hdr_len` scatter, and throw recovery).
- **Closed all 922 conformance `generator_gap` entries (#1055):**
  - Added 912 structured probes live-verified against CmdStan `--O1`
    (preserving 155/155 legacy shards bit-for-bit) plus 10 verified
    all-`DataOnly` signatures, scoped the container `log_mix` gate to
    `max_arity = 2`, enforced a `1e4 * gate.abs_tol` reference gradient floor,
    unified 4/5-input legacy `integrate_ode*` lowering, emptied
    `unsupported_allowlist`, and synced `docs/coverage.md`.

## 0.48.0

`0.48.0` replaces legacy bounded containers with first-class dynamic containers
in StanLIR and the `veclift` JIT (ranks 1..12, dynamic HOFs, and dynamic
solver/Laplace callbacks), adds recursive Stan user-defined functions with an
iterative activation dispatcher, lands full complex linear algebra and 100%
complex/tuple signature conformance (19,748 verified signatures on
CmdStan/Stan/Stan Math/stanc3 v2.41), introduces High-stage tangent IR for
general user-defined Laplace likelihoods and pure-double multi-path Pathfinder
with PSIS resampling, lifts five performance cliffs across `veclift` SIMD,
block math, and recursive UDFs, and hardens runtime, C API, bindings, and CI
paths from a full-repo audit.

### Features

- **First-class dynamic containers (ranks 1..12) and solver callbacks (#1012, #1015, #1017, #1019, #1020, #1023, #1037, #1039, #1053):**
  - Replaced legacy bounded container lowering with arena-backed first-class
    dynamic containers across StanLIR IR, reverse/tangent AD, and the `veclift`
    JIT, supporting ranks 1..12, dynamic matrix leaves, dynamic HOFs, and
    dynamic container callback arguments for ODE, DAE, algebra, quadrature, and
    Laplace solvers.
  - Closed all 63 implementable dynamic metamorphic refusals (#1023) and fixed
    dynamic determinant/declaration edge cases (#1020).
- **Recursive Stan UDFs and solver HOFs (#1042, #1052, #1053):**
  - Added Tarjan SCC discovery and an iterative activation dispatcher for self-
    and mutually-recursive Stan functions, including recursive UDFs calling
    solver HOFs and bounded speculative inlining for data-known recursion.
- **Built-in and general user-defined Laplace marginalization + runtime CSR (#1036, #1043, #1045, #1050):**
  - Added pure-double built-in `laplace_marginal*` kernels and
    `generate_laplace_options` (#1036), plus High-stage tangent IR for general
    user-defined Laplace likelihoods with active UDF, kernel, and CSR
    differentiation (#1043, #1045, #1050).
  - Added runtime dynamic `csr_extract`, `csr_extract_w/v/u`, and CSR
    matrix-vector products (#1050).
- **Complex linear algebra, standalone complex `stanli_function`, and 100% complex/tuple conformance (#1030, #1031, #1035, #1040, #1047, #1050, #1053, #1054):**
  - Added pure-double complex linear algebra kernels (FFT/FFT2, complex Schur,
    general/symmetric eigendecomposition, JacobiSVD, complex Sylvester and
    `solve_lyapunov`, `mdivide_right`), `dot_self`, `add_diag`,
    `symmetrize_from_lower_tri`, `to_vector_array`/`to_row_vector_array`, named
    complex operator aliases, rank 4..7 `to_complex` broadcast, standalone
    complex `stanli_function` arguments/returns, tuple promotion, and nested
    `print()`.
  - Expanded conformance probe generation to cover all 698 complex and tuple
    signatures (`698/698` passing) and refreshed the conformance baseline to
    **19,748 verified** signatures (`+699`, `0` mismatches, `0` crashes).
- **Multi-path Pathfinder, WALNUTS diagnostics, and Stan v2.41 pins (#1021, #1032, #1033):**
  - Enabled pure-double multi-path Pathfinder with PSIS resampling (#1032).
  - Synced vendored `walnutpie`, raised default WALNUTS `max_error` from `0.5`
    to `2.0`, and added `stanli_sample_walnuts_ex()` / `stanli_walnuts_outputs`
    for WALNUTS diagnostics (#1033).
  - Bumped pinned CmdStan, Stan, Stan Math, and `stanc3` to v2.41 (#1021).

### Performance

- **Vectorized 1D dynamic loops, block math, and NB2/IR optimizations (#1020, #1022, #1025, #1029, #1038, #1041, #1044, #1047, #1048, #1052):**
  - Vectorized contiguous 1D dynamic loads/pullbacks in `veclift` block SIMD,
    added bounded speculative inlining for data-known recursive UDFs, restored
    `multinma` speed under dynamic containers, memoized distinct loop ops, and
    lifted segmented `parfor` carried-state limits to 256.
  - Unified `exp_tab_no_tail`, inlined `[0, 1]` `log1p` and block `Exp` with
    runtime FMA detection, paired `log1p(u)` with `1/(1+u)`, and aligned
    `block_exp` / `block_log1p_unchecked` across ARM64 NEON and x86-64 AVX2.
  - Collapsed duplicate `exp()` and added branchless large-`phi` handling in
    `neg_binomial_2_log_lpmf`, migrated `neg_binomial_2_log_glm_lpmf` to
    `.stanfunctions`, and consolidated redundant runtime/lowering code across
    the compiler with flat x86-64 corpus performance (paired ABBA across the
    415-model corpus: median `1.0001x`, geomean `0.9997x`, `0` regressions
    `> 10%`, `0` diffs `> 1e-10`).

### Fixes

- **Numerical stability and math hardening (#1009, #1013, #1020, #1028, #1053):**
  - Switched `gaussian_dlm_obs` to the Joseph-form covariance update for PSD
    stability (#1013).
  - Hardened GP covariance kernels for tiny/subnormal `rho`, fixed dynamic
    Dirichlet check order and tiny-`alpha` normalization, fixed
    cancellation-free dynamic `log_softmax` `+Inf` handling, hardened Laplace
    convergence and NB2 tails, and added solver status checks across complex
    decompositions (#1053).
  - Fixed data-only `logit` ±inf parity (#1028), fuzzer FMA cancellation
    checks, and Windows ARM64 Bessel ULP handling (#1009).
- **C API, bindings, IR, and AD hardening (#1051, #1053):**
  - Normalized sized C-API options structs across C/R/JS headers, fixed Python
    `bridgestan_data()` lifetime UAF, fixed JS worker `BigInt64Array` read of
    Pathfinder `n_draws`, aligned streaming NUTS/WALNUTS stats gating, and
    fixed an `OpListRunner::executor()` thread-safety race.
  - Fixed dynamic array callback dimensions, per-function FMA contraction after
    recursive UDF AD, `write_array` stdlib inlining on reachable recursive UDFs,
    recursive UDF `_lp` sinks, `diag_matrix(f(x))` recursion cycles, and
    tangent IR rollback edge cases.

### Docs and Internal

- **Test infrastructure, CI speed, and conformance baseline (#1011, #1024, #1026, #1034, #1045, #1049, #1051, #1054):**
  - Consolidated 148 C++ test link units into 6 dispatchers + 14 standalone
    binaries, split ASan core/models/signatures and fixed ccache poisoning,
    added native C++ ASan/UBSan coverage for parameter-dependent dynamic filter
    sweeps (#1034), hardened conformance and JIT/E2E checks, and required E2E
    bindings checks in wheel CI.
  - Refreshed the pinned Linux conformance baseline to 19,748 verified
    signatures with narrow numeric gates for complex `pow` and `solve_lyapunov`.

## 0.47.0

`0.47.0` adds native `solve_lyapunov(A, C)` with an $O(d^3)$ Real Schur forward
and exact implicit pullback, parallel multi-chain `sample_walnuts()` on C ABI
11, inline small dense linear algebra in the `veclift` JIT with selective
non-FMA AVX2 dispatch, 12 further hill-climbing cycles across kernels, `veclift`,
and `StanLIR`, major `.stanfunctions` kernel migrations (DLM, HMM, and 8 CDFs)
and pass consolidation, plus a comprehensive deep-audit hardening wave across
math numerics, bounded lowering, concurrency/fork-safety, parsers, C ABI,
frontends, and extreme Stan-vs-Stanli sampler parity testing.

### Performance

- **Native `solve_lyapunov(A, C)` and `ctsem` migration (#997, #998):**
  - Implemented an $O(d^3)$ Bartels–Stewart Real Schur continuous-time Lyapunov
    solver with an exact implicit-function reverse pullback that reuses the
    forward Schur factorization, replacing the $O(d^6)$ Stan-loop `ksolve` in
    `ctsem` models.
- **Inline small dense linear algebra in `veclift` JIT and selective non-FMA AVX2 dispatch (#998):**
  - Inlined small Cholesky, triangular/SPD solves, and `multi_normal_cholesky`
    forward paths directly in the `veclift` JIT.
  - Added runtime-dispatched `-mavx2 -mno-fma` hot kernels on x86-64 while
    keeping the rest of the runtime on baseline x86-64.
- **Hill-climbing v2 Cycles 63–75 (#980, #981, #982, #983, #984, #985, #986, #988, #990, #991, #992, #993):**
  - 0-ULP per-lane Wiener5 node memoization in `wiener7_lpdf_lane` (`cm_ddm`
    **-9.73%**), live-value root packing + region-local `AdjZero` elision +
    `calloc`-backed `vals_` (**-21.6%** RSS), 4-row unrolled GLM gather and
    4-lane vectorized scatter `TwoSum`, stack `stdlib_ldlt_d` and Estrin
    `inv_Phi`, outlined `Lbeta` and hoisted `velem_bin_dispatch` switch, plus
    over `1,500` net lines removed across cold compiler, `veclift`, and runtime
    files (reverting Cycles 66A/66D after Linux x86-64 bisect).
- **`.stanfunctions` kernel migrations and StanLIR pass consolidation (#999, #1004):**
  - Migrated DLM, HMM, and 8 scalar CDF/CCDF kernels from hand-written C++ to
    `.stanfunctions`, consolidated overlapping StanLIR passes, unified
    JIT/`veclift` helpers, and cut ~`1,000` net LOC in #1004.

### Features

- **Native `solve_lyapunov(A, C)` builtin (#997):**
  - Exposed `solve_lyapunov` end-to-end through the embedded `stanc3` compiler,
    StanLIR, and runtime kernels.
- **Parallel multi-chain `sample_walnuts()` on C ABI 11 (#994):**
  - Unified WALNUTS onto the shared multi-chain runner for parallel chain
    execution across C, Python, and R.
- **Permanent `--ablate-pass` flag and paired pass-ROI harness (#1002):**
  - Added `--ablate-pass` to ablate individual StanLIR passes in any build for
    soundness checks and optimization ROI measurement.

### Fixes

- **Deep-audit stdlib numerical, derivative, and GLM fixes (#1007):**
  - Fixed `exp_mod_normal_{cdf,lcdf,lccdf}` extreme-tail cancellation and
    compile-time blowup, `lkj_constant`, `symmetric_part`, `wishart`, `weibull`,
    `loglogistic`, `frechet`, `pareto_lcdf`, `normal_{lcdf,lccdf}`
    (`sigma > 1e300`), and `propto=true` finiteness checks in both standard and
    fused GLM gather kernels.
- **Fail-closed bounded extents, 1D runtime slices, and R `#include` (#1003, #1005, #1007):**
  - Made bounded `Val` extents fail-closed (preserving static-extent lowering
    on whole assignments), fixed runtime 1D slices in elementwise and reduction
    lowering, hardened PostAD `remat_tape` verifier LIFO/cursor provenance
    checks, and fixed relative parent `#include` resolution in R `stanc.js`.
- **Concurrency, fork-safety, C ABI, parser, and frontend hardening (#1007):**
  - Added `pthread_atfork`-safe POSIX JIT locks, immortal heap mutexes on
    Windows/Emscripten, child `ExecMem` `munmap`, atomic `STANLI_CPP_JIT_COUNT`,
    iterative MIR/tuple teardown, `portable_mir_reader` reserve cap, JSON
    raw-NUL and trailing-garbage rejection, C ABI zero-column generated
    quantities and `noexcept` guards, R `R_ExecWithCleanup`, Python complex
    tuple unpacking, and JS `-0.0`, cross-realm `diagnose`, and `share_link`
    `MAX_CHAINS` guards.
- **Sampler and diagnostics edge-case fixes (#1007):**
  - Caught non-`std::exception` throws across WALNUTS `noexcept` boundaries,
    added `std::isfinite`/bounds guards with `-1` unavailable sentinels in
    `diagnose.cpp`, fixed the Pathfinder PSIS excess formula, and fixed NUTS
    `get_max_depth()` saturation reporting for `max_depth = 0`.
- **Missing real builtins and nightly CI fixes (#997):**
  - Closed missing real-argument builtin coverage gaps and fixed all three
    nightly suites.

### Docs and Internal

- **Simplified install documentation and optimization ROI analysis (#979, #999, #1002):**
  - Updated install docs to lead with self-contained installs and refreshed
    `docs/optimizations.md` with paired corpus pass-ablation ROI findings.
- **Expanded parity, metamorphic, and sanitizer coverage (#1005, #1006, #1007):**
  - Added `test_sampler_extreme_parity` (direct Stan-vs-Stanli NUTS, PSIS,
    L-BFGS, Laplace, WALNUTS, and diagnostics parity), metamorphic
    bounded-container and pass-ablation soundness suites, tighter test oracles,
    and sanitizer/coverage gap closures.
- **CI modernization and hill-climber v3 (#995, #996):**
  - Slimmed PR R tests, added 2-way ASan sharding, fixed Windows `ccache`
    deltas, retired redundant desktop runtime tarballs, and introduced
    family-deduplicated 10%-capped total-time gating.

## 0.46.0

`0.46.0` lifts the full **415-model** Apple M3 Ultra corpus to **4.34x
median** / **5.17x geomean** faster gradients than CmdStan (**415/415** models
at par or faster, **39x median** / **36x geomean** total sampling proxy;
**24.99 h → 3.91 h**, saving **21.08 h / 84.4%**), delivers 60 cycles of
multi-objective hill-climbing across `StanLIR`, `veclift`, and runtime kernels
(**-1.89 MiB** Linux ELF / **-1.55 MiB** macOS ARM64 `.text` in Cycles 2–21
plus over `10,800` net lines removed across Stroke-2 compression waves), adds
front-door `complex` number support (unlocking 51 upstream `stanc3` complex
models with zero new Stan Math headers) and
`singular_values`/`svd_U`/`svd_V` builtins, and expands the public benchmark
corpus from `404` to `415` models (`429/429` numerically verified against
CmdStan).

### Performance

- **Full 415/415 M3 Ultra benchmark refresh (run `31dfa78c0795e25c`):**
  - Lifts the entire **415-model** corpus to **4.34x median** / **5.17x
    geomean** faster gradients than CmdStan (**415/415** models at par or
    faster, **39x median** / **36x geomean** total sampling proxy; **24.99 h →
    3.91 h**, saving **21.08 h / 84.4%**).
  - All 11 newly added corpus models are built, timed, and categorized with
    zero unmeasured models.
- **Direct power-series `log_modified_bessel_first_kind` fast path (#977):**
  - Added `log_bessel_i_series` for `v > -1`, `v != 0/1`, `0 < z <= 100`,
    precomputing `kLogFact[2..20]` with a derivative-only `!A0 && A1` chain
    path.
  - `casestudies_birthdays_hsgp` improved from `0.93x` to **`2.74x`** faster
    than CmdStan on M3 Ultra (**-63%** gradient time) and **`-31.3%`** on
    Linux x86-64, bringing **415/415** corpus models faster than CmdStan.
- **Multi-objective hill-climbing Cycles 2–61 (#961, #962, #963, #966, #968, #969, #970, #971, #972, #973, #974, #975):**
  - Cycles 2–21 (#961): **-8.30%** 404-model geomean, **-5.46%** blind
    held-out geomean, **-1.89 MiB** Linux ELF / **-1.55 MiB** macOS ARM64
    `.text`.
  - High-ROI kernel and JIT wins: slot-major zero-spill `scatter_add_laned`
    (#972); AVX2/AVX-512 `small_dgemm_jit` (`NN`/`NT`/`TN`/`TT`) and widened
    `getrs_n_v2` cutting `ctsem_ctsm_post4_100` by **-9.3%** and **-2.8%**
    (**-887 s** setup-inclusive, #970, #972); single canonical small-MNC helper
    (`stanguide_copula` **-9.8%** warm / **-67%** first-grad, #973); bit-exact
    hoisted `mu == 0` / `sg == 1` `offset_multiplier_forward` fast paths (#973);
    fused scalar-`sigma` `normal_id_glm_fwd` (`diamonds` **-22%** on ARM64) and
    4-pivot `chol_bwd` (#975); faster `tail_density_bwd` (#974); runtime-first
    link order and x86-64 function/loop alignment (#966); and `nes`
    (**-20.2%**) / `brms_sar` (**-18.2%**) speedups (#971).
  - Stroke-2 compression and architectural unification across `runtime/` and
    `libs/veclift/`: collapsed duplicate init, cold, WASM, lowering, and JIT
    code (**-2,181** LOC in #962, **-1,907** in #963, **-6,767** across
    #966/#968–#975) while shrinking Linux ELF `.text` and passing the
    numerical reference gates on all `429/429` models.

### Features

- **Front-door `complex` number support (#967):**
  - Self-contained MIR-to-real desugaring (`mir_desugar_complex`) plus a
    pure-C++ `<complex>` C99 Annex G `OP_COMPLEX_SCALAR` kernel with zero new
    Stan Math headers.
  - Unlocks 51 upstream `stanc3` complex models and adds R complex data
    round-trip support.
- **`singular_values`, `svd_U`, and `svd_V` builtins (#965):**
  - Exposed `singular_values(A)`, `svd_U(A)`, and `svd_V(A)` on mode-aware
    `OP_SVD`.

### Fixes

- **Tuple-returning UDFs and homonymous tuple temporaries (#965):**
  - Scope-keyed zero-size locals fix `return qr_thin(A);` and colliding tuple
    temporary names.
- **`Reroller::def` heap out-of-bounds fix (#964):**
  - Added `sync_index_sizes()` to keep index buffers in sync during rerolling.
- **Bidirectional overflow-safe SIMD reductions (#971):**
  - `pairwise_sum_safe` preserves exact `NaN`/`±Inf` cancellation semantics in
    both directions.
- **Linux GCC / glibc 2.28 build fixes (#962).**

### Docs and Internal

- **Expanded corpus and basis idioms (#964, #976):**
  - Added `+11` permissive real-world models (`404 → 415` timed, `418 → 429`
    reference-verified) categorized in `tools/model_categories.json`, plus `+7`
    Stan 2.30–2.36 `benchmarks/basis_idioms/` (`62 → 69`).
- **Faster CI and CTest (#962, #963, #966):**
  - Sharded signature, ASan, and JIT-bits test suites
    (`STANLI_SIGNATURE_FULL_SHARDS=16`, `STANLI_JIT_BITS_SHARDS=8`).
- **R documentation fix (#960):**
  - Use an absolute GitHub URL for `lp-constant.md` in `r/README.md`.

## 0.45.0

`0.45.0` completes the transition to a unified `StanLIR` + `veclift` JIT
architecture, retires `stanc3`'s `Analysis_and_optimization` O1 optimizer
(`-670 KB` embedded object, `-102 KB` raw / `-28 KB` gzipped `stanc.js`),
cuts to **C ABI 10**, trims CRAN staged Stan Math headers from `522` to `437`,
and delivers multiple waves of SIMD, tiling, loop-pass, and linear-algebra
improvements — along with a rebase onto upstream `stanc3`, R `stanc.js`
compile-time caching, hardened R `bridgesampling` integration, and
self-contained shareable browser demo links.

### Performance

- **Generalized in-register SIMD runtime `Sum` reductions, `veclift` ARM64 FMA regalloc & CRAN Accelerate/RSS polish (#956):**
  - Generalized runtime-bound `kForBlock | kForChunkReduce` reductions to use
    local register accumulators across multiple runtime loops and after prior
    `target +=` statements, while preserving exact sequential cancellation on
    unfused value-position sums and leaving runtime reduction `Add` ops
    uncontracted for FMA during joint reverse AD.
  - Fixed ARM64 `veclift` `Op::Fma` / `Op::Vgather` register allocation (zero
    spurious inner-loop `mov` copies) and fused `exp_tab_parts_dd` range
    reduction (`gp_fit_multi_output` **-8.70%** on M3 Ultra, `0` regressions
    `>+5%` across ARM64 and Linux x86-64 AVX2).
  - Unified `fused_glm_gather` / `matrix_mvn` / `categorical_impl` kernels,
    extracted shared $O(n)$-scratch streaming central finite-difference Hessian
    (`run_laplace` saves ~244 MB peak scratch at `d = 4000`), unified
    `ExecutorAdaptor` and `ThrottledPoll`, and eliminated `unity_ode.o` /
    `unity_matrix_product.o` CRAN compile spikes (**-68%–75%** `unity_ode.o`
    `.text`, Linux serial `MAKEFLAGS=-j1 R CMD INSTALL` peak RSS down from
    `2.20 GiB` to **`1.80 GiB`**, `10m 37.2s`, `0` `stanli` warnings).
  - Enabled Apple Silicon `-framework Accelerate` in the CRAN `configure`
    script (`gp_fit_multi_output` **1.39x**, `brms_gp` **1.13x**).
- **Native AVX2/AVX-512 `veclift` `Op::Vgather` & 1-gather `exp_tab`:**
  - Added first-class `Op::Vgather` in `veclift` (AVX2 `vgatherqpd`/`vpgatherqq`,
    AVX-512 EVEX gather with `EVEX.V'` VSIB index encoding, SSE/ARM64/Wasm/interp
    fallbacks, DSE/loop-promotion read tracking, and modulo-`2^32` Wasm
    displacement wrapping), wired `MathEmitter` `exp_tab_lookup`/`log_tab_lookup`
    to `Op::Vgather`, and added a canonical single-source 1-gather `exp_tab` path
    (`math_formulas::exp_tab_no_tail`) in x86-64 AVX2 `bernoulli_logit_block`.
  - Quiet Linux i9-13900K 404-model ABBA: **-0.037% median**, **-0.316% geomean**
    (`0` real `>+5%` regressions), led by `irt_2pl` (**-15.99%**), `ldaK2`
    (**-13.21%**), `brms_pois_re` (**-10.39%**), `brms_pois_re2` (**-8.87%**),
    `brms_discrete_weibull` (**-8.85%**), and `brms_poisson` (**-8.67%**).
- **Fixed-width `B=64` strip-mining for runtime-trip density loops:**
  - Strip-mines eligible dependency-free runtime-trip `For(k = lo..hi)` loops
    containing a mergeable non-idata, non-`udata` density kernel (carried `Sum`
    reductions and `TargetAdd`-only loops) into `B=64` vectorized tiles using
    `Gather(kGatherRun)` with overflow-free `int32`/container bounds guards and
    a scalar epilogue, leaving static-bound loops untouched.
  - At `N = 2000` on M3 Ultra (`DEBUG_SWITCHES=OFF`): `student_t_lpdf`
    **3.16–3.46x** faster, `normal_lpdf` **1.51–1.66x**, and `gamma_lpdf`
    **1.06–1.11x** (pure elementwise runtime `Sum` loops remain on their faster
    zero-buffer scalar loop; carried `Prod` reductions are declined).
- **Predicated Block SIMD, unified block-loop JIT, row-panel tiling & zero-heap kernels (#938, #939, #943, #945, #946, #948):**
  - Unified `FOR_BLOCK` SIMD codegen with masked/predicated execution, single-source
    Tier-1 `veclift` block math formulas and `ok`-masks across scalar and block
    lanes, short-`K` streaming log-sum-exp / GLM fusion, and zero-heap scratch paths
    across runtime kernels.
  - Added general row-panel tiling, `MatProp` triangular/symmetric structure tracking,
    `TargetCostModel`, `ParFor` `kForBlock`, SROA, ODE Jacobian caching, x86-64
    function alignment, and `OwnedExecSlab` batch JIT installation per model (#952).
  - Absorbed the final `stanc3` O1 loop-vectorization gaps directly into `StanLIR`
    loop passes (`0/400` confirmed `>+5%` regressions vs O1 on quiet Linux x86-64,
    median `-0.001%`, geomean `-0.169%`, #951).
  - Split `veclift` BLAS JIT caches by family (`GebpKernels`, `GemvKernels`,
    `SmallGemvKernels`) and skipped eager JIT init on empty/zero-alpha/tiny paths (#952).
- **Portable `veclift` BLAS-2/3 & hot-kernel Eigen retirement (#941, #942, #950):**
  - Added register-tiled `veclift` `gemm`, `gemv`, `trmm`, `syrk`, `trsm`, `potrf`,
    and zero-heap portable `getrf`/`getrs`/`geqrf` with Accelerate/BLAS dispatch
    gated on per-platform size thresholds, plus the `dense_blas` facade (#950).
  - Retired `<Eigen/*>` and `<stan/math/*>` from `runtime/kernels/matrix_solve_impl.hpp`
    and hot Cholesky/product paths, cutting AppleClang `-O3` compile time and peak RSS
    on `unity_matrix_solve*.cpp` by **7.6x–7.8x** (`6.8–7.3s` → `0.89–0.94s`) and
    **3.9x–4.1x** (`907–972 MiB` → `233–237 MiB`), while accelerating full-model
    `solve` by **2.20x** and `mdivide_named` by **1.36x**.
- **Linear-algebra & density IR rewrites and bottom-model cliffs (#941, #942):**
  - Added `rewrite_scaled_mnc` (`s2_fcor` **8.58x** vs CmdStan, **5.26x** faster on
    M3 Ultra and **6.36x** on Linux x86-64) and guarded `rewrite_binomial_inv_logit`
    (`ch13_m13_{1,2,3}` **1.24–1.25x** on M3 Ultra, **1.35–1.43x** on Linux x86-64).
  - Added zero-heap 64-row tiled NEON small-`K` (`K <= 8`) categorical logit path
    (`sw_categorical` **1.46x** M3 Ultra, **1.19x** Linux x86-64), loop-invariant
    `exp_mod_normal_lpdf` SIMD fast path (`sw_exgaussian` **1.32x** M3 Ultra, **1.26x**
    Linux x86-64), and right-triangular `trmm` / thin-right `trmm` dispatch (`sw_arma`
    **1.72x**, `sw_ar` **1.51x**, `gpcm_latent_reg_irt` **1.46x**, `sw_ma` **1.45x**,
    `examplemodels_sur` **1.41x**, `examplemodels_probit_multi_good` **1.28x**).
- **Faster R `stanc.js` compilation (#931):**
  - Skipped the large JSON round-trip and added a bounded in-session MIR LRU cache in
    R's `stanc.js` bridge.
- **Refreshed 404-model corpus benchmarks (#940, #942, #943, #947, #948):**
  - Wave 4 lifted the M3 Ultra 404-model suite to **3.90x median** faster gradients
    than CmdStan (up from **3.69x** in #942 and **3.88x** in #947).
  - **Bijective-permutation `Insert -> Gather` & `Pow` scalar unspread recovery:**
    Vectorized flat single-index `Insert` at known-data bijective permutations
    into a single `Gather` (with descending scalar adjoint accumulation and
    unique-use unspread `Pow` inside loops, preserving shared `Gather` when an
    active scalar has multiple uses), cutting `dogs_log` by **-30.7%**
    (`11.7 µs` → `8.10 µs`, `3.72x` → `5.30x` vs CmdStan) and `ch16_m16_4` by
    **-7.7%** (`1.72 µs` → `1.59 µs`, `3.12x` → `3.39x`).
  - Final `0.45.0` M3 Ultra 404-model refresh (run `5a40aedf1d8ab961`, after
    retiring `stanc3` O1 and landing the Bernoulli GLM gather/AVX2, allocation-free
    `pure_nuts`, bijective-permutation `Gather` / `Pow` recovery, native `veclift`
    `Op::Vgather` + ARM64 FMA regalloc + fused `exp_tab` range reduction,
    runtime-trip density strip-mining and generalized in-register SIMD `Sum`
    reductions, and bounded runtime lowering unifications): **3.97x median** /
    **4.75x geomean** faster gradients than CmdStan (**42x median** / **34x
    geomean** total sampling proxy; **404/404** models at par or faster than
    CmdStan).
  - On Bob Carpenter's Discourse #42259 hierarchical varying-intercepts
    logistic regression (8 chains, 10,000 draws, `DEBUG_SWITCHES=OFF`),
    64-bit Stanli samples in **1.82 s** (**15,152 bulk ESS/s**, **0.01 s** cold
    compile) on M3 Ultra (**2.36x** faster than CmdStan, **2.13x** NumPyro x64,
    **2.06x** BlackJAX x64) and **2.66 s** (**10,362 bulk ESS/s**, **0.02 s**
    cold compile) on Intel i9-13900K (**2.28x** CmdStan, **1.67x** NumPyro x64,
    **1.45x** BlackJAX x64).

### Breaking Changes

- **Retired `stanli_install()` from the R package:** Prebuilt R-universe
  binaries and the CRAN source package already compile the full StanLIR runtime
  (including the native `veclift` JIT on ARM64 and x86-64) directly into the
  package, so the package now ships zero runtime download code. Use
  `STANLI_RUNTIME` to override with a locally built or standalone runtime
  library, and `stanli_runtime_info()` to inspect which runtime is active.
- **C ABI 10 (#945, #952):**
  - Cut ABI 9 (#945) and bumped to **ABI 10** (#952): removed `stanli_run_pathfinder`,
    extended `stanli_pathfinder` with nullable summary metadata (`khat`, `selected_iter`,
    `selected_elbo`, `elapsed_ms`), path callbacks, cooperative interruption, and
    NaN-filled rejected `write_array` rows, and exposed `stanli_ebfmi` and
    `stanli_format_summary` in `capi.h`.
- **`stanc3` O1 optimizer retired (#951):**
  - Removed `Analysis_and_optimization` from `compiler/`, `stanc_embed.o`,
    `stanli-compile`, and `r/inst/js/stanc.js`. `--passes none` and `--passes o1`
    remain accepted as compatibility aliases (both emit split MIR); individual
    retired pass names now return an error.

### Features

- **Clean `stanc3` fork resolver/FD APIs (`d87755c4c`), exposed RNGs & JS `Model` lifecycle:**
  - Added `Include_files.Resolver` with per-compile memoization, structured
    `Syntax_error.Include` missing-file metadata, and eager `In_channel.with_open_bin`
    include reads in `seantalts/stanc3`, deleting `stanc.js` double-lexing /
    English error scraping and `stanc_embed`'s `Gc.full_major()` workaround;
    exposed `bernoulli_logit_glm_rng(real)`, `multi_normal_prec_rng`, and
    `matrix_normal_prec_rng` with byte-identical native == JS parity.
  - Added backwards-compatible `Model.free()`, `Model[Symbol.dispose]()`,
    `clearModels()`, content-hashed worker cache keys (dropping raw `mir`/`dataJson`
    string retention), and TypeScript declarations (`js/index.d.ts`).
  - Added `docs/hill-climbing.md` documenting the multi-objective Pareto scorecard
    and Two-Stroke optimization workflow.
- **Unified MIR retry drivers, explicit unroll policy & bounded constructors:**
  - Consolidated MIR lowering retry loops (`RetryState`, `RefusalPlan`,
    `resolve_refusal`, `run_with_restarts{,_catching}`) and replaced ad-hoc loop
    unrolling checks with an explicit `UnrollContext` / `UnrollSite` /
    `should_prefer_unroll(...)` policy.
  - Added bounded runtime extents for `rep_vector`, `rep_row_vector`,
    `rep_matrix`, `rep_array` (1D scalar), and `zeros_*`/`ones_*` (preserving
    `-0.0` signbits, concrete data-derived extent folding, inline constructor
    detection in `may_contain_bounded()`, and single-evaluation / compensated
    `mean` parity on conservatively flagged static operands).
- **Structural Stan-source mutation fuzzer:**
  - Added a nightly structural Stan-source mutation fuzzer (`tools/fuzz_stan_mutations.py`)
    exercising bounded containers, inline constructors, runtime-trip density
    loops, control-flow mutations, and 4-way + finite-difference verification.

- **Shareable browser demo links with auto-run & plot focus (#928, #930):**
  - Added self-contained URL links embedding Stan model code and JSON data directly
    in the browser demo URL, plus optional auto-run and deep-linking to a specific
    parameter or group plot.
- **Upstream `stanc3` rebase (`054329405`, #942):**
  - Rebased the `seantalts/stanc3` `stanli` fork onto upstream `stan-dev/stanc3`
    `master` (`985676e8d`, 103 upstream commits), wired `FnInf`, regenerated
    `stdlib_mir.inc`, refreshed `tests/stanc3_good/` (1,466 models) and signature
    manifests, and rebuilt the bundled `r/inst/js/stanc.js` with verified
    byte-identical native == JS parity.
- **Runtime integer outcomes, solvers, callbacks, RNGs & bounded containers:**
  - Unified runtime integer density outcomes across rolled and unrolled loops
    (including 1D `array[] int` outcomes, GLM layout preservation, adaptive
    `while` loop break state preservation, and `poisson_binomial` DP buffer
    sizing to `n + 1`).
  - Broadcast only actual scalars in packed `wiener_lpdf` /
    `wiener_{lcdf,lccdf}_unnorm` lowering and prebound valid `extern_ints`
    integer data arrays before speculative `LoopSnapshot`s.
  - Added scalar-alpha GLM and precision-parameterized normal RNGs with opt-in
    standalone RNG support.
  - Unified runtime solver controls, callback arguments, DAE times, `map_rect`
    int data, nested/standalone/`reduce_sum` solvers, and `@vjp` callbacks,
    plus loop container returns, indexed `MultiAssign`, and partial-infinite /
    broadcast bound transforms.
  - Added runtime-slice lowering, ranged reductions, runtime constructors, and
    integer `prod`, keeping unrollable loops, known-data slices, fixed-width
    affine slices (with `int32` no-wrap proof), and ranged `log_sum_exp`/`prod`
    kernels on fast static/rolled paths.
  - Added active-dimension `OP_BOUNDED_*` linear-algebra and MVN kernels with
    integer upper-bound tracking and bounded runtime containers, keeping
    `prepare_data` declarations static, narrowing bounded RHS values on static
    indexed assigns, compacting `Val` metadata out-of-line, and adjusting
    `large_stack` per-level sizing (`24 KB` → `40 KB`).
- **Browser JS worker timing (#950):** Added JS worker timing reporting.

### Fixes

- **Numerical, compiler & platform parity (#940, #941, #942, #944, #946, #949, #950):**
  - Fixed no-JIT triangular-solve `0/0` parity (#940).
  - Normalized `trig_reduce` `(r_hi, r_lo)` via `quick_two_sum` and added the
    `two_prod_err` correction in `cos_estrin`, cutting worst `block_cos` error from
    `0.92 ULP` to `0.55–0.56 ULP` on macOS x86-64 (#941).
  - Restored bit-exact ARM64 `data matrix * vector` conformance with Eigen NEON FMA
    in `gemm_fwd_dynamic`, and added `sw_gp`'s ill-conditioned Cholesky benchmark gate
    matching `verify_refs.py` (#942).
  - Updated `std_normal_lcdf` value ULP bound for `block_math::erfc_lane` (#944).
  - Fixed `SComplex*` typed dims, `@vectorize` edge cases (#950), and
    `stanc_embed/build.sh` positional CLI invocation in conformance CI (#949).
  - Added `neg_binomial_lcdf` and `neg_binomial_lccdf` to the high-precision `mpmath`
    conformance arbitrator (#929).
- **Hardened R `bridgesampling` integration:**
  - Removed fragile Unix `fork()` behavior in `bridge_sampler.stanli_fit()` in favor
    of a safe, CRAN-reliable path across macOS, Linux, and Windows.

### Docs and Internal

- **Architecture & runtime cleanup (#943, #945, #946, #947, #950, #951, #952):**
  - Retired `MirInterp`/`VmFunc` in favor of 100% `veclift` JIT + direct IR walker
    and OCaml MIR normalization (#943).
  - Trimmed CRAN staged Stan Math headers from `522` to `437`, added JIT differential
    fuzzing, split pass test suites, and enabled ASan `JIT=ON` and scratch poisoning
    (#946, #947).
  - Added the control-flow × feature interaction matrix test suite
    (`test_cf_matrix`, 185 cells) covering runtime slices, bounded containers,
    `log_sum_exp`/`prod` scratch bounds, and affine wraparound guards.
  - Unified `UnaryOp` `Phi`/`InvPhi`, inlined table pullbacks, retired 88 stdlib stub
    opcodes, and migrated `toolchain.py` / `update_stanc3.py` onto pure-Python
    `tools/stanc_provenance.py` (#952).
  - Removed ~3.2k lines of dead tooling (#950), obsolete `O0_FIXTURES` exclusions from
    `tools/gen_fixtures.py`, and updated `r/DESCRIPTION`, `r/man/stanli-package.Rd`,
    and `r/cran-comments.md` to reflect the direct IR walker, retired `stanc3` O1
    bundle size, and current CRAN header/source counts.
  - Added Human Review Surface tooling (#945), adaptive light/dark SVG architecture
    diagrams (#932), and CmdStan/`rstan` comparison & accuracy notes (#933).

## 0.44.1

`0.44.1` addresses four CRAN submission policy items in the R package and its
source-tarball staging script:

- **Description & package help wording:** Replaced `"minutes a C++ build needs"`
  with `"waiting for a C++ build"` in `r/DESCRIPTION` and
  `r/man/stanli-package.Rd`, applied `DESCRIPTION_REWRITES` to the staged CRAN
  tarball's `man/stanli-package.Rd` (removing the stale `"downloaded on first
  use"` sentence), and added a `--check` assertion in
  `tools/build_cran_tarball.py` guarding against both phrases in the staged
  `DESCRIPTION` and `man/stanli-package.Rd`.
- **Removed `.onAttach` runtime hint:** Removed `.onAttach()`,
  `runtime_hint()`, and stale `stanli.quiet_runtime_hint` documentation from
  `r/R/install.R` and `r/man/stanli_runtime_info.Rd`, and clarified
  `stanli_install()` as optional for CRAN and R-universe builds.
- **`stanli_diagnose()` S3 print method:** Changed `stanli_diagnose()` to
  return a character string of class `"stanli_diagnose"` instead of calling
  `cat()` directly, with an exported `print.stanli_diagnose()` method so
  non-interactive callers receive zero console output while interactive use
  prints identically.
- **No `.GlobalEnv` `.Random.seed` writes in `stanli_model()`:** Replaced the
  `assign()`/`rm()` save-and-restore on `.GlobalEnv` with a static MIR check
  (`stanli_mir_has_transformed_data_rng()`, also walking transitively called
  user-defined functions) so `stanli_model(seed = NULL)` draws from R's RNG
  only when `transformed data` can call an RNG function, with zero
  `.GlobalEnv` writes, zero double-building, and zero output buffering.

## 0.44.0

`0.44.0` delivers a broad wave of math, linear-algebra, and `runtime/stdlib` speedups
— lifting the 404-model benchmark to **3.59x median** (**4.37x geomean**) faster
gradients than CmdStan — alongside final CRAN submission hardening (30 zero-masking R
exports, 608 staged Stan Math headers, strict Clang UBSan function-pointer compliance,
process-wide 2-core CRAN cap, and WebAssembly/webR cross-link fixes).

### Performance

- **Stan stdlib migrations (`binomial_logit_glm`, `poisson_binomial`, `trace_quad_form`, `trace_gen_quad_form`):**
  - Migrated all 8 `binomial_logit_glm_lpmf` overloads to `runtime/stdlib`, delivering
    **4.3x** faster warm gradients on Apple silicon and **5.0x** on Linux x86-64 AVX2
    (up to **7.4x** at `N = 5000, K = 10`) while deleting `144` lines of C++ kernel code.
  - Migrated all 24 `poisson_binomial_{lpmf,lupmf,cdf,lcdf,lccdf}` overloads to
    `runtime/stdlib` with mean-split tail symmetry and exact log-space fallback
    (**7x–48x** faster warm gradients, `-241` lines of C++).
  - Migrated `trace_quad_form` and `trace_gen_quad_form` to `runtime/stdlib`
    (**1.03x–1.41x** faster, `-58` lines of C++) and optimized `log_softmax` with a
    zero-copy contiguous fast path (**1.63x–1.73x** faster, preserving Neumaier
    exactness at `±1e308`).
- **SIMD block kernels for elementary math (`pow`, `expm1`, `sinh`, `cosh`, `tanh`, `sin`, `cos`, `tan`, `atan`, `asin`, `acos`, `atan2`, `erf`, `erfc`, `std_normal_lcdf`):**
  - Vectorized `block_pow`, `block_expm1`, `block_sinh`, `block_cosh`, `block_tanh`,
    `block_sin`, `block_cos`, `block_tan`, `block_atan`, `block_asin`, `block_acos`,
    `block_atan2`, and `block_erf` (plus slope callouts) in `FOR_BLOCK` with freshly
    generated minimax polynomials and exact `libm` fallbacks for special/large lanes
    (**1.2x–2.8x** faster in `FOR_BLOCK` loops; `erf` **2.0x**, `exp_mod_normal_lcdf`
    **1.8x**, `von_mises` **1.49x**, `cauchy_lcdf` **1.19x**; zero non-baseline
    instructions on x86-64).
  - Vectorized `std_normal_lcdf` / `ordered_probit` block evaluation and compacted mixed
    `block_erfc` lanes (**1.2x–3.2x** faster on ARM64 NEON, with Cody Horner far-tail
    evaluation).
- **Blocked `veclift` BLAS `potrf`/`trsm` & Accelerate `dtrsm_`:**
  - Register-tiled `veclift` `trsm` and left-looking blocked `potrf` (**1.15x–2.83x**
    faster than Eigen across `N = 16..256` on Linux x86-64 AVX2, `ch14_m14_9` **1.20x**,
    `ch14_m14_10` **1.19x**, `ch14_m14_11` **1.13x**); routed triangular solves through
    Accelerate `dtrsm_` on macOS (**1.26x–2.21x** faster on `mdivide_{left,right}_tri_low`).
- **Fast, higher-accuracy `inc_beta`, `gamma_inc`, and beta/binomial/negative-binomial CDF gradients:**
  - Precomputed tanh-sinh quadrature tables and pure-`double` `log_inc_beta_grad`
    across `inc_beta`, `beta_cdf`, `neg_binomial_{cdf,lcdf,lccdf}`, and
    `neg_binomial_2_{cdf,lcdf,lccdf}` (**10.0x** faster `inc_beta`, **11.2x–12.8x**
    faster `neg_binomial_{lcdf,lccdf}`, **1.5x–2.8x** faster `beta`/`neg_binomial_2`
    CDFs, `cm_betadiscrete` **1.12x–1.19x** faster, and up to `10^15x` tighter accuracy
    in deep tails).
  - Tightened `gamma_inc_double` Kahan summation and 8-term Stirling approximation
    (`105x–110x` tighter accuracy, `1.6x–37x` faster).
  - Replaced `<boost/math/distributions/normal.hpp>` in `diagnose.cpp` with our
    pure-`double` `inv_Phi` (`-73` transitive headers parsed).
- **Refreshed 404-model corpus benchmarks:** Updated `README.md`, `docs/benchmarks.md`,
  charts, and published corpus artifacts (**3.59x** median, **4.37x** geometric mean
  faster gradients than CmdStan).

### Correctness, Safety & R / CRAN Polish

- **R API slim-down (44 → 30 exports, zero namespace masking):** Trimmed internal and
  redundant helpers so loading `library(stanli)` produces zero masking overlaps across
  `posterior`, `rstantools`, `rstan`, `tidyr`, `loo`, `bayesplot`, `tidybayes`,
  `cmdstanr`, `bridgesampling`, and `brms`, while exporting `rstantools::log_lik` S3
  methods and keeping `sample_walnuts`.
- **CRAN UB, threading, portability & webR hardening:**
  - Added `no_sanitize("function")` call wrappers (`veclift::call_entry`, `stanli::call_jit`)
    for Clang UBSan `-fsanitize=function` compatibility, fixed `r/src/bridge.c` strict
    aliasing and removed `R_FlushConsole()`, guarded `int`/`R_xlen_t` sizes, and enforced
    a process-wide 2-core cap under `_R_CHECK_LIMIT_CORES_`.
  - Fixed big-endian little-endian whitening manifest serialization, fixed Eigen
    `JacobiSVD` uninitialized `U`/`V` UB on non-finite `svd` inputs, and hardened
    Emscripten (`webR`) archive detection in `tools/cran/ldflags.R`.
  - Added all 4 Stan Math overloads of `gp_dot_prod_cov` in `runtime/stdlib`, added
    verbatim Sun Microsystems FDLIBM notices across headers and `inst/COPYRIGHTS`, and
    synced `libs/veclift` with `seantalts/veclift@edcf47c`.

## 0.43.0

`0.43.0` prepares the R package for CRAN submission, cuts the staged CRAN source package
to `2.84 MB` (`616` Stan Math headers, `-34.9%`) and `11m 17s` serial Linux GCC install
time (peak RSS `1.85 GiB`), speeds up single-threaded `reduce_sum` models by up to `1.8x`,
and migrates cross-covariance and periodic GP kernels into `runtime/stdlib` with
`1.07x–3.43x` faster cross/periodic GP evaluation.

### Performance

- **Skip `OP_PAR_FOR` outlining when `threads_per_chain = 1` is pinned:** When
  `threads_per_chain = 1` is explicitly requested (and in single-threaded BridgeStan /
  gradient benchmark entry points), StanLIR keeps `reduce_sum` loops inline instead of
  outlining a parallel region (`cm_rdm` `1.81x` faster, `cm_lnr` `1.66x`, `cm_invgaussian`
  `1.45x`, `ctsem_ctsm` `1.13x`, `ctsem_ctsm_400` `1.12x`, `ldaK5` `1.04x`, and up to
  `10.5x` faster model prep; `AUTO` and `threads_per_chain > 1` remain bit-identical) (#923).
- **Stdlib GP covariance kernels:** Migrated `gp_periodic_cov` (square and cross) and all
  cross overloads of `gp_exp_quad_cov`, `gp_exponential_cov`, `gp_matern32_cov`, and
  `gp_matern52_cov` to `runtime/stdlib` (`-456` lines of C++ in `matrix_gp.cpp`,
  `1.07x–3.43x` faster cross/periodic GP models, bit-identical square GP kernels) (#923).
- **Smaller, faster CRAN source build:** Replaced umbrella `<stan/math/prim.hpp>` /
  `<stan/math/prim/fun.hpp>` / `<boost/random.hpp>` includes with granular headers and
  consolidated duplicate Eigen decompositions into `eigen_instances.hpp`, cutting staged
  Stan Math headers from `946` to `616` (`-34.9%`), total staged files from `1,348` to
  `1,013`, tarball size to `2.84 MB`, and serial Linux GCC `-g -O2` install time by ~21 s
  with peak RSS under `1.9 GiB` (#923).

### R / CRAN & Release Packaging

- **CRAN check & metadata polish:** Updated maintainer address to `sean.talts@gmail.com`,
  added academic DOIs (Carpenter et al. 2017; Hoffman & Gelman 2014; Zhang et al. 2022)
  and executable `\examples{}` across exported R help pages, converted all relative links
  in `r/README.md` to absolute GitHub URLs, and enforced CRAN's 2-core thread cap when
  `_R_CHECK_LIMIT_CORES_` is set (#921, #923).
- **Automated staged `cran-source` branch & webR support:** Release tags automatically
  publish the staged CRAN source tree to the `cran-source` branch for r-universe, and the
  staged package now supports single-threaded Emscripten (`webR`) builds (`-USTAN_THREADS`,
  WASM JIT hooks gated on `STANLI_HAS_WASM_JIT`) (#922, #923).

## 0.42.0

`0.42.0` speeds up Python `log_prob_grad` FFI by `2.8x`, adds `Model.log_prob_batch()`,
shrinks `stanli.wasm` by `~583 KB` (`~189 KB` gzipped) and `stanli-compile` by `1.01 MB`,
unifies JS Pathfinder onto cooperative abortable polling, fixes an IEEE-754 signed-zero
lowering bug in callback expressions, and cuts `~5,600` net lines of duplicated runtime,
R, Python, and `veclift` code with zero gradient-performance cost across the 400-model
corpus.

### Performance

- **2.8x faster Python `log_prob_grad` FFI & `Model.log_prob_batch()`:** Eliminated
  per-call message-queue and native-guard overhead on message-free models (`185k -> 516k`
  calls/sec for `log_prob_grad`, `1.26x` faster `Function` calls) and added batched
  `Model.log_prob_batch()` evaluation (#918).
- **Smaller binaries & fewer executable mappings:** Scoped `stanli_wasm` exports to the
  symbols used by `js/` and retired the interpreter-only profiler (`stanli.wasm` down
  `~583 KB` raw / `~189 KB` gzip-9 to `7.6 MiB` / `2.56 MiB`); dropped unused `stanc3`
  backend code from `stanli-compile` (`-1.01 MB`, `-108` Dune targets); installed
  `veclift` small-matrix kernels in one shared W^X slab (`41 -> 1` mapping, `-92.7%`
  pages) (#917, #918).
- **Reusable ODE steppers & smaller `ode.cpp`:** Cached reusable dynamic Boost.Odeint
  `dopri5`/`cash_karp54` steppers in `DirectRkWorkspace` (zero heap reallocs on unchanged
  coupled dimension) and dropped the dead `P` template axis when `!ThetaAutodiff`
  (`128 -> 88` steppers, `-21.8%` `ode.cpp.o`, `-17.2%` compile time, `-7.9%` peak RSS,
  bit-exact across all ODE models) (#918).

### Features

- **Python `variational()` shaped/tuple means & unified service wrappers:** Unified
  `Model` inference-service wrappers, `Fit`/`Summary` metadata, and shaped/tuple
  `variational().mean` access (#918).
- **JS Pathfinder cooperative abort & C++ output rows:** Unified JS/WASM Pathfinder with
  NUTS/WALNUTS on C++ output rows and cooperative polling via
  `stanli_run_pathfinder_values_with_poll` (#917).
- **C API latent-index & Pathfinder option unifications (ABI-8 additive):** Added
  `stanli_resolve_latent_indices`, canonical repair-dependent negative-`clip` defaults,
  and `stanli_pathfinder_init_opts` (`_init`/`_check`/layout table) across C API, R,
  Python, and JS/WASM while maintaining backwards compatibility with older ABI-8
  runtimes (#918).

### Fixes

- **IEEE-754 signed-zero lowering fix:** Restricted `Lowerer::elementwise_binary`
  `Add`/`Sub` zero-identity folding to exact IEEE-754 identities (`x + (-0.0)`,
  `(-0.0) + x`, `x - (+0.0)`), fixing `-0.0` vs `+0.0` drift in runtime-bounded loops
  under the shipping `--passes o1` compiler policy (#918).
- **Windows ARM64 CLI test & Windows R include test fixes:** Fixed `test_stanli_cli.py`
  directory assertions on Windows ARM64 MSYS2 Python 3.14 (#917) and fixed Windows
  path handling in `r/tests/testthat/test-includes.R` (#919).
- **Block-SIMD & overflow-safe Dekker primitives:** Centralized all five block-SIMD op
  allowlists in `stanlir_ops.hpp` and made non-FMA Dekker `two_prod` overflow-safe (#917).
- **Standalone `veclift` MSVC compatibility:** Defined `NOMINMAX` before `<windows.h>`
  in `libs/veclift/src/exec.cpp` (#919).

### Docs and Internal

- **Refreshed 404-model benchmark suite, charts & install-size docs:** Updated
  `docs/benchmarks.md`, SVGs, `docs/interpreter-wasm-benchmarks.md`, and
  `docs/install-size.md` with full 404/404 corpus measurements (`3.53x` median gradient
  speedup, `4.34x` geomean, `36x` median total sampling speedup vs CmdStan) (#916).
- **Architecture & packaging unifications (`~-5.6K` net LOC):** Unified `STANLI_ACCELERATE`
  and `STANLI_HAS_JIT_BLAS` behind `dense_blas.hpp`, collapsed duplicated IR dispatch
  switches and `BLOCK_*` callout tables, unified `OP_PAR_FOR` outliners, unified R
  variable schemas (`r/R/variables.R`) and `r/R/stanc.R` `#include` lookup, split
  optional `veclift::blas` and synced `seantalts/veclift` (`05a9efe`, 11/11 CI green),
  added a single-source generator for `std_normal_lcdf` C++/Stan stdlib, and retired
  legacy `O1_PASSES` test fixtures and dead tooling scripts (#917, #918, #919).

## 0.41.0

`0.41.0` adds general data-segmented automatic within-chain parallelism for
resetting-recurrence loops (zero-overhead single-threaded and up to `5.8x`–`6.2x`
faster at 8 threads with bit-identical draws), replaces Boost special functions
and incomplete gamma with pure-`double` kernels (up to `12.6x` faster on
truncated Poisson/gamma models), cuts CRAN GCC `-g -O2` peak compiler memory by
`30%` to `1.84 GiB`, redesigns `@grad` into a single function using scoped
variadic `return with_grad(v, dx, ...)`, and overhauls the user documentation.

### Performance

- **Data-segmented `OP_PAR_FOR` & zero-overhead 1T serial path:** Automatically
  detects and outlines data-segmented resetting-recurrence `for` loops (such as
  panel and continuous-time state-space models) onto the deterministic parallel
  `OP_PAR_FOR` runtime, delivering `5.75x` (Mac ARM64) / `6.19x` (Linux x86-64)
  8-thread scaling on `ctsem_ctsm_post4_100`, `5.64x` on `ctsem_ctsm_400`, and
  `3.73x` on `ctsem_ctsm` with `bit_diff = 0` across `threads_per_chain = 1, 2,
  4, 8`. Eliminates redundant per-chunk 1T runner setup and JIT-lowers
  compensated `AdjMode::Scatter` so 1T overhead is effectively zero on x86-64
  (`-0.13%` vs disabled) (#913, #915).
- **Pure-`double` incomplete gamma, special functions, and Poisson/gamma CDFs:**
  Implemented pure-`double` `digamma`, reentrant negative-reflection `lgamma`
  (`<= 1 ULP`), `lbeta`, `erfc`/`Phi`, `inv_Phi` (AS241), and regularized
  incomplete gamma (`gamma_inc_double.hpp`) powering `poisson_lcdf`/`lccdf` and
  `gamma_lcdf`/`lccdf` (`i320_pois_trunc_ub` `12.61x`, `i320_pois_trunc_both`
  `8.43x`, `aalto_poisson_hurdle` `3.63x`, `epinow2_estimate_infections`
  `2.20x`, `stanguide_copula` `1.24x`, `s2_custom_vint` `1.23x`) (#912, #913).
- **Linear algebra, solver, sparse, and GP fast paths:** Switched `mdivide_left`
  to `Eigen::PartialPivLU` with transparent `HouseholderQR` fallback and LU
  scratch reuse (`ctsem_ctsm_post4_100` `1.20x` Mac / `1.14x` Linux 1T); added
  inline 2-element real `max`/`min` `Select`, fixed-size RK ODE fast paths,
  hoisted `FastCallbackFn`, and bitwise `ode_adjoint` VJP/tape caching
  (`beeguts_guts_sd` `2.37x` Linux / `1.64x` Mac, `rbioacc_odetk` `1.28x`,
  `lotka_volterra` `1.20x`); added row-major packed CSC SpMM and vectorized GP
  covariance `exp` (`nn_rbm1bJ10` `1.52x`, `i320_gp_expquad` `1.23x`,
  `i320_gp_matern32` `1.21x`, `s2_gp_by_gr` `1.17x`) — totaling `~+2.9%`
  cumulative 400-model Linux x86-64 corpus geomean over `0.40.0` (#912).

### Language extensions

- **Redesigned `@grad` with scoped variadic `return with_grad(v, dx, ...)`:**
  Replaced the `@grad(vg)` bodyless-stub syntax with a bare `@grad` attribute on
  a single normal `real` function returning `with_grad(v, d1, ..., dk)` in
  `return` position. `with_grad` is never a global keyword or builtin outside
  `@grad`, supports 1 or N active arguments uniformly, type-checks exact partial
  counts and types at compile time in `stanc3`, allows `reject(...)` and support
  guards like `return negative_infinity();`, preserves `_lpdf`/`_lpmf` `propto`
  propagation and unused-partial DCE, and composes with `@vectorize` (#915).

### CRAN readiness & portability

- **30% lower CRAN GCC `-g -O2` peak memory:** Rebalanced unity translation
  units, expanded explicit Eigen instantiations, materialized deep Eigen
  expression temporaries, and decoupled Eigen/umbrella headers so serial Ubuntu
  24.04 GCC 13.3.0 `R CMD INSTALL` peak RSS drops from `2.62 GiB` to **`1.84 GiB`**
  (link RSS down `43%` from `2.53 GiB` to `1.44 GiB`; `2.84 MiB` CRAN source
  tarball) (#912, #915).
- **Windows ARM64 (`CLANGARM64`) & POSIX thread-safety fix:** Switched
  `fused_glm_outcome_data` to `block_math::lgamma_factorial` backed by reentrant
  POSIX `::lgamma_r` and ucrt `std::lgamma` on Windows/MinGW, fixing bitwise
  `neg_binomial_2_log` parity on Windows ARM64 and eliminating concurrent
  glibc `signgam` races (#915).
- **Standalone `veclift` sync:** Synced shared `math_tables.hpp` updates to
  `seantalts/veclift` (`cfdb0d18d`, 11/11 CI green) (#914).

### Documentation

- **User-first documentation overhaul:** Slimmed `README.md` to a focused front
  door with an Install/Update table and verified performance highlights; added
  `docs/language-extensions.md` and user-first `docs/within-chain-parallelism.md`
  (with 7 verified 1T→8T scaling benchmarks and Stan auto-parallelization
  examples); restructured `TESTING.md`, `docs/from-cmdstanr.md`,
  `docs/coverage.md`, `docs/lp-constant.md`, and `docs/optimizations.md` for
  fast skimming; added Updating sections across all 4 language guides; synced
  binary/WASM/compiler sizes and fixed factual drift on webR JIT, zero-`var`
  ODEs, and unified `veclift` (#915).

## 0.40.0

`0.40.0` completes the transition to a 100% pure-`double` Stanli runtime with
zero `stan/math/rev/` or `stan::math::var` dependencies (`0/80` runtime
translation units), switches the CRAN source package to `LinkingTo: RcppEigen`
with zero bundled Eigen headers (cutting serial Linux GCC install time nearly
in half to 652 s — faster than `rstanarm`), introduces process-once `veclift`
JIT micro-kernels for Tier 1 dot/block math, BLIS BLAS/LAPACK, fused GLMs,
mixtures, and small-matrix linear algebra, and promotes `veclift`'s shared
Layer 2 library to standalone `seantalts/veclift`.

### Performance

- **Process-once `veclift` JIT Tier 1 & BLIS BLAS/LAPACK:** Runtime-ISA-dispatched
  AVX2+FMA / NEON `veclift` micro-kernels for dot products, block math (`exp`,
  `log`, `log1p`, `lgamma`, `erfc`, `logit`, `inv_logit`), and a zero-spill
  BLIS `gebp` GEMM / `dsyrk` / `dtrsm` / `dpotrf` / `dgeqrf` driver (`50+ GF/s`
  with zero external BLAS dependencies; `nn_rbm1bJ100` `2.29x`,
  `beeguts_guts_sd` `1.58x`, `ch14_m14_10` `1.48x`, `aalto_gpareto` `1.22x`,
  cutting 400-model Linux x86-64 corpus wall-clock time by `54.7%`) (#908).
- **Small-matrix linear algebra, fused GLM/mixture micro-kernels, and inline
  scalar math:** Register-resident `veclift` micro-kernels for small Cholesky,
  SPD/QR solves, TRSM, and `multi_normal_cholesky` (`ctsem_ctsm` `2.17x`,
  `ctsem_ctsm_400` `2.15x`), process-once `veclift` micro-kernels for
  `fused_glm_gather` and `mixture::rows`/`short_lse` (`s2_com_poisson` `3.30x`,
  `wells_dist100_model` `2.02x`, `wells_interaction_model` `1.70x`), and
  inlined canonical scalar `exp`, `log`, `log1p`, `expm1`, and small-integer
  `pow` in `veclift` JIT (#908, #909).
- **Memory & tiny-model dispatch optimizations:** Eliminated hot
  `memmove`/`memcpy`/`memset`/`malloc` via full-overwrite zero-init skip,
  alias elision, and zero-malloc `mn_single_fwd`; collapsed tiny-model leapfrog
  dispatch onto a direct function-pointer fast path; improved `OP_PAR_FOR`
  strip-mined scaling and `veclift` rematerialization / x86-64 `mem_idx`
  folding (`+5.43%` cumulative Linux x86-64 corpus geomean over `0.39.0`)
  (#902, #906, #908, #909).
- **Opt-in AVX-512 backend in `veclift`:** Added `x64-avx512` (`zmm`, `W=8`,
  32 vector registers) EVEX codegen verified against GNU `as`/`objdump` across
  1,381 instructions; kept off by default pending live silicon verification
  (opt-in via `VECLIFT_AVX512=1`) (#909).

### Zero-`var` runtime & CRAN readiness

- **Zero `stan/math/rev/` across the entire runtime:** Replaced all remaining
  `stan::math::var` kernel pullbacks (matrix ops, spectral/QR/matrix-exp,
  constrain/unconstrain, GP covariances, tail CDFs, ODE/ODE-adjoint, Powell /
  KINSOL algebra solvers, IDAS DAE) and service adapters (NUTS, L-BFGS,
  Pathfinder, ADVI, Laplace, `fixed_param`) with pure-double analytic
  implementations; deleted `legacy.hpp`, `CallbackVjpVari`, `model_adapter.hpp`,
  and `lent_stack.hpp`; added `tools/check_no_rev.sh --deps` CI enforcement
  (#906, #907, #908).
- **CRAN `LinkingTo: RcppEigen` & polish:** Removed all bundled Eigen headers
  from the CRAN source tarball (`2.91 MB`, 68 staged C/C++ sources), resolved
  all `-Wall -Wpedantic` and `-Wextra` warnings on Clang 21 and GCC 16,
  documented offline native JIT support in the CRAN package, and cut serial
  Linux GCC `-g -O2` install time from `1,191 s` to `652 s` (peak RSS
  `2.62 GiB`) (#903, #908, #910).

### Features

- **Stateful solver calls inside loops:** Enabled `ode_rk45`/`ode_bdf`/solver
  kernels with parameter arguments inside reverse-AD loops via
  `KernelStateStack` (#907).
- **Batched log-prob & ecosystem helpers:** Added `stanli_log_prob_batch` and
  fork-safe `bridge_sampler` support (#901), R numerical stability contract and
  downstream testing helpers (#904), `stanc.js` `#include` callbacks (#905),
  whitening Jacobian support and WALNUTS/JS cooperative abort (#906), and
  upgraded the wall-clock time-saved benchmark chart (`benchmark-time-saved.svg`)
  to a log-log speedup vs CmdStan time scatter with iso-Stanli-time lines and
  binned median curve (#910).

### Fixes & Internal

- **`veclift` Layer 2 promotion:** Moved shared process-once cache, loop
  combinators, canonical math tables/emitters, BLIS BLAS, and small-matrix
  linear algebra into `libs/veclift` and exported to standalone
  `seantalts/veclift` (`c8cd472`) (#909, #910).
- **Architecture & compiler cleanups:** Generated OCaml/C++ Portable MIR
  wire-tag constants from one declarative spec under `compiler/portable_ir/`,
  migrated `tools/hp` onto `STANLI6` MIR, retired `tools/ir_schema/` in favor
  of C++17 `stanlir_ops.hpp`, shrank StanLIR `Type` to 20 B, unified Python
  `ctypes` ABI bindings, and fixed AArch64 `x29` >32 KiB frame offsets,
  `block_erfc` overlap tail dispatch, and Pathfinder post-run poll flushing
  (#901, #905, #906, #907, #908, #909).

## 0.39.0

`0.39.0` ships a standalone, drop-in CmdStan-compatible `stanli` CLI (with
5-platform prebuilt release archives, `SHA256SUMS`, Homebrew formula support,
and an optional one-line installer), completes a broad wave of 30 bug fixes
across the runtime, `veclift`, OCaml compiler, and Python/R/JS bindings, and
delivers major compiler, kernel, and execution-stack consolidations.

### Command-line interface & distribution

- **Drop-in CmdStan-compatible `stanli` CLI:** Adds the standalone `stanli`
  command supporting CmdStan key=value syntax (`sample`, `optimize`,
  `variational`, `pathfinder`, `laplace`, `generate_quantities`, `summary`,
  `diagnose`), ergonomic `--flag` aliases, clock-based default seeding
  matching CmdStan, CmdStanPy 2.0 `_config.json` metadata emission, and
  `stanli_run` compatibility (#891, #892).
- **Standalone 5-platform release archives & docs:** Publishes prebuilt
  archives for macOS ARM64, macOS x86-64, Linux x86-64, Linux ARM64, and
  Windows x86-64 alongside `SHA256SUMS`, a Homebrew formula generator
  (`tools/gen_homebrew_formula.py`), an optional installer (`install.sh`), and
  updated CLI installation documentation in `README.md` and `docs/cli.md`
  (#891, #896).

### Compiler, JIT, and runtime

- **Smaller, faster embedded compiler (`stanc3` + `Portable_mir`):** Bypassed
  redundant `Driver.Entry.stan2mir` and `Stan_math_backend.Transform_Mir`
  stages and retired unsplit-tuple lowering in `Portable_mir`, shrinking
  `stanc_embed.o` by 1.43 MB (11.03 MB to 9.61 MB) and gzipped `stanc.js` by
  8.6% (404 KB to 370 KB) (#896).
- **`veclift` upgrades (synced with standalone `seantalts/veclift`):**
  Enabled memory-to-register scalar promotion on x86-64 alongside ARM64,
  added pure-LICM hoisting with budget-ranked promotion and zero-trip
  `kMemMovable` safety, moved compare fusion before register allocation with
  `Select(Cmp)` fusion on A64 and x64, and removed dead emitter/optimizer
  code (#897).
- **StanLIR pass & execution-stack consolidation:**
  - Lifted block-loop and fused-AD limits, enabled single-pass active CSE and
    active algebraic/store forwarding, and fixed `Emitter::sequential_ok` for
    shared carried loop initializers (`-1.96%` Linux x86-64 corpus geomean
    with 25 models >10% faster) (#897).
  - Retired the `ColdCtx` shadow tree-walker, moved `kForChunkReduce` onto
    the VM with nested capture isolation, unified 4-way duplicated kernel
    execution into `stanlir_kernel_exec.hpp`, and deleted dead JIT helpers
    (`-829` net LOC) (#899).
  - Unified `RuntimeIntDensity` / `RuntimeOutcomeCall` with
    `DensityCallPlan::integer_slots` and kept straight-line discrete-outcome
    loops rolled for direct vectorization (2–3x faster prep on large discrete
    models such as `ch12_m12_4/5/7`) (#899).
- **Kernel & parameter-transform unification:**
  - Retired Eigen packet-phase replay, `n == 2` fixed-size matrix kernels,
    dead elementwise kernels, and strict-tier matrix workarounds; added
    `scaled_product.hpp` and overflow-safe `compensated_sum_short` (#898).
  - Unified `categorical_logit_glm` and `ordered_logistic` forward paths,
    replaced dual `rvar`/Accelerate `normal_id_glm` with one pure-double
    kernel, and moved `binomial_logit_glm` onto a pure-double kernel (#898).
  - Consolidated parameter-transform vocabulary, overflow-checked
    `free_leaf_shape`, and structured constrain/unconstrain span dispatch
    (preserving value-only non-Jacobian semantics for starting values) (#898).

### Python, R, and JavaScript bindings

- **Python:** Added `threads_per_chain="auto"` and shared executor queue
  pooling, fixed warmup/fork/native-call guards and ABI alignment issues, and
  removed obsolete compatibility shims (#893, #894).
- **R:** Unified `stanli_fit` and compiler caching paths, fixed adapter and
  bridge-sampling edge cases, and tightened CRAN hygiene (#893, #894).
- **JavaScript / WASM:** Added `configure()`, `dispose()`, `chainId`, and
  model retention to the worker pool, fixed worker leak and abort cleanup
  bugs, and wired `test_worker_leaks.cjs` into CI (#893, #894).

### Bug fixes

- Fixed `cumsum_bwd` output-adjoint clobbering, `categorical_logit_glm`
  zero-covariate division by zero, `special_ew_bwd` aliased-cell partials,
  singleton-vector GLM bounds checks, structured unconstrain leaf-size checks,
  TwoSum/lane overflow recovery, `veclift` Wasm/interpreter alloca frame
  bounds, unreachable-block DCE branch arity, regalloc call-cost/reservation
  bugs, and OCaml compiler stack-safety and tuple issues (#895, #898).
- Fixed CLI error reporting under external compilers, `/dev/full` close-error
  checks with `_config.json`, and deterministic seeding in `test_stanli_cli`
  and `test_parfor_loops` (#889, #892, #894, #898).
- Refreshed 0.38.0 corpus, interpreter/WASM, and install-size benchmarks
  (#890).

## 0.38.0

`0.38.0` replaces the Rust/Cranelift JIT and legacy browser WASM emitter with
**[`veclift`](https://github.com/seantalts/veclift)**, a pure-C++17 SSA
vectorizing micro-JIT targeting x86-64 (SSE2 + AVX2+FMA), ARM64 (NEON), and
WebAssembly SIMD128 from one shared frontend. Dropping Rust and Cranelift
removes **36K LOC**, shrinks native shared libraries by **~2.8 MB**, speeds up
JIT compilation by **4.5x**, beats Cranelift across the 400-model Linux x86-64
corpus (**0.951x** geomean, **0** models >20% slower), cuts `stanli.wasm` by
**679 KB** via LZ77-packed stdlib MIR, and enables a self-contained **3.93 MB**
zero-Rust CRAN source package with the full native JIT built in across Linux,
macOS, and Windows. `0.38.0` also adds the `@grad(vg)` and `@vectorize`
annotations and delivers broad kernel, stdlib, and linear-algebra speedups.

### Performance

- **Pure-C++17 `veclift` sole JIT (x86-64, ARM64, WASM SIMD128):** Replaced
  `rust/stanli_jit` (Cranelift) and the legacy `wasm_jit` backend with
  `libs/veclift` (vendored from the standalone
  [`seantalts/veclift`](https://github.com/seantalts/veclift) library).
  Includes alias-class LICM and scalar promotion, cost-weighted register
  allocation, loop-closed SSA coalescing, fused chunk reductions, loop
  unrolling, inline tape bit/trip pushes, inline `pow`/`LogMix`/density
  pullbacks, and unified WASM SIMD128 emission (`-9.3K` browser LOC). Delivers
  **0.951x** Cranelift geomean (**0.977x** median, **0** models >20% slower)
  across 400 corpus models on Linux x86-64, **0.971x** on macOS ARM64, and
  **4.5x** faster JIT compile times with zero Rust toolchain dependency (#869,
  #871, #873, #876, #877, #879, #880, #882, #883, #884).
- **Inline `veclift` `MATVEC` & 1-column `GEMM` micro-kernels and warmup
  tuning:** Lowers small/medium dense matrix-vector products (`rows <= 128`)
  directly into bit-exact `f64v` SIMD loops in `veclift` (`1.162x` geomean on
  macOS ARM64 targets including `sw_spline_t2` 1.56x and `s2_t2_by` 1.54x;
  Linux x86-64 `ecoensemble` 1.29x, `s2_sar` 1.26x, `gp_pois_regr` 1.18x),
  retires dead Cranelift callouts, raises native eager JIT work threshold from
  500 to 5000 (`0.883x` cold 1-gradient latency), and isolates `clglm_rows_fwd`
  and `matrix_mvn.cpp` for better Linux GCC codegen (#885).
- **Keep block-friendly & elementwise-density loops as `FOR_BLOCK` loops:**
  Preserves loops whose elementwise terms (including stdlib densities feeding
  further ops) run in 64-lane SIMD blocks once inlined, avoiding full-vector
  temporaries and AD taping. Speeds up hierarchical Student-t loops by **3.0x**
  (`75.6 -> 25.2 us`) and speeds up all three affected corpus models
  (`sw_hurdle_gamma` 1.35x, `sw_hurdle_lognormal` 1.11x, `sw_weights`
  1.13x–1.21x on JIT; 2.09x–2.63x on the interpreter) (#868, #886).
- **Stdlib ports, kernels, and quadrature speedups:**
  - Computed Wiener densities in pure `double` with double-only packed
    representations (#862, #878).
  - Ported array-of-vectors `multi_normal` / `multi_normal_cholesky`,
    `dirichlet`, and array forms of `categorical` and ordered densities to
    stdlib Stan (#861, #866).
  - Integrated `f` and its gradient in a single pass in `integrate_1d` (#866).
  - Batched `exp` and `log1p` in `ordered_logistic` and `categorical_logit_glm`
    via `block_math` (#863).
  - Merged stdlib domain-check loops, kept block-loop accumulators in
    registers, fused unit-seeded AD reduction loops, precomputed constant
    lower-upper parameter bounds at prep time, and skipped 1-element
    `pairwise_sum` (#859, #860, #877).
  - Accelerated `stanc.js` under QuickJS in R and eliminated R stack overflows
    on deep models (#865).

### Features

- **`@grad(vg)` and `@vectorize` annotations & `@vjp` parallel pullbacks:**
  Added `@grad(vg)` for user-defined combined value-and-gradient functions and
  `@vectorize` for elementwise vectorization of user functions, and wired
  `@vjp` pullbacks into `reduce_sum` and `map_rect` (#867).
- **Self-contained zero-Rust CRAN source package with built-in native JIT:**
  Packages the C++ runtime and `veclift` native JIT into a **3.93 MB** CRAN
  source tarball with zero Rust dependencies, verified across Linux, macOS, and
  Windows (`R CMD check --as-cran`), with **31.6%** faster serial CRAN compile
  time via unity TUs and single-instance quadrature/Pathfinder templates (#865,
  #868, #869, #870, #875, #878, #883, #884).

### Fixes

- Fixed `laplace_whiten` latent ordering, CSC sparse layout, and Pathfinder
  policy (#880).
- Fixed double-counting, stopping criteria, and support bounds in `hcubature`
  (#862, #867).
- Fixed Windows CRAN TLS worker exit crash, older Windows header guards for
  `PROCESSOR_RELATIONSHIP::EfficiencyClass`, macOS `__builtin_available`
  portability, and Rtools45 GCC 14.3.0 MinGW64 SEH prologue ICE in
  `sem::round_even` (#872, #875, #884).
- Deflaked `parfor` helper waits and `test_row_kernel` / `test_parfor_loops` on
  loaded CI runners and isolated Windows CRAN tests (#874, #883, #887).

### Docs and Internal

- Dropped `nlohmann/json` (`920 KB`) in favor of a RapidJSON-backed wrapper,
  LZ77-packed `stdlib_mir.inc` (`1.88 MB -> 121 KB`, `-94%`, cutting
  `stanli.wasm` by `679 KB` and the CRAN tarball by `124 KB`), split
  `stanlir_passes.cpp` into 5 modular files, and shared MIR statement checks
  (#881).
- Unified the parallel chunking layer across `parfor` and row kernels (#880),
  trimmed Stan Math header includes across runtime TUs (#867), removed the
  unbuilt AVX2 kernel option (#866), and retired legacy `stanr` CI (#876).
- Refreshed `0.37.0` corpus, interpreter/WASM, and install-size benchmarks,
  added geometric means beside medians in benchmark docs and charts, flagged
  `>25%` between-round spread for corpus reruns, highlighted user-facing
  features and language extensions in `README.md`, and rewrote
  `runtime/stdlib/README.md` (#855, #856, #857, #858, #864).

## 0.37.0

`0.37.0` delivers a **~15%+ cumulative Linux x86-64 corpus speedup** over
`0.36.0` through a new direct 256-bit AVX2+FMA `FOR_BLOCK` JIT micro-assembler,
data-aware sparse and unique-row linear-algebra compression, inline fixed
small-matrix lowering, cautious auto spare-core parallelism for heavy NUTS
models, and retirement of all 88 legacy AOT C++ density kernels. It also brings
the **WASM SIMD128 JIT to webR** (`3.1x–3.9x` faster gradients in browser R)
and overhauls the browser demo with a collapsible hierarchical results tree,
FFT ESS, and group plots.

### Performance

- **Direct x86-64 256-bit AVX2+FMA `FOR_BLOCK` micro-assembler:** Added a
  self-contained 256-bit YMM micro-assembler in `rust/stanli_jit` for flat
  64-lane `FOR_BLOCK` inner loops (with runtime CPUID dispatch keeping static
  binaries x86-64-v1 baseline clean and automatic Cranelift `F64X2` fallback on
  older CPUs, ARM64, and WASM). Delivers `-2.19%` geomean across 398 models on
  Linux x86-64, with top wins on `arK` (1.45x), `radon_pooled` (1.34x),
  `logearn_*` (1.31x–1.33x), and `nes` (1.32x) (#852).
- **Sparse/0-1 `X * beta` compression, unique-row & sufficient-statistic
  collapse, and inline small-matrix ops (`d <= 6`):** Stage-1 specialization
  now compresses sparse and 0/1 indicator data design matrices, deduplicates
  repeated predictor rows and collapses eligible likelihoods to sufficient
  statistics, and lowers fixed small-matrix products, Cholesky solves, and
  quadratic forms directly in StanLIR. Delivers `-2.13%` geomean across 398
  models on Linux x86-64, including `nes_logit_model` (42.6x),
  `walker_rw1_model` (3.29x), `rstanarm_glm_gaussian` (2.57x),
  `bmgarch_bekk_arma` (1.85x), `bmgarch_ccc` (1.73x), `nn_rbm1bJ10` (1.69x),
  `i319_pois_fixed` (1.57x), `prophet` (1.18x), and `ctsem_ctsm` (1.13x) (#847).
- **Cautious auto spare-core `parfor` for heavy NUTS models:** Added
  `STANLI_THREADS_PER_CHAIN_AUTO` (`0`, new default) to assign idle physical
  cores to heavy outlined `OP_PAR_FOR` loops when `chains < cores` and measured
  native gradient cost is `>= 200 us`, with cgroup v1/v2 quota awareness, lazy
  thread startup, exact bit-reproducible chunk reductions, and zero overhead on
  small/medium models (explicit `threads_per_chain = 1` or `STAN_NUM_THREADS=1`
  opts out cleanly) (#849).
- **Retired all 88 legacy AOT C++ density kernels & CVODES adjoint reuse:**
  Removed `-55,848` net LOC of legacy C++ density templates in favor of the
  Stan-written standard library (`+25.2%` WASM JIT speed, `-15.4%` WASM binary
  size, `-4.7%` native dylib size) and reused CVODES adjoint memory across
  evaluations (#835).
- **JIT, block math, and kernel optimizations:**
  - Branch directly on comparison predicates in the Cranelift JIT and simplify
    `std_normal_lcdf_scaled` to a single return (`+1.7%` corpus geomean on
    Linux x86-64; `sw_cens` 1.093x Linux / 1.126x macOS) (#851).
  - Vectorized SSE2 block math, windowed `parfor` captures, JIT table
    bounds-check elision, rolled literal-reduction & convolution loops, JIT
    scalar promotion across chunk-free scopes, cold callout check blocks,
    32-byte loop alignment on Linux x86-64 GCC, `beta_lcdf`/`beta_lccdf`
    linear-space tanh-sinh quadrature (`12x–16.6x` on `cm_betadiscrete`),
    vectorized per-row `categorical_logit_glm`, `lgamma` / row-wise
    categorical / mixture optimizations, native JIT `log1m`, and trimmed
    small-model dispatch overhead (#836, #837, #838, #839, #840, #841, #842,
    #843, #844, #850).

### Features

- **webR WASM SIMD128 JIT:** Enabled the StanLIR-Core to WebAssembly SIMD128
  JIT in webR side-module builds using `wasmTable.get(ptr)` helper dispatch and
  lazy `Module.addFunction` hook installation wrapped in WebAssembly
  `try`/`catch_all`. Keeps `dyn.load()` completely `eval()`-free with clean
  interpreter fallback under strict CSP, delivering `3.1x–3.9x` faster
  gradients in webR 0.6.0/0.6.1 with bit-identical results (#853).
- **Browser demo UX overhaul:** Replaced the flat results table with a
  hierarchical collapsible parameter tree, lazy time-sliced posterior stats and
  FFT ESS (`565x` faster initial render), paginated caterpillar and 2D heatmap
  group plots, file-tree arrow-key navigation, filter/sort and Stop controls,
  discrete integer bar plots, constant-parameter plot suppression, and
  throttled worker progress updates (#831, #835, #841, #845).

### Fixes

- Hardened Python `fork()` safety, fixed WASM `scalar_math`/`Erfc` NaN-sign
  parity, fixed the `ldaK5` browser worker hang, and resolved ASan and parallel
  test flakes (`signature_refs`, `test_parfor_loops`,
  `perf_map_file_is_written_on_install`, `test_bench_interp_wasm`) (#835, #840,
  #841, #843, #853).

### Docs and internal

- Aligned speedup histograms and added wall-clock time-saved benchmark charts
  (#833, #834).
- Unified the native `stanli-compile` CLI, `KernelShape` descriptors, solver
  callback lifetimes, check protocol, TLS-free MIR lowering, and
  schema-generated scalar AD metadata (#830, #832, #836).
- Cut heavy PR CI wall time from ~62 min to ~20 min via multi-point
  `stanli_check --points` batching, PR `wasm` browser builds, `win_amd64`
  `signature_refs_smoke`, and Clang test PCH `-fno-pch-timestamp` ccache reuse
  (#846, #848).

## 0.36.0

> **Heads-up: major architectural release.** `0.36.0` replaces stanli's runtime
> engine end-to-end with **StanLIR** (a new staged intermediate representation
> and static reverse-mode autodiff pipeline), a **Cranelift native JIT** on
> macOS, Linux, and Windows, a **WASM SIMD128 JIT** in the browser, a flat
> bytecode VM, and a new standard library written directly in Stan. We ran
> extensive release qualification across all platforms—418 numerical replays,
> 19,035 Stan conformance checks, multi-platform W^X/`fork()`/soak/fuzz tests,
> and 4-chain NUTS parity against CmdStan—but because almost every layer under
> the hood changed, **please report any bugs, crashes, or unexpected results**
> at https://github.com/seantalts/stanli/issues. If you ever suspect a native
> JIT issue, setting `STANLI_DISABLE_JIT=1` falls back cleanly to the bytecode
> interpreter and is very helpful to include in a bug report.

Across the 404-model corpus against CmdStan 2.40.0 on Apple M3 Ultra, median
gradient speedup rises to **2.79x** (geomean **3.34x**), with **403 of 404**
models faster than CmdStan and a **30x** median estimated total
compile+sampling speedup. Native and WebAssembly binaries also shrink by
roughly a quarter as combinatorial C++ density templates give way to StanLIR
and the Stan-written standard library.

### Architecture & Performance

- **StanLIR + Cranelift native JIT (macOS, Linux, Windows x64):** Models lower
  once from embedded `stanc3` Portable MIR (`STANLI6:`) into StanLIR, fold
  data-only expressions and loop tables at load time, differentiate statically
  into a Joint `FwdBwd` program, and compile hot loops to native x86-64 /
  ARM64 machine code via Cranelift with 64-element SIMD register fusion and
  native `BLOCK_*` math callouts. Sampling starts immediately on the bytecode
  VM and hands off to native code mid-run with bit-identical finite results
  (#780, #787, #789, #808, #819).
- **WASM SIMD128 JIT & flat bytecode VM:** Added a zero-dependency C++
  `StanLIR-Core -> WASM` SIMD128 emitter for SIMD128-capable browsers and
  Node.js (sharing linear memory zero-copy) and replaced the recursive tree
  interpreter with a lazy flat pre-decoded bytecode VM (`VmFunc`), speeding up
  the native interpreter path by **2.76x** geomean (`29.18 -> 10.59 us/grad`)
  (#799, #824, #825).
- **Stan-Math-in-Stan stdlib + `@vjp(...)` custom pullbacks:** Over 100
  univariate and multivariate distributions now live as readable
  `.stanfunctions` in `runtime/stdlib/`, compiled via `stanc3 --stdlib` with
  `@vjp(...)` custom reverse-mode rules and automatic `Stage::Data` `propto`
  pruning (no manual `include_summand`). Pure-double dense linear algebra
  kernels dispatch directly to Apple Accelerate BLAS/LAPACK on Apple silicon
  (#810, #811, #813, #815, #816, #824).
- **Automatic within-chain parallelism (`OP_PAR_FOR`):** Eligible heavy
  independent `for` loops (above ~200 us estimated work) outline automatically
  and execute across threads with deterministic chunk reduction (#801).
- **7x Apple Silicon stack-alignment jitter fix:** Enforced 16-byte explicit
  stack-slot alignment in Cranelift so 16-byte NEON spills never straddle
  16 KB pages depending on `argv`/environment layout (`radon_county_intercept`
  -46.5%, `radon_variable_slope_noncentered` -42.6%) (#822).
- **73x faster wide-fit `stanli_diagnose()` & 28x faster `summary()`:**
  Eliminated redundant two-pass computation and shared rank-normalization
  across parallel column tiles (`5,102` columns x 4 chains x 1,000 draws:
  `22.25 s -> 0.30 s` in R with 0-ULP parity) (#824).
- **Real-world `rmsb::borm()` speedups (#807):** Inlined `@vjp` pullbacks for
  `std_normal_lcdf` and `log_inv_logit_diff` turn `rmsb::borm()` probit models
  from 1.87x slower than CmdStan into **3.0x faster** (`3.4x` faster on
  logistic) (#809, #810, #813).
- **Smaller binaries & leaner runtime:** Replaced ad-hoc `thread_local`
  scratch vectors with a unified `EvalState` `ScratchArena`, retired
  `MirInterp<var>` and legacy kernel/opcode scaffolding, and cut stripped
  `libstanli.dylib` by ~27%, `libstanli.a` by ~47%, and `stanli.wasm` by ~23%
  (#814, #821, #822, #824, #825).

### Features & Behavior Changes

- **Python inference parity:** Added `Model.fixed_param()`, `Model.laplace()`,
  `Model.pathfinder()`, and `Model.variational()` alongside `sample()` and
  `optimize()` in the numpy-only Python package (#819).
- **`cmdstanr` v1.0 & R/Python defaults (#807):**
  - `optimize_model()` (R) and `Model.optimize()` (Python) now default to
    `jacobian = FALSE` / `jacobian=False` (matching `cmdstanr` v1.0 and
    `rstan::optimizing()`); `laplace_model()` / `Model.laplace()` keep
    `jacobian = TRUE` / `jacobian=True` (#809).
  - `seed` now defaults to `NULL` (R, respecting `set.seed()` / `.Random.seed`
    discipline) and `None` (Python, fresh entropy per call) instead of a fixed
    default seed (#809).
  - R `sample_model()` supports `pars` and `include` with C-level pre-allocation
    draw filtering (#809).
- **R ecosystem & BridgeStan polish:**
  - `posterior::as_draws*` S3 methods now register automatically via
    `r/NAMESPACE` regardless of package load order (#824).
  - `bridgestan_data(whiten(...))` now preserves whitening across both Python
    and R via a single C++ manifest codec (`stanli_model_bridgestan_data`)
    (#824).
  - Partial constrained inits (`unconstrain(..., partial = TRUE)`) now run
    natively in `InitInterp` without round-tripping through `write_array` or
    JSON (#823).
- **Removed `--fast-math` mode:** Dropped fast-math mode across the compiler,
  runtime, and bindings so all runs follow one accurate numerical contract
  (#793).

### Fixes

- **JSON data loader hardening:** Guarded against malformed nested JSON,
  ragged/mixed arrays, and deep nesting (caught by libFuzzer ASan+UBSan)
  (#812).
- **Thread-scoped message capture:** Replaced process-global message capture
  with per-thread/worker-propagated `stanli_message_queue`, eliminating
  cross-talk across concurrent Python handles and BridgeStan memory retention
  (#821).
- **OCaml compiler & R bridge hardening:** Fixed 1-tuple function calls,
  left-to-right tuple/array evaluation order, `#include` file-descriptor leaks
  on compile errors, and replaced positional R bridge option lists with
  validated named lists (#820).
- **R/Python correctness & reliability:** Fixed `OptimizeResult` 2D+ reshaping,
  zero-size `Fit` indexing, post-warmup `summary()`/`stanli_diagnose()`,
  `rstan::constrain_pars()`, `laplace_whiten` locking, explicit clean refusal
  of recursive user-defined functions, and automated Windows 16/32 KiB
  probestack + `FreeLibrary` unload checks (#809, #817, #818, #823).

### Docs & Verification

- Overhauled all human-facing documentation for StanLIR (`README.md`,
  `python/README.md`, `r/README.md`, `js/README.md`, `docs/how-it-works.md`,
  `docs/lowering-walkthrough.md`, `docs/hacking.md`, and user guides), added a
  plain-English `docs/optimizations.md` and `0.36.0` breakdown in
  `docs/install-size.md`, and refreshed all 404-model corpus and
  interpreter/WASM benchmarks (#827, #828).
- Full Stan conformance suite verified **19,035** cases with **0 mismatches,
  0 crashes, and 0 regressions** (with 80-digit `mpmath` arbitration), plus
  418/418 corpus numerical replays within `1e-9` (#809, #821, #823).

## 0.35.0

Most of the models whose gradients were still slower than CmdStan's in
0.34.0 are now faster. Stanli is as fast as CmdStan or faster on 400 of the
402 corpus models, and the benchmark now measures all 402. Generated
quantities with a branch that a parameter decides no longer take time that
grows with the square of the loop length.

### Performance

- Several density kernels compute their gradients directly instead of
  building a nested Stan Math tape, with results that match Stan Math bit for
  bit: `fmax`/`fmin`, `multi_normal_cholesky` with any combination of
  parameter arguments, 18 densities and CDFs whose value goes straight into
  the target (`multi_student_t`, `wishart`, `lkj_corr` and others), and
  `gp_exp_quad_cov` of two different point sets (#738).
- Lowering gives an island adjoint code only for the inputs that a parameter
  reaches, a ternary of two cheap expressions becomes a select instead of an
  island, and retained loops cache every loop-invariant call. The gradient of
  `examplemodels_stagnant2` goes from 0.43x to 2.05x CmdStan's speed, and
  `aalto_gpareto` from 0.64x to 1.04x (#740).
- Retained loops run scalar arithmetic as fused micro-ops instead of one
  kernel call per instruction, and runs of island guards merge when the
  result is provably the same. `cm_invgaussian` goes from 0.77x to 1.17x
  CmdStan's speed (#741).
- Models that call `eigenvalues_sym` and `eigenvectors_sym` on the same
  matrix solve it once: `kronecker_gp` goes from 1.46x to 2.07x CmdStan's
  speed. The Hessian no longer stores every perturbed gradient (244 MB less
  at 4,000 parameters), and generated quantities and retained loops read and
  write single matrix and array cells faster (`write_array` of
  `covid19imperial` takes 17% less time) (#743).
- A generated-quantities loop whose branch a parameter decides, and which
  fills a vector or array, prepares and runs in time linear in its length.
  At 8,000 rows, preparation goes from 0.87 s to 0.03 s, and sampling 50
  warmup and 50 draws goes from 2.38 s to 0.035 s (#749).
- A loop that calls a function with an early return prepares 1.37x faster
  (#746).

### Fixes

- The pinned stanc3 fork carries a second batch of optimizer fixes. In the
  default mode, loop vectorization could give wrong results when a loop's
  lower bound read a variable that the loop writes, when a function returned
  from inside a loop, and when a statement read a variable declared in the
  loop body. With `fast_math`, `A * log(B)` for matrices, slices indexed
  again, and several `log(...)` rewrites changed results or errors (#747).

### Docs and internal

- The corpus benchmark measures all 402 models. Four models whose gradients
  neither engine can reproduce to 1e-9 get per-model gates that are measured
  against each engine's own sensitivity (#748). The published run and its
  charts were refreshed (#737, #742).
- The dev release is skipped when `main` has changed its workflow files
  (#739).
- Fixed CI on main: a NaN-sign check on aarch64 and conformance gates for
  `beta_lpdf` and two constructs, with a refreshed conformance baseline
  (#744, #745).

## 0.34.0

Eleven models that were slower than CmdStan in 0.33.0 are now faster than
it. DLM and HMM likelihoods, 1D integrals and ODE solvers compute their
gradients directly instead of replaying a nested Stan Math tape. Large models
that unroll long loops prepare much faster. On the refreshed corpus of 402
models, the median gradient is 2.31x faster than CmdStan (2.22x in 0.33.0),
and 390 models are at least as fast as CmdStan (374 in 0.33.0).

### Performance

- `gaussian_dlm_obs_lpdf` runs a Kalman filter on doubles and computes the
  gradient in closed form. Gradients are about 110x faster on
  `examplemodels_dlm_nile` (264 µs to 2.39 µs), 34x faster on
  `examplemodels_dlm_fx_factor` and 31x faster on
  `examplemodels_dlm_fx_equicorr`. These three models went from 0.62x to
  0.74x of CmdStan's speed to 19.6x to 77x faster than CmdStan
  (#726).
- `hmm_marginal` runs a direct forward-backward pass. The gradient of
  `examplemodels_hmm_marginal` is 4.2x faster (#726).
- `ordered_probit` no longer evaluates cold tail branches of
  `std_normal_lcdf` for ordinary inputs, and neighboring `ordered_probit`
  terms run as one vector op. This fixes a regression in an earlier release
  that made `s2_cumulative_probit` 2.75x slower; its gradient is now 7.3x
  faster than in 0.33.0. `ordered_logistic_glm` skips work for data
  predictors, so `sw_cumulative` is 3.2x faster (#726).
- `integrate_1d` runs Boost quadrature on doubles, caches the node tables
  and computes the integrand and its gradient in one pass per node. The
  gradient of `stanguide_integrate_1d_normal` is 4.44x faster (#729).
- ODE solvers compute gradients directly in more cases. The direct
  Runge-Kutta stepper now accepts right-hand sides with loops over data and
  scalar `max`/`min`, and the stiff (BDF) and Adams solvers get a direct
  double path. Gradients are 1.27x to 1.70x faster on `beeguts_guts_sd`,
  `rbioacc_odetk`, `examplemodels_ode_one_comp_mm` and
  `one_comp_mm_elim_abs` (#729).
- Preparing large models is faster. Reroll no longer rescans long runs of
  stores, `write_array` scans are memoized, and stores to elements that
  nothing reads are removed. Preparation of `examplemodels_mr_ss` goes from
  4.6 s to 91 ms, `hbayesdm_prl_rp` from 1.35 s to 153 ms and
  `examplemodels_ms` from 680 ms to 158 ms. Gradients of `examplemodels_mr_ss`
  and `examplemodels_ms` are about 2.6x faster. Structured constraint checks
  and the `prod` gradient are cheaper too (#728, #730).
- Refreshed the published benchmark corpus on all 402 models. Against
  0.33.0's published run, gradients are 1.13x faster in geomean over the 398
  models in both runs. CmdStan also timed 1.05x faster in the new run, so
  about 1.07x comes from the code. Median gradient speedup over CmdStan is
  2.31x and geomean 2.55x (#732).

### Fixes

- An init radius of 0 no longer triggers an assertion in Boost's uniform
  distribution (#731, thanks @janfreyberg).
- In R, passing a list as an unconstrained starting value now raises an
  error that points to `unconstrain()`. Before, a list of constrained values
  of the right length was read silently as unconstrained values (#725).
- ODE adjoints handle programs with no live-ins, CVODES frees its memory
  after an out-of-memory error, and the quadrature node cache has a size cap
  (#729).
- The DLM likelihood reports Stan Math's error message for a covariance that
  is not positive definite (#726).

### Docs and internal

- Release tags publish the wheels, runtime archives and browser bundle from
  the green `main` run of the tagged commit instead of rebuilding them, and
  CI drops redundant jobs and caches (#718).
- Pull requests that only publish benchmark runs skip the native build
  (#733), and the benchmark control spread floor is 4% (#732).
- Shortened the speed and testing text on the demo page and in the READMEs
  (#734).
- The R ecosystem test compares `loo` with `r_eff` on rstan versions that
  make it optional (#735).

## R package 0.33.0.1

An R-only release. It still uses the 0.33.0 runtime, so `stanli_install()`
needs no new download, and the Python and JavaScript packages are unchanged.

### Fixes

- An R error raised while a model runs, such as the limit set by
  `setTimeLimit()`, now stops the run and is raised again as that error, so
  `tryCatch(error = )` catches it. Before, it became an interrupt that could
  not be caught and ended an `Rscript` session. Ctrl-C still interrupts as
  before (#721, #724).
- `rstan::sampling()` on a `stanli_stanmodel` accepts one `chain_id` per
  chain when the ids are consecutive, such as `chain_id = 1:2` (#722, #724).
- `as_stanmodel()` takes `include_paths`. The directories are resolved when
  the model is created and kept with it, so `sampling()` and `vb()` find
  `#include` files wherever they run (#723, #724).
- `jsonlite` is now a required dependency. Users with QuickJSR but not V8
  got "there is no package called 'jsonlite'" on their first compile (#719,
  #720).

### Internal

- An `r-vX.Y.Z.N` tag publishes the R package alone, pinned to the vX.Y.Z
  runtime, after testing it against that runtime (#724).

## 0.33.0

Gradients are 11% faster in geometric mean across the corpus, driven by Apple
Accelerate dense linear algebra on macOS, faster lane-form and fused-density
kernels, analytic pullbacks, and row-private loop vectorization. The R bridge
now serializes data to JSON in C and returns draws without `aperm()`, and
multi-chain `write_array` runs across a thread pool. Two comprehensive audits
fixed memory-safety, numerical-accuracy, solver, and binding edge cases, and
the published benchmark corpus is refreshed to 402 application models (median
2.22x faster than CmdStan).

### Performance

- Large dense linear-algebra kernels (`mdivide_left_tri_low`,
  `cholesky_decompose`, matrix products, and quadratic forms) now dispatch to
  Apple Accelerate BLAS/LAPACK on macOS (#698, #700).
- Lane-form evaluation and fused-density kernels reduce overhead, add long
  density terms in 4-lane blocks, and vectorize row-private loops that write
  and read the same element (#695, #700, #707).
- Added analytic pullbacks for Gaussian-process covariances, fused CDFs,
  structured constraints, and library functions, and wired modern variadic
  Runge-Kutta ODE solvers (`ode_rk45`, `ode_ckrk`) onto the direct double
  stepper (`DirectRk`) (#711).
- Multi-chain `write_array` runs in parallel across a shared worker pool, and
  model preparation and large-data loop lowering scale faster (`#656`) (#711).
- In R, data serialization to JSON now runs directly in C instead of R loops
  and draws are transposed in C without `aperm()`, cutting R-side overhead on
  large datasets and multi-chain fits (#657, #710).
- Refreshed the published benchmark corpus to 402 application models (up from
  363 in 0.29.0): median gradient speedup is 2.22x over CmdStan (2.30x on the
  361 models shared with 0.29.0, up from 2.16x; +11.1% geomean Stanli gradient
  speedup), with 374 of 398 timed models at or faster than CmdStan (#717).

### Features

- The R package now falls back to `QuickJSR` when `V8` is unavailable (#713,
  #714).
- Builds outside CMake take the runtime version from `runtime/src/version.hpp`
  for `stanli_build_id()` (#713, #714).

### Fixes

- Fixed numerical cancellation and tail accuracy in `bernoulli_logit`,
  `neg_binomial_2_lpmf`, `inv_cloglog`, `expm1`, logistic slopes, lower-upper
  bound transforms, inverse trigonometric derivatives, and `ch11_m11_5`
  (#699, #707).
- Fixed memory safety, undefined behavior, collapse/loop lowering, and solver
  bugs across the runtime and kernels, including broadcasting shared values
  before fused slice stores (#690, #691), checking low-rank size products and
  eliminating a print-callback race (#693), rejecting `Inf` with an exponent
  in JSON data (#694), and restoring Stan Math parity for MinGW `poisson_lcdf`
  and repeated-eigenvalue `eigenvectors_sym` pullbacks (#709).
- Fixed stale adjoint registers across branch-switching repeated evaluations
  of native islands, missing shape checks and `-Inf` short-circuiting in fused
  `logistic_lcdf`/`logistic_lccdf`/`poisson_lcdf`, mid-batch `NaN` fallback
  double-counting in batched `cholesky_factor_cov`, unchecked runtime ODE
  `max_steps` casts, `HandleStack` exception safety in `stanli_hessian_with_poll`,
  and locale/UTF-8/zero-extent/high-rank array handling in the R C JSON
  serializer (#717).
- Fixed Python `whiten`/scratch lifecycle issues and JS worker leaks (#710).
- Checked the R bridge's `stanli_capi.h` copy against `capi.h` using
  `__typeof__` declarations so enum return types always match (#713, #714).

### Docs and internal

- Added `docs/stanli-compile.md` documenting the `stanli-compile` CLI and
  updated benchmark docs and generated tables for the 402-model corpus (#714,
  #717).
- Decoupled the loop-vectorization comparison in `tools/corpus_table.py` so it
  renders over covered model subsets without requiring matching per-checkout
  `libsundials`/`libtbb` archive hashes, and made `tests/test_bench_select.py`
  scale its control spread ceiling with the corpus median spread (#717).
- Added a perturbation harness for performance cliffs (#692), switched ctest
  reference checks to the MIR interpreter oracle (#697), unified per-value ULP
  and 80-digit true-value gating across platforms (#702, #705, #706, #707,
  #712), and tightened nightly fuzzing and CI workflows (#688, #694, #704).

## 0.32.0

On Windows x64 the Stan compiler is now part of `stanli.dll`, so
`stanli_model()` works on machines where security software blocked
`stanli-compile.exe`. In R, data and starting values can be written in the
forms that cmdstanr accepts, so a plain number works for `array[1] real`
again. Models with a large loop over the data slow down much less when many
chains run at once.

### Performance

- Models with a large loop over the data keep a small program for each
  chain. On the model from #657, with 12 chains at once, each chain's
  gradient is 5.76x faster (377.1 µs to 65.5 µs), and with one chain it is
  2.11x faster. With 12 chains at once, `examplemodels_probit_multi_good` is
  2.00x faster, `ch12_m12_6` 2.14x faster and `examplemodels_ms` 1.60x
  faster. On a selective benchmark of 55 models, stanli is 1.04x faster with
  12 copies at once and 1.01x faster on one thread. The generated quantities
  of `hmm_gaussian` are 2.41x slower on one chain, which adds about 0.9 ms
  per draw (#677).
- Every model now compiles with stanc3's O1 optimizations. Before, 8 models
  in the corpus and tests that would grow too large after stanc3 inlined
  their functions fell back to unoptimized code. User functions now stay
  calls in the compiled model, and stanli inlines them when it loads the
  model with the data. Over 402 corpus models, compiling is 1.14x faster,
  preparing the model 1.031x faster, the gradient 1.006x faster and the
  total estimated sampling time 1.028x faster in geomean (#672).
- Models with a scalar recursion that reads the same value several times
  have a faster gradient: `iohmm_reg` 1.83x, `examplemodels_cjs_cov_raneff`
  1.90x and `rstanarm_polr` 1.25x (#672).
- Some loops that stanli runs for many iterations at once were much slower
  than the same loop run one iteration at a time. On test programs, a loop
  that reads a matrix row at an index known only at run time is 43x to 233x
  faster, and a loop that branches only on data is 13.5x to 14x faster
  (#672).
- `mlumr_survival_mspline_relaxed` prepares in 99 ms instead of 174 ms and
  peaks at 36 MB instead of 52 MB (#672).

### Features

- The Windows x64 wheel and `stanli-runtime-windows-x86_64.tar.gz` now
  contain only `stanli.dll`, with the Stan compiler inside it, as on Linux
  and macOS. R and Python compile models in the same process and no longer
  start `stanli-compile.exe`. Windows ARM64 still has no release build
  (#676).
- stanli accepts a value whose shape differs from the declaration only by
  extents of 1. A plain number works for `array[1] real`, `vector[1]` and
  `matrix[1, 1]`, a 1 x 1 matrix for `vector[1]`, `list(1, 2, 3)` for
  `array[3] vector[1]`, and an N x 1 matrix such as `scale(x)` for
  `vector[N]`. An empty value works for any declaration of size zero. A
  transposed or flat matrix and a permuted or ragged array are still
  rejected with CmdStan's messages. The rule is the same for data and
  starting values, and in R, Python, the C API and BridgeStan (#674).
- In R, stanli reads the model's declarations and writes data and starting
  values as cmdstanr v1.0 does. `sample_cstan(init =)` also takes a number
  as the radius, a draws object from the posterior package, or a fit.
  `docs/from-cmdstanr.md` lists where stanli and cmdstanr still differ
  (#674).
- New C API functions `stanli_data_declarations_new` and
  `stanli_parameter_declarations_new` return the declarations of data and
  parameters. The ABI version stays 6 (#674).
### Fixes

- When the Stan compiler exits without printing an error, R and Python now
  say so. The R error gives the compiler's path and exit status, and two
  steps to try: install the runtime again, then check whether security
  software blocked the file. Before, R showed only "stanc produced no MIR"
  (#670).
- On Windows, compiler errors in R no longer end each line with a stray
  carriage return (#678).
- In R, these failed or gave wrong values, and now work (#674):
  - an empty `[]` starting value for a zero-size parameter of rank 2 or
    more. Because of this, the rstan adapter's
    `unconstrain_pars(constrain_pars(...))` round trip failed. loo moment
    matching and bridgesampling make that round trip for every draw;
  - partial starting values for arrays of tuples of rank 2 or more, which
    put drawn values in the wrong elements;
  - tuple parameters in the rstan adapter's `unconstrain_pars`, which were
    dropped, and the dims of a `matrix[0, 3]` in `constrain_pars`, which
    were lost;
  - factors, which were written as their labels, data frames and `split()`
    lists, which failed, and NA in real data, which gave an integer error.
- In R, `warmup = 0` with adaptation on ran at step size 1. Adaptation is on
  by default, so `sample_model(warmup = 0)` and
  `sample_cstan(iter_warmup = 0)` now stop with CmdStan's error. Pass `adapt_engaged = FALSE` to run
  without warmup. RStan-style `sampling()` still runs it, as RStan does
  (#674).
- Data errors now come in CmdStan's order. A missing variable later in the
  block was reported before a bad shape earlier in it (#674).
- C API calls that evaluate a model crashed on a thread that a binding
  started, under `STAN_THREADS`, for models that use the autodiff stack,
  such as one with `lkj_corr_cholesky`. This affected `stanli_grad`,
  `stanli_grad_err`, `stanli_constrain`, `stanli_wa_row`,
  `stanli_laplace_whiten`, `stanli_unconstrain_inits`, the samplers called
  with one thread, and BridgeStan's `bs_param_unconstrain`,
  `bs_param_unconstrain_json` and `bs_param_initialize` (#685).
- These gave wrong results:
  - a function's local that was declared without a value read the data
    variable of the same name. `foo(1)` gave 7 where CmdStan gives NaN
    (#672);
  - a density in the same loop as a call such as `foo_lp(y[n]);` was moved
    in front of the loop, so a `foo_lp` that reads `target()` read the wrong
    value (#672);
  - a loop whose `target +=` sits under a branch that never runs, such as
    `if (!prior_only) target += ...` with `prior_only = 1`, gave a log
    density that changed from run to run (8, NaN or a tiny number). The
    gradient was right (#682).
- Some models failed to load when stanc3 did not inline their functions, for
  example with `&&` or `||` on parameters, a user function call in an
  integer size or index, or a function that returns a tuple from inside a
  branch or loop. They now load (#672).
- `neg_binomial_2_lpmf`, `categorical_logit_glm_lpmf` with more than 32
  rows, and the gradient of an indexed read that a loop repeats many times
  are more accurate. In mean ULP from the exact value, the log density of
  `epinow2_estimate_secondary` moves from 94.8 to 4.3 (CmdStan 105.3), that
  of `grsm_latent_reg_irt` from 17.2 to 1.6 (CmdStan 181.5), and the
  gradient of `ldaK2` from 100.7 to 3.1 (CmdStan 113.4). `ldaK2` is also
  1.11x faster. The other values in #643 to #651 come from rounding that the
  model's own formula magnifies, in CmdStan as well (#679).

### Removed

- The O1 fallback is gone, because every model now compiles at O1. So are
  `STANLI_NO_O1_FALLBACK`, `o1_fallback` in `stanli-compile --messages-json`,
  `STANLI_COMPILER_O1_FALLBACK` in C, `O1FallbackWarning` in Python, the
  `stanli_o1_fallback` condition class in R and `o1Fallback` in npm (#672).
- stanli reads only portable MIR. Other text is rejected with "mir: not
  portable MIR". This includes the output of stock stanc's
  `--debug-optimized-mir` and `--debug-transformed-mir` given to Python
  `Model(mir=...)`, R `stanli_model(mir = ...)`, npm `mir` or BridgeStan's
  `bs_model_from_mir`. The installed header `stanli/sexp.hpp` is removed
  (#672).

### Docs and internal

- The README was revised (#681).
- The stanc3 pin moves to seantalts/stanc3 b7997915, with three fixes to the
  fork. stanli's tests use `tests/fixtures/*.mir`, `tools/gen_fixtures.sh`
  takes `STANLI_CHECK` instead of `STANC`, and `stanli_check --stanc` and
  `stanli_run --stanc` are removed (#672).
- New developer switches `STANLI_REGION_MAP=all`, `STANLI_PROGRAM_BUDGET`,
  `STANLI_LOOP_BUDGET` and `STANLI_UNROLL_CEILING` (#677).
- `tools/dev_setup.sh` works from Git Bash on Windows (#676).
- Fixes to CI, to the nightly conformance run against Stan Math, and to the
  fuzzer (#664, #680, #682, #684).

## 0.31.0

33 more `_rng` functions run, including `multinomial_rng`, and R can start
WALNUTS from Pathfinder. An audit of the runtime found thirteen wrong
results or crashes, and this release fixes all of them. Starting values and
data are now checked as CmdStan checks them, and a model's `fatal_error()`
ends sampling as it does in Stan.

### Performance

- When stanli merges a loop into one vector operation, the gradient no
  longer adds the terms in one serial chain, and sums of more than eight
  terms are added pairwise, as in Stan Math. Per gradient, the `earn` and `logearn` models are 1.32x
  to 1.43x faster, `nes`, `kidscore` and `radon_pooled` 1.37x to 1.46x
  faster, and `arK` 1.29x faster. Over the corpus the
  gradient is 1.01x faster in geomean (#629, #637).
- A merged group of operations can now take more than six inputs. The
  `hmm_drive` model compiles to 75 ops instead of 19,955, and
  `hmm_gaussian` to 92 instead of 43,424, and the HMM models have a
  gradient that is 1.23x to 1.31x faster (#629).
- `mlumr_survival_mspline_relaxed` prepares 2.9x faster and
  `ctsem_ctsm_post4_100` 1.80x faster. Each `if` and inlined call during
  preparation no longer copies the data, which used 2.8 MB to 9.0 MB on the
  test programs and now uses 256 kB (#629).
- Loops in generated quantities that need no gradients use bounded
  temporary memory. On a covariance model with N = 256, peak memory falls
  from 364 MB to 187 MB, and the first draw is written in 14 ms instead of
  64 ms (#659).

### Features

- 33 `_rng` functions that stanli did not support now run compiled,
  including `multinomial_rng` (#660). The cross-covariance forms of
  the GP kernels run too. `bernoulli_logit_glm_rng` with a row-vector
  design, the array-of-vectors forms of `multi_student_t_rng`, and the
  cross form of `gp_dot_prod_cov` are still unsupported (#629).
- In R, `sample_walnuts(pathfinder_init = list(...))` starts WALNUTS chains
  from Pathfinder draws, as `sample_model()` does (#658, #659).
- `show_messages = FALSE` silences sampler notices and the model's own
  `print()`. Sampler notices now print at `refresh = 0` (#629).
- New C API functions. `stanli_grad_err` and `stanli_eval_status` say why an
  evaluation failed. `stanli_n_output_columns` and
  `stanli_output_column_name` name the output columns. Optimization,
  Pathfinder starts and the Hessian can be interrupted.
  `stanli_laplace_whiten` builds the Laplace whitening that R and Python
  each used to build on their own. The ABI version stays 6 (#629).

### Fixes

- `sum()` and `mean()` of more than 32 values use a compensated sum, which
  stays accurate when the terms cancel. The column means that brms uses to
  centre predictors are now 0.002 ULP from the exact value instead of 1 ULP
  (#639).
- A model's `fatal_error()` now ends sampling. NUTS and WALNUTS treated it
  as a rejected proposal (#629).
- A local variable that one branch on a parameter leaves unassigned no
  longer reads as NaN. stanli now raises an error that names the variable
  (#629).
- These gave a wrong log density (#629):
  - a `target += lp` that appears twice in a loop, which was counted once;
  - an assignment that an optimization dropped although a later statement
    still read it;
  - `x[2:4] = x[1:3]` inside a branch on a parameter;
  - `gp_exp_quad_cov` with an array of length scales, which used only the
    first one;
  - one shape of loop that carries an integer from one iteration to the
    next.
- These were accepted where Stan raises an error, and now raise one (#629):
  - JSON data or starting values with the wrong shape. Starting values now
    need the declared dimensions, as in CmdStan; flat values are no longer
    accepted;
  - a length-1 vector in a density where a scalar size does not match;
  - `theta[4:]` past the end of `theta`.
- These failed to load and now load (#629):
  - zero-length bounds and multipliers;
  - an integer error such as `5 %/% 0` in a branch that never runs. It now
    fails only if the branch runs;
  - an overloaded container function with an early `return`.
- A user function with an early `return` in both arms of an `if` evaluated
  the condition twice (#629).
- `mean()`, `sd()` and `variance()` of an empty vector crashed or gave the
  wrong error (#629).
- `stanli_optimize` and `stanli_pathfinder_inits` crashed when they were
  called from a thread that had never evaluated a model (#629).
- In R and Python, `adapt_engaged` is now on unless warmup is 0. In Python,
  each `Model` has its own lock (#629).
- In webR, loading stanli no longer breaks compiled rstan models from other
  packages such as RBesT and OncoBayes2. The webR runtime exported its copy
  of Stan Math, Eigen and Boost, and those models then ran on stanli's copy.
  It now exports only stanli's C API (#652).
- `loo()` on a stanli fit now passes `cores` to `loo::relative_eff()` too,
  so `loo(fit, cores = 1)` no longer forks R when `mc.cores` is above 1
  (#641, thanks @VisruthSK).

### Docs

- TESTING.md now starts with one rule. Every value of every model must be
  within 10 ULP of CmdStan, or `tests/ulp_ledger.json` must list it with the
  measured distance and the cause. The page says which platforms enforce the
  rule.
- TESTING.md has a generated table of every corpus model. For each model it
  shows how far CmdStan and stanli are from an 80-digit evaluation, in ULP,
  and how far stanli may be from CmdStan. This table replaces the one in
  `docs/corpus-status.md`.
- Three topics moved from TESTING.md to `docs/hacking.md`: how to update the
  ULP ledger, which tests need developer switches, and which checks to run by
  hand.

### Internal

- Each entry of `tests/ulp_ledger.json` has a new `closer` field. It says
  which engine is closer to the 80-digit value: `stanli`, `cmdstan` or
  `unknown`. The ledger is now schema 2.
- `tools/hp/accuracy.py` measures how far CmdStan and stanli are from the
  80-digit value for every corpus model. It writes
  `docs/internal/artifacts/accuracy.json`.
- `tools/corpus.py` prints its report and no longer writes
  `docs/corpus-status.md`.
- The corpus has 39 more models (414 in total), from the Stan example
  models, the Stan User's Guide, hBayesDM, bmgarch, walker and bayesdfa
  (#629).
- The ULP gate scales each difference by the largest magnitude computed
  beside the value, and only `verify_refs.py` writes the ledger. Ledger
  entries have a platform field and a stale check (#629, #630).
- `ProgramCompiler` moved from a 5,451-line header into six source files
  (#629).

## 0.30.1

R users can install the development version from main with a runtime built
from the same commit. Each release now includes the compiler that turns Stan
source into the portable format this release's runtime reads.

### Features

- `stanli_install("dev")` downloads a runtime built from the same commit as
  an R package installed from main with `remotes::install_github()`. CI
  publishes one for each main commit and keeps the newest 10 (#616).
- Each GitHub release includes `stanli-compiler.js`, the JavaScript build of
  stanli's Stan compiler, and a `.stamp` file that records the stanc3 commit
  it was built from. A build system can use it to compile `.stan` files for
  the runtime from the same release without OCaml (#624, #625).

### Fixes

- For a model with no parameters, sampling and the BridgeStan density and
  constrain functions copied zero bytes from a null pointer. That is
  undefined behavior in C, and UBSan on Linux reported it. Those copies are
  now skipped (#621, #625).

### Internal

- The vendored headers moved from `runtime/third_party` to `runtime/ext`
  (#622, #625).
- `LICENSE` now includes the MIT notice for the vendored walnutpie sampler
  (#623, #625).

## 0.30.0

Large ragged models use much less memory while writing draws, and R can
sample with WALNUTS. The thread count is now set only when a model is built.

### Performance

- A user's large occupancy model used about 7 GB per chain, against 130 MB in
  CmdStan, mostly for the program that writes each draw. Four chains now peak
  at 4.6 GB instead of 27.6 GB. More loops in generated quantities stay loops
  (6.1M ops become 1.7M), that program stores no gradients and reuses memory
  between values, and chains share one copy of it when copies would take
  1 GiB or more. Preparing it takes 5.6 s instead of 11.7 s, and the draws
  are unchanged. iohmm_reg writes draws 1.40x faster (#608, #614).

### Features

- `sample_walnuts()` in R runs the WALNUTS sampler and returns a
  `stanli_fit`. Chain c uses the same seed stream and starting point as NUTS
  chain c. Chains run one after another, and WALNUTS reports no divergences,
  tree depth or metric (#612).
- `gp_periodic_cov` is supported (#609, #612).

### Fixes

- `stanli_model(threads_per_chain = 4)` followed by `sample_model(m)` sampled
  on one thread, and Python's `Model.sample()` did the same. Every method now
  uses the count that the model was built with. `threads_per_chain` on
  `sample_model()`, `sample_more()` and Python's `sample()` is deprecated:
  when it differs from the model's count, it warns and rebuilds for that run
  (#612).
- Generated quantities with a local sized by an integer that an earlier loop
  counts ran in the slow per-draw interpreter. They now compile (#614).

### Internal

- A benchmark publish can replace the models that were timed while the host
  was busy with a rerun of exactly those models (#610). The corpus benchmark
  is republished at 0.29.0 (#611).

## 0.29.0

brms categorical, multinomial, hurdle and `threading()` models are much
faster, and so are long hidden Markov models. A new test that runs random
programs found several rare wrong answers, which are now fixed.

### Performance

- brms models written with `threading()` now vectorize like the same models
  without it, and they are 1.75x to 2.8x faster per gradient (#593).
- brms categorical and multinomial models with 20 categories were 1.5x to
  2.1x slower than CmdStan and now match or beat it (#593). After that, a categorical
  gradient takes 4.41 ms instead of 6.75 ms (#600) and then 3.01 ms instead
  of 4.60 ms (#602). CmdStan takes 8.33 ms. A multinomial gradient takes
  4.88 ms instead of 11.66 ms (#600), and the corpus model `s2_multinomial`
  samples 3x faster.
- Hurdle models no longer add thousands of identical terms one at a time, so
  `aalto_poisson_hurdle` is 3.7x faster. Over 362 corpus models, gradients
  are 1.056x faster, and `dogs_hierarchical` is 1.69x faster (#593).
- Large serial loops in the log density now stay loops when that is cheaper
  than unrolling them. hmm_gaussian and iohmm_reg with 8000 time steps are
  1.28x and 1.38x faster per gradient, and a user's large occupancy model
  takes 25.1 ms per gradient instead of 40.5 ms, about the same as CmdStan
  (#605, #606).
- Models with deep chains of user function calls compile much faster: a
  chain 18 calls deep compiles in 8 ms instead of 34.5 s (#598).

### Fixes

- A fuzzer that compares stanli with and without stanc3's optimizations found
  wrong values in rare programs. For example, `cauchy_lupdf` inside a user
  `_lpdf` function returned 0, an `_rng` call in an `&&` condition drew twice,
  and an unused assignment skipped its size check and did not throw. All of
  the wrong values that it found in 20,000 programs are fixed, and stanli
  refuses 2,026 of those programs instead of 6,291 (#591, #596).
- The log density of brms hurdle_poisson models is now 3 to 56 ULP from an
  exact reference, down from up to 1,267 ULP (#593).
- Programs with recursive user functions no longer crash with a stack
  overflow on Windows (#601).
- A model could crash, or read past the end of an internal table, when stanli
  could not prepare one statement in generated quantities and fell back
  (#599, #604).
- In R, the package now says when it and the runtime come from different
  commits, and shows the `@*release` install line. A failed download now
  names the URL and the error (#605).

### Docs

- The contributor guide describes how to benchmark a change on only the
  corpus models that it affects (#602).

### Internal

- The stanc3 fuzzer runs every night and opens an issue for each new kind of
  wrong answer (#597). PR builds skip installing nutpieR (#592), and the cache
  pruner deletes the caches of deleted branches (#603).

## 0.28.1

`reduce_sum` now runs in parallel on many more models, and a long brms sum is
much faster per gradient.

### Performance

- A brms model with more than 10 varying-effect terms per observation was
  about 17x slower per gradient than one with 10. With 11 terms a gradient
  now takes 0.47 ms instead of 7.85 ms (#571).
- `reduce_sum` now runs in parallel when the partial sum fills local arrays
  element by element. Of 29 brms `threading()` models that used to run on one
  thread, 28 now run in parallel, and so does the occRS occupancy model (#571, #577).
- `ordered_logistic` loops in cumulative brms models now run as one density,
  so with 8 categories a gradient is about 2x faster.
- Models with many generated quantities compile faster: a model with 3200
  small loops compiles in 4.3 s instead of 11 s (#583). Data preparation for
  the beta_neg_binomial cdf models is 1.4x faster (#582).

### Fixes

- A function that returns an empty array of matrices, for example
  `array[0] matrix[R, S]`, no longer fails with "assignment logical view
  mismatch" (reported on #568). Assigning an array of the wrong size to an
  empty array now raises CmdStan's size error instead of being accepted.
- When `threads_per_chain` has no effect, the note now says why each
  `reduce_sum` call runs on one thread, instead of saying the model has no
  `reduce_sum` call (#577).
- write_array no longer fails with "unknown variable ..._1dim__" when a
  model-block local and a generated quantity share a name.
- A vectorized `student_t_lccdf` in transformed data now returns the sum over
  its elements, not just the first.
- In R, `launch_shinystan()` and `shinystan::as.shinystan()` accept a
  `stanli_fit` directly (#585).

### Docs

- The corpus benchmark tables are republished at 0.28.0, with 16 more models
  from CRAN packages.

### Internal

- PR builds keep their compiler cache, and PRs that change only the R
  package test against main's runtime instead of rebuilding it.

## 0.28.0

Models that use Stan tuples now compile and run.

### Features

- Tuples work in every block: as data, parameters, transformed parameters,
  generated quantities and locals, as arrays of tuples, and as the return
  type of user functions. `qr`, `qr_thin`, `eigendecompose_sym`, `svd` and
  `csr_extract`, which return tuples, work too (#567).
- Tuple output columns use cmdstanr's names in R and CmdStanPy's in Python.
  In Python, `stan_variable()` returns tuples, and in R,
  `metadata()$stan_variables` lists each tuple once under its own name.
- Tuples that hold complex numbers, and the Laplace functions that take
  tuples, still stop with an error.

### Fixes

- An `_rng` call whose result is never used is no longer removed, so the
  draws after it match CmdStan's.

### Docs

- The user docs are rewritten in plainer language (#572).

## 0.27.0

You can now continue sampling from an existing fit, see divergence counts
while chains run, compute bridge sampling estimates from R, and try
experimental Laplace whitening for models with random effects. Models from
nine CRAN packages joined the CmdStan replay, which found and fixed several
`lp__` constant and compile bugs. stanli no longer falls back to stock
stanc when its own compiler is missing. The R package and runtime must be
updated together.

### Performance

- ctsem's generated quantities are compiled instead of interpreted. Each
  saved draw is about 250x faster on `ctsem_ctsm`.
- Preparing models with early returns, `break` or `continue` in loops, or
  long chains of grouped loops no longer slows down sharply. On one machine,
  covid19imperial v2 and v3 prepare 5.5x faster and each saved draw is 2.6x
  faster, with peak memory down from 469 MB to 131 MB. `gpcm_latent_reg_irt`
  prepares 5.2x faster and `grsm_latent_reg_irt` 8.5x faster.
- Preparation keeps fewer copies of the data. A GLM with 100 predictors and
  160,000 rows peaks at 774 MB instead of 1,020 MB.
- `multi_normal_cholesky` with a data Cholesky factor no longer allocates.
  OncoBayes2's gradients are 1.04x to 1.09x faster.
- Compiling is faster for models with many inlined function calls:
  `cm_rdm` 1.69x faster, OncoBayes2 1.40x to 1.53x faster.

### Features

- `bridge_sampler(fit)` works on a stanli fit in R, without rstan. It
  needs the full log density, and `~` drops constants as in rstan, so write
  the model with `target +=` (#559).
- R `sample_more(fit, samples = ...)` and Python
  `model.sample(continue_from=fit, samples=...)` continue sampling where the
  chains stopped and return a new fit with the draws appended. 1000 then
  1000 more samples give the same draws as one run of 2000 (#553).
- Experimental Laplace whitening (#540). `laplace_whiten(model)` in R and
  Python builds a model whose parameters are whitened by a sparse factor of
  the Hessian at the marginal mode, and every algorithm runs on it. Mark
  random effects with the new `@latent` annotation, or pass `latent =`.
  The default sampler doesn't change. Compare against one default fit
  before relying on it.
- Sampling progress shows each chain's divergences and max-treedepth hits
  so far, once either is non-zero (#552).
- The browser demo's editor highlights Stan syntax, shows line numbers,
  marks the line of a compile or data error, and runs on Cmd/Ctrl+Enter.
- `allow_interpreter = FALSE` (R) and `allow_interpreter=False` (Python)
  make building a model an error, naming the parts, when part of it would
  run through the much slower interpreter.
- C API (ABI 6): the progress callback gains `n_divergent` and
  `n_max_treedepth`, and `stanli_sample_opts` gains resume buffers, with
  `stanli_resume_size()`. Compiler messages come back typed, with a kind
  (warning or O1 fallback notice), and output variables come with their
  dimensions.

### Fixes

- A `return` inside a `while` loop in a user function returned the value
  of the function's last `return`. This came from stanc3's `--O1` inliner,
  and stanli now builds stanc3 from a fork that fixes it.
- `lp__` kept constants that CmdStan drops under `~` for `wishart`,
  `inv_wishart`, `lkj`, `multinomial`, `multi_gp` and `wiener`, for
  densities inside user functions stanc did not inline, and in `_lp`
  functions. `lp__` values for these models change and now match CmdStan.
- The `inv_wishart` gradient for `nu` was 32 ULP off.
- `multi_gp` used the wrong covariance size when `y` was not square.
- A model with an overloaded user function in a parameter bound failed to
  load.
- These failed to compile and now do: `void` function calls as statements
  and inside parameter-dependent branches, returns inside
  parameter-dependent branches and loops, `rep_vector` slices without a
  static shape, and an integer set under a runtime condition and then used
  as a loop bound.
- A model could crash when a local in one block reused a name from an
  earlier block and had no initializer.
- Internal errors in the samplers, Pathfinder, the gradient and the init
  search were treated as rejected proposals, so sampling went on around a
  bug. They are now reported.
- When the R package came from a GitHub commit newer than the latest
  release, loading failed with advice to rerun
  `stanli_install(overwrite = TRUE)`, which fetched the same mismatched
  runtime again. The error now says to install the released package (#570).
- BridgeStan data containing NaN or Infinity failed to load.
- Pathfinder reported a small ELBO as -0.000000.
- A density used only through a `foo_lupdf` callback was dropped, and
  `reduce_sum` then failed with "unknown partial-sum function".
- A void function named like a C++ keyword failed with "unknown function".
- A zero-size output ahead of a generated quantity could mislabel a column.
- Generated-quantities `multi_normal` with data arguments now matches
  CmdStan's values exactly in most cases (1 to 4 ULP changes).
- `print` in the data block printed once for two declarations with the same
  size expression, and a failing dimension check skipped prints CmdStan
  makes first.

### Internal

- The CmdStan replay covers 366 models, including 19 from rstanarm,
  multinma, EpiNow2, mlumr, rbioacc, BeeGUTS, hdbayes, EcoEnsemble and
  OncoBayes2. A model that falls back to the interpreter without being
  listed now fails it.
- Republished benchmarks: median gradient 2.17x faster than CmdStan.
- Each test oracle has one mechanism, about 20,000 fewer lines.
- Information that used to travel as encoded text or sentinel values now
  travels as typed data, from the compiler through the C API. Portable MIR
  moves to version 4.
- stanc3 is pinned to the fork, which adds declaration annotations to stanc3
  master, and built with
  OCaml 5.5.2. Wheels and runtime tarballs no longer ship stock `stanc`.
- Developer `STANLI_*` switches are compiled out of release builds.
  `STANLI_NO_INTERPRETER`, `STANLI_ISA`, `STANLI_NO_FUSED_DENSITY` and
  `STANLI_NO_O1_FALLBACK` still work.

## 0.26.0

stanli now runs stanc3's own test models against CmdStan, which found and
fixed several wrong answers and missing checks and added about 30 library
functions. nutpie is a supported sampler, warmup can adapt the step size
alone, and the Hessian is available at a point. The R package and runtime
must be updated together.

### Performance

- Calls through the BridgeStan interface, which nutpie and walnutpie use,
  no longer slow down as more chains run at once. On eight schools a
  gradient took 1,661 ns per thread at 4 threads and 2,919 ns at 8; it now
  takes 129 ns and 199 ns, 13x and 15x faster. Models with many parameters,
  such as radon, were not affected.

### Features

- nutpie can sample stanli models. In R, `sample_nutpie()` runs nutpieR
  (1.9.0 or later, from andytimm's R-universe) and returns a `stanli_fit`;
  `bridgestan_data()` and `stanli_build_id()` give what other BridgeStan
  clients need. Python has `bridgestan_data()` and `runtime_path()`.
  `sample_model()` stays the default sampler.
- `adapt_metric = FALSE` in R `sample_model()`, Python `Model.sample()` and
  the C API keeps the metric you pass and adapts only the step size during
  warmup. The rstan-style `sampling()` takes it as `control$adapt_metric`.
  On a 150-dimensional random walk, a dense metric from the Hessian at the
  mode with step-size-only warmup gave 2.0x the ESS per second of the
  default diag_e sampler (#539).
- `log_prob_hessian()` in R, `Model.log_prob_hessian()` in Python and
  `stanli_hessian` in the C API return the Hessian of the log density at a
  point, with the Jacobian included, as Stan's `laplace_sample` computes it.
- These now run; stanli refused them before:
  - `min`, `max` and boolean operators on parameters
  - user functions called as statements, and overloaded ODE right-hand sides
  - integer GLMs with a row-vector design matrix
  - `jacobian +=`, `fatal_error` and `eval`
  - column and row stochastic matrices
  - about 30 library functions, including `determinant`, the `qr_*`,
    `hypergeometric_*`, `hmm_*` and `csr_*` functions,
    `gaussian_dlm_obs`, and the wiener lcdf and lccdf.
- On an `as_stanmodel()` model, `sampling()` and `vb()` handle a model that
  fails to build, or a bad `control` entry, as rstan does: the error goes
  to stderr and they return an empty fit. RBesT's and OncoBayes2's tests
  depend on this.

### Fixes

- `multi_student_t` kept its normalizing constants under `~`. They are now
  dropped, as in CmdStan.
- `*_unconstrain` returned infinity for a parameter with an infinite bound.
- Sized assignments were checked only in transformed data. They are now
  checked in every block.
- Checks were missing for `lb_free`, `ub_free`, `lub_free`, `lub`, `offset`
  and `multiplier`.
- Transformed parameters and generated quantities that use `target()`
  were written to the draws with a value different from CmdStan's.
- Integer densities over empty containers threw. They now return 0.
- `print` and `reject` flattened containers. They now print them as Stan
  does.
- Complex arrays in generated quantities were written as one column per
  element. They are now refused until complex numbers are supported.
- Data for a variable named `class` was looked up under stanc's internal
  name and not found.
- Runtime errors use Stan Math's wording. Before, some used stanli's
  internal terms, such as `Plus__: incompatible logical views`. Size errors
  in `multi_normal` and in `head`, `tail` and `segment` are raised when the
  statement runs, as in CmdStan. Before, they stopped the model from
  building.
- Packages that vendor stanli's runtime sources without `data.cpp`, such
  as stanr, load again. They failed with an undefined symbol since 0.22.1.
  On Windows, R's toolchain builds them again.
- Density kernels compile with GCC and `-fsanitize=undefined`.
- `stanli_check` prints non-finite values as `nan`, `inf` and `-inf` on
  every platform. On Windows it printed `-nan(ind)`, which Python could not
  read.

### Docs

- TESTING.md is shorter, and the material on benchmarking a change moved to
  the end of the benchmarks page.

### Internal

- The C ABI version goes from 2 to 3, because the metric options gained a
  field. An R package from before this release refuses a newer runtime,
  and the reverse, with the existing version-mismatch error. Update both.
- ctest runs stanc3's 1,244 valid test models against recorded CmdStan
  results and its 1,191 invalid ones against stanc's error text. 846 valid
  models match CmdStan's log density, gradient and write_array at 5
  points, 257 throw the same error, and the 135 that differ are listed
  with a cause in `tests/stanc3_good/ledger.json`. Not yet covered:
  complex numbers, tuples and `laplace_*`.
- The corpus benchmark checks only the log density for kronecker_gp, whose
  gradient depends on eigenvector rounding in CmdStan too.
- CI: the R checks and R ecosystem jobs list andytimm's R-universe for
  nutpieR, the ThreadSanitizer job has more time, and the stanr job is
  pinned to a stanr commit that builds against Stan 2.40.

## 0.25.0

Faster first gradients and preparation on large models, clearer errors and
sampling warnings in R and Python, and fixes for wrong answers from integer
arrays filled one row at a time and from in-place writes inside long loops.

### Performance

- The first gradient of a model that scans a data table inside a long loop,
  such as ctsem's `ctsm.stan`, is about 2.3 times faster. At 4,000 rows it
  fell from 12.5 s to 5.4 s. Each scan's decisions about the data are made once
  per distinct input and reused. Log densities, gradients, warm gradient time
  and preparation time are unchanged, and peak memory grows by about 2 MB.
  `STANLI_NO_DATA_LOOP_MEMO=1` turns it off.
- Models that repeat the same loop body for many subjects, such as ctsem,
  reuse the work of earlier subjects when building later ones, so the first
  gradient is faster. On the ctsem model from Stan Discourse thread 41545 it
  fell from 5.33 s to 1.34 s with 10 latent states, and from 44.9 s to
  8.51 s with 20. Warm gradients and results are unchanged. Peak memory at
  20 latent states grows from 8.95 GB to 9.27 GB.
  `STANLI_NO_STRUCTURED_FRAME_INSTANCE=1` turns it off.
- Building a model prepares generated quantities on a second thread while it
  prepares the log density, when the model is large enough. Model
  construction on the same ctsem models is 1.6 times faster (4.35 s to 2.71 s
  at 20 latent states), and peak memory during construction rises from
  310 MB to 416 MB. `STANLI_PARALLEL_WA=0` turns it off.
- `csr_matrix_times_vector` now takes time proportional to the size of the
  matrix. Before, it grew with the square of the number of rows. On a ctsem
  variant that builds a 55 x 55 matrix from a 3,025-row sparse product, a
  warm gradient fell from 47.9 s to 0.29 s, the first gradient from 52.2 s to
  2.9 s, and peak memory from 69.2 GB to 1.4 GB. Log densities are bitwise
  unchanged; the gradient with respect to the vector is summed in a
  different order, so it rounds differently.
- Preparation time now grows linearly with model size for models with many
  generated quantities, transformed parameters, individually declared
  constrained parameters, or loops and branches in generated quantities. At
  3,200 statements: 3,200 generated-quantities statements went from 2.83 s to
  0.043 s, 3,200 `real<lower=0,upper=1>` parameters from 2.03 s to 0.171 s,
  and 3,200 `while` loops in generated quantities from 10.78 s to 0.140 s.
  Preparation time over the corpus is unchanged.
- OncoBayes2's `blrm_exnex` model no longer falls back to the interpreter
  for its generated quantities. Sampling 1,000 warmup and 1,000 draws went
  from 0.338 s to 0.053 s for one agent and from 1.58 s to 0.371 s for two
  drugs.

### Features

- When a proposal is rejected during sampling, for example because a
  transformed parameter is outside its bounds, stanli prints CmdStan's
  "Informational Message: The current Metropolis proposal is about to be
  rejected" notice with the reason, prefixed `Chain [n]`. These print only
  when `refresh > 0`, as in CmdStan, and Stan's own warmup notices now
  appear too.
- Python `Model.sample()`, R `sample_model()` and R `sample_cstan()` print
  the same warnings after sampling: divergences, maximum treedepth hits,
  chains with E-BFMI below 0.3, and a link to
  https://mc-stan.org/misc/warnings. Asking for `threads_per_chain > 1` on a
  model without `reduce_sum` prints a note.
- Model `print()` output, sampler progress and these warnings now go through
  R's console and Python's `sys.stdout`. `capture.output()`, `sink()`,
  knitr, `redirect_stdout` and Jupyter cells capture them, and in RStudio,
  Positron and Jupyter they no longer land in the terminal.
- stanc3's warnings, such as "Empty model detected", are shown once: as a
  `RuntimeWarning` in Python and a `warning()` in R. Syntax and type errors
  name the model file when you passed one.
- Data may leave out a variable whose declared size is zero, as CmdStan
  allows. With `int K; vector[K] x;` and `K = 0`, `x` can be omitted.
- `to_int`, `to_array_2d`, integer reads of 3-D int arrays, and multi-index
  reads of multi-dimensional arrays now run. They were refused before.

### Fixes

- Filling a 2-D int array one row at a time (`idx[i] = {...}`) left later
  integer reads of it returning -2147483648. Depending on where the array was
  used, this gave wrong loop bounds and silently wrong posteriors, missing
  generated quantities, or an out-of-bounds error. OncoBayes2's `blrm_exnex`
  model hit all three (#523).
- A loop with at least 32 iterations and a branch on a parameter could give
  wrong gradients and log densities with default settings when it wrote a
  vector or matrix element in place after passing the container to a call
  such as `normal_lpdf`. One reported model gave a gradient of 67.44 where
  the correct value is 124.076.
- `dims()` of an empty outer array returns `{0}`, as Stan does. It returned
  the inner sizes too, such as `{0, 4}`.
- A model whose generated quantities fail at every probe point is now
  refused with the error from the generated quantities. Before, sampling
  warned and returned draws without transformed parameters or generated
  quantities.
- Missing data gives one error that names every missing variable in
  declaration order, for example `missing data for I, y, x; the data must
  give every variable in the data block`. Before, the error named one
  variable in internal terms, such as `size expression needs unknown int I`.
- Sampling and optimize arguments are checked with clear messages, such as
  "chains must be an integer >= 1" and "delta must be between 0 and 1".
  Before, Python `chains=0` returned a fit with no chains, R ran one chain,
  `delta=1.5` and `thin=0` were accepted, and an R `seed = "a"` became `NA`.
  The C API returns an error for out-of-range `chains`, `thin`,
  `max_depth`, `chain_id` or optimize `iter`, where it used to replace them
  silently. Python `inits` given as a dict raises a `TypeError` that points
  to `model.unconstrain()`.
- Copying or pickling a Python `Model` is refused. A copy used after the
  original was freed could crash the process. Calling a method on a freed
  model raises "stanli model handle is no longer valid", as R does.
- Error messages no longer start with internal stage names such as
  `stanli compile:` or `stanli prepare_data:`. Unsupported types are named
  in plain words, for example `complex numbers are not supported yet (in
  variable z)`.
- In R, `data =` given the path of a missing `.json` file reports `data file
  not found: <path>`. It was parsed as inline JSON before.
- In R, compiled code left over from an older stanli (for example after
  updating the package while it was loaded) is reported with a message to
  restart R. Before, it failed with a missing native routine such as
  `"stanli_r_stan_to_mir" not resolved` (#516).
- A single expression with more than about 1,100 terms, such as a long
  literal sum, no longer crashes the process. Sums of 20,000 terms prepare
  and run, and anything deeper than the stack can hold is an error saying
  the program is nested too deeply. Programs nested more than 256 levels
  deep are a few milliseconds slower to prepare (14 ms to 23 ms at 1,000
  terms). On Windows the helper threads keep the calling thread's
  floating-point precision, so results do not depend on which thread
  prepared the model.

### Docs

- The benchmarks page has one summary, defines total sampling once, and
  summarizes the loop-vectorization comparison. Fast mode leads with the
  median. Contributor benchmarking material moved to TESTING.md.

### Internal

- Source builds use `-DSTANLI_EMBED_STANC=ON|OFF` in place of
  `STANLI_STANC_EMBED_OBJ` and `STANLI_OCAML_STDLIB`. Configure checks that
  the embedded compiler object matches the current tree and fails with the
  rebuild command when it is stale. The object lives in
  `deps/stanc3/embed/<key>/`, keyed by its inputs, so worktrees with
  different compiler sources no longer overwrite each other's.
- Windows x64 development builds keep their C++ exception tables intact, and
  macOS host tools link a zstd built for the same minimum macOS version.
- CI jobs have time limits, network fetches retry, and the changelog is now
  written at release from the merged pull requests.

## 0.24.0

Run RStan-style sampling and variational inference on Stanli, pass richer
R data, and run more Stan models without source workarounds. The macOS
arm64 packages also prepare large ctsem models faster.

### Features

- `as_stanmodel()` wraps Stan code, a `.stan` file or an rstan `stanmodel`
  so that `rstan::sampling()` and `rstan::vb()` run on stanli and return a
  `stanli_stanfit`. It follows rstan's arguments, including `init` in all its
  forms, `pars`, `include`, `control`, `cores` and `algorithm = "Fixed_param"`;
  unsupported arguments and `control` entries are errors that name them, and
  `optimizing()` is an error that points to `optimize_model()`. Precompiled
  models inside other packages, such as rstanarm, are not supported.
- `as_stanfit(x, plain = TRUE)` returns an object of class exactly `stanfit`,
  for code that checks the class by equality. It keeps the draws and drops the
  model.
- `sample_model()` takes `chain_id`, the id of the first chain, as CmdStan
  does. Chains are labelled `chain_id`, `chain_id + 1`, ... in the progress
  output, the fit, `as_stanfit()`, `as_rfit()` and `as_cstanfit()`, and each
  chain uses that id's random stream. Four chains run together give the same
  draws as four one-chain runs with `chain_id = 1:4` and the same seed. This
  also applies to `fixed_param = TRUE`. With `pathfinder_init`, the starts of
  all chains come from one Pathfinder run seeded by the first chain's id.
- Data given to `stanli_model()` can be an R array of any rank, not only
  vectors and matrices, and an unnamed list is written as an array of its
  elements. A list of matrices is `array[K] matrix[N, M]`, and a list of
  vectors is `array[K] vector[N]`. Before, three-dimensional arrays were
  refused. Arrays with a zero-length extent are written correctly.
- `parameter_names(model)` lists the variables declared in the `parameters`
  block. `scalars = TRUE` gives one name per scalar element, such as
  `"sigma[1]"`.
- `unconstrain()` takes `ignore_unknown = TRUE` to drop list entries that are
  not declared parameters, such as transformed parameters, instead of
  refusing them. The result is what `sample_model(init = )` takes.
- `sort_asc`, `sort_desc`, `sort_indices_asc`, `sort_indices_desc` and `rank`
  run in the runtime. They take `array[] real`, `array[] int`, `vector` and
  `row_vector`. Parameters pass through `sort_asc` and `sort_desc` with
  gradients, and `sort_asc` and `sort_desc` reject NaN as Stan Math does.

### Performance

- The macOS arm64 wheel and R runtime use a newer Apple Clang toolchain.
  On the 4,000-row, 580-parameter ctsem model from Stan Discourse thread
  41545, time to the first gradient fell from about 22 s with the 0.23.2
  wheel to 13 s with the new build; warm gradients stayed about 0.35 s.
  Three ordinary brms, rethinking and cognitive models were unchanged or
  slightly faster in the measured phases. The minimum supported macOS
  version remains 11.0.

### Fixes

- A fit from `as_stanfit()` now counts as holding a compiled model for brms,
  so brms no longer starts an RStan recompile to evaluate the log density on
  macOS and Linux. `brms::bridge_sampler()` and `brms::loo_moment_match()`
  still refresh the fit with a zero-chain `brm()` call, which needs a backend
  that samples with stanli.
- `as_stanfit()`, `as_rfit()` and `extract()` no longer draw from or change
  your R random stream. The per-chain permutations used for permuted
  extraction come from the fit's `seed`, so the same fit gives the same
  `extract()` draws in every session. `sample_model()` never touched the
  stream.
- Models whose sizes come from a `while` loop now run. A counter loop that
  ends before a `vector[k] z = mu[1:k]` declaration, and a user function
  that walks a vector with `while (j <= num_elements(vec))` and slices it
  by the counter, both failed with "needs unknown int" or "not known at
  compile time" errors. These forms appear in rbmi's MMRM model.
- A data size computed by a user function that calls `reject()` or
  `print()` now works, as in OncoBayes2's `array[M] vector[max_int(Nc)] w`.
  The size is computed once, so a `print` in that function fires once, and
  data that makes the function reject stops at data load with the
  function's message, as CmdStan does. Functions that draw random numbers
  are still refused in a size.
- Integer division in a model-block expression, such as the bound
  `lower=-1 / (n - 1)` or `print(7 / 2)`, now gives Stan's integer result.
  It was computed as real division when the value was used where a real is
  expected, so rbmi's MMRM model disagreed with CmdStan.

### Docs

- The brms end-to-end comparison now includes eight-seed reruns of the
  twelve models that exceeded R-hat 1.01 with only one backend in the
  original run. Across those reruns, 29 of 96 Stanli fits and 32 of 96
  CmdStanR fits exceeded that threshold; no model consistently failed with
  one backend while converging with the other. The report retains every
  run, and the harness accepts `BRMS_E2E_SEED` to reproduce them.

## 0.23.2

Windows arm64 binaries on R-universe.

### Docs

- The README opens with what Stanli is and its median speedups.
- TESTING.md matches what CI and the tools check today: the cross-path
  ledger's 17 entries, the census on CmdStan 2.40.0, the R ecosystem rule,
  the brms comparison, and the toolchain pins.

### Internal

- The cstanfit test's CSV fixture uses values every CSV parser reads
  exactly. On Windows arm64, cmdstanr's reader came back one ULP off, which
  changed rhat and failed R-universe's check, so no arm64 binary was
  published.
- `fetch_cmdstan.sh` builds CmdStan's SUNDIALS with `-fPIC`, so BridgeStan
  can link the conformance reference models on Linux x86-64.

## 0.23.1

The 0.23.0 runtime and R package, which did not publish.

### Internal

- A brms test moves out of the runtime ecosystem job, which does not
  install brms and fails on a skipped test. That failure stopped the 0.23.0
  runtime release after PyPI and npm had published.

## 0.23.0

Two wrong-answer fixes, `as_stanfit()` support for the brms
`stanli` backend, and benchmarks rerun against CmdStan 2.40.0.

### Fixes

- A model with a NaN constant, such as a NaN data value or
  `not_a_number()`, no longer corrupts other constants in the same model.
  Before, literals like `0` or `1` elsewhere in the model could read as NaN.
- GLM log densities (`normal_id_glm`, `poisson_log_glm`, `bernoulli_logit_glm`,
  `neg_binomial_2_log_glm`, `binomial_logit_glm`, `categorical_logit_glm`,
  `ordered_logistic_glm`) and `ordered_logistic` now drop the same constant
  terms as CmdStan when an argument is data. This also covers ordinary
  models such as `y ~ normal(x * b, sigma)` with data `sigma`, which stanc
  rewrites into a GLM. Gradients were already correct; the reported log
  density was off by a constant.
- `as_stanfit()` now records the sampler a fit used. A fit run with
  `metric = "dense_e"` or `"unit_e"` reports `NUTS(dense_e)` or
  `NUTS(unit_e)`, each chain's `control` includes `metric`,
  `adapt_engaged` and the initial `stepsize`, and
  `rstan::get_adaptation_info()` returns the adapted step size and inverse
  metric of each chain. Before, every fit was reported as `NUTS(diag_e)`
  with no adaptation text. `brms::control_params()` on a fit from the
  `stanli` backend shows the same settings.
- `as_stanfit(x, model = m)` now accepts a plain `stanfit`, such as the
  combined fit `rstan::sflist2stanfit()` returns for `brm_multiple()`. It
  returns a `stanli_stanfit` with the model attached, so `log_prob()` and the
  other density methods work on it, also after brms has renamed the
  variables. A model with different Stan code is refused.

### Docs

- Fixed generated numbers that broke the markdown around them on GitHub,
  including the bold speedup line at the top of the README. `gen_docs.py
  --check` now fails when a generated value starts a line.
- The README and benchmark page open with the median speedups over CmdStan,
  for gradients and for total sampling.
- The benchmark page opens with a short summary, and the measurement
  details move to an appendix after the tables.
- Benchmark gradient times are now the mean over 10 evaluation points
  instead of one. The points come from a real Stanli sampling run of each
  model, and total sampling in the tables is setup plus the number of gradients that run
  took, instead of a fixed 2,000. Models whose run fails keep the fixed points
  and 5,000 gradients, marked †. `tools/gen_benchmark_points.py` makes the
  points file, and `tools/validate_total_estimates.py` compares the estimate
  with full sampling runs.
- The benchmark tables label the first ratio as the gradient ratio and add a
  last column with CmdStan / Stanli for total sampling.
- The benchmark tables, the fast-mode figures and the loop-vectorization
  comparison are rerun against the pinned CmdStan 2.40.0. With it only
  `kronecker_gp` fails the
  numerical check, and CmdStan's median model build drops from 3.6 s to 2.4 s.
  The fast-mode figures are generated from the published runs.
- `output/brms-end-to-end` is re-recorded with brms's current master and
  this release, against the cmdstanr backend on CmdStan 2.40.0 instead of
  rstan. The brms branch is now `stanli-backend` on `seantalts/brms`.

### Internal

- Every pinned Stan toolchain version now lives in `deps/pins.env`: CmdStan,
  Stan, Stan Math, stanc3, BridgeStan, posteriordb, fmt and the OCaml
  switch. The scripts, workflows and tools read it, and the benchmark page
  takes its CmdStan and source rows from the run manifest.
- `harnesses/conformance/fetch_cmdstan.sh` is the one way to set up CmdStan
  (`tools/dev_setup.sh --corpus` calls it). It installs the pinned stanc and
  rebuilds CmdStan when the pins, the stanc or the compiler change; when
  nothing changed it does nothing.
- The benchmark and every other tool that compiles models against CmdStan now
  refuse a checkout that does not match the pins, instead of measuring or
  recording against it. `corpus_bench.py` keeps `--allow-unpinned-cmdstan`
  and records the mismatch in the manifest. Earlier benchmark tables used a
  pre-release CmdStan snapshot whose `bernoulli_logit` gradient was wrong
  above a predictor of 20.

## 0.22.2

Faster inverse Gaussian cognitive models and refreshed benchmark tables.

### Performance

- The inverse Gaussian cognitive model (`cm_invgaussian`) gets gradients
  about 1.9x faster. Loops with a very large body now run only the branch
  each iteration takes, instead of every branch.
- Large ctsem models get gradients about 1.03x faster.

### Docs

- The benchmark tables are rerun for this release, so they include the
  0.22.1 speedups for small ctsem models and `s2_logistic_normal`.

## 0.22.1

Fixes the 0.22.0 memory regression on large ctsem models and makes small
ctsem models faster.

### Performance

- ctsem models with two observed variables get gradients about 2.8x faster,
  and `s2_logistic_normal` about 3.7x faster: 2x2 matrix products, solves,
  Cholesky factors and `multi_normal_cholesky` no longer allocate on the
  heap. Larger ctsem models are unchanged. Results are bitwise identical.

### Fixes

- Large ctsem models use far less memory again. 0.22.0 raised peak memory on
  the 4,000-row ctsem model from issue #248 from 1.5 GB to 10.3 GB per chain.
  Gradients on that model are back to their speed before 0.22.0, about 1.15x
  slower than in 0.22.0.
- A `return` inside some user-defined functions no longer aborts the
  process.

## 0.22.0

Faster brms and cognitive models through R and Python on Linux, faster
ctsem on large data, and a smaller C API.

### Performance

- On Linux x86-64, the runtime library that R and Python load reaches Stan
  Math's thread-local autodiff stack without a function call per access.
  Models whose functions run Stan Math autodiff inside, such as
  `wiener_lpdf`, get faster: on an i9-13900K the brms DDM-4 program from
  issue #455 is 1.25-1.37x faster per gradient than in 0.21.0, and about 1.1x
  faster than CmdStan. Results are bitwise identical. On other platforms the
  reverse pass now looks up the autodiff stack once instead of once per
  node.
- ctsem models with large datasets: gradients are about 1.09x faster, and
  peak memory is about 2x higher (0.74 GB to 1.6 GB at 64,000 rows).
  On large models memory rose much more; see 0.22.1.

### Fixes

- Optimization now reports an error when generated quantities reject the
  mode. It used to return success and leave that output row unwritten.
- The batched sqrt gradient keeps the sign of a zero adjoint, matching the
  scalar form bit for bit.
- The web page runs every posteriordb model with 1000 warmup iterations and
  1000 draws, the same as the built-in presets. It used 100 of each, too
  short for many models to converge.

### API changes

- The C API now has one entry point per operation, and its ABI version is 2.
  Packages built against ABI version 1 (R packages before this release) refuse
  the new runtime. The removed functions and their replacements:
  - `stanli_model_new`, `stanli_model_new_seeded` and
    `stanli_model_new_threaded`: use `stanli_model_new_with_opts`.
  - `stanli_model_new_from_stan`, `stanli_model_new_from_stan_seeded` and
    `stanli_model_new_from_stan_threaded`: use
    `stanli_model_new_from_stan_with_opts`.
  - `stanli_stan_to_mir` and `stanli_stan_to_mir_with_includes`: use
    `stanli_stan_to_mir_with_opts`.
  - `stanli_sample`, `stanli_sample_stream` and `stanli_sample_stream_stats`:
    use `stanli_sample_stream_stats_init`.
  - `stanli_sample_multi`, `stanli_sample_multi_progress`,
    `stanli_sample_multi_interruptible` and `stanli_sample_multi_write_array`:
    use `stanli_sample_multi_metric`.

### Docs

- The user docs are reorganized and shorter, one page per topic.

## 0.21.0

Faster multilevel brms and cognitive models, multi-core brms `threading()`,
and CmdStan-style metric controls for sampling.

### Performance

- Across the 343-model test corpus, gradients are 2.17x faster than
  CmdStan in geometric mean, up from 1.95x in 0.20.0, and 1.10x faster than
  0.20.0 on the models both releases measure.
- brms random-effect loops are vectorized. Loops that update an element in
  place (`mu[n] += r[J[n]] * Z[n]`) and loops that store to the same element
  twice used to run one operation per observation. In the corpus,
  `ch13_m13_5` goes from 3031 operations to 18 and `ch14_m14_2` from 4053 to
  36. On the multilevel models of issue #455 this also removes the slowdown
  from running several chains at once and the growth of cost per observation
  with N. Gradients of 45 corpus models move at rounding level.
- brms `threading()` programs use several cores when `threads_per_chain` is
  above 1. Before, they ran on one core, and in 0.20.0 they were many times
  slower than the plain program. On a 10,000-observation log-normal race model
  a gradient is 2.8x faster at 4 threads and 3.5x faster at 8, and four chains
  with 4 threads each sample in 10 s instead of 30 s. Data is shared between
  threads and chains instead of copied. A `reduce_sum` is split only when each
  chunk has about 30 microseconds of work, so small models stay on one thread
  and are never slower. Threaded results depend on `threads_per_chain`, which
  sets the summation order, and can change between stanli versions; they do
  not depend on thread scheduling. `stanli_run` prints a note when a model
  with a large `reduce_sum` runs on one thread.
- Cognitive race and diffusion models (the cogmod family):
  - `cm_invgaussian` samples 4.0x faster with one chain and 4.6x faster with
    four. Loops that use `log_sum_exp` over a range or `inv_logit` now run 64
    observations at a time. This uses more memory: peak memory with four
    chains rises from 59 MB to 114 MB.
  - `cm_lnr` and `cm_rdm` gradients are about 1.5x faster: the reverse pass
    of loops with branches no longer zeroes its scratch buffer.
  - `wiener_lpdf` evaluates the density once per gradient instead of twice,
    also when its log density is weighted as in a mixture, and data
    arguments are no longer differentiated. About 1.5x faster on a model
    that is one `y ~ wiener(...)` statement. Gradients move by at most 7 ULP
    on the DDM models tried.
  - In loops with many branches that run one observation at a time, the
    reverse pass visits only the blocks that ran. The gradient is up to 9x
    faster at points where most observations return early.
- Preparing a model allocates less in the function registry; median
  preparation time is about 1.6% shorter.

### Features

- `sample_model()` and `sample_cstan()` in R, and `Model.sample()` in Python,
  take `metric` (`"diag_e"`, `"dense_e"` or `"unit_e"`), a starting
  `inv_metric`, `step_size` and `adapt_engaged`, as CmdStanR and CmdStanPy
  do. The fit reports the step size and inverse metric each chain holds after
  warmup (`fit$step_size`, `fit$inv_metric`, and `$inv_metric()` on
  `as_cstanfit()` objects in R; `fit.step_size`, `fit.inv_metric` and
  `fit.metric` in Python), so a pilot fit's metric can start the next one.
  The C API gains `stanli_sample_multi_metric` with the same controls;
  `stanli_sample_opts` and the ABI version are unchanged.

### Fixes

- ctsem models were lowered as one operation per data row since 0.19.0, so
  preparation time and memory grew with the data. The Kalman loop is one loop
  again: at 2000 subjects, preparation goes from 18 s to under 1 s and peak
  memory from 1.5 GB to 156 MB. A 400-subject ctsem model is now in the test
  corpus.
- The runtime builds inside stanr again. The execution report no longer
  needs rapidjson's writer headers, which stanr's vendored Stan does not ship.

### API changes

- C++ callers that set `CompileOptions::reduce_sum_min_elements` should set
  `reduce_sum_min_chunk_ns` instead (default 30000, 0 to always split).

### Testing

- Eight brms test fixtures (`s2_car`, `s2_car_esicar`, `s2_gr_by`, `s2_mm`,
  `s2_mm_weights`, `s2_mmc`, `sw_re_bern`, `sw_skewnormal`) are gated on
  gradient error in ULP of the largest gradient entry (limit 10, measured at
  most 2) instead of per element. Against a 60-digit reference, `s2_mm` and
  `s2_gr_by` are slightly farther on one small entry (by 2e-16 and 6e-16);
  the other six are closer.

## 0.20.0

- Add fast mode, an opt-in setting per model: `fast_math=True` in Python,
  `fast_math = TRUE` in R, `fastMath: true` in JavaScript, `--fast-math` on
  the command line. It gives up agreement with CmdStan in the last bits for
  speed: stanc3 partial evaluation, one backward pass for repeated
  operations on parameters, fused loops over shared parameters, and the
  collapse of repeated observations below. On the test corpus, gradients
  are 2.03x faster than default mode in geometric mean and 3.95x faster
  than CmdStan. Default mode is unchanged. See
  [docs/fast-mode.md](docs/fast-mode.md).
- Stan's other inference algorithms. R has `variational_model()` (ADVI,
  `"meanfield"` or `"fullrank"`), `pathfinder_model()` (single-path),
  `laplace_model()`, and `sample_model(fixed_param = TRUE)`; the C API has
  `stanli_variational`, `stanli_pathfinder`, `stanli_laplace_sample` and
  `stanli_fixed_param`. Each runs Stan's own service on the model, draws
  generated quantities from the algorithm's generator as CmdStan does, and
  returns a `stanli_fit` that `as_draws_array()` and `as_stanfit()` handle.
  Laplace always includes the Jacobian. Multi-path Pathfinder is not
  included: the multi-path service of Stan 2.40 reads past the end of an
  array while it resamples, so more than one path is refused with a message
  until Stan has a fix. Python and the browser do not have these yet. See
  `notes/execution/2026-10-09-other-inference-algorithms.md`.
- R: what a brms backend needs. `as_stanfit()` takes `exclude` to leave
  variables out of the stored draws, records each chain's `adapt_delta` and
  `max_treedepth` where brms reads them, and lets a model be reattached to a
  fit whose variables brms has renamed or dropped; `stanli_check_syntax()`
  checks Stan code without data. A stanli fit now completes a real `brmsfit`
  through brms's `"mock"` backend (see `docs/teaching-support.md`).
- R: starting values may leave parameters out. `unconstrain(partial = TRUE)`
  starts each missing parameter where Stan would, at the constrained image
  of a uniform draw within `init_radius` on the unconstrained scale, and
  `sample_cstan()` accepts partial `init` lists as CmdStan does.
- Fix a compile error, "size expression needs unknown int", for a function
  that counts observations in a loop of 32 or more iterations whose body has
  `&&` or `||`, and then declares arrays of those sizes. The loop was kept
  for run time, so the counts had no value when the arrays were laid out.
  A loop that only assigns integer locals from values known at compile time
  is now evaluated then. brms's `xbeta` family is written this way.
- R: attaching stanli after brms no longer breaks `log_lik()` on a `brmsfit`.
  stanli's generic masked brms's and had no method for it; it now hands
  objects of other packages to `rstantools::log_lik()`.
- The browser package takes `fastMath: true` in `compile()` and `sample()` to
  opt a model into fast mode, and the demo page has a "fast math" checkbox.
  `sample()` results report `fastMath`. It is off by default and default
  results are unchanged.
- Fast mode (`fast_math`) now collapses likelihood terms that repeat over the
  data. A density whose rows repeat is evaluated once per distinct row; a
  `normal` or `lognormal` term with a data variate becomes per-group
  statistics, or one quadratic form when its locations are a linear
  predictor (`normal_id_glm` included). `exponential`, `gamma`, `inv_gamma`,
  `beta`, `poisson`, `bernoulli` and `binomial` terms (with their log and
  logit forms and GLMs) become a count and two sums per group. 98 of the 352
  corpus models have such a term; their gradients are 7.8x faster in
  geometric mean, 40 of them at least 10x. Results differ from default mode
  by rounding only (at most 1.6e-13 of the largest gradient entry in the
  corpus). Default mode is unchanged. `STANLI_NO_COLLAPSE=1` switches it off.
- Fix wrong results for a loop whose iterations use `beta_binomial_lpmf`
  without adding it straight to the target: a weighted or scaled term
  (`target += w[n] * beta_binomial_lpmf(...)`), or one stored per
  observation and summed afterwards. Lane partitioning fused such a loop
  into one density with a value per iteration, and this kernel had no such
  form: it wrote the sum into the first element. The gradient was wrong, and
  with unequal weights the log density too. A plain
  `y[n] ~ beta_binomial(...)` loop or a vectorized statement was not
  affected. Releases 0.9.1 through 0.19.1 are affected (the two ends were
  run); `STANLI_NO_PARTITION=1` avoids it there.
- Fuse `normal_lpdf`, `cauchy_lpdf`, `student_t_lpdf` and `ordered_logistic_lpmf`
  (shared cutpoints) into allocation-free kernels, and read mapped `rvar`
  vectors and matrices as values without copying them. Gradients of models
  that use these densities are faster (Eight Schools 1.8x, ordered-logit
  models up to 2.1x). Two log densities in the recorded corpus change in the
  last bit; every gradient and generated quantity is unchanged.
- Fuse `lognormal_lpdf`, `beta_lpdf` and `gamma_lpdf` the same way. Release
  builds drop the Stan Math instantiations they replace: the CLI and shared
  library are about 1.0 MB smaller. Values and gradients are bitwise equal to
  Stan Math's. Models that call `lognormal` or `beta` on vectors, or in many
  scalar priors, run their gradients up to 1.2x faster.
- Release builds no longer contain Stan Math's own kernels for the fused
  densities: the CLI and shared library are about 3.5 MB smaller. Configure
  with `-DSTANLI_STAN_DENSITY_ORACLE=ON` (the default outside the release
  scripts and CI) to keep them for `STANLI_NO_FUSED_DENSITY=1` and the
  differential tests.
- Run chains in parallel when `init` is given, as `parallel_chains` asks. They
  ran one at a time before; the draws are unchanged.
- Check the arguments of the fused densities with one vectorized pass first,
  and fall back to the existing checks only when it does not clear them.
  Gradients of models that call these densities on vectors of 16 or more
  elements are about 1.04x faster on average and up to 1.14x (linear
  regressions); values, gradients, rejections and messages are unchanged.
- Align large register fills to a cache line. Models that fill large local
  vectors, such as s2_com_poisson, are about 1.02x faster.
- Builds configured with `-DSTANLI_AVX2_KERNELS=ON` (x86-64 Linux; off in
  release builds) carry AVX2 copies of the dense-matrix kernels, used when
  `STANLI_FAST_MATH=1` is set.

## 0.19.1

- Reduce math overhead in eligible independent loops with native operations
  for `erfc`, `log1p`, `log1m_exp`, and `inv_square`.
- Batch eligible scalar density and unary function calls across loop lanes,
  preserving their scalar values, gradients, and exception messages. Keep
  per-lane calls for functions whose vector implementations round differently.

## 0.19.0

- Add batched execution and native gradients for eligible independent loops,
  including per-observation user functions with parameter-dependent branches.
  Reuse compiled loop bodies and shared inputs, and reduce repeated gathering
  and adjoint initialization.
- Support the five- and seven-parameter forms of `wiener_lpdf`. Fix early
  returns, container-valued returns in nested loops, constant branches, and
  shadowed local constants in compiled user functions.
- Expand the shared CmdStan numerical corpus from 329 to 352 recorded models,
  adding cognitive and continuous-time state-space models. Keep existing
  numerical gates and align vectorization diagnostics with the shipped
  compiler's structural optimization policy.
- Restore Windows and no-stdio builds, preserve embedded-compiler compatibility
  with C++20, and fix concurrent reference-library builds in conformance CI.
  Rebuild stale local compiler artifacts when their provenance no longer matches.

## 0.18.1

- Make inclusive Stan `for` loops ending at the maximum integer terminate on
  Windows, where C++ `long` is 32-bit. Use a wider private counter in MIR
  interpretation and compile-time loop expansion, and bound the ODE regression
  test so a future hang fails CI promptly.
- Complete the cross-platform release after 0.18.0 reached npm but its Windows
  runtime build stalled before PyPI and GitHub runtime publication. The 0.18.0
  changes below are included in this release.

## 0.18.0

- Execute compiled generated quantities for all 329 recorded numerical-corpus
  models, including more RNGs, integer operations, nested loops and function
  calls. Support bounded arrays and vectors whose output sizes vary by draw.
- Speed up retained nested-loop callbacks and bounded-array output paths. In
  focused models, a warm gradient is about 111x faster for the callback case;
  bounded-array output rows are 24–26x faster and first-use inference is
  6.4–9.8x faster. These are model-specific measurements, not corpus medians.
- Add `hypergeometric_1F0` support and fix logical array lengths, integer
  initialization, and a truncated-normal regression. Repair sanitizer build
  and test failures.
- Keep the 329-model CmdStan numerical replay and 327 CTests passing against
  1,020,194 reference values under the existing comparison gates.
- Put the complete benchmark tables first, sorted by CmdStan / Stanli
  gradient ratio, with matching columns, three significant digits and
  separate incomplete results. The vectorized-CmdStan comparison follows
  in the same document's appendix.

## 0.17.1

- Support Stan `#include` paths in Python and R, including lookup beside model files.
- Match CmdStan's NUTS startup and generated-quantity RNG ordering. Seeded
  trajectories may change; generated-quantity domain errors produce NaN rows
  and sampling continues.
- Improve CmdStan numerical agreement and gradient performance for brms models.
- Reduce retained-loop memory and recording costs; speed up matrix solves and
  scalar gradients.
- Simplify benchmark reporting around setup plus 20,000 warm gradients, with
  one corpus table and a vectorized CmdStan appendix.

## 0.17.0

Retained loops now replay a recorded instruction stream. On ctsem, the model
from issue #248, one gradient is 5.5x faster than in 0.16.0 and 1.5x faster
than CmdStan at 33, 400 and 4000 rows; preparation takes 1 s instead of 9 s,
and each saved draw takes 36 ms instead of 6 s. A run of 30 warmup and 30
saved draws at 33 rows takes 248 s against 354 s for CmdStan. Across the
316 other corpus models that evaluate, warm-gradient latency is unchanged
against 0.16.0 (median ratio 0.999) and preparation is within 3%. The
measurements are in [notes/performance/benchmark-history.md](notes/performance/benchmark-history.md).

- Retained loops replay a recorded instruction stream instead of walking the
  loop body on every gradient. The first evaluation records the kernel calls
  that ran and folds the data-only work into constants; later gradients
  replay the frozen stream. Parameter-dependent branches, loop bounds and
  in-place indices are guarded and trigger a new recording when they change.
  `STANLI_NO_STRUCTURED_REPLAY=1` restores the tree walk. The first
  evaluation of ctsem at 4000 rows peaks at 9.9 GB against 8.5 GB before;
  steady state is below it.
- `write_array` retains the same loops, forward only, and lowers vectorized
  scalar `_rng` calls, so those loops no longer run on the MIR interpreter
  for every saved draw. Interpreter fallback is now per section.
- `matrix_exp`, the `mdivide_*` solves and `quad_form`/`quad_form_sym`
  compute their adjoints in closed form instead of replaying Stan Math on a
  nested tape.
- Preparing a loop region no longer enumerates data ranges by throwing and
  catching exceptions.
- Fold the Aalto teaching fixtures into the common corpus: the replay now
  covers 329 models at three points, and inventory, diagnostics and benchmark
  reports share one path. Retained historical measurements moved to
  `docs/benchmark-history.md`.
- Refresh the Stan conformance baseline for Stan 2.40: 256 `student_t_qf`
  overloads verified, 12 new `normal_id_glm_lpdf` signatures recorded as
  generator gaps, and the integrated function probes regenerated against
  fresh CmdStan references.

## 0.16.0

- Add opt-in native within-chain parallelism for eligible `reduce_sum` and
  `reduce_sum_static` calls. Worker teams and compact child workspaces are
  reused across gradients; shared gradients are combined in a fixed order.
- Expose `threads_per_chain` in Python and R sampling, including R's
  `sample_cstan()` and `cstan_model()$sample()`, plus native C/C++ configuration
  and CLI `--threads-per-chain`. The default remains one thread; small or
  unsupported reductions keep their serial path. Changing the partition may
  change floating-point rounding and sampling trajectories.
- Add retained-reduction counts and graph-lowering refusal diagnostics to the
  C, Python, and R interfaces. Existing C ABI layouts remain compatible.

## 0.15.0

Stanli now pins CmdStan and Stan 2.40.0, Stan Math 5.4.0 and stanc3
2.40.0, including the bundled JavaScript compiler. New runtime support covers
`student_t_qf`, the Poisson-binomial probability functions and RNG,
`to_vector_array`, `to_row_vector_array`, `to_matrix(array[] vector)`,
array and row-vector `softmax`/`log_softmax`, and the new `normal_id_glm_lpdf` design-vector
overloads. Values, gradients, transformed data and generated quantities are
checked against fresh CmdStan 2.40 references. The upgrade also adopts Math's
corrected extreme-tail Bernoulli-logit gradient and normal tail calculations.
The tuple-returning Laplace latent-solver helpers remain outside Stanli's
supported runtime types.

## 0.14.4

- Add `cstan_model()` with native `$sample()`, `$code()`, and `$model_name()`
  methods. Integrations can reuse CmdStanR sampling calls without depending on
  CmdStanR or RStan. Sampling delegates to the existing `sample_cstan()` API.
- Diagnose conflicting S4 `stanfit` classes when using optional `as_stanfit()`
  conversion, with instructions for loading RStan before rethinking.

## 0.14.3

- Configure the optional CmdStanR repository for release-platform R and stanr
  dependency resolution. Version 0.14.2 reached npm before the full release
  stopped; 0.14.3 is the complete release across distribution channels.

- Add `as_cstanfit()` and `sample_cstan()` for native CmdStanR-style fit
  methods and sampler arguments without cmdstanr or rstan. Stored-draw
  summaries, diagnostics, and LOO survive serialization without a runtime,
  with methods delegated to the installed package for future fixes.
- Accept extra initialization fields in the CmdStanR-style sampler, and
  preserve native fit conversion for models without recorded outputs.

- Preserve distinct compiled programs when optimizing loops, and avoid
  redundant copies of single region results.
- Support brms COM-Poisson models with checked runtime vector writes, prefix
  reductions, and integer remainder inside parameter-dependent control flow;
  skip unused workspace initialization on early-return branches.
- Reduce constant allocation, inactive derivative work, and unused input copies
  in runtime-control replay; reuse verified workspaces and remove overwritten
  initializers. COM-Poisson sampling now exceeds the 0.8× CmdStan/Stanli target.

## 0.14.1

### Improvements

- Add `as_rfit()` and native RStan-style extraction, summaries, sampler
  parameters, and timings without an RStan dependency. Keep the existing
  optional S4 `as_stanfit()` conversion and ecosystem integrations.

- Speed up categorical, ordinal, multivariate-normal, Dirichlet, Wiener,
  truncated-distribution and GP calculations; reduce loop and preparation costs.
- Document Rethinking, brms, and educational-model support with current-build
  numerical checks, a full timing appendix, and a Rethinking report. Cap
  benchmark sampling at 3x its CmdStan baseline or 900 seconds, whichever is less.
- Add the complete second-edition rethinking `ulam()` corpus: 61 book calls
  plus a hurdle fixture, pinned regeneration, and CmdStan reference checks.
- Add optional `as_stanfit()` conversion with native density, gradient, and
  transform methods, plus LOO moment matching. Preserve draws, diagnostics,
  and timings without C++ model compilation; verify against RStan references.
- Integrate R fits with bayesplot, loo, and tidybayes through optional S3
  methods; preserve posterior conversions and exclude saved warmup by default.
  Add cmdstanr migration and classroom guides, persistence tests, and platform
  CI checks with fresh-session timing.

### Fixes

- Match CmdStan's fixed-covariate GP gradient reduction order and accept
  zero-argument `log2()` and `log10()` constants in portable MIR.
- Replace corpus benchmark heuristics with equal warmup, alternating paired
  trials, median/MAD summaries, and versioned raw records that cannot mix runs.
  Remove timeout-polling delay from short-process wall times.

## 0.14.0

- Add 13 educational models with fixed CmdStan references, complete output
  checks, and separate gradient and end-to-end benchmark tables. All pass the
  recorded posterior and performance gates; Pareto's final five-pair complete
  run is 1.072x CmdStan, while its fixed-point gradient remains slower at 0.64x.
- Load compiler overload sets lazily, share signature lookups, avoid exceptions
  for ordinary constant probes, and prune unused model-only procedures.
- Generate adjoints for forward-only branches when initialization and aliasing
  checks permit; compile integer RNG control and share Poisson, Student-t and
  Bernoulli-logit kernels. Generated quantities skip adjoint generation.
- Buffer CLI CSV formatting while preserving 17-digit output and seeded values.
  The recorded Pareto comparison improves complete-run time by 1.790x. (#367)
- Add Windows x64/arm64 setup CI, preserve embedded compilation, save compiler
  caches before tests, and resolve test Bash without launching WSL. (#360)
- Install the shared sanitizer core with native tools. (#365)
- Collapse the browser sampling diagnostics by default while keeping the verdict
  visible, aligning the NUTS and WALNUTS comparison tables. (#361)

## 0.13.0

### Features and performance

- Lower the expanded loop vectorizer's row stores, empty assignments, and
  elementwise arithmetic without the earlier corpus regressions. Re-roll
  whole container lanes, use dimension-independent indexed stores, and compile
  vector operations as range instructions. (#350)
- Price reductions and absorbed constants when choosing island boundaries;
  the compile-time carver replaces the preparation-time tuner and replay state.
- Use the shipped compilation pipeline in corpus checks and benchmarks, with
  explicit compiler overrides for experiments. Record compiler choices and
  retain raw before/after measurements.
- Evaluate transformed parameters and generated quantities on each sampling
  thread, inside progress reporting, removing R and Python's post-run phase.
- Support RNG calls in transformed data, including nested user RNG functions.
  Model construction accepts a seed; sampling and optimization rebuild models
  under their run seed only when transformed data drew from the RNG. Refresh
  derived dimensions and columns after rebuilding. (#348)
- Share unwritten model data across executors while keeping mutable buffers
  private. Eight MNIST executors use 4.8 GB instead of 10.3 GB. Parse JSON arrays
  directly and reuse GP covariance and Cholesky forward results in pullbacks;
  the recorded gp_regr gradient falls from 6.7 to 2.6 microseconds. (#357)
- Build with `STANLI_NO_STDIO` for R packaging; route debug output through the
  diagnostic sink and grow the preparation profiler instead of aborting.
- Replay every generated builtin and density signature at three CmdStan points,
  including mixed data/parameter arguments, gradients, and outputs. Changed
  source partitions require fresh reference recording.

### Fixes

- Poll an already-pending interrupt before starting sampling threads.
- Avoid software long-double evaluation of `beta_neg_binomial_cdf`, `_lcdf`,
  and `_lccdf` on non-x86 targets; retain x86 promotion for CmdStan parity.
- Restore parameter design-matrix gradients in three GLM families, and active
  `eta` gradients and proportional densities in LKJ kernels. Reject density
  plans whose active arguments the kernel cannot differentiate.
- Match type-dependent `fmax`/`fmin` adjoints for ties and NaNs in runtime control
  flow. Resolve earlier locals' shape queries from their declarations, keeping
  inlined generated-quantities functions on the compiled path.
- Align island interpreter entry points to a cache line. Document reduction
  rounding against a high-precision reference instead of treating every ULP
  distance from CmdStan as a Stanli error.
- Assign the adjoint ODE quadrature result before Stan Math accumulates it.
  (#356)
- Keep `static` on the same line as its field in browser compiler bundles,
  restoring Safari 17 and iOS 17 compatibility. (#347)
- Replace destructor-bearing thread-local runtime objects with executor scratch
  and pooled tape leases, preventing DLL-unload crashes under MinGW. (#352)

## 0.12.0

### Features

- Ctrl-C stops all sampling chains after their current transition in R and
  Python, including RStudio's stop button and Windows. The new C API
  `stanli_sample_multi_interruptible` polls on the calling thread. (#327)
- R and Python use bracket names such as `theta[1,2]` for indexed values. Python
  still accepts dot names for lookup; `Fit` and `OptimizeResult` support
  shape-preserving variable lookup, and `to_arviz()` preserves dimensions.
  (#328)
- Report interpreter fallbacks, with the lowering reason, in R, Python,
  `stanli_run`, and the `stanli_warnings` C API. `STANLI_NO_INTERPRETER=1`
  makes them compile errors. Raise the runtime-control register limit from
  2^16 to 2^20, allowing `hmm_gaussian` and `iohmm_reg` outputs to compile.

### Fixes

- Use live slice lengths in retained-loop reductions, elementwise operations,
  dot products, densities, and gradients. Reject incompatible operand shapes
  instead of silently narrowing them; support runtime submatrix shape queries
  and gathers through runtime-length selectors.
- Match Stan Math's type-dependent `pow` gradients at a zero base, including
  scalar and matrix overloads. This fixes brms `ar(cov = TRUE)` gradients.
- Evaluate `choose` in compile-time integer expressions, fixing brms correlation
  indexing and `logistic_normal` declarations.
- Preserve output columns substituted with constants by `--O1`, including brms
  ordinal models' `disc` parameter. Add LKJ densities to the output interpreter.
- Support Poisson, Bernoulli, binomial, and negative-binomial-2 densities,
  including log/logit forms, in parameter-dependent control flow when outcomes
  and trial counts are compile-time integers.
- Add the nullary constants `log2()`, `log10()`, and `sqrt2()`.
- Unroll data-controlled `while` loops whose locals are sized by loop state,
  fixing brms `unstr()` models. Track block-local integers in statement order
  when selecting runtime-control regions.
- Accept per-row vector intercepts in Bernoulli, Poisson, negative-binomial-2,
  and binomial GLMs; fix binomial GLM partials writing out of bounds.
- Include the model's first exception in initialization failures.
- Resolve shape queries for elementwise expressions, transposes, matrix rows,
  and gathered submatrices, fixing brms category-specific ordinal models.
- Accept bare and quoted non-finite real data (`Infinity`, `-Infinity`, `Inf`,
  `-Inf`, `NaN`). R and browser writers preserve these tokens; R double `NA`
  becomes `NaN`. Integer data still requires integer values, and missing integer
  or logical R data is rejected.
- Add `gp_matern32_cov`, `gp_matern52_cov`, and `gp_exponential_cov`, including
  coordinate, scale, and length-scale gradients. (#320)
- Accept arrays of locations in multivariate normal densities, with elementwise
  pairing or broadcasting, supporting brms `set_rescor(TRUE)`.
- Handle whole-value index nodes and vectorized integer-array column writes in
  the interpreter, fixing CSV output for eight corpus models.

### Performance and verification

- Call the executor's gradient directly from NUTS, removing 12–30% sampling
  overhead on affected models. `bym2_offset_only` falls from 15.2 s to 12.6 s;
  `tools/bench_grad.cpp` now measures the sampler's actual gradient call.
- Add 124 models generated by brms 2.23.0 under `tests/brms/`, with CmdStan
  references replayed in CI. `tools/gen_brms_models.R` regenerates them;
  `s2_com_poisson` remains in `KNOWN_GAPS`.
- Fail corpus replay when a model produces no output row, even if its recorded
  reference has none, closing a gap that hid empty CSV output.

## 0.11.1

- Fix out-of-bounds reads in generated reverse passes for zero-length copies.
- Allocate higher-order backward dispatch buffers per call, fixing gradients
  when islands nest ODE, quadrature, DAE, or other island kernels.
- Store retained-loop history per write, with in-place updates and undo logs.
  Loops no longer require compile-time iteration bounds;
  `STANLI_STRUCTURED_HISTORY_BYTES` and `STANLI_STRUCTURED_MEMORY_PROFILE`
  are removed.
- Cache data-only loop work and control decisions after the first evaluation,
  and compile scalar kernel sequences into one program with a generated reverse
  pass. ctsem at 400 rows drops from 4.4 s to 0.32 s per gradient;
  `STANLI_NO_STRUCTURED_SEGMENTS=1` disables sequence compilation.
- Release dead data-only subtree storage during recording and resolve dynamic
  selectors once per call. ctsem recording memory falls from 1.24 GB to 0.95 GB;
  selector changes improve ctsem gradients by 14% and radon_county by 20%.
- Retain outermost `while` loops by default, plus outermost `for` loops of at
  least 32 iterations containing a `while` or parameter-dependent branch.
  `STANLI_STRUCTURED_LOOPS=1` changes which loops are retained.

## 0.11.0

### Features

- Call pure, value-returning Stan user functions through Python's
  `stanli.Function` and C++'s `stanli::Function`, using source or cached MIR,
  named arguments, overload resolution, and shape-preserving results. Python
  uses typed numeric buffers without JSON serialization.
- Compile large data-dependent loops with parameter-dependent bodies as native
  graph regions, reducing preparation time and memory. Unsupported bodies
  retain the previous unrolling behavior. (#248)
- Support `print`, runtime `reject` messages, all fifteen constrained-parameter
  Jacobian transforms, recursive/data-dependent user functions, mixed integer
  and real arguments, and more math functions in runtime-control regions and
  ODE callbacks. Preserve argument grouping in container reductions.
- Initialize NUTS from single-path Pathfinder draws in Python, R, and the
  browser. Pathfinder initialization is mutually exclusive with explicit
  initial values and skips PSIS resampling. (#303)
- Convert constrained initial values with Python's `Model.unconstrain()`, R's
  `unconstrain()`, the C API, and BridgeStan's unconstrain/initialize entries,
  including bounds depending on earlier parameters.
- Support `reduce_sum` with serial slice execution; threading is not yet
  implemented.
- Add `reverse`, `block`, `to_matrix`, `linspaced_*`, `zeros_*`, `ones_*`,
  `identity_matrix`, `csr_extract_v`/`csr_extract_u`, and generalized `rep_array`.
  Support parameter matrices in `gp_exp_quad_cov` and `normal_id_glm_lpdf`,
  `is_inf`, additional constants, and transparent `profile(...)` wrappers.
- Extend generated-quantities density support to negative-binomial-2 forms and
  `multi_normal_lpdf`. Add `gumbel_rng`, `dirichlet_rng`, and `beta_binomial_rng`,
  including runtime-control support alongside `exponential_rng`.
- Show NUTS diagnostics in the browser: divergences, treedepth, E-BFMI, R-hat,
  and bulk/tail ESS. Mark unavailable or incomplete diagnostics, preserve draws
  if reporting fails, and show generated quantities in a collapsed table.
  (#292)

### Fixes

- Use Stan Math's `multiply_lower_tri_self_transpose` implementation, correcting
  results for matrices with nonzero upper triangles.
- Restore the Windows export of `stanli_wa_n_generated_start`, fixing linked
  clients and generated-quantity export.
- Keep the selected parameter plot visible during keyboard navigation.

## 0.10.0

- Expand ctsem support: `crossprod`, `tcrossprod`, `add_diag`, `matrix_exp`,
  `mdivide_left`, `mdivide_right_spd`, `quad_form_sym`, and parameter-sensitive
  `while` loops with loop-carried integers.
- Preserve value-dependent extents and logical shapes of integer-array user
  function results, including empty arrays, conditional returns, and indexed
  writes. Add multidimensional scatter assignment with last-write-wins repeats.
- Evaluate `multi_normal_cholesky_lpdf` in the output interpreter, including
  arrays of vector observations.
- Collapse loops that only add iterator-independent target terms to one
  evaluation multiplied by the trip count. (#248)
- Integrate eligible `ode_rk45`/`ode_ckrk` sensitivities directly from compiled
  callbacks, avoiding nested autodiff. Unsupported callbacks retain Stan Math's
  path; `STANLI_NO_ODE_DIRECT_RK=1` selects it explicitly.
- Treat infinite declaration bounds as identity transforms, including mixed
  finite/infinite vector bounds. (#250)
- Support full-span reads and mixed two-axis matrix selections. Improve
  compile-time evaluation of `ceil`, real comparisons, self-referential integer
  assignments, and locally built index arrays. (#247)

## 0.9.6

- Add CmdStan-style sampling progress, timings, divergence warnings, and
  treedepth warnings in Python and R. `refresh` controls updates; `refresh=0`
  keeps sampling quiet. Reporting runs on the calling thread without changing
  draws or RNG streams. (#230)
- Preserve shape and integer representation in whole-value indexed assignments
  such as `x[:] = rhs` across all execution paths.

## 0.9.5

- Enable upstream O1 plus `vectorize_loops` in every portable compiler. Keep
  the pass-off pipeline as a test oracle and retain C++ loop re-rolling.

## 0.9.4

- Switch R and webR to the shared, exact-source JavaScript compiler and compact
  Portable MIR v2. Compiler errors are final, without retrying the legacy export.
- Record compiler provenance and byte-check the artifact against a fresh build.
  Verify compatibility between current packages/runtimes and v0.9.3 in both
  directions, covering native, V8, and webR compilation.

## 0.9.3

- Share one OCaml compiler pipeline across native, browser, npm, and Windows,
  with byte-identical canonical output. Retain legacy compilers for rollback,
  while reporting selected-compiler errors directly. (#211, #213)
- Introduce compact Portable MIR v2 with bounded allocation and a retained
  legacy reader. Fixture payload falls from 4.65 MB to 0.82 MB; Eight Schools
  decode time falls from 0.293 ms to 0.074 ms. (#218)
- Prepare R/webR helpers for the shared compiler while retaining the legacy
  compiler in this release, providing a compatibility bridge for v0.9.4. (#225)
- Add independent upstream pass selection and a test-only `vectorize_loops`
  probe; production vectorization remains off in this release. (#215, #217)
- Expand parameter-dependent control flow to empty outputs, shape queries,
  integer operations and arrays, logical operators, `rep_vector`, `break`,
  `continue`, uninitialized locals, and zero-width inputs. (#223)
- Key the R runtime cache by pinned release, prune obsolete runtimes on install,
  and remove `stanli_install(version = "latest")`. Custom runtimes require
  `STANLI_RUNTIME`. Reported by @StaffanBetner. (#220)

## 0.9.2

- Ship the missing `stanli_wa_seed_chain` C symbol and update R's runtime pin,
  fixing R-universe package loading. Reported by @StaffanBetner; install docs
  now lead with R-universe. (#207, #204)
- Expand language support for `tcrossprod`, `rep_row_vector`, data-bounded
  `while`, conditionally unwritten locals, row ranges, index-vector/pair writes,
  and integer-local size expressions. Includes conditional container sizes and
  transformed-data `diag_matrix`. Contributions from @andrjohns.
  (#205, #185, #186)
- Compact island register programs before generating adjoints and skip partials
  for data-only density arguments.
- Fix the legacy Powell `algebra_solver` callback lifetime through the complete
  Jacobian sweep. (#209)
- Build stanc3 from a pinned source SHA instead of mutable nightly assets. (#208)

## 0.9.1

### Performance

- Fuse nonadjacent observation lanes into vector operations and synthesize IRT
  GLMs, improving affected models by up to 6.5x. `STANLI_NO_PARTITION=1`
  disables the pass. (#190, #191, #192)
- Eliminate repeated target terms with mutation-aware common-subexpression
  elimination: `Mt_model` improves 16.1x. `STANLI_NO_CSE=1` disables it. (#184)
- Use closed-form mixture partials, reuse partials in eligible multivariate
  densities and GLMs, add elementwise binomial kernels, and widen `pow` during
  re-rolling. Affected mixture models improve 26–47%; dogs models 56–69%.
  (#184, #189, #192)
- Streamline ODE Jacobian extraction and compact scalar callbacks:
  `lotka_volterra` falls from 78.5 to 60.9 µs per gradient. (#188)
- Eliminate redundant full-extent copies, improving `normal_mixture_k` by
  7.5–8%. (#195)
- Corpus median gradient speedup over CmdStan rises from 2.17x to 2.91x, with
  116 of 119 measured models at parity or faster. (#187, #193)

### Fixes and compatibility

- Prevent fusion from collapsing or deduplicating `print` and `reject`. (#181)
- Leave unwritten real generated-quantity container elements as NaN. (#182)
- Switch generated quantities to Stan's RNG, changing fixed-seed sequences.
  Caller streams use `create_rng(seed, 0)`; sampling frontends use independent
  per-chain streams. These output streams do not reproduce CmdStan's advanced
  sampler RNG state; the per-chain C symbol ships in 0.9.2.
- Add the stanc3 mother model to the oracle, with legacy Powell `algebra_solver`,
  zero-job `map_rect`, and mixed multidimensional reads and partial writes.
- Fusion can change gradients' last bits. All changes pass the CmdStan reference
  corpus; worst verified relative deviation remains 2.6e-12. Disable partition
  and CSE with the flags above to investigate differences.

## 0.8.5

- Bundle the matching runtime in wasm R packages, allowing webR to load it
  without downloading GitHub assets. `stanli_install()` recognizes the bundle.
  Suggested by @StaffanBetner. (#163)
- Compile scalar RNGs, vector reductions, and min/max in generated quantities,
  reducing `Mh_model` output time from 869 to 12.5 µs per row.
  (#170, #172, #173, #174, #175)
- Pack island adjoints densely, use a direct scalar categorical pullback, and
  seed mixed ODE inputs directly into registers. (#168, #169, #171)

## 0.8.4

- Reuse symmetric eigendecompositions, preserve ODE input activity types, and
  add a native single-observation multivariate-normal Cholesky pullback.
  `kronecker_gp` falls from 289.0 to 185.7 µs per gradient; `gp_regr` from
  6.05 to 4.20 µs, with bitwise value/gradient parity. (#160, #161, #162)
- Publish a webR runtime side module, pinned to webR 0.6.0 / Emscripten 4.0.8.
  Side modules require a compatible Emscripten version. (#163)
- Compile Stan source inside webR through its JavaScript engine, without V8;
  transfer source and MIR through the shared filesystem.

## 0.8.3

- Fix `target += container` to add all elements and their gradients, including
  in parameter-dependent control flow.
- Fix interpreter row-vector dimensions to return `rows=1`, `cols=n`.
- Match Stan Math's zero-boundary guards for `sqrt` and `pow`, preventing NaN
  gradients at inputs where CmdStan is finite.
- Replay all corpus models at three deterministic points with full references.
  Add coverage baselines, a stanc3 model census, bitwise cross-path comparisons,
  and AddressSanitizer checks on pull requests. Crashes block verification;
  the documented output-reduction disagreement near zero has a 1e-15 absolute
  tolerance.

## 0.8.2

- Initialize adopted registers to NaN in island and ODE programs, fixing crashes
  and wrong gradients when inlined functions appear in untaken branches.
  Conformance workers that crash now fail verification.
- Lower matrix division to linear solves, supporting matrix/matrix,
  row-vector/matrix, and matrix left-division by vectors or matrices, including
  generated quantities. Scalar and elementwise division retain their semantics.
- Reject out-of-bounds graph indices at compile time with named index/extent
  errors; improve interpreter indexing errors too.
- Support empty gathers, typed empty data arrays, and empty ranges. `hi < lo`
  produces an empty slice regardless of endpoints; only nonempty ranges check
  bounds. (#133)
- Reject incorrectly typed declared-integer data at binding time, naming the
  variable; JSON `1.0` is not accepted as an integer.

## 0.8.1

- Resolve overloaded user functions by argument type. (#125)
- Preserve full shapes of deeply nested array literals, fixing transposed data
  and incorrect gradients. (#122)
- Restore bitwise CmdStan parity for vector `inv_logit` and fix out-of-bounds
  GLM reads with scalar outcomes. (#123)
- Add named binary-operator aliases across execution paths, preserve integer
  division during constant folding, and support `von_mises_{cdf,lcdf,lccdf}`
  and `neg_binomial_2_{lcdf,lccdf}`. Verify 320 more conformance rows. (#124)

## 0.8.0

- Add single-path Pathfinder using Stan's service, with draws, the L-BFGS path,
  ELBO-selected iterate, and Pareto k-hat. It shares the initialization stream
  with NUTS and WALNUTS. Multi-path requires real TBB and is not supported.
- Add browser NUTS/Pathfinder comparisons with live optimization progress,
  shared histograms, Q-Q plots, and per-parameter discrepancies. Standalone
  Pathfinder shows optimization paths and histograms; k-hat measures weight
  stability and does not establish posterior coverage.

## 0.7.2

- Initialize WALNUTS at the same first finite point as NUTS for matched seed and
  chain ID, replacing 0.7.1's best-of-16 selection. Keep Stan's initial step-size
  search. WALNUTS sensitivity to deep-tail starts remains an upstream issue.

## 0.7.1

- Reduce WALNUTS freezes on stiff posteriors by selecting the highest-density
  initial point among 16 finite candidates and using Stan's
  `find_reasonable_epsilon` step-size search. The selection policy is replaced
  in 0.7.2; sampler algorithms are unchanged.

## 0.7.0

- Add `DataMap::from_var_context` for bindings with Stan-compatible data
  contexts, avoiding JSON serialization while preserving integer types and
  column-major layout. Its implementation can be built independently of the
  JSON reader. Requested by @andrjohns for `stanr`. (#81)

## 0.6.1

### Features

- Implement the BridgeStan C ABI over the shared runtime.
  `stanli.bridgestan_model(stan_file=..., data=...)` returns a BridgeStan model
  with MIR embedded under the reserved `__stanli` data key. Clients must permit
  modifying the data argument; library-path-only clients are unsupported.
  `tools/bs_conformance.py` checks against BridgeStan. See the
  [facade design](docs/internal/archive/specs/2026-08-10-bridgestan-facade-design.md)
  and [embedded-MIR design](docs/internal/archive/specs/2026-08-11-embedded-mir-data.md).
- Add WALNUTS through vendored walnutpie headers, with `run_walnuts`,
  `stanli_sample_walnuts_stream`, and npm's `sampler: "walnuts"`. Its
  `max_error` option controls within-trajectory step adaptation.
- Add browser NUTS/WALNUTS comparisons with synchronized parameter selection,
  shared plot axes, timing, ESS, and ESS/second. Bound live plotting work for
  large runs.
- Make generated-quantity RNG streams caller-owned internally; the existing C
  ABI keeps one stream per model.
- Route model `print()` through a serialized, replaceable
  `stanli::set_message_sink`, defaulting to stdout.
- Add `stanli_stan_to_mir` and Python's `stanli.stan_to_mir` for caching compiled
  MIR, plus `stanli_build_id` for identifying compatible runtime artifacts.

### Fixes

- Convert non-finite WALNUTS densities to `-inf` with zero gradients, preventing
  NaNs from poisoning warmup adaptation.
- Use a scratch RNG during column discovery and a fixed initial model seed,
  making optimization's generated quantities reproducible.

## 0.6.0

- Generate island reverse programs over doubles instead of replaying nested
  autodiff. Measured improvements reach 4.74x on `iohmm_reg`;
  `STANLI_NO_NATIVE_ADJ=1` restores replay. A `CALL` instruction lets island
  programs use the graph's full kernel vocabulary.
- Add ten executable stanc3 language fixtures alongside posteriordb, bringing
  the corpus to 129 models. Record deterministic output rows for every model,
  including parameter-only rows, and refresh references at in-support points.
- Fix transposed CSV output for arrays of matrices, normalization flags on user
  density calls, and the free-parameter count and transform of
  `sum_to_zero_matrix`.
- Rewrite [the contributor guide](docs/hacking.md), add a
  [lowering walkthrough](docs/lowering-walkthrough.md) and runtime-directory
  READMEs, and gate `clang-format` in CI.

## 0.5.1

- Re-release 0.5.0 with downloadable R runtime assets; no code changes. Publish
  releases only after attaching assets to the draft, fixing empty immutable
  releases.

## 0.5.0

Includes the shape fixes drafted for 0.4.1, which was never released.

### Sampling and bindings

- Run four chains in parallel by default, with independent RNG streams and
  draws identical to sequential execution. Enable `STAN_THREADS` in native
  builds and initialize each worker's autodiff stack.
- Add `fit.summary()` and `fit.diagnose()` with MCSE, quantiles, bulk/tail ESS,
  rank-normalized split-R-hat, divergences, treedepth, and E-BFMI.
  `fit.draws()` preserves chains; `fit[]` concatenates them; `fit.to_arviz()`
  includes sampler statistics.
- Add controls for chains, parallelism, thinning, saved warmup, unconstrained
  initial values, initialization radius, and tree depth in Python, C, and the
  CLI. Add `stanli_sample_multi`, `stanli_summary_stats`, `stanli_diagnose_text`,
  and `stanli_thread_safe` to the C API.
- Add L-BFGS optimization through `Model.optimize()`, returning output columns
  and an unconstrained point usable for initialization. It includes the
  transform Jacobian; `jacobian=False` is rejected. Constrained initialization
  and Pathfinder are not supported in this release.
- Add the R package: `stanli_model()`, `sample_model()`, `summary()`,
  `stanli_diagnose()`, `optimize_model()`, and `as_draws_array()`. Compile via
  embedded stanc3 or JavaScript/V8; `stanli_install()` downloads a pinned runtime
  and checks ABI compatibility. Available from
  [R-universe](https://seantalts.r-universe.dev) or a checkout; not yet on CRAN.
  (#33, #35)
- Put 117 verified models on the searchable, lazily loaded
  [demo page](https://seantalts.github.io/stanli/). Publish npm under
  `@seantalts/stanli`.

### Language support and fixes

- Add modern `ode_rk45`, `ode_bdf`, `ode_adams`, `ode_ckrk`, and `_tol`
  interfaces with vector states and variadic typed arguments, retaining the
  interpreter fallback. Fix invalid iterator ranges when packing ODE data.
- Add scalar/per-element `offset` and `multiplier`, including parameter-valued
  forms, plus `unit_vector`, `sum_to_zero_vector`, `corr_matrix`, `cov_matrix`,
  and square/rectangular `cholesky_factor_cov` transforms.
- Add transformed-data and model-block `print`/`reject`; parameter-dependent
  rejection remains unsupported in this release.
- Preserve per-evaluation initialization of buffers modified in place, fixing
  log densities that drifted between repeated evaluations. Resolve `rows()` in
  real arithmetic. Eight brms-shaped models verify against CmdStan. (#32)
- Fix data layout for whole arrays of vector outcomes in `multi_normal`,
  `multi_normal_cholesky`, `multi_normal_prec`, `multi_student_t`, and
  `multi_student_t_cholesky`.
- Support vectorized Dirichlet densities over arrays of simplexes and vectorized
  truncation, including one-sided bounds and count densities.

### Performance and maintenance

- Make re-rolling O(n log n) by replacing whole-use-list scans with bounded
  searches. Gate complexity with operation counts instead of wall time. (#36)
- Simplify runtime code and shorten documentation without measured behavior or
  performance changes; add coverage for optimization kill switches and
  `forward_value_only`. (#37, #39)

## 0.4.0

### Coverage and correctness

- Reach 71 of 72 densities, including count GLMs, ordinal, multivariate,
  multinomial, wishart, LKJ, and Wiener families, plus 90 of 105 distribution
  functions. `gaussian_dlm_obs` remains unsupported because it needs seven op
  inputs. See [coverage](docs/coverage.md).
- Support truncation/censoring through distribution functions and `log_diff_exp`.
- Honor GLM proportional-density flags, fixing constant offsets in `lp__`.
  Reject operations exceeding input capacity instead of corrupting memory.
- Use compact instantiations for the multivariate/multinomial tail: gradients
  and output values match CmdStan, but `lp__` can differ by a model-specific
  constant. See [compact densities](docs/lp-constant.md).
- Disable `STANLI_LITE_LP` by default everywhere, including the browser, so builds
  use the same `lp__` convention; compact-density limitations still apply.

### Browser, build, and tools

- Enable SIMD128, improving measured browser performance by 2–11% with bitwise
  gradient parity. Runtime payload is 1.52 MB gzipped; native library is
  22.2 MB installed and wheel 7.8 MB. The
  [density-pack experiment](docs/internal/archive/density-pack.md) records why side-loading
  uncommon densities was not retained.
- Split density kernels across nine translation units to reduce compiler memory
  and build serialization.
- Build `stanli_run` with in-process compilation when embedded stanc3 is
  available; install the CLI, checker, library, and headers via CMake.
- Report non-finite values in `stanli_check`. Add browser gradient benchmarks,
  lite-build verification, and `tools/verify_refs.py --no-lp` for builds with
  intentionally shifted log densities.
- Cancel superseded pull-request CI runs while preserving main and tag runs.

## 0.3.0

Includes changes drafted for 0.2.1, which was never released.

### Compatibility

- Switch sampling from `ecuyer1988` to CmdStan's `mixmax` initialization and RNG
  stream. Fixed seeds produce different draws than 0.2.0.
- Enable `STANLI_LITE_LP` by default in the browser, dropping density terms
  constant in active arguments. Gradients and outputs are bitwise identical to
  the exact build, but `lp__` shifts by a model-specific constant and rounding
  can change fixed-seed chains. Browser `lp__` is unsuitable for absolute-density
  comparisons, Bayes factors, marginal likelihoods, or bridge sampling.
  PyPI wheels retain exact builds. C's `stanli_exact_lp()`, Python's
  `stanli.exact_lp()`, and JS's `fit.exactLp` report the mode. See
  [lite log densities](docs/lp-constant.md). The browser default changes in 0.4.0.

### Browser and platform support

- Compile and sample Stan entirely in the browser using JavaScript stanc3 and
  WebAssembly. The [demo](https://seantalts.github.io/stanli/) provides parallel
  chains, live plots, R-hat/ESS, and CSV downloads.
- Add npm package `@seantalts/stanli` with `compile()`, `sample()`, streaming
  `onLive`, and `preload()`. Gzipped payload: 0.99 MB runtime plus 0.43 MB
  compiler; precompiled MIR avoids the compiler download.
- Replay 118 corpus models through WASM. `nn_rbm1bJ100` exceeds wasm32's 4 GB
  address space.
- Add Windows x86_64 wheels built with mingw-w64 and a bundled subprocess
  `stanc.exe`; MSVC and embedded Windows compilation are unsupported.

### Language and sampling

- Reach 46 of 72 densities, 87 of 105 distribution functions, and 47 of 129
  scalar functions, including truncation/censoring support. Add 34 scalar math
  functions and 18 distributions, verified against stanc3 signatures and
  CmdStan. See [coverage](docs/coverage.md).
- Offer `-DSTANLI_LITE_LP=ON`, reducing the stripped runtime from 14.9 MB to
  7.79 MB with the compatibility tradeoffs above.
- Check both value-only density and gradients during initialization, matching
  CmdStan's acceptance policy and fixing `lotka_volterra` sampling timeouts.
- Write NaN outputs and continue when generated quantities throw, preserving
  the rest of the sampled draws.
- Expose output rows through `stanli_wa_n_columns`, `stanli_wa_column_name`,
  `stanli_wa_seed`, and `stanli_wa_row`.
- Support a self-contained `stanli_run` with embedded stanc3: Stan source and
  JSON data in, CmdStan-shaped CSV out, without a separate toolchain.

### Performance and tooling

- Reuse `normal_id_glm_lpdf` partials and improve matrix-vector accumulation,
  with bitwise parity. Sampling time falls from 108 s to 58 s for diamonds and
  175 s to 98 s for prophet; median corpus gradient speedup reaches 2.07x CmdStan.
- Fix PyPI benchmark-table rendering and verify it with `readme_renderer` in
  `tools/gen_docs.py --check`.
- Add lite/exact comparison tooling and signature-derived function sweeps.

## 0.2.0

- Produce transformed parameters and generated quantities for all 119 compiling
  corpus models, using a per-draw interpreter where the output graph cannot
  express RNGs or runtime-dependent shapes/control flow.
- Compile parameter-dependent branches and ternaries to register programs with
  autodiff replay of the selected arm.
- Replay CmdStan density/gradient references in CI on four platforms, adding
  deterministic output checks for 20 models. Fix uninitialized real values to
  NaN and transposed batched-simplex output.
- Resolve kernel dispatch at bind time, unroll executor sweeps, fuse mixture
  lanes and stores, and fix re-rolling's compile-time blowup on repeated vector
  refills. Median gradient speedup reaches 2.00x CmdStan, with 92 of 119 models
  at parity or faster.
- Reject and retry non-finite initialization draws.
- Share the MIR interpreter across transformed data, ODEs, and generated
  quantities, and unify ODE/island register machines.
- Make Python's `Model.log_prob_grad` raise on failed evaluations and reject
  wrong-sized points with `ValueError`.
- Add `STANLI_PROFILE=1`, sampler differential tracing, a
  [contributor guide](docs/hacking.md), and generated documentation metrics.

Python `sample()` still returns declared parameters only; transformed parameters
and generated quantities are available through CLI CSV. Variational inference,
optimization, multi-chain threading, and Windows wheels are not yet supported.

## 0.1.0

First public release.

- Compile and sample Stan without a C++ toolchain using embedded stanc3 and an
  operation graph over precompiled Stan Math kernels.
- Run NUTS with diagonal-metric adaptation and maximum tree depth 10.
- Verify 118 of 120 posteriordb models against CmdStan: 45 bitwise identical,
  worst relative deviation 2.6e-12. Nine of ten benchmark models run gradients
  1.1–6.2x faster; `low_dim_gauss_mix` runs at 0.53x. Time to first draw is
  roughly 20x faster.
- Optimize graphs with loop re-rolling, in-place updates, forwarding,
  dead-write removal, and constant folding. `STANLI_NO_REROLL=1` disables
  re-rolling.
- Compile ODE callbacks to a register machine and solve values/sensitivities
  together, improving ODE evaluation by 29–39x. `STANLI_DEBUG_ODE=1` reports
  interpreter fallbacks.
- Write transformed parameters and generated quantities through a forward-only
  graph for 93 of 119 compiling models in the CLI.
- Ship macOS arm64/x86_64 and Linux x86_64/aarch64 wheels, 13.8 MB installed.

Python sampling returns declared parameters only. Variational inference,
optimization, multi-chain threading, convergence diagnostics, and Windows wheels
are not yet supported.
