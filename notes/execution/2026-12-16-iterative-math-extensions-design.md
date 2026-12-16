# Design 1-Pager (v2, post Codex & Fable review): Minimal Stan Extensions for Iterative Special Functions

**Revision context:** Grounded against Stanli `da621f622` (`origin/main`) and Stan Math v5.4.0 (`5252d51d`). Reviewed independently by Codex and Fable (Claude); incorporates all P0/P1 findings from both reviews.

**Goal.** Enable iterative, adaptive-truncation, and quadrature-based math/densities (`wiener_lpdf`, `beta_lcdf`, `gamma_p`/`gamma_q`, `com_poisson`, `lambert_w`, `inv_Phi`, `integrate_1d`) to run cleanly and fast without Stan Math's `13×` `var`-tape tax or redundant nested integrals.

---

## 1. Single-Pass `@grad(vg)` (Only — Drop 2-Arg `@vjp(fwd, bwd)`)

**Problem.** Existing 1-arg `@vjp(g)` (`runtime/src/stanlir_lower_mir.cpp:7299-7463`) runs primal `f(x)` in the forward pass and `g(x, y, dy)` in the reverse sweep, forcing iterative series (`wiener_lpdf`, `gamma_p`, `com_poisson`) to recompute the entire loop twice. A 2-arg `@vjp(fwd, bwd)` with a separate primal body `f` creates a two-primal drift hazard (values, domain checks, and rejections could diverge between `log_prob` / `write_array` and gradient paths).

**Design (`@grad(vg)` for scalar-output real functions):**
- **Single source of truth:** Define `f`'s primal as `vg(...).1` (no separate hand-written primal body). `vg(x...) -> tuple(real, real, ...)` runs in pure `double` (with `pullback_depth_` raised) and returns `(val, d_x1, ..., d_xk)` for every declared non-`data`, non-`int` argument.
- **Reuse existing `CustomVjp` (zero new IR opcodes, zero new AD code):** `ReverseAd::mark_reads` (`stanlir_ad.cpp:2402-2416`) already captures forward SSA values for a `CustomVjp` pullback region. Lower `@grad(vg)` onto existing `CustomVjp`, whose pullback captures the active partials from `vg` and returns `dy * d_xi`.
  - In fused per-observation `For` loops (`stanlir_ad.cpp:2627-2682`), `CustomVjp` runs forward + reverse in the same trip with **zero tape**!
  - In non-fused loops, captured partials push `8 bytes × active_partials × trips` (same as Stan Math's `operands_and_partials`). Note: `FOR_BLOCK` 64-lane SIMD only accepts straight-line bodies (`stanlir_block_plan.cpp:128`), so an iterative `vg` gets a fused scalar JIT loop, not 64-lane SIMD.
- **Mandatory Lowering/DCE fixes (caught in review):**
  1. **Activity specialization in the lowerer:** Today `CustomVjp`'s pullback `Yield`s `dx` for *all* declared `diff` args (even data-bound ones), keeping dead loop-carried accumulators alive before AD (`stanlir_passes.cpp:4541-4544`), and `run_post_ad_passes` does not run `prune_carried`. Fix: for every argument with `!vars[k]`, emit constant `0` in the pullback without reading its partial from `vg`.
  2. **`mark_unread_ops` exemption:** Today `mark_unread_ops` (`stanlir_passes.cpp:11931-11950`) pins unread checked-math ops (`lgamma`, `digamma`, `log1m`) with `kMayThrow | kKeepUnread`. Exempt unread `@grad` partials so `prune_carried` + `dead_code` remove dead accumulators and value-only (`write_array`) paths never evaluate dead `digamma`/`lgamma` partials.
  3. **Explicit IEEE / `0 * inf` contract:** State and test the exact rule when `dy == 0` and a stored partial is `±inf`/`NaN` (either explicit `dy == 0 ? 0 : dy * p` or Stan Math NaN parity — and check `matrix_fns.cpp:3023-3043` for the existing Wiener guard).
  4. **Hard refusal for unsupported arities:** Refuse `@vjp` with `!= 1` argument in `runtime/include/stanli/mir.hpp:858-860` so unknown forms never silently fall back to autodiffing `f`.
  5. **Verify with an IR regression test:** Lower a `@grad` `while`-loop carrying 5 accumulators with 1 active arg and assert the 4 dead accumulators disappear from the post-AD IR (and in `write_array` with `digamma`).

---

## 2. Drop `to_int(stop_gradient(x))`; Defer Opaque `stop_gradient(x)`

**Review findings:**
- **Series truncation does NOT need `to_int(stop_gradient(x))`:** Stan already allows `int K = 0; while (K < K_MAX && term_bound(K, theta) > tol) K += 1;` (and `real` counters in `while`). Meanwhile, Stanli's `int_of` (`stanlir_lower_mir.cpp:4331`) still requires compile-time-known container extents, so `to_int` wouldn't unlock dynamic array sizes anyway. Always enforce an explicit iteration cap `K_MAX`!
- **Inverse functions (`lambert_w`, `inv_Phi`) already work with 1-arg `@vjp(g)`:** Because `g(x, y, dy)` already receives the solved primal `y`, implicit derivatives (`dy / (exp(y) * (1 + y))`) don't need `stop_gradient` or the 1-step detached Newton trick (which is first-order only, loses accuracy if `F(x, y*) != 0`, and gives wrong 2nd derivatives under nested AD).
- **If `stop_gradient(x)` is ever added later:** Do **not** conflate it with `stanc3`'s `DataOnly` or lower it to `Copy` (which `copy_propagate` erases!). It must be an **opaque IR op** with no pullback, preserved by CSE/const-fold/algebraic simplification (test: `x - stop_gradient(x)` must keep derivative `1`), and restricted to `--stdlib` or warned on `target` misuse.

---

## 3. Quadrature & `wiener_full_lpdf` — Separate the Easy Win from the Hard One

Both reviews inspected Stan Math v5.4.0's `wiener_full_lpdf.hpp` and `hcubature.hpp` and uncovered **two huge immediate C++ wins** plus why a Stan-language `integrate_nd_vec` builtin is *not* the right v1:

### Immediate C++ wins for `cm_ddm` / `wiener_full_lpdf` (NO language change!)
1. **Upstream Stan Math `hcubature.hpp` stopping bug (HUGE catch!):** At `deps/math/stan/math/prim/functor/hcubature.hpp:436-485`, `error` and `val` are copied *once* before the loop (`436-437`), tested in the `while` condition (`455-457`), **and never updated in the loop body** (which updates `result` and `err` at `484-485`)! Any integral missing tolerance on the initial 17-point Genz–Malik rule runs all the way to the **6,000-evaluation cap** (~176 splits in 2D)! Fixing this stopping test alone (and upstreaming the bug report to `stan-dev/math`!) should dramatically accelerate `cm_ddm`.
2. **Activity-specialized Wiener kernel instantiation (`runtime/kernels/matrix_fns.cpp:2523-2533, 3056-3106`):** Today Stanli wraps *every* argument to `wiener_full_lpdf` as a `var`, forcing Stan Math's `is_autodiff_v` to run derivative cubatures even for `data` arguments (like `y`, or constant `sv`/`sw`/`st0`). Instantiating the active masks that matter immediately drops dead cubatures.
3. **Why `integrate_nd_vec` in Stan is NOT easy:** `wiener_full_lpdf` integrates at most **2D** (`sw`, `st0` — `sv` is already analytic inside `wiener5`), with at most **8** call sites (not 9), where `sw` and `st0` partials are **boundary evaluations / 1D boundary integrals** rather than interior integrands of the same domain, tolerances are staged on `log(|density|)`, and `hcubature.hpp` is scalar-only throughout (`Box::I_`, split priority, `kdivide`). If `cm_ddm` still needs more speed *after* fixing (1) and (2) and recording posterior reference points, build a Stanli-owned C++ vector `[p, ∂p]` integrator over `[0,1]^d` with error scaled by `|∫p|` and validate against high-precision references.

### Easy, high-value quadrature win (NO language change!)
- **Single-pass vector 1D Gauss–Kronrod inside `runtime/kernels/quadrature.cpp`:** Today Stan Math's `rev/functor/integrate_1d_adjoint.hpp:96-143` runs **$O(P)$ separate adaptive 1D integrals** and **$O(P^2)$ nested reverse passes** (one full reverse pass per node keeping only one adjoint!). Computing `[f, ∇f]` in **one** vector-valued adaptive 1D Gauss–Kronrod pass inside `quadrature.cpp` (preserving endpoint Leibniz terms `-f(a)*da + f(b)*db` and Stan Math's `f == 0 ⇒ NaN grad → 0` rule) eliminates $O(P^2)$ work with zero language changes.

---

## Action Plan (Tracked in Beads)

1. **`the Wiener gradient track` (Wiener, C++ first):** Fix the `hcubature` stopping bug + activity-specialized `wiener_full_lpdf` masks + analytic 4-param `wiener_lpdf` gradients (`s2_wiener` → `~3.5–4×` CmdStan; measure `cm_ddm` on real posterior reference points). File upstream Stan Math issue for `hcubature.hpp:436-485`.
2. **New bead — Language: `@grad(vg)` single-pass custom gradients:** Implement `@grad(vg)` (reusing `CustomVjp` captures, lowerer activity specialization, `mark_unread_ops` exemption, explicit `0 * inf` contract, hard refusal for 2-arg `@vjp`, IR DCE regression test).
3. **New bead — Perf: single-pass vector 1D quadrature in `runtime/kernels/quadrature.cpp`:** Replace Stan Math's $O(P^2)$ `integrate_1d` reverse pass with single-pass `[f, ∇f]` adaptive Gauss–Kronrod (with endpoint Leibniz terms).
