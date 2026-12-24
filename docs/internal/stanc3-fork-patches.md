# `seantalts/stanc3` Fork Patch Inventory

Tracks the commits carried on the `stanli` branch of
[`seantalts/stanc3`](https://github.com/seantalts/stanc3) on top of upstream
`stan-dev/stanc3` `master` (`985676e8d`, rebased 2026-12-23; currently pinned at
`054329405` in `deps/pins.env`).

Update this list whenever commits are added, dropped, or upstreamed so we can
batch-send upstreamable fixes to `stan-dev/stanc3`.

## Upstreamable Bugfixes & Compiler Performance (25 commits)

### Typechecker & Semantics
- `47de6cc5c` — Fold integer arithmetic with Stan's int32 semantics
- `9bc77827d` — Type the terms that truncation adds
- `054329405` *(supersedes `139441cbd`)* — Align `DataOnly` `UInt` slots in `SignatureMismatch.check_convertable_types` (fixes ICE introduced by upstream `#1798` when returning/assigning an `AutoDiffable` `int` expression inside a `tuple(..., int)`, while preserving `map_rect`'s `data int` rejection)

### Dead-Code Elimination & Purity
- `0d609bdb5` — Keep unused draws in dead-code elimination
- `9e26a9f2b` — Keep globals out of the live-variable sets in dead-code elimination
- `82cd49357` — Keep assignments that check sizes in dead-code elimination
- `335a524f4` — Keep expressions that can throw in dead-code elimination
- `18ba2d376` — Keep indexed reads that can throw, and drop dead calls that cannot
- `837803a56` — Keep the bounds check when indexing into a slice

### Loop Vectorization & Optimization Correctness
- `2591a5235` — Vectorize loops only where the result matches the loop
- `f4105e3c5` — Treat an `_lp` statement call as a read of `target` in `vectorize_loops`
- `7b44a52f7` — Vectorize a loop whose statements share a row-private element
- `75b6da170` — Check a loop's lower bound against the body's writes in `vectorize_loops`
- `0d113f34c` — Keep loops that contain a `return` as loops in `vectorize_loops`
- `351cd5545` — Keep a statement in the loop when it uses a variable declared in the loop body
- `539470398` — Remove partial evaluation rewrites that narrow a function's domain
- `acdb8e2bf` — Promote data copies that copy propagation puts into a ternary branch
- `02b211d3c` — Keep matrix builders inside container literals AoS in the SoA pass
- `90c4cdcf8` — Inspect ternary branches when finding SoA demotions
- `ea459cb72` — Demote an assignment whose value comes from a matrix ternary
- `79ddb8b30` — Preserve tuple element promotions under `--Oexperimental` AD-level optimization
- `8fabe6ee1` — Compute dot products without fused multiply-add

### Compiler Speed & Stack Safety
- `c40d1a325` — Add an opt-in cache for built-in signature resolution
- `8e228c72a` — Deserialize built-in overload sets on first use
- `c77f23c00` — Run each dataflow pass once over the program blocks
- `680296da3` — Speed up warning rendering and the dataflow analyses
- `dcd352345` — Walk `else-if` chains with loops so long chains fit a small stack

## Stanli-Specific Language Extensions (10 commits)

These support Stanli's `--stdlib` Stan standard library and custom AD/vectorization annotations and are kept on the fork unless upstream wants them:

- `b133db4c6` — Register `@latent` as a known annotation
- `f14ff6cd4` — Add `--stdlib` mode (builtin shadowing, typed intrinsics, string check helpers) and `@vjp` function annotation
- `3cb4558a6` — Add the `@grad(vg)` annotation: one function gives a value and its partials
- `34afcc33a` — Add the `@vectorize` annotation: run a scalar user function on each element
- `b0968e99d` — Redesign `@grad` to use a body with scoped return `with_grad(v, dx, ...)`
- `ab24b54db` — Fix `@grad` promotion type, density `propto__` forwarding, and ragged array zeros
- `5e8fefa4a` — Update `parser.messages` for rebased `--stdlib` rules
- `af07165d5` — Require body for `@vjp`/`@grad`/`@vectorize` and update expect tests for rebased master

*(Note: `139441cbd` is reverted by `054329405` and can be squashed/dropped on the next rebase.)*
