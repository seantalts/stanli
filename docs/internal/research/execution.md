# Execution coverage and interpreter research

> **Status:** Historical research log, superseded by StanLIR and the shipped
> `veclift` native / WebAssembly SIMD128 JIT. See
> [`docs/how-it-works.md`](../../how-it-works.md) and
> [`docs/hacking.md`](../../hacking.md) for the current architecture and ownership.

Latest function slice: [hypergeometric_1F0](../../../notes/execution/2026-09-29-hypergeometric-1f0.md)
uses the existing shared scalar kernel across compiled engines and MIR. Its
report refreshes ten function gaps across five contexts and separates missing
capabilities from actual interpreter fallback.

[Bounded nested real arrays](../../../notes/execution/2026-09-29-bounded-nested-arrays.md)
extend output blocks to changing outer lengths with fixed inner dimensions,
using existing multidimensional indexing and real-array sums.
The [refusal-cost follow-up](../../../notes/execution/2026-09-29-bounded-refusal-cost.md)
avoids trial construction for provably over-budget updates; the measured
oversized cases no longer show the original setup penalty.
[Complete array-fill proofs](../../../notes/execution/2026-09-29-complete-array-fills.md)
shipped in #415. [Bounded output blocks](../../../notes/execution/2026-09-29-bounded-output-blocks.md)
record the shared admission limits and execution policy.

Start with the [inventory and bounded-storage results](../../../notes/execution/2026-09-29-execution-inventory-and-bounded-storage.md):
no application callback fallback found in the surveyed corpus; the probe
exposed a logical-length bug in the existing structured engine. The
[working checklist](../../../notes/execution/2026-09-29-execution-coverage-checklist.md)
holds the gap map, dependencies, validation gates and design checkpoints.
Use the [remaining MIR uses report](../../../notes/execution/2026-09-29-mir-interpreter-remaining-uses.md)
for the source audit after PRs #407 and #408: production entry points, concrete
remaining coverage gaps, and opportunities to reuse existing engines. The
[execution roadmap](../../../notes/execution/2026-09-28-execution-engines-and-roadmap.md)
explains graph, register and structured-loop execution, instruction dispatch,
and why local autodiff tapes are a separate cost from MIR interpretation.
The goal is predictable native performance, not deleting an interpreter at any cost.

| Question | Evidence to open |
| --- | --- |
| What should we work on next? | [Bounded output results](../../../notes/execution/2026-09-29-bounded-output-blocks.md) describe the implemented slice and remaining type/effect/callback limits. [Inventory and probe](../../../notes/execution/2026-09-29-execution-inventory-and-bounded-storage.md): current selections, scoped traces, logical-length fix and remaining admission/capacity design gates. [Fable comparison](../../../notes/execution/2026-09-29-fable-next-steps-review.md) explains the agreed order. |
| What did the container-RNG experiment establish? | [Results](../../../notes/execution/2026-09-29-container-rng-results.md): shared upstream vectorized calls, correctness and native gains. Setup tradeoff accepted for normal end-to-end use; merged in #410. |
| What changed for integers and standalone containers? | [Integer results](../../../notes/execution/2026-09-29-integer-expression-results.md) and [standalone results](../../../notes/execution/2026-09-29-standalone-container-results.md): existing-engine admission, native phase costs, independent oracles, rejected layout roundtrips and remaining limits. |
| What happened to the final interpreted output case in the recorded corpus? | [Scalar initialization](../../../notes/execution/2026-09-29-uninitialized-int-results.md): preserve Stan's sentinel in compiled declarations; coverage, independent reference and native timings. |
| What remains beyond bounded output blocks? | [Local storage](../../../notes/execution/2026-09-29-local-storage-checkpoint.md): measured removable cost, proposed closed bounded regions in the existing engine, logical-length and capacity contracts. |
| Where does MIR still run, and which remaining gaps are worth investigating? | [Remaining uses](../../../notes/execution/2026-09-29-mir-interpreter-remaining-uses.md): callbacks, whole-output fallback, standalone functions, preparation, probes and initialization; source evidence, not new timing measurements. |
| Can fallback be local, and how do we approach broader Stan compatibility? | [Strategy](../../../notes/execution/2026-09-29-local-fallback-and-coverage-strategy.md) and [Fable review with corrections](../../../notes/execution/2026-09-29-fable-local-fallback-review.md): proposed region boundaries, dynamic storage/call frames, derivative contracts and staged evaluation; no implementation selected. |
| Which fallbacks have been closed? | Roadmap coverage table, then its linked per-capability reports. |
| Nested runtime loops and integer-local resets | [Nested-loop results](../../../notes/execution/2026-09-28-nested-loop-coverage.md): about 111× warm-gradient gain on the measured fixture; startup/canary limits included. |
| Return semantics and standalone function caching | [Function exits](../../../notes/execution/2026-09-28-function-exits.md), [standalone results](../../../notes/execution/2026-09-28-standalone-function-results.md): fixed-shape admission, bounded specialization and churn. |
| Callback shapes and solver inputs | [Matrix geometry](../../../notes/execution/2026-09-28-callback-geometry-results.md), [nested arrays](../../../notes/execution/2026-09-28-nested-callback-coverage.md), [runtime controls](../../../notes/execution/2026-09-28-runtime-solver-controls.md). Runtime integer/control coverage is scoped to generated quantities. |
| RNG draw ordering and refusal | [Scalar](../../../notes/execution/2026-09-28-scalar-rng-implementation.md) and [vector](../../../notes/execution/2026-09-28-vector-rng-implementation.md) reports. Ordinary non-stochastic parity checks do not establish seeded RNG parity. |
| Removing local tapes | [Normal GLM](../../../notes/execution/2026-09-28-normal-glm-results.md), [Cholesky correlation](../../../notes/execution/2026-09-28-cholesky-correlation-results.md): shared Stan arithmetic, exceptional fallbacks, memory costs. |

## Ideas already evaluated

[Structured callbacks](../../../notes/execution/2026-09-28-structured-callback-results.md)
and per-call loop histories were correct in their bounded tests but slower.
[Guarded register-path reuse](../../../notes/execution/2026-09-28-loop-history-followup.md)
improved tested warm solves by 1.7–2.3× but added first-call work and memory.
All these prototypes and code-generation probes were
[removed before merge](../../../notes/execution/2026-09-29-execution-code-cleanup.md).
A general dynamic-value replacement is
[deferred](../../../notes/execution/2026-09-28-general-value-program-decision.md).
Do not recreate a removed backend merely to reduce interpreter counters.
A historical Cranelift JIT crate (StanLIR milestone 0B) was later replaced by
`veclift` and removed. It compiled 0A's SLR1 modules
and matches `InterpRunner` bit for bit on the cases tested. On a fused GLM
loop it matches a scalar reference bit for bit but runs about 4–5× slower
than clang, because it keeps every value in memory
([results](../../../notes/execution/2026-12-06-stanlir-jit-crate.md)).

Functions written in Stan under `runtime/stdlib` (`runtime/stdlib/README.md`)
replace Stan Math where they are as accurate and fast: all eight
matrix-argument densities, `std_normal_lcdf`/`lccdf` of a real and
`log_inv_logit_diff`, the last two with a hand-written derivative (`@vjp`).
The dense densities first waited for a values-only LDLT
([2026-12-12, matrix densities](../../../notes/execution/2026-12-12-stdlib-matrix-densities.md));
with it they prepare in 2–5 ms, and their gradients are level or faster
([2026-12-12, one stdlib program](../../../notes/execution/2026-12-12-stdlib-unified-mir.md)).
The 88 scalar densities, CDFs and LPMFs are one Stan function per file in
`runtime/stdlib/scalar`. The inline pass reads them and lowers the calls
that it accepts to StanLIR, for the direct IR walker, the `veclift` JIT and the
WASM JIT; their generated C++ kernels are gone. A model whose scalar
density calls inline prepares 0.3–1.5 ms slower for it
([2026-12-12, scalar densities](../../../notes/execution/2026-12-12-stdlib-scalar-migration.md)).

Dynamic storage, general call frames/recursion, some active-density solver
inputs, and preparation/initialization remain distinct contracts. Verify exact
current admission in source/tests before treating a historical refusal as open.
Use the [maintained benchmark coverage](../../benchmarks.md#how-we-measure)
and [execution diagnostics](../../hacking.md) for new measurements. A known
24-ULP large-branch stress discrepancy remains documented; tolerances were not
widened to accept the experiments.
