# Document catalog

Lookup inventory for repository-owned Markdown documents (including published
reports and source-adjacent guides). Vendored dependencies and generated MIR are
excluded. Start with [the short index](README.md); do not read this entire catalog
or its linked archives into context by default. Status labels identify document
roles, not a claim that every proposal was implemented.

Raw non-Markdown evidence is indexed separately in [artifacts](artifacts/README.md).
Execution result JSON lives beside its reports under `notes/execution/data/`;
older performance evidence is under `notes/performance/`. Keep embedded source
paths and hashes in raw records unchanged.

## Entry points and human guides

| Document | Contents / use |
| --- | --- |
| [Project priorities](../../AGENTS.md) | Repository policy and required research reading. |
| [Changelog](../../CHANGELOG.md) | Release-by-release behavior, compatibility and packaging changes. |
| [Project overview](../../README.md) | Project overview, package entry points, architecture and measured headlines. |
| [Why should I trust this?](../../TESTING.md) | Numerical gates, exceptions, validation and CI. |
| [Third-party components in the stanli binary](../../THIRD_PARTY_LICENSES.md) | Bundled dependency licenses and attribution. |
| [Documentation](../README.md) | Human reading map by task: use, understand, validate or contribute. |
| [2026-09-11 · Performance measurements](../../notes/performance/2026-09-11-posteriordb-benchmark.md) | Human-facing guide or maintained technical contract. |
| [Historical benchmark experiments](../../notes/performance/benchmark-history.md) | Human-facing guide or maintained technical contract. |
| [Failed and abandoned performance experiments](../../notes/performance/failed-experiments.md) | Lookup table of rejected/abandoned perf experiments, root causes, and re-test triggers. |
| [Corpus benchmark protocol, version 4](../benchmarks.md#how-we-measure) | Timed boundaries, numerical gate, repetition and publication rules. |
| [Benchmarks](../benchmarks.md) | Published model comparisons; accepted pairs, incomplete cases and limits. |
| [brms performance and numerics](../../notes/performance/2026-09-16-brms-performance.md) | Human-facing guide or maintained technical contract. |
| [2026-12-07 · reduce_sum on a fixed ParFor partition](../../notes/performance/2026-12-07-reduce-sum-parfor.md) | Determinism, 4-chain contention and preparation root causes; H3 results; open costs at one thread per chain and in preparation for very long slices. |
| [2026-12-09 · Row-partitioned fused GLM and its chain team](../../notes/performance/2026-12-09-row-partition.md) | The fixed row partition of row-separable kernels, team dispatch and its gate; tpc-1, scaling, 4-chain and saturated-machine results on Mac and Linux. |
| [Build and pull-request latency](../../notes/performance/build-performance.md) | Human-facing guide or maintained technical contract. |
| [lp\_\_ and dropped constants](../lp-constant.md) | Human-facing guide or maintained technical contract. |
| [Every model](../../TESTING.md#every-model) | Each corpus model with the limit on its log density, gradient and outputs. Generated from the references and the ULP ledger. |
| [Probability-function coverage](../coverage.md) | Builtin signature coverage and unsupported overloads. |
| [Coming from cmdstanr](../from-cmdstanr.md) | Human-facing guide or maintained technical contract. |
| [Hacking on stanli](../hacking.md) | Code ownership, development recipes, diagnostics and validation. |
| [Multi-objective hill climbing](../hill-climbing.md) | Pareto scorecard, hard ratchets, three-bucket evaluation split, and Two-Stroke optimization workflow. |
| [How stanli works and why it is fast](../how-it-works.md) | Architecture and execution explained for readers new to the runtime. |
| [Research index for agents](README.md) | Start here before research; choose one topic. |
| [Historical plans and reviews](archive/README.md) | How to interpret archived plans and recover full versions. |
| [Machine-readable evidence](artifacts/README.md) | Raw evidence owners, readers and provenance rules. |
| [Compiler, layout and preparation research](research/compiler.md) | Short topic map; follow links only as needed. |
| [Execution coverage and interpreter research](research/execution.md) | Short topic map; follow links only as needed. |
| [Loops, recording and memory](research/loops.md) | Short topic map; follow links only as needed. |
| [Numerical fidelity and measurement evidence](research/numerics.md) | Short topic map; follow links only as needed. |
| [Packaging, interfaces and installation](research/packaging.md) | Short topic map; follow links only as needed. |
| [Native parallel reductions](research/parallelism.md) | Short topic map; follow links only as needed. |
| [lp__ and dropped constants](../lp-constant.md) | Human-facing guide or maintained technical contract. |
| [Tutorial: three small models through every layer](../lowering-walkthrough.md) | Three small models traced through compiler and execution layers. |
| [Within-chain parallelism](../within-chain-parallelism.md) | Supported opt-in within-chain parallelism and API settings. |
| [Native stanfit compatibility](../../notes/validation/2026-09-16-stanfit-compatibility.md) | Human-facing guide or maintained technical contract. |
| [Generated models and R workflows](../teaching.md) | Human-facing guide or maintained technical contract. |
| [Teaching Bayesian workflow with stanli](../teaching.md) | Human-facing guide or maintained technical contract. |
| [JavaScript and browser guide](../../js/README.md) | Browser/Node package, compilation, sampling and deployment. |
| [Research evidence](../../notes/README.md) | Where to write and find topical research evidence. |
| [Python interface guide](../../python/README.md) | Python installation, model/function APIs, sampling and outputs. |
| [stanli for R](../../r/README.md) | R installation, fitting, draws, diagnostics and ecosystem interfaces. |

## Corpus and test guides

| Document | Contents / use |
| --- | --- |
| [Generated Stan conformance harness](../../harnesses/conformance/README.md) | Fixture scope, provenance or test workflow. |
| [Models from brms](../../tests/brms/README.md) | Fixture scope, provenance or test workflow. |
| [Models from cogmod](../../tests/cogmod/README.md) | Fixture scope, provenance or test workflow. |
| [Model from ctsem](../../tests/ctsem/README.md) | Fixture scope, provenance or test workflow. |
| [Model from OncoBayes2](../../tests/oncobayes2/README.md) | Fixture scope, provenance or test workflow. |
| [Models from rstanarm](../../tests/rstanarm/README.md) | Fixture scope, provenance or test workflow. |
| [Models from multinma](../../tests/multinma/README.md) | Fixture scope, provenance or test workflow. |
| [Models from EpiNow2](../../tests/epinow2/README.md) | Fixture scope, provenance or test workflow. |
| [Models from mlumr](../../tests/mlumr/README.md) | Fixture scope, provenance or test workflow. |
| [Model from rbioacc](../../tests/rbioacc/README.md) | Fixture scope, provenance or test workflow. |
| [Model from BeeGUTS](../../tests/beeguts/README.md) | Fixture scope, provenance or test workflow. |
| [Models from hdbayes](../../tests/hdbayes/README.md) | Fixture scope, provenance or test workflow. |
| [Model from EcoEnsemble](../../tests/ecoensemble/README.md) | Fixture scope, provenance or test workflow. |
| [Model from bayesdfa](../../tests/bayesdfa/README.md) | Fixture scope, provenance or test workflow. |
| [Models from walker](../../tests/walker/README.md) | Fixture scope, provenance or test workflow. |
| [Model from rmsb](../../tests/rmsb/README.md) | Fixture scope, provenance or test workflow. |
| [Models from bmgarch](../../tests/bmgarch/README.md) | Fixture scope, provenance or test workflow. |
| [Models from hBayesDM](../../tests/hbayesdm/README.md) | Fixture scope, provenance or test workflow. |
| [Models from stan-dev/example-models](../../tests/examplemodels/README.md) | Fixture scope, provenance or test workflow. |
| [Models from permissive Stan case studies](../../tests/casestudies/README.md) | Fixture scope, provenance or test workflow. |
| [Programs from the Stan User's Guide](../../tests/stanguide/README.md) | Fixture scope, provenance or test workflow. |
| [Compiler producer fixtures](../../tests/compiler/README.md) | Fixture scope, provenance or test workflow. |
| [Stan teaching-model corpus for Stanli](../../tests/educational/IMPORT_README.md) | Fixture scope, provenance or test workflow. |
| [Models from Aalto Stan lessons](../../tests/educational/README.md) | Fixture scope, provenance or test workflow. |
| [Historical Aalto fixture experiment — 2026-09-14](../../tests/educational/RESULTS.md) | Fixture scope, provenance or test workflow. |
| [Integrated function coverage](../../tests/function_coverage/README.md) | Fixture scope, provenance or test workflow. |
| [Stan source lit tests](../../tests/lit/README.md) | Fixture scope, provenance or test workflow. |
| [Provenance and licensing](../../tests/rethinking/PROVENANCE.md) | Fixture scope, provenance or test workflow. |
| [Models from rethinking](../../tests/rethinking/README.md) | Fixture scope, provenance or test workflow. |
| [stanc3 test models against CmdStan](../../tests/stanc3_good/README.md) | Fixture scope, provenance or test workflow. |
| [Lowering regressions](../../tests/regressions/README.md) | Fixture scope, provenance or test workflow. |
| [2026-11-20 · Build options that no CI job builds](../../notes/validation/audit-2026-11-20-unbuilt-options.md) | AVX2 kernels, `STANLI_ISA`, UBSan and native no-thread builds: definition, users and what to do. |
| [2026-11-20 · Where stanli is less accurate than CmdStan](../../notes/validation/audit-2026-11-20-accuracy-vs-cmdstan.md) | The 27 ledger entries farther from the 80-digit value than CmdStan: 25 from the summation order of merged loops, the fixes proposed, and the scoring tools. |
| [2026-12-06 · The default tier's gate and the 80-digit oracle](../../notes/validation/2026-12-06-default-tier-oracle.md) | The three-tier contract's default gate, its calibration over the corpus, the 1-ULP nudge, the exact dense path (`nn_rbm1bJ100` in 449 s), the rstanarm fixtures at 80 digits, and the size sweep at 10^5 rows. |

## Execution research

| Document | Contents / use |
| --- | --- |
| [2026-12-12 · The scalar densities as stdlib Stan functions](../../notes/execution/2026-12-12-stdlib-scalar-migration.md) | The 88 scalar densities as one Stan function per file, one program per file decoded lazily, `StdlibDensity` read by both the inline pass and `gen_stdlib.py`, `OP_STD_NORMAL_LCDF_SCALAR` and `stdlib_inline.inc` deleted, why lognormal keeps the exact derivative, the CDF inline budget, gradient/preparation/memory/size tables, the preparation cost of decoding the densities that inline, the batched `ordered_probit`. |
| [2026-12-12 · One stdlib MIR program, the dense matrix densities, and `@vjp` special functions](../../notes/execution/2026-12-12-stdlib-unified-mir.md) | `stdlib.stan` compiled to one embedded program, dispatch by Stan name, the five intrinsics, all eight matrix densities off their kernels (preparation, memory and gradient table by K), `std_normal_lcdf` and `log_inv_logit_diff` as `@vjp` functions, rmsb timings, the `loop_data_tables` region bug, what the scalar migration inherits. |
| [2026-12-12 · Matrix-argument densities as stdlib Stan functions](../../notes/execution/2026-12-12-stdlib-matrix-densities.md) | Four Cholesky-form densities moved from var-tape kernels to `runtime/stdlib/matrix`; why the dense forms wait for an LDLT primitive (preparation and gradient table by K), per-loop preparation cost, the remaining kernels' missing shape checks. |
| [2026-12-06 · StanLIR milestone 0B: Cranelift JIT crate](../../notes/execution/2026-12-06-stanlir-jit-crate.md) | Dated results, proof limits and linked evidence: SLR1/ABI 1 alignment with 0A, bitwise conformance with `InterpRunner`, bitwise GLM check, speed against clang, size, the `__muldc3` link hazard. |
| [2026-09-29 · Bounded nested real arrays](../../notes/execution/2026-09-29-bounded-nested-arrays.md) | Fixed inner shapes with changing outer length, multi-axis indexing and sum proofs, remaining layout limits, native/oracle evidence. |
| [2026-09-29 · Bounded refusal cost](../../notes/execution/2026-09-29-bounded-refusal-cost.md) | Early resource refusal, unchanged coverage, setup and complete-inference comparisons, intermediate and excluded runs. |
| [2026-09-29 · Shared hypergeometric support](../../notes/execution/2026-09-29-hypergeometric-1f0.md) | Function/context gap refresh, shared scalar kernel, upstream error/derivative behavior, numerical and native evidence. |
| [2026-09-29 · Complete array-fill proofs](../../notes/execution/2026-09-29-complete-array-fills.md) | Branch-complete fills, range unions for overwrites, remaining construction limits, independent references and native measurements. |
| [2026-09-29 · Bounded integer output blocks](../../notes/execution/2026-09-29-bounded-integer-blocks.md) | Full logical initialization and int32 partial-sum proofs, adversarial refusals, independent oracle and native comparisons. |
| [2026-09-29 · Bounded vector output blocks](../../notes/execution/2026-09-29-bounded-vector-blocks.md) | Vector/row-vector admission, shape and sum proofs, MIR indexed-write correction, and native comparisons. |
| [2026-09-29 · Bounded generated-quantity blocks](../../notes/execution/2026-09-29-bounded-output-blocks.md) | Closed-block admission, resource limits, logical-length tests, existing structured execution policy, and native measurements. |
| [2026-09-29 · Execution inventory and bounded-storage probe](../../notes/execution/2026-09-29-execution-inventory-and-bounded-storage.md) | Corpus and fixture execution selections, scoped runtime traces, logical-length correctness fix, native measurements and remaining admission design gates. |
| [2026-09-28 · Next coverage slice: shape-preserving retained callbacks](../../notes/execution/2026-09-28-callback-geometry-plan.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Matrix geometry at retained callback boundaries](../../notes/execution/2026-09-28-callback-geometry-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Callback return safety before broader exit lowering](../../notes/execution/2026-09-28-callback-return-guards.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Compile value-only callbacks with runtime real arguments](../../notes/execution/2026-09-28-callback-runtime-values-plan.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Compile value-only runtime callback arguments](../../notes/execution/2026-09-28-callback-runtime-values-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Cholesky correlation: exact retained scalar reverse](../../notes/execution/2026-09-28-cholesky-correlation-plan.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Retained Cholesky-correlation reverse](../../notes/execution/2026-09-28-cholesky-correlation-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Decision: the next execution architecture](../../notes/execution/2026-09-28-codegen-decision.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Large callback loops: preparation improves, execution regresses](../../notes/execution/2026-09-28-constant-loop-decision.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Execution census: first implementation slice](../../notes/execution/2026-09-28-execution-census-implementation.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Faster execution without surprising fallbacks](../../notes/execution/2026-09-28-execution-engines-and-roadmap.md) | Current coverage summary and remaining research boundaries. |
| [2026-09-28 · Fable review: General value representation](../../notes/execution/2026-09-28-fable-architecture-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: callback matrix geometry plan](../../notes/execution/2026-09-28-fable-callback-geometry-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: matrix callback implementation](../../notes/execution/2026-09-28-fable-callback-implementation-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: runtime callback values](../../notes/execution/2026-09-28-fable-callback-runtime-values-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: retained Cholesky-correlation reverse](../../notes/execution/2026-09-28-fable-cholesky-correlation-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review of code-generation decision](../../notes/execution/2026-09-28-fable-codegen-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: shared function exits](../../notes/execution/2026-09-28-fable-function-exits-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: keep working in roadmap order](../../notes/execution/2026-09-28-fable-next-runtime-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: normal identity GLM recorder](../../notes/execution/2026-09-28-fable-normal-glm-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Roadmap review: findings and dispositions](../../notes/execution/2026-09-28-fable-roadmap-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: Inactive solver scratch](../../notes/execution/2026-09-28-fable-scratch-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: standalone function plan](../../notes/execution/2026-09-28-fable-standalone-function-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: standalone compiled calls](../../notes/execution/2026-09-28-fable-standalone-implementation-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Fable review: remaining RNG coverage](../../notes/execution/2026-09-28-fable-vector-rng-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · For-bound semantics: Fable review](../../notes/execution/2026-09-28-for-bound-semantics-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Stan loop semantics, using the existing engines](../../notes/execution/2026-09-28-for-bound-semantics.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Shared compiled function exits](../../notes/execution/2026-09-28-function-exits.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Deferred general-value runtime proposal](../../notes/execution/2026-09-28-general-value-program-decision.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Interpreter audit: baseline and current disposition](../../notes/execution/2026-09-28-interpreter-gap-audit.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Loop-aware register reverse: correct on the probe, slower in complete solves](../../notes/execution/2026-09-28-loop-adjoint-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Continued native execution experiments](../../notes/execution/2026-09-28-loop-history-followup.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Pinned Stan Math expression arguments: two oracle limitations](../../notes/execution/2026-09-28-matrix-callback-upstream-exceptions.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Native integer operations in the existing register engine](../../notes/execution/2026-09-28-native-integer-coverage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Native kernel profile and next evaluator](../../notes/execution/2026-09-28-native-kernel-profile.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Nested callback arrays in the existing engines](../../notes/execution/2026-09-28-nested-callback-coverage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Nested loops stay in the existing register engine](../../notes/execution/2026-09-28-nested-loop-coverage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Runtime boundary and continued native-performance work](../../notes/execution/2026-09-28-next-runtime-design-decision.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Normal identity GLM: direct partial recording](../../notes/execution/2026-09-28-normal-glm-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Fill existing execution-engine gaps before replacing MirInterp](../../notes/execution/2026-09-28-runtime-for-coverage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Fable review: runtime for-loop coverage](../../notes/execution/2026-09-28-runtime-for-fable-review.md) | Review findings, corrections and remaining concerns. |
| [2026-09-28 · Runtime indexing in compiled callbacks](../../notes/execution/2026-09-28-runtime-index-coverage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Runtime integer callback arguments in generated quantities](../../notes/execution/2026-09-28-runtime-integer-callbacks.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Runtime solver controls in generated quantities](../../notes/execution/2026-09-28-runtime-solver-controls.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Scalar RNG compiled coverage](../../notes/execution/2026-09-28-scalar-rng-implementation.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Compiled standalone function calls: next bounded slice](../../notes/execution/2026-09-28-standalone-function-plan.md) | Proof/evaluator or decision; check status before proposing work. |
| [2026-09-28 · Compiled standalone functions: implementation and measurements](../../notes/execution/2026-09-28-standalone-function-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Structured callback experiment: correct, but slower on the tested solves](../../notes/execution/2026-09-28-structured-callback-results.md) | Dated results, proof limits and linked evidence. |
| [2026-09-28 · Remaining RNG name and context coverage](../../notes/execution/2026-09-28-vector-rng-implementation.md) | Dated results, proof limits and linked evidence. |
| [2026-09-29 · Execution coverage: pre-merge code and benchmark audit](../../notes/execution/2026-09-29-execution-code-cleanup.md) | Removed code, retained benchmarks and validation. |
| [2026-09-29 · Container RNG arguments in the existing engines](../../notes/execution/2026-09-29-container-rng-results.md) | Values/stream/error parity and native measurements; setup tradeoff accepted for normal use, not yet merged. |
| [Integer-expression results](../../notes/execution/2026-09-29-integer-expression-results.md) | Existing register division/remainder and proved array-literal reductions; independent oracle and normal-use tradeoff. |
| [Integer-expression measurements](../../notes/execution/data/2026-09-29-integer-expression-performance.json) | Raw paired native phase timings, source/binary identities and canaries. |
| [Standalone nested-container results](../../notes/execution/2026-09-29-standalone-container-results.md) | Prepared layout adapters and proved no-op returns; correctness, native gains, rejected roundtrips and remaining contracts. |
| [Standalone container measurements](../../notes/execution/data/2026-09-29-standalone-container-performance.json) | Paired native calls, independent CmdStan layout oracle and rejected iterations. |
| [Scalar integer initialization](../../notes/execution/2026-09-29-uninitialized-int-results.md) | Final corpus output refusal, sentinel semantics, independent oracle and native timings. |
| [Scalar initialization measurements](../../notes/execution/data/2026-09-29-uninitialized-int-performance.json) | Paired native phases, normal-use canaries and binary identities. |
| [Recorded-corpus output coverage](../../notes/execution/data/2026-09-29-output-coverage.txt) | All 329 recorded models select complete compiled outputs after the scalar-initialization fix; other MIR roles are outside this report. |
| [Local-storage design checkpoint](../../notes/execution/2026-09-29-local-storage-checkpoint.md) | Proposed closed bounded regions before local MIR; scope, proof obligations and evaluation plan. |
| [Fable next-steps review and comparison](../../notes/execution/2026-09-29-fable-next-steps-review.md) | Revised ordering after PR #410: focused context inventory, then direct admission or bounded-region probe; verbatim review, source corrections and deferred work. |
| [Local fallback opportunity measurements](../../notes/execution/data/2026-09-29-local-fallback-opportunity.json) | Whole-output MIR versus fixed-storage source control; potential savings, not an implemented boundary. |
| [2026-09-29 · Execution coverage: working checklist](../../notes/execution/2026-09-29-execution-coverage-checklist.md) | Hierarchical implementation queue: known gaps, direct extensions, local fallback experiments, design checkpoints and performance/correctness gates. |
| [2026-09-29 · Remaining uses of the MIR interpreter](../../notes/execution/2026-09-29-mir-interpreter-remaining-uses.md) | Source audit after #407/#408: production entry points, remaining refusals, existing-engine opportunities and diagnostic limits. |
| [2026-09-29 · Local fallbacks and a route to broad Stan coverage](../../notes/execution/2026-09-29-local-fallback-and-coverage-strategy.md) | Strategic proposal: contain fallbacks, extend existing engines, define compatibility and performance gates. |
| [2026-09-29 · Fable review: local fallback and long-term coverage](../../notes/execution/2026-09-29-fable-local-fallback-review.md) | Read-only strategic review, lead's source corrections and full returned text. |
| [2026-12-07 · StanLIR MIR lowerer and runner (M1 phase 1)](../../notes/execution/2026-12-07-stanlir-mir-lowerer.md) | The StanLIR program/runner seam, MIR lowering model, callback and graph-run lowering, the refusal list, test evidence and open risks. |

## Loops and ctsem

| Document | Contents / use |
| --- | --- |
| [2026-08-29 · ctsem/stanc3 follow-up for stanli issue #248](archive/plans/2026-08-29-ctsem-stanc3-results.md) | Historical implementation/measurement record. |
| [2026-08-29 · Loop-bearing regions: bounded-memory scans for sequential models](archive/plans/2026-08-29-loop-bearing-regions.md) | Historical plan or digest; read final disposition first. |
| [2026-09-03 · Structured loops: static-storage research digest](archive/plans/2026-09-03-structured-loop-static-storage.md) | Historical plan or digest; read final disposition first. |
| [2026-09-19 · ctsem memory and throughput: frames and recording digest](archive/plans/2026-09-19-ctsem-memory.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Recording-site metadata experiment](archive/plans/2026-09-20-ctsem-index-recording.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · ctsem performance after PR392](archive/plans/2026-09-20-ctsem-post-392.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Fable 5.1 follow-up proof audit](archive/plans/2026-09-20-ctsem-proof-implementation-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · ctsem follow-up proof packets](archive/plans/2026-09-20-ctsem-proof-packets.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Fable 5.1 follow-up proof audit](archive/plans/2026-09-20-ctsem-proof-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · ctsem recording performance: implementation draft](archive/plans/2026-09-20-ctsem-recording-draft.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Remaining ctsem architecture work](archive/plans/2026-09-20-ctsem-remaining-architecture.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Fable 5.1 data-branch delta review](archive/plans/2026-09-20-ctsem-remaining-dispatch-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Fable 5.1 audit of remaining architecture](archive/plans/2026-09-20-ctsem-remaining-fable-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Fable 5.1 implementation review of remaining architecture](archive/plans/2026-09-20-ctsem-remaining-implementation-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Fable 5.1 review of ctsem frames and first-gradient architecture](archive/reviews/2026-09-20-ctsem-fable.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Fable 5.1 review of post-392 execution plan](archive/reviews/2026-09-20-ctsem-post-392-fable.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Fable 5.1 review of post-392 solve implementation](archive/reviews/2026-09-20-ctsem-solve-implementation-fable.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-20 · Deferred research: ordinary-model timing and RSS controls](../../notes/performance/2026-09-20-ctsem-ordinary-model-controls.md) | Dated results, proof limits and linked evidence. |
| [2026-09-20 · ctsem frame proofs and startup reuse](../../notes/performance/2026-09-20-ctsem-proof-packets.md) | Dated results, proof limits and linked evidence. |
| [2026-09-20 · ctsem recording-site results](../../notes/performance/2026-09-20-ctsem-recording-sites.md) | Dated results, proof limits and linked evidence. |
| [2026-09-20 · Remaining ctsem architecture results](../../notes/performance/2026-09-20-ctsem-remaining-architecture.md) | Dated results, proof limits and linked evidence. |
| [2026-09-20 · ctsem solve-kernel results after PR392](../../notes/performance/2026-09-20-ctsem-solve-kernels.md) | Dated results, proof limits and linked evidence. |
| [2026-10-25 · ctsem data-loop memo results](../../notes/performance/2026-10-25-ctsem-data-loop-memo.md) | Dated results, proof limits and linked evidence. |
| [2026-11-20 · Data-loop memo and frame instances: which models reach them](../../notes/performance/audit-2026-11-20-loop-memo-instances.md) | Corpus reach and instruction counts for both mechanisms; the prepared timing experiment that would decide whether they stay. |

## Compiler and preparation

| Document | Contents / use |
| --- | --- |
| [2026-10-15 · General runtime fixes](../../notes/performance/2026-10-15-general-runtime-fixes.md) | Baseline-ISA registry storage and ADD_N binding; rejected constant sharing and benchmark evidence. |
| [2026-11-20 · Audit questions that need a decision](../../notes/performance/audit-2026-11-20-open-questions.md) | Lane cost-model constant whose comment and arithmetic disagree; two readings, no decision yet. |
| [2026-11-20 · Lowering a large explicit loop](../../notes/performance/audit-2026-11-20-explicit-loop-lowering.md) | Counts and profile shares for an unrolled loop over rows; what is left for a design decision. |
| [Stanli portable MIR v3](../../compiler/portable_ir/SCHEMA.md) | Portable MIR producer/consumer format and compatibility contract. |
| [2026-08-06 · Elementwise-lp densities and batched mixture kernels](archive/plans/2026-08-06-elementwise-lp.md) | Historical plan or digest; read final disposition first. |
| [2026-08-06 · Perf Phase 2 Plan](archive/plans/2026-08-06-perf-phase2.md) | Historical plan or digest; read final disposition first. |
| [2026-08-06 · Tape islands: compile irreducible scalar residue to one op](archive/plans/2026-08-06-tape-islands.md) | Historical plan or digest; read final disposition first. |
| [2026-08-08 · Native adjoint program: differentiate the register machine without vars](archive/plans/2026-08-08-native-adjoint-program.md) | Historical plan or digest; read final disposition first. |
| [2026-08-09 · One vocabulary: the register machine calls the graph's kernels](archive/plans/2026-08-09-kernel-call-instruction.md) | Historical plan or digest; read final disposition first. |
| [2026-08-25 · Handoff: lessons from the stanc3 vectorize_loops work that apply to stanli](archive/plans/2026-08-25-stanc3-vectorize-lessons.md) | Historical plan or digest; read final disposition first. |
| [2026-08-26 · OCaml MIR backend rollout](archive/plans/2026-08-26-ocaml-mir-backend-rollout.md) | Historical plan or digest; read final disposition first. |
| [2026-08-28 · Generic destination forwarding: implementation and results](archive/plans/2026-08-28-destination-forwarding-results.md) | Historical implementation/measurement record. |
| [2026-08-28 · ODEs beyond CmdStan: compiled sensitivity design](archive/plans/2026-08-28-ode-beyond-cmdstan.md) | Historical plan or digest; read final disposition first. |
| [2026-08-28 · ODE RHS generated-adjoint experiment: Phase 0 result](archive/plans/2026-08-28-ode-rhs-generated-adjoint-results.md) | Historical implementation/measurement record. |
| [2026-08-28 · ODE sensitivity ceilings after Phase 1](archive/plans/2026-08-28-ode-sensitivity-ceiling-results.md) | Historical implementation/measurement record. |
| [2026-08-29 · Direct compiled RK sensitivities: production result](archive/plans/2026-08-29-ode-direct-rk-results.md) | Historical implementation/measurement record. |
| [2026-08-30 · Finalized integer-payload compaction](archive/plans/2026-08-30-idata-compaction-results.md) | Historical implementation/measurement record. |
| [2026-08-30 · Bind-only Op scratch layout](archive/plans/2026-08-30-op-scratch-layout-results.md) | Historical implementation/measurement record. |
| [2026-09-09 · Where the passes were too narrow for vectorized MIR](archive/plans/2026-09-09-vectorize-consumption-generality.md) | Historical plan or digest; read final disposition first. |
| [2026-09-10 · Prep-time tuning: measure where the estimate cannot decide](archive/plans/2026-09-10-prep-time-tuning.md) | Historical plan or digest; read final disposition first. |
| [2026-09-11 · Carver boundaries: one cost function for island, split, and leave](archive/plans/2026-09-11-carver-boundaries.md) | Historical plan or digest; read final disposition first. |
| [2026-09-11 · Lane layout unification for reroll and partition](archive/plans/2026-09-11-lane-layout-unification.md) | Historical plan or digest; read final disposition first. |
| [2026-09-11 · Shared executor data, native matrix pullbacks, and streaming JSON](archive/plans/2026-09-11-shared-data-native-pullbacks.md) | Historical plan or digest; read final disposition first. |
| [2026-10-03 · Compiler policy and reference corrections in main CI](../../notes/performance/2026-10-03-ci-diagnostics.md) | Vectorization probe budget, forced-O1 limitation and ARM64 gradient reference evidence. |
| [2026-10-06 · Sufficient-statistic collapse for fast mode: design](../../notes/performance/2026-10-06-sufficient-statistic-collapse.md) | Design and result of the fast-mode observation collapse: evaluation by rows, groups and a quadratic form; corpus census, numerics against a high-precision reference, measurements, what changed from the design and what was not built. |
| [2026-10-06 · Density-kernel allocation, fused densities and the release configuration](../../notes/performance/2026-10-06-density-kernel-allocation.md) | Allocation attribution, fused kernels, corpus sweeps against two bases, options tried and dropped, ranking of the next densities. |
| [2026-10-06 · Vector math for fast mode: what it could buy](../../notes/performance/2026-10-06-vector-math-sizing.md) | Measurement record: share of gradient time in elementary functions before and after the observation collapse (10% on the median model, over half on 34), a four-wide AVX2 spike at the Bernoulli-logit and Student-t sites (1.18x over 46 models), accuracy, and why libmvec and a libm swap are not the way. |
| [2026-10-07 · Fast-mode density candidates: free reduction order, FMA contraction, skipped checks](../../notes/performance/2026-10-07-fast-density-candidates.md) | Measured speed and numerics of three fused-kernel variants, accuracy against 70 digits, the exact check pass that shipped, and wiring costs for a per-model fast_math flag. |
| [2026-10-09 · Fast mode sampling check: posterior agreement with default mode and references](../../notes/performance/2026-10-09-fast-mode-sampling-check.md) | 120 corpus models sampled in both modes, flag rules, seed-to-seed control, resolution of the 17 flagged models, ESS per gradient. |
| [2026-10-08 · Lane fusion asked `beta_binomial_lpmf` for a form it did not have](../../notes/execution/2026-10-08-beta-binomial-lane-fusion.md) | Bug record: wrong gradients (and log density for weighted terms) in default mode, releases 0.9.1 through 0.19.1, for loops that use `beta_binomial_lpmf` without adding it straight to the target; affected shapes, evidence on released wheels, the regression test. |
| [2026-10-09 · Stan's other inference algorithms: fixed_param, Laplace, Pathfinder, ADVI](../../notes/execution/2026-10-09-other-inference-algorithms.md) | Design and results: which Stan service each algorithm calls, the model adapter that makes that possible, the C API and R functions, the brms backend, agreement with `rstan::vb()` under one seed, each algorithm against NUTS on seven brms models, limits, and why multi-path Pathfinder is held (out-of-bounds read in Stan 2.40's `multi.hpp`, line 348). |
| [runtime/include/stanli](../../runtime/include/stanli/README.md) | Public C++ header map. |
| [Graph optimizations and performance work (archived)](archive/graph-engine-optimizations.md) | The deleted op-graph engine: its passes, proofs, refusal boundaries and measured evidence. Historical. |
| [runtime/src](../../runtime/src/README.md) | Runtime source ownership and execution components. |

## Numerics and performance history

| Document | Contents / use |
| --- | --- |
| [2026-08-08 · Competing with CmdStan: the seven-item roadmap](archive/plans/2026-08-08-cmdstan-parity-roadmap.md) | Historical plan or digest; read final disposition first. |
| [2026-09-11 · Harness execution gates](archive/plans/2026-09-11-harness-execution-gates.md) | Historical plan or digest; read final disposition first. |
| [2026-09-14 · Educational performance investigation](archive/plans/2026-09-14-educational-performance.md) | Historical plan or digest; read final disposition first. |
| [2026-09-14 · Pareto end-to-end parity](archive/plans/2026-09-14-pareto-parity.md) | Historical plan or digest; read final disposition first. |
| [2026-09-15 · Teaching-model performance investigation: retained conclusions](archive/plans/2026-09-15-teaching-performance.md) | Historical plan or digest; read final disposition first. |
| [2026-09-20 · Sampler and generated-quantities RNG alignment](../../notes/performance/2026-09-20-sampler-rng-parity.md) | Dated results, proof limits and linked evidence. |
| [2026-09-20 · Sampler startup alignment](../../notes/performance/2026-09-20-sampler-startup-parity.md) | Dated results, proof limits and linked evidence. |
| [2026-09-21 · Issue 374: numerical agreement before further speed work](../../notes/performance/2026-09-21-issue-374-numerics.md) | Dated results, proof limits and linked evidence. |
| [2026-09-21 · Issue 374: matched 2.40 refresh and GEV profile](../../notes/performance/2026-09-21-issue-374-refresh.md) | Dated results, proof limits and linked evidence. |
| [2026-09-21 · Issue 374: scalar backward experiment](../../notes/performance/2026-09-21-issue-374-scalar-experiment.md) | Dated results, proof limits and linked evidence. |
| [2026-09-21 · Issue 374: retained evidence and next measurement](../../notes/performance/2026-09-21-issue-374-triage.md) | Dated results, proof limits and linked evidence. |
| [2026-09-22 · Full-range slice regression](../../notes/performance/2026-09-22-identity-slice.md) | Dated results, proof limits and linked evidence. |
| [2026-09-22 · Intel macOS oracle for kronecker_gp](../../notes/performance/2026-09-22-intel-oracle.md) | Dated results, proof limits and linked evidence. |
| [2026-11-20 · Why reroll and partition decline lanes](../../notes/performance/2026-11-20-lane-declines.md) | Dated results, proof limits and linked evidence. |
| [2026-11-23 · Forward-only structured-loop storage](../../notes/performance/2026-11-23-forward-loop-storage.md) | Bounded output-only loop evaluation, semantic proof and validation evidence. |
| [2026-11-25 · Performance cliffs found by perturbing corpus models](../../notes/performance/2026-11-25-perturbation-cliffs.md) | Dated results: the gates behind each cliff, ranked by reach, with linked evidence. |
| [2026-11-26 · Thresholds for the Accelerate dense kernels](../../notes/performance/2026-11-26-accelerate-thresholds.md) | Crossover sweep of the plain and Accelerate dense kernels on one thread, the size rules chosen from it, and which BLAS and LAPACK routines keep their single-threaded bits with Accelerate's threads. |
| [2026-12-11 · Windows x86_64: the Cranelift JIT on and off](../../notes/performance/2026-12-11-windows-jit-on-off.md) | Dated results: JIT against interpreter on the fixture models with inline and background compiles, the one inline regression, and the limits (no corpus run). |
| [2026-12-14 · beta_lcdf and beta_lccdf partials in alpha and beta](../../notes/performance/2026-12-14-beta-lcdf-gradient.md) | Dated results: why cm_betadiscrete tied CmdStan, the linear-space incomplete-beta gradient that replaced grad_reg_inc_beta there, its accuracy sweeps against mpmath and paired timings. |
| [2026-12-05 · Streaming Hessian, shared eigendecomposition, matrix-cell index path](../../notes/performance/2026-12-05-hessian-eigen-cells.md) | Dated results: three bit-preserving speedups, their proof obligations, and the deferred and dropped items of the audit's workstream 6. |
| [2026-12-14 · Mixture, capture-recapture and HMM models after StanLIR](../../notes/performance/2026-12-14-mixture-hmm-densities.md) | Dated results: why eight mixture and HMM models were slower than before StanLIR, what was fixed, and three causes that remain. The timings predate #835, which retired the AOT density kernels. |
| [2026-12-16 · Block loops against whole-container loops](../../notes/performance/2026-12-16-block-vs-vector-loops.md) | Dated results: why a hand-written Student-t loop lost to its carried-sum form, the rule that keeps such loops for the block engines, and corpus surveys of vectorized against plain loops and of blocks against one trip at a time. |
| [2027-01-01 · v0.49.0 sub-1.5× (and sub-2.0× tail) bottleneck analysis](../../notes/performance/v0490-sub-1_5x-tail-analysis.md) | Profiles of all four `< 1.5×` corpus models and the `1.5×–2.0×` tail at `913f7263a`, root-cause families with IR/stack evidence, and ranked architectural wins cross-checked against `failed-experiments.md`. |

## Parallel reductions

| Document | Contents / use |
| --- | --- |
| [2026-09-17 · Fable review: native reduce_sum parallelism](archive/plans/2026-09-17-native-reduce-sum-fable-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-18 · Native reduce_sum bindings integration](archive/plans/2026-09-18-native-reduce-sum-bindings.md) | Historical plan or digest; read final disposition first. |
| [2026-09-18 · Fable review: compact reduce_sum imports](archive/plans/2026-09-18-native-reduce-sum-import-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-18 · Native reduce_sum: compact imports and gradient publication](archive/plans/2026-09-18-native-reduce-sum-imports.md) | Historical plan or digest; read final disposition first. |
| [2026-09-18 · 2026-09-18-native-reduce-sum-integration-review-followup](archive/plans/2026-09-18-native-reduce-sum-integration-review-followup.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-18 · 2026-09-18-native-reduce-sum-integration-review](archive/plans/2026-09-18-native-reduce-sum-integration-review.md) | Historical review; findings and dispositions, not authorization. |
| [2026-09-18 · Native reduce_sum integration](archive/plans/2026-09-18-native-reduce-sum-integration.md) | Historical implementation/measurement record. |
| [2026-09-18 · Native reduce_sum feasibility experiment](archive/plans/2026-09-18-native-reduce-sum-prototype.md) | Historical plan or digest; read final disposition first. |
| [2026-09-17 · Native within-chain reduce_sum parallelism](archive/specs/2026-09-17-native-reduce-sum-parallelism.md) | Historical specification; verify current implementation. |

## Packaging and interfaces

| Document | Contents / use |
| --- | --- |
| [Splitting the browser runtime: what was tried and why it is not in](archive/density-pack.md) | Historical plan or digest; read final disposition first. |
| [2026-08-30 · Python Function call overhead](archive/plans/2026-08-30-python-function-overhead.md) | Historical plan or digest; read final disposition first. |
| [2026-08-04 · stanli: a portable Stan runtime](archive/specs/2026-08-04-stan-portable-runtime-design.md) | Historical specification; verify current implementation. |
| [2026-08-10 · BridgeStan ABI facade and sampler strategy](archive/specs/2026-08-10-bridgestan-facade-design.md) | Historical specification; verify current implementation. |
| [2026-08-11 · Embedding the model in the data argument](archive/specs/2026-08-11-embedded-mir-data.md) | Historical specification; verify current implementation. |

## Published artifacts

| Document | Contents / use |
| --- | --- |
| [2026-11-23 · Social feedback triage](../../notes/triage/2026-11-23-social-feedback.md) | Public bug/performance reports, source threads, historical issue dispositions and search/access limits; no fresh reproductions. |
| [2026-11-23 · Issue 656 covariance investigation](../../notes/triage/2026-11-23-issue-656-investigation.md) | Matched covariance/Cholesky diagnostics and useful rejection behavior; original reported error remains unreproduced. |
| [2026-11-23 · Issue 657 mixed-model investigation](../../notes/triage/2026-11-23-issue-657-investigation.md) | Reproducible surrogate, raw oracle results and unmatched timing limits; original slowdown remains unresolved. |
| [2026-11-23 · Issue 656 synthetic structural search](../../notes/triage/2026-11-23-issue-656-round2.md) | Broad shape/placement screening, exact-source CmdStan checks and a standalone covariance memory/preparation cost gap; no low-level failure reproduced. |
| [2026-11-23 · Issue 657 matched native and standard-fit comparison](../../notes/triage/2026-11-23-issue-657-native-comparison.md) | Eleven synthetic cells, one converged standard fit, process-memory/output-boundary caveats and retained numerical evidence. |
| [2026-11-23 · Issue 657 historical runtime comparison](../../notes/triage/2026-11-23-issue-657-historical-runtime.md) | 0.27.0/current diagnostic native measurements, provenance and noisy-control limits; no original-version assumption. |
| [2026-11-23 · Issue 658 WALNUTS Pathfinder initialization](../../notes/triage/2026-11-23-issue-658-pathfinder-walnuts.md) | R-only implementation, initialization semantics, focused test evidence and remaining integration checks. |
| [Corpus benchmark evidence](../../output/corpus-performance-vectorized/README.md) | Published run/report provenance; retains recorded revision. |
| [Corpus benchmark evidence](../../output/corpus-performance/README.md) | Published run/report provenance; retains recorded revision. |
| [Rethinking report evidence](../../output/rethinking-report/README.md) | Published 2026-09-16 against a pre-release CmdStan snapshot (`11cb052`); the sampling harness that produced it was removed, so it is not rerun. |
| [Rethinking models: speedup and numerical differences](../../output/rethinking-report/rethinking-report.md) | Published 2026-09-16 against a pre-release CmdStan snapshot (`11cb052`); the sampling harness that produced it was removed, so it is not rerun. |
| [Teaching sweep: evidence and reproduction](../../output/teaching-performance/EVIDENCE.md) | Published 2026-09-16 against a pre-release CmdStan snapshot (`11cb052`); the sampling harness that produced it was removed, so it is not rerun. |
| [Teaching model performance](../../output/teaching-performance/README.md) | Published 2026-09-16 against a pre-release CmdStan snapshot (`11cb052`); the sampling harness that produced it was removed, so it is not rerun. |
