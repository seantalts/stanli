# Numerical fidelity and measurement evidence

[TESTING.md](../../../TESTING.md) is authoritative for actual numerical gates,
known exceptions, oracle selection and CI. The ten-ULP objective is not a
universal measured bound. [The benchmark protocol](../../benchmarks.md#how-we-measure)
defines timed phases and publication; public [benchmarks](../../benchmarks.md)
retain their recorded inputs and revisions.

| Question | Read |
| --- | --- |
| Can reported failures be investigated without the original model/data? | [Social-feedback investigation](../../../notes/triage/2026-11-23-social-feedback.md): broad covariance construction/oracle checks, a standalone preparation/memory cost gap, and matched synthetic mixed-model fits that do not reproduce the reported slowdown. Includes numerical, output-boundary and historical-runtime limits. |
| What is in the shared corpus? | [Every model](../../../TESTING.md#every-model), collection provenance in the [catalog](../catalog.md#corpus-and-test-guides). |
| Why can inference time differ despite similar gradients? | [Teaching investigation digest](../archive/plans/2026-09-15-teaching-performance.md), [sampler RNG parity](../../../notes/performance/2026-09-20-sampler-rng-parity.md), [startup parity](../../../notes/performance/2026-09-20-sampler-startup-parity.md). |
| Remaining issue-374 cases | [Triage](../../../notes/performance/2026-09-21-issue-374-triage.md), [refreshed measurements](../../../notes/performance/2026-09-21-issue-374-refresh.md), [numerics](../../../notes/performance/2026-09-21-issue-374-numerics.md), [scalar experiment](../../../notes/performance/2026-09-21-issue-374-scalar-experiment.md). These records have different revisions; do not mix their timings. |
| Why do density kernels allocate, and what did fusing them buy? | [Density-kernel allocation](../../../notes/performance/2026-10-06-density-kernel-allocation.md): attribution per Stan Math line, seven fused densities, corpus geomean 1.098x for the first four, an Eigen arena, slot alignment and the array form of ordered_logistic tried and dropped, and the bones_model effect that a syscall per gradient resets. |
| Would a free summation order, FMA contraction or skipped argument checks speed up fused densities in fast mode? | [Fast-mode density candidates](../../../notes/performance/2026-10-07-fast-density-candidates.md): none is worth a flag (1.006x, 1.000x and an unsafe 1.030x ceiling over 317 models); the exact vectorized check pass shipped by default in #444. |
| Do fast-mode posteriors agree with default mode and the reference posteriors? | [Fast mode sampling check](../../../notes/performance/2026-10-09-fast-mode-sampling-check.md): 120 models, 17 flagged, none persistent against a seed-to-seed control; ESS per gradient 1.01x. |
| What do the two tiers promise, and how is the default tier checked? | [TESTING.md](../../../TESTING.md#three-tiers) for the contract; [the default tier's gate and oracle](../../../notes/validation/2026-12-06-default-tier-oracle.md) for its calibration, the 1-ULP nudge, the dense path and the rstanarm fixtures. CI enforces the default tier; the strict tier was removed. |
| Platform-specific oracle disagreement | [Intel macOS recording](../../../notes/performance/2026-09-22-intel-oracle.md): same-platform CmdStan distinguished oracle drift from a runtime error; eigenvector outputs were not added to the gate. |
| Lightweight densities and additive constants | [lp__ and dropped constants](../../lp-constant.md): public numerical contract; the compact tail was made exact. |
| Benchmark/corpus artifact provenance | [Artifact inventory](../artifacts/README.md), [published run manifests](../../../output/corpus-performance/README.md). |

Use CmdStan independently; matching an old interpreter alone cannot establish
Stan semantics. Preserve effects, shapes, names, rejection, nonfinite classes
and seeded stream continuation where applicable. Do not widen tolerances to
make a change pass. Distinguish numerical disagreement from different sampler
trajectories, unstable conditioning, and platform math behavior.

Historical speedups are evidence about specific experiments. Re-baseline new
work, separate preparation/first/warm/inference costs, and use bounded A/A
controls for small signals. Keep failed/capped models visible. Raw artifacts
are for targeted inspection; never load the complete reference archive merely
to understand a plan.
