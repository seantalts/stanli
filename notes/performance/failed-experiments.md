# Failed and Abandoned Performance Experiments

Short lookup table of rejected, excluded, or abandoned performance experiments.
Treat entries as dated evidence against the listed base revision, not permanent
bans: re-test only when the recorded trigger changes. Add new rows when an
experiment is abandoned or excluded for speed, memory, or numerical reasons.

| Date | Area / Target | Base SHA | Hypothesis | Measured Outcome | Root Cause | Re-test Trigger | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-30 | `neg_binomial_2_log_glm.stanfunctions` (`optA`–`optA5`) | `#1044` | Move `neg_binomial_2_log_glm` from C++ kernel to `.stanfunctions` for comparable speed and less code | Abandoned: `5.3–7.3 µs` vs `3.67 µs` (`c5_1exp`) / `2.92 µs` (`noasym`) | Bypassed `stdlib_density`'s auto-vectorized `kForBlock` path | Lowerer emits `kForBlock`-eligible vector loops for `.stanfunctions` GLM bodies | `#1044` |
| 2026-09-22 | Lowering identity slice alias | `f1face395` | Unconditionally alias full-range slices during lowering to remove the `SLICE` op | Rejected (copy elision used instead; `radon_pooled` `1.1007` → `0.9986` on/off) | Shared source adjoints could regroup additions and break numerical order | Only if the full-extent single-writer/single-reader proof holds (implemented as copy elision) | [2026-09-22-identity-slice.md](2026-09-22-identity-slice.md) |
| 2026-09-21 | GEV loop expansion (`#374`) | `d73a35832` | Fully unroll/expand the GEV loop to remove loop overhead | Rejected: slower than the retained loop | Expanded body hurt instruction/replay cost compared with structured replay | Re-test only if loop lowering or code layout changes substantially | [2026-09-21-issue-374-numerics.md](2026-09-21-issue-374-numerics.md) |
| 2026-09-20 | `ctsem` QR-retention prototypes | `1449c0184` | Retain QR factorizations across forward/backward solves in `ctsem` | Excluded despite larger target gains | Unresolved repeatable small slowdowns on four unrelated ordinary-model controls | Explain or eliminate the ordinary-model overhead before re-introducing retention | [2026-09-20-ctsem-solve-kernels.md](2026-09-20-ctsem-solve-kernels.md) |
| 2026-09-20 | Non-normal matrix solver replacement (`ctsem`) | `f70ba0f7` | Replace the established non-normal matrix solver path for speed | Rejected | Failed the previously recorded non-normal matrix contract; prior-frame-only layout cache also had 0 hits | Re-test only with a solver/adjoint proof that passes the non-normal matrix checks | [2026-09-20-ctsem-proof-packets.md](2026-09-20-ctsem-proof-packets.md) |
