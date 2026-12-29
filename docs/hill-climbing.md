# Multi-objective hill climbing

A contributor guide for improving `stanli` simultaneously across **speed**,
**code simplicity**, **build/packaging cost**, and **architectural unity**
without overfitting the benchmark corpus or accumulating model-specific hacks.

Companion documents:

- [`docs/how-it-works.md`](how-it-works.md) — StanLIR and `veclift` design overview.
- [`docs/optimizations.md`](optimizations.md) — plain-English guide to current optimization passes.
- [`docs/hacking.md`](hacking.md) — build, test, and ownership map.
- [`docs/benchmarks.md`](benchmarks.md) — corpus benchmark protocol and published numbers.
- [`TESTING.md`](../TESTING.md) — verification contract, accuracy tiers, and CI gates.

## Why not optimize a single score?

A single scalar objective fails quickly on a compiler and runtime:

- Optimizing **runtime alone** invites bespoke special cases that win on a
  handful of corpus models while inflating `.text`, compile times, and
  maintenance burden.
- Optimizing **lines of code alone** deletes the small number of targeted
  specializations that actually dominate real workloads.
- Blending them into a **weighted sum** (for example `0.7 * speed - 0.3 * loc`)
  encourages gaming: golfing C++ expressions, removing tests, or trading
  generalizability for superficial line drops.

Instead, `stanli` treats improvement as **Pareto dominance** protected by
**hard ratchets**.

## 1. Pareto dominance and hard ratchets

Every candidate change is evaluated against the current baseline under two
layers of rules: **non-negotiable invariants** (floors that never regress) and
**allowed move classes**.

### Hard invariants

- **Correctness:** reference suites (`tools/verify_refs.py`,
  `tools/check_jit_bits.py`), sanitizers, ULP ledger thresholds, and structural
  mutation fuzzing pass without weakening existing checks or tolerances.
- **Full-corpus gate, family-deduplicated 10%-capped effective total time, and
  per-model regression caps:** every performance or compression PR must run the
  **entire benchmark corpus** using paired ABBA timing
  (`harnesses/ab_bench_corpus.py`) against the default-branch baseline before
  merge — `benchmarks/basis_idioms/` and `tools/bench_select.py` are fast
  development-time iteration aids, never substitutes for the full corpus.
  - **Family-deduplicated 10%-capped effective total-time gate
    (`effective_total_delta_pct <= 0.0%`):** raw corpus wall-clock sums are
    heavily distorted when a single slow model family appears multiple times —
    for example, the three `ctsem_ctsm*` variants (`ctsem_ctsm`,
    `ctsem_ctsm_400`, `ctsem_ctsm_post4_100`) account for roughly **73%** of raw
    corpus runtime, so tiny noise on that one family can drown out broad
    speedups across hundreds of other models (or mask widespread regressions).
    `scorecard.py` therefore collapses multi-variant models into deterministic
    families via `model_family(name)` (`ctsem_ctsm* -> ctsem_ctsm`,
    `covid19imperial_* -> covid19imperial`, `radon_* -> radon`,
    `mcycle_gp* -> mcycle_gp`, `eight_schools_* -> eight_schools`,
    `brms_* -> brms_<subfamily>`, plus generic suffix stripping for `_100`,
    `_400`, `_v2`, `_v3`, `_post4_100`, `_centered`, `_noncentered`, `_full`,
    `_small`), averages baseline and candidate timings per family (`base_f`,
    `cand_f`), computes baseline shares `w_f = base_f / sum(base_all)`, caps
    every family at **`MAX_FAMILY_SHARE = 0.10` (10% of total baseline budget)**
    with iterative proportional redistribution of excess weight to uncapped
    families so `sum(w_f) == 1.0`, and computes:
    `effective_total_delta_pct = (sum(w_f * (cand_f / base_f)) - 1.0) * 100.0`.
    `compare_scorecard.py` rejects any candidate with
    `effective_total_delta_pct > 0.0%`. **Family-weighted geomean**
    (`family_geomean_pct`) and **raw total delta** (`raw_total_ms`,
    `raw_total_pct`, informational) are reported alongside it for visibility.
  - **Two-tier per-model regression cap (`<= +3.0%` verified, `> +5.0%` hard
    fail):** any model shifting past **`+3.0%`** on either ARM64 or x86-64 is
    flagged for a pinned 7-round or 15-round ABBA recheck
    (`ab_bench_corpus.py --pin-cores ... --rounds 7` or `15`), and
    `compare_scorecard.py` enforces **zero verified per-model regressions
    `> +3.0%`** (`max_verified_model_delta_pct <= +3.0%`). Any per-model
    regression **`> +5.0%`** remains an immediate hard fail. When a small model
    shifts past `+3%`, confirm whether it is real extra work or `.text`/heap
    placement noise using pinned rechecks and hardware PMU counters
    (`perf stat` instruction/branch/cycle counts and symbol offsets).
- **Binary size guardrails:** stripped `.text` / `__TEXT` size is **not** a
  Pareto compression objective; instead it is protected by two hard caps —
  at most **`+10%` growth per overnight session** (relative to session start,
  or the comparison baseline when run standalone) and an **absolute hard cap of
  `2×` the anchor binary size** (measured via `tools/binary_size.py` /
  `scorecard.py`).
- **Formatting and hygiene:** `tools/format.sh --check` passes (preventing line
  golfing), and repository documentation stays general-purpose.

### Allowed move classes

1. **Compression moves (Pareto-dominant):** faster *and* simpler — for
   example, replacing a multi-tier template family with a single zero-heap
   portable routine that cuts source LOC, build cost, or conceptual surface
   area while keeping speed flat-or-faster and binary size within its hard caps.
2. **Layer-lowering moves (unification enablers):** modest new code *only* when
   it introduces a general primitive at a lower layer (`veclift` < `StanLIR` IR
   < MIR lowering < C++ kernel) that speeds up a whole computational idiom or
   unlocks deleting more code one layer up in the next cycle.

Changes that add code and branching solely to win on a specific named corpus
model are rejected, even when the aggregate corpus geomean ticks down.

## 2. The multi-objective scorecard (`metrics.json`)

Because raw line counts are noisy and easy to game, each cycle snapshots a
structured `metrics.json` scorecard across five dimensions using existing
repository utilities where available (`tools/binary_size.py`,
`harnesses/ab_bench_corpus.py`, `tools/bench_select.py`):

| Dimension | Concrete metrics | Why it resists gaming |
| --- | --- | --- |
| **Performance** | ARM64 and x86-64 corpus median, geomean, **family-weighted geomean**, **10%-capped effective total (`effective_total_delta_pct <= 0.0%`)**, informational raw total (`raw_total_ms`, `raw_total_pct`), verified per-model regression cap (`<= +3.0%`), **worst-10 vs CmdStan**, and basis-idiom geomean | Captures both broad throughput and long-tail cliffs without letting duplicated slow families (like 3 `ctsem_ctsm*` variants = 73% of raw total) hijack the aggregate gate |
| **Source simplicity** | Formatted non-comment LOC, `runtime/` + `libs/veclift/` LOC, and max function LOC (`.text` / `__TEXT` bytes from `tools/binary_size.py` are still measured for visibility and hard-cap guardrails, not as a Pareto objective) | Removing blank lines or compressing formatting cannot shrink formatted source complexity or max function length |
| **Build & packaging cost** | Peak single-TU compile RSS, serial build time, and vendored header count | Directly penalizes C++ template bloat and heavy includes |
| **Architectural unity** | Duplicate-path / mechanism count (AOT-vs-JIT mirrors, `OP_*` opcodes, `StanLIR` `OpKind`s and passes, dispatch tiers) | Measures conceptual surface area, not just file length |
| **Generalization ratio** | Idioms/models improved per net concept added, or LOC deleted next cycle per LOC added now | Rewards reusable primitives over point fixes |

A companion comparator (`compare_scorecard.py`) classifies every candidate
against the baseline as **Compress**, **Layer-Lower**, or **Reject**, and
records every outcome — including failures — in a persistent
**experiment & rejection ledger** (`ledger.jsonl`) so dead ends are never
re-run.

When a cycle combines multiple independent tracks on an integration branch,
pass `--tracks-json` to `compare_scorecard.py` for **per-track Pareto verdict
accounting**: `COMPRESS` tracks (such as unifying duplicated passes or
collapsing redundant helpers) and `LAYER_LOWER` tracks (such as bounded new
lowering logic for general idiom speedups) are scored separately so combined
branches do not blur net-LOC reductions with capability additions. Any track
marked `is_template_collapse: true` must also include a passing `targeted_abba`
pre-gate report (zero failures, zero `>+5%` regressions on its target family)
before integration.

To prevent mixed performance/debloat cycles from hiding source-LOC growth, pass
`--cycle-stroke` to `compare_scorecard.py`:

- **`--cycle-stroke stroke1` (ROI-bounded capability cycle):** permits positive
  `runtime/` + `libs/veclift/` LOC only when bounded by
  `--max-layer-lower-loc` and `--max-loc-per-geomean-pct` (default `250` LOC
  per `1%` geomean win across architectures or basis idioms). Rejects
  `COMPRESS` tracks mixed into the cycle.
- **`--cycle-stroke stroke2` (pure compression cycle):** enforces a strict
  ratchet requiring **`net_runtime_plus_veclift_loc < 0`** with zero `+LOC`
  tradeoff escape hatch (binary `.text` size is governed solely by the `+10%`
  nightly and `2×` anchor hard caps, not required to shrink on Stroke 2).
  Rejects `LAYER_LOWER` tracks mixed into the cycle.
- **`mixed_perf_debloat` / `mixed` kinds are unconditionally rejected** at both
  the cycle and track levels.

When `simplicity.loc.runtime_plus_veclift` is present in scorecards (or
`runtime_plus_veclift_loc_delta` in track records), the strict gates evaluate
that scoped production-source metric rather than total repo LOC.

## 3. Three-bucket evaluation split

A fixed benchmark corpus cannot cover every Stan model users write. Treat
compiler hill climbing like train/validation/test splits to avoid overfitting:

1. **Profile corpus (real-world suite):** used to locate real bottlenecks via
   profiling and to enforce the zero-regression floor.
2. **Basis-idiom micro-suite (`benchmarks/basis_idioms/`):** ~30–50 tiny
   synthetic Stan models representing fundamental computational patterns that
   may be underrepresented in the corpus:
   - Runtime-bound loops (elementwise ops, `Sum`/`Fma` reductions, densities,
     indexed gather/scatter, nested `if`/`while` control flow)
   - Bounded runtime containers (`vector[n]` slices and linear algebra)
   - Composed GLMs and hierarchies (weights, offsets, varying intercepts/slopes,
     custom links)
   - Scaling ladders (`N = 16, 256, 4096, 65536`; `K = 1, 4, 16, 64` to expose
     `O(N^2)` compile cliffs and register spills)
   - Dense linear algebra, MVN, GP, and Cholesky (`n = 2, 8, 32, 128`)
   - Solvers and callbacks (`ode_rk45`, `bdf`, `dae`, `algebra_solver`,
     `reduce_sum`)
   - Mixtures, HMMs, and state-space models (`log_sum_exp`, forward recursions)

   Diagnose bottlenecks on the profile corpus, but design optimizations for
   **basis idioms**, never for individual model names.
3. **Blind held-out validation set (private local overlay):** a stratified ~10%
   holdout spanning every category in `tools/model_categories.json` plus ~15–20
   real external models collected from forums, papers, and bug reports. It is
   accessed only through an aggregate evaluator (`eval_heldout.py`) that reports
   overall pass/fail, geomean, and worst delta at the end of a cycle — keeping
   individual held-out models out of diagnosis so optimizations cannot overfit
   them.

## 4. The closed Two-Stroke Engine

Greedy hill climbing gets trapped in local optima because the largest
simplifications often require a small capability addition at a lower layer
before a large redundant layer above can be deleted. Alternate two strokes,
making **Stroke 2** discover generalizations rather than only deleting code:

```text
Stroke 2 (Residual Ablation + Perturbation Probe + Clone/Tier Scan)
   ├── Gap <= +1%          ──▶ Delete immediately (Compression win)
   ├── Gap >  +1%          ──▶ Auto-diff IR / asm / perf_stat ──▶ Enqueue Stroke-1 Unification Proposal
   └── Bail-out cliff      ──▶ Capture STANLI_CPP_JIT_WHY     ──▶ Enqueue Stroke-1 Generalization Proposal
                                        │
                                        ▼
Stroke 1 (Lower & Generalize)
   └── Adds the missing lower-layer primitive / pass fix
       ──▶ Re-runs Stroke 2 to collect the unlocked deletion
```

### Stroke 1 — Lower and generalize (capability pass)

Pick a documented gap between a hand-tuned special case (or CmdStan) and the
general compiler path (`StanLIR` + `veclift`), and ask:

> *What single missing primitive at a lower layer would make the general path
> match or beat the special case across a whole family of idioms?*

Implement that primitive cleanly, verify it on the basis-idiom suite and both
architectures, and queue the upper-layer mirror or tier for Stroke 2 deletion.

### Stroke 2 — Smart ablation and unification discovery (compression pass)

Instead of stopping when a deletion regresses, Stroke 2 runs four systematic
probes that either harvest immediate deletions or generate evidence-backed
proposals for Stroke 1:

1. **Residual ablation:** disable or delete a specialization, mirror, or pass
   and run paired ABBA.
   - If runtime stays flat (within noise / `< +1%`), keep the deletion.
   - If runtime regresses `> +1%`, **before reverting**, automatically diagnose
     the smallest regressing model by diffing `execution_manifest --program`,
     disassembly (`objdump`), and hardware counters (`perf stat`: instructions,
     branches, spills, calls). Classify the gap into one of five buckets:
     1. *Missing lower-layer primitive* (for example, a vector gather op, a
        fused math sequence, or a local register reduction accumulator)
     2. *Codegen or register-allocation defect* (for example, extra register
        moves around vector FMA)
     3. *Pass-ordering blind spot* (for example, FMA contraction hiding a
        reduction loop from an earlier matcher)
     4. *Allocation or buffer overhead* (for example, per-step heap allocations
        or unnecessary temporary tile buffers)
     5. *Genuine domain specialization* (worth keeping explicitly with recorded
        measurement evidence)
     Record the diagnosis as a **Stroke-1 unification proposal** noting the
     code/text deletion it unlocks.
2. **Perturbation and bail-out probing:** take passing basis idioms that hit
   fast paths and apply small semantic-preserving perturbations (adding a prior
   before a loop, moving an expression into value position, turning `a + b * c`
   into FMA, wrapping a block in `if`, replacing a static bound with a runtime
   `lo:hi`, adding an offset/weight, or varying `K`). Compare
   `execution_manifest`, `STANLI_CPP_JIT_WHY`, and timing before vs after. Any
   small perturbation that triggers a bail-out and a `> 1.3x` slowdown becomes
   a **Stroke-1 generalization proposal** carrying the exact rejection reason.
3. **Structural clone, tier-collapse, and source-LOC bloat scanning:**
   periodically run `tools/hillclimb/probe_structure.py --base-ref <ref>` on
   `runtime/` and `libs/veclift/` to report:
   - Parallel mirrors and duplicated logic (overlapping opcode switches, math
     helpers, or matching/verifier clones)
   - High-instantiation template grids and multi-tier dispatch ladders (via
     `nm`/`objdump` symbol counts and `.text` per family)
   - Source-LOC bloat targets: top files by non-comment LOC, recent net LOC
     growth relative to `--base-ref`, likely narrow/special-case pattern
     matchers, and duplicated multi-line loop or helper blocks
   Propose tier-collapse or unification experiments replacing `N` tiers with
   one general path plus a tiny cold fallback, then feed any regression through
   residual ablation.
4. **Push-down audits:** for bespoke `OP_*` kernels or host-side compiler
   workarounds, test pushing the logic one layer down (`stanc3` -> `StanLIR` IR
   -> `veclift` / `dense_blas`). Flat timing means delete immediately; a
   regression feeds residual ablation to pinpoint what the lower layer lacks.

### Architectural reflection ("zoom-out") step

Local hill climbing drifts when narrow wins accumulate faster than shared
abstractions. Every `N` cycles (default `4`) or whenever cumulative production
source growth reaches `+1,000` net `runtime/` + `libs/veclift/` LOC, pause
local Stroke-1 cycles and generate an **Architectural Reflection Packet**:

```bash
python3 tools/hillclimb/probe_structure.py \
  --reflect-packet --base-ref <ref> --ledger <ledger.jsonl> --markdown
```

The packet bundles directory-level net LOC, top-growing files, narrow pattern
matchers, duplicated loop/helper blocks, overlapping switches, template
families, and recent ledger outcomes alongside five forcing questions:

1. **Pattern collapse:** Are 2+ recent fast paths or matchers instances of one
   general abstraction?
2. **Layer unification:** Are multiple wins coming from one tier lagging a
   canonical single-source table?
3. **Goodhart / metric drift:** Is any axis creeping while another improves
   (for example, `+LOC` hiding behind RSS, compile time, or modest speed wins)?
4. **Dead-end synthesis:** What missing lower-layer primitive do recent ledger
   rejections point to?
5. **Next Stroke-2 mandate:** Emit 2–4 concrete unification/compression tickets
   with target net-negative LOC budgets.

When triggered by net LOC growth (`>= +1,000`), the next cycle after
recording the reflection must be a pure Stroke-2 compression cycle (`-LOC`).

### Architectural synthesis targets (v3 loop)

To move beyond local peephole tweaks and keep gains compounding across the
entire corpus, prioritize four structural synthesis targets during planning and
reflection:

1. **Unified live-interval buffer scheduling & working-set optimization:**
   track peak working-set / Max RSS alongside gradient latency. Prefer unified
   arena and live-interval buffer scheduling across `StanLIR` and runtime
   execution over ad-hoc per-kernel heap allocations, scratch-buffer caches, or
   one-off alignment tweaks.
2. **Pushing hot kernels into `veclift`-compatible IR:** periodically audit the
   hottest JIT→C++ runtime callouts across the profile corpus and express
   eligible kernels in Stan stdlib / `StanLIR` / `veclift` IR instead of adding
   bespoke C++ runtime helpers. Lowering hot kernels into IR unlocks
   cross-kernel fusion, scalar replacement, and target-neutral SIMD codegen.
3. **Warmup-cancelled hardware counter forensics:** pair pinned ABBA timing
   (7-round / 15-round rechecks) with hardware PMU counters (`perf stat`
   instructions, cycles, branches, cache/TLB misses, and symbol layout) after
   steady-state warmup to separate genuine instruction and memory wins from
   `.text` alignment or heap-placement noise.
4. **Multi-metric hygiene:** keep binary `.text` growth within budget (at most
   **`+10%` per overnight cycle** and a **`2×` anchor hard cap**) and maintain
   net production source simplicity (`runtime/` + `libs/veclift/` LOC) across
   paired Stroke-1 and Stroke-2 cycles.

## 5. Layout, operational loop, and autonomous guardrails

### Planned layout (public repo + private local overlay)

- **Public repository (general-purpose, contributor-friendly):**
  - `tools/hillclimb/scorecard.py` and `tools/hillclimb/compare_scorecard.py`
  - `benchmarks/basis_idioms/` (the ~30–50 synthetic basis-idiom models and
    data generators)
- **Private local overlay (outside git, e.g. `~/.stanli-hillclimb/`):**
  - Blind held-out set manifest + aggregate-only `eval_heldout.py`
  - Persistent `ledger.jsonl` (every kept *and* rejected hypothesis with exact
    scorecard deltas and failure reason)
  - Local runner configuration for timing hosts and quiet-load thresholds

Keeping the held-out set and machine-specific runner configuration outside git
keeps the repository clean for any contributor and prevents diagnostic prompts
from inspecting held-out models directly.

### Seven-step cycle

1. **Snapshot** `metrics.json` on the current baseline.
2. **Generate 3–5 concrete, falsifiable hypotheses** from profiling (`objdump`,
   `perf stat`, worst-10 vs CmdStan, top-5 `.text`/RSS files, and Stroke-2
   residual ablation / perturbation / clone reports).
3. **Run parallel experiments** in isolated worktrees — most clever
   performance ideas fail empirically, so beam search beats serial bets.
4. **Gate strictly** on correctness, paired ABBA across ARM64 and x86-64, and
   Pareto classification (plus the blind held-out aggregate check at cycle end).
5. **Revert cleanly and log failures** into `ledger.jsonl` with measured deltas
   and root cause so rejected experiments are never repeated.
6. **Ratchet the baseline** on kept winners and regenerate `metrics.json`.
7. **Reflect ("zoom out")** whenever `N` cycles or `+1,000` net production LOC
   have elapsed: run `probe_structure.py --reflect-packet`, answer the five
   forcing questions, queue 2–4 Stroke-2 unification tickets, and start the
   next cycle.

### Guardrails for autonomous overnight runs

Automated overnight cycles can run full Stroke-1 and Stroke-2 loops safely if
they enforce four hard stops:

- **Never push or auto-merge to `main`:** leave a reviewable morning PR with
  the full scorecard diff, ablation/perturbation proposals, and `ledger.jsonl`
  entries.
- **Blind held-out veto:** any cycle that improves the profile corpus or basis
  idioms while regressing the blind held-out aggregate is reverted and logged.
- **Bounded iteration caps:** cap review rounds and retry loops per hypothesis
  so stalled experiments fail fast rather than burning compute.
- **Clean teardown:** remove temporary scratch directories and unused worktrees
  after each experiment, leaving only winning commits on the review branch.

The highest-leverage human contribution stays at two points: **choosing which
abstraction gap deserves attention** and **vetoing changes that satisfy the
numbers at the expense of architectural clarity**.
