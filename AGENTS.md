# How to work here

Aim high. Performance comes first and code size second, and both are
worth optimizing fully before a design is chosen: bring the fastest
version and the smallest version with numbers for each, then decide.
Prefer one general mechanism to several special ones. When a result
suggests a pattern, name the pattern and test it; a new pass, matcher,
threshold or fused kernel should be the exception, and replacing existing
ones with something more general is the goal. Adding a new distribution
should rarely require writing a new compiler pass. Lower elementwise
distributions to StanLIR loops, and preserve structured linear algebra and
multivariate ops (`CallKernel`)
rather than lowering away mathematical structure. Three patterns have held
so far:

- **Compute once at the earliest legal stage.** Run an op once per instance of
  the earliest semantically legal stage at which its inputs are known and its
  effects and control-dependence permit execution (build, preparation, each
  gradient, each loop trip; e.g. never hoist a throwing op out of a
  parameter-guarded branch), and no more often.
- **Storage follows lifetime.** A value lives in a register, on the tape,
  in a cell or in a table built at preparation according to which of
  those boundaries it crosses. Size thresholds should not decide this.
- **The IR fixes meaning and engines choose a schedule.** How a loop or a
  reduction is evaluated (blocks, a native loop, threads) is the
  engine's choice. What it computes, including how a sum associates, is
  stated in the IR, so the interpreter and the JIT give the same bits on
  the same prepared program.
- **One fact, one place.** State a threshold, a predicate or a function's meaning once. Passes share it, and C++ and Rust share it through `stanli_jit.h`.
- **Remove the bug class.** When a bug appears twice, make it hard to write. Example: do not hold a reference into `Module::ops` across a call that can grow it.
- **A check covers only what it runs.** Run sanitizers with the changed code switched on. Test accuracy in the tails. Report only runs that finished at the final commit.
- **Fix the cause before adding a cap.** If a cutoff or a list of opcodes stays, put the measurement that justifies it next to it.
- **No silent skips.** Do not hide a failing or missing test with `ctest -E` or a skip code. Say in the PR what does not run, and where.
- **One PR per body of work.** Name any regression that you keep in the PR body. In every non-trivial PR, include both `## Major Decisions` and `## Alternatives Considered` sections.

Earlier decisions are evidence about the code as it was. A result recorded
before the StanLIR engine (#760) or under the strict tier does not bind a
new design: measure again before treating a past rejection as current.

# Project priorities

Stanli should make real Stan models quick to install, load, and run while
remaining faithful to Stan and useful to the surrounding ecosystem. Judge
changes against all of these priorities:

- **Numerical fidelity.** The goal is to be accurate, not to match Stan
  Math. The contract has two tiers ([TESTING.md](TESTING.md#three-tiers)).
  **Default**: within `max(20 * 2^-53 * S, |CmdStan - truth|)` of the
  80-digit value from `tools/hp`, where `S` scales the value by its
  condition (`tools/hp/contract.py`), or within 10 ULP of CmdStan, wherever
  the ledger stores that value; and within 1e-9 relative error of CmdStan
  for every value. It allows FMA, vectorized reductions and reassociation,
  and CI enforces it on the shipped build. The strict and fast tiers are gone,
  and `STANLI_STRICT` is ignored. Use CmdStan as the independent oracle for
  semantics in every tier: preserve rejection behavior, shapes, names, and
  non-finite classifications. Order of operations, the form of a
  partial derivative and the association of a sum are free wherever the
  result is at least as close to the true value. Measure and explain exceptions,
  especially cancellation, ill-conditioned problems (condition number above
  2^19) and the method error of solvers and series; do not widen tolerances
  just to make a regression pass. A scaled-error gate is not proof of a
  10-ULP bound. The default tier does not promise identical bits across
  instruction sets or operating systems; one build on one machine must
  reproduce its draws from a seed.
- **Speed and memory together.** Measure source compilation, preparation,
  first gradients, warm gradients, complete inference, and peak/retained
  memory separately. Check ordinary small and medium models as well as
  stress cases. When an improvement on some models costs others, state
  the cost with numbers in the PR so that the trade is decided in the
  open.
- **Easy installation.** Favor prebuilt, self-contained packages and simple
  Python, R, and browser entry points. Users should not need a C++ or OCaml
  toolchain just to run a model. Test the installed artifacts, including
  their compiler/runtime discovery and useful error messages.
- **Reasonably small binaries.** Track compressed downloads, installed
  libraries, and browser assets. Avoid unnecessary dependencies, duplicate
  implementations, and template-instantiation growth. Explain size costs
  alongside the capability or performance they buy.
- **Stan ecosystem interoperability.** Preserve Stan language/data/output
  conventions and working C, Python, and R interfaces, including BridgeStan,
  CmdStanR/RStan-style workflows and consumers such as posterior, loo, and
  bayesplot. Compatibility means exercising real clients and artifacts.
- **Interactive model development.** Treat time to a first useful posterior
  as a primary use case, including small and medium models on modest
  machines and in the browser. Warm gradient throughput alone does not
  describe this experience. Present model collections as sources within
  the shared benchmark and numerical corpus; keep collection-specific
  coverage detail in provenance, fixture documentation, and historical reports.
- **Stan's language and semantics, our implementation.** stanc3 is the
  front end and Stan's algorithms are the reference for what a program
  means. Keep source pins and artifact provenance explicit. Stan Math is
  one implementation of the functions: call it where it is the fastest
  accurate choice, and replace it where a function written once and
  lowered through StanLIR is faster, smaller or more accurate. New
  machinery needs a measured purpose.

Implement optimizations from general semantic proofs, never model names,
source fingerprints, or fixture-specific special cases. When the proof
does not apply, leave the program as it was; do not keep a second
implementation or engine as a fallback. Record exploratory work and deferred
research under `notes/`; production code and executable test fixtures belong
outside that documentation-only directory.

## Track work in beads

Work items live in [beads](https://github.com/gastownhall/beads). Run
`bd bootstrap` once per clone, then `bd prime` for the workflow and
`bd ready` for open work. [`.beads/PRIME.md`](.beads/PRIME.md) has the rules.
The issue database is public, so write it like a GitHub comment.

## Read the research index before proposing work

Before considering research ideas, optimizations, or architectural changes,
read [`docs/internal/README.md`](docs/internal/README.md), then only the relevant
topic guide and linked decision/result record. Check what was tried, what
shipped, what was rejected or deferred, and what remains uncertain, so
that a repeated experiment is a deliberate one. Historical plans and past
rejections are evidence, not current task instructions, authorization or
prohibitions; confirm current behavior in code and tests.
Do not load entire archive directories or raw measurement logs into context.
Use the [document catalog](docs/internal/catalog.md) to locate a specific record.

Human-facing guides belong in `docs/`; internal topic guides and historical
plans belong in `docs/internal/`; new research results belong in a topical
subdirectory of `notes/`. Keep one short current summary per topic and link
to detailed evidence. When compacting, preserve decisions, proof obligations,
revision/provenance, negative results and unresolved limits; link the full Git
version for removed detail. Do not rewrite raw evidence. Update the index and
catalog when adding or moving documents. Executable prototypes do not belong
in documentation directories.

## Validation and CI

### Compiler diagnostics

Fix compiler errors and warnings caused by project-owned code or build
configuration, including pre-existing diagnostics. Before proposing or merging
a code change, rebuild the affected targets and inspect the complete compiler
output. Force those targets to recompile when cached objects would hide
diagnostics, and repeat the build after fixes to verify the result. Do not
silence warnings, lower warning levels, or ignore a failing compiler to obtain
a green result. Report unresolved project diagnostics as unfinished validation.

Warnings originating in third-party dependency source do not need to be fixed
and are not merge blockers on their own. Record their provenance separately;
do not describe a build containing them as warning-free. Avoid local patches
to dependencies. Prefer supported dependency versions, upstream fixes, or
changes to our own integration when a dependency causes a build failure or a
demonstrated correctness or compatibility problem. Do not expand a task into
dependency warning cleanup.

### Compiler-pipeline performance

Any change to the compiler pipeline requires a corpus benchmark before merge
against the current remote-default-branch baseline. This includes
source-to-MIR compilation, MIR decoding/lowering, StanLIR passes, preparation,
kernels, producer/backend selection, compiler pins, and pass flags or budgets.
Follow [`docs/benchmarks.md`](docs/benchmarks.md#how-we-measure):
run both revisions with the shipped configuration, matched hardware/toolchains,
and retained raw results. A focused benchmark or a passing numerical corpus
replay does not substitute for this run.

That run is for the pull request, once. While developing, time a handful of
models that the change targets plus two controls, for two rounds, and trust
effects of 5% or more; compare instruction or op counts for smaller ones.
Do not rerun the corpus for every commit.

A change to StanLIR passes, lowering, preparation or kernels (`runtime/`), or to
the stanc3 pin (`STANC3_SRC_SHA` in `deps/pins.env`), may time a selected set
of models instead of the full corpus.
[`tools/bench_select.py`](tools/bench_select.py) prepares every corpus model
with both builds and selects:

1. every model whose prepared program (`execution_manifest --program`
   output) differs;
2. every model that runs an opcode whose kernel the change edits. The author
   names these opcodes with `--opcodes`, because a tool cannot infer them
   reliably;
3. every model whose preparation time grows beyond the threshold below. The
   tool times preparation for every model in both builds, because a pass can
   get slower without changing its output;
4. a fixed set of control models with unchanged programs, which catch speed
   changes that come from the binary alone.

Time the selected models with `harnesses/corpus_bench.py --models`, using the
same protocol, threshold and evidence rules as a full run
([selected models](docs/benchmarks.md#selected-models)).

The tool compiles each model with the compiler that each build's pin names,
so a new stanc3 pin shows up as a changed program. For a pin change, build the
embedded compiler for both pins first, and report both pins with the selection.

The full corpus stays required for other changes to source-to-MIR compilation
(`compiler/`, `tools/stanc_embed`, the other pins in `deps/pins.env`), changes
to how the benchmark harness or timer measures, and build flag or toolchain
changes. It is also required when the selection tool fails on any model in
either build. The
tool lists such a model as selected and unresolved, and it is never dropped.
The PR reports the selection evidence: the counts, each changed model with a
one-line reason, the named opcodes, the controls, and the preparation
comparison over all models.

A model's slowdown needs an explanation when its total sampling time
(setup plus the gradients of a standard run, as
[`docs/benchmarks.md`](docs/benchmarks.md#total-sampling-estimate) defines it)
grows by **2% or 5 ms, whichever is greater**. Compare each model's source
compilation, preparation and warm gradients to explain a change, and list
every such model in the PR; aggregate gains must not hide an individual
regression. Investigate apparent regressions with fresh, controlled
measurements. A confirmed regression blocks the merge unless the PR states
it as the cost of a more general or simpler mechanism whose gain over the
changed models is larger, and no model loses more than 10%. Preserve failures, timeouts, and noisy or incomplete evidence as
unresolved; do not drop models, change the threshold, or silently rebaseline
to make the result pass. Include baseline/candidate revisions, commands,
coverage, raw-result links, and the comparison in the PR.

For major architectural or cross-cutting changes — such as retiring or replacing
kernel families, rewriting JIT or block-SIMD lowering, overhauling IR passes or
value representation, or bumping compiler/runtime backends — also run at least
one full quiet-machine **Linux x86_64** paired ABBA corpus sweep
(`harnesses/ab_bench_corpus.py --rounds 3 --load-limit 2.5` against the
pre-change baseline) in parallel with macOS work, even when macOS spot checks
look flat. Report the x86_64 median/geomean and inspect every model that
regresses by more than 10% (filing or updating follow-up issues for any
confirmed x86_64-specific regressions not fixed before merge).

### Required checks and follow-up

Use focused regression tests for the behavior being changed. PR CI retains
Linux and Windows x86_64 native builds, CTest, one complete recorded CmdStan
corpus replay for the shipped configuration, installed Python/R interface
checks, native/JavaScript compiler parity, and inexpensive static checks.
A PR that changes a file that can move a value of the corpus replay (the
runtime, compiler, pins, build files, `stanli_check`, the replay script and
its modules, the ULP ledger, the references or a local corpus model; the
`changes` job in
`wheels.yml` lists them) also replays the corpus on macOS arm64, where most
CmdStan references and true-value bounds were recorded. That job builds only
`stanli_check` and restores main's arm64 compiler cache.
Keep the required status present for documentation-only changes and fail it
if a required source-change check fails or is unexpectedly skipped. A PR that
changes only the R package (`r/`, except the bundled compiler in `r/inst/js`)
runs the R tests against the runtime and compilers from a main run with the
same files outside `r/`, and skips the native builds. Without such a run, it
gets the full build.
A PR that changes only documentation, published benchmark runs
(`output/corpus-performance*`) or the benchmark publishing tools and their
Python tests skips the native builds too; the static checks run those tests.

Except for the compiler-pipeline benchmark requirement above, broad
optimization-on/off sweeps, timing comparisons, extra platform and
R-version matrices, sanitizer builds, live upstream compatibility comparisons,
and corpus regeneration belong after merge or on demand. They provide useful
diagnosis and portability coverage without duplicating the PR numerical
oracle. Run the relevant focused or post-submit check before landing when a
change specifically needs that evidence; do not add every broad sweep to
every PR. Preserve release validation dependencies.

Pull requests do not edit `CHANGELOG.md`. The release commit writes the
release's entry from the pull requests merged since the previous tag (see
[`RELEASING.md`](RELEASING.md)), so describe user-visible changes in the
pull request body.

Before pushing, run `tools/format.sh --check` with the clang-format version
`lint.yml` pins, and the tests for what changed. R interface changes also
need the relevant R tests with `STANLI_RUN`. Turn auto-merge on
(`gh pr merge --auto --merge`) once the pull request body holds its
evidence (the benchmark comparison and the gates run), not when the pull
request is opened: the required `manylinux_2_28_x86_64` gate
waits for the required build, interface and compiler checks, and branch
protection also requires `format`.

[`TESTING.md`](TESTING.md) documents the actual numerical gates, exceptions,
and CI coverage; [`docs/benchmarks.md`](docs/benchmarks.md#how-we-measure)
defines performance measurements. Distinguish these measured contracts from
project goals, and report the limits of the evidence.

After merging a PR, arrange a follow-up **about one hour after the merge** to
check CI on main. Record the merge SHA and inspect all workflows for that
commit, plus the latest main commit if it has advanced. Use an available
scheduled follow-up rather than keeping an interactive session waiting. If
scheduling is unavailable, state that limitation and the time a manual check
is due; never imply that a check has been scheduled when it has not. If jobs
are still running, check again until they settle. Investigate failures and fix
them through the normal validated PR process, or report a concrete blocker.
Report the final result with links to the affected runs, then retire the
completed follow-up.

## Start from current upstream

Before implementation, builds, tests, or delegation, inspect the worktree and
any integration in progress, then run `git fetch origin` and
`git remote set-head origin --auto`. Synchronize the task branch with the
fetched `origin/HEAD`; never assume local `main` or a newly created worktree is
current. Start new task branches/worktrees explicitly from `origin/HEAD`.

For existing work, fast-forward if possible or merge the remote default branch
while preserving task changes. Verify
`git merge-base --is-ancestor origin/HEAD HEAD` before substantive work, and
report the base SHA or any integration problem. Never discard dirty files,
reset away commits, rewrite shared history, or alter another active worktree.
The lead agent owns synchronization in shared worktrees; delegated agents
verify the agreed base rather than racing to merge it.

An explicitly requested historical revision, PR head, or benchmark baseline
must remain at that revision; fetch and report divergence instead. If fetching
or safe integration is blocked, report it rather than silently using stale
code. Fetch again before PR creation/merge, integrate new upstream changes,
and rerun affected checks.
