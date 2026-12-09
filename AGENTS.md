# Project priorities

Stanli should make real Stan models quick to install, load, and run while
remaining faithful to Stan and useful to the surrounding ecosystem. Judge
changes against all of these priorities:

- **Numerical fidelity.** The contract has three tiers
  ([TESTING.md](TESTING.md#three-tiers)). **Strict**: within **10 ULP** of
  CmdStan, computed in CmdStan's order; CI enforces it on the shipped build
  today. **Default**: within `max(20 * 2^-53 * S, |CmdStan - truth|)` of the
  80-digit value from `tools/hp`, where `S` scales the value by its
  condition (`tools/hp/contract.py`), or within 10 ULP of CmdStan, so the
  strict tier is nested in it; it allows FMA, vectorized reductions
  and reassociation. **Fast** (`--fast-math`): 1e-12 relative error plus the
  sampling checks. A change that meets the default tier but not the strict
  tier cannot merge until CI runs the default gate on every platform. Use
  CmdStan as the independent oracle for semantics in every tier: preserve
  rejection behavior, shapes, names, and non-finite classifications. Keep
  existing tighter checks where practical. Measure and explain exceptions,
  especially cancellation, ill-conditioned problems (condition number above
  2^19) and the method error of solvers and series; do not widen tolerances
  just to make a regression pass. A scaled-error gate is not proof of a
  10-ULP bound. The default tier does not promise identical bits across
  instruction sets or operating systems; one build on one machine must
  reproduce its draws from a seed.
- **Speed and memory together.** Measure source compilation, preparation,
  first gradients, warm gradients, complete inference, and peak/retained
  memory separately. Check ordinary small and medium models as well as
  stress cases. An improvement on a large model should not impose extra
  preparation, runtime, or memory costs on normal models.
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
- **Reuse upstream Stan.** Prefer Stan's algorithms, Stan Math, and stanc3
  over independent reimplementations. Keep source pins and artifact
  provenance explicit. Custom kernels or compiler/runtime machinery should
  have a measured purpose and preserve upstream semantics.

Implement optimizations from general semantic proofs, never model names,
source fingerprints, or fixture-specific special cases. Keep a correct
fallback when the proof does not apply. Record exploratory work and deferred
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
shipped, what was rejected or deferred, and what remains uncertain before
repeating an experiment. Historical plans are evidence, not current task
instructions or authorization; confirm current behavior in code and tests.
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

A model's slowdown is a major regression when its total sampling time
(setup plus the gradients of a standard run, as
[`docs/benchmarks.md`](docs/benchmarks.md#total-sampling-estimate) defines it)
grows by **2% or 5 ms, whichever is greater**. Compare each model's source
compilation, preparation and warm gradients to explain a change;
aggregate gains must not hide an individual regression. Investigate apparent
regressions with fresh, controlled measurements and fix confirmed regressions
before merge. Preserve failures, timeouts, and noisy or incomplete evidence as
unresolved; do not drop models, change the threshold, or silently rebaseline
to make the result pass. Include baseline/candidate revisions, commands,
coverage, raw-result links, and the comparison in the PR.

### Required checks and follow-up

Use focused regression tests for the behavior being changed. PR CI retains
Linux and Windows x86_64 native builds, CTest, one complete recorded CmdStan
corpus replay for the shipped configuration, installed Python/R interface
checks, native/JavaScript compiler parity, and inexpensive static checks.
A PR that changes a file that can move a value of the corpus replay (the
runtime, compiler, pins, build files, `stanli_check`, the replay script and
its modules, the ULP ledger, the references or a local corpus model; the
`changes` job in
`wheels.yml` lists them) also replays the corpus on macOS arm64, the one
platform where the ULP ledger applies. That job builds only `stanli_check`
and restores main's arm64 compiler cache.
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
need the relevant R tests with `STANLI_RUN`. Open the pull request with auto-merge on
(`gh pr merge --auto --merge`): the required `manylinux_2_28_x86_64` gate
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
