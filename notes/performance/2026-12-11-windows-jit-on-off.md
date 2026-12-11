# 2026-12-11 · Windows x86_64: the Cranelift JIT on and off

**Decision.** Ship the JIT in the Windows x64 build, with the background
compile worker. Without the worker (every compile on the sampling thread)
one fixture crossed the regression threshold; with it none does.

**Baseline and candidate.** One binary, `bench_grad` from the branch that
enables the JIT on Windows (base `92a0d85a`), MSYS2 UCRT64 GCC 16.2, Rust
1.100.1 (`x86_64-pc-windows-gnu`), Windows 11, 32 logical cores. Candidate:
default environment. Baseline: `STANLI_DISABLE_JIT=1`, which interprets
every program. `STAN_NUM_THREADS=1`.

**Protocol.** For each of the 361 models in `tests/fixtures` that have a
`.mir` and a `.json`, six models at a time:

- `bench_grad M.mir M.json --prep --gradients 1,100,1000,5000`, five rounds
  alternating the two modes, median per column. `--prep` compiles as a
  sampler does, so the times to the Nth gradient include the compile.
- `bench_grad M.mir M.json --timed --warmup-ms 300 --measure-ms 500
  --points 2` once per mode for the warm gradient time.

"Total" is preparation plus the time to the 5,000th gradient, the fallback
count of the [total sampling estimate](../../docs/benchmarks.md#total-sampling-estimate).

**Results.** 345 models were timed in both modes. The other 16 are error
fixtures (no finite point, or a program that does not compile); each fails
the same way in both modes.

| | Inline compile | Background worker |
| --- | --- | --- |
| Models over 2% or 5 ms, whichever is greater | 1 | 0 |
| Largest slowdown of the total below 2% | 453 ms of 89 s (`intbcast`, 0.5%) | 1.1 ms of 305 ms (`tcdf`) |
| Total, summed over models: JIT / interpreter | 108.3 s / 132.6 s | 107.6 s / 132.5 s |
| Models with a faster total | 162 | 188 |
| Median time to 100 gradients, JIT minus interpreter | 1.04 ms | 0.05 ms |
| Largest first-gradient difference | 32 ms | 15 ms |
| Warm gradient, median JIT / interpreter | 0.21 | 0.21 |
| Warm gradient slower by more than 2% | 0 | 1 (`mlt`, 21 ns against 20 ns) |

The inline regression was `propto_data_arguments`: 6.9 ms (2.5%) slower in
a rerun of 15 alternating rounds on an idle machine. Its compile ran inside
the first gradient (28 ms against 0.13 ms), and warm gradients 7% faster
did not pay that back in 5,000 gradients. With the worker the model is not
among the slower ones.

**Limits.** These are test fixtures, not the benchmark corpus, and every
model gets 5,000 gradients instead of its reference-run count. No CmdStan
comparison, no memory measurement (`bench_grad` reports no peak RSS on
Windows), one machine, and the sweep ran six models at a time, so small
differences are noise. The full corpus benchmark that AGENTS.md asks for
has not been run on Windows.

**Next question.** The largest first-gradient difference with the worker
(15 ms, `nested_callback_contexts_fallback`) is unexplained here. Solver
callbacks compile on the calling thread on every platform, which may be the
cause; it was not checked.

**Evidence.** [`inline-compile.tsv`](data/2026-12-11-windows-jit/inline-compile.tsv),
[`background-worker.tsv`](data/2026-12-11-windows-jit/background-worker.tsv):
seconds, except `warm_ns_*`; `on` is the JIT and `off` the interpreter.
