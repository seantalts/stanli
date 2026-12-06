# Raw results for 2026-12-05-hessian-eigen-cells.md

Base `368985f1` (build at `f44e9665`, which only adds benchmark docs), candidate
`perf/audit-phase-4-ws6`. Apple M3 Ultra. Both builds are Release with
`STANLI_ACCELERATE=ON`, `STANLI_DEBUG_SWITCHES=ON` and
`STANLI_STAN_DENSITY_ORACLE=OFF`; their CMake caches differ only in paths.
Absolute paths are replaced by `<base-worktree>`, `<candidate-worktree>` and
`<out>`.

| File | What |
| --- | --- |
| `corpus_bench_base.tsv`, `corpus_bench_candidate.tsv` | `harnesses/corpus_bench.py --models` (48 models, 6 rounds), base arm then candidate arm |
| `bench_select.json`, `bench_select.log` | `tools/bench_select.py --opcodes EIGENVALUES_SYM,EIGENVECTORS_SYM,INDEX_DYNAMIC,SET_INDEX_DYNAMIC,LOOP` |
| `bench_grad_paired.txt` | `bench_grad --timed`, base and candidate alternating each round |
| `hessian.txt` | `harnesses/hessian_bench.cpp`, two runs per arm, alternating |
| `wa_row.txt` | `stanli_wa_row` through ctypes, alternating rounds: 6 for covid19imperial_v2, 10 for kronecker_gp, 4 for the others |
| `e2e_chains4.txt` | `stanli_run --seed 11 --chains 4 --sampler-stats --save-warmup --timings` under `/usr/bin/time -l`, then 6 alternating radon_pooled reruns |
| `kronecker_gp_bytes.txt` | hashes of exact lp and gradient output for base, candidate, and candidate with `STANLI_NO_EIGEN_SHARE=1` |
| `verify_refs_*.txt` | `tools/verify_refs.py` with the ULP gate on |
