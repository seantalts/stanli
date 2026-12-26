# Basis-Idiom Micro-Suite

Tiny synthetic Stan models representing core computational patterns for
multi-objective hill climbing (see [`docs/hill-climbing.md`](../../docs/hill-climbing.md)).

## Families (`manifest.json`)

1. **`runtime_loops` (7):** runtime-bound elementwise ops, scalar/FMA reductions,
   densities, indexed gather/scatter, nested `if`/`while`, and 2D nests.
2. **`runtime_containers` (4):** runtime `segment`/`block` slices, matrix-vector
   products, and arrays of runtime-sized vectors.
3. **`glm_hierarchy` (6):** `bernoulli_logit_glm`, offset Poisson log-link,
   weighted normal, non-centered varying intercepts/slopes, and `inv_cloglog`.
4. **`scaling_ladder` (8):** `N = 16, 256, 4096, 65536` (at `K = 4`) and
   `K = 1, 4, 16, 64` (at `N = 128`) on `models/scale_glm.stan`.
5. **`dense_linalg` (7):** Cholesky + triangular solve (`n = 2, 8, 32, 128`),
   MVN, 1D GP exp-quad, and symmetric quadratic form.
6. **`solvers_callbacks` (4):** `ode_rk45`, `ode_bdf`, `algebra_solver_newton`,
   and `reduce_sum`.
7. **`mixtures_hmm_ssm` (3):** 2-component `log_mix` mixture, 2-state forward
   HMM recursion, and non-centered local-level state-space model.

Plus **7 perturbation pairs** (`prior_before_loop`, `value_position`,
`fma_form`, `if_guard_wrap`, `runtime_bound`, `glm_offset_weight`,
`glm_varying_k`) that compare a fast-path baseline against a small semantic
perturbation to surface bail-out cliffs via `execution_manifest` and
`STANLI_CPP_JIT_WHY=1`.

## Usage

```bash
# Generate deterministic JSON datasets (pure Python stdlib, no numpy needed)
python3 benchmarks/basis_idioms/generate_data.py --all --out-dir /tmp/idiom-data

# Inspect planned runs without executing binaries
python3 benchmarks/basis_idioms/run_idioms.py --dry-run --perturbations

# Compile, capture execution manifests + STANLI_CPP_JIT_WHY, and time gradients
python3 benchmarks/basis_idioms/run_idioms.py \
  --build-dir build-rel \
  --stanli-compile deps/stanc3/embed/<key>/stanli-compile \
  --perturbations \
  --json /tmp/idioms.json

# Run unit tests (no C++ build required)
python3 -m unittest benchmarks/basis_idioms/test_basis_idioms.py
```
