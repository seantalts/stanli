# Basis-Idiom Micro-Suite

Tiny synthetic Stan models representing core computational patterns for
multi-objective hill climbing (see [`docs/hill-climbing.md`](../../docs/hill-climbing.md)).

## Families (`manifest.json`)

1. **`runtime_loops` (7):** runtime-bound elementwise ops, scalar/FMA reductions,
   densities, indexed gather/scatter, nested `if`/`while`, and 2D nests.
2. **`runtime_containers` (4):** runtime `segment`/`block` slices, matrix-vector
   products, and arrays of runtime-sized vectors.
3. **`glm_hierarchy` (19):** `bernoulli_logit_glm`, offset Poisson log-link,
   weighted normal, non-centered varying intercepts/slopes, `inv_cloglog`,
   `categorical_logit_glm` (`K=1, 4, 16`, `C=4, 10`), `ordered_logistic_glm`,
   `neg_binomial_2_log_glm`, `student_t`, hurdle Poisson, large-`G` crossed
   hierarchical Bernoulli/Poisson GLMs (`N=2000, G=100`), small-`N`/`K`
   `normal_lpdf(y | X * beta, sigma)`, `normal_lpdf(Y | Intercept + Xc * b, se)`,
   and `dirichlet_multinomial_lpmf` regression.
4. **`scaling_ladder` (8):** `N = 16, 256, 4096, 65536` (at `K = 4`) and
   `K = 1, 4, 16, 64` (at `N = 128`) on `models/scale_glm.stan`.
5. **`dense_linalg` (13):** Cholesky + triangular solve (`n = 2, 8, 32, 128`),
   MVN, 1D GP exp-quad, symmetric quadratic form, `multi_normal_cholesky`
   (`n=32`), hierarchical `lkj_corr_cholesky`, `A * B` / `crossprod` /
   `tcrossprod`, `csr_matrix_times_vector`, `qr_thin` tuple decomposition with
   tuple-returning UDF, and `svd` / `matrix_power`.
6. **`solvers_callbacks` (11):** `ode_rk45`, coupled 3-state `ode_rk45` (active
   `y0` and `theta`), `ode_bdf`, `ode_adams` / `ode_ckrk`, `dae`, `dae_tol`
   stiff Robertson kinetics, `ode_adjoint_tol_ctl`, `integrate_1d`,
   `algebra_solver_newton`, `solve_newton` / `solve_powell`, and `reduce_sum`.
7. **`mixtures_hmm_ssm` (4):** 2-component `log_mix` mixture, 2-state forward
   HMM recursion, 3-state `column_stochastic_matrix` + `hmm_marginal`, and
   non-centered local-level state-space model.
8. **`transforms` (5):** `simplex`, `ordered`, `cholesky_factor_corr`, doubly
   bounded `vector<lower, upper>`, and `sum_to_zero_vector`.

Plus **11 perturbation pairs** (`prior_before_loop`, `value_position`,
`fma_form`, `if_guard_wrap`, `runtime_bound`, `glm_offset_weight`,
`glm_varying_k`, `vectorized_vs_loop`, `multi_runtime_loops`,
`categorical_k_ladder`, `propto_vs_lpdf`) that compare a fast-path baseline
against a small semantic perturbation to surface bail-out cliffs via
`execution_manifest` and `STANLI_CPP_JIT_WHY=1`.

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
