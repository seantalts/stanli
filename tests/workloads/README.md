# Workload Benchmark Models

Synthetic, well-identified Stan workload models covering compiler and runtime
features that are underrepresented in older fixed-shape corpora:

| Model | Category | Feature exercised |
| --- | --- | --- |
| `dyn_segmented_threshold_reg` | `linear` | Parameter-dependent dynamic vector/matrix subsetting (`keep[1:nk]`) in a continuous hinge regression |
| `dyn_ragged_mmrm_subset` | `multilevel` | Ragged runtime-offset slicing, dynamic matrix indexing (`Sigma[g][idx, idx]`), and dynamic `cholesky_decompose` |
| `rec_free_knot_bspline` | `multilevel` | Active recursive Cox-de Boor `build_b_spline` UDF in `transformed parameters` with free knots (quadratic, `N=30, K_int=2`) |
| `laplace_gp_poisson` | `dense` | `laplace_marginal_tol_poisson_log_lpmf` with custom GP covariance UDF (CmdStan's generic custom-UDF `laplace_marginal_tol` has `~2e-8`–`6e-8` tolerance instability at small `alpha`, whereas Stanli matches this analytic overload to `3.8e-13`) |
| `complex_circulant_gp_fft` | `dense` | Parameter-dependent complex `fft` and `inv_fft` with reverse-mode AD for a circulant GP Whittle likelihood |
| `dyn_2d_panel_matrix` | `multilevel` | Continuous two-regime dynamic panel regression with parameter-dependent 2D matrices (`matrix[nlo, T]`, `matrix[nhi, T]`), 2D `DynLoad`/`DynStore` AR(1) recursion, and `block(..., 1, t, nr, 1)` column views inside loops |

All six datasets are deterministically simulated with `seed=1`.
