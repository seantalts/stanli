# Workload Benchmark Models

Synthetic, well-identified Stan workload models covering compiler and runtime
features that are underrepresented in older fixed-shape corpora:

| Model | Category | Feature exercised |
| --- | --- | --- |
| `dyn_segmented_threshold_reg` | `linear` | Parameter-dependent dynamic vector/matrix subsetting (`keep[1:nk]`) in a continuous hinge regression |
| `dyn_ragged_mmrm_subset` | `multilevel` | Ragged runtime-offset slicing, dynamic matrix indexing (`Sigma[g][idx, idx]`), and dynamic `cholesky_decompose` |
| `rec_free_knot_bspline` | `multilevel` | Active recursive Cox-de Boor `build_b_spline` UDF in `transformed parameters` with free knots (quadratic, `N=30, K_int=2`) |
| `laplace_gp_poisson` | `dense` | Higher-order `laplace_marginal` with custom Poisson-log likelihood and GP covariance UDFs |
| `complex_circulant_gp_fft` | `dense` | Parameter-dependent complex `fft` and `inv_fft` with reverse-mode AD for a circulant GP Whittle likelihood |

All five datasets are deterministically simulated with `seed=1`.
