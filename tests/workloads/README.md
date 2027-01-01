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
| `dyn_2d_panel_matrix` | `multilevel` | Continuous two-regime dynamic panel regression with parameter-dependent 2D matrices (`matrix[nlo, T]`, `matrix[nhi, T]`), 2D `DynLoad`/`DynStore` MA(1) recursion, and `block(..., 1, t, nr, 1)` column views inside loops |
| `quad_joint_longitudinal_surv` | `other` | Repeated per-subject `integrate_1d` Weibull cumulative hazard (`k >= 1`) plus interval-censored, right-truncated `gamma_lcdf` delays |
| `ode_poppk_mm_reduce_sum` | `ode` | Population PK Michaelis-Menten one-compartment oral model using `ode_adams_tol` inside `reduce_sum` |
| `ode_seir_seasonal_bdf` | `ode` | 4-age-group (`S = 16`) stiff seasonal SEIR model via `ode_bdf_tol` with cosine forcing (opts out of direct-Jacobian callback; observes recovery increments) |
| `ode_seir_timevarying_adjoint` | `ode` | Time-varying SEIR model (`S = 5`, `P = 11`) solved via `ode_adjoint_tol_ctl` with an 8-term Fourier basis |
| `dae_kinetics_alg_ss` | `ode` | Robertson-style 3-state `dae_tol` kinetics paired with `solve_newton_tol` ligand-binding and `solve_powell_tol` PK steady-state solves |
| `laplace_ard_matern52_udf` | `dense` | Generic custom-UDF `laplace_marginal_tol` (`hessian_block_size = 2`, elementary ops + `log_sum_exp`) with 5-D ARD `gp_matern52_cov` |
| `occrs_gp_periodic_tuple` | `dense` | `gp_exponential_cov` + `gp_periodic_cov` + `multi_gp_cholesky` with tuple-returning UDF, `reduce_sum_static` (>6 active args), and `log_lik[s] = lp_s` loop |
| `complex_spatial_fft2_gp` | `dense` | Rectangular `24x36` 2D spectral GP Poisson regression via `fft2` / `inv_fft2` with reverse-mode AD |
| `spatial_car_sem_factors` | `dense` | `80×80` proper CAR precision with explicit `log_determinant_spd(Q)` + `sum_to_zero_matrix` + rectangular `cholesky_factor_cov[18, 4]` SEM factor loadings |
| `ctmc_hmm_capture_panel` | `sequential` | `scale_matrix_exp_multiply` at `n = 20 > 16` + 12-animal ragged `hmm_marginal` + `row_stochastic_matrix` + dispersal step-length tails |
| `comp_dirichlet_mult_csr` | `glm` | Sparse (~37% zero) `dirichlet_multinomial` + `sum_to_zero_matrix` + `csr_matrix_times_vector` feeding `multinomial_logit` |
| `glm_mrp_binomial_logit` | `glm` | 6,000-cell MRP `binomial_logit_glm` with 128 repeated covariate rows and crossed centered `sum_to_zero_vector` random intercepts |
| `cens_actuarial_nb2_pareto2` | `glm` | Deductible-truncated `neg_binomial_2_lccdf` counts paired with right-censored `pareto_type_2_lpdf`/`lccdf` claim severities |
| `flocker_nmixture_pois_binom` | `mixture` | `poisson_binomial_lpmf`/`lcdf` (`pb_linear_safe` flip) + ragged `max(y[i])..K` `log_sum_exp` N-mixture abundance |
| `bmm_sdt_owens_map_rect` | `multilevel` | `owens_t` bivariate-normal CDF + 20-pt Gauss-Legendre quadrature + 32-shard ragged `map_rect` panel |
| `measr_dina_dcm` | `mixture` | 2⁴-profile DINA Diagnostic Classification Model with ragged per-respondent item slices and `log_sum_exp` |
| `unwrap_circular_bessel` | `multilevel` | Hierarchical circular model exercising `log_modified_bessel_first_kind` and high-concentration `von_mises` |
| `spectral_special_linalg` | `dense` | Active `chol2inv`, `matrix_power`, `generalized_inverse`, `trace_gen_quad_form`, `qr_thin_{Q,R}`, `singular_values`, `svd_{U,V}`, `eigenvalues`, phase-invariant `eigenvectors`, `column_stochastic_matrix`, `lambert_w0`, `inc_beta`, and `student_t_qf` |
| `solver_mvchol_dists` | `ode` | `ode_ckrk_tol` (direct RK) + full `gp_dot_prod_cov` likelihood + `wishart_cholesky`, `inv_wishart_cholesky`, `multi_student_t_cholesky`, `lkj_cov`, `beta_neg_binomial`, `loglogistic`, and `scaled_inv_chi_square` |
| `map_rect_ragged_dyn_views` | `multilevel` | Variable-output `map_rect` with zero-length shards, direct `col()`/`row()` on dynamic views, tuple `.1` & `.2` consumption, and `poisson_binomial_lpmf` endpoints (`y == 0`, `y == n`) |

All twenty-six datasets are deterministically simulated with `seed=1`.
