// The matrix-argument densities of the Stan standard library, compiled
// together to one portable MIR program
// (tools/stdlib_emit/gen_stdlib_matrix.py). <base>.stanfunctions is the
// density <base>_lpdf; stdlib_*.stanfunctions hold helpers.
// runtime/include/stanli/stdlib_matrix.hpp says what each function name
// means.
functions {
#include stdlib_checks.stanfunctions
#include stdlib_lkj.stanfunctions
#include inv_wishart_cholesky.stanfunctions
#include lkj_corr_cholesky.stanfunctions
#include multi_gp_cholesky.stanfunctions
#include wishart_cholesky.stanfunctions
}
