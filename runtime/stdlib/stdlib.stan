// The Stan standard library that stanli runs in place of Stan Math, compiled
// with stanc --stdlib to one portable MIR program
// (tools/stdlib_emit/gen_stdlib_mir.py). README.md says how to write and
// regenerate it.
functions {
#include common/checks.stanfunctions
#include common/math.stanfunctions
#include matrix/inv_wishart.stanfunctions
#include matrix/inv_wishart_cholesky.stanfunctions
#include matrix/lkj_corr.stanfunctions
#include matrix/lkj_corr_cholesky.stanfunctions
#include matrix/multi_gp.stanfunctions
#include matrix/multi_gp_cholesky.stanfunctions
#include matrix/wishart.stanfunctions
#include matrix/wishart_cholesky.stanfunctions
#include special/log_inv_logit_diff.stanfunctions
#include special/std_normal_lcdf.stanfunctions
}
