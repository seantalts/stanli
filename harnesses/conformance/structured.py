"""Type-directed conformance probes for structured real/container/HOF signatures.

Covers signatures that lack a scalar analogue and contain neither complex nor
tuple types: constrained/unconstrained/Jacobian transforms, multivariate and
GLM densities, matrix/vector/array builtins, and legacy higher-order functions.
Existing scalar, vectorized, and complex/tuple specs remain completely untouched.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .domains import semantic_inapplicability
from .signatures import ArrayType, AtomicType, Signature, StanType


STRUCTURED_PERTURBATION = 0.0625
STRUCTURED_ELEMENT_OFFSETS = (-0.07, 0.05, -0.03, 0.09, -0.11, 0.04, -0.02, 0.08)
STRUCTURED_REAL_CENTERS = (0.55, 1.15, -0.35, 0.85, 1.45, -0.65, 0.25, 1.75)
POSITIVE_CENTERS = (1.35, 2.15, 0.85, 1.75, 2.45, 1.05)
WELL_COND_2X2 = (2.1, 0.35, -0.45, 1.65)
WELL_COND_2X2_B = (1.4, -0.3, 0.5, 2.25)

# Reusable Stan helper builders for constrained manifolds & HOF callbacks.
_HELPERS: Dict[str, str] = {
    "conformance_make_sym_spd2": "\n".join((
        "  matrix conformance_make_sym_spd2(real d1, real off, real d2) {",
        "    return [[d1, off], [off, d2]];",
        "  }",
    )),
    "conformance_make_spd2": "\n".join((
        "  matrix conformance_make_spd2(real a, real b, real c) {",
        "    real l11 = exp(a);",
        "    real l22 = exp(c);",
        "    return [[l11 * l11, l11 * b], [l11 * b, b * b + l22 * l22]];",
        "  }",
    )),
    "conformance_make_chol_cov2": "\n".join((
        "  matrix conformance_make_chol_cov2(real a, real b, real c) {",
        "    return [[exp(a), 0.0], [b, exp(c)]];",
        "  }",
    )),
    "conformance_make_chol_cov32": "\n".join((
        "  matrix conformance_make_chol_cov32(real a, real b, real c, real d, real e) {",
        "    return [[exp(a), 0.0], [b, exp(c)], [d, e]];",
        "  }",
    )),
    "conformance_make_corr3": "\n".join((
        "  matrix conformance_make_corr3(real a, real b, real c) {",
        "    real r21 = tanh(a);",
        "    real r22 = sqrt(1.0 - r21 * r21);",
        "    real r31 = tanh(b);",
        "    real rem3 = sqrt(1.0 - r31 * r31);",
        "    real z32 = tanh(c);",
        "    real r32 = z32 * rem3;",
        "    real r33 = sqrt(1.0 - z32 * z32) * rem3;",
        "    matrix[3, 3] L = [[1.0, 0.0, 0.0], [r21, r22, 0.0], [r31, r32, r33]];",
        "    return multiply_lower_tri_self_transpose(L);",
        "  }",
    )),
    "conformance_make_chol_corr3": "\n".join((
        "  matrix conformance_make_chol_corr3(real a, real b, real c) {",
        "    real r21 = tanh(a);",
        "    real r22 = sqrt(1.0 - r21 * r21);",
        "    real r31 = tanh(b);",
        "    real rem3 = sqrt(1.0 - r31 * r31);",
        "    real z32 = tanh(c);",
        "    real r32 = z32 * rem3;",
        "    real r33 = sqrt(1.0 - z32 * z32) * rem3;",
        "    return [[1.0, 0.0, 0.0], [r21, r22, 0.0], [r31, r32, r33]];",
        "  }",
    )),
    "conformance_make_simplex2": "\n".join((
        "  vector conformance_make_simplex2(real a) {",
        "    real p = inv_logit(a);",
        "    return [p, 1.0 - p]';",
        "  }",
    )),
    "conformance_make_simplex3": "\n".join((
        "  vector conformance_make_simplex3(real a, real b) {",
        "    return softmax([a, b, 0.0]');",
        "  }",
    )),
    "conformance_make_ordered2": "\n".join((
        "  vector conformance_make_ordered2(real a, real b) {",
        "    return [a, a + exp(b)]';",
        "  }",
    )),
    "conformance_make_ordered3": "\n".join((
        "  vector conformance_make_ordered3(real a, real b, real c) {",
        "    real x2 = a + exp(b);",
        "    return [a, x2, x2 + exp(c)]';",
        "  }",
    )),
    "conformance_make_pos_ordered3": "\n".join((
        "  vector conformance_make_pos_ordered3(real a, real b, real c) {",
        "    real x1 = exp(a);",
        "    real x2 = x1 + exp(b);",
        "    return [x1, x2, x2 + exp(c)]';",
        "  }",
    )),
    "conformance_make_unit3": "\n".join((
        "  vector conformance_make_unit3(real a, real b) {",
        "    vector[3] v = [a, b, 1.0]';",
        "    return v / norm2(v);",
        "  }",
    )),
    "conformance_make_stz_vec3": "\n".join((
        "  vector conformance_make_stz_vec3(real a, real b) {",
        "    return [a, b, -(a + b)]';",
        "  }",
    )),
    "conformance_make_stz_mat3": "\n".join((
        "  matrix conformance_make_stz_mat3(real a, real b, real c, real d) {",
        "    return [[a, b, -(a + b)], [c, d, -(c + d)],",
        "            [-(a + c), -(b + d), a + b + c + d]];",
        "  }",
    )),
    "conformance_make_stoch_col": "\n".join((
        "  matrix conformance_make_stoch_col(real a, real b, real c, real d) {",
        "    vector[3] c1 = softmax([a, b, 0.0]');",
        "    vector[3] c2 = softmax([c, d, 0.0]');",
        "    return append_col(c1, c2);",
        "  }",
    )),
    "conformance_make_stoch_row": "\n".join((
        "  matrix conformance_make_stoch_row(real a, real b, real c, real d) {",
        "    row_vector[3] r1 = softmax([a, b, 0.0]')';",
        "    row_vector[3] r2 = softmax([c, d, 0.0]')';",
        "    return append_row(r1, r2);",
        "  }",
    )),
    "conformance_make_row_stoch2": "\n".join((
        "  matrix conformance_make_row_stoch2(real a, real b) {",
        "    real p1 = inv_logit(a);",
        "    real p2 = inv_logit(b);",
        "    return [[p1, 1.0 - p1], [p2, 1.0 - p2]];",
        "  }",
    )),
    "conformance_alg_sys": "\n".join((
        "  vector conformance_alg_sys(vector y, vector theta,",
        "                             data array[] real x_r,",
        "                             data array[] int x_i) {",
        "    return [y[1] + 0.25 * y[1] * y[1] - 0.2 * y[2] - theta[1],",
        "            y[2] + 0.15 * y[1] * y[2] + 0.1 * y[2] * y[2] - theta[2]]';",
        "  }",
    )),
    "conformance_int1d_fn": "\n".join((
        "  real conformance_int1d_fn(real x, real xc, array[] real theta,",
        "                            data array[] real x_r,",
        "                            data array[] int x_i) {",
        "    return exp(-theta[1] * x) + theta[2] * x * x;",
        "  }",
    )),
    "conformance_ode_fn": "\n".join((
        "  array[] real conformance_ode_fn(real t, array[] real y,",
        "                                  array[] real theta,",
        "                                  data array[] real x_r,",
        "                                  data array[] int x_i) {",
        "    return {-theta[1] * y[1] + 0.1 * y[2] + x_r[1] * sin(t),",
        "            theta[2] * y[1] - 0.2 * y[2] + 0.15 * t};",
        "  }",
    )),
    "conformance_map_rect_fn": "\n".join((
        "  vector conformance_map_rect_fn(vector phi, vector th,",
        "                                 data array[] real x_r,",
        "                                 data array[] int x_i) {",
        "    return [phi[1] * th[1] + x_r[1] * phi[2],",
        "            th[2] * phi[2] + th[1]]';",
        "  }",
    )),
}

_TRANSFORM_FAMILIES = frozenset({
    "cholesky_factor_corr",
    "cholesky_factor_cov",
    "corr_matrix",
    "cov_matrix",
    "ordered",
    "positive_ordered",
    "simplex",
    "stochastic_column",
    "stochastic_row",
    "sum_to_zero",
    "unit_vector",
})

_HOF_NAMES = frozenset({
    "algebra_solver",
    "algebra_solver_newton",
    "integrate_1d",
    "integrate_ode",
    "integrate_ode_adams",
    "integrate_ode_bdf",
    "integrate_ode_rk45",
    "map_rect",
})

_SPD_FIRST_ARG = frozenset({
    "cholesky_decompose",
    "inverse_spd",
    "log_determinant_spd",
    "mdivide_left_spd",
    "quad_form_sym",
    "eigenvalues_sym",
    "eigenvectors_sym",
})

_SPD_SECOND_ARG = frozenset({"mdivide_right_spd"})

_CHOL_FIRST_ARG = frozenset({
    "chol2inv",
    "mdivide_left_tri_low",
    "multiply_lower_tri_self_transpose",
})

_CHOL_SECOND_ARG = frozenset({"mdivide_right_tri_low"})

_WELL_COND_MAT = frozenset({
    "determinant",
    "generalized_inverse",
    "inverse",
    "log_determinant",
    "matrix_exp",
    "matrix_exp_multiply",
    "matrix_power",
    "mdivide_left",
    "mdivide_right",
    "qr_Q",
    "qr_R",
    "qr_thin_Q",
    "qr_thin_R",
    "scale_matrix_exp_multiply",
    "singular_values",
    "svd_U",
    "svd_V",
})

_GP_COV_NAMES = frozenset({
    "gp_dot_prod_cov",
    "gp_exp_quad_cov",
    "gp_exponential_cov",
    "gp_matern32_cov",
    "gp_matern52_cov",
    "gp_periodic_cov",
})

_PROB_NAMES = frozenset({
    "bernoulli_logit_glm_lpmf",
    "binomial_logit_glm_lpmf",
    "categorical_logit_glm_lpmf",
    "categorical_logit_lpmf",
    "categorical_lpmf",
    "dirichlet_lpdf",
    "dirichlet_multinomial_lpmf",
    "gaussian_dlm_obs_lpdf",
    "inv_wishart_cholesky_lpdf",
    "inv_wishart_lpdf",
    "lkj_corr_cholesky_lpdf",
    "lkj_corr_lpdf",
    "lkj_cov_lpdf",
    "multi_gp_cholesky_lpdf",
    "multi_gp_lpdf",
    "multi_normal_cholesky_lpdf",
    "multi_normal_lpdf",
    "multi_normal_prec_lpdf",
    "multi_student_t_cholesky_lpdf",
    "multi_student_t_lpdf",
    "multinomial_logit_lpmf",
    "multinomial_lpmf",
    "neg_binomial_2_log_glm_lpmf",
    "normal_id_glm_lpdf",
    "ordered_logistic_glm_lpmf",
    "ordered_logistic_lpmf",
    "ordered_probit_lpmf",
    "poisson_binomial_cdf",
    "poisson_binomial_lccdf",
    "poisson_binomial_lcdf",
    "poisson_binomial_lpmf",
    "poisson_log_glm_lpmf",
    "wishart_cholesky_lpdf",
    "wishart_lpdf",
})

_CONTAINER_BUILTIN_NAMES = frozenset({
    "add_diag",
    "append_array",
    "append_col",
    "append_row",
    "block",
    "chol2inv",
    "cholesky_decompose",
    "col",
    "columns_dot_product",
    "columns_dot_self",
    "crossprod",
    "csr_extract_w",
    "csr_matrix_times_vector",
    "csr_to_dense_matrix",
    "cumulative_sum",
    "determinant",
    "diag_matrix",
    "diag_post_multiply",
    "diag_pre_multiply",
    "diagonal",
    "distance",
    "dot_product",
    "dot_self",
    "eigenvalues_sym",
    "eigenvectors_sym",
    "generalized_inverse",
    "head",
    "hmm_marginal",
    "hypergeometric_3F2",
    "hypergeometric_pFq",
    "inverse",
    "inverse_spd",
    "log_determinant",
    "log_determinant_spd",
    "log_mix",
    "log_softmax",
    "log_sum_exp",
    "matrix_exp",
    "matrix_exp_multiply",
    "matrix_power",
    "max",
    "mdivide_left",
    "mdivide_left_spd",
    "mdivide_left_tri_low",
    "mdivide_right",
    "mdivide_right_spd",
    "mdivide_right_tri_low",
    "mean",
    "min",
    "multiply_lower_tri_self_transpose",
    "norm1",
    "norm2",
    "prod",
    "qr_Q",
    "qr_R",
    "qr_thin_Q",
    "qr_thin_R",
    "quad_form",
    "quad_form_diag",
    "quad_form_sym",
    "rep_array",
    "rep_matrix",
    "rep_row_vector",
    "rep_vector",
    "reverse",
    "row",
    "rows_dot_product",
    "rows_dot_self",
    "scale_matrix_exp_multiply",
    "sd",
    "segment",
    "singular_values",
    "softmax",
    "sort_asc",
    "sort_desc",
    "sub_col",
    "sub_row",
    "sum",
    "svd_U",
    "svd_V",
    "symmetrize_from_lower_tri",
    "tail",
    "tcrossprod",
    "to_array_1d",
    "to_array_2d",
    "to_matrix",
    "to_row_vector",
    "to_row_vector_array",
    "to_vector",
    "to_vector_array",
    "trace",
    "trace_dot",
    "trace_gen_quad_form",
    "trace_quad_form",
    "transpose",
    "variance",
    "zip_index",
})


def _unwrap_array(t: StanType) -> Tuple[int, StanType]:
    rank = 0
    cur = t
    while isinstance(cur, ArrayType):
        rank += cur.rank
        cur = cur.element
    return rank, cur


def _transform_parts(name: str) -> Optional[Tuple[str, str]]:
    for suffix in ("_constrain", "_jacobian", "_unconstrain"):
        if name.endswith(suffix):
            fam = name[:-len(suffix)]
            if fam in _TRANSFORM_FAMILIES:
                return fam, suffix[1:]
    return None


@dataclasses.dataclass(frozen=True)
class _ArgPlan:
    """Compiled plan for one argument of a StructuredCaseSpec."""
    decl_type: Optional[str]  # None => inline expression directly in call
    # Callable(emit_real_fn) -> Stan expression string
    expr_builder: Callable[[Callable[[float], str]], str]
    lane_count: int
    helpers: Tuple[str, ...] = ()
    zero_lanes: Tuple[int, ...] = ()


def _array_shape(rank: int, outer: int = 2) -> Tuple[int, ...]:
    if rank <= 0:
        return ()
    return (outer,) + (1,) * (rank - 1)


def _wrap_array_decl(rank: int, dims: Tuple[int, ...], elem_decl: str) -> str:
    if rank <= 0:
        return elem_decl
    return f"array[{', '.join(str(d) for d in dims)}] {elem_decl}"


def _wrap_array_expr(
    dims: Tuple[int, ...],
    leaf_fn: Callable[[int], str],
) -> str:
    """Build a nested array literal with distinct index per leaf."""
    counter = [0]

    def rec(level: int) -> str:
        if level == len(dims):
            idx = counter[0]
            counter[0] += 1
            return leaf_fn(idx)
        return "{" + ", ".join(rec(level + 1) for _ in range(dims[level])) + "}"

    return rec(0)


def _leaf_count(dims: Tuple[int, ...]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


def _make_helper_leaf_plan(
    t: StanType,
    helper_name: str,
    elem_decl: str,
    centers: Tuple[float, ...],
    transpose: bool = False,
    array_outer: int = 2,
) -> _ArgPlan:
    rank, _ = _unwrap_array(t)
    dims = _array_shape(rank, outer=array_outer)
    n_leaves = _leaf_count(dims)
    k = len(centers)

    def build(next_theta: Callable[[float], str]) -> str:
        def leaf(idx: int) -> str:
            shift = 0.08 * idx
            args = ", ".join(next_theta(c + shift) for c in centers)
            call = f"{helper_name}({args})"
            return f"{call}'" if transpose else call

        return _wrap_array_expr(dims, leaf)

    return _ArgPlan(
        decl_type=_wrap_array_decl(rank, dims, elem_decl),
        expr_builder=build,
        lane_count=n_leaves * k,
        helpers=(helper_name,),
    )


def _make_plain_real_plan(
    t: StanType,
    vec_len: int = 2,
    mat_shape: Tuple[int, int] = (2, 2),
    array_dims: Optional[Tuple[int, ...]] = None,
    base_center: float = 0.55,
    centers_seq: Optional[Tuple[float, ...]] = None,
    offsets: Tuple[float, ...] = STRUCTURED_ELEMENT_OFFSETS,
    zero_lanes: Tuple[int, ...] = (),
) -> _ArgPlan:
    rank, atom = _unwrap_array(t)
    assert isinstance(atom, AtomicType)
    dims = (array_dims if (array_dims is not None and rank > 0)
            else _array_shape(rank, outer=2))
    n_leaves = _leaf_count(dims)

    if atom.name == "real":
        elem_decl = "real"
        leaf_lanes = 1
    elif atom.name == "vector":
        elem_decl = f"vector[{vec_len}]"
        leaf_lanes = vec_len
    elif atom.name == "row_vector":
        elem_decl = f"row_vector[{vec_len}]"
        leaf_lanes = vec_len
    elif atom.name == "matrix":
        elem_decl = f"matrix[{mat_shape[0]}, {mat_shape[1]}]"
        leaf_lanes = mat_shape[0] * mat_shape[1]
    else:
        raise ValueError(f"unexpected atom {atom.name}")

    total_lanes = n_leaves * leaf_lanes

    def build(next_theta: Callable[[float], str]) -> str:
        pos = [0]

        def next_elem() -> str:
            i = pos[0]
            pos[0] += 1
            if centers_seq is not None:
                c = centers_seq[i % len(centers_seq)] + 0.03 * (i // len(centers_seq))
            else:
                off = offsets[i % len(offsets)] if total_lanes > 1 else 0.0
                c = base_center + off
            return next_theta(c)

        def leaf(_idx: int) -> str:
            if atom.name == "real":
                return next_elem()
            if atom.name == "vector":
                return "[" + ", ".join(next_elem() for _ in range(vec_len)) + "]'"
            if atom.name == "row_vector":
                return "[" + ", ".join(next_elem() for _ in range(vec_len)) + "]"
            rows = (
                "[" + ", ".join(next_elem() for _ in range(mat_shape[1])) + "]"
                for _ in range(mat_shape[0])
            )
            return "[" + ", ".join(rows) + "]"

        return _wrap_array_expr(dims, leaf)

    return _ArgPlan(
        decl_type=_wrap_array_decl(rank, dims, elem_decl),
        expr_builder=build,
        lane_count=total_lanes,
        zero_lanes=zero_lanes,
    )


def _inline_literal_plan(literal: str, helpers: Tuple[str, ...] = ()) -> _ArgPlan:
    return _ArgPlan(
        decl_type=None,
        expr_builder=lambda _nt: literal,
        lane_count=0,
        helpers=helpers,
    )


def _plan_transform(sig: Signature) -> Optional[Tuple[Tuple[_ArgPlan, ...], str]]:
    parts = _transform_parts(sig.name)
    if parts is None:
        return None
    fam, mode = parts
    arg0 = sig.arguments[0]
    rank, atom = _unwrap_array(arg0)
    if not isinstance(atom, AtomicType):
        return None

    if mode in ("constrain", "jacobian"):
        if fam in ("ordered", "positive_ordered"):
            p0 = _make_plain_real_plan(arg0, vec_len=3, base_center=0.45)
            return (p0,), f"transform:{fam}:{mode}"
        if fam == "simplex":
            p0 = _make_plain_real_plan(arg0, vec_len=2, base_center=0.35)
            return (p0,), f"transform:{fam}:{mode}"
        if fam == "unit_vector":
            p0 = _make_plain_real_plan(arg0, vec_len=3, centers_seq=(1.1, -0.7, 0.9))
            return (p0,), f"transform:{fam}:{mode}"
        if fam == "sum_to_zero":
            if atom.name == "vector":
                p0 = _make_plain_real_plan(arg0, vec_len=2,
                                           centers_seq=(1.15, -0.85))
            else:
                p0 = _make_plain_real_plan(
                    arg0, mat_shape=(2, 2),
                    centers_seq=(1.25, -0.85, 0.65, -1.35))
            return (p0,), f"transform:{fam}:{mode}"
        if fam in ("stochastic_column", "stochastic_row"):
            p0 = _make_plain_real_plan(arg0, mat_shape=(2, 2), base_center=0.35)
            return (p0,), f"transform:{fam}:{mode}"
        if fam in ("cholesky_factor_corr", "corr_matrix"):
            # K = 3 => choose(3, 2) = 3 unconstrained params
            p0 = _make_plain_real_plan(arg0, vec_len=3, base_center=0.25)
            return (p0, _inline_literal_plan("3")), f"transform:{fam}:{mode}"
        if fam == "cov_matrix":
            # K = 2 => 2*(2+1)/2 = 3 unconstrained params
            p0 = _make_plain_real_plan(arg0, vec_len=3, base_center=0.25)
            return (p0, _inline_literal_plan("2")), f"transform:{fam}:{mode}"
        if fam == "cholesky_factor_cov":
            # Rectangular M = 3, N = 2 => N*(N+1)/2 + (M-N)*N = 5 unconstrained params
            p0 = _make_plain_real_plan(arg0, vec_len=5, base_center=0.25)
            return (p0, _inline_literal_plan("3"),
                    _inline_literal_plan("2")), f"transform:{fam}:{mode}"
        return None

    # mode == "unconstrain"
    if fam == "ordered":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_ordered3",
                                    "vector[3]", (-0.4, 0.2, 0.5))
    elif fam == "positive_ordered":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_pos_ordered3",
                                    "vector[3]", (-0.2, 0.3, 0.4))
    elif fam == "simplex":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_simplex3",
                                    "vector[3]", (0.3, -0.4))
    elif fam == "unit_vector":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_unit3",
                                    "vector[3]", (0.7, -0.5))
    elif fam == "sum_to_zero":
        if atom.name == "vector":
            p0 = _make_helper_leaf_plan(arg0, "conformance_make_stz_vec3",
                                        "vector[3]", (0.45, -0.35))
        else:
            p0 = _make_helper_leaf_plan(arg0, "conformance_make_stz_mat3",
                                        "matrix[3, 3]", (0.45, -0.35, 0.25, -0.55))
    elif fam == "stochastic_column":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_stoch_col",
                                    "matrix[3, 2]", (0.3, -0.4, -0.2, 0.5))
    elif fam == "stochastic_row":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_stoch_row",
                                    "matrix[2, 3]", (0.3, -0.4, -0.2, 0.5))
    elif fam == "cholesky_factor_corr":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_chol_corr3",
                                    "matrix[3, 3]", (0.35, -0.25, 0.45))
    elif fam == "cholesky_factor_cov":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_chol_cov32",
                                    "matrix[3, 2]",
                                    (0.2, 0.4, 0.55, -0.35, 0.65))
    elif fam == "corr_matrix":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_corr3",
                                    "matrix[3, 3]", (0.35, -0.25, 0.45))
    elif fam == "cov_matrix":
        p0 = _make_helper_leaf_plan(arg0, "conformance_make_spd2",
                                    "matrix[2, 2]", (0.2, 0.4, 0.55))
    else:
        return None
    return (p0,), f"transform:{fam}:unconstrain"


def _plan_probability(sig: Signature) -> Optional[Tuple[Tuple[_ArgPlan, ...], str]]:
    name = sig.name
    if name not in _PROB_NAMES:
        return None
    args = sig.arguments

    def int_outcome(t: StanType, scalar_v: int, arr_v: Tuple[int, ...]) -> _ArgPlan:
        if isinstance(t, ArrayType):
            return _inline_literal_plan("{" + ", ".join(str(x) for x in arr_v) + "}")
        return _inline_literal_plan(str(scalar_v))

    def simplex_plan(t: StanType, centers: Tuple[float, float] = (0.3, -0.4)) -> _ArgPlan:
        _, atom = _unwrap_array(t)
        assert isinstance(atom, AtomicType)
        is_row = atom.name == "row_vector"
        return _make_helper_leaf_plan(
            t, "conformance_make_simplex3",
            "row_vector[3]" if is_row else "vector[3]",
            centers, transpose=is_row,
        )

    if name == "normal_id_glm_lpdf":
        # (y, X, alpha, beta, sigma)
        # X: matrix[N, M] -> N=2, M=2;
        # X: vector[N] (column vector, M=1) -> N=2, M=1;
        # X: row_vector[M] (1 row) -> M=2, N=1 when y is real else N=2.
        y_t, x_t, a_t, b_t, s_t = args
        x_name = x_t.name if isinstance(x_t, AtomicType) else ""
        if x_name == "vector":
            n_dim, m_dim = 2, 1
        elif x_name == "row_vector":
            n_dim = 1 if (isinstance(y_t, AtomicType) and y_t.name == "real") else 2
            m_dim = 2
        else:
            n_dim, m_dim = 2, 2
        p_y = _make_plain_real_plan(y_t, vec_len=n_dim, base_center=0.45)
        p_x = _make_plain_real_plan(x_t, vec_len=(n_dim if x_name == "vector" else m_dim),
                                    mat_shape=(n_dim, m_dim),
                                    centers_seq=(0.6, -0.4, 0.9, 0.3))
        p_a = _make_plain_real_plan(a_t, vec_len=n_dim, base_center=0.25)
        p_b = _make_plain_real_plan(b_t, vec_len=m_dim, centers_seq=(0.7, -0.5))
        p_s = _make_plain_real_plan(s_t, vec_len=n_dim, centers_seq=(1.3, 1.7))
        return (p_y, p_x, p_a, p_b, p_s), "probability:normal_id_glm"

    if name == "bernoulli_logit_glm_lpmf":
        y_t, x_t, a_t, b_t = args
        return (
            int_outcome(y_t, 1, (0, 1)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.6, -0.4, 0.9, 0.3)),
            _make_plain_real_plan(a_t, vec_len=2, base_center=0.25),
            _make_plain_real_plan(b_t, vec_len=2, centers_seq=(0.7, -0.5)),
        ), "probability:bernoulli_logit_glm"

    if name == "binomial_logit_glm_lpmf":
        y_t, n_t, x_t, a_t, b_t = args
        return (
            int_outcome(y_t, 2, (1, 2)),
            int_outcome(n_t, 5, (4, 5)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.6, -0.4, 0.9, 0.3)),
            _make_plain_real_plan(a_t, vec_len=2, base_center=0.25),
            _make_plain_real_plan(b_t, vec_len=2, centers_seq=(0.7, -0.5)),
        ), "probability:binomial_logit_glm"

    if name == "poisson_log_glm_lpmf":
        y_t, x_t, a_t, b_t = args
        return (
            int_outcome(y_t, 2, (1, 3)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.4, -0.3, 0.6, 0.2)),
            _make_plain_real_plan(a_t, vec_len=2, base_center=0.25),
            _make_plain_real_plan(b_t, vec_len=2, centers_seq=(0.5, -0.3)),
        ), "probability:poisson_log_glm"

    if name == "neg_binomial_2_log_glm_lpmf":
        y_t, x_t, a_t, b_t, phi_t = args
        return (
            int_outcome(y_t, 2, (1, 3)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.4, -0.3, 0.6, 0.2)),
            _make_plain_real_plan(a_t, vec_len=2, base_center=0.25),
            _make_plain_real_plan(b_t, vec_len=2, centers_seq=(0.5, -0.3)),
            _make_plain_real_plan(phi_t, vec_len=2, centers_seq=(1.4, 1.8)),
        ), "probability:neg_binomial_2_log_glm"

    if name == "categorical_logit_glm_lpmf":
        y_t, x_t, a_t, b_t = args
        x_is_row = isinstance(x_t, AtomicType) and x_t.name == "row_vector"
        return (
            int_outcome(y_t, 2, (2,) if x_is_row else (1, 3)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.5, -0.4, 0.8, 0.3)),
            _make_plain_real_plan(a_t, vec_len=3, centers_seq=(0.2, -0.3, 0.5)),
            _make_plain_real_plan(b_t, mat_shape=(2, 3),
                                  centers_seq=(0.4, -0.2, 0.6, -0.5, 0.3, 0.1)),
        ), "probability:categorical_logit_glm"

    if name == "ordered_logistic_glm_lpmf":
        y_t, x_t, b_t, c_t = args
        x_is_row = isinstance(x_t, AtomicType) and x_t.name == "row_vector"
        return (
            int_outcome(y_t, 2, (2,) if x_is_row else (2, 2)),
            _make_plain_real_plan(x_t, vec_len=2, mat_shape=(2, 2),
                                  centers_seq=(0.5, -0.4, 0.8, 0.3)),
            _make_plain_real_plan(b_t, vec_len=2, centers_seq=(0.6, -0.3)),
            _make_helper_leaf_plan(c_t, "conformance_make_ordered2",
                                   "vector[2]", (-0.3, 0.4)),
        ), "probability:ordered_logistic_glm"

    if name in ("ordered_logistic_lpmf", "ordered_probit_lpmf"):
        y_t, eta_t, c_t = args
        eta_scalar = isinstance(eta_t, AtomicType) and eta_t.name == "real"
        c_arr_n = 1 if (eta_scalar and isinstance(c_t, ArrayType)) else 2
        return (
            int_outcome(y_t, 2, (2,) if c_arr_n == 1 else (2, 2)),
            _make_plain_real_plan(eta_t, vec_len=2, centers_seq=(0.25, -0.15)),
            _make_helper_leaf_plan(c_t, "conformance_make_ordered2",
                                   "vector[2]", (-0.3, 0.4),
                                   array_outer=c_arr_n),
        ), f"probability:{name[:-5]}"

    if name == "categorical_lpmf":
        y_t, th_t = args
        return (int_outcome(y_t, 2, (1, 3)), simplex_plan(th_t)), "probability:categorical"

    if name == "categorical_logit_lpmf":
        y_t, b_t = args
        return (
            int_outcome(y_t, 2, (1, 3)),
            _make_plain_real_plan(b_t, vec_len=3, centers_seq=(0.3, -0.4, 0.6)),
        ), "probability:categorical_logit"

    if name == "multinomial_lpmf":
        return (
            _inline_literal_plan("{2, 1, 3}"),
            simplex_plan(args[1]),
        ), "probability:multinomial"

    if name == "multinomial_logit_lpmf":
        return (
            _inline_literal_plan("{2, 1, 3}"),
            _make_plain_real_plan(args[1], vec_len=3, centers_seq=(0.3, -0.4, 0.6)),
        ), "probability:multinomial_logit"

    if name == "dirichlet_multinomial_lpmf":
        return (
            _inline_literal_plan("{2, 1, 3}"),
            _make_plain_real_plan(args[1], vec_len=3, centers_seq=(1.4, 2.1, 1.7)),
        ), "probability:dirichlet_multinomial"

    if name == "dirichlet_lpdf":
        return (
            simplex_plan(args[0]),
            _make_plain_real_plan(args[1], vec_len=3, centers_seq=(1.4, 2.1, 1.7)),
        ), "probability:dirichlet"

    if name in ("multi_normal_lpdf", "multi_normal_cholesky_lpdf",
                "multi_normal_prec_lpdf"):
        y_t, mu_t, mat_t = args
        helper = ("conformance_make_chol_cov2"
                  if name == "multi_normal_cholesky_lpdf"
                  else "conformance_make_spd2")
        return (
            _make_plain_real_plan(y_t, vec_len=2, centers_seq=(0.6, -0.3, 0.9, 0.2)),
            _make_plain_real_plan(mu_t, vec_len=2, centers_seq=(0.2, 0.4, -0.1, 0.7)),
            _make_helper_leaf_plan(mat_t, helper, "matrix[2, 2]", (0.2, 0.35, 0.5)),
        ), f"probability:{name[:-5]}"

    if name in ("multi_student_t_lpdf", "multi_student_t_cholesky_lpdf"):
        y_t, nu_t, mu_t, mat_t = args
        helper = ("conformance_make_chol_cov2"
                  if name == "multi_student_t_cholesky_lpdf"
                  else "conformance_make_spd2")
        return (
            _make_plain_real_plan(y_t, vec_len=2, centers_seq=(0.6, -0.3, 0.9, 0.2)),
            _make_plain_real_plan(nu_t, centers_seq=(3.5,)),
            _make_plain_real_plan(mu_t, vec_len=2, centers_seq=(0.2, 0.4, -0.1, 0.7)),
            _make_helper_leaf_plan(mat_t, helper, "matrix[2, 2]", (0.2, 0.35, 0.5)),
        ), f"probability:{name[:-5]}"

    if name in ("multi_gp_lpdf", "multi_gp_cholesky_lpdf"):
        y_t, mat_t, w_t = args
        helper = ("conformance_make_chol_cov2"
                  if name == "multi_gp_cholesky_lpdf"
                  else "conformance_make_spd2")
        return (
            _make_plain_real_plan(y_t, mat_shape=(2, 2),
                                  centers_seq=(0.5, -0.3, 0.8, 0.2)),
            _make_helper_leaf_plan(mat_t, helper, "matrix[2, 2]", (0.2, 0.35, 0.5)),
            _make_plain_real_plan(w_t, vec_len=2, centers_seq=(1.3, 1.9)),
        ), f"probability:{name[:-5]}"

    if name in ("wishart_lpdf", "wishart_cholesky_lpdf",
                "inv_wishart_lpdf", "inv_wishart_cholesky_lpdf"):
        is_chol = "cholesky" in name
        helper = "conformance_make_chol_cov2" if is_chol else "conformance_make_spd2"
        return (
            _make_helper_leaf_plan(args[0], helper, "matrix[2, 2]", (0.15, 0.3, 0.45)),
            _make_plain_real_plan(args[1], centers_seq=(4.5,)),
            _make_helper_leaf_plan(args[2], helper, "matrix[2, 2]", (0.25, -0.2, 0.55)),
        ), f"probability:{name[:-5]}"

    if name in ("lkj_corr_lpdf", "lkj_corr_cholesky_lpdf"):
        helper = ("conformance_make_chol_corr3"
                  if "cholesky" in name else "conformance_make_corr3")
        return (
            _make_helper_leaf_plan(args[0], helper, "matrix[3, 3]",
                                   (0.35, -0.25, 0.45)),
            _make_plain_real_plan(args[1], centers_seq=(2.2,)),
        ), f"probability:{name[:-5]}"

    if name == "lkj_cov_lpdf":
        return (
            _make_helper_leaf_plan(args[0], "conformance_make_spd2",
                                   "matrix[2, 2]", (0.2, 0.35, 0.5)),
            _make_plain_real_plan(args[1], vec_len=2, centers_seq=(0.3, -0.2)),
            _make_plain_real_plan(args[2], vec_len=2, centers_seq=(1.2, 1.6)),
            _make_plain_real_plan(args[3], centers_seq=(2.2,)),
        ), "probability:lkj_cov"

    if name == "gaussian_dlm_obs_lpdf":
        # (y, F, G, V, W, m0, C0) with r=2, T=2, n=2
        v_t = args[3]
        if isinstance(v_t, AtomicType) and v_t.name == "matrix":
            p_v = _make_helper_leaf_plan(v_t, "conformance_make_spd2",
                                         "matrix[2, 2]", (0.1, 0.25, 0.3))
        else:
            p_v = _make_plain_real_plan(v_t, vec_len=2, centers_seq=(0.9, 1.4))
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=(0.4, -0.3, 0.7, 0.1)),
            _make_plain_real_plan(args[1], mat_shape=(2, 2),
                                  centers_seq=(0.9, 0.2, -0.15, 0.85)),
            _make_plain_real_plan(args[2], mat_shape=(2, 2),
                                  centers_seq=(0.75, -0.1, 0.12, 0.65)),
            p_v,
            _make_helper_leaf_plan(args[4], "conformance_make_spd2",
                                   "matrix[2, 2]", (0.15, -0.2, 0.35)),
            _make_plain_real_plan(args[5], vec_len=2, centers_seq=(0.2, -0.1)),
            _make_helper_leaf_plan(args[6], "conformance_make_spd2",
                                   "matrix[2, 2]", (0.25, 0.15, 0.4)),
        ), "probability:gaussian_dlm_obs"

    if name.startswith("poisson_binomial_"):
        y_t, th_t = args
        # Length-3 probabilities in (0, 1) with interior outcomes y in {1, 2}.
        if isinstance(th_t, ArrayType):
            p_th = _make_plain_real_plan(th_t, array_dims=(3,),
                                         centers_seq=(0.35, 0.55, 0.72))
        else:
            p_th = _make_plain_real_plan(th_t, vec_len=3,
                                         centers_seq=(0.35, 0.55, 0.72))
        return (int_outcome(y_t, 1, (1, 2)), p_th), f"probability:{name}"

    return None


def _plan_hof(sig: Signature) -> Optional[Tuple[Tuple[_ArgPlan, ...], str]]:
    name = sig.name
    if name not in _HOF_NAMES:
        return None
    if name in ("algebra_solver", "algebra_solver_newton"):
        # (f, y_guess, theta, x_r, x_i[, rel_tol, f_tol, max_steps])
        # Initial guess y_guess is data; theta is active length-2 vector.
        plans: List[_ArgPlan] = [
            _inline_literal_plan("conformance_alg_sys", ("conformance_alg_sys",)),
            _inline_literal_plan("[0.5, 0.5]'"),
            _make_plain_real_plan(sig.arguments[2], vec_len=2,
                                  centers_seq=(0.6, -0.4)),
            _inline_literal_plan("{0.0}"),
            _inline_literal_plan("{1}"),
        ]
        if len(sig.arguments) == 8:
            plans.extend([
                _inline_literal_plan("1e-8"),
                _inline_literal_plan("1e-8"),
                _inline_literal_plan("1000"),
            ])
        return tuple(plans), f"hof:{name}"

    if name == "integrate_1d":
        # (f, a, b, theta, x_r, x_i[, rel_tol])
        plans = [
            _inline_literal_plan("conformance_int1d_fn", ("conformance_int1d_fn",)),
            _make_plain_real_plan(sig.arguments[1], centers_seq=(0.25,)),
            _make_plain_real_plan(sig.arguments[2], centers_seq=(1.35,)),
            _make_plain_real_plan(sig.arguments[3], array_dims=(2,),
                                  centers_seq=(0.7, 0.45)),
            _inline_literal_plan("{0.0}"),
            _inline_literal_plan("{1}"),
        ]
        if len(sig.arguments) == 7:
            plans.append(_inline_literal_plan("1e-8"))
        return tuple(plans), "hof:integrate_1d"

    if name.startswith("integrate_ode"):
        # (f, y0, t0, ts, theta, x_r, x_i[, rel_tol, abs_tol, max_steps])
        # t0 and ts are AutoDiffable with wide separation (0.0 < 0.5 < 1.1) so
        # ordering holds across all perturbations and every time lane has a
        # nonzero gradient.
        plans = [
            _inline_literal_plan("conformance_ode_fn", ("conformance_ode_fn",)),
            _make_plain_real_plan(sig.arguments[1], array_dims=(2,),
                                  centers_seq=(1.1, 0.7)),
            _make_plain_real_plan(sig.arguments[2], centers_seq=(0.0,)),
            _make_plain_real_plan(sig.arguments[3], array_dims=(2,),
                                  centers_seq=(0.5, 1.1)),
            _make_plain_real_plan(sig.arguments[4], array_dims=(2,),
                                  centers_seq=(0.4, 0.3)),
            _inline_literal_plan("{0.35}"),
            _inline_literal_plan("{1}"),
        ]
        if len(sig.arguments) == 10:
            plans.extend([
                _inline_literal_plan("1e-8"),
                _inline_literal_plan("1e-8"),
                _inline_literal_plan("10000"),
            ])
        return tuple(plans), f"hof:{name}"

    if name == "map_rect":
        # (f, phi, thetas, x_r, x_i)
        return (
            _inline_literal_plan("conformance_map_rect_fn",
                                 ("conformance_map_rect_fn",)),
            _make_plain_real_plan(sig.arguments[1], vec_len=2,
                                  centers_seq=(0.6, -0.4)),
            _make_plain_real_plan(sig.arguments[2], vec_len=2, array_dims=(2,),
                                  centers_seq=(0.5, 0.9, -0.3, 0.7)),
            _inline_literal_plan("{{0.3}, {0.7}}"),
            _inline_literal_plan("{{1}, {2}}"),
        ), "hof:map_rect"

    return None


def _plan_gp_cov(sig: Signature) -> Optional[Tuple[Tuple[_ArgPlan, ...], str]]:
    name = sig.name
    if name not in _GP_COV_NAMES:
        return None
    args = sig.arguments
    # Distinct x and x2 so pairwise distances are nonzero (avoids d=0 kink in
    # exponential / matern kernels).
    is_two_x = (len(args) >= 2 and isinstance(args[1], ArrayType)
                and args[0] == args[1])
    x0_centers = (0.45, 1.35, 0.85, 0.65)
    x1_centers = (0.75, 1.85, 0.35, 1.15)
    plans: List[_ArgPlan] = []
    for idx, arg in enumerate(args):
        if idx == 0:
            plans.append(_make_plain_real_plan(arg, vec_len=2, array_dims=(2,),
                                               centers_seq=x0_centers))
        elif idx == 1 and is_two_x:
            plans.append(_make_plain_real_plan(arg, vec_len=2, array_dims=(2,),
                                               centers_seq=x1_centers))
        elif isinstance(arg, ArrayType):
            # ARD length_scale array[] real (length matches vector dim = 2)
            plans.append(_make_plain_real_plan(arg, array_dims=(2,),
                                               centers_seq=(0.95, 1.35)))
        else:
            # Scalar positive hyperparameter (sigma, alpha, length_scale, period)
            plans.append(_make_plain_real_plan(
                arg, centers_seq=(POSITIVE_CENTERS[idx % len(POSITIVE_CENTERS)],)))
    return tuple(plans), f"gp:{name}"


def _plan_container_builtin(
    sig: Signature,
) -> Optional[Tuple[Tuple[_ArgPlan, ...], str]]:
    name = sig.name
    if name not in _CONTAINER_BUILTIN_NAMES:
        return None
    args = sig.arguments

    if name in ("min", "max"):
        # Use 2-element shape (including 1x2 matrix) with zero element offset
        # so point_patterns can cleanly flip the unique extremum across points.
        arg0 = args[0]
        if isinstance(arg0, AtomicType) and arg0.name == "matrix":
            p0 = _make_plain_real_plan(arg0, mat_shape=(1, 2), base_center=1.0,
                                       offsets=(0.0,))
        else:
            p0 = _make_plain_real_plan(arg0, vec_len=2, array_dims=(2,),
                                       base_center=1.0, offsets=(0.0,))
        return (p0,), f"container:{name}"

    if name in ("sort_asc", "sort_desc"):
        return (_make_plain_real_plan(args[0], vec_len=2, array_dims=(2,),
                                      centers_seq=(0.45, 1.35)),), f"container:{name}"

    if name in ("hypergeometric_3F2", "hypergeometric_pFq"):
        def hvec(t: StanType, length: int, centers: Tuple[float, ...]) -> _ArgPlan:
            if isinstance(t, ArrayType):
                return _make_plain_real_plan(t, array_dims=(length,),
                                             centers_seq=centers)
            return _make_plain_real_plan(t, vec_len=length, centers_seq=centers)

        return (
            hvec(args[0], 3, (1.2, 1.5, 1.8)),
            hvec(args[1], 2, (2.2, 2.6)),
            _make_plain_real_plan(args[2], centers_seq=(0.25,)),
        ), f"container:{name}"

    if name == "log_mix":
        # First arg is simplex (length 3); second arg is length-3 real-bearing
        # container (vector/row_vector/array[]real or array[3] vector[2]/row_vector[2]).
        a0, a1 = args
        if isinstance(a0, ArrayType):
            # array[3] real simplex: build via to_array_1d(conformance_make_simplex3(...))
            def build_arr_simplex(nt: Callable[[float], str]) -> str:
                return (f"to_array_1d(conformance_make_simplex3("
                        f"{nt(0.3)}, {nt(-0.4)}))")
            p0 = _ArgPlan("array[3] real", build_arr_simplex, 2,
                          ("conformance_make_simplex3",))
        else:
            is_row = isinstance(a0, AtomicType) and a0.name == "row_vector"
            p0 = _make_helper_leaf_plan(
                a0, "conformance_make_simplex3",
                "row_vector[3]" if is_row else "vector[3]",
                (0.3, -0.4), transpose=is_row,
            )
        if isinstance(a1, ArrayType) and isinstance(a1.element, AtomicType) and a1.element.name == "real":
            p1 = _make_plain_real_plan(a1, array_dims=(3,),
                                       centers_seq=(-0.4, 0.3, 0.9))
        elif isinstance(a1, ArrayType):
            # array[M] vector[K] / array[M] row_vector[K] with K == len(theta) == 3
            p1 = _make_plain_real_plan(a1, vec_len=3, array_dims=(2,),
                                       centers_seq=(-0.4, 0.3, 0.9, -0.2, 0.5, 0.1))
        else:
            p1 = _make_plain_real_plan(a1, vec_len=3,
                                       centers_seq=(-0.4, 0.3, 0.9))
        return (p0, p1), "container:log_mix"

    if name == "hmm_marginal":
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 3),
                                  centers_seq=(-0.4, -1.1, -0.7, -0.2, -0.9, -0.5)),
            _make_helper_leaf_plan(args[1], "conformance_make_row_stoch2",
                                   "matrix[2, 2]", (0.4, -0.3)),
            _make_helper_leaf_plan(args[2], "conformance_make_simplex2",
                                   "vector[2]", (0.25,)),
        ), "container:hmm_marginal"

    if name == "csr_extract_w":
        return (_make_plain_real_plan(args[0], mat_shape=(2, 2),
                                      centers_seq=WELL_COND_2X2),), "container:csr_extract_w"

    if name == "csr_to_dense_matrix":
        # (m, n, w, v, u) with 2x2 matrix having 3 nonzeros
        return (
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
            _make_plain_real_plan(args[2], vec_len=3, centers_seq=(0.8, -0.5, 1.2)),
            _inline_literal_plan("{1, 2, 2}"),
            _inline_literal_plan("{1, 3, 4}"),
        ), "container:csr_to_dense_matrix"

    if name == "csr_matrix_times_vector":
        return (
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
            _make_plain_real_plan(args[2], vec_len=3, centers_seq=(0.8, -0.5, 1.2)),
            _inline_literal_plan("{1, 2, 2}"),
            _inline_literal_plan("{1, 3, 4}"),
            _make_plain_real_plan(args[5], vec_len=2, centers_seq=(0.7, -0.4)),
        ), "container:csr_matrix_times_vector"

    if name == "zip_index":
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2),
            _inline_literal_plan("{1, 2, 1, 2}"),
            _inline_literal_plan("{1, 2, 2, 1}"),
        ), "container:zip_index"

    if name == "block":
        # Extract proper bottom-right 2x2 subblock (rows 2..3, cols 2..3) of a
        # 3x3 matrix; row 1 (0,1,2) and col 1 entries (3,6) are excluded.
        return (
            _make_plain_real_plan(
                args[0], mat_shape=(3, 3),
                centers_seq=(0.4, 1.1, -0.3, 0.8, 2.1, 0.35, -0.6, -0.45, 1.65),
                zero_lanes=(0, 1, 2, 3, 6)),
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
        ), "container:block"

    if name == "col":
        z = (1, 3)  # column 2 entries are unused when extracting col 1
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2, zero_lanes=z),
            _inline_literal_plan("1"),
        ), "container:col"

    if name == "sub_col":
        # Extract x[2:3, 3] (lanes 5, 8) from a 3x3 matrix: i > 1, j > 1, len < 3.
        return (
            _make_plain_real_plan(
                args[0], mat_shape=(3, 3),
                centers_seq=(0.4, 1.1, -0.3, 0.8, 2.1, 0.35, -0.6, -0.45, 1.65),
                zero_lanes=(0, 1, 2, 3, 4, 6, 7)),
            _inline_literal_plan("2"),
            _inline_literal_plan("3"),
            _inline_literal_plan("2"),
        ), "container:sub_col"

    if name == "row":
        z = (2, 3)  # row 2 entries are unused when extracting row 1
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2, zero_lanes=z),
            _inline_literal_plan("1"),
        ), "container:row"

    if name == "sub_row":
        # Extract x[3, 2:3] (lanes 7, 8) from a 3x3 matrix: i > 1, j > 1, len < 3.
        return (
            _make_plain_real_plan(
                args[0], mat_shape=(3, 3),
                centers_seq=(0.4, 1.1, -0.3, 0.8, 2.1, 0.35, -0.6, -0.45, 1.65),
                zero_lanes=(0, 1, 2, 3, 4, 5, 6)),
            _inline_literal_plan("3"),
            _inline_literal_plan("2"),
            _inline_literal_plan("2"),
        ), "container:sub_row"

    if name in ("diagonal", "trace"):
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2,
                                  zero_lanes=(1, 2)),
        ), f"container:{name}"

    if name == "symmetrize_from_lower_tri":
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2,
                                  zero_lanes=(1,)),
        ), "container:symmetrize_from_lower_tri"

    if name in ("head", "tail", "segment"):
        # Use proper subsets on larger outer extents so slicing cannot collapse
        # to identity: head(3 -> 2), tail(3 -> 2), segment(4 -> [2..3]).
        arg0 = args[0]
        rank, atom = _unwrap_array(arg0)
        assert isinstance(atom, AtomicType)
        outer = 4 if name == "segment" else 3
        if rank > 0:
            adims = (outer,) + (1,) * (rank - 1)
            vlen = 2
            leaf_lanes = (1 if atom.name == "real"
                          else (2 if atom.name in ("vector", "row_vector") else 4))
        else:
            adims = None
            vlen = outer
            leaf_lanes = 1
        if name == "head":
            zero_lanes = tuple(range(2 * leaf_lanes, 3 * leaf_lanes))
        elif name == "tail":
            zero_lanes = tuple(range(0, leaf_lanes))
        else:
            zero_lanes = (tuple(range(0, leaf_lanes))
                          + tuple(range(3 * leaf_lanes, 4 * leaf_lanes)))
        p0 = _make_plain_real_plan(arg0, vec_len=vlen, mat_shape=(2, 2),
                                   array_dims=adims, zero_lanes=zero_lanes)
        if name == "segment":
            return (p0, _inline_literal_plan("2"),
                    _inline_literal_plan("2")), f"container:{name}"
        return (p0, _inline_literal_plan("2")), f"container:{name}"

    if name == "rep_vector" or name == "rep_row_vector":
        return (
            _make_plain_real_plan(args[0], centers_seq=(0.65,)),
            _inline_literal_plan("2"),
        ), f"container:{name}"

    if name == "rep_matrix":
        if len(args) == 3:
            return (
                _make_plain_real_plan(args[0], centers_seq=(0.65,)),
                _inline_literal_plan("2"),
                _inline_literal_plan("2"),
            ), "container:rep_matrix"
        return (
            _make_plain_real_plan(args[0], vec_len=2, centers_seq=(0.65, -0.45)),
            _inline_literal_plan("2"),
        ), "container:rep_matrix"

    if name == "rep_array":
        n_ints = len(args) - 1
        p0 = _make_plain_real_plan(args[0], vec_len=2, mat_shape=(2, 2))
        int_plans = [_inline_literal_plan("2" if i == 0 else "1")
                     for i in range(n_ints)]
        return (p0, *int_plans), "container:rep_array"

    if name == "to_matrix":
        a0 = args[0]
        if len(args) >= 3:
            # 1D input reshaped to 2x2 needs 4 elements; 2x2 matrix already has 4.
            if isinstance(a0, ArrayType):
                p0 = _make_plain_real_plan(a0, array_dims=(4,))
            elif isinstance(a0, AtomicType) and a0.name in ("vector", "row_vector"):
                p0 = _make_plain_real_plan(a0, vec_len=4)
            else:
                p0 = _make_plain_real_plan(a0, mat_shape=(2, 2))
            extra = [_inline_literal_plan("2"), _inline_literal_plan("2")]
            if len(args) == 4:
                extra.append(_inline_literal_plan("1"))
            return (p0, *extra), "container:to_matrix"
        if isinstance(a0, ArrayType) and a0.rank == 2:
            p0 = _make_plain_real_plan(a0, array_dims=(2, 2))
        else:
            p0 = _make_plain_real_plan(a0, vec_len=2, mat_shape=(2, 2))
        return (p0,), "container:to_matrix"

    if name in ("qr_Q", "qr_thin_Q"):
        # For a 2x2 matrix, Q[:, 2] is uniquely determined up to sign by
        # Q[:, 1], so column 2 has zero gradient. A tall 3x2 matrix makes all
        # 6 entries of the input contribute nontrivially to Q.
        return (
            _make_plain_real_plan(
                args[0], mat_shape=(3, 2),
                centers_seq=(2.1, 0.35, -0.45, 1.65, 0.85, -0.6)),
        ), f"container:{name}"

    if name == "log_determinant_spd":
        # Direct symmetric SPD parameterization avoids det(L * L') being
        # independent of the off-diagonal Cholesky entry.
        return (
            _make_helper_leaf_plan(args[0], "conformance_make_sym_spd2",
                                   "matrix[2, 2]", (2.1, 0.45, 3.2)),
        ), "container:log_determinant_spd"

    if name == "matrix_power":
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2),
            _inline_literal_plan("2"),
        ), "container:matrix_power"

    if name == "scale_matrix_exp_multiply":
        return (
            _make_plain_real_plan(args[0], centers_seq=(0.45,)),
            _make_plain_real_plan(args[1], mat_shape=(2, 2),
                                  centers_seq=(0.35, -0.2, 0.15, 0.4)),
            _make_plain_real_plan(args[2], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2_B),
        ), "container:scale_matrix_exp_multiply"

    if name == "matrix_exp_multiply":
        return (
            _make_plain_real_plan(args[0], mat_shape=(2, 2),
                                  centers_seq=(0.35, -0.2, 0.15, 0.4)),
            _make_plain_real_plan(args[1], mat_shape=(2, 2),
                                  centers_seq=WELL_COND_2X2_B),
        ), "container:matrix_exp_multiply"

    # Generic container/matrix operations with SPD / Cholesky / well-conditioned
    # matrix handling where required.
    plans = []
    for idx, arg in enumerate(args):
        if idx == 0 and name in _SPD_FIRST_ARG:
            plans.append(_make_helper_leaf_plan(
                arg, "conformance_make_spd2", "matrix[2, 2]", (0.2, 0.45, 0.6)))
        elif idx == 1 and name in _SPD_SECOND_ARG:
            plans.append(_make_helper_leaf_plan(
                arg, "conformance_make_spd2", "matrix[2, 2]", (0.2, 0.45, 0.6)))
        elif idx == 0 and name in _CHOL_FIRST_ARG:
            plans.append(_make_helper_leaf_plan(
                arg, "conformance_make_chol_cov2", "matrix[2, 2]",
                (0.2, 0.45, 0.6)))
        elif idx == 1 and name in _CHOL_SECOND_ARG:
            plans.append(_make_helper_leaf_plan(
                arg, "conformance_make_chol_cov2", "matrix[2, 2]",
                (0.2, 0.45, 0.6)))
        elif (isinstance(arg, AtomicType) and arg.name == "matrix"
              and name in _WELL_COND_MAT):
            cseq = WELL_COND_2X2 if idx == 0 else WELL_COND_2X2_B
            plans.append(_make_plain_real_plan(arg, mat_shape=(2, 2),
                                               centers_seq=cseq))
        else:
            base = STRUCTURED_REAL_CENTERS[idx % len(STRUCTURED_REAL_CENTERS)]
            plans.append(_make_plain_real_plan(arg, vec_len=2, mat_shape=(2, 2),
                                               base_center=base))
    return tuple(plans), f"container:{name}"


@dataclasses.dataclass(frozen=True)
class StructuredCaseSpec:
    """Type-directed case for transforms, multivariate/GLM densities,
    container/linalg builtins, and legacy HOF signatures."""

    signature: Signature
    arg_plans: Tuple[_ArgPlan, ...]
    domain_profile: str
    perturbation: float = STRUCTURED_PERTURBATION

    @property
    def case_id(self) -> str:
        return self.signature.case_id

    @property
    def inventory_id(self) -> str:
        return self.signature.canonical_id

    @property
    def parameter_count(self) -> int:
        return sum(plan.lane_count for plan in self.arg_plans)

    @property
    def expected_zero_lanes(self) -> Tuple[int, ...]:
        result: List[int] = []
        offset = 0
        for plan in self.arg_plans:
            for lane in plan.zero_lanes:
                result.append(offset + lane)
            offset += plan.lane_count
        return tuple(result)

    def point_patterns(self) -> Optional[Tuple[Tuple[float, ...], ...]]:
        if self.signature.name in ("min", "max"):
            # Flip which of the 2 lanes is the unique extremum across points.
            return ((0.2, -0.2), (-0.2, 0.2), (0.35, -0.15))
        return None

    def _reduction_helper(self) -> Tuple[Optional[str], Tuple[Tuple[str, str], ...]]:
        from .generate import (_emit_generic_reduce_body, _helper_name_for,
                               _reduction_plan, _stan_unsized_type)

        if self.signature.name in ("sum_to_zero_constrain",
                                   "sum_to_zero_jacobian"):
            # Sum-to-zero projection can annihilate linear weight matrices that
            # align with a Helmert basis direction; a mild quadratic term keeps
            # every lane informative at all array ranks without touching legacy
            # reduction helpers.
            res = self.signature.result
            h_name = _helper_name_for(res, "stz")
            param = _stan_unsized_type(res)
            body = _emit_generic_reduce_body(res, "x", "    ", quadratic=True)
            h_src = "\n".join((
                f"  real {h_name}({param} x) {{",
                "    real acc = 0;",
                "    int idx = 0;",
                *body,
                "    return acc;",
                "  }",
            ))
            return h_name, ((h_name, h_src),)
        return _reduction_plan(self.signature)

    def helper_definitions(self) -> Tuple[Tuple[str, str], ...]:
        ordered: List[Tuple[str, str]] = []
        seen = set()
        for plan in self.arg_plans:
            for h_name in plan.helpers:
                if h_name not in seen:
                    seen.add(h_name)
                    ordered.append((h_name, _HELPERS[h_name]))
        _, red_helpers = self._reduction_helper()
        for h_name, h_src in red_helpers:
            if h_name not in seen:
                seen.add(h_name)
                ordered.append((h_name, h_src))
        return tuple(ordered)

    def render_body(self, offset: int, weight: float) -> Tuple[str, ...]:
        declarations: List[str] = []
        arguments: List[str] = []
        theta_lane = 0

        def next_theta(center: float) -> str:
            nonlocal theta_lane
            expr = (f"({center:.17g} + {self.perturbation:.17g} "
                    f"* theta[{offset + theta_lane + 1}])")
            theta_lane += 1
            return expr

        for index, plan in enumerate(self.arg_plans):
            expr = plan.expr_builder(next_theta)
            if plan.decl_type is None:
                arguments.append(expr)
            else:
                arg_name = f"conformance_arg_{index + 1}"
                declarations.append(f"{plan.decl_type} {arg_name} = {expr};")
                arguments.append(arg_name)

        if theta_lane != self.parameter_count:
            raise ValueError(f"{self.inventory_id}: structured lane mismatch "
                             f"({theta_lane} != {self.parameter_count})")

        if self.signature.is_probability and len(arguments) > 1:
            rendered = arguments[0] + " | " + ", ".join(arguments[1:])
        else:
            rendered = ", ".join(arguments)
        call = f"{self.signature.name}({rendered})"
        helper_name, _ = self._reduction_helper()
        if helper_name is None:
            declarations.append(f"contribution += {weight:.17g} * {call};")
        elif (self.signature.name in ("sum_to_zero_constrain",
                                      "sum_to_zero_jacobian")
              and isinstance(self.signature.result, AtomicType)
              and self.signature.result.name in ("vector", "matrix")):
            # Bind bare vector/matrix sum_to_zero outputs to a local variable
            # before calling the reduction helper so upstream stanc3 --O1 does
            # not inline `decltype(auto) x = to_ref(rvalue_eigen_map)` into a
            # dangling reference to a temporary Eigen::Map header.
            res_decl = ("vector[3]" if self.signature.result.name == "vector"
                        else "matrix[3, 3]")
            declarations.append(f"{res_decl} conformance_res = {call};")
            declarations.append(
                f"contribution += {weight:.17g} * {helper_name}(conformance_res);")
        elif (self.signature.name in ("rep_vector", "rep_row_vector",
                                      "rep_matrix")
              and isinstance(self.signature.result, AtomicType)
              and self.signature.result.name in ("vector", "row_vector",
                                                 "matrix")):
            # Bind rep_vector/rep_row_vector/rep_matrix outputs to a local
            # variable before calling the reduction helper so upstream
            # stanc3 --O1 does not inline a var_value<Matrix> temporary into an
            # Eigen::Matrix formal parameter.
            res_decl = {
                "vector": "vector[2]",
                "row_vector": "row_vector[2]",
                "matrix": "matrix[2, 2]",
            }[self.signature.result.name]
            declarations.append(f"{res_decl} conformance_res = {call};")
            declarations.append(
                f"contribution += {weight:.17g} * {helper_name}(conformance_res);")
        else:
            declarations.append(
                f"contribution += {weight:.17g} * {helper_name}({call});")
        return tuple(declarations)


def structured_case_for(signature: Signature) -> Optional[StructuredCaseSpec]:
    """Generate a structured probe for non-complex, non-tuple signatures."""
    if (signature.structural_inapplicability() is not None
            or semantic_inapplicability(signature) is not None
            or signature.is_rng or not signature.arguments):
        return None
    if signature.contains_complex:
        return None
    if (signature.result.contains_kind("tuple")
            or any(arg.contains_kind("tuple") for arg in signature.arguments)):
        return None

    for planner in (_plan_transform, _plan_probability, _plan_hof,
                    _plan_gp_cov, _plan_container_builtin):
        planned = planner(signature)
        if planned is not None:
            arg_plans, profile = planned
            spec = StructuredCaseSpec(signature, arg_plans, profile)
            if spec.parameter_count <= 0:
                return None
            return spec
    return None
