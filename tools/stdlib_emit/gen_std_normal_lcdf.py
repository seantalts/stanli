#!/usr/bin/env python3
"""Generate std_normal_lcdf in both C++ and Stan from one specification.

The two targets exist for performance and share identical math:
  * runtime/kernels/std_normal_lcdf.hpp — pure-double C++ header used by
    ordered_probit (runtime/kernels/matrix_ordered.cpp).
  * runtime/stdlib/special/std_normal_lcdf.stanfunctions — Stan stdlib
    definition with @vjp, inlined into StanLIR JIT code for normal_lcdf,
    normal_lccdf, std_normal_lcdf and std_normal_lccdf.

Run with --write (or no flag) to regenerate both files, or --check to
fail with exit code 1 if either file differs from the generated output.
"""
import argparse
import difflib
import os
import pathlib
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[2]
CPP_PATH = "runtime/kernels/std_normal_lcdf.hpp"
STAN_PATH = "runtime/stdlib/special/std_normal_lcdf.stanfunctions"

# Exact decimal constants matching Stan Math (verified bit-equal to IEEE 754
# doubles in tests/test_std_normal_lcdf_gen.py).
LOG_HALF = "-0.693147180559945309417232121458176568"
INV_SQRT_PI = "0.564189583547756286948079451560772586"
TWO_INV_SQRT_PI = "1.12837916709551257389615890312154517"
LOG_DBL_MAX = "709.782712893384"

# Branch thresholds shared by both targets.
FAR_TAIL_THRESHOLD = "-4.0"
COMMON_LO = "-29.0"
COMMON_HI = "0.1"
UPPER_TAIL_THRESHOLD = "2.9"
CORRECTION_GUARD = "-2.1"

# Cody (1969) degree-10 rational approximation coefficients for the far lower
# tail (scaled_y <= -4.0), ordered by denominator power (0, 2, 4, 6, 8, 10).
CODY_POWERS = (None, "x2", "x4", "x6", "x8", "x10")
CODY_P = (
    "0.000658749161529837803157",
    "0.0160837851487422766278",
    "0.125781726111229246204",
    "0.360344899949804439429",
    "0.305326634961232344035",
    "0.0163153871373020978498",
)
CODY_Q = (
    "-0.00233520497626869185443",
    "-0.0605183413124413191178",
    "-0.527905102951428412248",
    "-1.87295284992346047209",
    "-2.56852019228982242072",
    "-1.0",
)

# Abramowitz & Stegun (1964) 7.1.26 constants.
AS_P = "0.3275911"
AS_COEFFS = (
    "0.254829592",
    "-0.284496736",
    "1.421413741",
    "-1.453152027",
    "1.061405429",
)
AS_POWERS_COMMON = (" * t", " * t2", " * t2 * t", " * t4", " * t4 * t")
AS_POWERS_UPPER = ("", " * t", " * t2", " * t2 * t", " * t4")

# Cubic corrections added to the A&S derivative for scaled_y < -2.1.
# Each entry is (upper_bound_or_None, (c3, c2, c1, c0)) for x^3, x^2, x, 1.
CUBIC_CORRECTIONS = (
    (
        "-17.0",
        (
            "0.0001263257217272",
            "0.0123586859488623",
            "-0.0860505264736028",
            "-1.252783383752970",
        ),
    ),
    (
        "-7.0",
        (
            "0.000471585349920831",
            "0.0296839305424034",
            "0.207402143352332",
            "0.425316974683324",
        ),
    ),
    (
        "-3.9",
        (
            "-0.0006972280656443",
            "0.0068218494628567",
            "0.0585761964460277",
            "0.1034397670201370",
        ),
    ),
    (
        None,
        (
            "-0.0018742199480885",
            "-0.0097119598291202",
            "-0.0170137970924080",
            "-0.0100428567412041",
        ),
    ),
)

# Five piecewise degree-6 Taylor polynomials covering (0.1, 2.9].
# Each entry is (lower_bound, center, (c0, c1, c2, c3, c4, c5, c6)).
TAYLOR_POWERS = (
    "",
    " * t",
    " * t2",
    " * t2 * t",
    " * t4",
    " * t4 * t",
    " * t6",
)
TAYLOR_PIECES = (
    (
        "2.5",
        "2.7",
        (
            "0.0003849882382",
            "-0.002079084702",
            "0.005229340880",
            "-0.008029540137",
            "0.008232190507",
            "-0.005692364250",
            "0.002399496363",
        ),
    ),
    (
        "2.1",
        "2.3",
        (
            "0.002846135439",
            "-0.01310032351",
            "0.02732189391",
            "-0.03326906904",
            "0.02482478940",
            "-0.009883071924",
            "-0.0002771362254",
        ),
    ),
    (
        "1.5",
        "1.85",
        (
            "0.01849212058",
            "-0.06876280470",
            "0.1099906382",
            "-0.09274533184",
            "0.03543327418",
            "0.005644855518",
            "-0.01111434424",
        ),
    ),
    (
        "0.8",
        "1.15",
        (
            "0.1585747034",
            "-0.3898677543",
            "0.3515963775",
            "-0.09748053605",
            "-0.04347986191",
            "0.02182506378",
            "0.01074751427",
        ),
    ),
    (
        COMMON_HI,
        "0.45",
        (
            "0.6245634904",
            "-0.9521866949",
            "0.3986215682",
            "0.04700850676",
            "-0.03478651979",
            "-0.01772675404",
            "0.0006577254811",
        ),
    ),
)

# Asymptotic series coefficients for scaled_y < -29.0 (Horner in inv_x2).
ASYMPTOTIC_COEFFS = ("-0.5", "0.75", "-1.875")


def _signed_parts(coeffs, suffixes):
    """Return [(op_or_empty, magnitude_term), ...] preserving sign strings."""
    parts = []
    for idx, (coeff, suffix) in enumerate(zip(coeffs, suffixes)):
        neg = coeff.startswith("-")
        mag = coeff[1:] if neg else coeff
        if idx == 0:
            op = "-" if neg else ""
        else:
            op = "-" if neg else "+"
        parts.append((op, mag + suffix))
    return parts


def _cubic_suffixes(var):
    return (f" * x2 * {var}", " * x2", f" * {var}", "")


def _cody_suffixes():
    return tuple("" if p is None else f" / {p}" for p in CODY_POWERS)


def _wrap_cpp_op_end(prefix, cont_indent, parts, end=";", width=80):
    """Wrap like clang-format: binary +/- stays at the end of a line."""
    # Each item after the first is (op, term).
    lines = []
    cur = prefix + parts[0][0] + parts[0][1]
    if len(cur) > width and prefix.endswith(" "):
        lines.append(prefix.rstrip())
        cur = cont_indent + parts[0][0] + parts[0][1]
    for i, (op, term) in enumerate(parts[1:], start=1):
        is_last = i == len(parts) - 1
        trail = end if is_last else " +"
        same_line = f"{cur} {op} {term}{trail}"
        if len(same_line) <= width:
            cur = f"{cur} {op} {term}"
        else:
            lines.append(f"{cur} {op}")
            cur = f"{cont_indent}{term}"
    lines.append(cur + end)
    return lines


def _wrap_stan_op_start(prefix, cont_indent, parts, end=";", width=80):
    """Wrap a Stan expression with binary +/- at the start of continuations."""
    lines = []
    cur = prefix + parts[0][0] + parts[0][1]
    for i, (op, term) in enumerate(parts[1:], start=1):
        is_last = i == len(parts) - 1
        trail = end if is_last else ""
        same_line = f"{cur} {op} {term}{trail}"
        if len(same_line) <= width:
            cur = f"{cur} {op} {term}"
        else:
            lines.append(cur)
            cur = f"{cont_indent}{op} {term}"
    lines.append(cur + end)
    return lines


def _asymptotic_expr():
    a1, a2, a3 = ASYMPTOTIC_COEFFS
    return (
        f"(1.0 + inv_x2 * ({a1} + inv_x2 * ({a2} + inv_x2 * {a3})))"
    )


def render_cpp():
    """Render runtime/kernels/std_normal_lcdf.hpp."""
    cody_p = _signed_parts(CODY_P, _cody_suffixes())
    cody_q = _signed_parts(CODY_Q, _cody_suffixes())
    as_common = _signed_parts(AS_COEFFS, AS_POWERS_COMMON)
    as_upper = _signed_parts(AS_COEFFS, AS_POWERS_UPPER)

    lines = [
        "// Generated by tools/stdlib_emit/gen_std_normal_lcdf.py.",
        "// Do not edit; edit the generator and run it with --write.",
        "// Pure-double std_normal_lcdf value and derivative, for "
        "ordered_probit",
        "// (matrix_ordered.cpp). The same generator emits",
        "// runtime/stdlib/special/std_normal_lcdf.stanfunctions for every "
        "other",
        "// caller. ordered_probit stays in C++ because, measured on "
        "2026-12-18,",
        "// the stdlib form ran its large-N gradients 1.7x slower "
        "(78 vs 136 us",
        "// for N = 2000) on macOS arm64.",
        "// Matches "
        "deps/math/stan/math/prim/prob/{std_normal,normal}_lcdf.hpp:",
        "// Cody (1969) far-tail value, piecewise degree-6 Taylor "
        "polynomials,",
        "// and Abramowitz & Stegun (1964) 7.1.26 derivative.",
        "#ifndef STANLI_KERNELS_STD_NORMAL_LCDF_HPP",
        "#define STANLI_KERNELS_STD_NORMAL_LCDF_HPP",
        "",
        "#include <stan/math/prim/fun/constants.hpp>",
        "",
        "#include <cmath>",
        "#include <limits>",
        "",
        "namespace stanli {",
        "",
        f"// Cold far-tail Cody (1969) value for std_normal_lcdf "
        f"(scaled_y <= {FAR_TAIL_THRESHOLD}).",
        "// Kept out of line so Clang under -fno-math-errno never speculates "
        "pow()/log()",
        f"// on ordinary inputs (scaled_y > {FAR_TAIL_THRESHOLD}). Value "
        "branches match Stan Math",
        "// bit-for-bit; derivative polynomials use t2*t2 / t4*t2 rather than "
        "pow(t,4/6).",
        "[[gnu::noinline]] inline double std_normal_lcdf_far_tail_val("
        "double scaled_y,",
        "                                                             "
        "double x2) {",
        "  static const double kLogMax = "
        "std::log(std::numeric_limits<double>::max());",
        "  if (10.0 * std::log(std::fabs(scaled_y)) < kLogMax) {",
        "    const double x4 = std::pow(scaled_y, 4);",
        "    const double x6 = std::pow(scaled_y, 6);",
        "    const double x8 = std::pow(scaled_y, 8);",
        "    const double x10 = std::pow(scaled_y, 10);",
        "    const double temp_p =",
    ]
    lines.extend(_wrap_cpp_op_end("        ", "        ", cody_p))
    lines.append("    const double temp_q =")
    lines.extend(_wrap_cpp_op_end("        ", "        ", cody_q))
    lines.extend([
        "    return stan::math::LOG_HALF +",
        "           std::log(stan::math::INV_SQRT_PI + "
        "(temp_p / temp_q) / x2) -",
        "           std::log(-scaled_y) - x2;",
        "  }",
        "  return stan::math::negative_infinity();",
        "}",
        "",
        f"// Cold upper-tail derivative w.r.t. scaled_y "
        f"(scaled_y > {UPPER_TAIL_THRESHOLD}). Out of line",
        "// so Clang never speculates exp(-x2) on ordinary inputs.",
        "[[gnu::noinline]] inline double std_normal_lcdf_upper_tail_dncdf(",
        "    double scaled_y, double x2) {",
        f"  const double t = 1.0 / (1.0 + {AS_P} * scaled_y);",
        "  const double t2 = t * t;",
        "  const double t4 = t2 * t2;",
        "  const double exp_m_x2 = std::exp(-x2);",
        "  return stan::math::INV_SQRT_PI * exp_m_x2 /",
    ])
    lines.extend(
        _wrap_cpp_op_end(
            "         (1.0 - exp_m_x2 * (",
            "                            ",
            as_upper,
            end="));",
        )
    )
    lines.extend([
        "}",
        "",
        "// Value given scaled_y = argument * INV_SQRT_TWO "
        "(or (y - mu)/(sigma*SQRT_TWO))",
        "// and x2 = scaled_y * scaled_y.",
        "inline double std_normal_lcdf_val_scaled("
        "double scaled_y, double x2) {",
        f"  if (scaled_y > {FAR_TAIL_THRESHOLD}) {{",
        "    const double e = std::erfc(std::fabs(scaled_y));",
        "    if (scaled_y > 0.0) {",
        "      double val = std::log1p(-0.5 * e);",
        "      if (std::isnan(val)) val = 0.0;",
        "      return val;",
        "    }",
        "    return std::log(e) + stan::math::LOG_HALF;",
        "  }",
        "  return std_normal_lcdf_far_tail_val(scaled_y, x2);",
        "}",
        "",
        "// Derivative w.r.t. scaled_y (dncdf_log in Stan Math) given "
        "scaled_y and x2.",
        "// The branches follow "
        "runtime/stdlib/special/std_normal_lcdf.stanfunctions:",
        f"// the common range [{COMMON_LO[:-2]}, {COMMON_HI}] is tested first,"
        " so that it does not pass the",
        "// tests of the seven other pieces, and one test guards the cubic "
        "corrections",
        f"// below {CORRECTION_GUARD}. NaN fails every test, as in Stan "
        "Math's chain.",
        "inline double std_normal_lcdf_dncdf_scaled("
        "double scaled_y, double x2) {",
        "  double dnlcdf;",
        f"  if (scaled_y <= {COMMON_HI} && scaled_y >= {COMMON_LO}) {{",
        f"    const double t = 1.0 / (1.0 - {AS_P} * scaled_y);",
        "    const double t2 = t * t;",
        "    const double t4 = t2 * t2;",
        "    dnlcdf = 2.0 * stan::math::INV_SQRT_PI /",
    ])
    lines.extend(
        _wrap_cpp_op_end("             (", "              ", as_common, ");")
    )
    lines.append(f"    if (scaled_y < {CORRECTION_GUARD}) {{")
    for idx, (bound, coeffs) in enumerate(CUBIC_CORRECTIONS):
        if idx == 0:
            lines.append(f"      if (scaled_y < {bound}) {{")
        elif bound is not None:
            lines.append(f"      }} else if (scaled_y < {bound}) {{")
        else:
            lines.append("      } else {")
        parts = _signed_parts(coeffs, _cubic_suffixes("scaled_y"))
        lines.extend(
            _wrap_cpp_op_end("        dnlcdf += ", "                  ", parts)
        )
    lines.extend([
        "      }",
        "    }",
        f"  }} else if (scaled_y > {UPPER_TAIL_THRESHOLD}) {{",
        "    dnlcdf = std_normal_lcdf_upper_tail_dncdf(scaled_y, x2);",
    ])
    for bound, center, coeffs in TAYLOR_PIECES:
        lines.extend([
            f"  }} else if (scaled_y > {bound}) {{",
            f"    const double t = scaled_y - {center};",
            "    const double t2 = t * t;",
            "    const double t4 = t2 * t2;",
            "    const double t6 = t4 * t2;",
        ])
        parts = _signed_parts(coeffs, TAYLOR_POWERS)
        lines.extend(
            _wrap_cpp_op_end("    dnlcdf = ", "             ", parts)
        )
    lines.extend([
        f"  }} else if (scaled_y < {COMMON_LO}) {{",
        "    const double inv_x2 = 1.0 / x2;",
        "    dnlcdf = -2.0 * scaled_y /",
        f"             {_asymptotic_expr()};",
        "  } else {",
        "    // NaN.",
        "    dnlcdf = stan::math::positive_infinity();",
        "  }",
        "  return dnlcdf;",
        "}",
        "",
        "inline double std_normal_lcdf_val_deriv(double x, double* deriv) {",
        "  const double scaled_y = x * stan::math::INV_SQRT_TWO;",
        "  const double x2 = scaled_y * scaled_y;",
        "  const double val = std_normal_lcdf_val_scaled(scaled_y, x2);",
        "  if (deriv) {",
        "    *deriv =",
        "        std_normal_lcdf_dncdf_scaled(scaled_y, x2) * "
        "stan::math::INV_SQRT_TWO;",
        "  }",
        "  return val;",
        "}",
        "",
        "}  // namespace stanli",
        "",
        "#endif  // STANLI_KERNELS_STD_NORMAL_LCDF_HPP",
    ])
    return "\n".join(lines) + "\n"


def render_stan():
    """Render runtime/stdlib/special/std_normal_lcdf.stanfunctions."""
    cody_p = _signed_parts(CODY_P, _cody_suffixes())
    cody_q = _signed_parts(CODY_Q, _cody_suffixes())
    as_common = _signed_parts(AS_COEFFS, AS_POWERS_COMMON)
    as_upper = _signed_parts(AS_COEFFS, AS_POWERS_UPPER)

    lines = [
        "// Generated by tools/stdlib_emit/gen_std_normal_lcdf.py.",
        "// Do not edit; edit the generator and run it with --write.",
        "// std_normal_lcdf, after Stan Math's prim/prob/std_normal_lcdf.hpp.",
        "//",
        "// std_normal_lcdf_scaled(s) is log Phi(sqrt(2) s): Stan Math's",
        "// std_normal_lcdf of y = sqrt(2) s, which first computes "
        "s = y / sqrt(2).",
        "// It takes s so that a caller that already divides by sigma sqrt(2)",
        "// (normal_lcdf) rounds as Stan Math does. Its value is W. J. Cody's "
        "(1969)",
        "// rational approximation in the far lower tail and erfc elsewhere, "
        "as in",
        "// Stan Math. Its derivative is Stan Math's too: piecewise degree-6",
        "// polynomials, and Abramowitz and Stegun (1964) 7.1.26 with a cubic",
        f"// correction in [{COMMON_LO[:-2]}, {COMMON_HI}], where it needs no "
        "exp(). It reads only s, so",
        "// the reverse sweep keeps nothing but s.",
        "",
        "// d/ds of std_normal_lcdf_scaled, times dy (Stan Math's dncdf_log).",
        "real std_normal_lcdf_scaled_vjp(real s, real y, real dy) {",
        "  real x2 = s * s;",
        "  real d;",
        f"  // The common range [{COMMON_LO[:-2]}, {COMMON_HI}] is tested "
        "first, so that it does not pass",
        "  // the seven tests of the other pieces. NaN fails this test and "
        "every",
        "  // later one, as in Stan Math's chain.",
        f"  if (s <= {COMMON_HI} && s >= {COMMON_LO}) {{",
        f"    real t = 1.0 / (1.0 - {AS_P} * s);",
        "    real t2 = t * t;",
        "    real t4 = t2 * t2;",
        "    // 1.1283... is 2 INV_SQRT_PI.",
        f"    d = {TWO_INV_SQRT_PI}",
    ]
    lines.extend(
        _wrap_stan_op_start("        / (", "           ", as_common, ");")
    )
    lines.extend([
        f"    // Stan Math's cubic corrections below {CORRECTION_GUARD}. "
        "One test guards them all,",
        f"    // so that no correction runs in the common range "
        f"[{CORRECTION_GUARD}, {COMMON_HI}]: as a",
        "    // chain of four tests, Clang computed two of the corrections "
        "there and",
        "    // selected, 3 ns of 15.5 per call for y in [-1, -0.6].",
        f"    if (s < {CORRECTION_GUARD}) {{",
    ])
    for idx, (bound, coeffs) in enumerate(CUBIC_CORRECTIONS):
        if idx == 0:
            lines.append(f"      if (s < {bound}) {{")
        elif bound is not None:
            lines.append(f"      }} else if (s < {bound}) {{")
        else:
            lines.append("      } else {")
        parts = _signed_parts(coeffs, _cubic_suffixes("s"))
        lines.extend(
            _wrap_stan_op_start("        d += ", "             ", parts)
        )
    lines.extend([
        "      }",
        "    }",
        f"  }} else if (s > {UPPER_TAIL_THRESHOLD}) {{",
        f"    real t = 1.0 / (1.0 + {AS_P} * s);",
        "    real t2 = t * t;",
        "    real t4 = t2 * t2;",
        "    real exp_m_x2 = exp(-x2);",
        "    // 0.5641... is Stan Math's INV_SQRT_PI.",
        f"    d = {INV_SQRT_PI} * exp_m_x2",
    ])
    lines.extend(
        _wrap_stan_op_start(
            "        / (1.0 - exp_m_x2 * (",
            "                             ",
            as_upper,
            end="));",
        )
    )
    for bound, center, coeffs in TAYLOR_PIECES:
        lines.extend([
            f"  }} else if (s > {bound}) {{",
            f"    real t = s - {center};",
            "    real t2 = t * t;",
            "    real t4 = t2 * t2;",
            "    real t6 = t4 * t2;",
        ])
        parts = _signed_parts(coeffs, TAYLOR_POWERS)
        lines.extend(_wrap_stan_op_start("    d = ", "        ", parts))
    lines.extend([
        f"  }} else if (s < {COMMON_LO}) {{",
        "    real inv_x2 = 1.0 / x2;",
        f"    d = -2.0 * s / {_asymptotic_expr()};",
        "  } else {",
        "    // NaN.",
        "    d = positive_infinity();",
        "  }",
        "  return dy * d;",
        "}",
        "",
        "@vjp(std_normal_lcdf_scaled_vjp)",
        "real std_normal_lcdf_scaled(real s) {",
        "  // One return at the end: a return inside a branch costs a "
        '"returned" flag',
        "  // and a test of it after the branch in the JIT's code.",
        "  real v;",
        f"  if (s > {FAR_TAIL_THRESHOLD}) {{",
        "    real e = erfc(abs(s));",
        "    if (s > 0.0) {",
        "      real p = log1p(-0.5 * e);",
        "      v = is_nan(p) ? 0.0 : p;",
        "    } else {",
        "      // -0.6931... is Stan Math's LOG_HALF.",
        f"      v = log(e) + {LOG_HALF};",
        "    }",
        f"  }} else if (10.0 * log(abs(s)) < {LOG_DBL_MAX}) {{",
        "    // 709.78... is log(DBL_MAX): past it s^10 overflows.",
        "    real x2 = s * s;",
        "    real x4 = pow(s, 4.0);",
        "    real x6 = pow(s, 6.0);",
        "    real x8 = pow(s, 8.0);",
        "    real x10 = pow(s, 10.0);",
    ])
    lines.extend(
        _wrap_stan_op_start("    real temp_p = ", "                  ", cody_p)
    )
    lines.extend(
        _wrap_stan_op_start("    real temp_q = ", "                  ", cody_q)
    )
    lines.extend([
        f"    v = {LOG_HALF}",
        f"        + log({INV_SQRT_PI} + (temp_p / temp_q) / x2)",
        "        - log(-s) - x2;",
        "  } else {",
        "    // NaN too.",
        "    v = negative_infinity();",
        "  }",
        "  return v;",
        "}",
    ])
    return "\n".join(lines) + "\n"


TARGETS = (
    (CPP_PATH, render_cpp),
    (STAN_PATH, render_stan),
)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate std_normal_lcdf C++ header and Stan stdlib file."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files are up to date without modifying them.",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write generated files (default).",
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=REPO,
        help="Repository root directory.",
    )
    args = parser.parse_args(argv)

    root = args.root
    stale = False
    rendered = [(rel, root / rel, render()) for rel, render in TARGETS]
    if args.check:
        for rel, path, expected in rendered:
            if not path.exists():
                sys.stderr.write(f"gen_std_normal_lcdf: missing {rel}\n")
                stale = True
                continue
            actual = path.read_text(encoding="utf-8")
            if actual != expected:
                diff = difflib.unified_diff(
                    actual.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile=rel,
                    tofile=f"{rel} (generated)",
                )
                sys.stderr.writelines(diff)
                sys.stderr.write(
                    f"gen_std_normal_lcdf: {rel} is out of date; "
                    "run python3 tools/stdlib_emit/gen_std_normal_lcdf.py "
                    "--write\n"
                )
                stale = True
        return 1 if stale else 0

    staged = []
    try:
        for _, path, expected in rendered:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{path.name}.", dir=str(path.parent)
            )
            tmp_path = pathlib.Path(tmp_name)
            staged.append((tmp_path, path))
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(expected)
        for tmp_path, path in staged:
            os.replace(tmp_path, path)
    except BaseException:
        for tmp_path, _ in staged:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
