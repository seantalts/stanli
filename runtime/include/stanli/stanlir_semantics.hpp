// The value and pullback of StanLIR's scalar Unary, Binary and contracted
// Fma ops, as the interpreter runs them (stanlir_interp.cpp) and as the
// emitted library kernels (runtime/stdlib) run them, so that both give the
// same bits. The JIT (jit_veclift.hpp) implements the same rules.
#ifndef STANLI_STANLIR_SEMANTICS_HPP
#define STANLI_STANLIR_SEMANTICS_HPP

#include <stanli/adjoint_rules.hpp>
#include <stanli/block_math_special.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lbeta.hpp>
#include <stan/math/prim/fun/log1m.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/log1p_exp.hpp>
#include <stan/math/prim/fun/log_diff_exp.hpp>
#include <stan/math/prim/fun/log_sum_exp.hpp>
#include <stan/math/prim/fun/logit.hpp>
#include <stan/math/prim/fun/multiply_log.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace stanli {
namespace ir {

// Table rows of STANLI_SCALAR_UNARY_LIST (stanlir_interp.cpp).
double table_value(uint32_t opcode, double x);
// table_value and table_pullback for an opcode known at compile time (the
// emitted kernels of runtime/stdlib): the same row, inlined.
template <uint32_t code>
inline double table_value_of(double x) {
  return UnaryRule<code>::value(x);
}
template <uint32_t code>
inline void table_pullback_of(double x, double y, double seed, double& acc) {
  if (unary_has_pullback(UnaryRule<code>::topology, x))
    acc += UnaryRule<code>::delta(x, y, seed);
}
void table_pullback(uint32_t opcode, double x, double y, double seed,
                    double& acc);

// Out-of-line fast paths for the ordinal log-probability table ops, shared by
// the interpreter (via table_value_of / table_pullback_of below) and called
// directly by veclift JIT as pure helpers so both engines execute the same
// machine code with zero IR bloat.
double ordinal_log_inv_logit(double x) noexcept;
double ordinal_log1m_inv_logit(double x) noexcept;
double ordinal_log1m_exp(double x) noexcept;
double ordinal_log_inv_logit_slope(double y) noexcept;
double ordinal_log1m_inv_logit_slope(double y) noexcept;
double ordinal_log1m_exp_delta(double x, double seed) noexcept;

// Shared ordinal helpers parameterized by log1p/expm1 policy so the
// interpreter keeps out-of-line cold-size helpers while the JIT's vector table
// helpers inline them cleanly with identical bit semantics.
STANLI_BLOCK_ALWAYS_INLINE double ordinal_log1p_unit_signed_inline(
    double u) noexcept {
  if (std::fabs(u) < block_math::kLog1pTinyMax)
    return block_math::log1p_tiny(u);
  const double u1 = 1.0 + u;
  return block_math::log_tab_core<true>(u1, u - (u1 - 1.0));
}

template <typename Log1pOp, typename Expm1Op>
struct OrdinalDoubleOps {
  Log1pOp log1p_op;
  Expm1Op expm1_op;
  double abs(double x) const noexcept { return std::fabs(x); }
  double neg(double x) const noexcept { return -x; }
  double mul(double a, double b) const noexcept { return a * b; }
  double div(double a, double b) const noexcept { return a / b; }
  double sub(double a, double b) const noexcept { return a - b; }
  double constant(double c) const noexcept { return c; }
  double exp(double x) const noexcept { return block_math::exp_tab(x); }
  double log1p(double u) const noexcept { return log1p_op(u); }
  double expm1(double x) const noexcept { return expm1_op(x); }
  double std_log_neg_expm1(double x) const noexcept {
    return std::log(-std::expm1(x));
  }
  double select_lt_zero(double x, double t, double f) const noexcept {
    return x < 0.0 ? t : f;
  }
  template <typename HotFn, typename ColdFn>
  double branch_le_max_abs(double a, double max_abs, HotFn&& h,
                           ColdFn&& c) const {
    return a <= max_abs ? h() : c();
  }
  template <typename HotFn, typename ColdFn>
  double branch_le_zero(double y, HotFn&& h, ColdFn&& c) const {
    return y <= 0.0 ? h() : c();
  }
  template <typename TailFn, typename NormFn>
  double branch_lt_cutoff(double y, double cut, TailFn&& t, NormFn&& n) const {
    return y < cut ? t() : n();
  }
  template <typename HotFn, typename ColdFn>
  double branch_in_neg_range(double x, double max_abs, bool open_zero,
                             HotFn&& h, ColdFn&& c) const {
    const bool in =
        open_zero ? (x >= -max_abs && x < 0.0) : (x >= -max_abs && x <= 0.0);
    return in ? h() : c();
  }
  template <typename HiFn, typename LoFn>
  double branch_gt_log_half(double x, HiFn&& hi, LoFn&& lo) const {
    return x > stan::math::LOG_HALF ? hi() : lo();
  }
};

template <>
inline double table_value_of<OP_LOG_INV_LOGIT>(double x) {
  return ordinal_log_inv_logit(x);
}
template <>
inline double table_value_of<OP_LOG1M_INV_LOGIT>(double x) {
  return ordinal_log1m_inv_logit(x);
}
template <>
inline double table_value_of<OP_LOG1M_EXP>(double x) {
  return ordinal_log1m_exp(x);
}
template <>
inline void table_pullback_of<OP_LOG_INV_LOGIT>(double /*x*/, double y,
                                                double seed, double& acc) {
  acc += seed * ordinal_log_inv_logit_slope(y);
}
template <>
inline void table_pullback_of<OP_LOG1M_INV_LOGIT>(double /*x*/, double y,
                                                  double seed, double& acc) {
  acc += seed * ordinal_log1m_inv_logit_slope(y);
}
template <>
inline void table_pullback_of<OP_LOG1M_EXP>(double x, double /*y*/, double seed,
                                            double& acc) {
  acc += ordinal_log1m_exp_delta(x, seed);
}

inline int to_int(double x) { return static_cast<int>(x); }

// Whether std::fma rounds once as IEEE 754 requires (matching hardware FMA
// instructions emitted by veclift). mingw-w64's libmingwex fma.c (linked by
// Rtools on Windows when built without -mfma) uses a Dekker split that
// double-rounds by 1 ULP even when a = -0.5, so probe std::fma once before
// letting the interpreter and JIT assume libm's fma matches vfmadd213sd.
inline bool libm_fma_is_exact() {
#if defined(__aarch64__) || defined(__FMA__)
  return true;
#else
  static const bool exact = [] {
    volatile double a1 = -0.5;
    volatile double b1 = 0.81;  // (-0.9) * (-0.9)
    volatile double c1 = -0.918938533204672741780329736405617639;
    volatile double a2 = 1.0 + 0x1p-52;
    volatile double b2 = 1.0 + 0x1p-52;
    volatile double c2 = -(1.0 + 0x1p-51);
    return std::fma(a1, b1, c1) == (a1 * b1 + c1) &&
           std::fma(a2, b2, c2) == 0x1p-104;
  }();
  return exact;
#endif
}

// A contracted multiply-add (kFmaContracted): one rounding where the
// hardware fuses, two where it cannot. The JIT fuses on x86-64 when CPUID
// reports FMA3 and AVX, even in a baseline SSE2
// build, so the interpreter asks the CPU the same question to give the same
// bits. It then calls libm's fma, which rounds once as the instruction does
// (when libm_fma_is_exact() confirms it); compiling the instruction into this
// file would put an FMA instruction in the baseline library
// (tools/check_isa_baseline.py).
#if !defined(__aarch64__) && !defined(__FMA__) && defined(__x86_64__) && \
    (defined(__clang__) || defined(__GNUC__))
#define STANLI_INTERP_RUNTIME_FMA 1
inline bool cpu_has_fma() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx") &&
         libm_fma_is_exact();
}
#endif

inline double contracted_fma(double a, double b, double c) {
#if defined(__aarch64__) || defined(__FMA__)
  return std::fma(a, b, c);
#elif defined(STANLI_INTERP_RUNTIME_FMA)
  static const bool has_fma = cpu_has_fma();
  return has_fma ? std::fma(a, b, c) : a * b + c;
#else
  return a * b + c;
#endif
}

// Each operator's value and pullback is defined once in the compile-time
// templates below (which the emitted kernels of runtime/stdlib call directly
// so loops vectorize without switch overhead); the dynamic functions dispatch
// to them.
#if defined(__GNUC__) && !defined(__clang__)
#define STANLI_FOLD_OP [[gnu::always_inline, gnu::flatten]]
#else
#define STANLI_FOLD_OP [[gnu::always_inline]]
#endif

// Fast scalar lgamma using kLogTab[128] (division-free) instead of fdlibm
// log_normal's rational division. Shared by interpreter, constant folding, and
// JIT pure_u<UnaryOp::Lgamma> for exact bitwise parity.
inline double fast_lgamma_scalar(double x) noexcept {
  namespace bm = stanli::block_math;
  namespace mt = veclift::math_tables;
  namespace mf = veclift::math_formulas;
  if (!(x >= mt::kLgammaLaneMin && x < mt::kLgammaLaneMax))
    return bm::lgamma_fallback_scalar(x);
  bm::formulas::CoreScalarOps ops;
  if (x < 2.0) {
    const uint32_t ix = static_cast<uint32_t>(bm::double_bits(x) >> 32);
    const bool lo = ix <= mt::kLgammaLoMaxHi;
    const bool i0 = lo ? ix >= mt::kLgammaLoI0Hi : ix >= mt::kLgammaHiI0Hi;
    const bool i1 =
        !i0 && (lo ? ix >= mt::kLgammaLoI1Hi : ix >= mt::kLgammaHiI1Hi);
    const double r0 = lo ? -bm::log_tab_core<false>(x, 0.0) : 0.0;
    const double y = lo ? (i0   ? 1.0 - x
                           : i1 ? x - (mt::kLgammaTC - 1.0)
                                : x)
                        : (i0   ? 2.0 - x
                           : i1 ? x - mt::kLgammaTC
                                : x - 1.0);
    if (i0) return r0 + mf::lgamma_small_a(ops, y, y * y);
    if (i1) return r0 + mf::lgamma_small_t(ops, y, y * y);
    return r0 + mf::lgamma_small_u(ops, y);
  }
  if (x < 8.0) {
    const double t = (x + mt::kRoundShift) - mt::kRoundShift;
    const double k = t > x ? t - 1.0 : t;
    const double y = x - k;
    const double p = y * mf::horner_plain<mt::kLgammaS, 0, 1, 7>(ops, y);
    const double q = 1.0 + y * mf::horner_plain<mt::kLgammaR, 0, 1, 6>(ops, y);
    const double r = 0.5 * y + p / q;
    if (k < 3.0) return r;
    double z = k >= 7.0 ? y + 6.0 : 1.0;
    for (int s = 6; s >= 3; --s)
      if (k >= s) z *= y + (s - 1);
    return r + bm::log_tab_core<false>(z, 0.0);
  }
  const double t = bm::log_tab_core<false>(x, 0.0);
  const double z = 1.0 / x, y = z * z;
  const double w =
      mt::kLgammaW[0] + z * mf::horner_plain<mt::kLgammaW, 1, 1, 6>(ops, y);
  return (x - 0.5) * (t - 1.0) + w;
}

inline double fast_inv_logit_scalar(double x) noexcept {
  if (!(std::fabs(x) <= 700.0)) return stan::math::inv_logit(x);
  const double u = stanli::block_math::exp_tab(-std::fabs(x));
  return (x >= 0.0 ? 1.0 : u) / (1.0 + u);
}

template <UnaryOp op>
STANLI_FOLD_OP inline double unary_value_of(uint32_t aux, double x) {
  if constexpr (op == UnaryOp::Neg) {
    return -x;
  } else if constexpr (op == UnaryOp::Exp) {
    return stanli::block_math::exp_scalar(x);
  } else if constexpr (op == UnaryOp::Log) {
    return stanli::block_math::log_scalar(x);
  } else if constexpr (op == UnaryOp::Log1p) {
    if (aux == kLog1pChecked) {
      if (std::isnan(x)) return x;
      if (x < -1.0) return stan::math::log1p(x);
    }
    return stanli::block_math::log1p_scalar(x);
  } else if constexpr (op == UnaryOp::Expm1) {
    return stanli::block_math::expm1_scalar(x);
  } else if constexpr (op == UnaryOp::Sin) {
    return std::sin(x);
  } else if constexpr (op == UnaryOp::Cos) {
    return std::cos(x);
  } else if constexpr (op == UnaryOp::Tan) {
    return std::tan(x);
  } else if constexpr (op == UnaryOp::Sqrt) {
    return std::sqrt(x);
  } else if constexpr (op == UnaryOp::Square) {
    return x * x;
  } else if constexpr (op == UnaryOp::Fabs) {
    return std::fabs(x);
  } else if constexpr (op == UnaryOp::Tanh) {
    return std::tanh(x);
  } else if constexpr (op == UnaryOp::Sinh) {
    return std::sinh(x);
  } else if constexpr (op == UnaryOp::Cosh) {
    return std::cosh(x);
  } else if constexpr (op == UnaryOp::Atan) {
    return std::atan(x);
  } else if constexpr (op == UnaryOp::Asin) {
    return std::asin(x);
  } else if constexpr (op == UnaryOp::Acos) {
    return std::acos(x);
  } else if constexpr (op == UnaryOp::Lgamma) {
    return fast_lgamma_scalar(x);
  } else if constexpr (op == UnaryOp::Erf) {
    return std::erf(x);
  } else if constexpr (op == UnaryOp::Erfc) {
    return stanli::block_math::erfc_scalar(x);
  } else if constexpr (op == UnaryOp::Floor) {
    return std::floor(x);
  } else if constexpr (op == UnaryOp::Ceil) {
    return std::ceil(x);
  } else if constexpr (op == UnaryOp::Trunc) {
    return std::trunc(x);
  } else if constexpr (op == UnaryOp::Round) {
    return std::round(x);
  } else if constexpr (op == UnaryOp::Inv) {
    return 1.0 / x;
  } else if constexpr (op == UnaryOp::InvLogit) {
    return fast_inv_logit_scalar(x);
  } else if constexpr (op == UnaryOp::Logit) {
    return stan::math::logit(x);
  } else if constexpr (op == UnaryOp::INeg) {
    return (double)int_negate(to_int(x));
  } else if constexpr (op == UnaryOp::Not) {
    return x == 0.0 ? 1.0 : 0.0;
  } else if constexpr (op == UnaryOp::Log1m) {
    if (std::isnan(x)) return -x;
    if (x > 1.0) return stan::math::log1m(x);
    return stanli::block_math::log1p_scalar(-x);
  } else if constexpr (op == UnaryOp::IAbs) {
    return (double)int_abs(to_int(x));
  } else if constexpr (op == UnaryOp::Table) {
    return table_value(aux, x);
  } else if constexpr (op == UnaryOp::Phi) {
    if (!std::isnan(x)) return stanli::block_math::Phi_unchecked_scalar(x);
    return table_value_of<OP_PHI>(x);
  } else if constexpr (op == UnaryOp::InvPhi) {
    if (x >= 0.0 && x <= 1.0)
      return stanli::block_math::inv_Phi_unchecked_scalar(x);
    return table_value_of<OP_INV_PHI>(x);
  } else if constexpr (op == UnaryOp::Digamma) {
    return stanli::block_math::digamma_scalar(x);
  } else if constexpr (op == UnaryOp::Log1pExp) {
    return stan::math::log1p_exp(x);
  } else {
    (void)aux;
    (void)x;
    throw std::logic_error("StanLIR: bad unary op");
  }
}

inline double unary_value(UnaryOp op, uint32_t aux, double x) {
  switch (op) {
#define STANLI_UNARY_VAL_CASE(name, id, reads, pb, ow, bf) \
  case UnaryOp::name:                                      \
    return unary_value_of<UnaryOp::name>(aux, x);
    STANLI_IR_UNARY_OPS(STANLI_UNARY_VAL_CASE)
#undef STANLI_UNARY_VAL_CASE
    case UnaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad unary op");
}

// Where the graph has a table row for an op, the pullback is that row, so
// that StanLIR and the graph kernel agree bitwise (Inv, Expm1, Erf, Erfc,
// Atan, Asin and Acos group their arithmetic differently from the textbook
// form). table_pullback_of inlines a row; table_pullback dispatches at run
// time. Cos keeps its own form, t * -sin(x), which the JIT also emits; the
// row's -(seed * sin(x)) can differ from it in the sign of a NaN.
template <UnaryOp op>
STANLI_FOLD_OP inline void unary_pullback_of(uint32_t aux, double x, double y,
                                             double t, double& acc) {
  (void)aux;
  (void)x;
  (void)y;
  (void)t;
  (void)acc;
  if constexpr (op == UnaryOp::Neg) {
    acc -= t;
  } else if constexpr (op == UnaryOp::Exp) {
    acc += t * y;
  } else if constexpr (op == UnaryOp::Log) {
    acc += t / x;
  } else if constexpr (op == UnaryOp::Log1p) {
    table_pullback_of<OP_LOG1P>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Expm1) {
    table_pullback_of<OP_EXPM1>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Sin) {
    table_pullback_of<OP_SIN>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Cos) {
    acc += t * -std::sin(x);
  } else if constexpr (op == UnaryOp::Tan) {
    table_pullback_of<OP_TAN>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Sqrt) {
    if (y != 0.0) acc += t / (2.0 * y);
  } else if constexpr (op == UnaryOp::Square) {
    acc += t * 2.0 * x;
  } else if constexpr (op == UnaryOp::Fabs) {
    fabs_rule(t, x, acc);
  } else if constexpr (op == UnaryOp::Tanh) {
    const double ch = std::cosh(x);
    acc += t / (ch * ch);
  } else if constexpr (op == UnaryOp::Sinh) {
    table_pullback_of<OP_SINH>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Cosh) {
    table_pullback_of<OP_COSH>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Atan) {
    table_pullback_of<OP_ATAN>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Asin) {
    table_pullback_of<OP_ASIN>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Acos) {
    table_pullback_of<OP_ACOS>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Lgamma) {
    acc += t * stanli::block_math::digamma_scalar(x);
  } else if constexpr (op == UnaryOp::Erf) {
    table_pullback_of<OP_ERF>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Erfc) {
    acc += t * stanli::block_math::erfc_slope_scalar(x);
  } else if constexpr (op == UnaryOp::Inv) {
    table_pullback_of<OP_INV>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Log1m) {
    acc += t / (x - 1.0);
  } else if constexpr (op == UnaryOp::Table) {
    table_pullback(aux, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Phi) {
    acc += (t * stanli::block_math::kPhiInvSqrtTwoPi) *
           stanli::block_math::exp_scalar(-0.5 * x * x);
  } else if constexpr (op == UnaryOp::InvPhi) {
    acc += t * (stanli::block_math::kSqrtTwoPi *
                stanli::block_math::exp_scalar(0.5 * y * y));
  } else if constexpr (op == UnaryOp::InvLogit) {
    acc += t * logistic_slope(x, y);
  } else if constexpr (op == UnaryOp::Logit) {
    acc += logit_pullback(x, t);
  } else if constexpr (op == UnaryOp::Digamma) {
    table_pullback_of<OP_DIGAMMA>(x, y, t, acc);
  } else if constexpr (op == UnaryOp::Log1pExp) {
    table_pullback_of<OP_LOG1P_EXP>(x, y, t, acc);
  }
}

inline void unary_pullback(UnaryOp op, uint32_t aux, double x, double y,
                           double t, double& acc) {
  switch (op) {
#define STANLI_UNARY_PB_CASE(name, id, reads, pb, ow, bf)                  \
  case UnaryOp::name:                                                      \
    if constexpr (pb) unary_pullback_of<UnaryOp::name>(aux, x, y, t, acc); \
    break;
    STANLI_IR_UNARY_OPS(STANLI_UNARY_PB_CASE)
#undef STANLI_UNARY_PB_CASE
    case UnaryOp::Count_:
      break;
  }
}

template <BinaryOp op>
STANLI_FOLD_OP inline double binary_value_of(double a, double b) {
  if constexpr (op == BinaryOp::Add) {
    return a + b;
  } else if constexpr (op == BinaryOp::Sub) {
    return a - b;
  } else if constexpr (op == BinaryOp::Mul) {
    return a * b;
  } else if constexpr (op == BinaryOp::Div) {
    return a / b;
  } else if constexpr (op == BinaryOp::Pow) {
    return stanli::block_math::pow_scalar(a, b);
  } else if constexpr (op == BinaryOp::Fmax) {
    return std::isnan(b) ? a
                         : ((a == 0.0 && b == 0.0) ? (std::signbit(a) ? b : a)
                                                   : (a > b ? a : b));
  } else if constexpr (op == BinaryOp::Fmin) {
    return std::isnan(b) ? a
                         : ((a == 0.0 && b == 0.0) ? (std::signbit(a) ? a : b)
                                                   : (a < b ? a : b));
  } else if constexpr (op == BinaryOp::Atan2) {
    return std::atan2(a, b);
  } else if constexpr (op == BinaryOp::Hypot) {
    return std::hypot(a, b);
  } else if constexpr (op == BinaryOp::IAdd) {
    return (double)int_arith(IntOp::Add, to_int(a), to_int(b));
  } else if constexpr (op == BinaryOp::ISub) {
    return (double)int_arith(IntOp::Sub, to_int(a), to_int(b));
  } else if constexpr (op == BinaryOp::IMul) {
    return (double)int_arith(IntOp::Mul, to_int(a), to_int(b));
  } else if constexpr (op == BinaryOp::IDiv) {
    return (double)int_arith(IntOp::Div, to_int(a), to_int(b));
  } else if constexpr (op == BinaryOp::IMod) {
    return (double)int_arith(IntOp::Mod, to_int(a), to_int(b));
  } else if constexpr (op == BinaryOp::And) {
    return (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
  } else if constexpr (op == BinaryOp::Or) {
    return (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
  } else if constexpr (op == BinaryOp::TripCount) {
    return (double)std::max<int64_t>(0, (int64_t)b - (int64_t)a + 1);
  } else if constexpr (op == BinaryOp::LogSumExp) {
    return stan::math::log_sum_exp(a, b);
  } else if constexpr (op == BinaryOp::LogDiffExp) {
    return stanli::log_diff_exp_value(a, b);
  } else if constexpr (op == BinaryOp::MultiplyLog) {
    // multiply_log(a, b) is a * log(b) (0 when both are 0). With a = +-0
    // and 0 < b < inf, log(b) is finite, so the product is a signed zero:
    // -a below 1 and a from 1 up. This gives the same bits without calling
    // log.
    if (a == 0.0 && b >= 0.0 && b < std::numeric_limits<double>::infinity())
      return b == 0.0 ? 0.0 : (b < 1.0 ? -a : a);
    return stan::math::multiply_log(a, b);
  } else if constexpr (op == BinaryOp::Lbeta) {
    if (a < 0.0 || b < 0.0) return stan::math::lbeta(a, b);
    return stanli::block_math::lbeta_unchecked_scalar(a, b);
  } else {
    (void)a;
    (void)b;
    throw std::logic_error("StanLIR: bad binary op");
  }
}

inline double binary_value(BinaryOp op, double a, double b) {
  switch (op) {
#define STANLI_BINARY_VAL_CASE(name, id, reads, pb, ow, bf) \
  case BinaryOp::name:                                      \
    return binary_value_of<BinaryOp::name>(a, b);
    STANLI_IR_BINARY_OPS(STANLI_BINARY_VAL_CASE)
#undef STANLI_BINARY_VAL_CASE
    case BinaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad binary op");
}

template <BinaryOp op>
STANLI_FOLD_OP inline void binary_pullback_of(uint8_t law, double a, double b,
                                              double y, double t, double& ca,
                                              double& cb) {
  (void)law;
  (void)a;
  (void)b;
  (void)y;
  (void)t;
  (void)ca;
  (void)cb;
  if constexpr (op == BinaryOp::Add) {
    ca += t;
    cb += t;
  } else if constexpr (op == BinaryOp::Sub) {
    ca += t;
    cb -= t;
  } else if constexpr (op == BinaryOp::Mul) {
    ca += t * b;
    cb += t * a;
  } else if constexpr (op == BinaryOp::Div) {
    double da, db;
    if (law == kDivSafeGrouping)
      div_partials(t, b, y, &da, &db);
    else
      div_partials_replay(t, a, b, &da, &db);
    ca += da;
    cb += db;
  } else if constexpr (op == BinaryOp::Pow) {
    pow_rule(law, t, a, b, y, ca, cb);
  } else if constexpr (op == BinaryOp::Fmax) {
    if (law == 1 && !std::isnan(b)) {
      ca += (a >= b) ? t : 0.0;
    } else {
      extremum_rule(true, law, t, a, b, ca, cb);
    }
  } else if constexpr (op == BinaryOp::Fmin) {
    if (law == 1 && !std::isnan(b)) {
      ca += (a <= b) ? t : 0.0;
    } else {
      extremum_rule(false, law, t, a, b, ca, cb);
    }
  } else if constexpr (op == BinaryOp::Atan2) {
    const double d = a * a + b * b;
    ca += t * b / d;
    cb += -t * a / d;
  } else if constexpr (op == BinaryOp::Hypot) {
    ca += t * a / y;
    cb += t * b / y;
  } else if constexpr (op == BinaryOp::LogSumExp ||
                       op == BinaryOp::LogDiffExp ||
                       op == BinaryOp::MultiplyLog) {
    // Each rule adds once into its adjoints, so this sum is the rule's
    // own sum into ca and cb.
    double da = -0.0, db = -0.0;
    if constexpr (op == BinaryOp::LogSumExp)
      lse2_rule(t, a, b, da, db);
    else if constexpr (op == BinaryOp::LogDiffExp)
      log_diff_exp_rule(t, a, b, da, db);
    else
      lmultiply_rule(t, a, b, da, db);
    ca += da;
    cb += db;
  } else if constexpr (op == BinaryOp::Lbeta) {
    const double dab = stanli::block_math::digamma_scalar(a + b);
    ca += t * (stanli::block_math::digamma_scalar(a) - dab);
    cb += t * (stanli::block_math::digamma_scalar(b) - dab);
  }
}

inline void binary_pullback(BinaryOp op, uint8_t law, double a, double b,
                            double y, double t, double& ca, double& cb) {
  switch (op) {
#define STANLI_BINARY_PB_CASE(name, id, reads, pb, ow, bf)         \
  case BinaryOp::name:                                             \
    if constexpr (pb)                                              \
      binary_pullback_of<BinaryOp::name>(law, a, b, y, t, ca, cb); \
    break;
    STANLI_IR_BINARY_OPS(STANLI_BINARY_PB_CASE)
#undef STANLI_BINARY_PB_CASE
    case BinaryOp::Count_:
      break;
  }
}
#undef STANLI_FOLD_OP

}  // namespace ir
}  // namespace stanli

#endif
