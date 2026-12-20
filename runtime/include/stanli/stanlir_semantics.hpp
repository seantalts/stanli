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
    return stanli::block_math::lgamma_scalar(x);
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
    return stan::math::inv_logit(x);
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
    if (aux == OP_PHI && !std::isnan(x))
      return stanli::block_math::Phi_unchecked_scalar(x);
    if (aux == OP_INV_PHI && x >= 0.0 && x <= 1.0)
      return stanli::block_math::inv_Phi_unchecked_scalar(x);
    return table_value(aux, x);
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
    case UnaryOp::Neg:
      return unary_value_of<UnaryOp::Neg>(aux, x);
    case UnaryOp::Exp:
      return unary_value_of<UnaryOp::Exp>(aux, x);
    case UnaryOp::Log:
      return unary_value_of<UnaryOp::Log>(aux, x);
    case UnaryOp::Log1p:
      return unary_value_of<UnaryOp::Log1p>(aux, x);
    case UnaryOp::Expm1:
      return unary_value_of<UnaryOp::Expm1>(aux, x);
    case UnaryOp::Sin:
      return unary_value_of<UnaryOp::Sin>(aux, x);
    case UnaryOp::Cos:
      return unary_value_of<UnaryOp::Cos>(aux, x);
    case UnaryOp::Tan:
      return unary_value_of<UnaryOp::Tan>(aux, x);
    case UnaryOp::Sqrt:
      return unary_value_of<UnaryOp::Sqrt>(aux, x);
    case UnaryOp::Square:
      return unary_value_of<UnaryOp::Square>(aux, x);
    case UnaryOp::Fabs:
      return unary_value_of<UnaryOp::Fabs>(aux, x);
    case UnaryOp::Tanh:
      return unary_value_of<UnaryOp::Tanh>(aux, x);
    case UnaryOp::Sinh:
      return unary_value_of<UnaryOp::Sinh>(aux, x);
    case UnaryOp::Cosh:
      return unary_value_of<UnaryOp::Cosh>(aux, x);
    case UnaryOp::Atan:
      return unary_value_of<UnaryOp::Atan>(aux, x);
    case UnaryOp::Asin:
      return unary_value_of<UnaryOp::Asin>(aux, x);
    case UnaryOp::Acos:
      return unary_value_of<UnaryOp::Acos>(aux, x);
    case UnaryOp::Lgamma:
      return unary_value_of<UnaryOp::Lgamma>(aux, x);
    case UnaryOp::Erf:
      return unary_value_of<UnaryOp::Erf>(aux, x);
    case UnaryOp::Erfc:
      return unary_value_of<UnaryOp::Erfc>(aux, x);
    case UnaryOp::Floor:
      return unary_value_of<UnaryOp::Floor>(aux, x);
    case UnaryOp::Ceil:
      return unary_value_of<UnaryOp::Ceil>(aux, x);
    case UnaryOp::Trunc:
      return unary_value_of<UnaryOp::Trunc>(aux, x);
    case UnaryOp::Round:
      return unary_value_of<UnaryOp::Round>(aux, x);
    case UnaryOp::Inv:
      return unary_value_of<UnaryOp::Inv>(aux, x);
    case UnaryOp::InvLogit:
      return unary_value_of<UnaryOp::InvLogit>(aux, x);
    case UnaryOp::Logit:
      return unary_value_of<UnaryOp::Logit>(aux, x);
    case UnaryOp::INeg:
      return unary_value_of<UnaryOp::INeg>(aux, x);
    case UnaryOp::Not:
      return unary_value_of<UnaryOp::Not>(aux, x);
    case UnaryOp::Log1m:
      return unary_value_of<UnaryOp::Log1m>(aux, x);
    case UnaryOp::IAbs:
      return unary_value_of<UnaryOp::IAbs>(aux, x);
    case UnaryOp::Table:
      return unary_value_of<UnaryOp::Table>(aux, x);
    case UnaryOp::Digamma:
      return unary_value_of<UnaryOp::Digamma>(aux, x);
    case UnaryOp::Log1pExp:
      return unary_value_of<UnaryOp::Log1pExp>(aux, x);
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
    table_pullback(OP_EXPM1, x, y, t, acc);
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
    table_pullback(OP_ATAN, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Asin) {
    table_pullback(OP_ASIN, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Acos) {
    table_pullback(OP_ACOS, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Lgamma) {
    acc += t * stanli::block_math::digamma_scalar(x);
  } else if constexpr (op == UnaryOp::Erf) {
    table_pullback(OP_ERF, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Erfc) {
    acc += t * stanli::block_math::erfc_slope_scalar(x);
  } else if constexpr (op == UnaryOp::Inv) {
    table_pullback(OP_INV, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Log1m) {
    acc += t / (x - 1.0);
  } else if constexpr (op == UnaryOp::Table) {
    if (aux == OP_PHI) {
      acc += (t * stanli::block_math::kPhiInvSqrtTwoPi) *
             stanli::block_math::exp_scalar(-0.5 * x * x);
    } else if (aux == OP_INV_PHI) {
      acc += t * (stanli::block_math::kSqrtTwoPi *
                  stanli::block_math::exp_scalar(0.5 * y * y));
    } else {
      table_pullback(aux, x, y, t, acc);
    }
  } else if constexpr (op == UnaryOp::InvLogit) {
    acc += t * logistic_slope(x, y);
  } else if constexpr (op == UnaryOp::Logit) {
    acc += t / (x - x * x);
  } else if constexpr (op == UnaryOp::Digamma) {
    table_pullback(OP_DIGAMMA, x, y, t, acc);
  } else if constexpr (op == UnaryOp::Log1pExp) {
    table_pullback_of<OP_LOG1P_EXP>(x, y, t, acc);
  }
}

inline void unary_pullback(UnaryOp op, uint32_t aux, double x, double y,
                           double t, double& acc) {
  switch (op) {
    case UnaryOp::Neg:
      unary_pullback_of<UnaryOp::Neg>(aux, x, y, t, acc);
      break;
    case UnaryOp::Exp:
      unary_pullback_of<UnaryOp::Exp>(aux, x, y, t, acc);
      break;
    case UnaryOp::Log:
      unary_pullback_of<UnaryOp::Log>(aux, x, y, t, acc);
      break;
    case UnaryOp::Log1p:
      unary_pullback_of<UnaryOp::Log1p>(aux, x, y, t, acc);
      break;
    case UnaryOp::Expm1:
      unary_pullback_of<UnaryOp::Expm1>(aux, x, y, t, acc);
      break;
    case UnaryOp::Sin:
      unary_pullback_of<UnaryOp::Sin>(aux, x, y, t, acc);
      break;
    case UnaryOp::Cos:
      unary_pullback_of<UnaryOp::Cos>(aux, x, y, t, acc);
      break;
    case UnaryOp::Tan:
      unary_pullback_of<UnaryOp::Tan>(aux, x, y, t, acc);
      break;
    case UnaryOp::Sqrt:
      unary_pullback_of<UnaryOp::Sqrt>(aux, x, y, t, acc);
      break;
    case UnaryOp::Square:
      unary_pullback_of<UnaryOp::Square>(aux, x, y, t, acc);
      break;
    case UnaryOp::Fabs:
      unary_pullback_of<UnaryOp::Fabs>(aux, x, y, t, acc);
      break;
    case UnaryOp::Tanh:
      unary_pullback_of<UnaryOp::Tanh>(aux, x, y, t, acc);
      break;
    case UnaryOp::Sinh:
      unary_pullback_of<UnaryOp::Sinh>(aux, x, y, t, acc);
      break;
    case UnaryOp::Cosh:
      unary_pullback_of<UnaryOp::Cosh>(aux, x, y, t, acc);
      break;
    case UnaryOp::Atan:
      unary_pullback_of<UnaryOp::Atan>(aux, x, y, t, acc);
      break;
    case UnaryOp::Asin:
      unary_pullback_of<UnaryOp::Asin>(aux, x, y, t, acc);
      break;
    case UnaryOp::Acos:
      unary_pullback_of<UnaryOp::Acos>(aux, x, y, t, acc);
      break;
    case UnaryOp::Lgamma:
      unary_pullback_of<UnaryOp::Lgamma>(aux, x, y, t, acc);
      break;
    case UnaryOp::Erf:
      unary_pullback_of<UnaryOp::Erf>(aux, x, y, t, acc);
      break;
    case UnaryOp::Erfc:
      unary_pullback_of<UnaryOp::Erfc>(aux, x, y, t, acc);
      break;
    case UnaryOp::Inv:
      unary_pullback_of<UnaryOp::Inv>(aux, x, y, t, acc);
      break;
    case UnaryOp::Log1m:
      unary_pullback_of<UnaryOp::Log1m>(aux, x, y, t, acc);
      break;
    case UnaryOp::Table:
      unary_pullback_of<UnaryOp::Table>(aux, x, y, t, acc);
      break;
    case UnaryOp::InvLogit:
      unary_pullback_of<UnaryOp::InvLogit>(aux, x, y, t, acc);
      break;
    case UnaryOp::Logit:
      unary_pullback_of<UnaryOp::Logit>(aux, x, y, t, acc);
      break;
    case UnaryOp::Digamma:
      unary_pullback_of<UnaryOp::Digamma>(aux, x, y, t, acc);
      break;
    case UnaryOp::Log1pExp:
      unary_pullback_of<UnaryOp::Log1pExp>(aux, x, y, t, acc);
      break;
    default:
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
    return stan::math::log_diff_exp(a, b);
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
    case BinaryOp::Add:
      return binary_value_of<BinaryOp::Add>(a, b);
    case BinaryOp::Sub:
      return binary_value_of<BinaryOp::Sub>(a, b);
    case BinaryOp::Mul:
      return binary_value_of<BinaryOp::Mul>(a, b);
    case BinaryOp::Div:
      return binary_value_of<BinaryOp::Div>(a, b);
    case BinaryOp::Pow:
      return binary_value_of<BinaryOp::Pow>(a, b);
    case BinaryOp::Fmax:
      return binary_value_of<BinaryOp::Fmax>(a, b);
    case BinaryOp::Fmin:
      return binary_value_of<BinaryOp::Fmin>(a, b);
    case BinaryOp::Atan2:
      return binary_value_of<BinaryOp::Atan2>(a, b);
    case BinaryOp::Hypot:
      return binary_value_of<BinaryOp::Hypot>(a, b);
    case BinaryOp::IAdd:
      return binary_value_of<BinaryOp::IAdd>(a, b);
    case BinaryOp::ISub:
      return binary_value_of<BinaryOp::ISub>(a, b);
    case BinaryOp::IMul:
      return binary_value_of<BinaryOp::IMul>(a, b);
    case BinaryOp::IDiv:
      return binary_value_of<BinaryOp::IDiv>(a, b);
    case BinaryOp::IMod:
      return binary_value_of<BinaryOp::IMod>(a, b);
    case BinaryOp::And:
      return binary_value_of<BinaryOp::And>(a, b);
    case BinaryOp::Or:
      return binary_value_of<BinaryOp::Or>(a, b);
    case BinaryOp::TripCount:
      return binary_value_of<BinaryOp::TripCount>(a, b);
    case BinaryOp::LogSumExp:
      return binary_value_of<BinaryOp::LogSumExp>(a, b);
    case BinaryOp::LogDiffExp:
      return binary_value_of<BinaryOp::LogDiffExp>(a, b);
    case BinaryOp::MultiplyLog:
      return binary_value_of<BinaryOp::MultiplyLog>(a, b);
    case BinaryOp::Lbeta:
      return binary_value_of<BinaryOp::Lbeta>(a, b);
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
    case BinaryOp::Add:
      binary_pullback_of<BinaryOp::Add>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Sub:
      binary_pullback_of<BinaryOp::Sub>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Mul:
      binary_pullback_of<BinaryOp::Mul>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Div:
      binary_pullback_of<BinaryOp::Div>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Pow:
      binary_pullback_of<BinaryOp::Pow>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Fmax:
      binary_pullback_of<BinaryOp::Fmax>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Fmin:
      binary_pullback_of<BinaryOp::Fmin>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Atan2:
      binary_pullback_of<BinaryOp::Atan2>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Hypot:
      binary_pullback_of<BinaryOp::Hypot>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::LogSumExp:
      binary_pullback_of<BinaryOp::LogSumExp>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::LogDiffExp:
      binary_pullback_of<BinaryOp::LogDiffExp>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::MultiplyLog:
      binary_pullback_of<BinaryOp::MultiplyLog>(law, a, b, y, t, ca, cb);
      break;
    case BinaryOp::Lbeta:
      binary_pullback_of<BinaryOp::Lbeta>(law, a, b, y, t, ca, cb);
      break;
    default:
      break;
  }
}
#undef STANLI_FOLD_OP

}  // namespace ir
}  // namespace stanli

#endif
