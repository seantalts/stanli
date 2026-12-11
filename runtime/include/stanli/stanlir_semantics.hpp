// The value and pullback of StanLIR's scalar Unary, Binary and contracted
// Fma ops, as the interpreter runs them (stanlir_interp.cpp) and as the
// emitted library kernels (runtime/stdlib) run them, so that both give the
// same bits. The JIT implements the same rules in rust/stanli_jit.
#ifndef STANLI_STANLIR_SEMANTICS_HPP
#define STANLI_STANLIR_SEMANTICS_HPP

#include <stanli/adjoint_rules.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>

#include <stan/math/prim/fun/digamma.hpp>
#include <stan/math/prim/fun/inv_logit.hpp>
#include <stan/math/prim/fun/lgamma.hpp>
#include <stan/math/prim/fun/log1p.hpp>
#include <stan/math/prim/fun/logit.hpp>

#include <cmath>
#include <cstdint>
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

// A contracted multiply-add (kFmaContracted): one rounding where the
// hardware fuses, two where it cannot. The JIT (rust/stanli_jit, make_isa)
// fuses on x86-64 when CPUID reports FMA3 and AVX, even in a baseline SSE2
// build, so the interpreter asks the CPU the same question to give the same
// bits. It then calls libm's fma, which rounds once as the instruction does;
// compiling the instruction into this file would put an FMA instruction in
// the baseline library (tools/check_isa_baseline.py).
#if !defined(__aarch64__) && !defined(__FMA__) && defined(__x86_64__) && \
    (defined(__clang__) || defined(__GNUC__))
#define STANLI_INTERP_RUNTIME_FMA 1
inline bool cpu_has_fma() {
  __builtin_cpu_init();
  return __builtin_cpu_supports("fma") && __builtin_cpu_supports("avx");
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

inline double unary_value(UnaryOp op, uint32_t aux, double x) {
  switch (op) {
    case UnaryOp::Neg:
      return -x;
    case UnaryOp::Exp:
      return std::exp(x);
    case UnaryOp::Log:
      return std::log(x);
    case UnaryOp::Log1p:
      return aux == kLog1pChecked ? stan::math::log1p(x) : std::log1p(x);
    case UnaryOp::Expm1:
      return std::expm1(x);
    case UnaryOp::Sin:
      return std::sin(x);
    case UnaryOp::Cos:
      return std::cos(x);
    case UnaryOp::Tan:
      return std::tan(x);
    case UnaryOp::Sqrt:
      return std::sqrt(x);
    case UnaryOp::Square:
      return x * x;
    case UnaryOp::Fabs:
      return std::fabs(x);
    case UnaryOp::Tanh:
      return std::tanh(x);
    case UnaryOp::Sinh:
      return std::sinh(x);
    case UnaryOp::Cosh:
      return std::cosh(x);
    case UnaryOp::Atan:
      return std::atan(x);
    case UnaryOp::Asin:
      return std::asin(x);
    case UnaryOp::Acos:
      return std::acos(x);
    case UnaryOp::Lgamma:
      return stan::math::lgamma(x);
    case UnaryOp::Erf:
      return std::erf(x);
    case UnaryOp::Erfc:
      return std::erfc(x);
    case UnaryOp::Floor:
      return std::floor(x);
    case UnaryOp::Ceil:
      return std::ceil(x);
    case UnaryOp::Trunc:
      return std::trunc(x);
    case UnaryOp::Round:
      return std::round(x);
    case UnaryOp::Inv:
      return 1.0 / x;
    case UnaryOp::InvLogit:
      return stan::math::inv_logit(x);
    case UnaryOp::Logit:
      return stan::math::logit(x);
    case UnaryOp::INeg:
      return (double)int_negate(to_int(x));
    case UnaryOp::Not:
      return x == 0.0 ? 1.0 : 0.0;
    case UnaryOp::Log1m:
      return special_value(STANLI_JIT_SPECIAL_LOG1M, x, 0.0, 0.0);
    case UnaryOp::IAbs: {
      const int v = to_int(x);
      return (double)(v < 0 ? -v : v);
    }
    case UnaryOp::Table:
      return table_value(aux, x);
    case UnaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad unary op");
}

// Where the graph has a table row for an op, the pullback is that row, so
// that StanLIR and the graph kernel agree bitwise (Inv, Expm1, Erf, Erfc,
// Atan, Asin and Acos group their arithmetic differently from the textbook
// form).
inline void unary_pullback(UnaryOp op, uint32_t aux, double x, double y,
                           double t, double& acc) {
  switch (op) {
    case UnaryOp::Neg:
      acc -= t;
      break;
    case UnaryOp::Exp:
      acc += t * y;
      break;
    case UnaryOp::Log:
      acc += t / x;
      break;
    case UnaryOp::Log1p:
      acc += t / (1.0 + x);
      break;
    case UnaryOp::Expm1:
      table_pullback(OP_EXPM1, x, y, t, acc);
      break;
    case UnaryOp::Sin:
      acc += t * std::cos(x);
      break;
    case UnaryOp::Cos:
      acc += t * -std::sin(x);
      break;
    case UnaryOp::Tan:
      acc += t * (1.0 + y * y);
      break;
    case UnaryOp::Sqrt:
      if (y != 0.0) acc += t / (2.0 * y);
      break;
    case UnaryOp::Square:
      acc += t * 2.0 * x;
      break;
    case UnaryOp::Fabs:
      fabs_rule(t, x, acc);
      break;
    case UnaryOp::Tanh: {
      const double ch = std::cosh(x);
      acc += t / (ch * ch);
      break;
    }
    case UnaryOp::Sinh:
      acc += t * std::cosh(x);
      break;
    case UnaryOp::Cosh:
      acc += t * std::sinh(x);
      break;
    case UnaryOp::Atan:
      table_pullback(OP_ATAN, x, y, t, acc);
      break;
    case UnaryOp::Asin:
      table_pullback(OP_ASIN, x, y, t, acc);
      break;
    case UnaryOp::Acos:
      table_pullback(OP_ACOS, x, y, t, acc);
      break;
    case UnaryOp::Lgamma:
      acc += t * stan::math::digamma(x);
      break;
    case UnaryOp::Erf:
      table_pullback(OP_ERF, x, y, t, acc);
      break;
    case UnaryOp::Erfc:
      table_pullback(OP_ERFC, x, y, t, acc);
      break;
    case UnaryOp::Inv:
      table_pullback(OP_INV, x, y, t, acc);
      break;
    case UnaryOp::Log1m: {
      double adj[3] = {acc, 0.0, 0.0};
      special_pullback(STANLI_JIT_SPECIAL_LOG1M, x, 0.0, 0.0, y, t, adj);
      acc = adj[0];
      break;
    }
    case UnaryOp::Table:
      table_pullback(aux, x, y, t, acc);
      break;
    case UnaryOp::InvLogit:
      acc += t * logistic_slope(x, y);
      break;
    case UnaryOp::Logit:
      acc += t / (x - x * x);
      break;
    default:
      break;
  }
}

inline double binary_value(BinaryOp op, double a, double b) {
  switch (op) {
    case BinaryOp::Add:
      return a + b;
    case BinaryOp::Sub:
      return a - b;
    case BinaryOp::Mul:
      return a * b;
    case BinaryOp::Div:
      return a / b;
    case BinaryOp::Pow:
      return std::pow(a, b);
    case BinaryOp::Fmax:
      if (std::isnan(a)) return b;
      if (std::isnan(b)) return a;
      if (a == b) return std::signbit(a) ? b : a;
      return a > b ? a : b;
    case BinaryOp::Fmin:
      if (std::isnan(a)) return b;
      if (std::isnan(b)) return a;
      if (a == b) return std::signbit(a) ? a : b;
      return a < b ? a : b;
    case BinaryOp::Atan2:
      return std::atan2(a, b);
    case BinaryOp::Hypot:
      return std::hypot(a, b);
    case BinaryOp::IAdd:
      return (double)int_arith(IntOp::Add, to_int(a), to_int(b));
    case BinaryOp::ISub:
      return (double)int_arith(IntOp::Sub, to_int(a), to_int(b));
    case BinaryOp::IMul:
      return (double)int_arith(IntOp::Mul, to_int(a), to_int(b));
    case BinaryOp::IDiv:
      return (double)int_arith(IntOp::Div, to_int(a), to_int(b));
    case BinaryOp::IMod:
      return (double)int_arith(IntOp::Mod, to_int(a), to_int(b));
    case BinaryOp::And:
      return (a != 0.0 && b != 0.0) ? 1.0 : 0.0;
    case BinaryOp::Or:
      return (a != 0.0 || b != 0.0) ? 1.0 : 0.0;
    case BinaryOp::TripCount:
      return (double)std::max<int64_t>(0, (int64_t)b - (int64_t)a + 1);
    case BinaryOp::LogSumExp:
      return special_value(STANLI_JIT_SPECIAL_LOG_SUM_EXP, a, b, 0.0);
    case BinaryOp::LogDiffExp:
      return special_value(STANLI_JIT_SPECIAL_LOG_DIFF_EXP, a, b, 0.0);
    case BinaryOp::MultiplyLog:
      return special_value(STANLI_JIT_SPECIAL_MULTIPLY_LOG, a, b, 0.0);
    case BinaryOp::Count_:
      break;
  }
  throw std::logic_error("StanLIR: bad binary op");
}

inline void binary_pullback(BinaryOp op, uint8_t law, double a, double b,
                            double y, double t, double& ca, double& cb) {
  switch (op) {
    case BinaryOp::Add:
      ca += t;
      cb += t;
      break;
    case BinaryOp::Sub:
      ca += t;
      cb -= t;
      break;
    case BinaryOp::Mul:
      ca += t * b;
      cb += t * a;
      break;
    case BinaryOp::Div: {
      double da, db;
      if (law == kDivSafeGrouping)
        div_partials(t, b, y, &da, &db);
      else
        div_partials_replay(t, a, b, &da, &db);
      ca += da;
      cb += db;
      break;
    }
    case BinaryOp::Pow:
      pow_rule(law, t, a, b, y, ca, cb);
      break;
    case BinaryOp::Fmax:
      extremum_rule(true, law, t, a, b, ca, cb);
      break;
    case BinaryOp::Fmin:
      extremum_rule(false, law, t, a, b, ca, cb);
      break;
    case BinaryOp::Atan2: {
      const double d = a * a + b * b;
      ca += t * b / d;
      cb += -t * a / d;
      break;
    }
    case BinaryOp::Hypot:
      ca += t * a / y;
      cb += t * b / y;
      break;
    case BinaryOp::LogSumExp:
    case BinaryOp::LogDiffExp:
    case BinaryOp::MultiplyLog: {
      const uint32_t id =
          op == BinaryOp::LogSumExp    ? STANLI_JIT_SPECIAL_LOG_SUM_EXP
          : op == BinaryOp::LogDiffExp ? STANLI_JIT_SPECIAL_LOG_DIFF_EXP
                                       : STANLI_JIT_SPECIAL_MULTIPLY_LOG;
      double adj[3] = {ca, cb, 0.0};
      special_pullback(id, a, b, 0.0, y, t, adj);
      ca = adj[0];
      cb = adj[1];
      break;
    }
    default:
      break;
  }
}

// The four above for an op known at compile time (the emitted kernels of
// runtime/stdlib): the same functions, inlined with their switch folded, so
// that a loop of them vectorizes; GCC stops inlining the full switch once a
// translation unit grows, so the cheap arithmetic ops dispatch by if constexpr.
#if defined(__GNUC__) && !defined(__clang__)
#define STANLI_FOLD_OP [[gnu::always_inline, gnu::flatten]]
#else
#define STANLI_FOLD_OP [[gnu::always_inline]]
#endif
template <UnaryOp op>
STANLI_FOLD_OP inline double unary_value_of(uint32_t aux, double x) {
  if constexpr (op == UnaryOp::Neg)
    return -x;
  else if constexpr (op == UnaryOp::Fabs)
    return std::fabs(x);
  else if constexpr (op == UnaryOp::Inv)
    return 1.0 / x;
  else if constexpr (op == UnaryOp::Square)
    return x * x;
  else
    return unary_value(op, aux, x);
}
template <UnaryOp op>
STANLI_FOLD_OP inline void unary_pullback_of(uint32_t aux, double x, double y,
                                             double t, double& acc) {
  if constexpr (op == UnaryOp::Neg)
    acc -= t;
  else if constexpr (op == UnaryOp::Exp)
    acc += t * y;
  else if constexpr (op == UnaryOp::Log)
    acc += t / x;
  else if constexpr (op == UnaryOp::Log1p)
    acc += t / (1.0 + x);
  else if constexpr (op == UnaryOp::Square)
    acc += t * 2.0 * x;
  else if constexpr (op == UnaryOp::Fabs)
    fabs_rule(t, x, acc);
  else
    unary_pullback(op, aux, x, y, t, acc);
}
template <BinaryOp op>
STANLI_FOLD_OP inline double binary_value_of(double a, double b) {
  if constexpr (op == BinaryOp::Add)
    return a + b;
  else if constexpr (op == BinaryOp::Sub)
    return a - b;
  else if constexpr (op == BinaryOp::Mul)
    return a * b;
  else if constexpr (op == BinaryOp::Div)
    return a / b;
  else if constexpr (op == BinaryOp::Fmax)
    return std::isnan(b) ? a
                         : ((a == 0.0 && b == 0.0) ? (std::signbit(a) ? b : a)
                                                   : (a > b ? a : b));
  else if constexpr (op == BinaryOp::Fmin)
    return std::isnan(b) ? a
                         : ((a == 0.0 && b == 0.0) ? (std::signbit(a) ? a : b)
                                                   : (a < b ? a : b));
  else
    return binary_value(op, a, b);
}
template <BinaryOp op>
STANLI_FOLD_OP inline void binary_pullback_of(uint8_t law, double a, double b,
                                              double y, double t, double& ca,
                                              double& cb) {
  if constexpr (op == BinaryOp::Add) {
    ca += t;
    cb += t;
  } else if constexpr (op == BinaryOp::Sub) {
    ca += t;
    cb -= t;
  } else if constexpr (op == BinaryOp::Mul) {
    ca += t * b;
    cb += t * a;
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
  } else {
    binary_pullback(op, law, a, b, y, t, ca, cb);
  }
}
#undef STANLI_FOLD_OP

}  // namespace ir
}  // namespace stanli

#endif
