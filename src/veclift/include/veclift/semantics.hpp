// The scalar meaning of every veclift op, on raw lane bits. The
// interpreter and the constant folder both evaluate through these
// functions, so folding never changes a result. Free of undefined
// behavior: integer arithmetic goes through unsigned types and f64 to
// integer conversion checks its range first.
#ifndef VECLIFT_SEMANTICS_HPP
#define VECLIFT_SEMANTICS_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

#include "veclift/ir.hpp"

namespace veclift {
namespace sem {

inline double f64(uint64_t b) {
  double d;
  std::memcpy(&d, &b, 8);
  return d;
}
inline uint64_t bits(double d) {
  uint64_t b;
  std::memcpy(&b, &d, 8);
  return b;
}
// An i32 lane is kept sign-extended to 64 bits.
inline uint64_t i32(uint32_t v) { return (uint64_t)(int64_t)(int32_t)v; }

// The scalar type of one lane of t.
inline Type lane_type(Type t) {
  switch (t) {
    case Type::F64V:
      return Type::F64;
    case Type::I64V:
    case Type::MV:
      return Type::I64;
    default:
      return t;
  }
}

inline uint64_t f64_to_i64(uint64_t xb) {
  const double x = f64(xb);
  if (!(x >= -9223372036854775808.0 && x < 9223372036854775808.0))
    return 0x8000000000000000ull;
  return (uint64_t)(int64_t)x;
}
inline uint64_t f64_to_i32(uint64_t xb) {
  const double x = f64(xb);
  if (!(x > -2147483649.0 && x < 2147483648.0)) return i32(0x80000000u);
  return i32((uint32_t)(int32_t)x);
}
// Round half to even, independent of the current rounding mode: for
// |x| < 2^52, trunc(a) fits exactly in uint64_t and parity is u & 1.
// Keeping this a call-free leaf function also avoids a GCC 14 MinGW64 SEH
// prologue ICE (choose_baseaddr) when saving XMM registers across libm calls.
inline double round_even(double x) {
  const uint64_t xb = bits(x);
  const uint64_t sign = xb & (1ull << 63);
  const double a = f64(xb & ~(1ull << 63));
  if (!(a < 4503599627370496.0)) return x;  // NaN, infinities, integral
  const uint64_t u = (uint64_t)a;
  double r = (double)u;
  const double f = a - r;
  if (f > 0.5 || (f == 0.5 && (u & 1u) != 0)) r += 1.0;
  return f64((bits(r) & ~(1ull << 63)) | sign);
}

// Binary ops on one lane (t is a scalar type).
inline uint64_t binop(Op op, Type t, uint64_t a, uint64_t b) {
  if (t == Type::F64) {
    const double x = f64(a), y = f64(b);
    switch (op) {
      case Op::Add:
        return bits(x + y);
      case Op::Sub:
        return bits(x - y);
      case Op::Mul:
        return bits(x * y);
      case Op::Div:
        return bits(x / y);
      default:
        return 0;
    }
  }
  if (t == Type::I32) {
    const uint32_t x = (uint32_t)a, y = (uint32_t)b;
    switch (op) {
      case Op::Add:
        return i32(x + y);
      case Op::Sub:
        return i32(x - y);
      case Op::Mul:
        return i32(x * y);
      case Op::Div:
        if (y == 0) return 0;
        if (x == 0x80000000u && y == 0xFFFFFFFFu) return i32(x);
        return i32((uint32_t)((int32_t)x / (int32_t)y));
      case Op::And:
        return i32(x & y);
      case Op::Or:
        return i32(x | y);
      case Op::Xor:
        return i32(x ^ y);
      case Op::Shl:
        return i32(x << (y & 31));
      case Op::Lshr:
        return i32(x >> (y & 31));
      case Op::Ashr: {
        const uint32_t s = y & 31;
        const uint32_t r = x >> s;
        // sign fill without shifting a negative value
        return i32((x & 0x80000000u) && s ? (r | ~(0xFFFFFFFFu >> s)) : r);
      }
      default:
        return 0;
    }
  }
  // I64 (also lanes of i64v and mv)
  switch (op) {
    case Op::Add:
      return a + b;
    case Op::Sub:
      return a - b;
    case Op::Mul:
      return a * b;
    case Op::Div:
      if (b == 0) return 0;
      if (a == 0x8000000000000000ull && b == ~0ull) return a;
      return (uint64_t)((int64_t)a / (int64_t)b);
    case Op::And:
      return a & b;
    case Op::Or:
      return a | b;
    case Op::Xor:
      return a ^ b;
    case Op::Shl:
      return a << (b & 63);
    case Op::Lshr:
      return a >> (b & 63);
    case Op::Ashr: {
      const uint64_t s = b & 63;
      const uint64_t r = a >> s;
      return (a >> 63) && s ? (r | ~(~0ull >> s)) : r;
    }
    default:
      return 0;
  }
}

inline uint64_t unop(Op op, Type t, uint64_t a) {
  if (t == Type::F64) {
    const double x = f64(a);
    switch (op) {
      case Op::Neg:
        return a ^ 0x8000000000000000ull;
      case Op::Abs:
        return a & 0x7FFFFFFFFFFFFFFFull;
      case Op::Sqrt:
        return bits(std::sqrt(x));
      case Op::Floor:
        return bits(std::floor(x));
      case Op::Ceil:
        return bits(std::ceil(x));
      case Op::Trunc:
        return bits(std::trunc(x));
      case Op::Round:
        return bits(std::round(x));
      case Op::RoundEven:
        return bits(round_even(x));
      default:
        return 0;
    }
  }
  if (op == Op::Neg) return t == Type::I32 ? i32(0u - (uint32_t)a) : 0 - a;
  return 0;
}

inline uint64_t fma(FmaKind k, uint64_t a, uint64_t b, uint64_t c) {
  double x = f64(a), y = f64(b), z = f64(c);
  if (k == FmaKind::NegMulAdd || k == FmaKind::NegMulSub) x = -x;
  if (k == FmaKind::MulSub || k == FmaKind::NegMulSub) z = -z;
  return bits(std::fma(x, y, z));
}

inline bool cmp(Cond c, Type t, uint64_t a, uint64_t b) {
  if (t == Type::F64) {
    const double x = f64(a), y = f64(b);
    switch (c) {
      case Cond::Eq:
        return x == y;
      case Cond::Ne:
        return x != y;
      case Cond::Lt:
        return x < y;
      case Cond::Le:
        return x <= y;
      case Cond::Gt:
        return x > y;
      case Cond::Ge:
        return x >= y;
      case Cond::Ord:
        return x == x && y == y;
      case Cond::Uno:
        return x != x || y != y;
      default:
        return false;
    }
  }
  int64_t sx, sy;
  uint64_t ux, uy;
  if (t == Type::I32) {
    sx = (int32_t)(uint32_t)a;
    sy = (int32_t)(uint32_t)b;
    ux = (uint32_t)a;
    uy = (uint32_t)b;
  } else {
    sx = (int64_t)a;
    sy = (int64_t)b;
    ux = a;
    uy = b;
  }
  switch (c) {
    case Cond::Eq:
      return ux == uy;
    case Cond::Ne:
      return ux != uy;
    case Cond::Lt:
      return sx < sy;
    case Cond::Le:
      return sx <= sy;
    case Cond::Gt:
      return sx > sy;
    case Cond::Ge:
      return sx >= sy;
    case Cond::Ult:
      return ux < uy;
    case Cond::Ule:
      return ux <= uy;
    case Cond::Ugt:
      return ux > uy;
    case Cond::Uge:
      return ux >= uy;
    default:
      return false;
  }
}

// Conversions (one lane): Sext, Zext, Narrow, I32ToF64, I64ToF64,
// F64ToI32, F64ToI64, Bitcast.
inline uint64_t convert(Op op, uint64_t a) {
  switch (op) {
    case Op::Sext:
      return i32((uint32_t)a);
    case Op::Zext:
      return (uint32_t)a;
    case Op::Narrow:
      return i32((uint32_t)a);
    case Op::I32ToF64:
      return bits((double)(int32_t)(uint32_t)a);
    case Op::I64ToF64:
      return bits((double)(int64_t)a);
    case Op::F64ToI32:
      return f64_to_i32(a);
    case Op::F64ToI64:
      return f64_to_i64(a);
    default:
      return a;  // Bitcast
  }
}

}  // namespace sem
}  // namespace veclift

#endif
