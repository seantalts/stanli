// The interpreter's loops over whole vectors: elementwise unary, binary and
// FMA ops, and the AdjAccum rules (unary, binary, FMA and the compensated
// FMA fold). Shared with the C++ JIT, which calls them so that both
// produce the same bits. Internal to the runtime.
#ifndef STANLI_STANLIR_VM_VEC_HPP
#define STANLI_STANLIR_VM_VEC_HPP

#include <stanli/block_math.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_semantics.hpp>

#include "stanlir_block_prog.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace stanli {
namespace ir {
namespace vmvec {

// Must stay above jit_veclift's kMaxUnroll (16) so JIT and interpreter match
// bit for bit on small unrolled Pow ops.
inline constexpr int64_t kBlockPowMinLen = 16;

// Checked integer index into `size` elements.
inline int64_t checked_index_value(double raw, int64_t size) {
  if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw))
    throw std::domain_error("StanLIR: index is not an integer");
  const int64_t i = (int64_t)raw;
  if (i < 0 || i >= size)
    throw std::out_of_range(
        "index " + std::to_string(i + 1) +
        " out of range; expecting index to be between 1 and " +
        std::to_string(size));
  return i;
}

inline void fold_cell(double* c, double* e, double x) noexcept {
  if (e)
    fold_add(*c, x, *e);
  else
    *c += x;
}

inline void binary_pb_eval(BinaryOp bop, uint8_t law, double a, double b,
                           double y, double t, double& ta, double& tb) {
  switch (bop) {
    case BinaryOp::Add:
      ta += t;
      tb += t;
      break;
    case BinaryOp::Sub:
      ta += t;
      tb -= t;
      break;
    case BinaryOp::Mul:
      ta += t * b;
      tb += t * a;
      break;
    default:
      binary_pullback(bop, law, a, b, y, t, ta, tb);
      break;
  }
}

inline double log_mix_fast_scalar(double ti, double a, double b) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  if (ti > 0.0 && ti < 1.0) {
    const bool ag = a > b;
    const double mx = ag ? a : b;
    const double mn = ag ? b : a;
    if (mx > -kInf && mx < kInf && mn > -kInf) {
      const double d = mn - mx;
      const double p = ag ? ti : 1.0 - ti;
      if (d < -745.0) return mx + std::log(p);
      const double q = ag ? 1.0 - ti : ti;
      const double e = std::exp(d);
      const double arg = p + q * e;
      if (arg > 0.99)
        return mx + std::log1p(q * (d > -0.01 ? std::expm1(d) : (e - 1.0)));
      return mx + std::log(arg);
    }
  }
  return special_value(STANLI_JIT_SPECIAL_LOG_MIX, ti, a, b);
}

inline void log_mix_val_loop(double* y, const double* a, const double* b,
                             const double* c, int64_t len, int64_t sa,
                             int64_t sb, int64_t sc) {
  if (len >= 8 && (sa == 0 || sa == 1) && (sb == 0 || sb == 1) &&
      (sc == 0 || sc == 1) && (sa | sb | sc) != 0) {
    constexpr int64_t kChunk = 64;
    if (sa == 1 && sb == 1 && sc == 1) {
      for (int64_t off = 0; off < len; off += kChunk) {
        const int m = static_cast<int>(std::min(kChunk, len - off));
        stanli::block_math::block_log_mix(a + off, b + off, c + off, y + off,
                                          m);
        for (int i = 0; i < m; ++i) {
          if (!(y[off + i] == y[off + i]))
            y[off + i] = special_value(STANLI_JIT_SPECIAL_LOG_MIX, a[off + i],
                                       b[off + i], c[off + i]);
        }
      }
      return;
    }
    alignas(64) double ba[kChunk], bb[kChunk], bc[kChunk];
    alignas(64) double out[kChunk];
    for (int64_t off = 0; off < len; off += kChunk) {
      const int m = static_cast<int>(std::min(kChunk, len - off));
      const double* pa = a + off * sa;
      const double* pb = b + off * sb;
      const double* pc = c + off * sc;
      if (sa == 0) {
        std::fill_n(ba, m, a[0]);
        pa = ba;
      }
      if (sb == 0) {
        std::fill_n(bb, m, b[0]);
        pb = bb;
      }
      if (sc == 0) {
        std::fill_n(bc, m, c[0]);
        pc = bc;
      }
      stanli::block_math::block_log_mix(pa, pb, pc, out, m);
      for (int i = 0; i < m; ++i) {
        double r = out[i];
        if (!(r == r)) {
          const int64_t n = off + i;
          r = special_value(STANLI_JIT_SPECIAL_LOG_MIX, a[n * sa], b[n * sb],
                            c[n * sc]);
        }
        y[off + i] = r;
      }
    }
    return;
  }
  for (int64_t n = 0; n < len; ++n)
    y[n] = log_mix_fast_scalar(a[n * sa], b[n * sb], c[n * sc]);
}

inline void log_mix_pb_loop(const double* a, const double* b, const double* c,
                            const double* y, const double* seed, double* ca,
                            double* cb, double* cc, int64_t len, int64_t sa,
                            int64_t sb, int64_t sc, bool ow) {
  const double z = ow ? 0.0 : -0.0;
  for (int64_t n = 0; n < len; ++n) {
    const int64_t ia = n * sa, ib = n * sb, ic = n * sc;
    double d[3] = {z, z, z};
    special_pullback(STANLI_JIT_SPECIAL_LOG_MIX, a[ia], b[ib], c[ic], y[n],
                     seed[n], d);
    if (ow) {
      if (ca) ca[ia] = d[0];
      if (cb) cb[ib] = d[1];
      if (cc) cc[ic] = d[2];
    } else {
      if (ca) ca[ia] += d[0];
      if (cb) cb[ib] += d[1];
      if (cc) cc[ic] += d[2];
    }
  }
}

inline void log_mix_fold_loop(const double* a, const double* b, const double* c,
                              const double* seed, double* adj,
                              const int64_t cell[3], const int64_t comp[3],
                              int64_t len, int64_t sa, int64_t sb, int64_t sc) {
  for (int64_t n = 0; n < len; ++n) {
    const int64_t i[3] = {n * sa, n * sb, n * sc};
    double d[3] = {-0.0, -0.0, -0.0};
    log_mix_rule(seed[n], a[i[0]], b[i[1]], c[i[2]], d[0], d[1], d[2]);
    for (int k = 0; k < 3; ++k)
      if (cell[k] >= 0)
        fold_cell(adj + cell[k] + i[k],
                  comp[k] >= 0 ? adj + comp[k] + i[k] : nullptr, d[k]);
  }
}

inline void adj_unary_fold_loop(UnaryOp uop, uint32_t uaux, const double* xv,
                                const double* yv, const double* sv, double* c,
                                double* e, int64_t len, int64_t sa) {
  for (int64_t n = 0; n < len; ++n) {
    double t = -0.0;
    unary_pullback(uop, uaux, xv[n], yv[n], sv[n], t);
    const int64_t i = sa ? n : 0;
    fold_cell(c + i, e ? e + i : nullptr, t);
  }
}

inline void adj_binary_fold_loop(BinaryOp bop, uint8_t law, const double* av,
                                 const double* bv, const double* yv,
                                 const double* sv, double* ca, double* cb,
                                 double* ea, double* eb, int64_t len,
                                 int64_t sa, int64_t sb) {
  if (bop == BinaryOp::Mul) {
    for (int64_t n = 0; n < len; ++n) {
      const int64_t ia = n * sa, ib = n * sb;
      if (ca) fold_cell(ca + ia, ea ? ea + ia : nullptr, sv[n] * bv[ib]);
      if (cb) fold_cell(cb + ib, eb ? eb + ib : nullptr, sv[n] * av[ia]);
    }
    return;
  }
  for (int64_t n = 0; n < len; ++n) {
    const int64_t ia = n * sa, ib = n * sb;
    double ta = -0.0, tb = -0.0;
    binary_pb_eval(bop, law, av[ia], bv[ib], yv[n], sv[n], ta, tb);
    if (ca) fold_cell(ca + ia, ea ? ea + ia : nullptr, ta);
    if (cb) fold_cell(cb + ib, eb ? eb + ib : nullptr, tb);
  }
}

inline void insert_vec_apply(double* vals, int64_t x_off, int64_t y_off,
                             int64_t v_off, int64_t idx_off, int64_t size,
                             int64_t lv, int64_t n_idx, bool save_old,
                             TapeArena& tape) {
  if (lv != n_idx && lv != 1)
    throw std::invalid_argument("StanLIR: assignment size mismatch");
  const double* const idx = vals + idx_off;
  int64_t small[64];
  std::unique_ptr<int64_t[]> big;
  int64_t* at = small;
  if (n_idx > 64) {
    big = std::make_unique<int64_t[]>((size_t)n_idx);
    at = big.get();
  }
  for (int64_t k = 0; k < n_idx; ++k) at[k] = checked_index_value(idx[k], size);
  if (save_old) {
    tape.reserve_f64(tape.f64_top + n_idx);
    for (int64_t k = 0; k < n_idx; ++k)
      tape.f64[tape.f64_top + k] = vals[x_off + at[k]];
    tape.f64_top += n_idx;
  }
  if (y_off != x_off)
    std::memmove(vals + y_off, vals + x_off, (size_t)size * sizeof(double));
  const double* const vv = vals + v_off;
  double* const yv = vals + y_off;
  for (int64_t k = 0; k < n_idx; ++k) yv[at[k]] = vv[lv == 1 ? 0 : k];
}

template <class Pair>
inline void copy_parallel_pairs(double* vals, const Pair* pairs, size_t n,
                                double* buf) {
  size_t at = 0;
  for (size_t k = 0; k < n; ++k) {
    const size_t len = (size_t)pairs[k].len;
    std::memcpy(buf + at, vals + pairs[k].src, len * sizeof(double));
    at += len;
  }
  at = 0;
  for (size_t k = 0; k < n; ++k) {
    const size_t len = (size_t)pairs[k].len;
    std::memcpy(vals + pairs[k].dst, buf + at, len * sizeof(double));
    at += len;
  }
}

struct VmBinRule {
  uint32_t ca;  // adj offset or kNone
  uint32_t cb;  // adj offset or kNone
  uint32_t va;
  uint32_t vb;
  uint32_t vy;
  uint32_t vseed;
  uint32_t len;
  uint8_t bop;
  uint8_t law;
  uint8_t sa;  // 0 or 1
  uint8_t sb;  // 0 or 1
  uint8_t ow;
};

struct VmFmaRule {
  uint32_t ca;
  uint32_t cb;
  uint32_t cc;
  uint32_t va;
  uint32_t vb;
  uint32_t vseed;
  uint32_t len;
  uint8_t sa;
  uint8_t sb;
  uint8_t sc;
  uint8_t flags;  // bit 0: ow, bit 1: neg_p, bit 2: neg_c
};

struct VmFmaFoldRule {
  uint32_t ca, ea;  // cell & comp offset (kNone if inactive / no comp)
  uint32_t cb, eb;
  uint32_t cc, ec;
  uint32_t va, vb, vseed;
  uint32_t len;
  uint8_t sa, sb, sc;
  uint8_t flags;  // bit 0: neg_p, bit 1: neg_c
};

struct VmUnaryVRule {
  uint32_t c_dst;
  uint32_t vx;
  uint32_t vy;
  uint32_t vseed;
  uint32_t len;
  uint32_t op_aux;
  uint8_t ow;
};

[[gnu::noinline]] inline void vm_vunary_disjoint(double* __restrict yv,
                                                 const double* __restrict xv,
                                                 uint32_t len, UnaryOp uop,
                                                 uint32_t uaux) {
  switch (uop) {
    case UnaryOp::Neg:
      for (uint32_t n = 0; n < len; ++n) yv[n] = -xv[n];
      break;
    case UnaryOp::Exp:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::block_math::block_exp(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n)
        yv[n] = unary_value_of<UnaryOp::Exp>(0, xv[n]);
      break;
    case UnaryOp::Log:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::block_math::block_log(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n)
        yv[n] = unary_value_of<UnaryOp::Log>(0, xv[n]);
      break;
    case UnaryOp::InvLogit:
      if (len >= 4) {
        stanli::block_math::block_inv_logit(xv, yv, (int)len);
        break;
      }
      for (uint32_t n = 0; n < len; ++n) yv[n] = stan::math::inv_logit(xv[n]);
      break;
    case UnaryOp::Log1pExp:
      if (len >= 4) {
        stanli::block_math::block_log1p_exp(xv, yv, (int)len);
        break;
      }
      for (uint32_t n = 0; n < len; ++n) yv[n] = stan::math::log1p_exp(xv[n]);
      break;
    case UnaryOp::Sqrt:
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::sqrt(xv[n]);
      break;
    case UnaryOp::Square:
      for (uint32_t n = 0; n < len; ++n) yv[n] = xv[n] * xv[n];
      break;
    case UnaryOp::Inv:
      for (uint32_t n = 0; n < len; ++n) yv[n] = 1.0 / xv[n];
      break;
    default:
      for (uint32_t n = 0; n < len; ++n) yv[n] = unary_value(uop, uaux, xv[n]);
      break;
  }
}

[[gnu::noinline]] inline void vm_vunary_alias(double* yv, const double* xv,
                                              uint32_t len, UnaryOp uop,
                                              uint32_t uaux) {
  for (uint32_t n = 0; n < len; ++n) yv[n] = unary_value(uop, uaux, xv[n]);
}

// y = a OP b over len elements for OP one of Add, Sub, Mul and Div. Bit 1
// of strides is a's stride and bit 0 is b's (0: a broadcast scalar).
template <BinaryOp OP>
[[gnu::always_inline]] inline double vbin_apply(double a, double b) {
  if constexpr (OP == BinaryOp::Add) {
    return a + b;
  } else if constexpr (OP == BinaryOp::Sub) {
    return a - b;
  } else if constexpr (OP == BinaryOp::Mul) {
    return a * b;
  } else {
    static_assert(OP == BinaryOp::Div, "Add, Sub, Mul or Div");
    return a / b;
  }
}

template <BinaryOp OP>
[[gnu::noinline]] void vm_vbin_disjoint(double* __restrict yv,
                                        const double* __restrict av,
                                        const double* __restrict bv,
                                        uint32_t len, uint8_t strides) {
  if (strides == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = vbin_apply<OP>(av[n], bv[n]);
  } else if (strides == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = vbin_apply<OP>(av[n], b0);
  } else if (strides == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = vbin_apply<OP>(a0, bv[n]);
  } else {
    const double r = vbin_apply<OP>(av[0], bv[0]);
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

// The same where y may overlap a or b.
template <BinaryOp OP>
[[gnu::noinline]] void vm_vbin_alias(double* yv, const double* av,
                                     const double* bv, uint32_t len,
                                     uint8_t strides) {
  const uint32_t sa = (strides >> 1) & 1u, sb = strides & 1u;
  for (uint32_t n = 0; n < len; ++n)
    yv[n] = vbin_apply<OP>(av[n * sa], bv[n * sb]);
}

// Elementwise binary vector dispatch shared by the interpreter and JIT helper.
[[gnu::always_inline]] inline void velem_bin_dispatch(
    double* yv, const double* av, const double* bv, uint32_t len, BinaryOp bop,
    uint8_t strides, bool alias) {
  auto call = [&](auto op) __attribute__((always_inline)) {
    constexpr BinaryOp OP = decltype(op)::value;
    if (alias)
      vm_vbin_alias<OP>(yv, av, bv, len, strides);
    else
      vm_vbin_disjoint<OP>(yv, av, bv, len, strides);
  };
  switch (bop) {
    case BinaryOp::Add:
      call(std::integral_constant<BinaryOp, BinaryOp::Add>{});
      return;
    case BinaryOp::Sub:
      call(std::integral_constant<BinaryOp, BinaryOp::Sub>{});
      return;
    case BinaryOp::Mul:
      call(std::integral_constant<BinaryOp, BinaryOp::Mul>{});
      return;
    case BinaryOp::Div:
      call(std::integral_constant<BinaryOp, BinaryOp::Div>{});
      return;
    default: {
      const uint32_t sa = (strides >> 1) & 1u, sb = strides & 1u;
      if (bop == BinaryOp::Pow && sa == 1 && sb == 1 &&
          len > (uint32_t)kBlockPowMinLen &&
          len <= static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        block_math::block_pow(av, bv, yv, static_cast<int>(len));
        return;
      }
      for (uint32_t n = 0; n < len; ++n)
        yv[n] = binary_value(bop, av[n * sa], bv[n * sb]);
      return;
    }
  }
}

[[gnu::noinline]] inline void vm_vfma_disjoint(double* __restrict yv,
                                               const double* __restrict ap,
                                               const double* __restrict bp,
                                               const double* __restrict cp,
                                               uint32_t len, uint8_t flags,
                                               uint16_t strides) {
  const bool contracted = (flags & kFmaContracted) != 0;
  const bool neg_p = contracted && (flags & kFmaNegProduct);
  const bool neg_c = contracted && (flags & kFmaNegAddend);
  if (contracted && !neg_p && !neg_c) {
    switch (strides) {
      case 0b011: {
        const double a0 = ap[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(a0, bp[n], cp[n]);
        return;
      }
      case 0b010: {
        const double a0 = ap[0], c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(a0, bp[n], c0);
        return;
      }
      case 0b101: {
        const double b0 = bp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], b0, cp[n]);
        return;
      }
      case 0b100: {
        const double b0 = bp[0], c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], b0, c0);
        return;
      }
      case 0b111: {
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], bp[n], cp[n]);
        return;
      }
      case 0b110: {
        const double c0 = cp[0];
        for (uint32_t n = 0; n < len; ++n)
          yv[n] = contracted_fma(ap[n], bp[n], c0);
        return;
      }
      default:
        break;
    }
  }
  const uint32_t sa = (strides >> 2) & 1u, sb = (strides >> 1) & 1u,
                 sc = strides & 1u;
  for (uint32_t n = 0; n < len; ++n) {
    double av = ap[n * sa], bv = bp[n * sb], cv = cp[n * sc];
    if (neg_p) av = -av;
    if (neg_c) cv = -cv;
    yv[n] = contracted ? contracted_fma(av, bv, cv) : std::fma(av, bv, cv);
  }
}

[[gnu::noinline]] inline void vm_vfma_alias(double* yv, const double* ap,
                                            const double* bp, const double* cp,
                                            uint32_t len, uint8_t flags,
                                            uint16_t strides) {
  const bool contracted = (flags & kFmaContracted) != 0;
  const bool neg_p = contracted && (flags & kFmaNegProduct);
  const bool neg_c = contracted && (flags & kFmaNegAddend);
  const uint32_t sa = (strides >> 2) & 1u, sb = (strides >> 1) & 1u,
                 sc = strides & 1u;
  for (uint32_t n = 0; n < len; ++n) {
    double av = ap[n * sa], bv = bp[n * sb], cv = cp[n * sc];
    if (neg_p) av = -av;
    if (neg_c) cv = -cv;
    yv[n] = contracted ? contracted_fma(av, bv, cv) : std::fma(av, bv, cv);
  }
}

// Signed-zero / negation term for an FMA pullback: z - p when neg, z + p
// otherwise (z is 0.0 for overwriting rules, -0.0 for accumulating rules).
[[gnu::always_inline]] inline double fma_pb_term(double z, double p,
                                                 bool neg) noexcept {
  return neg ? z - p : z + p;
}

// Single-element FMA pullback in canonical (a, b, c) update order, shared by
// ColdCtx::exec_adj_accum and vm_adj_fma_fold_alias.
template <typename PutA, typename PutB, typename PutC>
[[gnu::always_inline]] inline void fma_pb_elem(double a, double b, double seed,
                                               double z, bool neg_p, bool neg_c,
                                               PutA&& put_a, PutB&& put_b,
                                               PutC&& put_c) {
  const double pa = seed * b, pb = seed * a;
  put_a(fma_pb_term(z, pa, neg_p));
  put_b(fma_pb_term(z, pb, neg_p));
  put_c(fma_pb_term(z, seed, neg_c));
}

// One operand of vm_adj_fma_fold: adds -0.0 + prod(n) (or -0.0 - prod(n)
// when kNeg) into the cell c, compensated into e when e is non-null. A
// cell of one element (c_vec false) takes every term.
template <bool kNeg, typename Prod>
[[gnu::always_inline]] inline void fma_fold_loops(double* __restrict c,
                                                  double* __restrict e,
                                                  bool c_vec, uint32_t len,
                                                  Prod prod) {
  const auto term = [](double p) __attribute__((always_inline)) {
    return fma_pb_term(-0.0, p, kNeg);
  };
  if (!c_vec) {
    double c0 = c[0];
    if (e) {
      double e0 = e[0];
      for (uint32_t n = 0; n < len; ++n) fold_add(c0, term(prod(n)), e0);
      e[0] = e0;
    } else {
      for (uint32_t n = 0; n < len; ++n) c0 += term(prod(n));
    }
    c[0] = c0;
  } else if (e) {
    for (uint32_t n = 0; n < len; ++n) fold_add(c[n], term(prod(n)), e[n]);
  } else {
    for (uint32_t n = 0; n < len; ++n) c[n] += term(prod(n));
  }
}

// prod(n) = seed[n] * f[n * f_stride], or seed[n] when f is null (the
// addend's operand).
[[gnu::always_inline]] inline void fma_fold_side(
    double* c, double* e, bool c_vec, const double* __restrict sv,
    const double* __restrict f, bool f_vec, uint32_t len, bool neg) {
  const auto run = [&](auto prod) __attribute__((always_inline)) {
    if (neg)
      fma_fold_loops<true>(c, e, c_vec, len, prod);
    else
      fma_fold_loops<false>(c, e, c_vec, len, prod);
  };
  if (!f) {
    run([sv](uint32_t n) __attribute__((always_inline)) { return sv[n]; });
  } else if (f_vec) {
    run([sv, f](uint32_t n)
            __attribute__((always_inline)) { return sv[n] * f[n]; });
  } else {
    const double f0 = f[0];
    run([sv, f0](uint32_t n)
            __attribute__((always_inline)) { return sv[n] * f0; });
  }
}

[[gnu::noinline]] inline void vm_adj_fma_fold(const VmFmaFoldRule& r,
                                              const double* __restrict vals,
                                              double* __restrict adj) {
  const double* const sv = vals + r.vseed;
  const bool neg_p = (r.flags & 1u) != 0;
  const bool neg_c = (r.flags & 2u) != 0;
  const auto comp = [adj](uint32_t off) {
    return off != kNone ? adj + off : nullptr;
  };
  if (r.ca != kNone)
    fma_fold_side(adj + r.ca, comp(r.ea), r.sa, sv, vals + r.vb, r.sb, r.len,
                  neg_p);
  if (r.cb != kNone)
    fma_fold_side(adj + r.cb, comp(r.eb), r.sb, sv, vals + r.va, r.sa, r.len,
                  neg_p);
  if (r.cc != kNone)
    fma_fold_side(adj + r.cc, comp(r.ec), r.sc, sv, nullptr, false, r.len,
                  neg_c);
}

// Compensated FMA pullback when operand cells may alias: walks element by
// element in canonical (a, b, c) update order via fma_pb_elem.
[[gnu::noinline]] inline void vm_adj_fma_fold_alias(
    const VmFmaFoldRule& r, const double* __restrict vals, double* adj) {
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const sv = vals + r.vseed;
  const bool neg_p = (r.flags & 1u) != 0;
  const bool neg_c = (r.flags & 2u) != 0;
  const auto cell = [adj](uint32_t off) {
    return off != kNone ? adj + off : nullptr;
  };
  double* const ca = cell(r.ca);
  double* const cb = cell(r.cb);
  double* const cc = cell(r.cc);
  double* const ea = cell(r.ea);
  double* const eb = cell(r.eb);
  double* const ec = cell(r.ec);
  const auto fold_at = [](double* c, double* e, uint32_t i, double x) {
    if (!c) return;
    if (e)
      fold_add(c[i], x, e[i]);
    else
      c[i] += x;
  };
  for (uint32_t n = 0; n < r.len; ++n) {
    const uint32_t ia = n * r.sa, ib = n * r.sb, ic = n * r.sc;
    fma_pb_elem(
        av[ia], bv[ib], sv[n], -0.0, neg_p, neg_c,
        [&](double x) { fold_at(ca, ea, ia, x); },
        [&](double x) { fold_at(cb, eb, ib, x); },
        [&](double x) { fold_at(cc, ec, ic, x); });
  }
}

// OP of the pullback helpers below: a UnaryOp or BinaryOp fixed at compile
// time, or kAnyOp for the op that the rule holds.
inline constexpr int kAnyOp = -1;

template <int OP>
[[gnu::always_inline]] inline void unary_pb(uint32_t op_aux, double x, double y,
                                            double t, double& acc) {
  if constexpr (OP == kAnyOp)
    unary_pullback((UnaryOp)(op_aux & 0xFFFFu), op_aux >> 16, x, y, t, acc);
  else
    unary_pullback_of<(UnaryOp)OP>(op_aux >> 16, x, y, t, acc);
}

template <int OP>
[[gnu::always_inline]] inline void binary_pb(BinaryOp bop, uint8_t law,
                                             double a, double b, double y,
                                             double t, double& ra, double& rb) {
  if constexpr (OP == kAnyOp)
    binary_pullback(bop, law, a, b, y, t, ra, rb);
  else
    binary_pullback_of<(BinaryOp)OP>(law, a, b, y, t, ra, rb);
}

template <int OP>
[[gnu::always_inline]] inline void adj_bin_v(const VmBinRule& r,
                                             const double* __restrict vals,
                                             double* __restrict adj) {
  double* const ca = r.ca != kNone ? (adj + r.ca) : nullptr;
  double* const cb = r.cb != kNone ? (adj + r.cb) : nullptr;
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const BinaryOp bop = OP == kAnyOp ? (BinaryOp)r.bop : (BinaryOp)OP;
  if (r.ow) {
    for (uint32_t n = 0; n < r.len; ++n) {
      const uint32_t ia = n * r.sa, ib = n * r.sb;
      double ra = 0.0, rb = 0.0;
      switch (bop) {
        case BinaryOp::Add:
          ra = sv[n];
          rb = sv[n];
          break;
        case BinaryOp::Sub:
          ra = sv[n];
          rb = -sv[n];
          break;
        case BinaryOp::Mul:
          ra = sv[n] * bv[ib];
          rb = sv[n] * av[ia];
          break;
        default:
          binary_pb<OP>(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
          break;
      }
      if (ca) ca[ia] = ra;
      if (cb) cb[ib] = rb;
    }
  } else {
    double sink_a = 0.0, sink_b = 0.0;
    switch (bop) {
      case BinaryOp::Add:
        for (uint32_t n = 0; n < r.len; ++n) {
          if (ca) ca[n * r.sa] += sv[n];
          if (cb) cb[n * r.sb] += sv[n];
        }
        break;
      case BinaryOp::Sub:
        for (uint32_t n = 0; n < r.len; ++n) {
          if (ca) ca[n * r.sa] += sv[n];
          if (cb) cb[n * r.sb] -= sv[n];
        }
        break;
      case BinaryOp::Mul:
        for (uint32_t n = 0; n < r.len; ++n) {
          const uint32_t ia = n * r.sa, ib = n * r.sb;
          if (ca) ca[ia] += sv[n] * bv[ib];
          if (cb) cb[ib] += sv[n] * av[ia];
        }
        break;
      default:
        // Match reverse loop order when accumulating Pow into an active scalar
        // cell so cancelling extreme terms do not overflow prematurely.
        if (bop == BinaryOp::Pow && ((ca && !r.sa) || (cb && !r.sb))) {
          for (uint32_t n = r.len; n-- > 0;) {
            const uint32_t ia = n * r.sa, ib = n * r.sb;
            double& ra = ca ? ca[ia] : sink_a;
            double& rb = cb ? cb[ib] : sink_b;
            binary_pb<OP>(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
          }
        } else {
          for (uint32_t n = 0; n < r.len; ++n) {
            const uint32_t ia = n * r.sa, ib = n * r.sb;
            double& ra = ca ? ca[ia] : sink_a;
            double& rb = cb ? cb[ib] : sink_b;
            binary_pb<OP>(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
          }
        }
        break;
    }
  }
}

[[gnu::noinline]] inline void vm_adj_bin_gen(const VmBinRule& r,
                                             const double* __restrict vals,
                                             double* __restrict adj) {
  adj_bin_v<kAnyOp>(r, vals, adj);
}

[[gnu::noinline]] inline void vm_adj_fma_rule(const VmFmaRule& r,
                                              const double* __restrict vals,
                                              double* __restrict adj) {
  double* const ca = r.ca != kNone ? (adj + r.ca) : nullptr;
  double* const cb = r.cb != kNone ? (adj + r.cb) : nullptr;
  double* const cc = r.cc != kNone ? (adj + r.cc) : nullptr;
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const sv = vals + r.vseed;
  const bool ow = (r.flags & 1u) != 0;
  const bool neg_p = (r.flags & 2u) != 0;
  const bool neg_c = (r.flags & 4u) != 0;
  for (uint32_t n = 0; n < r.len; ++n) {
    const double t = sv[n];
    const uint32_t ia = n * r.sa, ib = n * r.sb, ic = n * r.sc;
    if (ow) {
      if (neg_p) {
        if (ca) ca[ia] = -(t * bv[ib]);
        if (cb) cb[ib] = -(t * av[ia]);
      } else {
        if (ca) ca[ia] = t * bv[ib];
        if (cb) cb[ib] = t * av[ia];
      }
      if (cc) cc[ic] = neg_c ? -t : t;
    } else {
      if (neg_p) {
        if (ca) ca[ia] -= t * bv[ib];
        if (cb) cb[ib] -= t * av[ia];
      } else {
        if (ca) ca[ia] += t * bv[ib];
        if (cb) cb[ib] += t * av[ia];
      }
      if (cc) {
        if (neg_c)
          cc[ic] -= t;
        else
          cc[ic] += t;
      }
    }
  }
}

template <int OP>
[[gnu::always_inline]] inline void adj_unary_v(const VmUnaryVRule& r,
                                               const double* __restrict vals,
                                               double* __restrict adj) {
  double* const c = adj + r.c_dst;
  const double* const xv = vals + r.vx;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const UnaryOp uop =
      OP == kAnyOp ? (UnaryOp)(r.op_aux & 0xFFFFu) : (UnaryOp)OP;
  if (uop == UnaryOp::Log1pExp) {
    // The pullback is seed * inv_logit(x). block_inv_logit computes each
    // lane with the same inv_logit_lane (and Stan Math's inv_logit past
    // |x| > 700) that the scalar rule uses, so the bits are the same.
    double g[64];
    for (size_t n0 = 0; n0 < r.len; n0 += 64) {
      const uint32_t k = (uint32_t)(r.len - n0 < 64 ? r.len - n0 : 64);
      block_math::block_inv_logit(xv + n0, g, (int)k);
      if (r.ow) {
        for (uint32_t i = 0; i < k; ++i) {
          double acc = 0.0;
          acc += sv[n0 + i] * g[i];
          c[n0 + i] = acc;
        }
      } else {
        for (uint32_t i = 0; i < k; ++i) c[n0 + i] += sv[n0 + i] * g[i];
      }
    }
    return;
  }
  if (r.ow) {
    for (uint32_t n = 0; n < r.len; ++n) {
      double acc = 0.0;
      unary_pb<OP>(r.op_aux, xv[n], yv[n], sv[n], acc);
      c[n] = acc;
    }
  } else {
    for (uint32_t n = 0; n < r.len; ++n)
      unary_pb<OP>(r.op_aux, xv[n], yv[n], sv[n], c[n]);
  }
}

[[gnu::noinline]] inline void vm_adj_unary_v(const VmUnaryVRule& r,
                                             const double* __restrict vals,
                                             double* __restrict adj) {
  adj_unary_v<kAnyOp>(r, vals, adj);
}

}  // namespace vmvec
}  // namespace ir
}  // namespace stanli

#endif
