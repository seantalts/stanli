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

#include <cmath>
#include <cstdint>

namespace stanli {
namespace ir {
namespace vmvec {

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
        for (uint32_t n = 0; n < r.len; ++n) {
          const uint32_t ia = n * r.sa, ib = n * r.sb;
          double& ra = ca ? ca[ia] : sink_a;
          double& rb = cb ? cb[ib] : sink_b;
          binary_pb<OP>(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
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
