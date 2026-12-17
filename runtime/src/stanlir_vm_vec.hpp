// The interpreter's loops over whole vectors: elementwise unary, binary and
// FMA ops, and the AdjAccum rules (unary, binary, FMA and the compensated
// FMA fold). Shared with the C++ JIT, which calls them so that both
// produce the same bits. Internal to the runtime.
#ifndef STANLI_STANLIR_VM_VEC_HPP
#define STANLI_STANLIR_VM_VEC_HPP

#include <stanli/block_math.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_semantics.hpp>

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
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::exp(xv[n]);
      break;
    case UnaryOp::Log:
#if defined(__wasm_simd128__)
      if (len >= 4) {
        stanli::block_math::block_log(xv, yv, (int)len);
        break;
      }
#endif
      for (uint32_t n = 0; n < len; ++n) yv[n] = std::log(xv[n]);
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

[[gnu::noinline]] inline void vm_vadd_disjoint(double* __restrict yv,
                                               const double* __restrict av,
                                               const double* __restrict bv,
                                               uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] + bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] + b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 + bv[n];
  } else {
    const double r = av[0] + bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] inline void vm_vadd_alias(double* yv, const double* av,
                                            const double* bv, uint32_t len,
                                            uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] + bv[n * sb];
}

[[gnu::noinline]] inline void vm_vsub_disjoint(double* __restrict yv,
                                               const double* __restrict av,
                                               const double* __restrict bv,
                                               uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] - bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] - b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 - bv[n];
  } else {
    const double r = av[0] - bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] inline void vm_vsub_alias(double* yv, const double* av,
                                            const double* bv, uint32_t len,
                                            uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] - bv[n * sb];
}

[[gnu::noinline]] inline void vm_vmul_disjoint(double* __restrict yv,
                                               const double* __restrict av,
                                               const double* __restrict bv,
                                               uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] * bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] * b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 * bv[n];
  } else {
    const double r = av[0] * bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] inline void vm_vmul_alias(double* yv, const double* av,
                                            const double* bv, uint32_t len,
                                            uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] * bv[n * sb];
}

[[gnu::noinline]] inline void vm_vdiv_disjoint(double* __restrict yv,
                                               const double* __restrict av,
                                               const double* __restrict bv,
                                               uint32_t len, uint8_t flags) {
  if (flags == 3) {
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] / bv[n];
  } else if (flags == 2) {
    const double b0 = bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = av[n] / b0;
  } else if (flags == 1) {
    const double a0 = av[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = a0 / bv[n];
  } else {
    const double r = av[0] / bv[0];
    for (uint32_t n = 0; n < len; ++n) yv[n] = r;
  }
}

[[gnu::noinline]] inline void vm_vdiv_alias(double* yv, const double* av,
                                            const double* bv, uint32_t len,
                                            uint8_t flags) {
  const uint32_t sa = (flags >> 1) & 1u, sb = flags & 1u;
  for (uint32_t n = 0; n < len; ++n) yv[n] = av[n * sa] / bv[n * sb];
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

[[gnu::noinline]] inline void vm_adj_fma_fold(const VmFmaFoldRule& r,
                                              const double* __restrict vals,
                                              double* __restrict adj) {
  const double* const sv = vals + r.vseed;
  const uint32_t len = r.len;
  const bool neg_p = (r.flags & 1u) != 0;
  const bool neg_c = (r.flags & 2u) != 0;

  if (r.ca != kNone) {
    const double* const bv = vals + r.vb;
    double* const c = adj + r.ca;
    double* const e = r.ea != kNone ? (adj + r.ea) : nullptr;
    if (r.sa == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * bv[n], e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * bv[n], e0);
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * b0, e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * b0, e0);
          }
        }
        e[0] = e0;
      } else {
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * bv[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * bv[n];
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * b0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * b0;
          }
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (r.sb) {
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * bv[n];
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        } else {
          const double b0 = bv[0];
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * b0;
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        }
      } else {
        if (r.sb) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * bv[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * bv[n];
          }
        } else {
          const double b0 = bv[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * b0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * b0;
          }
        }
      }
    }
  }

  if (r.cb != kNone) {
    const double* const av = vals + r.va;
    double* const c = adj + r.cb;
    double* const e = r.eb != kNone ? (adj + r.eb) : nullptr;
    if (r.sb == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * av[n], e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * av[n], e0);
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 + sv[n] * a0, e0);
          } else {
            for (uint32_t n = 0; n < len; ++n)
              fold_add(c0, -0.0 - sv[n] * a0, e0);
          }
        }
        e[0] = e0;
      } else {
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * av[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * av[n];
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n] * a0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n] * a0;
          }
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (r.sa) {
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * av[n];
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        } else {
          const double a0 = av[0];
          for (uint32_t n = 0; n < len; ++n) {
            const double p = sv[n] * a0;
            fold_add(c[n], neg_p ? -0.0 - p : -0.0 + p, e[n]);
          }
        }
      } else {
        if (r.sa) {
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * av[n];
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * av[n];
          }
        } else {
          const double a0 = av[0];
          if (!neg_p) {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n] * a0;
          } else {
            for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n] * a0;
          }
        }
      }
    }
  }

  if (r.cc != kNone) {
    double* const c = adj + r.cc;
    double* const e = r.ec != kNone ? (adj + r.ec) : nullptr;
    if (r.sc == 0) {
      double c0 = c[0];
      if (e) {
        double e0 = e[0];
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) fold_add(c0, -0.0 + sv[n], e0);
        } else {
          for (uint32_t n = 0; n < len; ++n) fold_add(c0, -0.0 - sv[n], e0);
        }
        e[0] = e0;
      } else {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) c0 += -0.0 + sv[n];
        } else {
          for (uint32_t n = 0; n < len; ++n) c0 += -0.0 - sv[n];
        }
      }
      c[0] = c0;
    } else {
      if (e) {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) fold_add(c[n], -0.0 + sv[n], e[n]);
        } else {
          for (uint32_t n = 0; n < len; ++n) fold_add(c[n], -0.0 - sv[n], e[n]);
        }
      } else {
        if (!neg_c) {
          for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 + sv[n];
        } else {
          for (uint32_t n = 0; n < len; ++n) c[n] += -0.0 - sv[n];
        }
      }
    }
  }
}

[[gnu::noinline]] inline void vm_adj_bin_gen(const VmBinRule& r,
                                             const double* __restrict vals,
                                             double* __restrict adj) {
  double* const ca = r.ca != kNone ? (adj + r.ca) : nullptr;
  double* const cb = r.cb != kNone ? (adj + r.cb) : nullptr;
  const double* const av = vals + r.va;
  const double* const bv = vals + r.vb;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const BinaryOp bop = (BinaryOp)r.bop;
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
          binary_pullback(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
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
          binary_pullback(bop, r.law, av[ia], bv[ib], yv[n], sv[n], ra, rb);
        }
        break;
    }
  }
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

[[gnu::noinline]] inline void vm_adj_unary_v(const VmUnaryVRule& r,
                                             const double* __restrict vals,
                                             double* __restrict adj) {
  double* const c = adj + r.c_dst;
  const double* const xv = vals + r.vx;
  const double* const yv = vals + r.vy;
  const double* const sv = vals + r.vseed;
  const UnaryOp uop = (UnaryOp)(r.op_aux & 0xFFFFu);
  const uint32_t uaux = r.op_aux >> 16;
  if (r.ow) {
    for (uint32_t n = 0; n < r.len; ++n) {
      double acc = 0.0;
      unary_pullback(uop, uaux, xv[n], yv[n], sv[n], acc);
      c[n] = acc;
    }
  } else {
    for (uint32_t n = 0; n < r.len; ++n)
      unary_pullback(uop, uaux, xv[n], yv[n], sv[n], c[n]);
  }
}

}  // namespace vmvec
}  // namespace ir
}  // namespace stanli

#endif
