// N_Vector operations for a solver whose vectors share one length, known when
// the solver is created (stanli/fixed_nvector.hpp).
//
// CVODES calls an N_Vector operation about 100 times per step for a system of
// a few states with forward sensitivities, on vectors of 1 to 3 elements.
// Most of such a call is outside the arithmetic: with the serial vector's
// fused and vector-array operations off (its default), each vector array
// becomes a loop of generic calls, and each loop sets up for a length read
// from the vector. use_fixed_length_ops turns the fused and vector-array
// operations on, and for 1 to 16 elements installs the serial vector compiled
// with that length as a constant (fixed_nvector_body.h). Both keep the serial
// vector's arithmetic, so the solver's results keep their bits.
#include <stanli/fixed_nvector.hpp>

#include <nvector/nvector_serial.h>

#include <cmath>
#include <cstdint>
#include <cstring>

extern "C" {
void stanli_fixed_nvector_install_1(N_Vector v);
void stanli_fixed_nvector_install_2(N_Vector v);
void stanli_fixed_nvector_install_3(N_Vector v);
void stanli_fixed_nvector_install_4(N_Vector v);
void stanli_fixed_nvector_install_5(N_Vector v);
void stanli_fixed_nvector_install_6(N_Vector v);
void stanli_fixed_nvector_install_7(N_Vector v);
void stanli_fixed_nvector_install_8(N_Vector v);
void stanli_fixed_nvector_install_9(N_Vector v);
void stanli_fixed_nvector_install_10(N_Vector v);
void stanli_fixed_nvector_install_11(N_Vector v);
void stanli_fixed_nvector_install_12(N_Vector v);
void stanli_fixed_nvector_install_13(N_Vector v);
void stanli_fixed_nvector_install_14(N_Vector v);
void stanli_fixed_nvector_install_15(N_Vector v);
void stanli_fixed_nvector_install_16(N_Vector v);
}

namespace stanli {
namespace {

inline bool is_disjoint(const realtype* a, const realtype* b,
                        sunindextype n) noexcept {
  const auto ua = reinterpret_cast<std::uintptr_t>(a);
  const auto ub = reinterpret_cast<std::uintptr_t>(b);
  const auto bytes = static_cast<std::uintptr_t>(n) * sizeof(realtype);
  return (ua + bytes <= ub) || (ub + bytes <= ua);
}

inline bool is_aligned_or_disjoint(const realtype* dst, const realtype* src,
                                   sunindextype n) noexcept {
  return dst == src || is_disjoint(dst, src, n);
}

#if defined(__clang__) || defined(__GNUC__)
using V2d = double __attribute__((vector_size(16)));

inline V2d load_v2d(const realtype* p) noexcept {
  V2d v;
  std::memcpy(&v, p, sizeof(V2d));
  return v;
}

inline void store_v2d(realtype* p, V2d v) noexcept {
  std::memcpy(p, &v, sizeof(V2d));
}

inline V2d splat_v2d(realtype x) noexcept { return V2d{x, x}; }
#else
using V2d = realtype;

inline V2d splat_v2d(realtype x) noexcept { return x; }
#endif

// Per-length VectorArray ops matching SUNDIALS' exact arithmetic without
// nvector_serial.c's per-vector alias-check cascades when compiled with large
// constant STANLI_FIXED_N. Uses 128-bit vector pairs (via memcpy for strict
// aliasing and alignment safety) so Clang/GCC do not scalar-unroll N=5..16
// before vectorization.
template <sunindextype N>
struct FixedVaOps {
  template <typename VFn, typename SFn>
  static inline void axpy(realtype* yd, const realtype* xd, VFn&& vfn,
                          SFn&& sfn) {
#if defined(__clang__) || defined(__GNUC__)
    if (is_aligned_or_disjoint(yd, xd, N)) {
      sunindextype j = 0;
      for (; j + 2 <= N; j += 2)
        store_v2d(yd + j, vfn(load_v2d(yd + j), load_v2d(xd + j)));
      for (; j < N; ++j) yd[j] = sfn(yd[j], xd[j]);
      return;
    }
#endif
    (void)vfn;
    for (sunindextype j = 0; j < N; ++j) yd[j] = sfn(yd[j], xd[j]);
  }

  template <typename VFn, typename SFn>
  static inline void binop(realtype* zd, const realtype* xd, const realtype* yd,
                           VFn&& vfn, SFn&& sfn) {
#if defined(__clang__) || defined(__GNUC__)
    if (is_aligned_or_disjoint(zd, xd, N) &&
        is_aligned_or_disjoint(zd, yd, N)) {
      sunindextype j = 0;
      for (; j + 2 <= N; j += 2)
        store_v2d(zd + j, vfn(load_v2d(xd + j), load_v2d(yd + j)));
      for (; j < N; ++j) zd[j] = sfn(xd[j], yd[j]);
      return;
    }
#endif
    (void)vfn;
    for (sunindextype j = 0; j < N; ++j) zd[j] = sfn(xd[j], yd[j]);
  }

  static int linearsum_va(int nvec, realtype a, N_Vector* X, realtype b,
                          N_Vector* Y, N_Vector* Z) {
    if (nvec < 1) return -1;
    if (b == 1.0 && Z == Y) {
      if (a == 1.0) {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(Y[i]), NV_DATA_S(X[i]),
              [](auto y, auto x) { return y + x; },
              [](realtype y, realtype x) { return y + x; });
      } else if (a == -1.0) {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(Y[i]), NV_DATA_S(X[i]),
              [](auto y, auto x) { return y - x; },
              [](realtype y, realtype x) { return y - x; });
      } else {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(Y[i]), NV_DATA_S(X[i]),
              [a](auto y, auto x) { return y + splat_v2d(a) * x; },
              [a](realtype y, realtype x) { return y + a * x; });
      }
      return 0;
    }
    if (a == 1.0 && Z == X) {
      if (b == 1.0) {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
              [](auto x, auto y) { return x + y; },
              [](realtype x, realtype y) { return x + y; });
      } else if (b == -1.0) {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
              [](auto x, auto y) { return x - y; },
              [](realtype x, realtype y) { return x - y; });
      } else {
        for (int i = 0; i < nvec; ++i)
          axpy(
              NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
              [b](auto x, auto y) { return x + splat_v2d(b) * y; },
              [b](realtype x, realtype y) { return x + b * y; });
      }
      return 0;
    }
    if (a == 1.0 && b == 1.0) {
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
            [](auto x, auto y) { return x + y; },
            [](realtype x, realtype y) { return x + y; });
      return 0;
    }
    if ((a == 1.0 && b == -1.0) || (a == -1.0 && b == 1.0)) {
      const bool test = (a == 1.0 && b == -1.0);
      N_Vector* V1 = test ? Y : X;
      N_Vector* V2 = test ? X : Y;
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(V2[i]), NV_DATA_S(V1[i]),
            [](auto v2, auto v1) { return v2 - v1; },
            [](realtype v2, realtype v1) { return v2 - v1; });
      return 0;
    }
    if (a == 1.0 || b == 1.0) {
      const bool test = (a == 1.0);
      const realtype c = test ? b : a;
      N_Vector* V1 = test ? Y : X;
      N_Vector* V2 = test ? X : Y;
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(V1[i]), NV_DATA_S(V2[i]),
            [c](auto v1, auto v2) { return v2 + splat_v2d(c) * v1; },
            [c](realtype v1, realtype v2) { return v2 + c * v1; });
      return 0;
    }
    if (a == -1.0 || b == -1.0) {
      const bool test = (a == -1.0);
      const realtype c = test ? b : a;
      N_Vector* V1 = test ? Y : X;
      N_Vector* V2 = test ? X : Y;
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(V1[i]), NV_DATA_S(V2[i]),
            [c](auto v1, auto v2) { return splat_v2d(c) * v1 - v2; },
            [c](realtype v1, realtype v2) { return c * v1 - v2; });
      return 0;
    }
    if (a == b) {
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
            [a](auto x, auto y) { return splat_v2d(a) * (x + y); },
            [a](realtype x, realtype y) { return a * (x + y); });
      return 0;
    }
    if (a == -b) {
      for (int i = 0; i < nvec; ++i)
        binop(
            NV_DATA_S(Z[i]), NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
            [a](auto x, auto y) { return splat_v2d(a) * (x - y); },
            [a](realtype x, realtype y) { return a * (x - y); });
      return 0;
    }
    for (int i = 0; i < nvec; ++i)
      binop(
          NV_DATA_S(Z[i]), NV_DATA_S(X[i]), NV_DATA_S(Y[i]),
          [a, b](auto x, auto y) {
            return splat_v2d(a) * x + splat_v2d(b) * y;
          },
          [a, b](realtype x, realtype y) { return a * x + b * y; });
    return 0;
  }

  static int scaleaddmulti_va(int nvec, int nsum, realtype* a, N_Vector* X,
                              N_Vector** Y, N_Vector** Z) {
    if (nvec < 1 || nsum < 1) return -1;
    if (Y == Z) {
      for (int i = 0; i < nvec; ++i) {
        const realtype* xd = NV_DATA_S(X[i]);
        for (int s = 0; s < nsum; ++s) {
          const realtype as = a[s];
          axpy(
              NV_DATA_S(Y[s][i]), xd,
              [as](auto y, auto x) { return y + splat_v2d(as) * x; },
              [as](realtype y, realtype x) { return y + as * x; });
        }
      }
      return 0;
    }
    for (int i = 0; i < nvec; ++i) {
      const realtype* xd = NV_DATA_S(X[i]);
      for (int s = 0; s < nsum; ++s) {
        const realtype as = a[s];
        binop(
            NV_DATA_S(Z[s][i]), xd, NV_DATA_S(Y[s][i]),
            [as](auto x, auto y) { return splat_v2d(as) * x + y; },
            [as](realtype x, realtype y) { return as * x + y; });
      }
    }
    return 0;
  }

  static int linearcomb_va(int nvec, int nsum, realtype* c, N_Vector** X,
                           N_Vector* Z) {
    if (nvec < 1 || nsum < 1) return -1;
    if (nsum == 2) return linearsum_va(nvec, c[0], X[0], c[1], X[1], Z);
    const realtype c0 = c[0];
    if (X[0] == Z) {
      if (c0 == 1.0) {
        for (int i = 0; i < nvec; ++i) {
          realtype* zd = NV_DATA_S(Z[i]);
          for (int s = 1; s < nsum; ++s) {
            const realtype cs = c[s];
            axpy(
                zd, NV_DATA_S(X[s][i]),
                [cs](auto z, auto x) { return z + splat_v2d(cs) * x; },
                [cs](realtype z, realtype x) { return z + cs * x; });
          }
        }
      } else {
        for (int i = 0; i < nvec; ++i) {
          realtype* zd = NV_DATA_S(Z[i]);
#if defined(__clang__) || defined(__GNUC__)
          const V2d vc0 = splat_v2d(c0);
          sunindextype k = 0;
          for (; k + 2 <= N; k += 2) store_v2d(zd + k, load_v2d(zd + k) * vc0);
          for (; k < N; ++k) zd[k] *= c0;
#else
          for (sunindextype k = 0; k < N; ++k) zd[k] *= c0;
#endif
          for (int s = 1; s < nsum; ++s) {
            const realtype cs = c[s];
            axpy(
                zd, NV_DATA_S(X[s][i]),
                [cs](auto z, auto x) { return z + splat_v2d(cs) * x; },
                [cs](realtype z, realtype x) { return z + cs * x; });
          }
        }
      }
      return 0;
    }
    for (int i = 0; i < nvec; ++i) {
      const realtype* x0 = NV_DATA_S(X[0][i]);
      realtype* zd = NV_DATA_S(Z[i]);
#if defined(__clang__) || defined(__GNUC__)
      if (is_aligned_or_disjoint(zd, x0, N)) {
        const V2d vc0 = splat_v2d(c0);
        sunindextype k = 0;
        for (; k + 2 <= N; k += 2) store_v2d(zd + k, vc0 * load_v2d(x0 + k));
        for (; k < N; ++k) zd[k] = c0 * x0[k];
      } else {
        for (sunindextype k = 0; k < N; ++k) zd[k] = c0 * x0[k];
      }
#else
      for (sunindextype k = 0; k < N; ++k) zd[k] = c0 * x0[k];
#endif
      for (int s = 1; s < nsum; ++s) {
        const realtype cs = c[s];
        axpy(
            zd, NV_DATA_S(X[s][i]),
            [cs](auto z, auto x) { return z + splat_v2d(cs) * x; },
            [cs](realtype z, realtype x) { return z + cs * x; });
      }
    }
    return 0;
  }

  static int wrmsnorm_va(int nvec, N_Vector* X, N_Vector* W, realtype* nrm) {
    if (nvec < 1) return -1;
    for (int i = 0; i < nvec; ++i) {
      const realtype* xd = NV_DATA_S(X[i]);
      const realtype* wd = NV_DATA_S(W[i]);
      realtype sum = 0.0;
      for (sunindextype k = 0; k < N; ++k) {
        const realtype prod = xd[k] * wd[k];
        sum += prod * prod;
      }
      nrm[i] = std::sqrt(sum / static_cast<realtype>(N));
    }
    return 0;
  }

  static void install(N_Vector v) {
    v->ops->nvlinearsumvectorarray = &linearsum_va;
    v->ops->nvscaleaddmultivectorarray = &scaleaddmulti_va;
    v->ops->nvlinearcombinationvectorarray = &linearcomb_va;
    v->ops->nvwrmsnormvectorarray = &wrmsnorm_va;
  }
};

}  // namespace

bool use_fixed_length_ops(N_Vector v) {
  if (v == nullptr || v->ops == nullptr ||
      N_VGetVectorID(v) != SUNDIALS_NVEC_SERIAL)
    return false;
  switch (NV_LENGTH_S(v)) {
    case 1:
      stanli_fixed_nvector_install_1(v);
      break;
    case 2:
      stanli_fixed_nvector_install_2(v);
      break;
    case 3:
      stanli_fixed_nvector_install_3(v);
      break;
    case 4:
      stanli_fixed_nvector_install_4(v);
      break;
    case 5:
      stanli_fixed_nvector_install_5(v);
      FixedVaOps<5>::install(v);
      break;
    case 6:
      stanli_fixed_nvector_install_6(v);
      FixedVaOps<6>::install(v);
      break;
    case 7:
      stanli_fixed_nvector_install_7(v);
      FixedVaOps<7>::install(v);
      break;
    case 8:
      stanli_fixed_nvector_install_8(v);
      FixedVaOps<8>::install(v);
      break;
    case 9:
      stanli_fixed_nvector_install_9(v);
      FixedVaOps<9>::install(v);
      break;
    case 10:
      stanli_fixed_nvector_install_10(v);
      FixedVaOps<10>::install(v);
      break;
    case 11:
      stanli_fixed_nvector_install_11(v);
      FixedVaOps<11>::install(v);
      break;
    case 12:
      stanli_fixed_nvector_install_12(v);
      FixedVaOps<12>::install(v);
      break;
    case 13:
      stanli_fixed_nvector_install_13(v);
      FixedVaOps<13>::install(v);
      break;
    case 14:
      stanli_fixed_nvector_install_14(v);
      FixedVaOps<14>::install(v);
      break;
    case 15:
      stanli_fixed_nvector_install_15(v);
      FixedVaOps<15>::install(v);
      break;
    case 16:
      stanli_fixed_nvector_install_16(v);
      FixedVaOps<16>::install(v);
      break;
    default:
      return N_VEnableFusedOps_Serial(v, SUNTRUE) == 0;
  }
  return v->ops->nvlinearsumvectorarray != nullptr;
}

}  // namespace stanli
