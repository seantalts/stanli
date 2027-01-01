// The fixed-length N_Vector operations (stanli/fixed_nvector.hpp) against the
// serial vector's own, on random data, with the aliasing that CVODES uses
// (z == x, z == y, Z == Y): the same bits.
#include "expect.hpp"

#include <stanli/fixed_nvector.hpp>

#include <nvector/nvector_serial.h>
#include <sundials/sundials_context.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

struct Rng {
  uint64_t s = 7;
  double operator()() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return ((double)(s >> 11) * 0x1.0p-53 - 0.5) * 8;
  }
};

// Two families of vectors of length n with the same contents: `ref` keeps the
// serial operations, `fix` takes the fixed-length ones.
struct Pair {
  SUNContext ctx = nullptr;
  N_Vector ref0 = nullptr, fix0 = nullptr;
  std::vector<N_Vector> ref, fix;
  Pair(sunindextype n, int count, Rng& rng) {
    SUNContext_Create(nullptr, &ctx);
    ref0 = N_VNew_Serial(n, ctx);
    fix0 = N_VNew_Serial(n, ctx);
    use_ok = stanli::use_fixed_length_ops(fix0);
    for (int k = 0; k < count; ++k) {
      ref.push_back(N_VClone(ref0));
      fix.push_back(N_VClone(fix0));
      for (sunindextype i = 0; i < n; ++i)
        NV_Ith_S(ref[k], i) = NV_Ith_S(fix[k], i) = rng();
    }
  }
  ~Pair() {
    for (N_Vector v : ref) N_VDestroy(v);
    for (N_Vector v : fix) N_VDestroy(v);
    N_VDestroy(ref0);
    N_VDestroy(fix0);
    SUNContext_Free(&ctx);
  }
  bool use_ok = false;
  void sync() {
    for (size_t k = 0; k < ref.size(); ++k)
      for (sunindextype i = 0; i < N_VGetLength(ref[k]); ++i)
        NV_Ith_S(fix[k], i) = NV_Ith_S(ref[k], i);
  }
  void compare(const std::string& what) const {
    for (size_t k = 0; k < ref.size(); ++k)
      for (sunindextype i = 0; i < N_VGetLength(ref[k]); ++i)
        expect_eq(
            what + " v" + std::to_string(k) + "[" + std::to_string(i) + "]",
            NV_Ith_S(fix[k], i), NV_Ith_S(ref[k], i));
  }
};

void check_length(sunindextype n) {
  Rng rng;
  const std::string tag = "n=" + std::to_string(n) + " ";
  Pair p(n, 8, rng);
  expect_true(tag + "installed", p.use_ok);
  expect_true(tag + "fused vector arrays on",
              p.fix0->ops->nvlinearsumvectorarray != nullptr &&
                  p.fix[0]->ops->nvlinearsumvectorarray != nullptr &&
                  p.ref[0]->ops->nvlinearsumvectorarray == nullptr);
  if (n <= 16)
    expect_true(tag + "fixed-length copy",
                p.fix0->ops->nvlinearsum != N_VLinearSum_Serial &&
                    p.fix[0]->ops->nvlinearsum != N_VLinearSum_Serial);
  // Each operation runs on equal inputs: compare, then copy the serial
  // results over, so that one rounding difference does not carry on.
  int step = 0;
  auto both = [&](auto&& op) {
    op(p.ref);
    op(p.fix);
    p.compare(tag + "step " + std::to_string(step++));
    p.sync();
  };
  // N_VLinearSum: general, axpy into y, into x, a == b == 1, differences.
  for (double a : {1.0, -1.0, 0.37}) {
    for (double b : {1.0, -1.0, -2.5}) {
      both([&](auto& v) { N_VLinearSum(a, v[0], b, v[1], v[2]); });
      both([&](auto& v) { N_VLinearSum(a, v[0], b, v[1], v[1]); });
      both([&](auto& v) { N_VLinearSum(a, v[0], b, v[1], v[0]); });
    }
  }
  p.compare(tag + "linearsum");
  both([&](auto& v) { N_VScale(1.75, v[3], v[4]); });
  both([&](auto& v) { N_VScale(-1.0, v[3], v[3]); });
  both([&](auto& v) { N_VScale(1.0, v[3], v[5]); });
  both([&](auto& v) { N_VAbs(v[4], v[6]); });
  both([&](auto& v) { N_VInv(v[6], v[7]); });
  both([&](auto& v) { N_VAddConst(v[7], 0.25, v[6]); });
  both([&](auto& v) { N_VConst(3.0, v[5]); });
  p.compare(tag + "elementwise");
  double c[4] = {1.0, -0.5, 2.25, 0.125};
  both([&](auto& v) {
    N_Vector X[4] = {v[0], v[1], v[2], v[3]};
    N_VLinearCombination(4, c, X, v[4]);
    N_Vector Y[4] = {v[4], v[1], v[2], v[3]};
    N_VLinearCombination(4, c, Y, v[4]);
    N_VLinearCombination(2, c, X, v[5]);
    N_VLinearCombination(1, c + 1, X, v[6]);
  });
  p.compare(tag + "linearcombination");
  both([&](auto& v) {
    N_Vector Y[3] = {v[1], v[2], v[3]}, Z[3] = {v[4], v[5], v[6]};
    N_VScaleAddMulti(3, c, v[0], Y, Z);
    N_VScaleAddMulti(3, c, v[0], Y, Y);
  });
  p.compare(tag + "scaleaddmulti");
  both([&](auto& v) {
    N_Vector X[3] = {v[0], v[1], v[2]}, Y[3] = {v[3], v[4], v[5]};
    N_VLinearSumVectorArray(3, 0.5, X, -1.0, Y, Y);
    N_VLinearSumVectorArray(3, 1.0, X, 1.0, Y, X);
    N_VLinearSumVectorArray(3, 2.0, Y, 3.0, X, Y);
    N_VScaleVectorArray(3, c, X, Y);
    N_VScaleVectorArray(3, c, X, X);
    N_VConstVectorArray(2, -1.5, Y);
  });
  p.compare(tag + "vector arrays");
  both([&](auto& v) {
    N_Vector X[2] = {v[0], v[1]};
    N_Vector Y0[2] = {v[2], v[3]}, Y1[2] = {v[4], v[5]};
    N_Vector* Y[2] = {Y0, Y1};
    N_VScaleAddMultiVectorArray(2, 2, c, X, Y, Y);
    N_Vector Z0[2] = {v[6], v[7]}, Z1[2] = {v[2], v[3]};
    N_Vector* Z[2] = {Z0, Z1};
    N_VScaleAddMultiVectorArray(2, 2, c, X, Y, Z);
    N_Vector Xs[3][2] = {{v[0], v[1]}, {v[2], v[3]}, {v[4], v[5]}};
    N_Vector* XX[3] = {Xs[0], Xs[1], Xs[2]};
    N_Vector out[2] = {v[6], v[7]};
    N_VLinearCombinationVectorArray(2, 3, c, XX, out);
    N_Vector out0[2] = {v[0], v[1]};
    N_VLinearCombinationVectorArray(2, 3, c, XX, out0);
  });
  p.compare(tag + "fused vector arrays");
  // Norms stay the serial vector's own, now with fused vector arrays.
  expect_eq(tag + "wrmsnorm", N_VWrmsNorm(p.fix[0], p.fix[1]),
            N_VWrmsNorm(p.ref[0], p.ref[1]));
  {
    N_Vector fx[3] = {p.fix[0], p.fix[1], p.fix[2]};
    N_Vector fw[3] = {p.fix[3], p.fix[4], p.fix[5]};
    N_Vector rx[3] = {p.ref[0], p.ref[1], p.ref[2]};
    N_Vector rw[3] = {p.ref[3], p.ref[4], p.ref[5]};
    double fnrm[3] = {0.0, 0.0, 0.0}, rnrm[3] = {0.0, 0.0, 0.0};
    N_VWrmsNormVectorArray(3, fx, fw, fnrm);
    N_VWrmsNormVectorArray(3, rx, rw, rnrm);
    for (int i = 0; i < 3; ++i)
      expect_eq(tag + "wrmsnormva[" + std::to_string(i) + "]", fnrm[i],
                rnrm[i]);
  }
}

}  // namespace

int main() {
  for (sunindextype n :
       {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 32})
    check_length(n);
  return finish("test_fixed_nvector");
}
