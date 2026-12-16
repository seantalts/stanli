// qr, qr_thin and their Q and R parts, and matrix_power, from Stan Math's
// library on a nested var tape.
// Split from library_fns.cpp; see library_fns_impl.hpp.
#include "library_fns_impl.hpp"

#include <stan/math/prim/fun/matrix_power.hpp>
#include <stan/math/prim/fun/qr.hpp>
#include <stan/math/prim/fun/qr_Q.hpp>
#include <stan/math/prim/fun/qr_R.hpp>
#include <stan/math/prim/fun/qr_thin.hpp>
#include <stan/math/prim/fun/qr_thin_Q.hpp>
#include <stan/math/prim/fun/qr_thin_R.hpp>
#include <stan/math/prim/fun/sqrt.hpp>
#include <stan/math/prim/fun/value_of.hpp>
#include <stan/math/prim/fun/value_of_rec.hpp>
#include <stan/math/rev/fun/matrix_power.hpp>
#include <stan/math/rev/fun/sqrt.hpp>
#include <stan/math/rev/fun/value_of.hpp>
#include <stan/math/rev/fun/value_of_rec.hpp>

namespace stanli {
namespace {

struct QrQOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_Q(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrROp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_R(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinQOp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin_Q(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinROp {
  template <typename S>
  static Mat<S> call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin_R(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct MatrixPowerOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    const int64_t n = ctx.idata[0];
    const int power = static_cast<int>(stan::math::value_of(xs[1](0)));
    return stan::math::matrix_power(matrix_at(xs, 0, n, n), power);
  }
};
struct QrOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};
struct QrThinOp {
  template <typename S>
  static auto call(const KernelCtx& ctx, std::vector<Vec<S>>& xs) {
    return stan::math::qr_thin(matrix_at(xs, 0, ctx.idata[0], ctx.idata[1]));
  }
};

}  // namespace

void register_library_qr_kernels() {
  register_library<QrQOp>(OP_QR_Q);
  register_library<QrROp>(OP_QR_R);
  register_library<QrThinQOp>(OP_QR_THIN_Q);
  register_library<QrThinROp>(OP_QR_THIN_R);
  register_packed<QrOp>(OP_QR);
  register_packed<QrThinOp>(OP_QR_THIN);
  register_library<MatrixPowerOp>(OP_MATRIX_POWER);
}

}  // namespace stanli
