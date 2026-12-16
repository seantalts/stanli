// One runtime kernel for the complete one-dimensional quadrature family.
// Algorithm selection and tolerances live in QuadratureSpec; callback
// execution is shared with ODE/algebra through RetainedCallback and its
// compiled StanLIR program (callback_runner.hpp).
#include "quadrature_impl.hpp"

#include <boost/math/quadrature/exp_sinh.hpp>
#include <boost/math/quadrature/sinh_sinh.hpp>
#include <boost/math/quadrature/tanh_sinh.hpp>

namespace stanli {
namespace quad {
namespace vec {
namespace {

using Policy = boost::math::policies::policy<>;
using TanhSinhDetail =
    boost::math::quadrature::detail::tanh_sinh_detail<double, Policy>;
using ExpSinhDetail =
    boost::math::quadrature::detail::exp_sinh_detail<double, Policy>;
using SinhSinhDetail =
    boost::math::quadrature::detail::sinh_sinh_detail<double, Policy>;

// Boost's detail classes keep get_abscissa_row and get_weight_row private.
// An explicit instantiation may name a private member, so Expose<Tag,
// &Class::member> hands the member pointer to a friend function that the
// tag finds by argument-dependent lookup. Only this translation unit
// instantiates Expose. A Boost release that renames the members breaks the
// build here, not the results.
template <class Tag, typename Tag::type Member>
struct Expose {
  friend typename Tag::type member(Tag) { return Member; }
};

#define STANLI_BOOST_ROW(Tag, Detail, function)                             \
  struct Tag {                                                              \
    using type = const std::vector<double>& (Detail::*)(std::size_t) const; \
    friend type member(Tag);                                                \
  };                                                                        \
  template struct Expose<Tag, &Detail::function>;
STANLI_BOOST_ROW(TanhSinhX, TanhSinhDetail, get_abscissa_row)
STANLI_BOOST_ROW(TanhSinhW, TanhSinhDetail, get_weight_row)
STANLI_BOOST_ROW(ExpSinhX, ExpSinhDetail, get_abscissa_row)
STANLI_BOOST_ROW(ExpSinhW, ExpSinhDetail, get_weight_row)
STANLI_BOOST_ROW(SinhSinhX, SinhSinhDetail, get_abscissa_row)
STANLI_BOOST_ROW(SinhSinhW, SinhSinhDetail, get_weight_row)
#undef STANLI_BOOST_ROW

}  // namespace

// The details are built as the public classes build them for
// max_refinements = rows: tanh_sinh with its default min_complement of
// 4 * DBL_MIN, which prunes the tables. A row depends only on its index,
// so a larger `rows` gives the same rows. Each detail computes a row
// beyond its literal ones on first use, under its own lock.
class BoostRows {
 public:
  explicit BoostRows(size_t rows)
      : tanh_sinh(rows, boost::math::tools::min_value<double>() * 4),
        exp_sinh(rows),
        sinh_sinh(rows) {}
  TanhSinhDetail tanh_sinh;
  ExpSinhDetail exp_sinh;
  SinhSinhDetail sinh_sinh;
};

std::shared_ptr<BoostRows> make_boost_rows(size_t rows) {
  return std::make_shared<BoostRows>(rows);
}

const std::vector<double>& boost_row(const BoostRows& rows, DeRule rule,
                                     size_t k, bool weights) {
  switch (rule) {
    case DeRule::TanhSinh:
      return (rows.tanh_sinh.*
              (weights ? member(TanhSinhW{}) : member(TanhSinhX{})))(k);
    case DeRule::ExpSinh:
      return (rows.exp_sinh.*
              (weights ? member(ExpSinhW{}) : member(ExpSinhX{})))(k);
    case DeRule::SinhSinh:
      break;
  }
  return (rows.sinh_sinh.*
          (weights ? member(SinhSinhW{}) : member(SinhSinhX{})))(k);
}

}  // namespace vec

bool direct_quadrature_shape_ok(const KernelCtx& ctx,
                                const QuadratureSpec& spec) {
  if (!spec.prog || spec.parameter_count < 0 ||
      ctx.in[2].len < spec.parameter_count || spec.prog->callback.n_y != 1 ||
      spec.prog->callback.n_theta != spec.parameter_count ||
      static_cast<size_t>(spec.prog->callback.n_xr) != spec.x_r.size() ||
      spec.prog->n_outputs() != 1)
    return false;
  return true;
}

}  // namespace quad

using namespace quad;

namespace {

KernelState* make_quadrature_state(const KernelShape&) {
  return new QuadratureState();
}

void quadrature_fwd(KernelCtx& ctx) {
  if ((ctx.n_in != 3 && ctx.n_in != 4) || ctx.out.len != 1 ||
      ctx.in[0].len != 1 || ctx.in[1].len != 1)
    throw std::runtime_error("quadrature: malformed kernel arguments");
  const auto& spec = *static_cast<const QuadratureSpec*>(ctx.udata);
  if (ctx.n_in == 4 &&
      (ctx.in[3].len !=
           (spec.method == mir::QuadratureMethod::Integrate1D ? 1 : 3) ||
       solver_activity(ctx).any()))
    throw std::invalid_argument(
        "runtime quadrature controls require a value-only solve");
  const uint8_t mask =
      values_only(ctx) ? 0
                       : static_cast<uint8_t>(solver_activity(ctx).byte() & 7u);
  // Bit 2 is theta; those four instantiations are in quadrature_theta.cpp.
  if ((mask & 4u) != 0) {
    quadrature_eval_theta(ctx, spec, mask);
    return;
  }
  dispatch_bool_mask<2>(mask, [&](auto a, auto b) {
    quadrature_eval<a.value, b.value, false>(ctx, spec);
  });
}

void quadrature_bwd(KernelCtx& ctx) {
  scatter_jacobian_bwd(
      ctx, 0, std::min(ctx.n_in, 3),
      static_cast<uint8_t>(solver_activity(ctx).byte() & 0x7u));
}

int64_t quadrature_scratch(const KernelShape& shape) {
  return jacobian_scratch(shape, 0, std::min<int>(shape.n_in, 3),
                          solver_activity(shape).any());
}

}  // namespace

void register_quadrature_kernels() {
  register_kernel(OP_QUADRATURE,
                  Kernel{quadrature_fwd, quadrature_bwd, quadrature_scratch,
                         make_quadrature_state});
}

}  // namespace stanli
