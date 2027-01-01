// Shared private helpers between stanlir_lower_mir.cpp and
// stanlir_lower_dyn.cpp (both included inside unity_stanlir_build.cpp).
#ifndef STANLI_STANLIR_LOWER_MIR_INTERNAL_HPP
#define STANLI_STANLIR_LOWER_MIR_INTERNAL_HPP

#include <stanli/function_ref.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_core.hpp>

#include <cstdint>
#include <limits>
#include <string_view>
#include <utility>

namespace stanli {
namespace ir {

enum class ReductionKind {
  None,
  Sum,
  Mean,
  Sd,
  Variance,
  Prod,
  LogSumExp,
  Min,
  Max,
  DotSelf,
  Dot,
  SqDist,
  Dist,
};

inline ReductionKind classify_reduction(std::string_view name) {
  static constexpr std::pair<std::string_view, ReductionKind> kMap[] = {
      {"sum", ReductionKind::Sum},
      {"mean", ReductionKind::Mean},
      {"sd", ReductionKind::Sd},
      {"variance", ReductionKind::Variance},
      {"prod", ReductionKind::Prod},
      {"log_sum_exp", ReductionKind::LogSumExp},
      {"min", ReductionKind::Min},
      {"max", ReductionKind::Max},
      {"dot_self", ReductionKind::DotSelf},
      {"dot_product", ReductionKind::Dot},
      {"squared_distance", ReductionKind::SqDist},
      {"distance", ReductionKind::Dist},
  };
  for (const auto& entry : kMap)
    if (name == entry.first) return entry.second;
  return ReductionKind::None;
}

inline bool is_binary_reduction(ReductionKind k) {
  return k == ReductionKind::Dot || k == ReductionKind::SqDist ||
         k == ReductionKind::Dist;
}

inline bool is_unary_reduction(ReductionKind k) {
  return k != ReductionKind::None && !is_binary_reduction(k);
}

// Resolved semantic plan for a Stan reduction, shared across static,
// runtime-ranged, and dynamic (kDyn) emitters so grouping, dot/variance
// variants, NaN propagation, and empty-input rules never diverge by storage.
struct ReductionPlan {
  ReductionKind kind = ReductionKind::None;
  uint16_t kernel_op = 0;
  uint8_t variant = 0;
  uint8_t ad_mask = 0;
  SumGrouping sum_grouping = SumGrouping::InOrder;
  bool propagate_nan = false;
  bool empty_is_error = false;
  double empty_value = 0.0;
};

inline ReductionPlan resolve_reduction_plan(ReductionKind kind, uint8_t ad_mask,
                                            bool is_1d_array = false,
                                            bool is_eigen_leaf = false) {
  ReductionPlan p;
  p.kind = kind;
  p.ad_mask = ad_mask;
  const bool any_ad = ad_mask != 0;
  p.sum_grouping = any_ad ? SumGrouping::InOrder : SumGrouping::Compensated;
  p.propagate_nan = !any_ad;
  switch (kind) {
    case ReductionKind::Sum:
      p.kernel_op = OP_SUM_VEC;
      p.variant = static_cast<uint8_t>(p.sum_grouping);
      p.empty_value = 0.0;
      break;
    case ReductionKind::Mean:
      p.kernel_op = OP_MEAN;
      p.variant = static_cast<uint8_t>(p.sum_grouping);
      p.empty_is_error = true;
      break;
    case ReductionKind::Sd:
      p.kernel_op = OP_SD;
      p.empty_is_error = true;
      break;
    case ReductionKind::Variance:
      p.kernel_op = OP_VARIANCE;
      p.variant = (is_1d_array && any_ad) ? kVarianceOfVarArray : 0;
      p.empty_is_error = true;
      break;
    case ReductionKind::Prod:
      p.kernel_op = OP_PROD_VEC;
      p.empty_value = 1.0;
      break;
    case ReductionKind::LogSumExp:
      p.kernel_op = OP_LOG_SUM_EXP;
      p.empty_value = -std::numeric_limits<double>::infinity();
      break;
    case ReductionKind::Min:
      p.empty_value = std::numeric_limits<double>::infinity();
      break;
    case ReductionKind::Max:
      p.empty_value = -std::numeric_limits<double>::infinity();
      break;
    case ReductionKind::DotSelf:
      // The Matrix<var> dot_self overload sums squares in source order and
      // contributes (2 * seed) * x once (variant 1, 1 input). Other cases
      // lower as a two-input dot(x, x) with variant 0.
      p.kernel_op = OP_DOT;
      p.variant = (any_ad && is_eigen_leaf) ? 1 : 0;
      p.ad_mask =
          p.variant == 1 ? static_cast<uint8_t>(ad_mask & 0x1u) : ad_mask;
      p.empty_value = 0.0;
      break;
    case ReductionKind::Dot:
      // A double dot_product uses Eigen's dot() (kDotEigen).
      p.kernel_op = OP_DOT;
      p.variant = any_ad ? 0 : kDotEigen;
      p.empty_value = 0.0;
      break;
    case ReductionKind::SqDist:
    case ReductionKind::Dist:
      p.empty_value = 0.0;
      break;
    case ReductionKind::None:
      break;
  }
  return p;
}

// Non-allocating 0-, 1-, and 2-result Builder helpers that avoid constructing,
// destroying, and unwinding std::vector<ValueId> inside every short lambda.
inline RegionId begin_region(Builder& b) {
  Module& m = b.module();
  const RegionId r{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  return r;
}

inline std::pair<RegionId, RegionId> begin_if_regions(Builder& b) {
  Module& m = b.module();
  const RegionId rt{(uint32_t)m.regions.size()};
  m.regions.emplace_back();
  m.regions.emplace_back();
  return {rt, RegionId{rt.v + 1}};
}

inline Type merge_if_type(const Module& m, ValueId a, ValueId b) {
  if (!a.valid() || !b.valid())
    throw std::logic_error("StanLIR: invalid If yield value");
  Type t = m.type(a);
  t.flags = (uint8_t)((t.flags | m.type(b).flags) & (kStaticVar | kMatrixLeaf));
  return t;
}

inline void if_void(Builder& b, ValueId c, FunctionRef<void()> then_b,
                    FunctionRef<void()> else_b = nullptr) {
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  if (then_b) then_b();
  b.emit(OpKind::Yield, 0, {}, {});
  b.set_region(re);
  if (else_b) else_b();
  b.emit(OpKind::Yield, 0, {}, {});
  b.set_region(parent);
  b.emit(OpKind::If, 0, {c}, {}, 0, 0, 0, 2, rt);
}

inline ValueId if_one(Builder& b, ValueId c, FunctionRef<ValueId()> then_b,
                      FunctionRef<ValueId()> else_b) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  const ValueId yt = then_b();
  b.emit(OpKind::Yield, 0, {yt}, {});
  b.set_region(re);
  const ValueId ye = else_b();
  b.emit(OpKind::Yield, 0, {ye}, {});
  b.set_region(parent);
  const ValueId out = b.new_value(merge_if_type(m, yt, ye));
  b.emit(OpKind::If, 0, {c}, {out}, 0, 0, 0, 2, rt);
  return out;
}

inline std::pair<ValueId, ValueId> if_two(
    Builder& b, ValueId c, FunctionRef<std::pair<ValueId, ValueId>()> then_b,
    FunctionRef<std::pair<ValueId, ValueId>()> else_b) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const auto [rt, re] = begin_if_regions(b);
  b.set_region(rt);
  const auto yt = then_b();
  b.emit(OpKind::Yield, 0, {yt.first, yt.second}, {});
  b.set_region(re);
  const auto ye = else_b();
  b.emit(OpKind::Yield, 0, {ye.first, ye.second}, {});
  b.set_region(parent);
  const ValueId o0 = b.new_value(merge_if_type(m, yt.first, ye.first));
  const ValueId o1 = b.new_value(merge_if_type(m, yt.second, ye.second));
  b.emit(OpKind::If, 0, {c}, {o0, o1}, 0, 0, 0, 2, rt);
  return {o0, o1};
}

inline ValueId for_one(Builder& b, ValueId lo, ValueId hi, ValueId init,
                       FunctionRef<ValueId(ValueId, ValueId)> body) {
  Module& m = b.module();
  const RegionId parent = b.current_region();
  const RegionId rb = begin_region(b);
  const ValueId i = b.new_value(Type::scalar(Elem::I32));
  const ValueId carried = b.new_value(m.type(init));
  m.region(rb).args = {i, carried};
  b.set_region(rb);
  const ValueId y = body(i, carried);
  b.emit(OpKind::Yield, 0, {y}, {});
  b.set_region(parent);
  const ValueId out = b.new_value(m.type(init));
  b.emit(OpKind::For, 0, {lo, hi, init}, {out}, 0, 0, 0, 1, rb);
  return out;
}

template <typename BodyFn>
inline ValueId dyn_1d_loop(Builder& b, ValueId init, ValueId rt_n,
                           BodyFn&& body) {
  const ValueId zero_i = b.constant_i32(0);
  return if_one(
      b, b.cmp(CmpOp::Gt, rt_n, zero_i),
      [&] {
        const ValueId nm1 = b.binary(BinaryOp::ISub, rt_n, b.constant_i32(1));
        return for_one(b, zero_i, nm1, init, std::forward<BodyFn>(body));
      },
      [&] { return init; });
}

template <typename BodyFn>
inline ValueId dyn_mat_2d_loop(Builder& b, ValueId init, ValueId rt_r,
                               ValueId rt_c, BodyFn&& body) {
  const ValueId zero_i = b.constant_i32(0);
  const ValueId nonempty =
      b.binary(BinaryOp::And, b.cmp(CmpOp::Gt, rt_r, zero_i),
               b.cmp(CmpOp::Gt, rt_c, zero_i));
  return if_one(
      b, nonempty,
      [&] {
        const ValueId rm1 = b.binary(BinaryOp::ISub, rt_r, b.constant_i32(1));
        const ValueId cm1 = b.binary(BinaryOp::ISub, rt_c, b.constant_i32(1));
        return for_one(b, zero_i, cm1, init, [&](ValueId j, ValueId outer_c) {
          return for_one(
              b, zero_i, rm1, outer_c,
              [&](ValueId i, ValueId inner_c) { return body(i, j, inner_c); });
        });
      },
      [&] { return init; });
}

inline ValueId dyn_mat_offset(Builder& b, ValueId c_ri, ValueId c_ci,
                              int64_t rows) {
  return b.binary(BinaryOp::IAdd,
                  b.binary(BinaryOp::IMul,
                           b.binary(BinaryOp::ISub, c_ci, b.constant_i32(1)),
                           b.constant_i32((int32_t)rows)),
                  b.binary(BinaryOp::ISub, c_ri, b.constant_i32(1)));
}

}  // namespace ir
}  // namespace stanli

#endif  // STANLI_STANLIR_LOWER_MIR_INTERNAL_HPP
