// Shared private helpers between stanlir_lower_mir.cpp and
// stanlir_lower_dyn.cpp (both included inside unity_stanlir_build.cpp).
#ifndef STANLI_STANLIR_LOWER_MIR_INTERNAL_HPP
#define STANLI_STANLIR_LOWER_MIR_INTERNAL_HPP

#include <stanli/function_ref.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_core.hpp>

#include <cstdint>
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

// Single source of truth mapping a reduction kind to its native kernel opcode
// (and variant) for both static ranged and dynamic CallKernel paths.
inline bool reduction_kernel_op(ReductionKind kind, uint16_t* op_out,
                                uint8_t* variant_out = nullptr) {
  uint16_t op = 0;
  uint8_t variant = 0;
  switch (kind) {
    case ReductionKind::Sum:
      op = OP_SUM_VEC;
      break;
    case ReductionKind::Prod:
      op = OP_PROD_VEC;
      break;
    case ReductionKind::LogSumExp:
      op = OP_LOG_SUM_EXP;
      break;
    case ReductionKind::Mean:
      op = OP_MEAN;
      break;
    case ReductionKind::Sd:
      op = OP_SD;
      break;
    case ReductionKind::Variance:
      op = OP_VARIANCE;
      break;
    case ReductionKind::DotSelf:
      op = OP_DOT;
      variant = 1;
      break;
    case ReductionKind::Dot:
      op = OP_DOT;
      variant = 0;
      break;
    default:
      return false;
  }
  *op_out = op;
  if (variant_out) *variant_out = variant;
  return true;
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
