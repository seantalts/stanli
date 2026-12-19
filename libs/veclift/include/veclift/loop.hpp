// Optional Layer 2: strip-mined SIMD loop combinators, MemTag helpers, and
// strided/horizontal vector helpers over veclift::Builder (W = 2/4/8 across
// NEON, SSE2, AVX2, AVX-512, and WebAssembly SIMD128).
#ifndef VECLIFT_LOOP_HPP
#define VECLIFT_LOOP_HPP

#include <cstdint>
#include <vector>

#include "veclift/ir.hpp"

namespace veclift {
namespace loop {

// Convenience MemTag constructors.
inline constexpr MemTag readonly_tag(uint8_t alias,
                                     bool movable = false) noexcept {
  return MemTag{alias, /*readonly=*/true, movable};
}
inline constexpr MemTag rw_tag(uint8_t alias, bool movable = false) noexcept {
  return MemTag{alias, /*readonly=*/false, movable};
}
inline constexpr MemTag may_alias_ro(bool movable = false) noexcept {
  return MemTag{0, /*readonly=*/true, movable};
}
inline constexpr MemTag may_alias_rw(bool movable = false) noexcept {
  return MemTag{0, /*readonly=*/false, movable};
}

// Emits a simple counted loop: for (int64_t i = start; i < end; i += step)
// with optional carried SSA state values (types in `carry_types`, initial
// values in `init_carry`).
// `body(i, carry)` must return the updated carried values (same length as
// `carry_types`).
// Returns the final carried values after the loop exits (empty when
// `carry_types` is empty).
template <class BodyFn>
std::vector<Value> emit_for_range(Builder& b, Value start, Value end,
                                  int64_t step,
                                  const std::vector<Type>& carry_types,
                                  const std::vector<Value>& init_carry,
                                  BodyFn&& body) {
  std::vector<Type> hdr_types;
  hdr_types.reserve(1 + carry_types.size());
  hdr_types.push_back(Type::I64);
  for (Type t : carry_types) hdr_types.push_back(t);

  std::vector<Value> hdr_init;
  hdr_init.reserve(1 + init_carry.size());
  hdr_init.push_back(start);
  for (Value v : init_carry) hdr_init.push_back(v);

  const Block hdr = b.block(hdr_types);
  const Block bdy = b.block();
  const Block done = b.block(carry_types);

  b.br(hdr, hdr_init);

  b.set_block(hdr);
  const Value i = b.param(hdr, 0);
  std::vector<Value> carry(carry_types.size());
  for (size_t k = 0; k < carry_types.size(); ++k) {
    carry[k] = b.param(hdr, static_cast<int>(1 + k));
  }
  b.br_cond(b.cmp(Cond::Lt, i, end), bdy, {}, done, carry);

  b.set_block(bdy);
  std::vector<Value> next_carry = body(i, carry);
  std::vector<Value> next_args;
  next_args.reserve(1 + next_carry.size());
  next_args.push_back(b.add(i, b.ci64(step)));
  for (Value v : next_carry) next_args.push_back(v);
  b.br(hdr, next_args);

  b.set_block(done);
  std::vector<Value> out(carry_types.size());
  for (size_t k = 0; k < carry_types.size(); ++k) {
    out[k] = b.param(done, static_cast<int>(k));
  }
  return out;
}

// Convenience overload for a counted loop with no carried state.
template <class BodyFn>
void emit_for_range(Builder& b, Value start, Value end, int64_t step,
                    BodyFn&& body) {
  emit_for_range(b, start, end, step, {}, {},
                 [&](Value i, const std::vector<Value>&) {
                   body(i);
                   return std::vector<Value>{};
                 });
}

// Strip-mined SIMD loop combinator over [0, n) with optional 4x, 2x, 1x vector
// unrolled tiers followed by a scalar tail loop.
//
// `lanes` is the vector width W (2, 4, or 8 doubles per F64V).
// Carried state (e.g. accumulators, special-lane flags) is threaded as block
// parameters through every tier with zero memory spills.
//
// Tier callbacks:
//   vec_body(i, unroll, carry) -> next_carry
//     Called with `unroll` in {4, 2, 1}; processes `unroll * lanes` contiguous
//     elements starting at element index `i` (byte offset `i << 3`).
//   tail_body(i, carry) -> next_carry
//     Processes 1 element at index `i`.
//
// Returns {final_carry} positioned at the join block `done`.
struct SimdLoopConfig {
  int lanes = 2;
  bool unroll4 = false;
  bool unroll2 = true;
};

template <class VecBodyFn, class TailBodyFn>
std::vector<Value> emit_for_simd(Builder& b, Value n, const SimdLoopConfig& cfg,
                                 const std::vector<Type>& carry_types,
                                 const std::vector<Value>& init_carry,
                                 VecBodyFn&& vec_body, TailBodyFn&& tail_body) {
  const int W = cfg.lanes;
  std::vector<Type> hdr_types;
  hdr_types.reserve(1 + carry_types.size());
  hdr_types.push_back(Type::I64);
  for (Type t : carry_types) hdr_types.push_back(t);

  std::vector<Value> init_args;
  init_args.reserve(1 + init_carry.size());
  init_args.push_back(b.ci64(0));
  for (Value v : init_carry) init_args.push_back(v);

  auto emit_tier = [&](int unroll, const std::vector<Value>& in_args) {
    const int64_t step = static_cast<int64_t>(unroll) * W;
    const Block hdr = b.block(hdr_types);
    const Block bdy = b.block();
    const Block next = b.block(hdr_types);

    b.br(hdr, in_args);

    b.set_block(hdr);
    const Value i = b.param(hdr, 0);
    std::vector<Value> carry(carry_types.size());
    std::vector<Value> pass;
    pass.reserve(hdr_types.size());
    pass.push_back(i);
    for (size_t k = 0; k < carry_types.size(); ++k) {
      carry[k] = b.param(hdr, static_cast<int>(1 + k));
      pass.push_back(carry[k]);
    }
    b.br_cond(b.cmp(Cond::Le, b.add(i, b.ci64(step)), n), bdy, {}, next, pass);

    b.set_block(bdy);
    std::vector<Value> next_carry = vec_body(i, unroll, carry);
    std::vector<Value> back;
    back.reserve(hdr_types.size());
    back.push_back(b.add(i, b.ci64(step)));
    for (Value v : next_carry) back.push_back(v);
    b.br(hdr, back);

    b.set_block(next);
    std::vector<Value> out(hdr_types.size());
    for (size_t k = 0; k < hdr_types.size(); ++k) {
      out[k] = b.param(next, static_cast<int>(k));
    }
    return out;
  };

  std::vector<Value> cur = std::move(init_args);
  if (cfg.unroll4) cur = emit_tier(4, cur);
  if (cfg.unroll2) cur = emit_tier(2, cur);
  cur = emit_tier(1, cur);

  // Scalar tail loop: while (i < n)
  const Block thdr = b.block(hdr_types);
  const Block tbdy = b.block();
  const Block done = b.block(carry_types);

  b.br(thdr, cur);

  b.set_block(thdr);
  const Value ti = b.param(thdr, 0);
  std::vector<Value> tcarry(carry_types.size());
  for (size_t k = 0; k < carry_types.size(); ++k) {
    tcarry[k] = b.param(thdr, static_cast<int>(1 + k));
  }
  b.br_cond(b.cmp(Cond::Lt, ti, n), tbdy, {}, done, tcarry);

  b.set_block(tbdy);
  std::vector<Value> next_tcarry = tail_body(ti, tcarry);
  std::vector<Value> tback;
  tback.reserve(hdr_types.size());
  tback.push_back(b.add(ti, b.ci64(1)));
  for (Value v : next_tcarry) tback.push_back(v);
  b.br(thdr, tback);

  b.set_block(done);
  std::vector<Value> out(carry_types.size());
  for (size_t k = 0; k < carry_types.size(); ++k) {
    out[k] = b.param(done, static_cast<int>(k));
  }
  return out;
}

// Convenience overload for a strip-mined SIMD loop with no carried state.
template <class VecBodyFn, class TailBodyFn>
void emit_for_simd(Builder& b, Value n, const SimdLoopConfig& cfg,
                   VecBodyFn&& vec_body, TailBodyFn&& tail_body) {
  emit_for_simd(
      b, n, cfg, {}, {},
      [&](Value i, int unroll, const std::vector<Value>&) {
        vec_body(i, unroll);
        return std::vector<Value>{};
      },
      [&](Value i, const std::vector<Value>&) {
        tail_body(i);
        return std::vector<Value>{};
      });
}

// Strip-mined 2x/1x vector loop over a fixed-step count (e.g. nb blocks).
// Processes `unroll * lanes` doubles per step with no scalar tail when the
// caller guarantees `n` is a multiple of `lanes`.
template <class VecBodyFn>
void emit_for_simd_aligned(Builder& b, Value n, int lanes, bool unroll2,
                           VecBodyFn&& vec_body) {
  auto emit_tier = [&](int unroll, Value start_i) {
    const int64_t step = static_cast<int64_t>(unroll) * lanes;
    const Block hdr = b.block({Type::I64});
    const Block bdy = b.block();
    const Block next = b.block({Type::I64});
    b.br(hdr, {start_i});
    b.set_block(hdr);
    const Value i = b.param(hdr, 0);
    b.br_cond(b.cmp(Cond::Le, b.add(i, b.ci64(step)), n), bdy, {}, next, {i});
    b.set_block(bdy);
    vec_body(i, unroll);
    b.br(hdr, {b.add(i, b.ci64(step))});
    b.set_block(next);
    return b.param(next, 0);
  };
  Value cur = b.ci64(0);
  if (unroll2) cur = emit_tier(2, cur);
  (void)emit_tier(1, cur);
}

// Loads a vector of element `col_idx` across `lanes` rows starting at `base`
// with byte row stride `rs_bytes`.
inline Value load_strided_col(Builder& b, int lanes, Value base, Value rs_bytes,
                              int col_idx, MemTag tag) {
  Value p = base;
  const int32_t disp = static_cast<int32_t>(col_idx * 8);
  Value v = b.splat(b.load(Type::F64, p, disp, tag));
  for (int l = 1; l < lanes; ++l) {
    p = b.add(p, rs_bytes);
    v = b.insert(v, b.load(Type::F64, p, disp, tag), l);
  }
  return v;
}

// Stores a vector of element `col_idx` across `lanes` rows starting at `base`
// with byte row stride `rs_bytes`.
inline void store_strided_col(Builder& b, int lanes, Value v, Value base,
                              Value rs_bytes, int col_idx, MemTag tag) {
  Value p = base;
  const int32_t disp = static_cast<int32_t>(col_idx * 8);
  for (int l = 0; l < lanes; ++l) {
    b.store(b.extract(v, l), p, disp, tag);
    if (l + 1 < lanes) p = b.add(p, rs_bytes);
  }
}

// Deterministic pairwise horizontal sum of an F64V vector (works for W=2/4/8).
inline Value hsum_f64v(Builder& b, int lanes, Value v) {
  if (lanes == 2) {
    return b.add(b.extract(v, 0), b.extract(v, 1));
  }
  if (lanes == 4) {
    const Value s01 = b.add(b.extract(v, 0), b.extract(v, 1));
    const Value s23 = b.add(b.extract(v, 2), b.extract(v, 3));
    return b.add(s01, s23);
  }
  // lanes == 8 (or general power-of-two fallback)
  Value vals[8];
  for (int l = 0; l < lanes; ++l) vals[l] = b.extract(v, l);
  for (int stride = 1; stride < lanes; stride *= 2) {
    for (int l = 0; l < lanes; l += 2 * stride) {
      vals[l] = b.add(vals[l], vals[l + stride]);
    }
  }
  return vals[0];
}

// Horizontal maximum of an F64V vector (propagating NaN from any lane).
inline Value hmax_f64v(Builder& b, int lanes, Value v) {
  Value acc = b.extract(v, 0);
  for (int l = 1; l < lanes; ++l) {
    const Value cur = b.extract(v, l);
    const Value take_cur =
        b.bor(b.cmp(Cond::Gt, cur, acc), b.cmp(Cond::Uno, cur, cur));
    acc = b.select(take_cur, cur, acc);
  }
  return acc;
}

}  // namespace loop
}  // namespace veclift

#endif
