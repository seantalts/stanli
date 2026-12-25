// Core StanLIR scalar/container types, ID handles, Op, Region, and
// FunctionRole definitions.
#ifndef STANLI_STANLIR_TYPES_HPP
#define STANLI_STANLIR_TYPES_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir_ops.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>

namespace stanli {
namespace ir {

inline constexpr uint32_t kNone = UINT32_MAX;

// x as an integer of type T when T holds the same number (for a floating x:
// a whole, finite number in T's range); nothing otherwise. A wider value
// is narrowed through this, or .value() where it cannot fail.
template <typename T, typename F>
std::optional<T> narrow(F x) {
  static_assert(std::is_integral_v<T> && std::is_arithmetic_v<F>);
  if constexpr (std::is_floating_point_v<F>) {
    // Both ends of T's range are powers of two, exact in F.
    const F top = std::ldexp(F(1), std::numeric_limits<T>::digits);
    const F bottom = std::is_signed_v<T> ? -top : F(0);
    if (!(x >= bottom && x < top) || x != std::trunc(x)) return std::nullopt;
    return static_cast<T>(x);
  } else {
    const T y = static_cast<T>(x);
    if (static_cast<F>(y) != x || (y < T{}) != (x < F{})) return std::nullopt;
    return y;
  }
}

// Kernel scratch on the tape starts on a multiple of this many doubles
// (64 bytes).
inline constexpr int64_t kScratchAlignment = 8;

using KernelFn = void (*)(KernelCtx&);

enum class Elem : uint8_t { F64, I32, I1 };

// kStaticVar is the caller's static type (a Stan var, from MIR); no pass
// changes it, and it decides overload-dependent rules such as the fmax tie
// law. kNeedsAdjoint is computed by compute_activity and only prunes
// pullbacks.
enum TypeFlags : uint8_t {
  kNoTypeFlags = 0,
  kStaticVar = 1u << 0,
  kNeedsAdjoint = 1u << 1,
  kData = 1u << 2,
};

struct Type {
  Elem elem = Elem::F64;
  uint8_t rank = 0;   // 0..4
  uint8_t flags = 0;  // TypeFlags
  // Static extent, or the proved capacity of a live extent (which is then an
  // op operand, not part of the type).
  std::array<int32_t, 4> dims{{1, 1, 1, 1}};

  int64_t size() const {
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) n *= dims[(size_t)k];
    return n;
  }
  bool has(uint8_t f) const { return (flags & f) != 0; }

  static Type scalar(Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    return t;
  }
  static Type vec(int32_t n, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 1;
    t.dims[0] = n;
    return t;
  }
  static Type mat(int32_t rows, int32_t cols, Elem e = Elem::F64) {
    Type t;
    t.elem = e;
    t.rank = 2;
    t.dims[0] = rows;
    t.dims[1] = cols;
    return t;
  }
};
static_assert(sizeof(Type) == 20, "Type must remain compact (20 bytes)");

struct ValueId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(ValueId o) const { return v == o.v; }
  constexpr bool operator!=(ValueId o) const { return v != o.v; }
};

struct OpId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(OpId o) const { return v == o.v; }
  constexpr bool operator!=(OpId o) const { return v != o.v; }
  constexpr bool operator<(OpId o) const { return v < o.v; }
};

struct RegionId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(RegionId o) const { return v == o.v; }
  constexpr bool operator!=(RegionId o) const { return v != o.v; }
  constexpr bool operator<(RegionId o) const { return v < o.v; }
};

struct FuncId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(FuncId o) const { return v == o.v; }
  constexpr bool operator!=(FuncId o) const { return v != o.v; }
  constexpr bool operator<(FuncId o) const { return v < o.v; }
};

struct SiteId {
  uint32_t v = kNone;
  constexpr bool valid() const { return v != kNone; }
  constexpr bool operator==(SiteId o) const { return v == o.v; }
  constexpr bool operator!=(SiteId o) const { return v != o.v; }
  constexpr bool operator<(SiteId o) const { return v < o.v; }
};

// OpKind, UnaryOp, BinaryOp, TernaryOp, CmpOp, ReduceOp, CastOp, KernelCall,
// AdjMode, ForLaw, OpFlags, kOpTraits, shared law/aux/threshold constants,
// and what each sub-op's pullback reads and writes (unary_reads,
// unary_has_pullback, binary_reads, adj_supports_overwrite and so on) are
// defined in stanlir_ops.hpp.

struct Op {
  OpKind kind = OpKind::Const;
  uint16_t sub = 0;
  uint8_t law = 0;
  uint8_t flags = 0;
  uint16_t n_in = 0;
  uint16_t n_out = 0;
  uint16_t n_regions = 0;
  uint32_t first_in = 0;   // in Module::operands
  uint32_t first_out = 0;  // in Module::operands
  uint32_t first_region = 0;
  uint32_t aux = 0;

  constexpr RegionId region_id(int k) const {
    return RegionId{first_region + static_cast<uint32_t>(k)};
  }
  constexpr SiteId site_id() const { return SiteId{aux}; }
};
static_assert(std::is_trivially_copyable_v<Op>,
              "Op is returned by value from Module::op(OpId)");

// Whether operand k of an AdjAccum in `mode`, with the op's aux and law, is
// a cell that it adds to: a rule's inactive operands have none.
inline bool adj_writes(AdjMode mode, uint32_t aux, uint8_t law, int k) {
  switch (mode) {
    case AdjMode::BinaryRule:
      return k < 2 && ((aux >> (16 + k)) & 1u);
    case AdjMode::TernaryRule:
      return k < 3 && ((aux >> (16 + k)) & 1u);
    case AdjMode::DotRule:
      return k < 2 && ((law >> k) & 1u);
    case AdjMode::Whole:
    case AdjMode::Assign:
    case AdjMode::Index:
    case AdjMode::Slice:
    case AdjMode::Scatter:
    case AdjMode::GatherFrom:
    case AdjMode::InsertPull:
    case AdjMode::Lp:
    case AdjMode::SelectRoute:
    case AdjMode::UnaryRule:
    case AdjMode::ReduceRule:
    case AdjMode::Count_:
      return k == 0;
  }
  return k == 0;
}
inline bool adj_writes(const Op& op, int k) {
  return adj_writes((AdjMode)op.sub, op.aux, op.law, k);
}

struct Region {
  std::vector<ValueId> args;
  std::vector<OpId> ops;
};

enum class FunctionRole : uint8_t {
  LogProb,
  LogProbDouble,
  WriteArray,
  Callback,
  Fwd,
  Bwd,
  FwdBwd
};

inline bool is_post_ad_role(FunctionRole role) noexcept {
  return role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
         role == FunctionRole::FwdBwd;
}

inline bool is_backward_kernel_call(uint16_t sub) {
  const KernelCall call = static_cast<KernelCall>(sub);
  return call == KernelCall::BackwardPop || call == KernelCall::BackwardRead ||
         call == KernelCall::DensityBackwardPop ||
         call == KernelCall::DensityBackwardRead;
}

// Whether an AdjAccum op may store its result in full (kAdjOverwrite).
inline bool adj_accum_supports_overwrite(const Op& op) {
  return op.kind == OpKind::AdjAccum &&
         adj_supports_overwrite(static_cast<AdjMode>(op.sub), op.aux);
}

}  // namespace ir
}  // namespace stanli

#endif
