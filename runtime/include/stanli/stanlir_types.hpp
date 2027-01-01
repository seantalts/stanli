// Core StanLIR scalar/container types, ID handles, Op, Region, and
// FunctionRole definitions.
#ifndef STANLI_STANLIR_TYPES_HPP
#define STANLI_STANLIR_TYPES_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/stanlir_ops.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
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
  // Structural layout bit for dynamic containers: trailing 2 dims are a
  // column-major matrix leaf (outer dims remain row-major), matching
  // message_offset(). Never cleared by plain(); preserved on copies/stores
  // and outer-array peels, cleared on single-column matrix peels.
  kMatrixLeaf = 1u << 3,
};

inline constexpr int32_t kDyn = -1;
inline constexpr int64_t kDynBufDoubles = 8;
inline constexpr uint32_t kMaxDynRank = 12;

// Strong handle identifying a growable 64B-aligned home buffer slot owned by
// DynStoragePool. id == 0 strictly denotes unowned / empty.
struct HomeId {
  uint32_t id = 0;
  constexpr bool valid() const noexcept { return id != 0; }
  constexpr bool operator==(HomeId o) const noexcept { return id == o.id; }
  constexpr bool operator!=(HomeId o) const noexcept { return id != o.id; }
};

inline int64_t checked_dyn_product(uint32_t rank, const int32_t* dims) {
  if (rank == 1) [[likely]] {
    const int32_t d0 = dims[0];
    if (d0 < 0) [[unlikely]]
      throw std::domain_error("DynBuf: negative extent");
    return static_cast<int64_t>(d0);
  }
  if (rank == 2) {
    const int32_t d0 = dims[0], d1 = dims[1];
    if (d0 < 0 || d1 < 0) [[unlikely]]
      throw std::domain_error("DynBuf: negative extent");
    const int64_t p = static_cast<int64_t>(d0) * static_cast<int64_t>(d1);
    if constexpr (sizeof(size_t) < sizeof(int64_t)) {
      if (static_cast<uint64_t>(p) >
          static_cast<uint64_t>(std::numeric_limits<size_t>::max()) /
              sizeof(double))
        throw std::length_error("DynBuf: element count overflow");
    } else if (static_cast<uint64_t>(p) >
               static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) /
                   sizeof(double)) {
      throw std::length_error("DynBuf: element count overflow");
    }
    return p;
  }
  if (rank < 1 || rank > kMaxDynRank)
    throw std::invalid_argument("DynBuf: rank must be in 1.." +
                                std::to_string(kMaxDynRank) + " (got " +
                                std::to_string(rank) + ")");
  int64_t total = 1;
  for (uint32_t k = 0; k < rank; ++k) {
    const int32_t d = dims[k];
    if (d < 0) throw std::domain_error("DynBuf: negative extent");
    if (d > 0) {
      constexpr uint64_t kMaxBytes =
          sizeof(size_t) < sizeof(int64_t)
              ? static_cast<uint64_t>(std::numeric_limits<size_t>::max())
              : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
      const int64_t max_elems =
          static_cast<int64_t>(kMaxBytes / sizeof(double));
      if (total > max_elems / d)
        throw std::length_error("DynBuf: element count overflow");
    }
    total *= d;
  }
  return total;
}

// Checked byte count safe on both 64-bit and WASM32 (32-bit size_t).
inline size_t checked_dyn_bytes(int64_t n_elems) {
  if (n_elems < 0) throw std::domain_error("DynBuf: negative element count");
  constexpr uint64_t kMaxBytes =
      sizeof(size_t) < sizeof(int64_t)
          ? static_cast<uint64_t>(std::numeric_limits<size_t>::max())
          : static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (static_cast<uint64_t>(n_elems) > kMaxBytes / sizeof(double))
    throw std::length_error("DynBuf: byte size overflow");
  return static_cast<size_t>(n_elems) * sizeof(double);
}

// Canonical checked logical-index -> flat storage offset (0-based indices).
// Matches message_offset() in message.hpp: outer dims row-major, optional
// trailing matrix leaf column-major.
inline int64_t dyn_storage_offset(uint32_t rank, const int32_t* dims,
                                  const int64_t* idx, bool matrix_leaf) {
  if (rank == 1 && !matrix_leaf) [[likely]] {
    const int64_t i0 = idx[0];
    if (i0 < 0 || i0 >= static_cast<int64_t>(dims[0])) [[unlikely]]
      throw std::out_of_range("StanLIR: dynamic index out of bounds");
    return i0;
  }
  if (rank == 2) {
    const int64_t i0 = idx[0], i1 = idx[1];
    const int64_t d0 = static_cast<int64_t>(dims[0]);
    const int64_t d1 = static_cast<int64_t>(dims[1]);
    if (i0 < 0 || i0 >= d0 || i1 < 0 || i1 >= d1) [[unlikely]]
      throw std::out_of_range("StanLIR: dynamic index out of bounds");
    return matrix_leaf ? (i1 * d0 + i0) : (i0 * d1 + i1);
  }
  if (rank < 1 || rank > kMaxDynRank)
    throw std::invalid_argument("DynBuf: rank out of range");
  if (matrix_leaf && rank < 2)
    throw std::logic_error("DynBuf: kMatrixLeaf requires rank >= 2");
  for (uint32_t d = 0; d < rank; ++d) {
    if (idx[d] < 0 || idx[d] >= static_cast<int64_t>(dims[d]))
      throw std::out_of_range("StanLIR: dynamic index out of bounds");
  }
  const uint32_t outer = matrix_leaf ? (rank - 2) : rank;
  int64_t off = 0;
  for (uint32_t d = 0; d < outer; ++d)
    off = off * static_cast<int64_t>(dims[d]) + idx[d];
  if (matrix_leaf) {
    const int64_t r = static_cast<int64_t>(dims[rank - 2]);
    const int64_t c = static_cast<int64_t>(dims[rank - 1]);
    off = off * (r * c) + idx[rank - 1] * r + idx[rank - 2];
  }
  return off;
}

// Fixed 64-byte trivially-copyable standard-layout descriptor for a dynamic
// container's primal payload (or an IrFrame::adj cell's adjoint payload).
// Stores canonical uint64_t pointer bits (zero WASM32 union UB), no redundant
// len field, no element-type flag (comes from Type::elem), and no .adj pointer
// (adjoints live in independent IrFrame::adj descriptor cells).
struct DynBuf {
 private:
  uint64_t val_bits_ = 0;
  int32_t dims_[4] = {0, 1, 1, 1};
  uint32_t rank_ = 1;
  HomeId home_{};
  // Extensions for dynamic ranks 5..12 (repurposes the 32 previously unused
  // reserved bytes so sizeof(DynBuf) stays frozen at 64).
  int32_t ext_dims_[8] = {1, 1, 1, 1, 1, 1, 1, 1};

  int32_t dim_unchecked(uint32_t k) const noexcept {
    return k < 4 ? dims_[k] : ext_dims_[k - 4];
  }

  static bool is_aligned_64(const double* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 63u) == 0;
  }

  static DynBuf make_checked(double* ptr, HomeId home, uint32_t rank,
                             const int32_t* dims, bool require_align64) {
    const int64_t n = checked_dyn_product(rank, dims);
    if ((n == 0) != (ptr == nullptr))
      throw std::logic_error(
          "DynBuf invariant violated: (len == 0) != (ptr == nullptr)");
    if (ptr != nullptr && require_align64 && !is_aligned_64(ptr))
      throw std::logic_error(
          "DynBuf invariant violated: owned ptr not 64B-aligned");
    DynBuf b;
    b.val_bits_ = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr));
    b.rank_ = rank;
    b.home_ = home;
    for (uint32_t k = 0; k < 4; ++k) b.dims_[k] = k < rank ? dims[k] : 1;
    for (uint32_t k = 4; k < kMaxDynRank; ++k)
      b.ext_dims_[k - 4] = k < rank ? dims[k] : 1;
    return b;
  }

 public:
  static DynBuf empty(uint32_t rank = 1, const int32_t* dims = nullptr) {
    if (rank < 1 || rank > kMaxDynRank)
      throw std::invalid_argument("DynBuf::empty: rank must be in 1.." +
                                  std::to_string(kMaxDynRank));
    int32_t z[kMaxDynRank];
    for (uint32_t k = 0; k < kMaxDynRank; ++k) z[k] = 1;
    if (dims != nullptr) {
      for (uint32_t k = 0; k < rank; ++k) z[k] = dims[k];
    } else {
      for (uint32_t k = 0; k < rank; ++k) z[k] = 0;
    }
    return make_checked(nullptr, HomeId{}, rank, z, false);
  }

  static DynBuf owned(double* ptr, HomeId home, uint32_t rank,
                      const int32_t* dims) {
    if (!home.valid())
      throw std::logic_error("DynBuf::owned requires a valid HomeId");
    return make_checked(ptr, home, rank, dims, true);
  }

  static DynBuf view(const double* ptr, uint32_t rank, const int32_t* dims) {
    return make_checked(const_cast<double*>(ptr), HomeId{}, rank, dims, false);
  }

  double* data() const noexcept {
    return reinterpret_cast<double*>(static_cast<uintptr_t>(val_bits_));
  }
  const double* cdata() const noexcept { return data(); }
  uint32_t rank() const noexcept { return rank_; }
  HomeId home() const noexcept { return home_; }
  bool is_empty() const noexcept { return val_bits_ == 0; }
  // Valid for ranks 1..4; use copy_dims() / dims_array() for arbitrary ranks.
  const int32_t* dims_ptr() const noexcept { return dims_; }
  void copy_dims(int32_t* out) const noexcept {
    for (uint32_t k = 0; k < rank_ && k < kMaxDynRank; ++k)
      out[k] = dim_unchecked(k);
  }
  std::array<int32_t, kMaxDynRank> dims_array() const noexcept {
    std::array<int32_t, kMaxDynRank> out;
    out.fill(1);
    for (uint32_t k = 0; k < rank_ && k < kMaxDynRank; ++k)
      out[k] = dim_unchecked(k);
    return out;
  }
  int32_t dim(uint32_t k) const {
    if (k >= rank_) throw std::out_of_range("DynBuf::dim: axis out of range");
    return dim_unchecked(k);
  }
  int64_t len() const {
    if (rank_ == 1) [[likely]] {
      if (dims_[0] < 0) [[unlikely]]
        throw std::domain_error("DynBuf: negative extent");
      return static_cast<int64_t>(dims_[0]);
    }
    if (rank_ == 2) return checked_dyn_product(2, dims_);
    int32_t d[kMaxDynRank];
    copy_dims(d);
    return checked_dyn_product(rank_, d);
  }
  bool shape_matches(const DynBuf& o) const noexcept {
    if (rank_ != o.rank_) return false;
    for (uint32_t k = 0; k < rank_; ++k)
      if (dim_unchecked(k) != o.dim_unchecked(k)) return false;
    return true;
  }
  // Frozen ABI offsets shared with interpreter and veclift JIT.
  static constexpr bool check_frozen_layout() noexcept {
    return offsetof(DynBuf, val_bits_) == 0 && offsetof(DynBuf, dims_) == 8 &&
           offsetof(DynBuf, rank_) == 24 && offsetof(DynBuf, home_) == 28 &&
           offsetof(DynBuf, ext_dims_) == 32;
  }
};
static_assert(
    sizeof(DynBuf) == 64 && std::is_standard_layout_v<DynBuf> &&
        std::is_trivially_copyable_v<DynBuf>,
    "DynBuf must be a 64-byte trivially-copyable standard-layout struct");
static_assert(sizeof(DynBuf) == kDynBufDoubles * sizeof(double),
              "DynBuf occupies exactly kDynBufDoubles doubles");
static_assert(DynBuf::check_frozen_layout(),
              "DynBuf field offsets are frozen (rank_ must stay at byte 24)");

inline DynBuf load_dyn_buf(const double* slot) noexcept {
  DynBuf b;
  std::memcpy(static_cast<void*>(&b), slot, sizeof(DynBuf));
  return b;
}
inline void store_dyn_buf(double* slot, const DynBuf& b) noexcept {
  std::memcpy(slot, &b, sizeof(DynBuf));
}

struct Type {
  Elem elem = Elem::F64;
  uint8_t rank = 0;   // 0..4
  uint8_t flags = 0;  // TypeFlags
  // Static extent, kDyn (-1) for runtime-sized dynamic containers, or the
  // proved capacity of a live extent (an op operand, not part of the type).
  std::array<int32_t, 4> dims{{1, 1, 1, 1}};

  bool is_dyn() const noexcept {
    const uint32_t n = rank < 4 ? rank : 4u;
    for (uint32_t k = 0; k < n; ++k)
      if (dims[(size_t)k] == kDyn) return true;
    return false;
  }
  int64_t static_size() const {
    if (is_dyn())
      throw std::logic_error(
          "StanLIR: Type::size() called on dynamic container type");
    int64_t n = 1;
    for (int k = 0; k < rank; ++k) n *= dims[(size_t)k];
    return n;
  }
  int64_t size() const { return static_size(); }
  int64_t storage_doubles() const { return is_dyn() ? kDynBufDoubles : size(); }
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
  static Type dyn(uint8_t r, Elem e = Elem::F64) {
    if (r < 1 || r > kMaxDynRank)
      throw std::invalid_argument("Type::dyn: rank must be in 1.." +
                                  std::to_string(kMaxDynRank));
    Type t;
    t.elem = e;
    t.rank = r;
    for (uint32_t k = 0; k < 4; ++k) t.dims[(size_t)k] = k < r ? kDyn : 1;
    return t;
  }
  static Type dyn_vec(Elem e = Elem::F64) { return dyn(1, e); }
  static Type dyn_mat(Elem e = Elem::F64) {
    Type t = dyn(2, e);
    t.flags = kMatrixLeaf;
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
    case AdjMode::DynFillPull:
    case AdjMode::DynViewPull:
    case AdjMode::DynLoadPull:
    case AdjMode::DynStorePull:
    case AdjMode::DynSkipIdx:
    case AdjMode::DynGatherPull:
    case AdjMode::DynScatterAddPull:
    case AdjMode::DynZeroSlot:
    case AdjMode::Count_:
      return k == 0;
    case AdjMode::DynScatterAssignPull:
      return k < 2 && ((law >> k) & 1u);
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
