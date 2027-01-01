// The C++ JIT's FOR_BLOCK loops (see jit_veclift_emit.hpp), run as the
// interpreter's block engine (exec_block_plan_for in stanlir_interp.cpp)
// runs them, from the same compiled block program (blk::Prog in
// stanlir_block_prog.hpp).
//
// The loop first checks what vm_run_block_for checks (the trip count, the
// range of the loop variable, the contiguous reads); a loop that fails a
// check runs as the plain loop. Otherwise its trips run in blocks of B lanes
// (64, or with constant bounds the trip count rounded down to 4), then one
// partial block of a multiple of 4 lanes, then the tail. A block runs the
// program's instructions over 64-lane tiles in a bank: runs of simple
// instructions as one loop of W lanes per step (W = the target's f64
// lanes), with the values in registers, and the others through the
// program's lane loops and BLOCK_* callouts. A full block may combine its
// sums as a chunk tree (kForChunkReduce); otherwise each lane commits in
// trip order. The tail, and a block in which a lane fails, run as the plain
// loop, which gives the bits that the interpreter's partial block and
// scalar replay give. The plain loop is emitted once; each of its entries
// says where to go on. On WebAssembly, which needs reducible control flow,
// the tail runs its own copy.
//
// The environment is empty at every edge between these parts: memory holds
// every value, so each part reads what it needs from vals and adj.
#include "jit_veclift.hpp"
// A build without the JIT (jit_veclift.hpp: STANLI_CPPJIT_FRONTEND) compiles
// this file to nothing.
#ifdef STANLI_CPPJIT_FRONTEND
#include "jit_veclift_emit.hpp"
#include "jit_veclift_pullbacks.hpp"

#include <stanli/block_math_prim.hpp>
#include <veclift/math.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {

using mj::Cond;
using mj::Type;
using mj::Value;
using Sig = mj::Sig;

extern "C" void h_bump_block_count(uint64_t* p) noexcept {
  __atomic_fetch_add(p, 1, __ATOMIC_RELAXED);
}

namespace {
constexpr int64_t kTileBytes = blk::kTile * 8;
// Banks up to kStackBankBytes live on the machine stack, capped per function
// at kMaxFnStackBankBytes because each Alloca reserves a permanent frame slot;
// models with hundreds of block loops would otherwise overflow Windows' 1 MiB
// default thread stack. Larger or excess banks use the per-frame heap buffer
// (h_block_bank).
constexpr int64_t kStackBankBytes = 32 * 1024;
constexpr int64_t kMaxFnStackBankBytes = 128 * 1024;
constexpr double kInf = std::numeric_limits<double>::infinity();

// Compact flat map for tiny key sets (e.g. vconst with 4 keys, per-run PtrKey).
template <typename K, typename V>
struct SmallMap {
  std::vector<std::pair<K, V>> entries;
  void clear() { entries.clear(); }
  std::pair<K, V>* find(const K& k) {
    for (auto& kv : entries)
      if (kv.first == k) return &kv;
    return nullptr;
  }
  const std::pair<K, V>* find(const K& k) const {
    return const_cast<SmallMap*>(this)->find(k);
  }
  bool count(const K& k) const { return find(k) != nullptr; }
  V& operator[](const K& k) {
    if (auto* p = find(k)) return p->second;
    entries.push_back({k, V{}});
    return entries.back().second;
  }
  std::pair<K, V>* end() { return nullptr; }
  const std::pair<K, V>* end() const { return nullptr; }
};

// Small flat map for <= 32 non-negative int32_t tile IDs; promotes to O(1)
// direct-indexed storage beyond 32 entries while preserving keys_.
template <typename V>
struct DenseTileMap {
  static constexpr size_t kSmallCap = 32;
  std::vector<int32_t> keys_;
  std::vector<V> vals_;
  std::vector<uint8_t> has_;
  bool dense_ = false;
  void promote_(int32_t extra_k) {
    int32_t max_k = extra_k;
    for (int32_t k : keys_)
      if (k > max_k) max_k = k;
    const size_t sz = (size_t)std::max<int32_t>(0, max_k) + 1;
    std::vector<V> nvals(sz, V{});
    has_.assign(sz, 0);
    for (size_t i = 0; i < keys_.size(); ++i) {
      const int32_t k = keys_[i];
      if (k < 0) continue;
      has_[(size_t)k] = 1;
      nvals[(size_t)k] = std::move(vals_[i]);
    }
    vals_ = std::move(nvals);
    dense_ = true;
  }
  V* get(int32_t k) {
    if (dense_)
      return (k >= 0 && (size_t)k < has_.size() && has_[(size_t)k])
                 ? &vals_[(size_t)k]
                 : nullptr;
    for (size_t i = 0; i < keys_.size(); ++i)
      if (keys_[i] == k) return &vals_[i];
    return nullptr;
  }
  const V* get(int32_t k) const {
    return const_cast<DenseTileMap*>(this)->get(k);
  }
  bool count(int32_t k) const { return get(k) != nullptr; }
  V& slot_(int32_t k, bool* inserted) {
    if (!dense_) {
      if (V* p = get(k)) {
        if (inserted) *inserted = false;
        return *p;
      }
      if (k >= 0 && keys_.size() < kSmallCap) {
        keys_.push_back(k);
        vals_.emplace_back();
        if (inserted) *inserted = true;
        return vals_.back();
      }
      promote_(k);
    }
    if ((size_t)k >= has_.size()) {
      vals_.resize((size_t)k + 1);
      has_.resize((size_t)k + 1, 0);
    }
    const bool fresh = !has_[(size_t)k];
    if (fresh) {
      has_[(size_t)k] = 1;
      keys_.push_back(k);
    }
    if (inserted) *inserted = fresh;
    return vals_[(size_t)k];
  }
  V& operator[](int32_t k) { return slot_(k, nullptr); }
  void erase(int32_t k) {
    if (dense_) {
      if (k >= 0 && (size_t)k < has_.size()) has_[(size_t)k] = 0;
      return;
    }
    for (size_t i = 0; i < keys_.size(); ++i) {
      if (keys_[i] == k) {
        keys_[i] = keys_.back();
        keys_.pop_back();
        vals_[i] = std::move(vals_.back());
        vals_.pop_back();
        return;
      }
    }
  }
};

// Key-only DenseTileMap (erase is unused, so keys_ holds unique entries).
struct DenseTileSet : private DenseTileMap<uint8_t> {
  bool count(int32_t k) const { return DenseTileMap::count(k); }
  bool insert(int32_t k) {
    bool inserted = false;
    slot_(k, &inserted) = 1;
    return inserted;
  }
  size_t size() const { return keys_.size(); }
  auto begin() const { return keys_.begin(); }
  auto end() const { return keys_.end(); }
};
}  // namespace

double block_cold_log1p(double x) noexcept { return std::log1p(x); }
double block_cold_exp(double x) noexcept { return std::exp(x); }

struct BlockGen {
  using K = blk::K;
  using Instr = blk::Instr;
  Emitter& e;
  const Op& op;
  OpId oi;
  int depth;
  const CachedBlockPlan& cp;
  const blk::Prog& p;
  const BlockLoopPlan& plan;
  const int W;

  mj::Builder& b() { return e.b(); }
  Value ci(int64_t x) { return e.ci(x); }
  Value cf(double x) { return e.cf(x); }

  // --- the bank ---------------------------------------------------------
  Value bank;
  // kAliasBlockBank for a stack bank, class 0 for a heap one (see
  // kAliasFrame); set by emit_setup, before any access to the bank.
  mj::MemTag bank_tag;
  int32_t n_sh = 0;
  int32_t mask0 = 0;  // first mask tile (one per shadow write)
  Value tile_addr(int32_t t) {
    return b().add(bank, ci((int64_t)t * kTileBytes));
  }
  // Lane i of every tile sits at the same offset from its tile, so one
  // pointer per lane serves all tiles: tile t is a constant offset from it.
  Value lane_ptr(Value i) { return b().add(bank, b().shl(i, ci(3))); }
  Value lane_ld(Type ty, int32_t t, Value i) {
    return b().load(ty, lane_ptr(i), (int32_t)(t * kTileBytes), bank_tag);
  }
  void lane_st(Value v, int32_t t, Value i) {
    b().store(v, lane_ptr(i), (int32_t)(t * kTileBytes), bank_tag);
  }
  // Tags of a block's accesses to vals and adj (see kAliasFrame): anywhere
  // in v's slots, or in its adjoint cell's first L(v) elements.
  mj::MemTag vals_tag(ValueId v) const { return e.vrun(e.voff(v), e.L(v)); }
  mj::MemTag cell_tag(ValueId v) const { return e.arun(e.coff(v), e.L(v)); }
  // The adj element at byte offset byte_off (a commit's carried cell).
  mj::MemTag adj_word(int64_t byte_off) const {
    return e.atag(byte_off / 8, byte_off / 8 + 1);
  }

  // Runtime 1D dynamic buffer bases & lengths loaded in the loop prologue
  // (empty on all static loops).
  std::vector<Value> dyn_ptr_;
  std::vector<Value> dyn_len_;
  // Loop invariants: the scalar that fills each invariant tile.
  DenseTileMap<Value> inv;
  Value lp_adj;

  // Lane offsets 0, 1, ..., W - 1 as a vector.
  Value lane_iota;

  // The tile programs' runs: [first, last) instruction ranges, fused when
  // every instruction in it is simple and shares the same arm guard mask.
  struct Run {
    size_t first, last;
    bool fused;
    uint16_t guards;
  };
  Value guards_ok_;
  bool use_guards_ = false;
  std::vector<Run> runs;
  std::vector<int> run_of;  // per instruction
  // Per tile: smallest static upper bound `blen` already proven (exact int in
  // [0, blen)) for all lanes 0..n by an earlier unconditional, unguarded run in
  // the current emit_tiles() call.
  DenseTileMap<int64_t> validated_idx_limit;

  // Per tile: whether code outside a run (or the commit) reads it.
  std::vector<DenseTileSet> reader_runs;
  std::vector<uint8_t> always_store;
  bool iv_in_memory = false;
  // Per shadow: the fused run index that writes it from -0.0 in a register
  // (-1 if the block must fill the shadow tile first).
  std::vector<uint8_t> sh_in_reg;
  std::vector<int32_t> sh_writer_run;
  // The whole body (or its chunk_run fused runs) commits / reduces sums in
  // registers instead of spilling every tile to the bank.
  bool fuse_commit = false;
  // True only when runs.size() == 1 && runs[0].fused && fuse_commit (partial
  // blocks and non-chunk loops fuse commit_lane inside fused_run).
  bool single_run_commit = false;
  // ... and a full block of a chunk-reduce loop sums in registers.
  bool fuse_chunk = false;
  // ... and at least one scatter runs inline inside chunk_run (no lane can
  // fail and that scatter does not conflict with any other scatter/shadow).
  bool chunk_scatter = false;
  bool no_scatter = false;  // while emitting relanes (skip inline scatters)
  // Per instruction in p.code: 1 if AccIndex scatters inline (non-conflicting
  // and no_lane_fails()); 0 if deferred to commit_deferred.
  std::vector<uint8_t> scatter_inline;
  bool has_inline_scatter = false;
  bool has_deferred_scatter = false;
  // Active-If mask state during emit_tiles (1-register uint64_t per cond).
  Value if_masks_ptr;
  std::vector<uint8_t> if_cond_ready;
  int32_t cur_if_cond_tile = -1;
  int32_t cur_if_slot = -1;
  bool cur_if_want_true = false;
  Value cur_if_n;
  // Per-sum chunk_run plan: populated before emit_setup/chunk_run.
  struct ChunkSum {
    int32_t t = -1;
    int32_t mask = -1;      // mask tile for partial shadow, or -1
    int32_t prod_run = -1;  // run index producing t, or -1 (invariant)
    bool is_target = false;
    bool partial = false;
    bool in_reg = false;  // accumulated in registers inside prod_run
  };
  std::vector<ChunkSum> chunk_sums;

  // --- classification ---------------------------------------------------
  static bool simple_unary(uint16_t sub) {
    switch ((UnaryOp)sub) {
      case UnaryOp::Neg:
      case UnaryOp::Sqrt:
      case UnaryOp::Square:
      case UnaryOp::Fabs:
      case UnaryOp::Inv:
      case UnaryOp::Not:
      case UnaryOp::Floor:
      case UnaryOp::Ceil:
      case UnaryOp::Trunc:
      case UnaryOp::Round:
      case UnaryOp::INeg:
        return true;
      default:
        return false;
    }
  }
  static bool simple_binary(uint16_t sub) {
    switch ((BinaryOp)sub) {
      case BinaryOp::Add:
      case BinaryOp::Sub:
      case BinaryOp::Mul:
      case BinaryOp::Div:
      case BinaryOp::And:
      case BinaryOp::Or:
      case BinaryOp::Fmax:
      case BinaryOp::Fmin:
      case BinaryOp::IAdd:
      case BinaryOp::ISub:
      case BinaryOp::IMul:
        return true;
      default:
        return false;
    }
  }
  // The unary_pullback_of laws that lane_instr computes inline.
  static bool inline_unary_pb(UnaryOp u) {
    return has_inline_unary_pullback(u) && u != UnaryOp::Erfc;
  }
  // Whether I runs inside a fused run (as lane arithmetic). Every block
  // that this lowering runs is a full one (full = true in run_tiles), so an
  // instruction with a callout calls it.
  static bool inline_poly_unary(UnaryOp u) noexcept {
    switch (u) {
      case UnaryOp::Exp:
        return block_math::BlockMathPolicy::describe(
                   block_math::BlockMathOp::Exp)
                   .eval == block_math::BlockMathEval::Poly;
      case UnaryOp::Log1p:
        return block_math::BlockMathPolicy::describe(
                   block_math::BlockMathOp::Log1p)
                   .eval == block_math::BlockMathEval::Poly;
      default:
        return false;
    }
  }
  bool inline_ok(const Instr& I) const {
    switch (I.k) {
      case K::Unary:
        return (!I.callout && simple_unary(I.sub)) ||
               (inline_poly_unary((UnaryOp)I.sub) && e.explicit_fma_ok() &&
                !p.has_if_mask && !use_guards_);
      case K::Binary:
        return !I.callout && simple_binary(I.sub);
      case K::BinVS:
      case K::BinSV:
      case K::Fma:
        return I.flag != 4 || e.explicit_fma_ok();
      case K::Cmp:
      case K::Select:
      case K::Copy:
      case K::Bool:
      case K::CastI32:
      case K::Extract:
      case K::CheckIndex:
      case K::Reject:
      case K::RejectNonFinite:
      case K::AdjZero:
      case K::AccAdd:
      case K::AccLp:
      case K::AccSelect:
      case K::AccTernary:
      case K::AccIndex:
        return true;
      case K::AccBinary:
        // MultiplyLog with an inactive a: db += t a / b, no log.
        return inline_binary_pb((BinaryOp)I.sub) ||
               ((BinaryOp)I.sub == BinaryOp::MultiplyLog && I.da == p.sink);
      case K::AccUnary:
        return !I.callout && inline_unary_pb((UnaryOp)I.sub);
      case K::LogMix:
      case K::AccLogMix:
      case K::IfBegin:
      case K::IfEnd:
        return false;
    }
    return false;
  }
  // The binary_pullback_of laws that lane_instr computes inline.
  static bool inline_binary_pb(BinaryOp o) {
    return o == BinaryOp::Add || o == BinaryOp::Sub || o == BinaryOp::Mul ||
           o == BinaryOp::Div || o == BinaryOp::Fmax || o == BinaryOp::Fmin;
  }
  // Tiles that I reads (destinations it adds onto included).
  static void reads_of(const Instr& I, std::vector<int32_t>& r) {
    r.clear();
    if (I.k == K::IfBegin) {
      if (I.a >= 0) r.push_back(I.a);
      return;
    }
    if (I.k == K::IfEnd) return;
    for (int32_t t : {I.a, I.b, I.c, I.d})
      if (t >= 0) r.push_back(t);
    if (I.k == K::AccLogMix && I.y >= 0) r.push_back(I.y);
    if (I.k == K::AccSelect && I.d >= 0) r.pop_back();  // d is a mask index
    switch (I.k) {
      case K::AccAdd:
      case K::AccLp:
      case K::AccSelect:
        if (!I.asg) r.push_back(I.da);
        break;
      case K::AccTernary:
        if ((I.flag & 4) && !(I.asg & 1)) r.push_back(I.da);
        if ((I.flag & 8) && !(I.asg & 2)) r.push_back(I.db);
        if ((I.flag & 16) && !(I.asg & 4)) r.push_back(I.dc);
        break;
      case K::AccUnary:
        r.push_back(I.da);
        break;
      case K::AccBinary:
        r.push_back(I.da);
        r.push_back(I.db);
        break;
      case K::AccLogMix:
        r.push_back(I.da);
        r.push_back(I.db);
        r.push_back(I.dc);
        break;
      default:
        break;
    }
  }
  bool is_shadow(int32_t t) const {
    return t >= p.shadow0 && t < p.shadow0 + n_sh;
  }

  BlockGen(Emitter& em, const Op& o, OpId oi_, int d, const CachedBlockPlan& c)
      : e(em),
        op(o),
        oi(oi_),
        depth(d),
        cp(c),
        p(c.prog),
        plan(c.plan),
        W(em.W_) {
    n_sh = (int32_t)plan.shadow_writes.size();
    mask0 = p.ntiles;
  }

  void plan_runs() {
    const size_t n = p.code.size();
    use_guards_ = false;
    if (!p.guards.empty()) {
      for (const Instr& I : p.code) {
        if (I.guards != 0 && !inline_ok(I)) {
          use_guards_ = true;
          break;
        }
      }
    }
    run_of.assign(n, -1);
    for (size_t i = 0; i < n;) {
      const bool f = inline_ok(p.code[i]);
      const uint16_t g = use_guards_ ? p.code[i].guards : 0;
      size_t j = i + 1;
      auto is_heavy_inline = [](const Instr& I) {
        return I.k == K::Unary && ((UnaryOp)I.sub == UnaryOp::Log1p ||
                                   (UnaryOp)I.sub == UnaryOp::Exp);
      };
      if (f && is_heavy_inline(p.code[i])) {
        // Isolate heavy inline transcendentals into their own fused run so
        // they get the full 16-YMM register file without spilling chunk sums.
      } else if (f)
        while (j < n && inline_ok(p.code[j]) && !is_heavy_inline(p.code[j]) &&
               (!use_guards_ || p.code[j].guards == g))
          ++j;
      else if (g != 0)
        // Non-fused guarded ops share a run only with the same guard mask.
        while (j < n && !inline_ok(p.code[j]) && p.code[j].guards == g) ++j;
      runs.push_back(Run{i, j, f, g});
      for (size_t k = i; k < j; ++k) run_of[k] = (int)runs.size() - 1;
      i = j;
    }
    const int32_t nt = p.ntiles + n_sh;
    reader_runs.assign((size_t)nt, {});
    always_store.assign((size_t)nt, 0);
    std::vector<int32_t> r;
    for (size_t i = 0; i < n; ++i) {
      reads_of(p.code[i], r);
      for (int32_t t : r) reader_runs[(size_t)t].insert(run_of[i]);
      const Instr& I = p.code[i];
      if (I.k == K::AccIndex) {  // the commit reads them
        always_store[(size_t)I.a] = 1;
        // The commit computes an index that is the loop variable.
        if (I.b != p.iv) always_store[(size_t)I.b] = 1;
      }
    }
    for (int32_t t : p.target_tiles) always_store[(size_t)t] = 1;
    // Guard conditions must be in memory unless loop-invariant.
    if (use_guards_) {
      for (const auto& G : p.guards)
        if (G.cond >= 0 && (size_t)G.cond < always_store.size())
          always_store[(size_t)G.cond] = 1;
    }
    // The loop variable's tile: in memory when a call or the commit reads
    // it; fused runs compute it.
    if (p.iv >= 0) {
      iv_in_memory = always_store[(size_t)p.iv] != 0;
      for (int r : reader_runs[(size_t)p.iv])
        if (!runs[(size_t)r].fused) iv_in_memory = true;
    }
    for (int32_t k = 0; k < n_sh; ++k) {
      always_store[(size_t)(p.shadow0 + k)] = 1;
      always_store[(size_t)(mask0 + k)] = 1;
    }
    // A shadow whose sole writer is a fused run (and is non-partial with
    // shadow_fill) needs no initial -0.0 fill: each step starts from -0.0 in
    // a register and writes the shadow's lanes.
    sh_in_reg.assign((size_t)n_sh, 0);
    sh_writer_run.assign((size_t)n_sh, -1);
    if (!p.has_if_mask) {
      std::vector<int> sh_writer((size_t)n_sh, -1);
      std::vector<int> sh_count((size_t)n_sh, 0);
      for (size_t i = 0; i < n; ++i) {
        const Instr& I = p.code[i];
        for (int32_t d : {I.da, I.db, I.dc}) {
          if (is_shadow(d)) {
            const size_t k = (size_t)(d - p.shadow0);
            sh_writer[k] = run_of[i];
            ++sh_count[k];
          }
        }
      }
      for (int32_t k = 0; k < n_sh; ++k) {
        if (p.shadow_fill[(size_t)k] && !p.shadow_partial[(size_t)k] &&
            sh_count[(size_t)k] == 1 && sh_writer[(size_t)k] >= 0 &&
            runs[(size_t)sh_writer[(size_t)k]].fused &&
            runs[(size_t)sh_writer[(size_t)k]].guards == 0) {
          sh_in_reg[(size_t)k] = 1;
          sh_writer_run[(size_t)k] = sh_writer[(size_t)k];
        }
      }
    }
    const int32_t cell0 = p.shadow0 - (int32_t)plan.cell_tiles.size();
    for (int32_t t = cell0; t < p.shadow0; ++t) always_store[(size_t)t] = 1;
    // Active-If condition tiles must live in memory for mask evaluation.
    for (int32_t ct : p.if_conds)
      if (ct >= 0 && (size_t)ct < always_store.size())
        always_store[(size_t)ct] = 1;
  }
  bool live_out(int32_t t, int run) const {
    if (always_store[(size_t)t]) return true;
    for (int r : reader_runs[(size_t)t])
      if (r != run) return true;
    return false;
  }

  // --- lane arithmetic ----------------------------------------------------
  // Splats of the constants that lane code uses most, made once before a
  // fused loop so that its steps do not build them again (vsplat reads
  // them while the loop is emitted).
  SmallMap<uint64_t, Value> vconst;
  void prime_vconst() {
    auto add = [&](double x) {
      uint64_t k;
      std::memcpy(&k, &x, 8);
      vconst[k] = b().splat(cf(x));
    };
    for (double x : {kInf, -0.0, 0.0, 1.0}) add(x);
    for (const Instr& I : p.code) {
      if ((I.k == K::Unary && (UnaryOp)I.sub == UnaryOp::INeg) ||
          ((I.k == K::Binary || I.k == K::BinVS || I.k == K::BinSV) &&
           ((BinaryOp)I.sub == BinaryOp::IAdd ||
            (BinaryOp)I.sub == BinaryOp::ISub))) {
        for (double x : {2147483647.0, -2147483648.0, 4294967296.0}) add(x);
        break;
      }
    }
  }
  Value vsplat(double x) {
    uint64_t k;
    std::memcpy(&k, &x, 8);
    const auto it = vconst.find(k);
    return it != vconst.end() ? it->second : b().splat(cf(x));
  }
  Value as01(Value mask) { return b().vselect(mask, vsplat(1.0), vsplat(0.0)); }

  // An Extract's vals (false) or an AccIndex's adj cell (true), by its byte
  // offset.
  using PtrKey = std::pair<bool, int64_t>;
  static PtrKey ptr_key(const Emitter& em, const Instr& I) {
    const ValueId v{I.v};
    return I.k == K::Extract ? PtrKey{false, em.voff(v) * 8}
                             : PtrKey{true, em.coff(v) * 8};
  }
  // Checks that wait for one branch, at the end of a step or of several:
  // the lanes that fail (OR of masks) and the lanes that pass (AND). Only a
  // check that guards no memory access waits (lane_index never does), and
  // only where a failing lane replays every lane after the last branch.
  struct Pend {
    Value bad, ok;
  };
  // One fused iteration: the vector of each tile that the run has, by tile.
  // Proven exact int32_t range [lo, hi] (may_neg0 tracks -0.0).
  struct IRange {
    int64_t lo, hi;
    bool may_neg0;
  };
  struct Iter {
    DenseTileMap<Value> cur;
    DenseTileSet wrote;
    Value i;  // lane offset (i64)
    Value s;  // the block's first trip (i64, from 0)
    Value n;  // lanes in the block (i64)
    mj::Block fail;
    std::vector<Value> fail_args;
    DenseTileMap<Value> splats;  // invariants, splatted before the loop
    // Tiles that hold the loop variable plus a constant, and the loop
    // variable of lane 0 (i64): such an index needs no conversion.
    DenseTileMap<int64_t> aff;
    DenseTileMap<IRange> irange;
    Value iv_int;
    // Consecutive reads and scatters at the loop variable: per array (see
    // PtrKey), its element of trip lo + s (made before the loop, by
    // run_ptrs), and its element of lane i0 of this trip of the loop, which
    // `ptrs` shares across the trip's steps; this step's lanes start
    // lane_off after i0. Loads and stores take the rest as an offset.
    const SmallMap<PtrKey, Value>* pre = nullptr;
    SmallMap<PtrKey, Value>* ptrs = nullptr;
    Value i0;
    int64_t lane_off = 0;
    // The bank's lane i0 (lane_ptr), when the step's tile accesses use it.
    Value bank_i0;
    // Tiles that hold 1.0 where a vector mask is set and 0.0 elsewhere (a
    // Cmp, Bool, And, Or or Not), and the mask: a test of the tile against
    // zero reads the mask instead.
    DenseTileMap<Value> mask;
    // The step's checks, when they wait (see Pend); null: each branches.
    Pend* pend = nullptr;
    // Active-If arm mask for the step's W lanes (invalid outside active If).
    DenseTileMap<int64_t> checked_idx;
    Value active_mask;
    int32_t cell0 = -1;
    // Active lanes in this step (0 means full W; 4 for AVX-512 partial tail).
    int step_lanes = 0;
  };
  int lanes_of(const Iter& it) const {
    return it.step_lanes > 0 ? it.step_lanes : W;
  }
  bool is_local_cell(int32_t t) const {
    const int32_t cell0 = p.shadow0 - (int32_t)plan.cell_tiles.size();
    return t >= cell0 && t < p.shadow0;
  }
  Value mask_cell_set(Iter& it, int32_t dst, Value nv) {
    if (!it.active_mask.valid() || !is_local_cell(dst)) return nv;
    return b().vselect(it.active_mask, nv, get(it, dst));
  }
  // Iter::pre for the consecutive Extracts and AccIndex scatters of
  // instructions [first, last).
  SmallMap<PtrKey, Value> run_ptrs(size_t first, size_t last, Value s) {
    SmallMap<PtrKey, Value> m;
    Value at;
    for (size_t k = first; k < last; ++k) {
      const Instr& I = p.code[k];
      if (!I.flag || I.law || (I.k != K::Extract && I.k != K::AccIndex))
        continue;
      const PtrKey key = ptr_key(e, I);
      if (m.count(key)) continue;
      if (!at.valid()) at = b().shl(b().add(lo_, s), ci(3));
      m[key] = b().add(b().add(key.first ? e.A_ : e.V_, ci(key.second)), at);
    }
    return m;
  }
  // The address of element aff after the step's loop variable in I's
  // array, as a base and an offset; false without Iter::pre.
  bool at_iv(Iter& it, const Instr& I, int64_t aff, Value* base,
             int32_t* disp) {
    if (!it.pre || !it.iv_int.valid()) return false;
    const auto pp = it.pre->find(ptr_key(e, I));
    if (pp == it.pre->end()) return false;
    const int64_t d = (it.lane_off + aff) * 8;
    if (d < INT32_MIN || d > INT32_MAX) return false;
    Value& slot = (*it.ptrs)[pp->first];
    if (!slot.valid()) slot = b().add(pp->second, b().shl(it.i0, ci(3)));
    *base = slot;
    *disp = (int32_t)d;
    return true;
  }
  // A constant tile's value (from p.consts or compile-time p.splats).
  bool const_tile_val(int32_t t, double* out) const {
    for (const auto& k : p.consts)
      if (k.tile == t) return *out = k.c, true;
    for (const auto& s : p.splats)
      if (s.tile == t) {
        const auto it = e.fn_consts_.vals.find(s.v);
        if (it != e.fn_consts_.vals.end()) return *out = it->second, true;
      }
    return false;
  }
  bool int_const(int32_t t, int64_t* c) const {
    double v = 0.0;
    if (!const_tile_val(t, &v) || !(std::fabs(v) <= 2147483648.0) ||
        v != (double)(int64_t)v)
      return false;
    return *c = (int64_t)v, true;
  }
  bool irange_of(const Iter& it, int32_t t, IRange* out) const {
    if (const IRange* r = it.irange.get(t)) return *out = *r, true;
    double v = 0.0;
    if (!const_tile_val(t, &v) ||
        !(v >= (double)INT32_MIN && v <= (double)INT32_MAX) ||
        v != (double)(int64_t)v)
      return false;
    return *out = IRange{(int64_t)v, (int64_t)v, std::signbit(v)}, true;
  }
  void set_ir(Iter& it, int32_t t, Value v, IRange r) {
    set(it, t, v);
    it.irange[t] = r;
  }
  // The loop variable of the step's lanes: lo + s + i, as i64 and as the
  // tile's vector.
  void set_iv(Iter& it) {
    if (p.iv < 0) return;
    it.iv_int = b().add(b().add(lo_, it.s), it.i);
    it.splats.erase(p.iv);
    it.cur[p.iv] = b().add(b().splat(b().i64_to_f64(it.iv_int)), lane_iota);
    it.aff[p.iv] = 0;
    it.irange[p.iv] = IRange{iv_lo_, iv_hi_, false};
  }
  Value get(Iter& it, int32_t t) {
    if (const Value* c = it.cur.get(t)) return *c;
    if (const Value* sp = it.splats.get(t)) return *sp;
    // An invariant that no instruction of the run reads (a target that adds
    // it as it is): setup fills its bank tile only when something reads the
    // tile there.
    if (const Value* iv = inv.get(t)) return it.splats[t] = b().splat(*iv);
    const Value v = it.bank_i0.valid() ? b().load(Type::F64V, it.bank_i0,
                                                  step_disp(it, t), bank_tag)
                                       : lane_ld(Type::F64V, t, it.i);
    it.cur[t] = v;
    return v;
  }
  void set(Iter& it, int32_t t, Value v) {
    it.cur[t] = v;
    it.wrote.insert(t);
    it.mask.erase(t);
    it.irange.erase(t);
  }
  void set_mask(Iter& it, int32_t t, Value m) {
    set(it, t, as01(m));
    it.mask[t] = m;
  }
  // The lanes of tile t that are not zero.
  Value nonzero(Iter& it, int32_t t) {
    if (const Value* m = it.mask.get(t)) return *m;
    return b().cmp(Cond::Ne, get(it, t), vsplat(0.0));
  }
  // Tile t's lanes of the step, from Iter::bank_i0.
  int32_t step_disp(const Iter& it, int32_t t) const {
    return (int32_t)(t * kTileBytes + it.lane_off * 8);
  }
  void step_st(Iter& it, Value v, int32_t t) {
    if (it.bank_i0.valid())
      b().store(v, it.bank_i0, step_disp(it, t), bank_tag);
    else
      lane_st(v, t, it.i);
  }
  void fail_if(Iter& it, Value bad /* i32 */) {
    const mj::Block cont = e.block();
    b().br_cond(bad, it.fail, it.fail_args, cont, {});
    b().set_block(cont);
  }
  // i32 condition: any lane set in `v` (!want_all) or not every lane set
  // (want_all), masked to `sl` lanes when sl < W.
  Value mask_bad(Value v, int sl, bool want_all) {
    if (sl < W) {
      const int32_t m = (1 << sl) - 1;
      return b().cmp(Cond::Ne, b().band(b().movemask(v), e.ci32(m)),
                     e.ci32(want_all ? m : 0));
    }
    return want_all ? b().cmp(Cond::Eq, b().all(v), e.ci32(0)) : b().any(v);
  }
  // Fails where vector mask `bad` is set / where `ok` is not.
  void fail_any(Iter& it, Value bad) {
    if (!it.pend) return fail_if(it, mask_bad(bad, lanes_of(it), false));
    Value& x = it.pend->bad;
    x = x.valid() ? b().bor(x, bad) : bad;
  }
  void fail_unless(Iter& it, Value ok) {
    if (!it.pend) return fail_if(it, mask_bad(ok, lanes_of(it), true));
    Value& x = it.pend->ok;
    x = x.valid() ? b().band(x, ok) : ok;
  }
  // The one branch of the checks that waited.
  void flush(Iter& it, Pend& pd) {
    const int sl = lanes_of(it);
    Value c;
    if (pd.bad.valid()) c = mask_bad(pd.bad, sl, false);
    if (pd.ok.valid()) {
      const Value no = mask_bad(pd.ok, sl, true);
      c = c.valid() ? b().bor(c, no) : no;
    }
    pd = Pend{};
    if (c.valid()) fail_if(it, c);
  }
  // Emit a simple counted loop i = start, start + step, ... while i < n.
  // Returns the final i when `out_end` is true (used for W > 4 vector tails).
  Value for_lanes_from(Value start, Value n, int64_t step,
                       FunctionRef<void(Value)> body_fn, bool cond_le = false,
                       bool need_end = false) {
    const mj::Block head = e.block({Type::I64}), body = e.block(),
                    done = need_end ? e.block({Type::I64}) : e.block();
    b().br(head, {start});
    b().set_block(head);
    const Value i = b().param(head, 0);
    const Value go = cond_le ? b().cmp(Cond::Le, b().add(i, ci(step)), n)
                             : b().cmp(Cond::Lt, i, n);
    b().br_cond(go, body, {}, done,
                need_end ? std::vector<Value>{i} : std::vector<Value>{});
    b().set_block(body);
    body_fn(i);
    b().br(head, {b().add(i, ci(step))});
    b().set_block(done);
    return need_end ? b().param(done, 0) : Value{};
  }
  void for_lanes(Value n, int64_t step, FunctionRef<void(Value)> body_fn) {
    for_lanes_from(ci(0), n, step, body_fn);
  }
  // Collect params [first, first + count) of block `blk`.
  std::vector<Value> blk_params(mj::Block blk, size_t first, size_t count) {
    std::vector<Value> out;
    out.reserve(count);
    for (size_t k = 0; k < count; ++k)
      out.push_back(b().param(blk, (int)(first + k)));
    return out;
  }
  static std::vector<Type> carry_types(size_t n) {
    std::vector<Type> types{Type::I64};
    types.insert(types.end(), n, Type::F64);
    return types;
  }
  static std::vector<Value> prepend_val(Value first,
                                        const std::vector<Value>& rest) {
    std::vector<Value> out{first};
    out.insert(out.end(), rest.begin(), rest.end());
    return out;
  }
  DenseTileMap<Value> collect_run_splats(size_t first, size_t last) {
    DenseTileMap<Value> splats;
    std::vector<int32_t> r;
    for (size_t k = first; k < last; ++k) {
      reads_of(p.code[k], r);
      for (int32_t t : r)
        if (const Value* iv = inv.get(t); iv && !splats.count(t))
          splats[t] = b().splat(*iv);
    }
    return splats;
  }
  void store_deferred_scatters(Iter& it, size_t first, size_t last,
                               DenseTileSet& stored) {
    for (size_t k = first; k < last; ++k) {
      const Instr& I = p.code[k];
      if (I.k != K::AccIndex || scatter_inline[k]) continue;
      if (stored.insert(I.a)) step_st(it, get(it, I.a), I.a);
      if (I.b != p.iv && stored.insert(I.b)) step_st(it, get(it, I.b), I.b);
    }
  }
  void update_aff(Iter& it, const Instr& I, bool is_add) {
    int64_t c = 0;
    if (it.aff.count(I.a) && int_const(I.b, &c))
      it.aff[I.y] = it.aff[I.a] + (is_add ? c : -c);
    else if (is_add && it.aff.count(I.b) && int_const(I.a, &c))
      it.aff[I.y] = it.aff[I.b] + c;
  }
  // Whether tile `t` is already proven to hold exact integers in [0, bound).
  bool idx_proven(const Iter& it, int32_t t, int64_t bound) const {
    if (it.active_mask.valid()) return false;
    if (const int64_t* lim = validated_idx_limit.get(t); lim && *lim <= bound)
      return true;
    if (const int64_t* lim = it.checked_idx.get(t); lim && *lim <= bound)
      return true;
    return false;
  }
  void record_idx_proven(DenseTileMap<int64_t>& m, int32_t t, int64_t bound) {
    if (int64_t* lim = m.get(t)) {
      if (bound < *lim) *lim = bound;
    } else {
      m[t] = bound;
    }
  }
  // The interpreter's index_in_bounds for each lane of raw: an exact int in
  // [0, size); the i64 index of lane j.
  Value lane_index(Iter& it, Value raw_v, int j, int64_t size) {
    const Value raw = b().extract(raw_v, j);
    const Value x = b().f64_to_i64(raw);
    const Value bad = b().bor(b().cmp(Cond::Ne, b().i64_to_f64(x), raw),
                              b().cmp(Cond::Uge, x, ci(size)));
    fail_if(it, bad);
    return x;
  }
  Value lane_index_v(Iter& it, Value raw_v, int j, Value size_v) {
    const Value raw = b().extract(raw_v, j);
    const Value x = b().f64_to_i64(raw);
    const Value bad = b().bor(b().cmp(Cond::Ne, b().i64_to_f64(x), raw),
                              b().cmp(Cond::Uge, x, size_v));
    fail_if(it, bad);
    return x;
  }

  void lane_binary(Iter& it, const Instr& I) {
    // An invariant operand's tile holds its value in every lane.
    const Value x = get(it, I.a), z = get(it, I.b);
    {
      const auto o = (BinaryOp)I.sub;
      if (o == BinaryOp::Add || o == BinaryOp::Sub)
        update_aff(it, I, o == BinaryOp::Add);
    }
    Value y;
    switch ((BinaryOp)I.sub) {
      case BinaryOp::Add:
        y = b().add(x, z);
        break;
      case BinaryOp::Sub:
        y = b().sub(x, z);
        break;
      case BinaryOp::Mul:
        y = b().mul(x, z);
        break;
      case BinaryOp::And:
        set_mask(it, I.y, b().band(nonzero(it, I.a), nonzero(it, I.b)));
        return;
      case BinaryOp::Or:
        set_mask(it, I.y, b().bor(nonzero(it, I.a), nonzero(it, I.b)));
        return;
      case BinaryOp::Fmax:
      case BinaryOp::Fmin:
        y = emit_extremum_value(
            b(), Type::F64V, [&](double c) { return vsplat(c); },
            (BinaryOp)I.sub == BinaryOp::Fmax, x, z);
        break;
      case BinaryOp::IAdd:
      case BinaryOp::ISub:
      case BinaryOp::IMul: {
        // int_arith(Add/Sub/Mul, to_int(x), to_int(z)): exact F64 ops when
        // proven in int32_t; otherwise wrap mod 2^32 and canonicalize -0.0.
        const auto bo = (BinaryOp)I.sub;
        IRange rx{}, rz{};
        const bool hx = irange_of(it, I.a, &rx), hz = irange_of(it, I.b, &rz);
        const Value tx = hx ? x : b().trunc(x), tz = hz ? z : b().trunc(z);
        const bool both = hx && hz;
        if (bo == BinaryOp::IMul) {
          if (both) {
            const int64_t p0 = rx.lo * rz.lo, p1 = rx.lo * rz.hi,
                          p2 = rx.hi * rz.lo, p3 = rx.hi * rz.hi;
            const int64_t lo = std::min({p0, p1, p2, p3}),
                          hi = std::max({p0, p1, p2, p3});
            if (lo >= INT32_MIN && hi <= INT32_MAX) {
              Value r = b().mul(tx, tz);
              if (lo <= 0 && hi >= 0 &&
                  (rx.may_neg0 || rz.may_neg0 || (rx.lo < 0 && rz.hi >= 0) ||
                   (rz.lo < 0 && rx.hi >= 0)))
                r = b().add(r, vsplat(0.0));
              return set_ir(it, I.y, r, {lo, hi, false});
            }
          }
          Value res = tx;
          for (int j = 0; j < lanes_of(it); ++j) {
            const Value p = b().mul(b().f64_to_i64(b().extract(tx, j)),
                                    b().f64_to_i64(b().extract(tz, j)));
            res = b().insert(
                res, b().i64_to_f64(b().ashr(b().shl(p, ci(32)), ci(32))), j);
          }
          return set_ir(it, I.y, res, {INT32_MIN, INT32_MAX, false});
        }
        const bool is_add = bo == BinaryOp::IAdd;
        Value s = is_add ? b().add(tx, tz) : b().sub(tx, tz);
        const int64_t lo = both ? (is_add ? rx.lo + rz.lo : rx.lo - rz.hi) : 0;
        const int64_t hi = both ? (is_add ? rx.hi + rz.hi : rx.hi - rz.lo) : 0;
        if (both && lo >= INT32_MIN && hi <= INT32_MAX) {
          update_aff(it, I, is_add);
          if (lo <= 0 && hi >= 0 &&
              (is_add ? (rx.may_neg0 && rz.may_neg0) : rx.may_neg0))
            s = b().add(s, vsplat(0.0));
          return set_ir(it, I.y, s, {lo, hi, false});
        }
        if (!both || hi > INT32_MAX)
          s = b().vselect(b().cmp(Cond::Gt, s, vsplat(2147483647.0)),
                          b().sub(s, vsplat(4294967296.0)), s);
        if (!both || lo < INT32_MIN)
          s = b().vselect(b().cmp(Cond::Lt, s, vsplat(-2147483648.0)),
                          b().add(s, vsplat(4294967296.0)), s);
        return set_ir(it, I.y, b().add(s, vsplat(0.0)),
                      {INT32_MIN, INT32_MAX, false});
      }
      default:
        y = b().div(x, z);
        break;
    }
    set(it, I.y, y);
  }

  // Address (ptr, disp) for a consecutive Extract or AccIndex at ix[0].
  void contig_addr(Iter& it, const Instr& I, Value arr, int64_t off, Value ix,
                   bool need_p0, Value* ptr, int32_t* disp) {
    const int64_t* af = it.aff.get(I.k == K::Extract ? I.a : I.b);
    if (af && at_iv(it, I, *af, ptr, disp)) {
      if (need_p0 && *disp != 0) {
        *ptr = b().add(*ptr, ci(*disp));
        *disp = 0;
      }
      return;
    }
    Value at;
    if (af && it.iv_int.valid()) {
      at = it.iv_int;
      off += *af * 8;
    } else {
      at = b().f64_to_i64(b().extract(ix, 0));
    }
    if (!need_p0 && off >= INT32_MIN && off <= INT32_MAX) {
      *ptr = b().add(arr, b().shl(at, ci(3)));
      *disp = (int32_t)off;
    } else {
      *ptr =
          b().add(off == 0 ? arr : b().add(arr, ci(off)), b().shl(at, ci(3)));
      *disp = 0;
    }
  }

  void lane_extract(Iter& it, const Instr& I) {
    const ValueId base{I.v};
    const bool is_dyn = I.law != 0;
    const Value bp =
        is_dyn ? dyn_ptr_[(size_t)I.c] : b().add(e.V_, ci(e.voff(base) * 8));
    const mj::MemTag tag = is_dyn ? mj::MemTag{} : vals_tag(base);
    const Value ix = get(it, I.a);
    const int sl = lanes_of(it);
    if (I.flag) {
      // Consecutive elements from ix[0], the loop variable plus a constant:
      // the contig check at entry proved every trip's index in bounds.
      Value pb;
      int32_t disp = 0;
      if (is_dyn) {
        contig_addr(it, I, bp, 0, ix, sl < W, &pb, &disp);
      } else {
        contig_addr(it, I, e.V_, e.voff(base) * 8, ix, sl < W, &pb, &disp);
      }
      if (sl < W) {
        Value y = b().splat(b().load(Type::F64, pb, 0, tag));
        for (int j = 1; j < sl; ++j)
          y = b().insert(y, b().load(Type::F64, pb, j * 8, tag), j);
        set(it, I.y, y);
      } else {
        set(it, I.y, b().load(Type::F64V, pb, disp, tag));
      }
      return;
    }
    std::vector<Value> idx;
    if (is_dyn) {
      const Value dlen = dyn_len_[(size_t)I.c];
      for (int j = 0; j < sl; ++j) idx.push_back(lane_index_v(it, ix, j, dlen));
    } else {
      const int64_t blen = e.L(base);
      const bool proven = idx_proven(it, I.a, blen);
      for (int j = 0; j < sl; ++j)
        idx.push_back(proven ? b().f64_to_i64(b().extract(ix, j))
                             : lane_index(it, ix, j, blen));
      if (!proven && !it.active_mask.valid())
        record_idx_proven(it.checked_idx, I.a, blen);
    }
    Value y = b().splat(b().load_idx(Type::F64, bp, idx[0], 3, tag));
    for (int j = 1; j < sl; ++j)
      y = b().insert(y, b().load_idx(Type::F64, bp, idx[(size_t)j], 3, tag), j);
    set(it, I.y, y);
  }

  void lane_reject_nonfinite(Iter& it, const Instr& I) {
    const Value a = get(it, I.a);
    if (I.flag == 1 || I.flag == 2) {
      const Value ok = I.flag == 1
                           ? b().cmp(Cond::Lt, b().abs(a), vsplat(kInf))
                           : b().band(b().cmp(Cond::Ge, a, vsplat(0.0)),
                                      b().cmp(Cond::Le, a, vsplat(1.0)));
      if (!it.active_mask.valid()) return fail_unless(it, ok);
      // NaN also fails Ge/Lt/Gt negation: use !ok.
      const Value bad_v = b().cmp(
          Cond::Ne, b().vselect(ok, vsplat(0.0), vsplat(1.0)), vsplat(0.0));
      return fail_any(it, b().band(it.active_mask, bad_v));
    }
    const Value bad = b().cmp(Cond::Ne, a, a);
    fail_any(it, it.active_mask.valid() ? b().band(it.active_mask, bad) : bad);
  }

  void lane_acc_binary(Iter& it, const Instr& I) {
    const auto bo = (BinaryOp)I.sub;
    if (bo == BinaryOp::Fmax || bo == BinaryOp::Fmin) {
      emit_extremum_pullback(
          b(), Type::F64V, [&](double c) { return vsplat(c); },
          bo == BinaryOp::Fmax, I.law, get(it, I.a), get(it, I.b), get(it, I.d),
          I.da != p.sink, I.db != p.sink, [&] { return get(it, I.da); },
          [&] { return get(it, I.db); },
          [&](Value v) { set(it, I.da, mask_cell_set(it, I.da, v)); },
          [&](Value v) { set(it, I.db, mask_cell_set(it, I.db, v)); });
      return;
    }
    // binary_pullback_of: ca += pa, then cb += pb (or cb -= t for Sub).
    const Value t = get(it, I.d);
    Value pa, pb;
    bool sub_b = false;
    emit_binary_partials(
        b(), Type::F64V, [&](double c) { return vsplat(c); }, (BinaryOp)I.sub,
        I.law, t, [&] { return get(it, I.a); }, [&] { return get(it, I.b); },
        [&] { return get(it, I.c); }, nullptr, I.da != p.sink ? &pa : nullptr,
        I.db != p.sink ? &pb : nullptr, &sub_b);
    if (I.da != p.sink)
      set(it, I.da, mask_cell_set(it, I.da, b().add(get(it, I.da), pa)));
    if (I.db != p.sink)
      set(it, I.db,
          mask_cell_set(
              it, I.db,
              sub_b ? b().sub(get(it, I.db), pb) : b().add(get(it, I.db), pb)));
  }

  void lane_unary(Iter& it, const Instr& I) {
    const Value x = get(it, I.a);
    Value y;
    switch ((UnaryOp)I.sub) {
      case UnaryOp::Neg:
        y = b().neg(x);
        break;
      case UnaryOp::Sqrt:
        y = b().sqrt(x);
        break;
      case UnaryOp::Square:
        y = b().mul(x, x);
        break;
      case UnaryOp::Fabs:
        y = b().abs(x);
        break;
      case UnaryOp::Inv:
        y = b().div(vsplat(1.0), x);
        break;
      case UnaryOp::Not:
        set_mask(it, I.y, b().cmp(Cond::Eq, x, vsplat(0.0)));
        return;
      case UnaryOp::Floor:
        y = b().floor(x);
        break;
      case UnaryOp::Ceil:
        y = b().ceil(x);
        break;
      case UnaryOp::Trunc:
        y = b().trunc(x);
        break;
      case UnaryOp::Log1p: {
        // Fast path for u in [0, 1] matching jit_block_log1p bit-for-bit;
        // lanes outside [0, 1] (or NaN) call std::log1p per lane instead of
        // replaying the whole 64-lane block (e.g. student_t tails).
        const Value zero = vsplat(0.0);
        const Value ok = b().band(b().cmp(Cond::Ge, x, zero),
                                  b().cmp(Cond::Le, x, vsplat(1.0)));
        const Value xs = b().vselect(ok, x, zero);
        const auto me =
            mj::math::MathEmitter::vec(b(), W,
                                       block_math::BlockMathPolicy::use_fma(
                                           block_math::BlockMathOp::Log1p));
        const Value r = me.log1p_unit(xs);
        const Value fast = b().vselect(b().cmp(Cond::Eq, xs, zero), xs, r);
        const mj::Block cold = e.block({}, true);
        const mj::Block cont = e.block({Type::F64V});
        b().br_cond(b().all(ok), cont, {fast}, cold, {});
        b().set_block(cold);
        Value cv = fast;
        const int sl = lanes_of(it);
        for (int j = 0; j < sl; ++j) {
          const Value xl = b().extract(x, j);
          const Value ok_j = b().band(b().cmp(Cond::Ge, xl, cf(0.0)),
                                      b().cmp(Cond::Le, xl, cf(1.0)));
          const mj::Block fix = e.block({}, true);
          const mj::Block nxt = e.block({Type::F64V});
          b().br_cond(ok_j, nxt, {cv}, fix, {});
          b().set_block(fix);
          const Value yl = b().call((const void*)&block_cold_log1p,
                                    mj::sig_of(&block_cold_log1p), {xl}, true);
          b().br(nxt, {b().insert(cv, yl, j)});
          b().set_block(nxt);
          cv = b().param(nxt, 0);
        }
        b().br(cont, {cv});
        b().set_block(cont);
        y = b().param(cont, 0);
        break;
      }
      case UnaryOp::Exp: {
        const Value ok =
            b().cmp(Cond::Le, b().abs(x), vsplat(block_math::kExpNormalMaxAbs));
        const Value xs = b().vselect(ok, x, vsplat(0.0));
        const Value tab_ptr = ci(static_cast<int64_t>(
            reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)));
        const mj::MemTag tag_tab{15, true, true};
        const auto me = mj::math::MathEmitter::vec(
            b(), W,
            block_math::BlockMathPolicy::use_fma(block_math::BlockMathOp::Exp));
        const Value fast = me.exp_tab_no_tail(xs, tab_ptr, tag_tab);
        const mj::Block cold = e.block({}, true);
        const mj::Block cont = e.block({Type::F64V});
        b().br_cond(b().all(ok), cont, {fast}, cold, {});
        b().set_block(cold);
        Value cv = fast;
        const int sl = lanes_of(it);
        for (int j = 0; j < sl; ++j) {
          const Value xl = b().extract(x, j);
          const Value ok_j =
              b().cmp(Cond::Le, b().abs(xl), cf(block_math::kExpNormalMaxAbs));
          const mj::Block fix = e.block({}, true);
          const mj::Block nxt = e.block({Type::F64V});
          b().br_cond(ok_j, nxt, {cv}, fix, {});
          b().set_block(fix);
          const Value yl = b().call((const void*)&block_cold_exp,
                                    mj::sig_of(&block_cold_exp), {xl}, true);
          b().br(nxt, {b().insert(cv, yl, j)});
          b().set_block(nxt);
          cv = b().param(nxt, 0);
        }
        b().br(cont, {cv});
        b().set_block(cont);
        y = b().param(cont, 0);
        break;
      }
      case UnaryOp::INeg: {
        // int_negate(to_int(x)): INT32_MIN wraps to itself; canonicalize -0.0.
        IRange rx{};
        const bool hx = irange_of(it, I.a, &rx);
        const Value tx = hx ? x : b().trunc(x);
        Value r = b().neg(tx);
        if (!hx || rx.lo == INT32_MIN)
          r = b().vselect(b().cmp(Cond::Eq, tx, vsplat(-2147483648.0)), tx, r);
        if (!hx || (rx.lo <= 0 && rx.hi >= 0)) r = b().add(r, vsplat(0.0));
        return set_ir(it, I.y, r,
                      hx && rx.lo > INT32_MIN
                          ? IRange{-rx.hi, -rx.lo, false}
                          : IRange{INT32_MIN, INT32_MAX, false});
      }
      default:
        y = b().round(x);
        break;
    }
    set(it, I.y, y);
  }

  void lane_instr(Iter& it, const Instr& I) {
    switch (I.k) {
      case K::Unary:
        lane_unary(it, I);
        return;
      case K::Binary:
      case K::BinVS:
      case K::BinSV:
        lane_binary(it, I);
        return;
      case K::Fma: {
        Value x = get(it, I.a), z = get(it, I.b), c = get(it, I.c);
        if (I.flag == 4) {
          set(it, I.y, b().fma(x, z, c));
          return;
        }
        if (I.flag & 1) x = b().neg(x);
        if (I.flag & 2) c = b().neg(c);
        set(it, I.y, e.contracted(x, z, c));
        return;
      }
      case K::Cmp: {
        static const Cond conds[] = {Cond::Lt, Cond::Le, Cond::Gt,
                                     Cond::Ge, Cond::Eq, Cond::Ne};
        set_mask(it, I.y,
                 b().cmp(conds[I.flag < 6 ? I.flag : 5], get(it, I.a),
                         get(it, I.b)));
        return;
      }
      case K::Select: {
        IRange ra{}, rb{};
        const bool ok = irange_of(it, I.a, &ra) && irange_of(it, I.b, &rb);
        set(it, I.y, b().vselect(nonzero(it, I.c), get(it, I.a), get(it, I.b)));
        if (ok)
          it.irange[I.y] =
              IRange{std::min(ra.lo, rb.lo), std::max(ra.hi, rb.hi),
                     ra.may_neg0 || rb.may_neg0};
        return;
      }
      case K::Copy: {
        IRange ra{};
        const bool ok = irange_of(it, I.a, &ra);
        if (it.aff.count(I.a) && !is_local_cell(I.y)) it.aff[I.y] = it.aff[I.a];
        set(it, I.y, mask_cell_set(it, I.y, get(it, I.a)));
        if (ok && !is_local_cell(I.y)) it.irange[I.y] = ra;
        return;
      }
      case K::Bool:
        set_mask(it, I.y, nonzero(it, I.a));
        return;
      case K::CastI32: {
        IRange ra{};
        const bool ok = irange_of(it, I.a, &ra);
        const Value v = get(it, I.a);
        fail_unless(it,
                    b().band(b().cmp(Cond::Ge, v, vsplat((double)INT_MIN)),
                             b().cmp(Cond::Le, v, vsplat((double)INT_MAX))));
        return set_ir(it, I.y, b().trunc(v),
                      ok ? ra : IRange{INT32_MIN, INT32_MAX, true});
      }
      case K::CheckIndex: {
        const Value v = get(it, I.a);
        const Value ok =
            b().band(b().band(b().cmp(Cond::Ge, v, vsplat(1.0)),
                              b().cmp(Cond::Le, v, vsplat((double)I.aux))),
                     b().cmp(Cond::Eq, v, b().trunc(v)));
        fail_unless(it, ok);
        set(it, I.y, v);
        if ((int64_t)I.aux >= 1 && (int64_t)I.aux <= INT32_MAX)
          it.irange[I.y] = IRange{1, (int64_t)I.aux, false};
        return;
      }
      case K::Extract:
        lane_extract(it, I);
        return;
      case K::Reject: {
        // Fails where the tile is not zero (flag), or where it is zero.
        const Value bad = I.flag ? nonzero(it, I.a)
                                 : b().cmp(Cond::Eq, get(it, I.a), vsplat(0.0));
        if (it.active_mask.valid())
          fail_any(it, b().band(it.active_mask, bad));
        else if (!I.flag && it.mask.count(I.a))
          fail_unless(it, it.mask[I.a]);
        else
          fail_any(it, bad);
        return;
      }
      case K::RejectNonFinite:
        lane_reject_nonfinite(it, I);
        return;
      case K::AdjZero:
        set(it, I.da, mask_cell_set(it, I.da, vsplat(0.0)));
        return;
      case K::AccAdd: {
        const Value a = get(it, I.a);
        const Value nv = I.asg ? a : b().add(get(it, I.da), a);
        set(it, I.da, mask_cell_set(it, I.da, nv));
        return;
      }
      case K::AccLp: {
        const Value l = b().splat(lp_adj);
        const Value nv = I.asg ? l : b().add(get(it, I.da), l);
        set(it, I.da, mask_cell_set(it, I.da, nv));
        return;
      }
      case K::AccSelect: {
        const Value taken = I.flag
                                ? nonzero(it, I.c)
                                : b().cmp(Cond::Eq, get(it, I.c), vsplat(0.0));
        const Value m =
            it.active_mask.valid() ? b().band(it.active_mask, taken) : taken;
        const Value a = get(it, I.a);
        if (I.asg) {
          set(it, I.da,
              mask_cell_set(it, I.da, b().vselect(taken, a, vsplat(-0.0))));
        } else {
          const Value d = get(it, I.da);
          set(it, I.da, b().vselect(m, b().add(d, a), d));
        }
        if (I.d >= 0) {
          const int32_t mt = mask0 + I.d;
          set(it, mt, b().vselect(m, vsplat(1.0), get(it, mt)));
        }
        return;
      }
      case K::AccBinary:
        lane_acc_binary(it, I);
        return;
      case K::AccUnary: {
        // unary_pullback_of: acc += (or -=) the rule's term.
        if (I.da == p.sink) return;
        const Value t = get(it, I.c);
        const Value y = emit_unary_pullback_into(
            b(), Type::F64V, [&](double c) { return vsplat(c); },
            (UnaryOp)I.sub, t, [&] { return get(it, I.da); },
            [&] { return get(it, I.a); }, [&] { return get(it, I.b); },
            nullptr);
        set(it, I.da, mask_cell_set(it, I.da, y));
        return;
      }
      case K::AccTernary: {
        const bool neg_p = (I.flag & 1) != 0, neg_c = (I.flag & 2) != 0;
        const Value a = get(it, I.a), bb = get(it, I.b), t = get(it, I.c);
        const auto acc = [&](int32_t d, int fbit, int abit, Value v, bool neg) {
          if (!(I.flag & fbit)) return;
          if (neg) v = b().neg(v);
          const Value nv = (I.asg & abit) ? v : b().add(get(it, d), v);
          set(it, d, mask_cell_set(it, d, nv));
        };
        acc(I.da, 4, 1, b().mul(t, bb), neg_p);
        acc(I.db, 8, 2, b().mul(t, a), neg_p);
        acc(I.dc, 16, 4, t, neg_c);
        return;
      }
      case K::AccIndex: {
        const Value ix = get(it, I.b);
        get(it, I.a);
        // A consecutive index (the loop variable plus a constant) passed
        // the contig check at entry.
        if (!I.flag) {
          if (I.law) {
            const Value dlen = dyn_len_[(size_t)I.c];
            for (int j = 0; j < lanes_of(it); ++j)
              lane_index_v(it, ix, j, dlen);
          } else {
            const int64_t dlen = e.L(ValueId{I.v});
            if (!idx_proven(it, I.b, dlen)) {
              for (int j = 0; j < lanes_of(it); ++j)
                lane_index(it, ix, j, dlen);
              if (!it.active_mask.valid())
                record_idx_proven(it.checked_idx, I.b, dlen);
            }
          }
        }
        return;
      }
      default:
        e.fail("block: unexpected instruction");
        return;
    }
  }

  // Runs instructions [first, last) over n lanes, W a step (plus a 4-lane
  // remainder step when W == 8 and n is 4 mod 8).
  void fused_run(size_t first, size_t last, int run, Value s, Value n,
                 mj::Block fail, bool hoisted) {
    DenseTileMap<Value> splats = collect_run_splats(first, last);
    const bool commit = single_run_commit && !hoisted;
    std::vector<Value> init;
    if (commit) init = commit_init();
    const std::vector<Type> types = carry_types(init.size());
    const mj::Block head = e.block(types), body = e.block(),
                    done = e.block(types);
    const std::vector<Value> args = prepend_val(ci(0), init);
    prime_vconst();
    SmallMap<PtrKey, Value> pre;
    if (!hoisted) pre = run_ptrs(first, last, s);
    mj::Block lane_fail;
    if (commit) lane_fail = e.block(types, true);

    const auto emit_step = [&](Value step_i, std::vector<Value>& step_c,
                               const std::vector<Value>& step_out,
                               int step_lanes) {
      Iter it;
      it.s = s;
      it.n = n;
      it.fail = commit ? lane_fail : fail;
      it.fail_args = commit ? step_out : std::vector<Value>{ci(0)};
      it.splats = splats;
      it.i = step_i;
      it.i0 = step_i;
      it.pre = &pre;
      SmallMap<PtrKey, Value> ptrs;
      it.ptrs = &ptrs;
      it.step_lanes = step_lanes;
      if (commit) {
        for (int32_t k = 0; k < n_sh; ++k) {
          it.cur[p.shadow0 + k] = vsplat(-0.0);
          if (p.shadow_partial[(size_t)k]) it.cur[mask0 + k] = vsplat(0.0);
        }
      } else if (!hoisted) {
        for (int32_t k = 0; k < n_sh; ++k)
          if (sh_in_reg[(size_t)k] && sh_writer_run[(size_t)k] == run)
            set(it, p.shadow0 + k, vsplat(-0.0));
      }
      if (!hoisted) set_iv(it);
      if (!hoisted && cur_if_cond_tile >= 0) {
        const Value cv = lane_ld(Type::F64V, cur_if_cond_tile, it.i);
        it.active_mask =
            b().cmp(cur_if_want_true ? Cond::Ne : Cond::Eq, cv, vsplat(0.0));
      }
      Pend pd;
      it.pend = &pd;
      it.bank_i0 = lane_ptr(it.i);
      for (size_t k = first; k < last; ++k) lane_instr(it, p.code[k]);
      flush(it, pd);
      for (int32_t t : it.wrote)
        if (hoisted || live_out(t, run)) step_st(it, it.cur[t], t);
      if (commit && has_deferred_scatter) {
        DenseTileSet stored;
        store_deferred_scatters(it, first, last, stored);
      }
      if (commit) {
        for (int j = 0; j < step_lanes; ++j)
          commit_lane(step_c,
                      [&](int32_t t) { return b().extract(get(it, t), j); });
        if (!no_scatter) scatter_step(it, first, last, /*inline_only=*/true);
      }
    };

    b().br(head, args);
    b().set_block(head);
    const Value i = b().param(head, 0);
    std::vector<Value> c = blk_params(head, 1, init.size());
    const std::vector<Value> out = prepend_val(i, c);
    const Value go = W > 4 ? b().cmp(Cond::Le, b().add(i, ci(W)), n)
                           : b().cmp(Cond::Lt, i, n);
    b().br_cond(go, body, {}, done, out);
    b().set_block(body);
    emit_step(i, c, out, W);
    b().br(head, commit ? prepend_val(b().add(i, ci(W)), c)
                        : std::vector<Value>{b().add(i, ci(W))});

    mj::Block final_done = done;
    if (W > 4 && !hoisted) {
      b().set_block(done);
      const Value rem_i = b().param(done, 0);
      std::vector<Value> rem_c = blk_params(done, 1, init.size());
      const std::vector<Value> rem_out = prepend_val(rem_i, rem_c);
      const mj::Block rem4 = e.block();
      final_done = e.block(types);
      b().br_cond(b().cmp(Cond::Lt, rem_i, n), rem4, {}, final_done, rem_out);
      b().set_block(rem4);
      emit_step(rem_i, rem_c, rem_out, 4);
      b().br(final_done, commit ? prepend_val(b().add(rem_i, ci(4)), rem_c)
                                : std::vector<Value>{b().add(rem_i, ci(4))});
    }

    if (commit) {
      b().set_block(lane_fail);
      commit_store(blk_params(lane_fail, 1, init.size()));
      if (has_deferred_scatter)
        commit_deferred(s, b().param(lane_fail, 0), /*deferred_only=*/true);
      b().br(fail, {b().param(lane_fail, 0)});
    }
    b().set_block(final_done);
    if (commit) {
      commit_store(blk_params(final_done, 1, init.size()));
      if (has_deferred_scatter) commit_deferred(s, n, /*deferred_only=*/true);
    }
    vconst.clear();  // other code need not follow this loop's entry
  }

  void call_tile_fn(const void* fn, int n_ptrs, bool i64_cnt, bool has_i32,
                    std::vector<Value> args) {
    std::vector<Type> params((size_t)n_ptrs, Type::I64);
    params.push_back(i64_cnt ? Type::I64 : Type::I32);
    if (has_i32) params.push_back(Type::I32);
    b().call(fn, Sig{Type::Void, std::move(params), (1u << n_ptrs) - 1u}, args);
  }
  // A call of the program's lane loop or BLOCK_* callout for I.
  // When `off` is valid, runs a single lane at byte offset `off`.
  void emit_instr_call(const Instr& I, Value n, bool full, Value off) {
    const auto T = [&](int32_t t) {
      return off.valid() ? b().add(tile_addr(t), off) : tile_addr(t);
    };
    const bool use_callout = !off.valid() && full && I.callout;
    const Value cnt = use_callout ? b().narrow(n) : (off.valid() ? ci(1) : n);
    const void* fn = use_callout ? I.callout : (const void*)I.lane;
    switch (I.k) {
      case K::Unary: {
        std::vector<Value> args{T(I.a), T(I.y), cnt};
        if (!use_callout) args.push_back(e.ci32((int32_t)I.aux));
        call_tile_fn(fn, 2, !use_callout, !use_callout, std::move(args));
        return;
      }
      case K::Binary:
        call_tile_fn(fn, 3, !use_callout, false, {T(I.a), T(I.b), T(I.y), cnt});
        return;
      case K::AccUnary:
        if (use_callout) {
          call_tile_fn(I.callout, 2, false, false, {T(I.a), T(p.scratch), cnt});
          for_lanes(n, W, [&](Value i) {
            const Value t = lane_ld(Type::F64V, I.c, i);
            const Value sl = lane_ld(Type::F64V, p.scratch, i);
            lane_st(b().add(lane_ld(Type::F64V, I.da, i), b().mul(t, sl)), I.da,
                    i);
          });
        } else {
          call_tile_fn(
              (const void*)I.lane, 4, true, true,
              {T(I.a), T(I.b), T(I.c), T(I.da), cnt, e.ci32((int32_t)I.aux)});
        }
        return;
      case K::AccBinary:
        call_tile_fn((const void*)I.lane, 6, true, true,
                     {T(I.a), T(I.b), T(I.c), T(I.d), T(I.da), T(I.db), cnt,
                      e.ci32((int32_t)I.law)});
        return;
      case K::LogMix:
        call_tile_fn(fn, 4, !use_callout, false,
                     {T(I.a), T(I.b), T(I.c), T(I.y), cnt});
        return;
      case K::AccLogMix:
        call_tile_fn((const void*)I.lane, 8, true, false,
                     {T(I.a), T(I.b), T(I.c), T(I.d), T(I.y), T(I.da), T(I.db),
                      T(I.dc), cnt});
        return;
      default:
        e.fail("block: unexpected call instruction");
        return;
    }
  }
  void call_instr(const Instr& I, Value n, bool full) {
    if (cur_if_slot < 0) {
      emit_instr_call(I, n, full, Value{});
      return;
    }
    const Value all_mask = all_mask_i64(n);
    const Value arm_mask =
        ref_mask_i64({cur_if_slot, cur_if_want_true}, n, all_mask);
    const mj::Block all_b = e.block(), mix_b = e.block(), done_b = e.block();
    b().br_cond(b().cmp(Cond::Eq, arm_mask, all_mask), all_b, {}, mix_b, {});
    b().set_block(all_b);
    emit_instr_call(I, n, full, Value{});
    b().br(done_b, {});
    b().set_block(mix_b);
    for_lanes(n, 1, [&](Value l) {
      const mj::Block body = e.block(), step = e.block();
      const Value take =
          b().cmp(Cond::Ne, b().band(b().lshr(arm_mask, l), ci(1)), ci(0));
      b().br_cond(take, body, {}, step, {});
      b().set_block(body);
      emit_instr_call(I, n, full, b().shl(l, ci(3)));
      b().br(step, {});
      b().set_block(step);
    });
    b().br(done_b, {});
    b().set_block(done_b);
  }

  // --- commits ------------------------------------------------------------

  // Distinct adj byte offsets that the lane commit carries: shadow cells and
  // their compensation cells.
  std::vector<int64_t> carried_offs;
  std::vector<int64_t> sh_cell, sh_comp;  // per shadow (bytes; -1: none)
  int carried_index(int64_t off) const {
    for (size_t k = 0; k < carried_offs.size(); ++k)
      if (carried_offs[k] == off) return (int)k;
    return -1;
  }
  bool any_comp_target() const {
    for (const auto& ta : plan.target_adds)
      if (ta.compensated) return true;
    return false;
  }

  // fold_add(c, x, e) when comp, else c += x; when `take` (i32) is false,
  // c and e keep their values.
  void fold(Value& c, Value* ee, Value x, Value take) {
    Value nc = c, ne = ee ? *ee : Value{};
    if (ee) {
      e.fold_add(nc, ne, x);
    } else {
      nc = b().add(c, x);
    }
    if (take.valid()) {
      nc = b().select(take, nc, c);
      if (ee) ne = b().select(take, ne, *ee);
    }
    c = nc;
    if (ee) *ee = ne;
  }

  // Adds lane by lane, in trip order, what the scalar loop would add.
  // The commit's carried values: lp (and lp_comp) when the loop adds to the
  // target, then each cell (and comp) that a shadow adds to.
  std::vector<Value> commit_init() {
    std::vector<Value> init;
    if (!plan.target_adds.empty()) {
      init.push_back(b().load(Type::F64, e.F_, fo::lp, Emitter::kFrameTag));
      if (any_comp_target())
        init.push_back(
            b().load(Type::F64, e.F_, fo::lp_comp, Emitter::kFrameTag));
    }
    for (int64_t off : carried_offs)
      init.push_back(b().load(Type::F64, e.A_, (int32_t)off, adj_word(off)));
    return init;
  }
  void commit_store(const std::vector<Value>& c) {
    size_t q = 0;
    if (!plan.target_adds.empty()) {
      b().store(c[q++], e.F_, fo::lp, Emitter::kFrameTag);
      if (any_comp_target())
        b().store(c[q++], e.F_, fo::lp_comp, Emitter::kFrameTag);
    }
    for (int64_t off : carried_offs)
      b().store(c[q++], e.A_, (int32_t)off, adj_word(off));
  }
  // One lane of commit_lanes; lane(t) is the lane's value of tile t.
  // When tmasks/smasks are provided (p.has_if_mask), gate each update on bit l.
  void commit_lane(std::vector<Value>& c, FunctionRef<Value(int32_t)> lane,
                   const std::vector<Value>* tmasks = nullptr,
                   const std::vector<Value>* smasks = nullptr,
                   Value l = Value{}) {
    const auto bit_take = [&](Value mask) {
      return b().cmp(Cond::Ne, b().band(b().lshr(mask, l), ci(1)), ci(0));
    };
    const size_t c0 =
        plan.target_adds.empty() ? 0 : (any_comp_target() ? 2 : 1);
    for (size_t k = 0; k < plan.target_adds.size(); ++k) {
      const Value take =
          tmasks && (*tmasks)[k].valid() ? bit_take((*tmasks)[k]) : Value{};
      const Value v = lane(p.target_tiles[k]);
      Value* ee = plan.target_adds[k].compensated ? &c[1] : nullptr;
      if (take.valid() || ee)
        fold(c[0], ee, v, take);
      else
        c[0] = b().add(c[0], v);
    }
    for (int32_t k = 0; k < n_sh; ++k) {
      Value take;
      if (smasks && (*smasks)[(size_t)k].valid())
        take = bit_take((*smasks)[(size_t)k]);
      else if (p.shadow_partial[(size_t)k])
        take = b().cmp(Cond::Ne, lane(mask0 + k), cf(0.0));
      const Value v = lane(p.shadow0 + k);
      Value& cell = c[c0 + (size_t)carried_index(sh_cell[(size_t)k])];
      Value* ee = sh_comp[(size_t)k] >= 0
                      ? &c[c0 + (size_t)carried_index(sh_comp[(size_t)k])]
                      : nullptr;
      fold(cell, ee, v, take);
    }
  }

  Value cond_movemask(int32_t cond_tile, Value i, Value lane_bits) {
    const Value cv = lane_ld(Type::F64V, cond_tile, i);
    return b().band(b().movemask(b().cmp(Cond::Ne, cv, vsplat(0.0))),
                    lane_bits);
  }
  // Returns the 64-bit active mask for `cond_tile` over `n` lanes (1 I64 reg).
  Value eval_cond_mask64(int32_t cond_tile, Value n) {
    if (const Value* it_inv = inv.get(cond_tile)) {
      const Value nz = b().cmp(Cond::Ne, *it_inv, cf(0.0));
      return b().select(nz, all_mask_i64(n), ci(0));
    }
    const int32_t all_bits = (1 << W) - 1;
    const mj::Block head = e.block({Type::I64, Type::I64}), body = e.block(),
                    done = e.block({Type::I64});
    b().br(head, {ci(0), ci(0)});
    b().set_block(head);
    const Value i = b().param(head, 0);
    const Value acc = b().param(head, 1);
    b().br_cond(b().cmp(Cond::Lt, i, n), body, {}, done, {acc});
    b().set_block(body);
    const Value mm = b().zext(cond_movemask(cond_tile, i, e.ci32(all_bits)));
    b().br(head, {b().add(i, ci(W)), b().bor(acc, b().shl(mm, i))});
    b().set_block(done);
    const Value raw = b().param(done, 0);
    return W > 4 ? b().band(raw, all_mask_i64(n)) : raw;
  }
  Value all_mask_i64(Value n) {
    return b().select(b().cmp(Cond::Eq, n, ci(64)), ci(-1),
                      b().sub(b().shl(ci(1), n), ci(1)));
  }
  Value ensure_if_mask(int32_t slot, Value n) {
    const int32_t off = slot * 8;
    if (!if_cond_ready[(size_t)slot]) {
      const Value m = eval_cond_mask64(p.if_conds[(size_t)slot], n);
      b().store(m, if_masks_ptr, off);
      if_cond_ready[(size_t)slot] = 1;
      return m;
    }
    return b().load(Type::I64, if_masks_ptr, off);
  }
  Value ref_mask_i64(const blk::Prog::MaskRef& mr, Value n, Value all_mask) {
    const Value m = ensure_if_mask(mr.slot, n);
    return mr.want_true ? m : b().band(b().bxor(m, ci(-1)), all_mask);
  }

  void commit_lanes(Value n) {
    const std::vector<Value> init = commit_init();
    const Value all_mask = p.has_if_mask ? all_mask_i64(n) : Value{};
    std::vector<Value> tmasks(plan.target_adds.size());
    std::vector<Value> smasks((size_t)n_sh);
    if (p.has_if_mask) {
      for (size_t k = 0; k < plan.target_adds.size(); ++k)
        if (p.target_masks[k].slot >= 0)
          tmasks[k] = ref_mask_i64(p.target_masks[k], n, all_mask);
      for (int32_t k = 0; k < n_sh; ++k)
        if (p.shadow_mask[(size_t)k].slot >= 0)
          smasks[(size_t)k] =
              ref_mask_i64(p.shadow_mask[(size_t)k], n, all_mask);
    }
    const std::vector<Type> types = carry_types(init.size());
    const mj::Block head = e.block(types), body = e.block(),
                    done = e.block(types);
    b().br(head, prepend_val(ci(0), init));
    b().set_block(head);
    const Value l = b().param(head, 0);
    std::vector<Value> c = blk_params(head, 1, init.size());
    b().br_cond(b().cmp(Cond::Lt, l, n), body, {}, done, prepend_val(l, c));
    b().set_block(body);
    commit_lane(
        c, [&](int32_t t) { return lane_ld(Type::F64, t, l); },
        p.has_if_mask ? &tmasks : nullptr, p.has_if_mask ? &smasks : nullptr,
        l);
    b().br(head, prepend_val(b().add(l, ci(1)), c));
    b().set_block(done);
    commit_store(blk_params(done, 1, init.size()));
  }

  Value chunk_reduce_loop(int32_t t, FunctionRef<Value(int64_t)> lane_mask,
                          Value* any) {
    const int nacc = 8 / W;
    std::vector<Value> acc((size_t)nacc, vsplat(-0.0));
    Value seen;
    for (int k = 0; k < 64; k += 8)
      for (int q = 0; q < nacc; ++q) {
        const int64_t lane = k + q * W;
        Value v =
            b().load(Type::F64V, tile_addr(t), (int32_t)(lane * 8), bank_tag);
        const Value m = lane_mask(lane);
        if (m.valid()) {
          v = b().vselect(m, v, vsplat(-0.0));
          if (any) seen = seen.valid() ? b().bor(seen, m) : m;
        }
        acc[(size_t)q] = b().add(acc[(size_t)q], v);
      }
    if (any) *any = b().any(seen);
    return chunk_tree(acc);
  }
  // chunk_reduce_64_plain of 64 lanes filtered by a 64-bit uint64_t mask.
  // Untaken lanes substitute -0.0 (identity of IEEE +; prevents 0*Inf=NaN).
  Value chunk_reduce_mask64(int32_t t, Value mask64) {
    const Value zero = vsplat(0.0), one = cf(1.0), zf = cf(0.0);
    return chunk_reduce_loop(
        t,
        [&](int64_t lane) {
          Value mv = zero;
          for (int j = 0; j < W; ++j) {
            const Value bit =
                b().cmp(Cond::Ne,
                        b().band(b().lshr(mask64, ci(lane + j)), ci(1)), ci(0));
            mv = b().insert(mv, b().select(bit, one, zf), j);
          }
          return b().cmp(Cond::Ne, mv, zero);
        },
        nullptr);
  }
  // chunk_reduce_64_plain of 64 lanes at `base` (bytes), lanes where `mask`
  // (a mask tile, or -1) is zero counting as -0.0; `any` gets whether some
  // mask lane is set (i32).
  Value chunk_reduce(int32_t t, int32_t mask, Value* any) {
    return chunk_reduce_loop(
        t,
        [&](int64_t lane) {
          return mask >= 0 ? b().cmp(Cond::Ne,
                                     b().load(Type::F64V, tile_addr(mask),
                                              (int32_t)(lane * 8), bank_tag),
                                     vsplat(0.0))
                           : Value{};
        },
        mask >= 0 ? any : nullptr);
  }
  // chunk_reduce_64_plain's tree over its eight partial sums, which the
  // 8 / W accumulators hold in lane order.
  Value chunk_tree(const std::vector<Value>& acc) {
    Value s[8];
    for (int j = 0; j < 8; ++j) s[j] = b().extract(acc[(size_t)(j / W)], j % W);
    const Value s02 = b().add(s[0], s[2]);
    const Value s13 = b().add(s[1], s[3]);
    const Value s46 = b().add(s[4], s[6]);
    const Value s57 = b().add(s[5], s[7]);
    return b().add(b().add(s02, s46), b().add(s13, s57));
  }

  Value finite(Value x) {  // i32: |x| < inf
    return b().cmp(Cond::Lt, b().abs(x), cf(kInf));
  }
  // try_combine_chunk_comp / _plain: updates (d, dc) and ANDs ok.
  void combine(Value& d, Value* dc, Value cs, Value& ok) {
    const Value ns = b().add(d, cs);
    if (dc) {
      const Value bp = b().sub(ns, d);
      const Value err = b().add(b().sub(d, b().sub(ns, bp)), b().sub(cs, bp));
      const Value ne = b().add(*dc, err);
      ok = b().band(ok, b().band(finite(ns), finite(ne)));
      *dc = ne;
    } else {
      ok = b().band(ok, finite(ns));
    }
    d = ns;
  }

  // A full 64-lane block of a kForChunkReduce loop: the chunk tree when
  // every combine stays finite, else the lane commit.
  // red(t, mask, any) gives the chunk sum of tile t (chunk_reduce of the
  // tiles by default). When the combine is not finite, the lanes commit
  // one by one: commit_lanes, or a branch to `lanes` when it is valid.
  void commit_chunk(Value n, FunctionRef<Value(int32_t, int32_t, Value*)> red,
                    mj::Block lanes = mj::Block{}) {
    const int32_t lp_d = fo::lp, lpc_d = fo::lp_comp;
    Value ok = e.ci32(1);
    Value tlp = b().load(Type::F64, e.F_, lp_d, Emitter::kFrameTag);
    Value tlpc = b().load(Type::F64, e.F_, lpc_d, Emitter::kFrameTag);
    const auto combine_masked = [&](Value& s, Value& e, Value cs, bool comp,
                                    Value guard) {
      Value s2 = s, e2 = e, ok2 = ok;
      combine(s2, comp ? &e2 : nullptr, cs, ok2);
      if (guard.valid()) {
        s = b().select(guard, s2, s);
        e = b().select(guard, e2, e);
        ok = b().select(guard, ok2, ok);
      } else {
        s = s2;
        e = e2;
        ok = ok2;
      }
    };
    const Value all64 = ci(-1);
    const auto reduce_if = [&](int32_t tile, const blk::Prog::MaskRef& mr,
                               Value& any) {
      const Value am = ref_mask_i64(mr, ci(64), all64);
      any = b().cmp(Cond::Ne, am, ci(0));
      return chunk_reduce_mask64(tile, am);
    };
    for (size_t k = 0; k < plan.target_adds.size(); ++k) {
      Value any;
      const Value cs =
          (p.has_if_mask && p.target_masks[k].slot >= 0)
              ? reduce_if(p.target_tiles[k], p.target_masks[k], any)
              : red(p.target_tiles[k], -1, nullptr);
      combine_masked(tlp, tlpc, cs, plan.target_adds[k].compensated, any);
    }
    // One tentative sum per distinct cell.
    struct Tent {
      int64_t cell, comp;
      Value s, e;
    };
    std::vector<Tent> tents;
    std::vector<int> tent_of((size_t)n_sh);
    for (int32_t k = 0; k < n_sh; ++k) {
      size_t t = 0;
      while (t < tents.size() && tents[t].cell != sh_cell[(size_t)k]) ++t;
      if (t == tents.size()) tents.push_back({sh_cell[(size_t)k], -1, {}, {}});
      if (sh_comp[(size_t)k] >= 0 && tents[t].comp < 0)
        tents[t].comp = sh_comp[(size_t)k];
      tent_of[(size_t)k] = (int)t;
    }
    for (auto& tc : tents) {
      tc.s = b().load(Type::F64, e.A_, (int32_t)tc.cell, adj_word(tc.cell));
      tc.e = tc.comp >= 0 ? b().load(Type::F64, e.A_, (int32_t)tc.comp,
                                     adj_word(tc.comp))
                          : cf(0.0);
    }
    for (int32_t k = 0; k < n_sh; ++k) {
      Tent& tc = tents[(size_t)tent_of[(size_t)k]];
      Value any;
      const bool partial = p.shadow_partial[(size_t)k] != 0;
      const Value cs =
          (p.has_if_mask && p.shadow_mask[(size_t)k].slot >= 0)
              ? reduce_if(p.shadow0 + k, p.shadow_mask[(size_t)k], any)
              : red(p.shadow0 + k, partial ? mask0 + k : -1,
                    partial ? &any : nullptr);
      combine_masked(tc.s, tc.e, cs, sh_comp[(size_t)k] >= 0, any);
    }
    const mj::Block yes = e.block(), no = e.block(), done = e.block();
    b().br_cond(ok, yes, {}, no, {});
    b().set_block(yes);
    if (!plan.target_adds.empty()) {
      b().store(tlp, e.F_, lp_d, Emitter::kFrameTag);
      b().store(tlpc, e.F_, lpc_d, Emitter::kFrameTag);
    }
    for (const auto& tc : tents) {
      b().store(tc.s, e.A_, (int32_t)tc.cell, adj_word(tc.cell));
      if (tc.comp >= 0)
        b().store(tc.e, e.A_, (int32_t)tc.comp, adj_word(tc.comp));
    }
    b().br(done, {});
    b().set_block(no);
    if (lanes.id != mj::kNone) {
      b().br(lanes, {});
    } else {
      commit_lanes(n);
      b().br(done, {});
    }
    b().set_block(done);
  }
  void commit_chunk(Value n) {
    commit_chunk(n, [&](int32_t t, int32_t mask, Value* any) {
      return chunk_reduce(t, mask, any);
    });
  }

  // Full 64-lane block of a fused chunk-reduce loop (single-run or multi-run).
  // For each run r in order:
  //  - A callout run calls its BLOCK_* / lane loop over 64 lanes.
  //  - A fused run runs 8 / W steps per 8 lanes. Its in_reg sums (chosen up to
  //    that run's vector register budget, prioritizing targets first) sum into
  //    8 / W vector accumulators, then collapse to a single scalar sum via
  //    chunk_tree before any subsequent callout run (so only 1 scalar per sum
  //    lives across callouts!). Overflow sums store to their bank tile via
  //    step_st and reduce via chunk_reduce in commit_chunk.
  //  - Non-conflicting inline scatters run inside their fused run's step;
  //    conflicting or possibly-failing scatters defer to commit_deferred after
  //    commit_chunk.
  void emit_iv_tile(Value s, Value n) {
    if (!iv_in_memory) return;
    const Value base = b().i64_to_f64(b().add(lo_, s));
    for_lanes(n, W, [&](Value i) {
      const Value v =
          b().add(b().splat(b().add(base, b().i64_to_f64(i))), lane_iota);
      lane_st(v, p.iv, i);
    });
  }
  void init_shadow_tiles(Value n, FunctionRef<bool(int32_t)> is_reg) {
    for (int32_t k = 0; k < n_sh; ++k) {
      if (is_reg(k)) continue;
      if (p.shadow_fill[(size_t)k] && !sh_in_reg[(size_t)k])
        bcast_tile(p.shadow0 + k, -0.0, n);
      if (p.shadow_partial[(size_t)k]) bcast_tile(mask0 + k, 0.0, n);
    }
  }
  struct PairedDiv {
    size_t add_idx = 0;
    size_t div_idx = 0;
    int32_t out_tile = -1;
    double num_c = 0.0;
    bool valid = false;
  };
  // Look ahead into the immediately following fused run for `c / (1.0 + u)`
  // (where `u` is the input to Log1p). When found, Log1p and the division run
  // together so u1 = 1 + u is shared and both vdivpd instructions overlap.
  PairedDiv find_paired_inv1p(size_t next_ri, int32_t u_tile,
                              int32_t l_tile) const {
    PairedDiv res;
    if (next_ri >= runs.size() || !runs[next_ri].fused) return res;
    const Run& NR = runs[next_ri];
    auto is_one_tile = [&](int32_t t) {
      double v = 0.0;
      return const_tile_val(t, &v) && v == 1.0;
    };
    size_t add_i = NR.last;
    int32_t t_add = -1;
    for (size_t k = NR.first; k < NR.last; ++k) {
      const Instr& I = p.code[k];
      if (I.y == u_tile) return res;  // u overwritten before pattern
      const bool is_bin_like =
          I.k == K::Binary || I.k == K::BinSV || I.k == K::BinVS;
      if (is_bin_like && (BinaryOp)I.sub == BinaryOp::Add && I.da < 0 &&
          I.db < 0 && I.dc < 0 &&
          ((I.a == u_tile && is_one_tile(I.b)) ||
           (I.b == u_tile && is_one_tile(I.a)))) {
        add_i = k;
        t_add = I.y;
        break;
      }
    }
    if (add_i == NR.last || t_add < 0) return res;
    // Check t_add is not used outside NR and find unique Div(c, t_add) in NR.
    for (int r : reader_runs[(size_t)t_add])
      if (r != (int)next_ri) return res;
    if (always_store[(size_t)t_add]) return res;
    size_t div_i = NR.last;
    int add_uses = 0;
    double num_c = 0.0;
    std::vector<int32_t> rd;
    for (size_t k = NR.first; k < NR.last; ++k) {
      const Instr& I = p.code[k];
      if (k > add_i && I.y == t_add) return res;
      reads_of(I, rd);
      for (int32_t r : rd)
        if (r == t_add) ++add_uses;
      const bool is_div_like = I.k == K::Binary || I.k == K::BinSV;
      if (k > add_i && is_div_like && (BinaryOp)I.sub == BinaryOp::Div &&
          I.b == t_add && I.da < 0 && I.db < 0 && I.dc < 0 &&
          const_tile_val(I.a, &num_c)) {
        if (div_i != NR.last) return res;
        div_i = k;
      }
    }
    if (div_i == NR.last || add_uses != 1) return res;
    const Instr& D = p.code[div_i];
    if (D.y < 0 || D.y == u_tile || D.y == l_tile) return res;
    if (D.y == t_add) return res;
    for (const ChunkSum& cs : chunk_sums)
      if (cs.t == D.y || cs.mask == D.y) return res;
    if (always_store[(size_t)D.y]) return res;
    // Ensure D.y is not written elsewhere in NR before/after.
    for (size_t k = NR.first; k < NR.last; ++k) {
      const Instr& J = p.code[k];
      if (k != div_i && J.y == D.y) return res;
      if (k < div_i) {
        reads_of(J, rd);
        for (int32_t r : rd)
          if (r == D.y) return res;
      }
      if (k < add_i && J.y == t_add) return res;
    }
    res.add_idx = add_i;
    res.div_idx = div_i;
    res.out_tile = D.y;
    res.num_c = num_c;
    res.valid = true;
    return res;
  }

  // Branch-free, call-free 64-lane vector loop for standalone inline Exp (or
  // Log1p paired with c / (1 + u) in the next run), 2x unrolled with loop-level
  // ok_acc and post-loop per-lane libm cold fallback.
  bool emit_unary_chunk_fast(const Instr& I, const PairedDiv& pd) {
    if (I.k != K::Unary || I.a < 0 || I.y < 0) return false;
    if (I.da >= 0 || I.db >= 0 || I.dc >= 0) return false;
    if (inv.get(I.a) || I.a == p.iv) return false;
    const UnaryOp u = (UnaryOp)I.sub;
    const bool is_exp = u == UnaryOp::Exp;
    const bool is_log1p = u == UnaryOp::Log1p;
    if (!is_exp && !is_log1p) return false;
    // Only use loop-exit cold fallback for unpaired Log1p when it is NOT
    // expected to fail frequently; paired Log1p+Div always benefits from
    // dual-div overlap (e.g. bernoulli_logit).
    if (is_log1p && !pd.valid) return false;
    if (!inline_poly_unary(u) || !e.explicit_fma_ok()) return false;
    const auto me = mj::math::MathEmitter::vec(
        b(), W,
        block_math::BlockMathPolicy::use_fma(
            is_exp ? block_math::BlockMathOp::Exp
                   : block_math::BlockMathOp::Log1p));
    const Value zero = b().splat(cf(0.0));
    const Value one = b().splat(cf(1.0));
    const Value exp_max = b().splat(cf(block_math::kExpNormalMaxAbs));
    const Value tab_ptr =
        is_exp ? ci(static_cast<int64_t>(
                     reinterpret_cast<uintptr_t>(mj::math_tables::kExpTab)))
               : Value{};
    const mj::MemTag tag_tab{15, true, true};
    const Value num_v = pd.valid ? b().splat(cf(pd.num_c)) : Value{};
    auto ok_vec = [&](Value x) {
      return is_exp ? b().cmp(Cond::Le, b().abs(x), exp_max)
                    : b().band(b().cmp(Cond::Ge, x, zero),
                               b().cmp(Cond::Le, x, one));
    };
    auto emit_pair = [&](Value xs, Value& ly, Value& dy) {
      if (is_exp) {
        ly = me.exp_tab_no_tail(xs, tab_ptr, tag_tab);
        return;
      }
      // Share u1 = 1 + u and issue both divisions (f/(2+f) and num/u1)
      // back-to-back so the CPU overlaps their latency.
      const Value u1 = b().add(one, xs);
      const Value sqrt2 = b().splat(cf(mj::math_tables::kLog1pUnitSqrt2));
      const Value half = b().splat(cf(0.5));
      const Value two = b().splat(cf(2.0));
      const Value big = b().cmp(Cond::Ge, u1, sqrt2);
      const Value f = b().vselect(big, b().sub(b().mul(half, u1), one), xs);
      const Value s = b().div(f, b().add(two, f));
      dy = b().div(num_v, u1);
      const Value k = b().vselect(big, one, zero);
      const Value corr_scale =
          b().splat(cf(mj::math_tables::kLog1pUnitCorrScale));
      const Value c = b().vselect(
          big, b().mul(b().sub(xs, b().sub(u1, one)), corr_scale), zero);
      const Value ln2_lo = b().splat(cf(mj::math_tables::kLn2Lo));
      const Value kl_lo = b().add(b().mul(k, ln2_lo), c);
      const Value r = me.log1p_fdlibm_poly(f, s, k, kl_lo);
      ly = b().vselect(b().cmp(Cond::Eq, xs, zero), xs, r);
    };

    const int step = 2 * W;
    const Value ok_init = b().cmp(Cond::Eq, zero, zero);
    const mj::Block head = e.block({Type::I64, Type::MV});
    const mj::Block body = e.block();
    const mj::Block done = e.block({Type::MV});
    b().br(head, {ci(0), ok_init});
    b().set_block(head);
    const Value i = b().param(head, 0);
    const Value ok_acc = b().param(head, 1);
    b().br_cond(b().cmp(Cond::Lt, i, ci(blk::kTile)), body, {}, done, {ok_acc});
    b().set_block(body);
    const Value p0 = lane_ptr(i);
    const Value x0 =
        b().load(Type::F64V, p0, (int32_t)(I.a * kTileBytes), bank_tag);
    const Value x1 =
        b().load(Type::F64V, p0, (int32_t)(I.a * kTileBytes + W * 8), bank_tag);
    const Value ok0 = ok_vec(x0);
    const Value ok1 = ok_vec(x1);
    Value y0, d0, y1, d1;
    emit_pair(b().vselect(ok0, x0, zero), y0, d0);
    emit_pair(b().vselect(ok1, x1, zero), y1, d1);
    b().store(y0, p0, (int32_t)(I.y * kTileBytes), bank_tag);
    b().store(y1, p0, (int32_t)(I.y * kTileBytes + W * 8), bank_tag);
    if (pd.valid) {
      b().store(d0, p0, (int32_t)(pd.out_tile * kTileBytes), bank_tag);
      b().store(d1, p0, (int32_t)(pd.out_tile * kTileBytes + W * 8), bank_tag);
    }
    b().br(head, {b().add(i, ci(step)), b().band(ok_acc, b().band(ok0, ok1))});

    b().set_block(done);
    const Value all_ok = b().all(b().param(done, 0));
    const mj::Block cold = e.block({}, true);
    const mj::Block after = e.block();
    b().br_cond(all_ok, after, {}, cold, {});

    b().set_block(cold);
    const mj::Block ch = e.block({Type::I64}, true);
    const mj::Block cb = e.block({}, true);
    const mj::Block cf_blk = e.block({}, true);
    const mj::Block cn = e.block({}, true);
    b().br(ch, {ci(0)});
    b().set_block(ch);
    const Value j = b().param(ch, 0);
    b().br_cond(b().cmp(Cond::Lt, j, ci(blk::kTile)), cb, {}, after, {});
    b().set_block(cb);
    const Value xl = lane_ld(Type::F64, I.a, j);
    const Value ok_j = is_exp ? b().cmp(Cond::Le, b().abs(xl),
                                        cf(block_math::kExpNormalMaxAbs))
                              : b().band(b().cmp(Cond::Ge, xl, cf(0.0)),
                                         b().cmp(Cond::Le, xl, cf(1.0)));
    b().br_cond(ok_j, cn, {}, cf_blk, {});
    b().set_block(cf_blk);
    const void* fn_ptr =
        is_exp ? (const void*)&block_cold_exp : (const void*)&block_cold_log1p;
    const Value yl = b().call(fn_ptr, mj::sig_of(&block_cold_exp), {xl}, true);
    lane_st(yl, I.y, j);
    if (pd.valid) {
      const Value dl = b().div(cf(pd.num_c), b().add(cf(1.0), xl));
      lane_st(dl, pd.out_tile, j);
    }
    b().br(cn, {});
    b().set_block(cn);
    b().br(ch, {b().add(j, ci(1))});

    b().set_block(after);
    return true;
  }

  void chunk_run(Value s, mj::Block fail, mj::Block lanes) {
    emit_iv_tile(s, ci(blk::kTile));
    const int nacc = 8 / W;
    // Initialize any non-in_reg shadow tiles (including those written by
    // callout runs, whose prod_run is -1!) before running any run.
    init_shadow_tiles(ci(blk::kTile), [&](int32_t k) {
      for (const ChunkSum& cs : chunk_sums)
        if (cs.t == p.shadow0 + k && cs.in_reg) return true;
      return false;
    });
    DenseTileMap<std::pair<Value, Value>> sum_of;
    std::vector<uint8_t> skip_instr(p.code.size(), 0);
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const Run& R = runs[ri];
      if (!R.fused) {
        for (size_t k = R.first; k < R.last; ++k)
          call_instr(p.code[k], ci(blk::kTile), true);
        continue;
      }
      // Collect sums produced by this fused run.
      std::vector<const ChunkSum*> run_in_reg;
      std::vector<const ChunkSum*> run_overflow;
      for (const ChunkSum& cs : chunk_sums) {
        if (cs.prod_run != (int32_t)ri) continue;
        if (cs.in_reg)
          run_in_reg.push_back(&cs);
        else
          run_overflow.push_back(&cs);
      }
      if (R.last == R.first + 1 && run_in_reg.empty() && run_overflow.empty()) {
        const Instr& I = p.code[R.first];
        PairedDiv pd_inv;
        if (I.k == K::Unary && (UnaryOp)I.sub == UnaryOp::Log1p)
          pd_inv = find_paired_inv1p(ri + 1, I.a, I.y);
        if (emit_unary_chunk_fast(I, pd_inv)) {
          if (pd_inv.valid) {
            skip_instr[pd_inv.add_idx] = 1;
            skip_instr[pd_inv.div_idx] = 1;
          }
          continue;
        }
      }
      DenseTileMap<Value> splats = collect_run_splats(R.first, R.last);
      // Tiles accumulated purely in registers inside this run and not read by
      // any other run or AccIndex need no bank store in chunk_run (emit_tiles
      // for partial/fallback blocks still stores them normally).
      DenseTileSet skip_store;
      for (const ChunkSum* cs : run_in_reg) {
        auto try_skip = [&](int32_t t) {
          if (t < 0) return;
          for (int r : reader_runs[(size_t)t])
            if (r != (int)ri) return;
          for (const Instr& I : p.code)
            if (I.k == K::AccIndex && (I.a == t || I.b == t)) return;
          skip_store.insert(t);
        };
        try_skip(cs->t);
        try_skip(cs->mask);
      }
      // Per in_reg sum: its tile, its mask (or -1), and where its accumulators
      // and its any-lane flag sit in the loop's parameters.
      struct Sum {
        int32_t t, mask;
        int first, any;
      };
      std::vector<Sum> sums;
      std::vector<Type> types{Type::I64};
      std::vector<Value> args{ci(0)};
      for (const ChunkSum* cs : run_in_reg) {
        Sum su{cs->t, cs->mask, (int)types.size(), -1};
        for (int q = 0; q < nacc; ++q) {
          types.push_back(Type::F64V);
          args.push_back(vsplat(-0.0));
        }
        if (cs->mask >= 0) {
          su.any = (int)types.size();
          types.push_back(Type::I32);
          args.push_back(e.ci32(0));
        }
        sums.push_back(su);
      }
      const mj::Block head = e.block(types), body = e.block(),
                      done = e.block(types);
      const SmallMap<PtrKey, Value> pre = run_ptrs(R.first, R.last, s);
      prime_vconst();
      b().br(head, args);
      b().set_block(head);
      std::vector<Value> c = blk_params(head, 0, types.size());
      b().br_cond(b().cmp(Cond::Lt, c[0], ci(blk::kTile)), body, {}, done, c);
      b().set_block(body);
      const Value i8 = c[0];
      std::vector<Value> back = c;
      SmallMap<PtrKey, Value> ptrs;
      Pend pd;
      const Value bank_i0 = lane_ptr(i8);
      for (int q = 0; q < nacc; ++q) {
        Iter it;
        it.s = s;
        it.n = ci(blk::kTile);
        it.fail = fail;
        it.splats = splats;
        it.i = q == 0 ? i8 : b().add(i8, ci(q * W));
        it.pre = &pre;
        it.ptrs = &ptrs;
        it.i0 = i8;
        it.lane_off = q * W;
        it.bank_i0 = bank_i0;
        it.pend = &pd;
        // Nothing is committed yet: a failing lane replays the whole block.
        it.fail_args = {ci(0)};
        for (int32_t k = 0; k < n_sh; ++k) {
          bool produced_here = false;
          for (const ChunkSum& cs : chunk_sums)
            if (cs.t == p.shadow0 + k && cs.prod_run == (int32_t)ri)
              produced_here = true;
          if (!produced_here) continue;
          it.cur[p.shadow0 + k] = vsplat(-0.0);
          if (p.shadow_partial[(size_t)k]) it.cur[mask0 + k] = vsplat(0.0);
        }
        set_iv(it);
        for (size_t k = R.first; k < R.last; ++k)
          if (!skip_instr[k]) lane_instr(it, p.code[k]);
        DenseTileSet stored;
        for (int32_t t : it.wrote)
          if (live_out(t, (int)ri) && !skip_store.count(t)) {
            step_st(it, it.cur[t], t);
            stored.insert(t);
          }
        // Overflow sums store their lanes to the bank for chunk_reduce.
        for (const ChunkSum* cs : run_overflow) {
          if (stored.insert(cs->t)) step_st(it, get(it, cs->t), cs->t);
          if (cs->mask >= 0 && stored.insert(cs->mask))
            step_st(it, get(it, cs->mask), cs->mask);
        }
        // Inline non-conflicting scatters run now; deferred scatters store
        // their value (and non-iv index) tiles to the bank for commit_deferred.
        scatter_step(it, R.first, R.last, /*inline_only=*/true);
        store_deferred_scatters(it, R.first, R.last, stored);
        for (const Sum& su : sums) {
          Value v = get(it, su.t);
          if (su.mask >= 0) {
            const Value m = b().cmp(Cond::Ne, get(it, su.mask), vsplat(0.0));
            v = b().vselect(m, v, vsplat(-0.0));
            back[(size_t)su.any] = b().bor(back[(size_t)su.any], b().any(m));
          }
          back[(size_t)(su.first + q)] =
              b().add(back[(size_t)(su.first + q)], v);
        }
      }
      {
        Iter last;
        last.fail = fail;
        last.fail_args = {ci(0)};
        flush(last, pd);
      }
      back[0] = b().add(i8, ci(8));
      b().br(head, back);
      b().set_block(done);
      for (const Sum& su : sums) {
        sum_of[su.t] = {
            chunk_tree(blk_params(done, (size_t)su.first, (size_t)nacc)),
            su.mask >= 0 ? b().param(done, su.any) : Value{}};
      }
      vconst.clear();
    }
    commit_chunk(
        ci(blk::kTile),
        [&](int32_t t, int32_t mask, Value* any) {
          if (const auto* sv = sum_of.get(t)) {
            if (any) *any = sv->second;
            return sv->first;
          }
          // Invariant target/shadow tile that no lane instruction wrote:
          // reduce directly from its scalar value (setup may skip filling its
          // bank tile when single_run_commit cleared always_store).
          if (const Value* iv = inv.get(t); iv && mask < 0) {
            const Value xv = b().splat(*iv);
            Value s8 = b().splat(cf(-0.0));
            for (int k = 0; k < 64; k += 8) s8 = b().add(s8, xv);
            return chunk_tree(std::vector<Value>((size_t)nacc, s8));
          }
          return chunk_reduce(t, mask, any);
        },
        lanes);
    // Only the committed chunk gets here (`lanes` scatters deferred on its
    // own).
    if (has_deferred_scatter)
      commit_deferred(s, ci(blk::kTile), /*deferred_only=*/true);
  }

  // A fused chunk run keeps 8 / W accumulators per target and shadow.
  int64_t chunk_accs() const {
    return (int64_t)(p.target_tiles.size() + (size_t)n_sh) * (8 / W);
  }
  static constexpr int64_t kLaneTemps = 6;
  int64_t run_chunk_acc_room(const Run& R) const {
    DenseTileSet invs;
    for (const auto& s : p.splats) invs.insert(s.tile);
    for (const auto& c : p.consts) invs.insert(c.tile);
    for (const auto& u : p.inv_unary) invs.insert(u.tile);
    for (int32_t t : p.lp_tiles) invs.insert(t);
    for (const Instr& I : p.hoisted) invs.insert(I.y);
    DenseTileSet read;
    std::vector<int32_t> r;
    for (size_t k = R.first; k < R.last; ++k) {
      reads_of(p.code[k], r);
      for (int32_t t : r)
        if (invs.count(t)) read.insert(t);
    }
    const int64_t nreg = mj::reg_info(e.target_).norder[1];
    return std::max<int64_t>(8, nreg - (int64_t)read.size() - kLaneTemps);
  }
  int64_t chunk_acc_room() const {
    if (runs.empty()) return 8;
    int64_t min_room = mj::reg_info(e.target_).norder[1];
    for (const Run& R : runs)
      if (R.fused) min_room = std::min(min_room, run_chunk_acc_room(R));
    return std::max<int64_t>(8, min_room);
  }
  // Assigns each target and shadow sum to its producer run and chooses up to
  // max_reg_sums = max(1, room / (8/W)) hottest sums per fused run to stay in
  // registers (prioritizing targets first, then non-partial shadows, then
  // partial shadows). Returns true if at least one sum is kept in registers.
  bool plan_chunk_sums() {
    chunk_sums.clear();
    const int nacc = 8 / W;
    // Map each tile to the run that writes it (or -1 if invariant).
    const size_t nt = (size_t)(p.ntiles + n_sh);
    std::vector<int32_t> writer_run(nt, -1);
    std::vector<int32_t> writer_count(nt, 0);
    for (size_t i = 0; i < p.code.size(); ++i) {
      const Instr& I = p.code[i];
      const int32_t ri = (int32_t)run_of[i];
      if (I.k != K::AccLogMix && I.k != K::IfBegin && I.k != K::IfEnd &&
          I.y >= 0 && (size_t)I.y < writer_run.size()) {
        writer_run[(size_t)I.y] = ri;
        ++writer_count[(size_t)I.y];
      }
      for (int32_t d : {I.da, I.db, I.dc}) {
        if (d >= 0 && (size_t)d < writer_run.size()) {
          writer_run[(size_t)d] = ri;
          ++writer_count[(size_t)d];
        }
      }
    }
    const auto add_cs = [&](int32_t t, int32_t mask, bool is_target,
                            bool partial) {
      // Avoid duplicate entries for the same tile (e.g. target_tiles repeating
      // a tile); chunk_run computes each distinct tile once.
      for (const ChunkSum& existing : chunk_sums)
        if (existing.t == t) return;
      ChunkSum cs;
      cs.t = t;
      cs.mask = mask;
      cs.is_target = is_target;
      cs.partial = partial;
      if (t >= 0 && (size_t)t < writer_count.size() &&
          writer_count[(size_t)t] == 1 && writer_run[(size_t)t] >= 0 &&
          runs[(size_t)writer_run[(size_t)t]].fused) {
        cs.prod_run = writer_run[(size_t)t];
      }
      chunk_sums.push_back(cs);
    };
    for (int32_t t : p.target_tiles) add_cs(t, -1, true, false);
    for (int32_t k = 0; k < n_sh; ++k) {
      const bool partial = p.shadow_partial[(size_t)k] != 0;
      add_cs(p.shadow0 + k, partial ? mask0 + k : -1, false, partial);
    }
    bool any_in_reg = false;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      if (!runs[ri].fused) continue;
      std::vector<size_t> idxs;
      for (size_t k = 0; k < chunk_sums.size(); ++k)
        if (chunk_sums[k].prod_run == (int32_t)ri) idxs.push_back(k);
      if (idxs.empty()) continue;
      // Prioritize: targets first, then non-partial shadows, then partial.
      std::stable_sort(idxs.begin(), idxs.end(), [&](size_t a, size_t b) {
        const ChunkSum& A = chunk_sums[a];
        const ChunkSum& B = chunk_sums[b];
        if (A.is_target != B.is_target) return A.is_target;
        if (A.partial != B.partial) return !A.partial;
        return a < b;
      });
      const int64_t room = run_chunk_acc_room(runs[ri]);
      const int64_t need = (int64_t)idxs.size() * nacc;
      // When overflowing, reserve extra registers so step_st addressing and
      // hoisted constants never force spills of splats/lane temps inside the
      // hot 8-lane loop.
      const int64_t eff_room =
          need > room ? std::max<int64_t>(nacc, room - 2) : room;
      const size_t max_reg = (size_t)std::max<int64_t>(1, eff_room / nacc);
      for (size_t j = 0; j < idxs.size() && j < max_reg; ++j) {
        chunk_sums[idxs[j]].in_reg = true;
        any_in_reg = true;
      }
    }
    return any_in_reg;
  }

  // Whether no lane of the program can fail: no check, and every Extract
  // and scatter consecutive (lane_index checks the others).
  bool no_lane_fails() const {
    for (const Instr& I : p.code) switch (I.k) {
        case K::CastI32:
        case K::CheckIndex:
        case K::Reject:
        case K::RejectNonFinite:
          return false;
        case K::Extract:
        case K::AccIndex:
          if (!I.flag) return false;
          break;
        default:
          break;
      }
    return true;
  }

  using Span = std::pair<int64_t, int64_t>;
  static bool span_hit(Span x, Span y) {
    return x.first >= 0 && y.first >= 0 && x.first < y.second &&
           y.first < x.second;
  }
  std::pair<Span, Span> acc_spans_of(const Instr& I) const {
    if (I.law) return {{-1, -1}, {-1, -1}};
    const ValueId v{I.v};
    const int64_t a = e.coff(v), len = e.L(v);
    const int64_t ca = I.aux ? e.comp_off(v) / 8 : -1;
    return {{a, a + len}, {ca, ca >= 0 ? ca + len : -1}};
  }
  static bool spans_hit(std::pair<Span, Span> x, std::pair<Span, Span> y) {
    return span_hit(x.first, y.first) || span_hit(x.first, y.second) ||
           span_hit(x.second, y.first) || span_hit(x.second, y.second);
  }
  // Classifies each AccIndex individually: non-conflicting scatters when no
  // lane can fail run inline inside their fused step; conflicting or
  // possibly-failing scatters defer to commit_deferred.
  void classify_scatters() {
    const size_t n = p.code.size();
    scatter_inline.assign(n, 0);
    has_inline_scatter = false;
    has_deferred_scatter = false;
    const bool can_fail = !no_lane_fails();
    std::vector<size_t> acc_idxs;
    std::vector<std::pair<Span, Span>> spans;
    for (size_t i = 0; i < n; ++i) {
      if (p.code[i].k != K::AccIndex) continue;
      acc_idxs.push_back(i);
      spans.push_back(acc_spans_of(p.code[i]));
    }
    for (size_t idx = 0; idx < acc_idxs.size(); ++idx) {
      bool conflict = p.code[acc_idxs[idx]].law != 0 || can_fail ||
                      !runs[(size_t)run_of[acc_idxs[idx]]].fused ||
                      p.has_if_mask || !p.guards.empty();
      if (!conflict) {
        for (int64_t off : carried_offs)
          if (spans_hit(spans[idx], {{off / 8, off / 8 + 1}, {-1, -1}})) {
            conflict = true;
            break;
          }
      }
      if (!conflict) {
        for (size_t j = 0; j < acc_idxs.size(); ++j)
          if (j != idx && spans_hit(spans[idx], spans[j])) {
            conflict = true;
            break;
          }
      }
      if (conflict) {
        has_deferred_scatter = true;
      } else {
        scatter_inline[acc_idxs[idx]] = 1;
        has_inline_scatter = true;
      }
    }
  }
  // Vectorized TwoSum fold into (dst, comp) over W contiguous lanes, with a
  // cold scalar fallback if any lane's sum or error term is non-finite.
  void emit_fold_at(Value pd, Value pc, Value xv, mj::MemTag dt,
                    mj::MemTag cdt) {
    Value s_val = b().load(Type::F64, pd, 0, dt);
    Value e_val = b().load(Type::F64, pc, 0, cdt);
    e.fold_add(s_val, e_val, xv);
    b().store(s_val, pd, 0, dt);
    b().store(e_val, pc, 0, cdt);
  }
  void emit_scatter_acc(Value pd, Value cbase, Value offb, Value xv,
                        mj::MemTag dt, mj::MemTag cdt, bool comp,
                        Type ty = Type::F64) {
    if (comp)
      emit_fold_at(pd, b().add(cbase, offb), xv, dt, cdt);
    else
      b().store(b().add(b().load(ty, pd, 0, dt), xv), pd, 0, dt);
  }
  void emit_fold_vec(Value pd, Value pc, Value xv, mj::MemTag dt,
                     mj::MemTag cdt) {
    const Value cv = b().load(Type::F64V, pd, 0, dt);
    const Value ev = b().load(Type::F64V, pc, 0, cdt);
    const Emitter::TwoSumStep ts = e.two_sum_step(cv, xv, /*vector=*/true);
    const mj::Block fast = e.block(), slow = e.block({}, true),
                    done = e.block();
    b().br_cond(ts.finite_ok, fast, {}, slow, {});
    b().set_block(fast);
    b().store(ts.s, pd, 0, dt);
    b().store(b().add(ev, ts.err), pc, 0, cdt);
    b().br(done, {});
    b().set_block(slow);
    for (int j = 0; j < W; ++j)
      emit_fold_at(b().add(pd, ci(j * 8)), b().add(pc, ci(j * 8)),
                   b().extract(xv, j), dt, cdt);
    b().br(done, {});
    b().set_block(done);
  }

  // The scatters of one fused step in [first, last): step_lanes lanes, in
  // lane order.
  void scatter_step(Iter& it, size_t first, size_t last, bool inline_only) {
    const int sl = lanes_of(it);
    for (size_t k = first; k < last; ++k) {
      const Instr& I = p.code[k];
      if (I.k != K::AccIndex) continue;
      if (inline_only && !scatter_inline[k]) continue;
      const Value base = b().add(e.A_, ci(e.coff(ValueId{I.v}) * 8));
      const mj::MemTag dt = cell_tag(ValueId{I.v});
      const Value ix = get(it, I.b), v = get(it, I.a);
      const bool comp = I.aux != 0;
      const int64_t c_byte = comp ? e.comp_off(ValueId{I.v}) : -1;
      const Value cbase = comp ? b().add(e.A_, ci(c_byte)) : Value{};
      const mj::MemTag cdt = comp ? adj_word(c_byte) : mj::MemTag{};
      if (I.flag) {
        // Consecutive elements: one add each.
        Value pb;
        int32_t disp = 0;
        if (comp) {
          contig_addr(it, I, base, 0, ix, true, &pb, &disp);
          const Value pc0 = b().add(pb, ci(c_byte - e.coff(ValueId{I.v}) * 8));
          if (sl == W) {
            emit_fold_vec(pb, pc0, v, dt, cdt);
          } else {
            for (int j = 0; j < sl; ++j)
              emit_fold_at(b().add(pb, ci(j * 8)), b().add(pc0, ci(j * 8)),
                           b().extract(v, j), dt, cdt);
          }
        } else {
          contig_addr(it, I, base, 0, ix, sl < W, &pb, &disp);
          if (sl < W) {
            for (int j = 0; j < sl; ++j)
              b().store(b().add(b().load(Type::F64, pb, j * 8, dt),
                                b().extract(v, j)),
                        pb, j * 8, dt);
          } else {
            b().store(b().add(b().load(Type::F64V, pb, disp, dt), v), pb, disp,
                      dt);
          }
        }
        continue;
      }
      for (int j = 0; j < sl; ++j) {
        const Value at = b().f64_to_i64(b().extract(ix, j));
        const Value offb = b().shl(at, ci(3));
        const Value pd = b().add(base, offb);
        emit_scatter_acc(pd, cbase, offb, b().extract(v, j), dt, cdt, comp);
      }
    }
  }

  // The i64 index of lane l of scatter I's index tile (s: the block's
  // first lane).
  Value scatter_index(const Instr& I, Value s, Value l) {
    if (I.b == p.iv) return b().add(b().add(lo_, s), l);
    return b().f64_to_i64(lane_ld(Type::F64, I.b, l));
  }
  // Whether the deferred scatters may commit scatter by scatter: every one
  // adds to consecutive elements, and two whose cells overlap read the same
  // index and start at the same cell offset (the interpreter's
  // commit_deferred makes the same choice).
  bool consecutive_commit(const std::vector<const Instr*>& acc) const {
    for (size_t a = 0; a < acc.size(); ++a) {
      if (!acc[a]->flag) return false;
      const auto sa = acc_spans_of(*acc[a]);
      for (size_t c = 0; c < a; ++c) {
        const bool same =
            acc[c]->b == acc[a]->b &&
            e.coff(ValueId{acc[c]->v}) == e.coff(ValueId{acc[a]->v}) &&
            acc[c]->aux == acc[a]->aux;
        if (!same && spans_hit(sa, acc_spans_of(*acc[c]))) return false;
      }
    }
    return true;
  }
  void commit_deferred(Value s, Value n, bool deferred_only = false) {
    std::vector<const Instr*> acc;
    for (size_t k = 0; k < p.code.size(); ++k) {
      if (p.code[k].k != K::AccIndex) continue;
      if (deferred_only && scatter_inline[k]) continue;
      acc.push_back(&p.code[k]);
    }
    if (acc.empty()) return;
    const auto cell_base = [&](const Instr& I) {
      return I.law ? dyn_ptr_[(size_t)I.c]
                   : b().add(e.A_, ci(e.coff(ValueId{I.v}) * 8));
    };
    const auto acc_tag = [&](const Instr& I) {
      return I.law ? mj::MemTag{} : cell_tag(ValueId{I.v});
    };
    // Partition into connected components by overlapping cell spans:
    // disjoint consecutive scatters stay vectorized; only conflicting pairs
    // commit lane by lane in exact program/trip order.
    std::vector<uint8_t> visited(acc.size(), 0);
    for (size_t i = 0; i < acc.size(); ++i) {
      if (visited[i]) continue;
      std::vector<size_t> gidx;
      std::vector<size_t> q{i};
      visited[i] = 1;
      while (!q.empty()) {
        const size_t cur = q.back();
        q.pop_back();
        gidx.push_back(cur);
        const auto cs = acc_spans_of(*acc[cur]);
        for (size_t j = 0; j < acc.size(); ++j) {
          const bool dyn_pair = acc[cur]->law != 0 && acc[j]->law != 0;
          if (!visited[j] &&
              (dyn_pair || spans_hit(cs, acc_spans_of(*acc[j])))) {
            visited[j] = 1;
            q.push_back(j);
          }
        }
      }
      std::sort(gidx.begin(), gidx.end());
      std::vector<const Instr*> group;
      group.reserve(gidx.size());
      for (size_t gi : gidx) group.push_back(acc[gi]);
      bool any_dyn_in_group = false;
      for (const Instr* I : group)
        if (I->law) any_dyn_in_group = true;
      const bool consec =
          (!any_dyn_in_group && consecutive_commit(group)) ||
          (any_dyn_in_group && group.size() == 1 && group[0]->flag != 0);
      if (consec) {
        for (const Instr* I : group) {
          const Value first_b = b().shl(scatter_index(*I, s, ci(0)), ci(3));
          const Value d = b().add(cell_base(*I), first_b);
          const Value v = tile_addr(I->a);
          const mj::MemTag dt = acc_tag(*I);
          const int64_t c_byte = I->aux ? e.comp_off(ValueId{I->v}) : -1;
          const Value c =
              I->aux ? b().add(b().add(e.A_, ci(c_byte)), first_b) : Value{};
          const mj::MemTag cdt = I->aux ? adj_word(c_byte) : mj::MemTag{};
          const auto step = [&](Value idx, bool vec) {
            const Value off = b().shl(idx, ci(3));
            const Value pd = b().add(d, off);
            const Type ty = vec ? Type::F64V : Type::F64;
            const Value xv = b().load(ty, b().add(v, off), 0, bank_tag);
            if (I->aux && vec)
              emit_fold_vec(pd, b().add(c, off), xv, dt, cdt);
            else
              emit_scatter_acc(pd, c, off, xv, dt, cdt, I->aux != 0, ty);
          };
          const Value rem = for_lanes_from(
              ci(0), n, W, [&](Value idx) { step(idx, true); },
              /*cond_le=*/W > 4, /*need_end=*/W > 4);
          if (W > 4)
            for_lanes_from(rem, n, 1, [&](Value ti) { step(ti, false); });
        }
        continue;
      }
      for_lanes(n, 1, [&](Value l) {
        for (const Instr* I : group) {
          const Value offb = b().shl(scatter_index(*I, s, l), ci(3));
          const Value pd = b().add(cell_base(*I), offb);
          const int64_t c_byte = I->aux ? e.comp_off(ValueId{I->v}) : -1;
          emit_scatter_acc(pd, I->aux ? b().add(e.A_, ci(c_byte)) : Value{},
                           offb, lane_ld(Type::F64, I->a, l), acc_tag(*I),
                           I->aux ? adj_word(c_byte) : mj::MemTag{},
                           I->aux != 0);
        }
      });
    }
  }

  // --- the loop -----------------------------------------------------------
  Value lo_;
  int64_t iv_lo_ = INT32_MIN, iv_hi_ = INT32_MAX;
  Code::BlockCounts* counts = nullptr;
  // Adds one to counter k of this loop (STANLI_CPP_JIT_COUNT).
  void bump(int k) {
    if (!counts) return;
    b().call((const void*)&h_bump_block_count, mj::sig_of(&h_bump_block_count),
             {e.ptr(&counts->n[k])});
  }

  bool emit() {
    if (!p.ok || p.ntiles <= 0) return false;
    if (W != 2 && W != 4 && W != 8) return false;
    const int64_t bank_bytes = (int64_t)(p.ntiles + n_sh) * kTileBytes;
    for (const Instr& I : p.code) {
      if ((I.k == K::Extract || I.k == K::AccIndex) && !I.law &&
          e.L(ValueId{I.v}) >= (1ll << 31))
        return false;
      if (I.k == K::AccIndex && !e.has_cell(ValueId{I.v})) return false;
    }
    for (const auto& sw : plan.shadow_writes) {
      sh_cell.push_back(sw.adj_off * 8);
      const int64_t c = sw.compensated ? e.comp_off(ValueId{sw.dst}) : -1;
      sh_comp.push_back(c);
      if (carried_index(sw.adj_off * 8) < 0)
        carried_offs.push_back(sw.adj_off * 8);
      if (c >= 0 && carried_index(c) < 0) carried_offs.push_back(c);
    }
    plan_runs();
    classify_scatters();

    // lo, hi -> trip as ForBlockCheck and ForFwdInit compute them.
    const Value lo = b().f64_to_i64(e.get(e.in(op, 0)));
    const Value hi = b().f64_to_i64(e.get(e.in(op, 1)));
    lo_ = lo;
    const Value trip = b().add(b().sub(hi, lo), ci(1));
    const Value tripc = b().select(b().cmp(Cond::Gt, trip, ci(0)), trip, ci(0));
    const auto flush_plain = [&] {
      e.spill_all();
      e.last_adj_ = Emitter::LastAdj{};
    };
    const auto emit_plain = [&](Value from, Value end) {
      e.env_.clear();
      e.plain_loop(op, depth, from, end);
      if (!e.err_.empty()) return false;
      flush_plain();
      return true;
    };
    // Every part reads memory: store what the environment holds.
    flush_plain();

    // B: 64, or with constant bounds and fewer than 64 trips, the trip
    // count rounded down to 4; no blocks below kMinBlockTrips.
    int64_t B = 64;
    bool static_trip = false;
    int64_t strip = 0, slo = 0;
    // With constant bounds, vm_run_block_for's checks below have one
    // answer, decided here: a loop that passes them needs no copy of the
    // plain loop for the case that they fail, and one that fails them runs
    // only the plain loop.
    bool static_ok = false;
    bool static_checks_ok = false;
    if (cp.const_bounds) {
      const auto clo = e.fn_consts_.vals.find(e.in(op, 0).v);
      const auto chi = e.fn_consts_.vals.find(e.in(op, 1).v);
      if (clo != e.fn_consts_.vals.end() && chi != e.fn_consts_.vals.end()) {
        static_trip = true;
        slo = (int64_t)clo->second;
        strip = (int64_t)chi->second - slo + 1;
        if (strip < 64) B = strip & ~int64_t{3};
        if (strip < kMinBlockTrips || strip < B) B = 0;
        if (B > 0 && std::fabs(clo->second) < 1e15 &&
            std::fabs(chi->second) < 1e15) {
          static_checks_ok = strip >= kMinTileTrips &&
                             strip >= kMinBlockTrips && slo >= INT32_MIN &&
                             slo <= INT32_MAX &&
                             strip <= (int64_t)INT32_MAX - slo + 1;
          if (static_checks_ok)
            for (const auto& cc : plan.contig_checks) {
              if (cc.is_dyn) continue;
              const int64_t size = e.m_.types[cc.base].size();
              const int64_t first =
                  cc.wrapped ? (int64_t)(int32_t)((uint32_t)(int32_t)slo +
                                                  (uint32_t)cc.off)
                             : slo + cc.off;
              static_checks_ok = static_checks_ok && strip <= size &&
                                 first >= 0 && first <= size - strip;
            }
          static_ok = static_checks_ok && p.dyn_bases.empty();
          if (static_ok) {
            iv_lo_ = slo;
            iv_hi_ = slo + strip - 1;
          } else if (!static_checks_ok) {
            B = 0;
          }
        }
      }
    }
    if (static_trip && strip >= 64 && !static_checks_ok && p.has_if_mask &&
        (op.law & kForChunkReduce) != 0) {
      // Preserve 64-lane chunk-reduce semantics via the interpreter when
      // compile-time contig_checks fail on a >=64-trip loop (e.g., guarded
      // Extract from an array shorter than the trip count).
      e.err_ = "kForChunkReduce contig check failed";
      return true;
    }
    const bool chunk = B == 64 && (op.law & kForChunkReduce) != 0;
    if (B > 0 && B < blk::kTile) tile_lanes = B;
    const bool single_fused =
        !use_guards_ && !p.has_if_mask && runs.size() == 1 && runs[0].fused;
    const bool can_chunk =
        !use_guards_ && !p.has_if_mask && chunk &&
        (plan_chunk_sums() || (p.target_tiles.empty() && n_sh == 0));
    fuse_chunk = can_chunk;
    single_run_commit = single_fused && (!chunk || fuse_chunk);
    fuse_commit = single_run_commit || fuse_chunk;
    chunk_scatter = fuse_chunk && has_inline_scatter;
    if (single_run_commit) {
      for (int32_t t : p.target_tiles) always_store[(size_t)t] = 0;
      for (int32_t k = 0; k < n_sh; ++k) {
        always_store[(size_t)(p.shadow0 + k)] = 0;
        always_store[(size_t)(mask0 + k)] = 0;
      }
      for (size_t k = 0; k < p.code.size(); ++k) {
        const Instr& I = p.code[k];
        if (I.k == K::AccIndex && scatter_inline[k]) {
          always_store[(size_t)I.a] = 0;
          always_store[(size_t)I.b] = 0;
        }
      }
      if (p.iv >= 0) iv_in_memory = always_store[(size_t)p.iv] != 0;
    }

    // The plain loop: (from, end, then) with then 0 exit, 1 the next full
    // block, 2 the tail.
    const mj::Block rep = e.block({Type::I64, Type::I64, Type::I32});
    const mj::Block exit = e.block();
    // Without blocks (B == 0 with a constant trip count), the plain loop
    // runs every trip and the block states below are never made.
    const bool blocked = !(B == 0 && static_trip);
    mj::Block full_head, tail;
    std::vector<uint32_t> rem_pre;

    if (e.count_fb_) {
      e.code_.block_counts.push_back(std::make_unique<Code::BlockCounts>());
      counts = e.code_.block_counts.back().get();
      counts->op = oi.v;
    }
    bump(0);
    if (!blocked) {
      b().br(rep, {lo, b().add(lo, tripc), e.ci32(0)});
    } else {
      full_head = e.block({Type::I64});
      const mj::Block tiles = e.block({Type::I64, Type::I64, Type::I32});
      const mj::Block after_full = e.block({Type::I64});
      tail = e.block({Type::I64});
      const mj::Block setup = e.block();
      if (static_ok) {
        b().br(setup, {});
      } else {
        // vm_run_block_for's checks.
        Value ok = b().cmp(Cond::Ge, trip, ci(kMinTileTrips));
        ok = b().band(ok, b().cmp(Cond::Ge, trip, ci(kMinBlockTrips)));
        ok = b().band(ok, b().cmp(Cond::Ge, lo, ci(INT32_MIN)));
        ok = b().band(ok, b().cmp(Cond::Le, lo, ci(INT32_MAX)));
        ok = b().band(ok, b().cmp(Cond::Le, trip,
                                  b().add(b().sub(ci(INT32_MAX), lo), ci(1))));
        // Load 1D dynamic buffer bases & extents once in the prologue when the
        // loop accesses any kDyn container (no-op on static loops).
        dyn_ptr_.assign(p.dyn_bases.size(), Value{});
        dyn_len_.assign(p.dyn_bases.size(), Value{});
        for (size_t k = 0; k < p.dyn_bases.size(); ++k) {
          const auto& db = p.dyn_bases[k];
          const ValueId desc_v =
              db.is_adj ? ValueId{db.primal_v} : ValueId{db.v};
          const int64_t doff = e.voff(desc_v) * 8;
          const Value r32 = b().load(Type::I32, e.V_, (int32_t)(doff + 24),
                                     e.key_tag(e.voff(desc_v) + 3));
          ok = b().band(ok, b().cmp(Cond::Eq, r32, e.ci32(1)));
          const Value d32 = b().load(Type::I32, e.V_, (int32_t)(doff + 8),
                                     e.key_tag(e.voff(desc_v) + 1));
          dyn_len_[k] = b().sext(d32);
          if (!db.is_adj) {
            const Value p64 = b().load(Type::I64, e.V_, (int32_t)doff,
                                       e.key_tag(e.voff(desc_v)));
            dyn_ptr_[k] = p64;
            ok = b().band(ok, b().cmp(Cond::Ne, p64, ci(0)));
          }
        }
        for (const auto& cc : plan.contig_checks) {
          Value size_v;
          if (cc.is_dyn) {
            bool found = false;
            for (size_t k = 0; k < p.dyn_bases.size(); ++k) {
              const auto& db = p.dyn_bases[k];
              if ((!db.is_adj && db.v == cc.base) ||
                  (db.is_adj && db.primal_v == cc.base)) {
                size_v = dyn_len_[k];
                found = true;
                break;
              }
            }
            if (!found) {
              const int64_t doff = e.voff(ValueId{cc.base}) * 8;
              const Value r32 =
                  b().load(Type::I32, e.V_, (int32_t)(doff + 24),
                           e.key_tag(e.voff(ValueId{cc.base}) + 3));
              ok = b().band(ok, b().cmp(Cond::Eq, r32, e.ci32(1)));
              size_v =
                  b().sext(b().load(Type::I32, e.V_, (int32_t)(doff + 8),
                                    e.key_tag(e.voff(ValueId{cc.base}) + 1)));
            }
          } else {
            size_v = ci(e.m_.types[cc.base].size());
          }
          Value first;
          if (cc.wrapped) {
            const Value l32 = b().narrow(lo);
            first = b().sext(b().add(l32, e.ci32(cc.off)));
          } else {
            first = b().add(lo, ci(cc.off));
          }
          ok = b().band(ok, b().cmp(Cond::Le, trip, size_v));
          ok = b().band(ok, b().cmp(Cond::Ge, first, ci(0)));
          ok = b().band(ok, b().cmp(Cond::Le, first, b().sub(size_v, trip)));
        }
        // When a check fails, the whole loop runs as its own copy of the plain
        // loop, so that setup's values dominate every block state below.
        const mj::Block rep_pre = e.block();
        bool any_dyn_adj = false;
        for (const auto& db : p.dyn_bases)
          if (db.is_adj) any_dyn_adj = true;
        if (!any_dyn_adj) {
          b().br_cond(ok, setup, {}, rep_pre, {});
        } else {
          mj::Block cur_ok = e.block();
          b().br_cond(ok, cur_ok, {}, rep_pre, {});
          for (size_t k = 0; k < p.dyn_bases.size(); ++k) {
            const auto& db = p.dyn_bases[k];
            if (!db.is_adj) continue;
            b().set_block(cur_ok);
            const uint32_t cell = e.fn_.val_to_adj_cell[db.v];
            const uint32_t hid =
                static_cast<uint32_t>(e.m_.types.size()) + 1u + cell;
            const Value ap =
                b().call((const void*)&blk::ensure_block_dyn_adj,
                         mj::sig_of(&blk::ensure_block_dyn_adj),
                         {e.F_, ci(e.voff(ValueId{db.primal_v}) * 8),
                          ci(e.coff(ValueId{db.v}) * 8), e.ci32((int32_t)hid)});
            dyn_ptr_[k] = ap;
            const mj::Block next_ok =
                (k + 1 < p.dyn_bases.size()) ? e.block() : setup;
            b().br_cond(b().cmp(Cond::Ne, ap, ci(0)), next_ok, {}, rep_pre, {});
            cur_ok = next_ok;
          }
          if (cur_ok.id != setup.id) {
            b().set_block(cur_ok);
            b().br(setup, {});
          }
        }
        b().set_block(rep_pre);
        bump(1);
        rem_pre = e.remaining_;
        if (!emit_plain(lo, b().add(lo, tripc))) return true;
        b().br(exit, {});
        // The second copy reads the same values as the first.
        e.remaining_ = rem_pre;
      }
      b().set_block(setup);
      emit_setup(bank_bytes);
      if (!e.err_.empty()) return true;
      b().br(full_head, {ci(0)});

      // Full blocks.
      b().set_block(full_head);
      {
        const Value s = b().param(full_head, 0);
        const mj::Block go = e.block();
        b().br_cond(b().cmp(Cond::Le, b().add(s, ci(B)), trip), go, {},
                    after_full, {s});
        b().set_block(go);
        if (e.udf_budget_) e.emit_udf_poll(e.ci(0));
        b().br(tiles, {s, ci(B), e.ci32(1)});
      }
      // The partial block (a multiple of 4 lanes) after full 64-lane
      // blocks.
      b().set_block(after_full);
      {
        const Value s = b().param(after_full, 0);
        if (B == 64) {
          const Value rest = b().sub(trip, s);
          const Value want = b().band(
              b().band(b().cmp(Cond::Gt, s, ci(0)), b().cmp(Cond::Lt, s, trip)),
              b().cmp(Cond::Ge, rest, ci(4)));
          const mj::Block go = e.block();
          b().br_cond(want, go, {}, tail, {s});
          b().set_block(go);
          b().br(tiles, {s, b().band(rest, ci(~int64_t{3})), e.ci32(2)});
        } else {
          b().br(tail, {s});
        }
      }
      // One block of n lanes from trip s; then the next full block (1) or
      // the tail (2).
      b().set_block(tiles);
      {
        const Value s = b().param(tiles, 0), n = b().param(tiles, 1),
                    then = b().param(tiles, 2);
        // A lane failed: the trips from s + k run as the plain loop.
        const mj::Block fail = e.block({Type::I64}, true);
        bump(2);
        if (fuse_chunk) {
          const mj::Block c64 = e.block(), clanes = e.block(),
                          committed = e.block();
          b().br_cond(b().cmp(Cond::Eq, n, ci(64)), c64, {}, clanes, {});
          const mj::Block relanes = chunk_scatter ? e.block({}, true) : clanes;
          b().set_block(c64);
          chunk_run(s, fail, relanes);
          if (!e.err_.empty()) return true;
          b().br(committed, {});
          const auto emit_lane_fallback = [&](mj::Block blk, bool skip_inline,
                                              bool deferred_only) {
            b().set_block(blk);
            if (skip_inline) no_scatter = true;
            emit_tiles(s, n, fail);
            if (skip_inline) no_scatter = false;
            if (!e.err_.empty()) return false;
            if (!single_run_commit) {
              commit_lanes(n);
              commit_deferred(s, n, deferred_only);
            }
            b().br(committed, {});
            return true;
          };
          if (!emit_lane_fallback(clanes, false, false)) return true;
          if (chunk_scatter && !emit_lane_fallback(relanes, true, true))
            return true;
          b().set_block(committed);
        } else {
          emit_tiles(s, n, fail);
          if (!e.err_.empty()) return true;
          if (single_run_commit) {
          } else if (chunk) {
            const mj::Block c64 = e.block(), clanes = e.block(),
                            committed = e.block();
            b().br_cond(b().cmp(Cond::Eq, n, ci(64)), c64, {}, clanes, {});
            b().set_block(c64);
            commit_chunk(n);
            b().br(committed, {});
            b().set_block(clanes);
            commit_lanes(n);
            b().br(committed, {});
            b().set_block(committed);
          } else {
            commit_lanes(n);
          }
          if (!single_run_commit) commit_deferred(s, n);
        }
        const Value next = b().add(s, n);
        const mj::Block to_tail = e.block();
        b().br_cond(b().cmp(Cond::Eq, then, e.ci32(1)), full_head, {next},
                    to_tail, {});
        b().set_block(to_tail);
        b().br(tail, {next});
        b().set_block(fail);
        bump(3);
        b().br(rep, {b().add(b().add(lo, s), b().param(fail, 0)),
                     b().add(b().add(lo, s), n), then});
      }
      b().set_block(tail);
      // With constant bounds every path reaches the tail at the same trip:
      // after the full blocks and the partial block, or after the plain
      // loop that replays a failed block up to its end.
      int64_t tail0 = strip;
      if (static_ok) {
        if (B == 64) {
          tail0 = strip / 64 * 64;
          const int64_t rest = strip - tail0;
          if (tail0 > 0 && rest >= 4) tail0 += rest & ~int64_t{3};
        } else {
          tail0 = B;
        }
      }
      if (static_ok && (tail0 == strip || e.unroll_fits(op, strip - tail0))) {
        // Its few trips, as copies of the body. They read the values that
        // the plain loop below reads.
        const std::vector<uint32_t> rem_tail = e.remaining_;
        e.env_.clear();
        e.unrolled_trips(op, depth, slo + tail0, strip - tail0);
        if (!e.err_.empty()) return true;
        e.spill_all();
        e.last_adj_ = Emitter::LastAdj{};
        b().br(exit, {});
        e.remaining_ = rem_tail;
      } else {
        const Value s = b().param(tail, 0);
        const mj::Block go = e.block();
        b().br_cond(b().cmp(Cond::Lt, s, trip), go, {}, exit, {});
        b().set_block(go);
        if (e.target_.isa == mj::Isa::Wasm) {
          // WebAssembly has structured control flow only, and the shared
          // plain loop makes the loop irreducible: the block loop and the
          // tail both enter it. The tail runs its own copy instead, so
          // that a lane failure is the plain loop's only entry.
          const std::vector<uint32_t> rem = e.remaining_;
          if (!emit_plain(b().add(lo, s), b().add(lo, trip))) return true;
          b().br(exit, {});
          e.remaining_ = rem;
        } else {
          b().br(rep, {b().add(lo, s), b().add(lo, trip), e.ci32(0)});
        }
      }
    }

    // The plain loop over [from, end).
    b().set_block(rep);
    {
      const Value from = b().param(rep, 0), end = b().param(rep, 1),
                  then = b().param(rep, 2);
      if (!emit_plain(from, end)) return true;
      if (!blocked) {
        b().br(exit, {});
      } else {
        const Value s = b().sub(end, lo);
        const mj::Block more = e.block(), to_tail = e.block();
        b().br_cond(b().cmp(Cond::Eq, then, e.ci32(0)), exit, {}, more, {});
        b().set_block(more);
        b().br_cond(b().cmp(Cond::Eq, then, e.ci32(1)), full_head, {s}, to_tail,
                    {});
        b().set_block(to_tail);
        b().br(tail, {s});
      }
    }
    b().set_block(exit);
    e.env_.clear();
    e.last_adj_ = Emitter::LastAdj{};
    ++e.st_.block_loops;
    return true;
  }

  // Once per loop: the bank, the invariant tiles and the hoisted
  // instructions.
  // Invariant tile t holds x: the scalar for fused runs, and the tile's
  // lanes when memory needs them.
  std::vector<uint8_t> in_mem_;
  int64_t tile_lanes = blk::kTile;  // lanes that a block reads
  void fill(int32_t t, Value x) {
    inv[t] = x;
    if (!in_mem_[(size_t)t]) return;
    const Value xv = b().splat(x);
    const Value base = tile_addr(t);
    for (int64_t l = 0; l < tile_lanes; l += W)
      b().store(xv, base, (int32_t)(l * 8), bank_tag);
  }
  void emit_setup(int64_t bank_bytes) {
    const int64_t aligned = (bank_bytes + 15) & ~int64_t{15};
    if (bank_bytes <= kStackBankBytes &&
        e.stack_bank_used_ <= kMaxFnStackBankBytes - aligned) {
      bank = b().alloca_((uint32_t)bank_bytes, 16);
      bank_tag = mj::MemTag{kAliasBlockBank, false, false};
      e.stack_bank_used_ += aligned;
    } else {
      bank_tag = mj::MemTag{};
      bank = b().call((const void*)&h_block_bank, mj::sig_of(&h_block_bank),
                      {e.F_, ci(bank_bytes)});
      e.fail_if(b().cmp(Cond::Eq, bank, ci(0)));
    }
    lp_adj = b().load(Type::F64, e.F_, fo::lp_adj, Emitter::kFrameTag);
    {
      Value v = vsplat(0.0);
      for (int j = 1; j < W; ++j) v = b().insert(v, cf((double)j), j);
      lane_iota = v;
    }
    // Fused runs read an invariant as a scalar; its tile is filled only
    // for a call, a hoisted instruction or the commit.
    std::vector<uint8_t> in_mem((size_t)(p.ntiles + n_sh), 0);
    std::vector<int32_t> r;
    for (size_t k = 0; k < p.code.size(); ++k) {
      if (runs[(size_t)run_of[k]].fused) continue;
      reads_of(p.code[k], r);
      for (int32_t t : r) in_mem[(size_t)t] = 1;
    }
    for (const Instr& I : p.hoisted) {
      if (inline_ok(I)) continue;
      reads_of(I, r);
      for (int32_t t : r) in_mem[(size_t)t] = 1;
      in_mem[(size_t)I.y] = 1;
    }
    for (size_t t = 0; t < in_mem.size(); ++t)
      if (always_store[t]) in_mem[t] = 1;
#ifndef STANLI_NO_STDIO
    if (e.why_) {
      // STANLI_CPP_JIT_WHY: the program, its runs, and the tiles that
      // memory holds.
      std::fprintf(stderr,
                   "cppjit-block: op=%u fuse_commit=%d fuse_chunk=%d "
                   "targets=%zu shadows=%d hoisted=%zu runs=%zu iv=%d "
                   "iv_in_memory=%d chunk_accs=%lld/%lld chunk_scatter=%d\n",
                   oi.v, (int)fuse_commit, (int)fuse_chunk,
                   p.target_tiles.size(), n_sh, p.hoisted.size(), runs.size(),
                   p.iv, (int)iv_in_memory, (long long)chunk_accs(),
                   (long long)chunk_acc_room(), (int)chunk_scatter);
      for (size_t k = 0; k < p.code.size(); ++k) {
        const Instr& I = p.code[k];
        std::fprintf(stderr,
                     "  [%zu] run %d%s k=%d sub=%d y=%d a=%d b=%d c=%d d=%d "
                     "da=%d db=%d\n",
                     k, run_of[k], runs[(size_t)run_of[k]].fused ? "" : " call",
                     (int)I.k, (int)I.sub, I.y, I.a, I.b, I.c, I.d, I.da, I.db);
      }
      std::fprintf(stderr, "  in memory:");
      for (size_t t = 0; t < in_mem.size(); ++t)
        if (in_mem[t])
          std::fprintf(stderr, " %zu%s", t, inv.count((int32_t)t) ? "i" : "");
      std::fprintf(stderr, "\n");
    }
#endif
    in_mem_ = in_mem;
    for (const auto& s : p.splats)
      fill(s.tile,
           b().load(Type::F64, e.V_, (int32_t)(e.voff(ValueId{s.v}) * 8),
                    e.key_tag(e.voff(ValueId{s.v}))));
    for (const auto& c : p.consts) fill(c.tile, cf(c.c));
    for (const auto& u : p.inv_unary) {
      // unary_value of the invariant, as the interpreter computes it.
      const Value x = inv.count(u.x)
                          ? inv[u.x]
                          : b().load(Type::F64, tile_addr(u.x), 0, bank_tag);
      Value y;
      if (Emitter::can_inline_elem_math(u.u, u.aux)) {
        y = e.emit_elem_math(u.u, x);
      } else if (const PureUnary f = pure_unary((uint16_t)u.u, u.aux)) {
        y = b().call((const void*)f, Sig{Type::F64, {Type::F64}}, {x},
                     /*nomem=*/true);
      } else {
        const Value dst = tile_addr(u.tile);
        const Value rc = b().call(
            (const void*)&h_unary, mj::sig_of(&h_unary),
            {e.F_, e.ci32((int32_t)u.u), e.ci32((int32_t)u.aux), x, dst});
        e.fail_if(rc);
        y = b().load(Type::F64, dst, 0, bank_tag);
      }
      fill(u.tile, y);
    }
    for (int32_t t : p.lp_tiles) fill(t, b().add(cf(0.0), lp_adj));
    // Hoisted instructions: pure lane ops of invariants, so every lane
    // holds the same value. An inline one runs once on the scalars; a call
    // runs over the tile.
    for (const Instr& I : p.hoisted) {
      if (inline_ok(I)) {
        Iter it;
        it.fail = e.block({}, true);
        it.i = ci(0);
        std::vector<int32_t> rd;
        reads_of(I, rd);
        for (int32_t t : rd)
          it.cur[t] = inv.count(t)
                          ? b().splat(inv[t])
                          : b().load(Type::F64V, tile_addr(t), 0, bank_tag);
        lane_instr(it, I);
        const mj::Block done = e.block();
        b().br(done, {});
        b().set_block(it.fail);  // pure lane ops never fail
        e.fail_now();
        b().set_block(done);
        for (int32_t t : it.wrote) fill(t, b().extract(it.cur[t], 0));
      } else {
        call_instr(I, ci(tile_lanes), false);
        inv[I.y] = b().load(Type::F64, tile_addr(I.y), 0, bank_tag);
      }
    }
    if (p.has_if_mask) {
      if_masks_ptr = b().alloca_((uint32_t)(p.if_conds.size() * 8), 8);
      if_cond_ready.assign(p.if_conds.size(), 0);
    }
    if (use_guards_) {
      Value gok = e.ci32(0);
      for (size_t g = 0; g < p.guards.size(); ++g) {
        Value fin = e.ci32(1);
        for (uint32_t v : plan.arm_guards[g].finite) {
          const Value val =
              b().load(Type::F64, e.V_, (int32_t)(e.voff(ValueId{v}) * 8),
                       e.key_tag(e.voff(ValueId{v})));
          fin = b().band(fin, finite(val));
        }
        gok = b().bor(gok, b().shl(fin, e.ci32((int32_t)g)));
      }
      guards_ok_ = gok;
    }
  }

  // Returns i32: 0 = mixed, 1 = all false (== 0.0), 2 = all true (!= 0.0).
  Value eval_guard_cond(int32_t cond_tile, Value n) {
    if (const Value* it_inv = inv.get(cond_tile)) {
      const Value nz = b().cmp(Cond::Ne, *it_inv, cf(0.0));
      return b().select(nz, e.ci32(2), e.ci32(1));
    }
    const int32_t all_bits = (1 << W) - 1;
    const mj::Block head = e.block({Type::I64, Type::I32, Type::I32});
    const mj::Block chk_end = e.block();
    const mj::Block body = e.block();
    const mj::Block done = e.block({Type::I32});
    b().br(head, {ci(0), e.ci32(0), e.ci32(0)});
    b().set_block(head);
    const Value i = b().param(head, 0);
    const Value st = b().param(head, 1);
    const Value sf = b().param(head, 2);
    const Value mixed = b().band(b().cmp(Cond::Ne, st, e.ci32(0)),
                                 b().cmp(Cond::Ne, sf, e.ci32(0)));
    b().br_cond(mixed, done, {e.ci32(0)}, chk_end, {});
    b().set_block(chk_end);
    const Value end_res =
        b().select(b().cmp(Cond::Eq, st, e.ci32(0)), e.ci32(1), e.ci32(2));
    b().br_cond(b().cmp(Cond::Ge, i, n), done, {end_res}, body, {});
    b().set_block(body);
    Value lane_bits = e.ci32(all_bits);
    if (W > 4) {
      lane_bits = b().select(b().cmp(Cond::Le, b().add(i, ci(W)), n),
                             e.ci32(all_bits), e.ci32(0xF));
    }
    const Value mm = cond_movemask(cond_tile, i, lane_bits);
    const Value nst = b().bor(st, mm);
    const Value nsf = b().bor(sf, b().bxor(mm, lane_bits));
    b().br(head, {b().add(i, ci(W)), nst, nsf});
    b().set_block(done);
    return b().param(done, 0);
  }

  // Fills shadow tiles skipped by `holds` in instruction range [first, last).
  void fill_skipped_shadows(size_t first, size_t last, Value holds, Value n) {
    if (p.fills.empty()) return;
    for (size_t k = first; k < last; ++k) {
      const Instr& I = p.code[k];
      for (const int32_t t : {I.da, I.db, I.dc}) {
        if (!is_shadow(t)) continue;
        std::vector<const blk::Prog::Fill*> matches;
        for (const blk::Prog::Fill& F : p.fills)
          if (F.tile == t && ((I.guards >> F.guard) & 1u))
            matches.push_back(&F);
        if (matches.empty()) continue;
        if (matches.size() == 1 &&
            I.guards == (uint16_t)(1u << matches[0]->guard)) {
          bcast_tile(t, matches[0]->v, n);
          continue;
        }
        const mj::Block done = e.block();
        for (size_t m = 0; m < matches.size(); ++m) {
          const auto* F = matches[m];
          const mj::Block do_fill = e.block();
          const mj::Block next_check = e.block();
          b().br_cond(
              b().cmp(Cond::Ne,
                      b().band(holds, e.ci32((int32_t)(1u << F->guard))),
                      e.ci32(0)),
              do_fill, {}, next_check, {});
          b().set_block(do_fill);
          bcast_tile(t, F->v, n);
          b().br(done, {});
          b().set_block(next_check);
        }
        b().br(done, {});
        b().set_block(done);
      }
    }
  }

  void run_one_run(size_t ri, Value s, Value n, mj::Block fail) {
    const Run& R = runs[ri];
    if (R.fused) {
      fused_run(R.first, R.last, (int)ri, s, n, fail, false);
    } else {
      for (size_t k = R.first; k < R.last; ++k) call_instr(p.code[k], n, true);
    }
  }
  // run_tiles(s, n, true): the shadows' start, then each run.
  void emit_tiles(Value s, Value n, mj::Block fail) {
    validated_idx_limit = {};
    emit_iv_tile(s, n);
    if (!single_run_commit) init_shadow_tiles(n, [](int32_t) { return false; });
    if (p.has_if_mask) {
      if_cond_ready.assign(p.if_conds.size(), 0);
      cur_if_cond_tile = -1;
      cur_if_slot = -1;
      cur_if_want_true = false;
      cur_if_n = n;
    }
    const bool use_guards = use_guards_;
    Value known = use_guards ? e.ci32(0) : Value{};
    Value holds = use_guards ? e.ci32(0) : Value{};
    for (size_t r = 0; r < runs.size(); ++r) {
      const Run& R = runs[r];
      if (R.last == R.first + 1 && p.code[R.first].k == K::IfBegin) {
        const Instr& I = p.code[R.first];
        const Value arm_mask =
            ref_mask_i64({I.d, I.flag == 0}, n, all_mask_i64(n));
        // Find matching IfEnd run.
        size_t end_r = r + 1;
        while (end_r < runs.size() &&
               !(runs[end_r].last == runs[end_r].first + 1 &&
                 p.code[runs[end_r].first].k == K::IfEnd))
          ++end_r;
        const mj::Block enter_arm = e.block(), after_arm = e.block();
        b().br_cond(b().cmp(Cond::Eq, arm_mask, ci(0)), after_arm, {},
                    enter_arm, {});
        b().set_block(enter_arm);
        const int32_t saved_cond = cur_if_cond_tile;
        const int32_t saved_slot = cur_if_slot;
        const bool saved_want = cur_if_want_true;
        cur_if_cond_tile = I.a;
        cur_if_slot = I.d;
        cur_if_want_true = I.flag == 0;
        for (size_t ir = r + 1; ir < end_r; ++ir) {
          run_one_run(ir, s, n, fail);
          if (!e.err_.empty()) return;
        }
        cur_if_cond_tile = saved_cond;
        cur_if_slot = saved_slot;
        cur_if_want_true = saved_want;
        b().br(after_arm, {});
        b().set_block(after_arm);
        r = end_r;
        continue;
      }
      if (R.last == R.first + 1 && p.code[R.first].k == K::IfEnd) continue;
      if (!use_guards || R.guards == 0) {
        run_one_run(r, s, n, fail);
        if (!e.err_.empty()) return;
        for (size_t k = R.first; k < R.last; ++k) {
          const Instr& I = p.code[k];
          if (R.fused && !I.flag && !I.law &&
              (I.k == K::Extract || I.k == K::AccIndex)) {
            const int32_t idx_t = I.k == K::Extract ? I.a : I.b;
            const int64_t blen = e.L(ValueId{I.v});
            if (blen > 0) record_idx_proven(validated_idx_limit, idx_t, blen);
          }
          if (I.y >= 0) validated_idx_limit.erase(I.y);
          if (I.da >= 0 && I.da != p.sink) validated_idx_limit.erase(I.da);
          if (I.db >= 0 && I.db != p.sink) validated_idx_limit.erase(I.db);
          if (I.dc >= 0 && I.dc != p.sink) validated_idx_limit.erase(I.dc);
        }
        continue;
      }
      // Lazily evaluate any unknown guards in R.guards & guards_ok_.
      uint32_t seen_groups = 0;
      for (uint32_t ask = (uint32_t)R.guards; ask; ask &= ask - 1) {
        const uint32_t gi = (uint32_t)__builtin_ctz(ask);
        if (gi >= p.guards.size()) continue;
        const blk::Prog::Guard& G = p.guards[gi];
        if (seen_groups & G.same) continue;
        seen_groups |= G.same;
        const Value unk =
            b().band(b().band(e.ci32((int32_t)R.guards), guards_ok_),
                     b().bxor(known, e.ci32(-1)));
        const Value need = b().cmp(
            Cond::Ne, b().band(unk, e.ci32((int32_t)G.same)), e.ci32(0));
        const mj::Block do_chk = e.block(),
                        after_chk = e.block({Type::I32, Type::I32});
        b().br_cond(need, do_chk, {}, after_chk, {known, holds});
        b().set_block(do_chk);
        const Value st = eval_guard_cond(G.cond, n);
        const Value nknown = b().bor(known, e.ci32((int32_t)G.same));
        const Value h_true = b().band(guards_ok_, e.ci32((int32_t)G.same_true));
        const Value h_false =
            b().band(guards_ok_, e.ci32((int32_t)(G.same & ~G.same_true)));
        const Value add_h = b().select(
            b().cmp(Cond::Eq, st, e.ci32(2)), h_true,
            b().select(b().cmp(Cond::Eq, st, e.ci32(1)), h_false, e.ci32(0)));
        b().br(after_chk, {nknown, b().bor(holds, add_h)});
        b().set_block(after_chk);
        known = b().param(after_chk, 0);
        holds = b().param(after_chk, 1);
      }
      const Value skip = b().cmp(
          Cond::Ne, b().band(holds, e.ci32((int32_t)R.guards)), e.ci32(0));
      const mj::Block skip_b = e.block(), run_b = e.block(), cont_b = e.block();
      b().br_cond(skip, skip_b, {}, run_b, {});
      b().set_block(skip_b);
      fill_skipped_shadows(R.first, R.last, holds, n);
      b().br(cont_b, {});
      b().set_block(run_b);
      run_one_run(r, s, n, fail);
      if (!e.err_.empty()) return;
      b().br(cont_b, {});
      b().set_block(cont_b);
    }
  }
  void bcast_tile(int32_t t, double x, Value n) {
    const Value xv = vsplat(x);
    for_lanes(n, W, [&](Value i) { lane_st(xv, t, i); });
  }
};

bool Emitter::lower_block_for(OpId oi, const Op& op, int depth) {
  const CachedBlockPlan& cp =
      find_or_plan_block_loop(m_, fn_, oi, op, block_plans_);
  if (!cp.eligible || !cp.prog.ok) return false;
  if (op.n_out != 0 || m_.region(op.region_id(0)).args.size() != 1)
    return false;
  BlockGen g(*this, op, oi, depth, cp);
  return g.emit();
}

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_CPPJIT_FRONTEND
