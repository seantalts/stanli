// The interpreter's compiled block programs (blk::Prog), the plan cache
// around them and the scalar rules of the block engine's commit, shared by
// the interpreter (stanlir_interp.cpp) and the C++ JIT (jit_lower.cpp) so
// that both run one program with one set of rules. Internal to the runtime.
#ifndef STANLI_STANLIR_BLOCK_PROG_HPP
#define STANLI_STANLIR_BLOCK_PROG_HPP

#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_block_plan.hpp>

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace stanli {
namespace ir {

// A compensated addition of a kCompensated op (Knuth's two-sum): c gets the
// rounded sum and e the exact rounding error, which a loop's fold adds to c
// after its last trip. A sum that is no longer finite keeps e as it is, so
// that the fold gives what a plain sum gives (an infinite c stays infinite
// instead of picking up the NaN of inf - inf). Always inlined: GCC left
// it out of line in the C++ JIT's copy of vm_adj_fma_fold, one call per
// element, which made that loop 50% slower than the interpreter's copy.
[[gnu::always_inline]] inline void fold_add(double& c, double x, double& e) {
  const double s = c + x;
  if (std::isfinite(s)) {
    double err = two_sum_error(c, x, s);
    if (!std::isfinite(err)) {
      err = 2.0 * two_sum_error(0.5 * c, 0.5 * x, 0.5 * s);
    }
    e += err;
  }
  c = s;
}

// Canonical 64-lane 4xF64X2 plain fadd tree reduction, matching
// `chunk_reduce_64_plain_src` / `combine_plain_4x2` in
// rust/stanli_jit/src/lower/block_simd.rs bit-for-bit.
inline double chunk_reduce_64_plain(const double* buf) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  double s[8] = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
  for (int k = 0; k < 64; k += 8) {
    for (int j = 0; j < 8; ++j) s[j] += buf[k + j];
  }
  const double s02 = s[0] + s[2];
  const double s13 = s[1] + s[3];
  const double s46 = s[4] + s[6];
  const double s57 = s[5] + s[7];
  const double sl0 = s02 + s46;
  const double sl1 = s13 + s57;
  return sl0 + sl1;
}

inline bool try_combine_chunk_comp(double dst, double dst_comp, double cs,
                                   double& out_dst, double& out_comp) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double ns = dst + cs;
  const double ne = dst_comp + two_sum_error(dst, cs, ns);
  if (!std::isfinite(ns) || !std::isfinite(ne)) return false;
  out_dst = ns;
  out_comp = ne;
  return true;
}

inline bool try_combine_chunk_plain(double dst, double cs, double& out_dst) {
#if defined(__clang__)
#pragma clang fp reassociate(off) contract(off)
#endif
  const double ns = dst + cs;
  if (!std::isfinite(ns)) return false;
  out_dst = ns;
  return true;
}

inline bool index_in_bounds(double raw, int64_t size) {
  if (!(raw >= -9.0e15 && raw <= 9.0e15) || raw != std::trunc(raw))
    return false;
  const int64_t i = (int64_t)raw;
  return i >= 0 && i < size;
}

// ---- Compiled block programs ----------------------------------------------
//
// The interpreter runs an eligible kForBlock body over 64-lane tiles. A body
// is compiled once (compile_block_prog) into BlockInstr records whose operands
// are tile numbers, so the per-block loop does no lookups: loop-invariant
// operands, constants and unary ops of invariants are splatted into their
// tiles once per loop, and each op runs one of the lane loops below, which
// apply the scalar functions of stanlir_semantics.hpp with the op's switch
// outside the loop. A full 64-lane block may call a BLOCK_* callout, as
// Cranelift and the WASM emitter do; a partial block (the tail, or a loop
// too short for a block) uses only the scalar functions and commits each lane
// in order, so it gives the bits of the scalar loop.
namespace blk {

constexpr int64_t kTile = kBlockLanes;

using UnaryLoop = void (*)(const double* __restrict, double* __restrict,
                           int64_t, uint32_t);
using BinaryLoop = void (*)(const double* __restrict, const double* __restrict,
                            double* __restrict, int64_t);
using UnaryPbLoop = void (*)(const double*, const double*, const double*,
                             double*, int64_t, uint32_t);
using BinaryPbLoop = void (*)(const double*, const double*, const double*,
                              const double*, double*, double*, int64_t,
                              uint8_t);
enum class K : uint8_t {
  Unary,
  Binary,
  Fma,
  Cmp,
  Select,
  Copy,
  Bool,
  CastI32,
  Extract,
  CheckIndex,
  Reject,
  AdjZero,
  AccAdd,           // dst += a (Whole on a local cell)
  AccLp,            // dst += lp_adj
  AccSelect,        // dst += a where (c != 0) == flag
  AccIndex,         // deferred scatter of a into the outer array at index b
  AccUnary,         // unary pullback
  AccBinary,        // binary pullback
  AccTernary,       // fma pullback
  BinVS,            // a (op) scalar b: Add, Sub, Mul, Div
  BinSV,            // scalar a (op) b
  RejectNonFinite,  // fail when a lane of a is NaN, or (flag) infinite
};

// Tile numbers are offsets into one bank in units of kTile doubles.
struct Instr {
  K k;
  uint8_t flag = 0;  // Cmp op / Reject on true / AccSelect want / FMA negs
  uint16_t sub = 0;  // Unary, Binary, AccUnary, AccBinary: the op
  uint32_t aux = 0;
  int32_t y = -1, a = -1, b = -1, c = -1, d = -1;
  int32_t da = -1, db = -1, dc = -1;  // destination tiles (sink if inactive)
  uint8_t law = 0;
  uint8_t asg = 0;      // destinations (1 da, 2 db, 4 dc) that a shadow assigns
  uint16_t guards = 0;  // skipped while any of these Prog::guards holds
  uint32_t v = 0;       // Extract: the base value; AccIndex: the destination
  void (*lane)() = nullptr;       // scalar-semantics lane loop
  const void* callout = nullptr;  // BLOCK_* callout, full blocks only
};
static_assert(sizeof(Instr) <= 64, "one Instr per cache line");

struct Prog {
  std::vector<Instr> code;
  int32_t ntiles = 0;
  int32_t sink = -1, scratch = -1;
  int32_t iv = -1;
  struct Splat {
    uint32_t v;
    int32_t tile;
  };
  std::vector<Splat> splats;  // tile = V(v)[0]
  struct ConstTile {
    int32_t tile;
    double c;
  };
  std::vector<ConstTile> consts;
  struct InvUnary {
    int32_t x, tile;
    UnaryOp u;
    uint32_t aux;
  };
  std::vector<InvUnary> inv_unary;  // tile = unary(x[0]), after splats
  int32_t shadow0 = -1;             // first of n_sh shadow tiles
  std::vector<uint8_t> shadow_partial;
  std::vector<uint8_t> shadow_fill;   // the slot accumulates onto -0.0
  std::vector<int32_t> lp_tiles;      // tile = 0.0 + lp_adj
  std::vector<Instr> hoisted;         // run once per loop, after the above
  std::vector<int32_t> target_tiles;  // parallel to plan.target_adds
  // BlockLoopPlan::arm_guards, by tile.
  struct Guard {
    int32_t cond;
    uint32_t same = 0;       // the guards on this condition, this one too
    uint32_t same_true = 0;  // those of them that want it true
  };
  std::vector<Guard> guards;
  // What a skipped write leaves in a shadow tile, by guard.
  struct Fill {
    int32_t tile;
    uint32_t guard;
    double v;
  };
  std::vector<Fill> fills;
  bool has_index = false;
  bool ok = false;
};

}  // namespace blk

struct CachedBlockPlan {
  bool checked = false;
  bool const_bounds = false;
  bool eligible = false;
  BlockLoopPlan plan;
  blk::Prog prog;
};
void compile_block_prog(const Module& m, const Function& fn, const Op& loop,
                        const BlockLoopPlan& plan, blk::Prog& p);

// The plans of one function's block loops, by For op, and the function's
// constants, which every plan reads. A plan is allocated only for a For op
// that runs, so the index costs one pointer per op of the module, not one
// plan per op.
struct BlockPlanCache {
  std::vector<std::unique_ptr<CachedBlockPlan>> plans;
  const Function* consts_fn = nullptr;
  FnConsts consts;
};

// The plan of block loop `oi` from `cache`, planned and compiled the first
// time. Reads only the module.
const CachedBlockPlan& find_or_plan_block_loop(const Module& m,
                                               const Function& fn, OpId oi,
                                               const Op& op,
                                               BlockPlanCache& cache);

// Minimum trip count for SIMD block execution with constant bounds (matches
// Cranelift's `static_trip > UNROLL_TRIPS` = 8 in block_simd.rs).
constexpr int64_t kMinBlockTrips = 9;

// Minimum trip count for running a loop as tiles at all (a partial block
// has the scalar loop's semantics, so this is only a cost threshold).
constexpr int64_t kMinTileTrips = 4;

// The Const and Arg ops whose outputs a runner may fill once (see
// InterpRunner::Prefill in stanlir_interp.cpp): 1 for a Const and 2 for an
// Arg, per op; empty when there is none.
std::vector<uint8_t> fill_once_ops(const Module& m);

}  // namespace ir
}  // namespace stanli

#endif
