// The C++ JIT's emitter (see jit_veclift.hpp): it walks one StanLIR
// function and builds veclift IR for it. Its member functions are split
// over jit_veclift.cpp (walker, environment, scalar ops, control flow,
// adjoints, tape, kernels), jit_veclift_vec.cpp (ops on vectors of any
// length) and jit_veclift_block.cpp (FOR_BLOCK loops).
//
// Values live in IrFrame::vals at their val_offset, as in the interpreter.
// The emitter keeps an environment that maps a vals slot (or a frame field
// such as lp) to the veclift SSA value that it holds now, with a flag for
// a value that memory does not hold yet. Scalars therefore stay in
// registers between ops and through loops (as block parameters), and are
// stored only where a helper, a fallback op or the caller reads memory. A
// value whose readers have all been emitted, and that only its own
// region's ops read, is never stored. Nothing here depends on the target's
// instruction set: vector code takes its width from Target::f64_lanes().
// Internal to the C++ JIT.
#ifndef STANLI_JIT_VECLIFT_EMIT_HPP
#define STANLI_JIT_VECLIFT_EMIT_HPP

#include "jit_veclift.hpp"

#include "stanlir_block_prog.hpp"

#include <stanli/debug_switch.hpp>
#include <stanli/function_ref.hpp>
#include <stanli/stanlir_block_plan.hpp>

#include <veclift/ir.hpp>
#include <veclift/target.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace stanli {
namespace ir {
namespace cppjit {

namespace mj = ::veclift;

const char* kind_name(OpKind k);

// Byte offsets of the IrFrame fields that generated code reads or writes.
namespace fo {
constexpr int32_t tape(size_t field) {
  return (int32_t)(offsetof(IrFrame, tape) + field);
}
constexpr int32_t vals = (int32_t)offsetof(IrFrame, vals);
constexpr int32_t adj = (int32_t)offsetof(IrFrame, adj);
constexpr int32_t data = (int32_t)offsetof(IrFrame, data);
constexpr int32_t ctxs = (int32_t)offsetof(IrFrame, ctxs);
constexpr int32_t lp = (int32_t)offsetof(IrFrame, lp);
constexpr int32_t lp_prefix = (int32_t)offsetof(IrFrame, lp_prefix);
constexpr int32_t lp_adj = (int32_t)offsetof(IrFrame, lp_adj);
constexpr int32_t lp_comp = (int32_t)offsetof(IrFrame, lp_comp);
constexpr int32_t mode = (int32_t)offsetof(IrFrame, mode);
constexpr int32_t skip_adj_zero_prefix =
    (int32_t)offsetof(IrFrame, skip_adj_zero_prefix);
constexpr int32_t ctx_bound = (int32_t)offsetof(IrFrame, ctx_bound);
constexpr int32_t tape_f64 = tape(offsetof(TapeArena, f64));
constexpr int32_t tape_f64_top = tape(offsetof(TapeArena, f64_top));
constexpr int32_t tape_f64_cap = tape(offsetof(TapeArena, f64_cap));
constexpr int32_t tape_f64_cursor = tape(offsetof(TapeArena, f64_cursor));
constexpr int32_t tape_bits = tape(offsetof(TapeArena, bits));
constexpr int32_t tape_bit_top = tape(offsetof(TapeArena, bit_top));
constexpr int32_t tape_bit_cap = tape(offsetof(TapeArena, bit_cap));
constexpr int32_t tape_bit_cursor = tape(offsetof(TapeArena, bit_cursor));
constexpr int32_t tape_trips = tape(offsetof(TapeArena, trips));
constexpr int32_t tape_trip_top = tape(offsetof(TapeArena, trip_top));
constexpr int32_t tape_trip_cap = tape(offsetof(TapeArena, trip_cap));
constexpr int32_t tape_trip_cursor = tape(offsetof(TapeArena, trip_cursor));
}  // namespace fo

// Environment keys below zero name frame fields instead of vals slots.
constexpr int64_t kKeyLp = -1;        // IrFrame::lp (f64)
constexpr int64_t kKeyLpComp = -2;    // IrFrame::lp_comp (f64)
constexpr int64_t kKeyTapeTop = -3;   // TapeArena f64 top (i64)
constexpr int64_t kKeyTapeCur = -4;   // TapeArena f64 cursor (i64)
constexpr int64_t kKeyTapeBase = -5;  // TapeArena f64 data (i64, read only)
constexpr int64_t kKeyMin = -5;

// Memory tags (veclift::MemTag) of what generated code reads and writes.
// veclift may assume that accesses with different nonzero alias classes
// never touch a common byte while one entry runs, that readonly words do
// not change while it runs, and that movable addresses are valid anywhere
// in it (ir.hpp). Why each promise holds:
//
// Allocations. The IrFrame struct (kAliasFrame: lp, lp_comp, lp_adj,
// mode, ctx_bound, the TapeArena fields and the pointer fields), the vals
// array (InterpRunner::vals_), the adj array (InterpRunner::adj_), the f64
// tape's data (TapeArena::f64, its own allocation, which h_tape_grow may
// move) and the KernelCtx array (frame.ctxs, InterpRunner::ctxs_) are
// separate allocations: no address lies in two of them.
//
// vals and adj, split in two. A vals slot is in kAliasValsArray when some
// value of the module with two or more elements covers it (val_offset,
// size; all functions share vals), else in kAliasValsScalar. An adj
// element is in kAliasAdjArray when some adjoint cell of this function
// with two or more elements covers it (adj_cell_offset and
// compute_adj_cell_lengths, compensation cells included), else in
// kAliasAdjScalar. An access gets the class of the range that it can
// touch: one element for a constant offset; the whole value or cell for an
// index, which index_of / iv_in_range keep inside it (a value's elements
// lie in its cell: the cell's length is the largest of its values'). A
// range with elements of both kinds gets class 0. So each class is a fixed
// set of bytes for the whole entry (a separate allocation, or a fixed set
// of slots or elements in one), whichever path runs: veclift's contract
// holds on paths that a call does not take too.
//
// Readonly. frame.vals, frame.adj and frame.ctxs are set when a runner
// binds the frame and frame.lp_adj before it calls an entry (the Jacobian
// entry sets it between its calls of the forward and the backward); no
// generated code and no helper writes them while an entry runs. The tape
// pointers and the frame's scalars change (h_tape_grow, helpers that
// update lp), so they are not readonly.
//
// Movable. Every IrFrame field; vals slots below m.n_vals; adj elements
// below fn.n_adj (the runner sizes adj by the AD function's n_adj). Tape
// data and kernel contexts are reached through pointers that a grow can
// move or that are bound per frame, so their accesses are not movable.
//
// Vector and block code (jit_veclift_vec.cpp, jit_veclift_block.cpp).
// These loops reach vals and adj through pointers that they compute
// (V_ or A_ plus an offset, plus a loop counter or a checked index). Each
// access gets the class of the whole static range that it can touch, as
// vrun / arun give it: the slots or elements that the loop covers, or the
// value or cell that a checked index or run start stays inside (index_of,
// checked, run_start, the block loop's contig checks and lane_index). The
// class comes from the bytes of that range, not from the op that names
// it, so an op that reads or writes past its value's own length (when
// its operands' lengths differ) still gets the class of what it touches.
// A range that leaves vals (m.n_vals) or adj (fn.n_adj) gets class 0.
// None of these accesses is movable: the counter or index is defined
// before the loop test or the bounds check that keeps it in range. The
// words at a constant offset from V_, A_ or the frame (a block loop's
// invariant scalars, the lp and shadow cells that its commit carries,
// the tape cursors) take the same tags as the scalar code's (vtag, atag,
// kFrameTag). Left at class 0: the pool constants (ConstV), the
// adjoint-of-dot runs (adj_dot: its run starts are not checked there),
// the tape's bit and trip arrays, and the STANLI_CPP_JIT_COUNT counters.
// Every helper, bulk move, lane loop and BLOCK_* callout stays a call
// that may read and write any memory.
//
// The tile bank. A block loop's bank of 64-lane tiles is an Alloca when it
// fits kStackBankBytes, else the per-frame heap buffer of h_block_bank. A
// stack bank's accesses are kAliasBlockBank: an Alloca is a stack slot of
// this call, valid until it returns (ir.hpp), so its bytes are in no heap
// allocation (vals, adj, the tape, the contexts) and not in the frame (the
// runner's own object), and they stay the bank's for the whole call. Only
// the bank code touches them (tile_addr and lane_ptr, at a tile below
// ntiles + n_sh and a lane below the block's 64), besides the callouts
// that it passes tile pointers to. veclift does not see the bank as
// private, because those pointers escape. A heap bank is left at class 0:
// a later loop of the same call that needs a larger bank frees the
// buffer, and the allocator may hand those bytes to the tape.
constexpr uint8_t kAliasFrame = 1;
constexpr uint8_t kAliasValsScalar = 2;
constexpr uint8_t kAliasValsArray = 3;
constexpr uint8_t kAliasAdjScalar = 4;
constexpr uint8_t kAliasAdjArray = 5;
constexpr uint8_t kAliasTape = 6;
constexpr uint8_t kAliasCtx = 7;
constexpr uint8_t kAliasConst = 8;  // static constants (readonly)
constexpr uint8_t kAliasBlockBank = 9;

// What the environment knows about one key.
struct Ent {
  mj::Value v;           // the value (f64 for slots, lp; i64 for the tape)
  mj::Value i;           // slots: the i32 that to_int gives for it, if known
  bool iexact = false;   // ... and the double is exactly that int
  bool dirty = false;    // memory does not hold v yet
  uint32_t val = kNone;  // the StanLIR value that put it (dead stores)
};
// Key -> Ent, sorted by key: a flat vector rather than a std::map, because
// every branch copies the environment (hundreds of entries in big models)
// and a copy is then one allocation. New keys come mostly in ascending
// order, so most inserts append.
class Env {
 public:
  using value_type = std::pair<int64_t, Ent>;
  using iterator = std::vector<value_type>::iterator;
  using const_iterator = std::vector<value_type>::const_iterator;
  iterator begin() { return v_.begin(); }
  iterator end() { return v_.end(); }
  const_iterator begin() const { return v_.begin(); }
  const_iterator end() const { return v_.end(); }
  size_t size() const { return v_.size(); }
  bool empty() const { return v_.empty(); }
  void clear() { v_.clear(); }
  iterator lower_bound(int64_t k) {
    return std::lower_bound(
        v_.begin(), v_.end(), k,
        [](const value_type& e, int64_t key) { return e.first < key; });
  }
  iterator find(int64_t k) {
    const iterator it = lower_bound(k);
    return it != v_.end() && it->first == k ? it : v_.end();
  }
  const_iterator lower_bound(int64_t k) const {
    return std::lower_bound(
        v_.begin(), v_.end(), k,
        [](const value_type& e, int64_t key) { return e.first < key; });
  }
  const_iterator find(int64_t k) const {
    const const_iterator it = lower_bound(k);
    return it != v_.end() && it->first == k ? it : v_.end();
  }
  size_t count(int64_t k) const { return find(k) != v_.end() ? 1 : 0; }
  Ent& operator[](int64_t k) {
    if (v_.empty() || v_.back().first < k) {
      v_.emplace_back(k, Ent{});
      return v_.back().second;
    }
    const iterator it = lower_bound(k);
    if (it->first == k) return it->second;
    return v_.insert(it, value_type(k, Ent{}))->second;
  }
  // Appends (k, e); k is above every key present.
  void append(int64_t k, const Ent& e) { v_.emplace_back(k, e); }
  iterator erase(iterator it) { return v_.erase(it); }
  iterator erase(iterator a, iterator b) { return v_.erase(a, b); }

 private:
  std::vector<value_type> v_;
};
// The most keys the environment holds between ops (see emit_region).
constexpr size_t kEnvCap = 4096;
// A For loop with constant bounds and fewer than kMinBlockTrips trips
// (which every engine runs as the plain loop) becomes straight-line
// copies of its body when the copies hold fewer than this many ops.
// The trips after a block loop's last block follow the same rule. A
// budget of 256 ran a few small models 3-5% faster on x86-64 and others
// 2-3% slower, and it made the code 8.5% larger (geomean over the
// corpus) against 3.4% for 64.
constexpr int64_t kUnrollOps = 64;

class Emitter {
  friend struct BlockGen;
  friend struct VecGen;

 public:
  Emitter(const Module& m, uint32_t fn_idx, Code& code, Stats& st,
          const std::vector<uint8_t>& skip, const mj::Target& target,
          bool udf_budget = false);

  // Builds the function into `out`; false with err_ set when the module
  // has something that the emitter cannot express (the caller then keeps
  // the interpreter for the whole module).
  bool build(mj::Function& out);
  const std::string& error() const { return err_; }

 private:
  // --- the module -----------------------------------------------------------
  const Module& m_;
  const Function& fn_;
  uint32_t fn_idx_;
  Code& code_;
  Stats& st_;
  const std::vector<uint8_t>& skip_;
  mj::Target target_;
  int W_;  // f64 lanes per vector
  FnConsts fn_consts_;
  // Scalars that only Extracts from fill-once Consts of integers write:
  // value -> the least and greatest element of those tables. Wherever such
  // a value is read, it is an exact int in that range, so an index check
  // that the whole range passes can go. Preparation stores a data index
  // (y[i], g[i]) this way.
  std::vector<std::pair<int64_t, int64_t>> table_reads_;
  std::vector<uint8_t> has_table_read_;
  void collect_table_reads();
  // The range of scalar v from table_reads_, if v is there.
  const std::pair<int64_t, int64_t>* table_range(ValueId v) const {
    return v.v < has_table_read_.size() && has_table_read_[v.v]
               ? &table_reads_[v.v]
               : nullptr;
  }
  BlockPlanCache block_plans_;
  // Cumulative stack bytes reserved by this function's block-loop tile banks.
  int64_t stack_bank_used_ = 0;
  // AdjRead(v) -> y elided when every use of y in fn_ is a contiguous run of
  // non-overlapping AdjAccum::{Slice,Whole,Assign} ops reading y directly
  // after the AdjRead, before any write to v's cell.
  std::vector<ValueId> adj_read_src_;
  std::vector<uint8_t> skip_adj_read_;
  ValueId adj_read_alias(ValueId v) const {
    return v.v < adj_read_src_.size() ? adj_read_src_[v.v] : ValueId{};
  }
  void plan_adj_read_aliases();
  std::string err_;

  // --- memory tags (see kAliasFrame) ---------------------------------------
  // Sorted, disjoint [begin, end) runs of the vals slots that values of
  // two or more elements cover, and of the adj elements that this
  // function's cells of two or more elements cover.
  std::vector<std::pair<int64_t, int64_t>> vals_multi_, adj_multi_;
  void build_alias_ranges();
  mj::MemTag vtag(int64_t lo, int64_t hi) const;  // vals slots [lo, hi)
  mj::MemTag atag(int64_t lo, int64_t hi) const;  // adj elements [lo, hi)
  // An access at a run-time index into v's slots or cell: never movable,
  // since the index is checked after it is defined.
  mj::MemTag vtag_idx(ValueId v) const {
    mj::MemTag t = vtag(voff(v), voff(v) + L(v));
    t.movable = false;
    return t;
  }
  mj::MemTag atag_idx(ValueId v) const {
    mj::MemTag t = atag(coff(v), coff(v) + L(v));
    t.movable = false;
    return t;
  }
  // An access, at a position that the code computes, that may touch any of
  // vals slots [lo, lo + n) (vrun) or adj elements [lo, lo + n) (arun):
  // never movable, and class 0 when the range leaves the array.
  mj::MemTag vrun(int64_t lo, int64_t n) const {
    mj::MemTag t;
    if (lo >= 0 && n > 0 && lo + n <= m_.n_vals) t = vtag(lo, lo + n);
    t.movable = false;
    return t;
  }
  mj::MemTag arun(int64_t lo, int64_t n) const {
    mj::MemTag t;
    if (lo >= 0 && n > 0 && lo + n <= fn_.n_adj) t = atag(lo, lo + n);
    t.movable = false;
    return t;
  }
  static constexpr mj::MemTag kFrameTag{kAliasFrame, false, true};
  static constexpr mj::MemTag kFramePtrTag{kAliasFrame, true, true};
  static constexpr mj::MemTag kTapeTag{kAliasTape, false, false};
  static constexpr mj::MemTag kCtxTag{kAliasCtx, false, false};
  static constexpr mj::MemTag kConstTag{kAliasConst, true, false};

  int64_t voff(ValueId v) const { return m_.val_offset[v.v]; }
  bool is_dyn(ValueId v) const { return m_.types[v.v].is_dyn(); }
  int64_t slot_len(ValueId v) const { return m_.types[v.v].storage_doubles(); }
  int64_t L(ValueId v) const { return m_.types[v.v].size(); }
  bool op_has_dyn(const Op& op) const {
    for (int k = 0; k < op.n_in; ++k)
      if (is_dyn(in(op, k))) return true;
    for (int k = 0; k < op.n_out; ++k)
      if (is_dyn(out(op, k))) return true;
    return false;
  }
  ValueId in(const Op& op, int k) const { return m_.in(op, k); }
  ValueId out(const Op& op, int k = 0) const { return m_.out(op, k); }
  bool has_cell(ValueId v) const {
    return v.v < fn_.val_to_adj_cell.size() &&
           fn_.val_to_adj_cell[v.v] != kNone;
  }
  int64_t coff(ValueId v) const {
    return fn_.adj_cell_offset[fn_.val_to_adj_cell[v.v]];
  }
  // Byte offset of the compensation cell of v's cell, or -1.
  int64_t comp_off(ValueId v) const {
    if (fn_.comp_cell.empty() || !has_cell(v)) return -1;
    const uint32_t cell = fn_.val_to_adj_cell[v.v];
    if (cell >= fn_.comp_cell.size() || fn_.comp_cell[cell] == kNone) return -1;
    return fn_.adj_cell_offset[fn_.comp_cell[cell]] * 8;
  }
  bool fail(const std::string& why) {
    if (err_.empty()) err_ = why;
    return false;
  }

  // --- the builder ----------------------------------------------------------
  mj::Builder* b_ = nullptr;
  mj::Value F_, V_, A_;   // IrFrame*, vals, adj
  mj::Value outer_comp_;  // the caller's lp_comp
  bool open_ = true;      // the current block has no terminator yet
  mj::Builder& b() { return *b_; }
  mj::Value cf(double x) { return b().cf64(x); }
  mj::Value ci(int64_t x) { return b().ci64(x); }
  mj::Value ci32(int32_t x) { return b().ci32(x); }
  mj::Value ptr(const void* p) { return b().ci64((int64_t)(uintptr_t)p); }
  // A pointer field in memory. Addresses are I64 values in the IR, but a
  // pointer takes 4 bytes on wasm32 (Target::ptr_bytes), where the field
  // is loaded as an I32 and zero-extended, and stored narrowed.
  mj::Value load_ptr(mj::Value base, int32_t disp, mj::MemTag tag = {}) {
    if (target_.ptr_bytes() == 4)
      return b().zext(b().load(mj::Type::I32, base, disp, tag));
    return b().load(mj::Type::I64, base, disp, tag);
  }
  void store_ptr(mj::Value p, mj::Value base, int32_t disp,
                 mj::MemTag tag = {}) {
    if (target_.ptr_bytes() == 4)
      b().store(b().narrow(p), base, disp, tag);
    else
      b().store(p, base, disp, tag);
  }
  // A fresh block, cold when it is a slow path (laid out after the hot code).
  mj::Block block(const std::vector<mj::Type>& params = {}, bool cold = false);

  // --- the environment ------------------------------------------------------
  Env env_;
  DeferInfo defer_;
  std::vector<uint32_t> remaining_;  // per value: readers not yet emitted
  bool deferrable(uint32_t v) const {
    return v < defer_.ok.size() && defer_.ok[v];
  }
  bool needed(const Ent& e) const {
    return !(e.val != kNone && deferrable(e.val) && remaining_[e.val] == 0);
  }
  void build_defer();
  void walk_regions(const Function& f, std::vector<uint32_t>& order,
                    std::vector<int64_t>& parent) const;
  void defs_and_reads(const Function& f, const std::vector<uint32_t>& order,
                      std::vector<int64_t>& def,
                      std::vector<std::pair<uint32_t, uint32_t>>& reads) const;
  bool within(const std::vector<int64_t>& parent, int64_t r,
              int64_t outer) const;
  void read_by(const Op& op);

  mj::Type key_type(int64_t key) const {
    return key == kKeyTapeTop || key == kKeyTapeCur || key == kKeyTapeBase
               ? mj::Type::I64
               : mj::Type::F64;
  }
  // The address and displacement of a key in memory.
  mj::Value key_base(int64_t key) { return key >= 0 ? V_ : F_; }
  int32_t key_disp(int64_t key) const;
  mj::MemTag key_tag(int64_t key) const;
  mj::Value load_key(int64_t key);
  void store_key(int64_t key, mj::Value v);

  // Element k of v, from the environment or memory (a constant when v is
  // a function constant).
  mj::Value get(ValueId v, int64_t k = 0);
  // The i32 that the interpreter's to_int gives for element k of v.
  mj::Value geti(ValueId v, int64_t k = 0);
  // Whether element k of v is known to be exactly an int (and which).
  bool get_exact_int(ValueId v, int64_t k, mj::Value* i);
  void put(ValueId v, int64_t k, mj::Value x, mj::Value iv = mj::Value{},
           bool exact = false);
  mj::Value getk(int64_t key);  // a frame field
  void putk(int64_t key, mj::Value x);
  // Stores what memory must hold before code that reads vals or the frame.
  void flush();
  void flush_range(int64_t lo, int64_t hi);
  // Forgets keys whose memory code outside the environment changed.
  void forget_range(int64_t lo, int64_t hi);
  void forget_frame();  // lp, lp_comp and the tape fields
  void forget_value(ValueId v) { forget_range(voff(v), voff(v) + slot_len(v)); }
  // Flushes and forgets everything (before code that may change any of it).
  void spill_all();

  // --- calls ----------------------------------------------------------------
  // A helper that may read vals and the frame and write the frame: flushes
  // first and forgets the frame fields after.
  mj::Value call_helper(const void* fn, const mj::Sig& sig,
                        const std::vector<mj::Value>& args);
  // A function of doubles that never sees the frame.
  mj::Value call_pure(const void* fn, const mj::Sig& sig,
                      const std::vector<mj::Value>& args);
  // A pure math function that reads and writes no memory visible to the JIT
  // (sets veclift's kCallNoMem so LICM/GVN/DSE stay live across the call).
  mj::Value call_nomem(const void* fn, const mj::Sig& sig,
                       const std::vector<mj::Value>& args);
  // Branches to the failure exit when rc is nonzero.
  void check_rc(mj::Value rc);
  // Fails (status 1) when the i32 cond is nonzero; fail_now() always does
  // and ends the block.
  void fail_if(mj::Value cond);
  void fail_now();
  // Unconditional cold error helpers (store exception and trap with status 1).
  void store_cold_lp();
  void emit_throw_logic(const char* msg);
  void emit_throw_invalid_arg(const char* msg);
  void emit_throw_tape_underflow(int32_t which);

  // --- control flow ---------------------------------------------------------
  // Ends the current block with a branch to a new block that takes the
  // environment's merge with `others` (each a block left open with its
  // environment); the new block becomes current.
  struct Arm {
    mj::Block blk;
    Env env;
  };
  void join(std::vector<Arm> arms);
  // Slots and frame keys that a region writes (recursively), and the slots
  // that it reads of values defined outside it.
  struct RegionInfo {
    std::vector<int64_t> writes;
    std::vector<int64_t> reads_outside;
    bool helper = false;  // it has ops that may call a helper
  };
  const RegionInfo& region_info(RegionId r);
  std::vector<RegionInfo> rinfo_;
  std::vector<uint8_t> has_rinfo_;
  std::vector<uint8_t> defined_buf_;
  std::vector<uint32_t> defined_touched_;
  std::vector<uint8_t> wrote_buf_;
  std::vector<uint32_t> wrote_touched_;
  std::vector<uint8_t> read_buf_;
  std::vector<uint32_t> read_touched_;
  void scan_region(RegionId r, RegionInfo& ri, std::vector<uint8_t>& defined,
                   std::vector<uint32_t>& touched);
  // A loop: the keys that become header parameters.
  std::vector<int64_t> loop_keys(const std::vector<RegionId>& body,
                                 const std::vector<int64_t>& must);
  // The keys of the scalar Stan ints among loop-carried values `vs`, which
  // the header carries as i32 as well (see loop_head).
  std::vector<int64_t> int_keys(const ValueId* vs, size_t n) const;
  // Opens the header with params (extra first, then one per key, taking
  // their entry values, then one i32 per key of `ints`); the environment
  // then maps keys to the params, and each key of `ints` to its exact int.
  mj::Block loop_head(const std::vector<int64_t>& keys,
                      const std::vector<mj::Type>& extra_t,
                      const std::vector<mj::Value>& extra_v,
                      const std::vector<int64_t>& ints = {});
  // The back edge's arguments for `keys` (dirty values from the
  // environment; the rest from memory), then the ints of `ints`.
  std::vector<mj::Value> back_args(const std::vector<int64_t>& keys,
                                   const std::vector<int64_t>& ints = {});
  // The int of the scalar Stan int in `key`: its exact shadow, or else the
  // conversion of its double, which holds an int.
  mj::Value key_int(int64_t key);

  // Each enclosing plain For loop variable: its value, its counter (i64)
  // and, with constant bounds, the range [lo, hi] that the counter takes.
  struct LoopIv {
    uint32_t v;
    mj::Value ctr;
    bool known;
    int64_t lo, hi;
  };
  std::vector<LoopIv> loop_ivs_;
  int depth_ = 0;

  // --- the walker -----------------------------------------------------------
  void emit_region(RegionId r, OpId* yield, int depth);
  struct TapeNeed {
    int64_t f64 = 0, bit = 0, trip = 0;
    int n_f64 = 0, n_bit = 0, n_trip = 0;
    bool complete = true;
  };
  void scan_tape_need(RegionId r, TapeNeed& out) const;
  void reserve_tape(int32_t which, int64_t total);
  void reserve_region_tape(RegionId r, int64_t mult = 1);
  TapeNeed tape_credit_;
  void emit_op(OpId oi, const Op& op, int depth);
  bool lower(OpId oi, const Op& op, int depth);
  bool lower_vec(OpId oi, const Op& op, int depth);        // _vec.cpp
  bool lower_block_for(OpId oi, const Op& op, int depth);  // _block.cpp

  static constexpr int64_t kMaxUnroll = 16;
  int64_t elementwise_len(const Op& op) const;
  bool all_scalar(const Op& op) const;
  mj::Value el(ValueId v, int64_t k) { return get(v, L(v) == 1 ? 0 : k); }

  bool lower_unary(const Op& op);
  bool lower_binary(const Op& op);
  bool lower_arg(const Op& op);
  bool lower_message(const Op& op, int32_t kind);
  bool lower_target_add(OpId oi, const Op& op);
  static bool can_inline_elem_math(UnaryOp u, uint32_t aux) noexcept {
    return u == UnaryOp::Exp || u == UnaryOp::Log || u == UnaryOp::Expm1 ||
           (u == UnaryOp::Log1p && aux != kLog1pChecked);
  }
  mj::Value emit_elem_math(UnaryOp u, mj::Value x);
  mj::Value emit_exp_scalar(mj::Value x);
  mj::Value emit_log1p_tiny(mj::Value x);
  mj::Value emit_log1p_scalar(mj::Value x);
  mj::Value emit_log_scalar(mj::Value x);
  mj::Value emit_expm1_scalar(mj::Value x);
  mj::Value emit_pow_const(mj::Value x, double y);
  bool lower_extract(const Op& op);
  bool lower_check_index(const Op& op);
  bool lower_insert(const Op& op);
  bool lower_adj_accum(const Op& op);
  // acc after unary_pullback_of<u>(x, y, s, acc), for the rules that are a
  // few IEEE operations (Neg, Exp, Log, Square, Sqrt, Atan); an invalid
  // value, with nothing emitted, for the others. acc(), x() and y() give
  // the accumulator, the operand and the result, each called only when the
  // rule reads it.
  using ValueFn = std::function<mj::Value()>;
  static bool has_unary_pullback_into(UnaryOp u);
  mj::Value unary_pullback_into(UnaryOp u, mj::Value s, const ValueFn& acc,
                                const ValueFn& x, const ValueFn& y);
  bool lower_adj_fold_binary(const Op& op);
  bool lower_adj_fold_unary(const Op& op);
  bool lower_adj_fold_fma(const Op& op);
  bool lower_adj_indexed(const Op& op);
  bool lower_push_f64(const Op& op);
  bool lower_pop_f64(const Op& op);
  bool lower_kernel(OpId oi, const Op& op);
  bool emit_dyn_helper(OpId oi);
  bool emit_dyn_assign(const ValueId* src, const ValueId* dst, size_t n,
                       bool parallel);
  bool lower_dyn_dim(const Op& op);
  bool lower_dyn_load(OpId oi, const Op& op);
  bool lower_dyn_store(OpId oi, const Op& op);
  bool lower_dyn_adj_elem(OpId oi, const Op& op, AdjMode dm);
  bool region_touches_dyn(RegionId r) const;
  bool lower_if(const Op& op, int depth);
  bool lower_cold_if(const Op& op, int depth);
  bool lower_for(OpId oi, const Op& op, int depth);
  void plain_loop(const Op& op, int depth, mj::Value from, mj::Value end);
  // A For with constant bounds and few trips (kUnrollOps), emitted as
  // copies of its body; false, with nothing emitted, for any other loop.
  bool lower_unrolled_for(const Op& op, int depth);
  // Whether n copies of For `op`'s body hold fewer than kUnrollOps ops.
  bool unroll_fits(const Op& op, int64_t n) const;
  // Trips [first, first + n) of For `op` as copies of its body, with the
  // loop variable a constant in each. The loop-carried values go from
  // copy to copy; the caller sets them before and reads them after.
  void unrolled_trips(const Op& op, int depth, int64_t first, int64_t n);
  bool lower_while(const Op& op, int depth);

  // Index checks. A checked index into `size` elements: returns the i64 index,
  // branching to a cold h_throw_index + fail_now block when out of range or
  // non-integer.
  mj::Value checked_index_val(mj::Value raw, int64_t size);
  mj::Value checked_index_of(ValueId v, int64_t size);
  mj::Value checked_run_start(ValueId idx, int64_t size, int64_t n);
  // Column-major flat index matching ColdCtx::flat_index.
  mj::Value emit_flat_index(const Op& op, int first, int count, const Type& t);
  // The counter of loop variable v when every value it takes indexes
  // `size` elements; else an invalid value.
  mj::Value iv_in_range(ValueId v, int64_t size) const;
  int64_t const_index(ValueId v, int64_t size) const;
  bool small_iconst(ValueId v, int64_t* c) const;
  // Branches to a new cold block when `bad` (i32) is nonzero; returns it.
  // The hot path continues in a new current block.
  mj::Block branch_cold(mj::Value bad);

  // Compute s = c + x, TwoSum rounding error, and finiteness check (z is 0 when
  // both s and err are finite, NaN otherwise). When `vector` is true,
  // `finite_ok` reduces across all vector lanes with b().all(...).
  struct TwoSumStep {
    mj::Value s, err, finite_ok;
  };
  TwoSumStep two_sum_step(mj::Value c, mj::Value x, bool vector = false);
  // Compensated addition (fold_add in stanlir_block_prog.hpp): returns the
  // new (c, e) for c + x.
  void fold_add(mj::Value& c, mj::Value& e, mj::Value x);
  // Adjoint cells (memory only; the adjoint array is not in the env).
  mj::Value adj_addr(int64_t byte_off);
  // Element idx + elem of the f64 array at root (V_ or A_), as the base and
  // index of a load_idx/store_idx with scale 3: base root + 8 * elem. After
  // GVN that pointer can be one value for the whole function. x86-64 folds
  // it into each access, and builds it again where registers run short,
  // unless a call or a branch takes it as an argument. AArch64 builds it
  // again only when 8 * elem is below 4096 (an add immediate).
  struct ElemAddr {
    mj::Value base, idx;
  };
  ElemAddr elem_addr(mj::Value root, int64_t elem, mj::Value idx);
  mj::Value load_adj(int64_t byte_off);
  void store_adj(int64_t byte_off, mj::Value x);
  void acc_adj(int64_t byte_off, mj::Value x, bool overwrite, bool neg);
  // fold_add into the adjoint of `cell` and its compensation cell, if any.
  // The f64 tape's top once it has room for total more elements (growing
  // it in a cold block); the caller stores them there and moves the top.
  mj::Value tape_room(int64_t total);
  // Pushes one f64 onto the tape (TapePushF64 of a scalar).
  void push_tape_f64(mj::Value x);
  // TapeArena::push_bit of v != 0.0 (an If's kIfPushBit) and push_trip of
  // the i64 trip (a loop's kLoopPushTrip): inline while the stack has room,
  // else through h_push_bit / h_push_trip in a cold block.
  void push_tape_bit(ValueId v);
  void push_tape_trip(mj::Value trip);
  // The branch of push_tape_bit and push_tape_trip: `fast` pushes at `top`
  // when top < cap (fields top_at and cap_at of the frame), else `slow`
  // calls the helper; FORCE_SLOW always calls it.
  void push_bit_or_trip(int32_t top_at, int32_t cap_at,
                        FunctionRef<void(mj::Value)> fast,
                        FunctionRef<mj::Value()> slow);
  // fold_add of x into element i of cell (and its compensation, if any).
  void fold_cell_x(ValueId cell, mj::Value x, int64_t i = 0);
  // The value that an adjoint op last stored to a cell (byte offset off),
  // so that a read of the cell by the next op takes it instead of loading.
  struct LastAdj {
    int64_t off = -1;
    mj::Value v;
    uint64_t seq = 0;
    uint32_t blk = kNone;
  } last_adj_;
  uint64_t op_seq_ = 0;

  // Kernel contexts.
  void emit_fill_ctxs();
  uint32_t op_ctx(OpId oi);
  uint32_t kernel_ops_total();
  void set_src(KernelSlot& k, int q, ValueId v);
  std::vector<uint32_t> op_ctx_;
  uint32_t n_op_ctxs_ = 0;
  CtxFill* fill_ = nullptr;

  // Copies values src -> dst (memcpy order), skipping identical slots.
  void copy_values(const ValueId* src, const ValueId* dst, size_t n);
  bool sequential_ok(const ValueId* src, const ValueId* dst, size_t n) const;
  void copy_values_parallel(const ValueId* src, const ValueId* dst, size_t n);
  bool arm_fails(RegionId r) const;
  bool arm_empty(RegionId r) const;
  bool cold_if_shape(const Op& op) const;
  // The i32 truth of scalar v: a Cmp's own result when known, else v != 0.
  mj::Value truth(ValueId v);
  // v != 0 as an i32 that is 0 or 1 (NaN is true).
  mj::Value truth01(ValueId v);
  // a*b + c as the VM computes a contracted multiply-add (contracted_fma):
  // one rounding where the host fuses, two where it cannot.
  mj::Value contracted(mj::Value a, mj::Value b, mj::Value c);
  // Whether libm's std::fma matches hardware single-rounding FMA (for
  // explicit non-contracted TernaryOp::Fma).
  bool explicit_fma_ok() const;

  void emit_udf_poll(mj::Value iter);
  // Developer switches (debug_env).
  bool udf_budget_ = false;
  bool no_block_ = false, list_ops_ = false, why_ = false;
  bool count_fb_ = false;
  bool force_slow_ = false;  // push_bit_or_trip takes its helper path
};

}  // namespace cppjit
}  // namespace ir
}  // namespace stanli

#endif  // STANLI_JIT_VECLIFT_EMIT_HPP
