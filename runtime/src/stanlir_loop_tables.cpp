// Loop-table recording, loop data hoisting/specialization, and data-select
// loop partitioning passes on StanLIR (stanli/stanlir_passes.hpp).
#include "stanlir_passes_internal.hpp"

#include <stanli/optable.hpp>
#include <stanli/pairwise_sum.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

using namespace pass_detail;
using std::vector;

namespace {

Type vec_type(int64_t n, Elem elem = Elem::F64, uint8_t flags = 0) {
  Type t = Type::vec((int32_t)n, elem);
  t.flags = flags;
  return t;
}

Type scalar_type(Elem elem, uint8_t flags = 0) {
  Type t = Type::scalar(elem);
  t.flags = flags;
  return t;
}

bool is_int_double(double x) { return std::isfinite(x) && std::trunc(x) == x; }

int64_t extract_const_idx(const Module& m, const FnInfo& I, const Op& op) {
  return (op.kind == OpKind::Extract && op.n_in >= 2)
             ? const_flat_index(m, I, op, 1, op.n_in - 1, m.type(m.in(op, 0)))
             : -1;
}

uint8_t static_flag(const Type& t) { return (uint8_t)(t.flags & kStaticVar); }

bool is_gather2(const Op& op) {
  return op.kind == OpKind::Gather && op.n_in == 2 && op.n_out == 1;
}

bool has_flag(const vector<uint8_t>& v, size_t i) {
  return i < v.size() && v[i] != 0;
}

bool has_any(const vector<uint8_t>& v) {
  return std::find(v.begin(), v.end(), 1) != v.end();
}

bool is_forced_if(const Module& m, const Op& op, ValueId cond, int force_val) {
  return op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2 &&
         force_val >= 0 && m.in(op, 0) == cond;
}

bool is_forced_select(const Module& m, const Op& op, ValueId cond,
                      int force_val) {
  return op.kind == OpKind::Select && op.n_in == 3 && force_val >= 0 &&
         m.in(op, 0) == cond;
}

ValueId emit_val(Module& m, Type t, OpKind kind, uint16_t sub,
                 const vector<ValueId>& ins, vector<OpId>& out,
                 uint32_t aux = 0, uint8_t law = 0, uint8_t flags = 0) {
  const ValueId y = add_value(m, t);
  out.push_back(add_op(m, kind, sub, ins, {y}, aux, law, flags));
  return y;
}

ValueId emit_i32_const(Module& m, double d, vector<OpId>& out) {
  Type t = Type::scalar(Elem::I32);
  t.flags = kData;
  const uint32_t at = (uint32_t)m.pool.size();
  m.pool.push_back(d);
  return emit_val(m, t, OpKind::Const, 0, {}, out, at);
}

ValueId emit_ivec_const(Module& m, const vector<int32_t>& idx,
                        vector<OpId>& out) {
  vector<double> fi(idx.begin(), idx.end());
  return emit_const(m, out, Type::vec((int32_t)idx.size(), Elem::I32),
                    fi.data());
}

ValueId emit_i32_bin(Module& m, BinaryOp op, ValueId a, ValueId b,
                     vector<OpId>& out) {
  return emit_val(m, Type::scalar(Elem::I32), OpKind::Binary, (uint16_t)op,
                  {a, b}, out);
}

template <class Fn>
void emit_run_gather(Module& m, ValueId src, ValueId idx, ValueId dst,
                     int64_t elem_len, Fn&& make_i32_const, vector<OpId>& out,
                     bool copy_flags) {
  const Type dt = m.type(dst);
  const ValueId start = emit_i32_bin(m, BinaryOp::IMul, idx,
                                     make_i32_const((double)elem_len), out);
  const uint8_t fl = copy_flags ? static_flag(dt) : 0;
  const ValueId g =
      dt.rank == 1 ? dst : add_value(m, vec_type(elem_len, dt.elem, fl));
  out.push_back(add_op(m, OpKind::Gather, 0, {src, start}, {g}, 0, kGatherRun));
  if (g != dst) out.push_back(add_op(m, OpKind::Reshape, 0, {g}, {dst}));
}

int run_dead_code(Module& m, uint32_t fn_idx, PassStats* stats) {
  const int removed = dead_code(m, fn_idx);
  if (stats) stats->ops_removed += removed;
  return removed;
}

// ---------------------------------------------------------------------------
// The recorder (pass_loop_data_tables)
//
// See pass_loop_data_tables in stanlir_passes.hpp. Proof obligations:
// - The recorded slice reads no unknown value and has no effect: known ops
//   are pure, and an effect on a path that data decides leaves the loop.
// - Recorded ops keep their order and operands, so the bits stay.
// - A known op that throws leaves the loop as it is (one in an If arm that
//   may not run is recorded instead).
// - Tables count against LoopTableOptions::cap_bytes.
// Invariants:
// - A loop binds all its carried values at once, from the trip before, and
//   only then sets its trip index: a loop may yield its own trip index or
//   another carried value into a carried position.
// - One evaluator serves the whole function; the rewrites come after.
// - Blocks read known values as constants, so a known value at a block's
//   end needs no slot write; a block that records nothing and leaves every
//   unknown slot as it was is dropped.

// How a recorded op reads one operand.
struct RecIn {
  enum Kind : uint8_t { Local, Slot, Ext, Known };
  Kind kind = Known;
  int32_t a = 0, b = 0;  // Local: op, output; Slot: slot; Known: column
  ValueId v;             // the operand
  ValueId ext;           // Ext: the value outside the loop that it reads
  bool operator==(const RecIn& o) const {
    return kind == o.kind && a == o.a && b == o.b && v == o.v && ext == o.ext;
  }
};

struct RecInst {
  OpId oi{};
  int32_t parent = -1;  // the residual If whose arm holds it, or -1
  uint8_t arm = 0;
  bool opaque = false;  // a control op that is copied whole
  uint32_t in_at = 0, n_in = 0;
  uint32_t yield_at[2] = {0, 0};  // a residual If's yields, n_out per arm
  bool operator==(const RecInst& o) const {
    return oi == o.oi && parent == o.parent && arm == o.arm &&
           opaque == o.opaque && in_at == o.in_at && n_in == o.n_in &&
           yield_at[0] == o.yield_at[0] && yield_at[1] == o.yield_at[1];
  }
};

// What the blocks of one shape record.
struct RecShape {
  vector<RecInst> insts;
  vector<RecIn> ins;
  vector<std::pair<int32_t, RecIn>> ends;  // slots written, and their values
  int32_t n_known = 0;
  int64_t weight = 0;  // Recorder::weight of its ops
  int64_t inner = 0;   // the weight of its copied control ops
  bool operator==(const RecShape& o) const {
    return insts == o.insts && ins == o.ins && ends == o.ends;
  }
};

// A known operand of a shape: one value, an affine function of the entry
// number (an integer), or a table read at the entry's rank.
enum ColKind : uint8_t { Literal, Linear, Table };
struct Col {
  ColKind kind = Literal;
  double a = 0, b = 0;
};

// A recorded loop, ready to be emitted.
struct RecPlan {
  OpId nest{};
  RegionId parent{};
  vector<RecShape> shapes;
  vector<int32_t> shape;      // each kept block's shape
  vector<uint32_t> known_at;  // where its known operands start in `known`
  vector<double> known;       // a scalar, or a container's index in big
  struct Slot {
    ValueId member, init;
    bool unknown = false;
    // A known initial value, and whether the slot still holds it: blocks
    // read it from the slot, so that the first block shares a shape.
    vector<double> known;
    bool pristine = false;
  };
  vector<Slot> slots;
  struct Result {
    int32_t slot = -1;
    ValueId ext;
    bool is_known = false;
    vector<double> known;
  };
  vector<Result> results;
  // Filled when it is accepted: each shape's columns and entries, the order
  // of the dispatch, and whether a shape reads a table at its rank.
  vector<vector<Col>> cols;
  vector<vector<int32_t>> entries;
  vector<int32_t> order;
  bool ranks = false;
  bool speculative = false;
  int64_t reserved_doubles = 0;
};

class Recorder {
 public:
  Recorder(Module& m, uint32_t fn, const PassOptions& opt,
           const LoopTableOptions& topt, PassStats* st)
      : m_(m), fn_(fn), st_(st) {
    resolve_data_ptr(m, opt, &data_, &data_size_);
    budget_ = topt.max_evals;
    cap_ = topt.cap_bytes / (int64_t)sizeof(double);
  }

  void record() {
    const RegionId body = m_.functions[fn_].body;
    // A copy: the evaluator adds a region.
    const vector<OpId> ops = m_.region(body).ops;
    stage_ = std::make_unique<StageMap>(m_, fn_);
    ev_ = std::make_unique<FoldEvaluator>(m_, data_, ops,
                                          st_ ? &st_->record_visits : nullptr);
    bind_.assign(m_.types.size(), kUnbound);
    stamp_.assign(m_.types.size(), 0);
    reg_dyn_ = compute_region_has_dyn(m_, body);
    for (ValueId p : m_.functions[fn_].params) bind_[p.v] = kSelf;
    classify(body);
    outside(body);
    ev_.reset();
  }

  bool has_speculative() const {
    for (const RecPlan& p : plans_)
      if (p.speculative) return true;
    return false;
  }

  void drop_plans(const vector<uint8_t>& drop_idx) {
    vector<RecPlan> kept;
    kept.reserve(plans_.size());
    for (size_t i = 0; i < plans_.size(); ++i) {
      if (i < drop_idx.size() && drop_idx[i]) {
        cap_ += plans_[i].reserved_doubles;
      } else {
        kept.push_back(std::move(plans_[i]));
      }
    }
    plans_ = std::move(kept);
  }

  int64_t remaining_evals() const { return budget_; }
  int64_t remaining_doubles() const { return cap_; }

  int apply(vector<std::pair<size_t, OpId>>* spec_loops = nullptr) {
    if (plans_.empty() && folds_.empty() && checks_.empty()) return 0;
    literal_.clear();
    cloned_.clear();
    Remap rm;
    vector<OpId> entry;
    for (size_t i = 0; i < plans_.size(); ++i) {
      const OpId fl = emit(plans_[i], rm, entry);
      if (spec_loops && plans_[i].speculative && fl.valid())
        spec_loops->push_back({i, fl});
    }
    for (const auto& f : folds_) {
      const auto c = new_const(m_, m_.type(f.first), f.second.data());
      entry.push_back(c.first);
      rm.set(f.first, c.second);
    }
    vector<uint8_t> drop(m_.num_ops(), 0);
    for (OpId oi : checks_) drop[oi.v] = 1;
    drop_ops(m_, fn_, drop);
    prepend_ops(m_, m_.functions[fn_].body, entry);
    apply_remap(m_, fn_, rm);
    if (st_) st_->recorded_loops += (int)plans_.size();
    return (int)(plans_.size() + folds_.size() + checks_.size());
  }

  int run() {
    record();
    return apply();
  }

 private:
  static constexpr int32_t kUnbound = -3, kSelf = -2, kKnown = -1;
  enum class Fail : uint8_t { None, Cut, Stop };
  struct Sym {
    int32_t block = -1;  // -1: a value outside the loop
    int32_t inst = 0, out = 0;
    ValueId ext;
  };

  // ---- outside every recorded loop ----

  // What the walks ask of each op, once: whether it is a constant, which
  // is evaluated here, or an op without regions that may be evaluated
  // when its operands are known (known_op).
  enum : uint8_t { kOther, kConst, kLeaf };
  void classify(RegionId body) {
    class_.assign(m_.num_ops(), kOther);
    is_const_val_.assign(m_.types.size(), 0);
    walk_region(m_, body, [&](OpId oi, RegionId) {
      const Op o = m_.op(oi);
      if (op_tree_has_dyn(m_, o, reg_dyn_)) return;
      if (o.kind == OpKind::Const) {
        if (budget_ > 0 && ev_->run_counted(oi, &budget_)) {
          class_[oi.v] = kConst;
          const ValueId out = m_.out(o, 0);
          is_const_val_[out.v] = 1;
          set_known(out);
        }
        return;
      }
      if (o.n_regions) return;
      bool leaf = o.kind == OpKind::Arg
                      ? is_data_arg(m_, o, data_, data_size_)
                      : pure_kind(m_, o) || o.kind == OpKind::CheckIndex;
      for (int j = 0; leaf && j < o.n_out; ++j) leaf = data_stage(m_.out(o, j));
      if (leaf) class_[oi.v] = kLeaf;
    });
  }

  void outside(RegionId r) {
    for (OpId oi : m_.region(r).ops) {
      if (m_.op(oi).kind == OpKind::Yield) return;
      if (class_[oi.v] == kConst) continue;
      outside_op(oi, r);
    }
  }

  void outside_op(OpId oi, RegionId r) {
    const Op o = m_.op(oi);
    if (op_tree_has_dyn(m_, o, reg_dyn_)) {
      set_outs_self(o);
      return;
    }
    double c = 0;
    switch (o.kind) {
      case OpKind::For:
        if (!(o.law & kForReverse) && o.n_regions == 1 &&
            known_scalar(m_.in(o, 0), &c) && known_scalar(m_.in(o, 1), &c) &&
            record(oi, r))
          return;
        break;
      case OpKind::If:
        if (known_scalar(m_.in(o, 0), &c)) {
          const RegionId arm = o.region_id(c != 0.0 ? 0 : 1);
          outside(arm);
          const std::optional<Op> y = yield_of(m_, m_.region(arm));
          for (int j = 0; j < o.n_out; ++j) {
            const ValueId x = m_.in(*y, j), out = m_.out(o, j);
            if (bind_[x.v] == kKnown) {
              ev_->set(out, ev_->value(x));
              set_known(out);
              fold(out);
            } else {
              bind_[out.v] = kSelf;
            }
          }
          return;
        }
        break;
      case OpKind::While:
        if (known_whole(oi) && budget_ > 0 && ev_->run_counted(oi, &budget_)) {
          for (int j = 0; j < o.n_out; ++j) fold(m_.out(o, j));
          return;
        }
        break;
      // Its region, a pullback, runs only in a reverse sweep.
      case OpKind::CustomVjp:
        break;
      default:
        if (known_op(oi) && budget_ > 0 && ev_->run_counted(oi, &budget_)) {
          // Data-stage work outside the recorded loops moves to prep: its
          // results become constants, and the op goes, an index check or an
          // op that may throw included, since it passed.
          bool moves = o.kind != OpKind::Arg && o.kind != OpKind::Const;
          for (int j = 0; j < o.n_out; ++j) {
            set_known(m_.out(o, j));
            moves = moves && fold(m_.out(o, j));
          }
          if (moves) checks_.push_back(oi);
        } else {
          set_outs_self(o);
        }
        return;
    }
    // A control op that is not known: its regions see unknown arguments,
    // and loops inside them may still be recorded on their own.
    for (int k = 0; k < o.n_regions; ++k) {
      const RegionId rr = o.region_id(k);
      for (ValueId a : m_.region(rr).args) bind_[a.v] = kSelf;
      outside(rr);
    }
    set_outs_self(o);
  }

  // A known value outside the recorded loops, to become a constant.
  bool fold(ValueId v) {
    set_known(v);
    if (cap_ < len(m_, v)) return false;
    cap_ -= len(m_, v);
    folds_.emplace_back(v, ev_->copy(v));
    return true;
  }

  // ---- the lattice ----

  // A function call (a unary op or a kernel), which a table saves; moving,
  // indexing and plain arithmetic are not worth a table read.
  bool computes(const Op& o) const {
    return o.kind == OpKind::Unary || o.kind == OpKind::CallKernel;
  }

  void set_known(ValueId v) { set_bind(v, kKnown); }
  void set_bind(ValueId v, int32_t b) {
    bind_[v.v] = b;
    stamp_[v.v] = epoch_;
  }
  void set_outs_known(const Op& o) {
    for (int j = 0; j < o.n_out; ++j) set_known(m_.out(o, j));
  }
  void set_outs_self(const Op& o) {
    for (int j = 0; j < o.n_out; ++j) bind_[m_.out(o, j).v] = kSelf;
  }
  bool known_scalar(ValueId v, double* x) {
    if (bind_[v.v] != kKnown || len(m_, v) != 1) return false;
    *x = ev_->value(v)[0];
    return true;
  }
  // An op without regions that the evaluator may run: pure (or an index
  // check) with results staged before Gradient, on known operands. Data
  // Args are known; there are none without data.
  bool known_op(OpId oi) {
    if (class_[oi.v] != kLeaf) return false;
    const Op o = m_.op(oi);
    for (int j = 0; j < o.n_in; ++j)
      if (bind_[m_.in(o, j).v] != kKnown) return false;
    return true;
  }
  // Whether v may be evaluated at prep: its stage (StageMap) is before
  // Gradient.
  bool data_stage(ValueId v) const {
    return stage_->of(v).kind != Stage::Gradient;
  }
  // Structural check for known_whole: whether every op in control op `oi`'s
  // subtree is evaluable (kLeaf/kConst/Yield/recursive non-reverse control).
  // Purely structural, so safely cached in `whole_` across the function.
  bool whole_structure(OpId oi) {
    int32_t whole = whole_.get(oi.v);
    if (whole < 0) {
      const Op o = m_.op(oi);
      whole = !(o.kind == OpKind::For && (o.law & kForReverse));
      for (int k = 0; whole && k < o.n_regions; ++k)
        for (OpId x : m_.region(o, k).ops) {
          const OpKind xk = m_.op(x).kind;
          whole = whole && (class_[x.v] != kOther || xk == OpKind::Yield ||
                            (is_control(xk) && whole_structure(x)));
        }
      whole_.put(oi.v, whole);
    }
    return whole != 0;
  }
  // A control op whose subtree holds only ops that the walk may evaluate
  // (known_op's class) and reads only known values: the evaluator runs it
  // whole.
  bool known_whole(OpId oi) {
    if (!whole_structure(oi)) return false;
    for (ValueId v : reads(oi))
      if (bind_[v.v] != kKnown) return false;
    return true;
  }
  // An op's size in the program: one, plus the elements of its results,
  // plus those of the ops in its regions.
  int64_t out_len(const Op& o) {
    int64_t n = 0;
    for (int j = 0; j < o.n_out; ++j) n += len(m_, m_.out(o, j));
    return n;
  }
  int64_t weight(OpId oi) {
    if (oi.v < weight_.size() && weight_[oi.v] >= 0) return weight_[oi.v];
    const Op o = m_.op(oi);
    int64_t w = 1 + out_len(o);
    for (int k = 0; k < o.n_regions; ++k)
      for (OpId x : m_.region(o, k).ops) w += weight(x);
    if (oi.v >= weight_.size()) weight_.resize(oi.v + 1, -1);
    return weight_[oi.v] = w;
  }
  const vector<ValueId>& reads(OpId oi) {
    int32_t at = reads_at_.get(oi.v);
    if (at < 0) {
      at = (int32_t)reads_.size();
      reads_.push_back(all_reads(m_, m_.op(oi)));
      reads_at_.put(oi.v, at);
    }
    return reads_[(size_t)at];
  }
  // The loops that vectorize_loops takes from the function as it is now,
  // or leaves for the block engines: the recorder leaves them whole, since a
  // table loop or an unrolled copy of one runs slower than its vector ops or
  // its blocks.
  bool vector_loop(OpId oi) {
    if (!vec_done_) {
      vec_done_ = true;
      vec_plan_ = plan_vectorizable_loops(m_, fn_);
    }
    if (vec_plan_.takes(oi)) return true;
    const uint8_t bs = vec_plan_.block_state(oi);
    if (bs != 0) return bs == 2;
    return loop_runs_better_in_blocks(m_, fn_, oi);
  }

  // ---- one loop ----

  // Records For `nest` (in region `parent`) at the deepest cut that works,
  // and keeps its plan; false when no cut does.
  bool record(OpId nest, RegionId parent) {
    const Op fo = m_.op(nest);
    int depth = 0;
    bool branches = false;
    auto scan = [&](auto&& self, RegionId r, int d) -> void {
      for (OpId oi : m_.region(r).ops) {
        const Op o = m_.op(oi);
        if (o.kind == OpKind::For) depth = std::max(depth, d + 1);
        branches = branches || is_control(o.kind) || computes(o);
        for (int k = 0; k < o.n_regions; ++k)
          self(self, o.region_id(k), d + (o.kind == OpKind::For));
      }
    };
    scan(scan, fo.region_id(0), 0);
    // Also record a loop with a modified data-stage carried container alongside
    // gradient-stage carried state: turning the data-stage recurrence into a
    // table lets hoist_trip_slices + gather_copy_loop vectorize the loop.
    data_carried_ = false;
    if (!branches && !known_whole(nest)) {
      const Region& body = m_.region(fo, 0);
      const std::optional<Op> y = yield_of(m_, body);
      bool has_data_container = false, has_grad_carried = false;
      if (y && body.args.size() == (size_t)fo.n_out + 1 &&
          y->n_in == fo.n_out) {
        for (size_t k = 1; k < body.args.size(); ++k) {
          const ValueId a = body.args[k];
          if (data_stage(a)) {
            if (len(m_, a) > 1 && m_.in(*y, (int)k - 1) != a)
              has_data_container = true;
          } else {
            has_grad_carried = true;
          }
        }
      }
      data_carried_ = has_data_container && has_grad_carried;
    }
    // Without a branch, an inner loop or a call there is nothing for data
    // to decide, unless the loop is known whole or carries a data-stage
    // container; a loop that the vectorizer takes stays for it.
    if ((!branches && !known_whole(nest) && !data_carried_) ||
        vector_loop(nest))
      return false;
    // The emitted body may be at most about twice the loop's own code and
    // values (weight): a cut that unrolls more than that grows the program
    // and its frame, and the bound also stops such a recording early.
    max_body_ = 2 * weight(nest) + 32;
    max_copied_ = weight(nest) + 16;
    if (budget_ <= 0) return false;
    // The outermost cut first: its blocks are the loop's own trips.
    for (target_ = 0; target_ <= depth; ++target_) {
      ++epoch_;
      plan_ = RecPlan{};
      plan_.nest = nest;
      plan_.parent = parent;
      syms_.clear();
      alias_.clear();
      slot_index_.clear();
      slot_cur_.clear();
      shape_of_.clear();
      index_cache_.clear();
      total_index_entries_ = 0;
      fail_ = Fail::None;
      visits_ = resolved_ = recorded_ = body_ = whole_ops_ = 0;
      rec_depth_ = INT_MAX;
      // Reserve part of the remaining budget so a single failing outer loop
      // nest cannot starve its inner loops, siblings, or the post-hoist pass.
      const int64_t attempt_limit =
          depth > 0 ? std::max<int64_t>(1, budget_ / 2) : budget_;
      limit_ = attempt_limit;
      block_ = -1;
      arm_ = -1;
      const bool ok = op(nest, 0) && results();
      budget_ -= attempt_limit - (limit_ - visits_);
      if (fail_ == Fail::Stop || budget_ <= 0) return false;
      // Whether an op is known does not depend on the cut: a cut at or
      // below the shallowest op that the parameters reach records it
      // outside every block.
      if (!ok && rec_depth_ <= target_ + 1) return false;
      if (!ok || !accept()) continue;
      plans_.push_back(std::move(plan_));
      for (int j = 0; j < fo.n_out; ++j)
        if (!plans_.back().results[(size_t)j].is_known)
          bind_[m_.out(fo, j).v] = kSelf;
      return true;
    }
    return false;
  }

  bool fail(Fail f = Fail::Cut) {
    if (fail_ != Fail::Stop) fail_ = f;
    return false;
  }

  // The binding of `v` as a loop may carry it: a value outside every
  // recorded loop gets one alias per recording.
  int32_t bound(ValueId v) {
    const int32_t b = bind_[v.v];
    if (b != kSelf) return b;
    int32_t a = alias_.get(v.v);
    if (a < 0) {
      Sym s;
      s.ext = v;
      syms_.push_back(s);
      a = (int32_t)syms_.size() - 1;
      alias_.put(v.v, a);
    }
    return a;
  }

  // How the current block reads `v`.
  bool read(ValueId v, RecIn* in) {
    in->v = v;
    const int32_t b = bind_[v.v];
    if (b == kUnbound) return fail();
    if (b == kSelf || (b == kKnown && stamp_[v.v] != epoch_)) {
      in->kind = RecIn::Ext;
      in->ext = v;
      return true;
    }
    if (b == kKnown && block_ >= 0) {
      const int32_t at = slot_index_.get(v.v);
      RecPlan::Slot* sl = at < 0 ? nullptr : &plan_.slots[(size_t)at];
      if (sl && sl->pristine) {
        sl->unknown = true;
        in->kind = RecIn::Slot;
        in->a = at;
        return true;
      }
    }
    if (b == kKnown) {
      in->kind = RecIn::Known;
      in->a = n_known_++;
      plan_.known.push_back(known_value(v));
      return true;
    }
    const Sym& s = syms_[(size_t)b];
    if (s.block == block_ && block_ >= 0) {
      in->kind = RecIn::Local;
      in->a = s.inst;
      in->b = s.out;
      return true;
    }
    // A value that a slot holds at the start of the block is read from the
    // slot, even one from outside: a block that passes it on writes nothing.
    for (const auto& st : start_)
      if (st.first == b) {
        in->kind = RecIn::Slot;
        in->a = st.second;
        return true;
      }
    if (s.block != -1) return fail();
    in->kind = RecIn::Ext;
    in->ext = s.ext;
    return true;
  }

  // A known scalar, or a known container's index in big_.
  double known_value_raw(const double* x, int64_t n) {
    if (n == 1) return x[0];
    uint64_t h = (uint64_t)n;
    for (int64_t i = 0; i < n; i += n / 16 + 1)
      h = (h ^ bits_of(x[i])) * 1099511628211ull;
    vector<uint32_t>& same = big_of_[h];
    for (uint32_t k : same)
      if ((int64_t)big_[k].size() == n &&
          std::memcmp(big_[k].data(), x, (size_t)n * sizeof(double)) == 0)
        return (double)k;
    big_.emplace_back(x, x + n);
    same.push_back((uint32_t)big_.size() - 1);
    return (double)same.back();
  }
  double known_value(ValueId v) {
    return known_value_raw(ev_->value(v), len(m_, v));
  }

  int32_t slot_of(ValueId member) {
    const int32_t at = slot_index_.get(member.v);
    if (at >= 0) return at;
    slot_index_.put(member.v, (int32_t)plan_.slots.size());
    RecPlan::Slot s;
    s.member = member;
    plan_.slots.push_back(s);
    slot_cur_.push_back(kUnbound);
    return (int32_t)plan_.slots.size() - 1;
  }

  // Binds each to[j] as from[j] is bound, all at once.
  bool bind_all(const ValueId* to, size_t n_to, const vector<ValueId>& from) {
    if (n_to != from.size()) return fail(Fail::Stop);
    binds_.resize(from.size());
    snap_.clear();
    snap_at_.resize(from.size());
    for (size_t j = 0; j < from.size(); ++j) {
      binds_[j] = bound(from[j]);
      if (binds_[j] == kUnbound) return fail(Fail::Stop);
      if (binds_[j] != kKnown) continue;
      if (!same_shape(m_.type(to[j]), m_.type(from[j])))
        return fail(Fail::Stop);
      snap_at_[j] = snap_.size();
      const double* p = ev_->value(from[j]);
      snap_.insert(snap_.end(), p, p + len(m_, from[j]));
    }
    for (size_t j = 0; j < n_to; ++j) {
      if (binds_[j] == kKnown) ev_->set(to[j], snap_.data() + snap_at_[j]);
      set_bind(to[j], binds_[j]);
    }
    return true;
  }
  bool bind_all(const vector<ValueId>& to, const vector<ValueId>& from) {
    return bind_all(to.data(), to.size(), from);
  }
  // Binds the results of op `o` to `from`.
  bool bind_outs(const Op& o, const vector<ValueId>& from) {
    return bind_all(&m_.operands[o.first_out], (size_t)o.n_out, from);
  }

  bool begin_block(const Region& body) {
    block_ = (int32_t)plan_.shape.size();
    plan_.known_at.push_back((uint32_t)plan_.known.size());
    n_known_ = 0;
    cur_.insts.clear();
    cur_.ins.clear();
    cur_.ends.clear();
    cur_.n_known = 0;
    cur_.weight = cur_.inner = 0;
    start_.clear();
    for (size_t k = 1; k < body.args.size(); ++k) {
      const ValueId a = body.args[k];
      const int32_t b = bind_[a.v];
      const bool fresh = slot_index_.get(a.v) < 0;
      const int32_t s = slot_of(a);
      if (b == kKnown && fresh) {
        plan_.slots[(size_t)s].known = ev_->copy(a);
        plan_.slots[(size_t)s].pristine = true;
      }
      if (b == kKnown) continue;
      int32_t& cur = slot_cur_[(size_t)s];
      if (cur == kUnbound && syms_[(size_t)b].block == -1) {
        plan_.slots[(size_t)s].init = syms_[(size_t)b].ext;
        plan_.slots[(size_t)s].unknown = true;
        cur = b;
      }
      if (cur != b) return fail();
      start_.emplace_back(b, s);
    }
    return true;
  }

  bool end_block(const Region& body, const Op& y) {
    bool acts = !cur_.insts.empty();
    for (size_t k = 1; k < body.args.size(); ++k) {
      const ValueId v = m_.in(y, (int)k - 1);
      const int32_t s = slot_of(body.args[k]);
      const int32_t b = bound(v);
      if (b == kUnbound) return fail();
      slot_cur_[(size_t)s] = b;
      RecPlan::Slot& sl = plan_.slots[(size_t)s];
      if (b == kKnown) {
        sl.pristine =
            sl.pristine && (sl.known.empty() ||
                            std::memcmp(ev_->value(v), sl.known.data(),
                                        sl.known.size() * sizeof(double)) == 0);
        continue;
      }
      sl.pristine = false;
      RecIn in;
      if (!read(v, &in)) return false;
      plan_.slots[(size_t)s].unknown = true;
      if (in.kind == RecIn::Slot && in.a == s) continue;
      cur_.ends.emplace_back(s, in);
      acts = true;
    }
    if (!acts) {
      ++resolved_;
      plan_.known.resize(plan_.known_at.back());
      plan_.known_at.pop_back();
    } else {
      cur_.n_known = n_known_;
      uint64_t h = 1469598103934665603ull;
      const auto mix = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
      for (const RecInst& x : cur_.insts) mix(x.oi.v * 31u + x.n_in);
      for (const RecIn& x : cur_.ins)
        mix(((uint64_t)x.kind << 56) ^ ((uint64_t)x.a << 28) ^ (uint64_t)x.b ^
            ((uint64_t)x.ext.v << 20));
      for (const auto& e : cur_.ends)
        mix((uint64_t)e.first << 32 | e.second.kind);
      int32_t shape = -1;
      for (int32_t s : shape_of_[h])
        if (plan_.shapes[(size_t)s] == cur_) shape = s;
      if (shape < 0) {
        // The shapes together may not outgrow the loop's code.
        if ((body_ += cur_.weight) > max_body_) return fail();
        shape = (int32_t)plan_.shapes.size();
        shape_of_[h].push_back(shape);
        plan_.shapes.push_back(cur_);
      }
      plan_.shape.push_back(shape);
    }
    block_ = -1;
    start_.clear();
    return true;
  }

  bool region(RegionId r, int depth, std::optional<Op>* yield) {
    yield->reset();
    for (OpId oi : m_.region(r).ops) {
      const Op o = m_.op(oi);
      if (o.kind == OpKind::Yield) {
        *yield = o;
        return true;
      }
      // A constant is known from the start and costs a loop nothing.
      if (class_[oi.v] == kConst) {
        stamp_[m_.out(o, 0).v] = epoch_;
        continue;
      }
      // The common case, without op()'s cases: a known op that runs.
      if (o.kind != OpKind::Arg && known_op(oi) && visits_ < limit_ &&
          eval(oi)) {
        ++visits_;
        continue;
      }
      if (!op(oi, depth)) return false;
    }
    return true;
  }

  // Records op `oi` at loop depth `depth` (the recorded For's is 0).
  bool op(OpId oi, int depth) {
    if (fail_ != Fail::None) return false;
    depth_ = depth;
    if (++visits_ > limit_) return fail(Fail::Stop);
    const Op o = m_.op(oi);
    switch (o.kind) {
      case OpKind::For:
        return op_for(oi, depth);
      case OpKind::While:
        if (known_whole(oi)) return run_known(oi);
        if (arm_ >= 0) return opaque(oi);
        if (block_ < 0 || soft_) return op_while(oi, depth);
        {
          // A While whose condition turns out unknown is copied whole.
          const size_t n_insts = cur_.insts.size(), n_ins = cur_.ins.size(),
                       n_known = plan_.known.size();
          const int32_t nk = n_known_;
          soft_ = true;
          const bool ok = op_while(oi, depth);
          soft_ = false;
          if (ok) return true;
          if (!unknown_cond_ || fail_ == Fail::Stop) return false;
          unknown_cond_ = false;
          fail_ = Fail::None;
          cur_.insts.resize(n_insts);
          cur_.ins.resize(n_ins);
          plan_.known.resize(n_known);
          n_known_ = nk;
          return opaque(oi);
        }
      case OpKind::If: {
        double c = 0;
        if (!known_scalar(m_.in(o, 0), &c) || !data_stage(m_.in(o, 0)))
          return residual_if(oi, depth);
        ++resolved_;
        std::optional<Op> y;
        if (!region(o.region_id(c != 0.0 ? 0 : 1), depth, &y)) return false;
        for (int j = 0; j < o.n_out; ++j) {
          const ValueId x = m_.in(*y, j), out = m_.out(o, j);
          const int32_t b = bound(x);
          if (b == kKnown) ev_->set(out, ev_->value(x));
          set_bind(out, b);
        }
        return true;
      }
      case OpKind::Print:
      case OpKind::Reject:
      case OpKind::FatalError:
        // An effect on a known path leaves the loop alone; in an arm that
        // the parameters choose, it is recorded in its place.
        if (arm_ < 0) return fail(Fail::Stop);
        return instance(oi) >= 0;
      case OpKind::Rng:
        return fail(Fail::Stop);
      // Its region, a pullback, runs only in a reverse sweep: the op is
      // copied with it, as a control op is.
      case OpKind::CustomVjp:
        return opaque(oi);
      case OpKind::TargetAdd: {
        // Adding a known +0.0 changes nothing: the target starts at +0.0,
        // and in round-to-nearest no sum of terms makes it -0.0.
        const ValueId x = m_.in(o, 0);
        const double* p = bind_[x.v] == kKnown ? ev_->value(x) : nullptr;
        bool zero = p != nullptr;
        for (int64_t e = 0; zero && e < len(m_, x); ++e)
          zero = p[e] == 0.0 && !std::signbit(p[e]);
        if (zero) return ++resolved_, true;
        break;
      }
      default:
        break;
    }
    if (known_op(oi)) {
      // A data argument that the walk evaluated costs a loop nothing.
      if (o.kind == OpKind::Arg && bind_[m_.out(o, 0).v] == kKnown) {
        stamp_[m_.out(o, 0).v] = epoch_;
        --visits_;
        return true;
      }
      if (eval(oi)) return true;
      // It throws: on a known path the loop throws too; in an arm that may
      // not run, the op is recorded.
      if (arm_ < 0) return fail(Fail::Stop);
    }
    return instance(oi) >= 0;
  }

  // Runs known op `oi`; false when it throws.
  bool eval(OpId oi) {
    if (!ev_->run_one(oi)) return false;
    const Op o = m_.op(oi);
    set_outs_known(o);
    resolved_ += computes(o);
    return true;
  }

  // A control op that data decide whole: its work moves to prep, and its
  // ops count toward what the loop ran, inner loops for one trip.
  bool run_known(OpId oi) {
    int64_t left = limit_ - visits_;
    const bool ran = ev_->run_counted(oi, &left);
    limit_ = visits_ + left;
    if (!ran) {
      // Inside a speculative residual_if arm, a throwing data control op must
      // stay inside that arm rather than throwing or aborting the whole cut.
      if (arm_ >= 0 && left > 0) return opaque(oi);
      return fail(Fail::Stop);
    }
    ++resolved_;
    const Op w = m_.op(oi);
    double lo = 0, hi = 0;
    const int64_t trips = w.kind == OpKind::For &&
                                  known_scalar(m_.in(w, 0), &lo) &&
                                  known_scalar(m_.in(w, 1), &hi)
                              ? std::max<int64_t>(0, (int64_t)(hi - lo) + 1)
                              : 1;
    int64_t n = 0;
    walk_op_regions(m_, w, [&](OpId, RegionId) { ++n; });
    whole_ops_ += trips * n;
    set_outs_known(w);
    return true;
  }

  static constexpr uint8_t kDepIV = 1;
  static constexpr uint8_t kDepCarry = 2;
  static constexpr uint8_t kDepExt = 4;
  static constexpr int64_t kMinIndexedTrips = 16;
  static constexpr size_t kMaxCachedIndices = 64;
  static constexpr int64_t kMaxIndexEntries = int64_t{1} << 20;

  struct ExtSeed {
    ValueId src{};
    ValueId dst{};
    bool operator==(const ExtSeed& o) const {
      return src == o.src && dst == o.dst;
    }
  };

  struct GuardStage {
    vector<OpId> ops;
    ValueId cond{};
  };

  struct InnerForPlan {
    bool analyzed = false;
    // Fixed-point early exit: pure non-throwing prefix + passthrough gating If
    // whose condition has zero IV dependence (may depend on carries/externals).
    bool has_fp_exit = false;
    ValueId fp_cond{};
    int fp_untaken = 1;
    vector<OpId> fp_prefix;
    vector<ExtSeed> fp_ext_seeds;
    int64_t fp_skipped_ops = 1;
    // Separable data-filter & equi-join index (strictly no changed inner carry
    // dependence in any peeled guard stage).
    bool has_index = false;
    bool has_join = false;
    size_t join_stage_idx = 0;
    vector<GuardStage> filter_stages;
    vector<OpId> in_ops;
    vector<OpId> out_ops;
    ValueId k_in{};
    ValueId k_out{};
    vector<ExtSeed> index_ext_seeds;
    vector<ExtSeed> out_ext_seeds;
    int64_t min_skipped_ops = 1;
  };

  struct InnerScanIndex {
    bool failed = false;
    int64_t n_filter_pass = 0;
    vector<int32_t> filtered_trips;
    std::unordered_map<uint64_t, vector<int32_t>> hash_index;
  };

  static uint64_t canonical_key_bits(double x) {
    return x == 0.0 ? bits_of(0.0) : bits_of(x);
  }

  bool is_pure_nothrow_leaf(OpId oi) const {
    if (class_[oi.v] == kConst) return true;
    if (class_[oi.v] != kLeaf) return false;
    const Op o = m_.op(oi);
    if (o.kind == OpKind::CheckIndex) return false;
    if (o.flags & (kMayThrow | kEffect)) return false;
    if (calls_checked_math(o)) return false;
    return true;
  }

  bool is_pure_data_expr(OpId oi) const {
    if (class_[oi.v] == kConst || class_[oi.v] == kLeaf) return true;
    const Op o = m_.op(oi);
    if (o.kind == OpKind::If && o.n_regions == 2 &&
        !op_tree_has_dyn(m_, o, reg_dyn_)) {
      for (int b = 0; b < 2; ++b) {
        for (OpId x : m_.region(o, b).ops) {
          if (m_.op(x).kind == OpKind::Yield) continue;
          if (!is_pure_data_expr(x)) return false;
        }
      }
      return true;
    }
    return false;
  }

  bool is_passthrough_gate(RegionId r, const vector<ValueId>& outer_carries,
                           OpId* gate_if_out, int* untaken_arm_out,
                           vector<OpId>* prefix_out) const {
    const Region& reg = m_.region(r);
    if (reg.ops.size() < 2) return false;
    const Op y = m_.op(reg.ops.back());
    if (y.kind != OpKind::Yield || (size_t)y.n_in != outer_carries.size())
      return false;
    const OpId gif = reg.ops[reg.ops.size() - 2];
    const Op go = m_.op(gif);
    if (go.kind != OpKind::If || go.n_regions != 2) return false;
    // Check which arm (prefer arm 1 = else) is an empty pure pass-through.
    for (int u : {1, 0}) {
      const Region& ur = m_.region(go, u);
      if (ur.ops.empty()) continue;
      bool arm_empty = true;
      for (size_t i = 0; i + 1 < ur.ops.size(); ++i)
        if (class_[ur.ops[i].v] != kConst) {
          arm_empty = false;
          break;
        }
      if (!arm_empty) continue;
      const Op uy = m_.op(ur.ops.back());
      if (uy.kind != OpKind::Yield || uy.n_in != go.n_out) continue;
      bool passthrough = true;
      for (size_t j = 0; j < outer_carries.size(); ++j) {
        const ValueId yv = m_.in(y, (int)j);
        if (yv == outer_carries[j]) continue;
        int slot = -1;
        for (int s = 0; s < go.n_out; ++s)
          if (m_.out(go, s) == yv) {
            slot = s;
            break;
          }
        if (slot < 0 || m_.in(uy, slot) != outer_carries[j]) {
          passthrough = false;
          break;
        }
      }
      if (passthrough) {
        *gate_if_out = gif;
        *untaken_arm_out = u;
        prefix_out->assign(reg.ops.begin(), reg.ops.end() - 2);
        return true;
      }
    }
    return false;
  }

  const InnerForPlan& analyze_inner_for(OpId oi) {
    auto it = inner_plans_.find(oi.v);
    if (it != inner_plans_.end()) return it->second;
    InnerForPlan& p = inner_plans_[oi.v];
    p.analyzed = true;
    const Op o = m_.op(oi);
    if (o.kind != OpKind::For || (o.law & kForReverse) || o.n_regions != 1 ||
        op_tree_has_dyn(m_, o, reg_dyn_))
      return p;
    const RegionId body_r = o.region_id(0);
    const Region& body = m_.region(body_r);
    if (body.args.empty()) return p;
    const std::optional<Op> by = yield_of(m_, body);
    const size_t k = body.args.size() - 1;
    if (!by || (size_t)o.n_in != k + 2 || (size_t)o.n_out != k ||
        (size_t)by->n_in != k)
      return p;

    vector<ValueId> carries(body.args.begin() + 1, body.args.end());
    std::unordered_map<uint32_t, ValueId> passthrough_init;
    std::unordered_map<uint32_t, uint8_t> dep;
    std::unordered_map<uint32_t, OpId> def_op;
    dep[body.args[0].v] = kDepIV;
    for (size_t j = 0; j < k; ++j) {
      const bool changed = m_.in(*by, (int)j) != carries[j];
      dep[carries[j].v] = changed ? kDepCarry : kDepExt;
      if (!changed) passthrough_init[carries[j].v] = m_.in(o, 2 + (int)j);
    }
    const auto dep_of = [&](ValueId v) -> uint8_t {
      auto dit = dep.find(v.v);
      if (dit != dep.end()) return dit->second;
      if (v.v < is_const_val_.size() && is_const_val_[v.v]) return 0;
      return kDepExt;
    };
    const auto is_defined_in_body = [&](ValueId v) -> bool {
      return dep.find(v.v) != dep.end();
    };
    // Structural dependency walk over body (descending into pure Ifs;
    // conservatively marking any nested For/While outputs as all-dependent).
    std::function<void(RegionId)> walk_deps = [&](RegionId r) {
      for (OpId x : m_.region(r).ops) {
        const Op xo = m_.op(x);
        if (xo.kind == OpKind::Yield) continue;
        for (int j = 0; j < xo.n_out; ++j) def_op[m_.out(xo, j).v] = x;
        if (class_[x.v] == kConst) {
          dep[m_.out(xo, 0).v] = 0;
          continue;
        }
        if (xo.kind == OpKind::If && xo.n_regions == 2) {
          walk_deps(xo.region_id(0));
          walk_deps(xo.region_id(1));
          const uint8_t cd = dep_of(m_.in(xo, 0));
          const auto y0 = yield_of(m_, m_.region(xo, 0));
          const auto y1 = yield_of(m_, m_.region(xo, 1));
          for (int j = 0; j < xo.n_out; ++j) {
            uint8_t d = cd;
            if (y0 && j < y0->n_in) d |= dep_of(m_.in(*y0, j));
            if (y1 && j < y1->n_in) d |= dep_of(m_.in(*y1, j));
            dep[m_.out(xo, j).v] = d;
          }
          continue;
        }
        if (is_loop(xo.kind) || xo.n_regions > 0) {
          const uint8_t all_d = kDepIV | kDepCarry | kDepExt;
          for (int j = 0; j < xo.n_out; ++j) dep[m_.out(xo, j).v] = all_d;
          for (int r_i = 0; r_i < xo.n_regions; ++r_i) {
            for (ValueId a : m_.region(xo, r_i).args) dep[a.v] = all_d;
            walk_deps(xo.region_id(r_i));
          }
          continue;
        }
        uint8_t d = 0;
        for (int j = 0; j < xo.n_in; ++j) d |= dep_of(m_.in(xo, j));
        for (int j = 0; j < xo.n_out; ++j) dep[m_.out(xo, j).v] = d;
      }
    };
    walk_deps(body_r);

    // Helper: collect external seeds (values defined outside body, plus
    // pass-through carries mapped from their loop init values) read by `ops`.
    const auto collect_ext_seeds = [&](const vector<OpId>& ops,
                                       const vector<ValueId>& extra_vals,
                                       vector<ExtSeed>* seeds) {
      std::unordered_set<uint32_t> seen_dst;
      const auto add_val = [&](ValueId v) {
        if (v.v < is_const_val_.size() && is_const_val_[v.v]) return;
        auto pit = passthrough_init.find(v.v);
        if (pit != passthrough_init.end()) {
          if (seen_dst.insert(v.v).second)
            seeds->push_back(ExtSeed{pit->second, v});
          return;
        }
        if (!is_defined_in_body(v)) {
          if (seen_dst.insert(v.v).second) seeds->push_back(ExtSeed{v, v});
        }
      };
      std::function<void(OpId)> scan_op = [&](OpId x) {
        const Op xo = m_.op(x);
        for (int j = 0; j < xo.n_in; ++j) add_val(m_.in(xo, j));
        for (int r_i = 0; r_i < xo.n_regions; ++r_i)
          for (OpId sub : m_.region(xo, r_i).ops) scan_op(sub);
      };
      for (OpId x : ops) scan_op(x);
      for (ValueId v : extra_vals) add_val(v);
    };

    // 1. Check Fixed-Point Early Exit at top level of `body`.
    RegionId gate_r = body_r;
    vector<ValueId> cur_carries = carries;
    OpId fp_if{};
    int fp_untaken = 1;
    vector<OpId> fp_prefix;
    if (is_passthrough_gate(body_r, cur_carries, &fp_if, &fp_untaken,
                            &fp_prefix)) {
      bool prefix_ok = true;
      for (OpId x : fp_prefix)
        if (!is_pure_nothrow_leaf(x)) {
          prefix_ok = false;
          break;
        }
      const ValueId fpc = m_.in(m_.op(fp_if), 0);
      if (prefix_ok && len(m_, fpc) == 1 && data_stage(fpc) &&
          (dep_of(fpc) & kDepIV) == 0) {
        p.has_fp_exit = true;
        p.fp_cond = fpc;
        p.fp_untaken = fp_untaken;
        p.fp_prefix = std::move(fp_prefix);
        p.fp_skipped_ops =
            std::max<int64_t>(1, (int64_t)p.fp_prefix.size() + 1);
        collect_ext_seeds(p.fp_prefix, {p.fp_cond}, &p.fp_ext_seeds);
        const Op fpo = m_.op(fp_if);
        cur_carries = ins_of(m_, *yield_of(m_, m_.region(fpo, fp_untaken)));
        gate_r = fpo.region_id(1 - fp_untaken);
      }
    }

    // 2. Peel ordered short-circuit gating If stages from `gate_r` (preserving
    // exact short-circuit order for Stan's `a && b` lowering and nested Ifs).
    vector<GuardStage> stages;
    RegionId cur_r = gate_r;
    for (int depth_peel = 0; depth_peel < 4; ++depth_peel) {
      OpId g_if{};
      int g_untaken = 1;
      vector<OpId> g_prefix;
      if (!is_passthrough_gate(cur_r, cur_carries, &g_if, &g_untaken,
                               &g_prefix))
        break;
      if (g_untaken != 1) break;
      // Unpack trailing short-circuit `If(lhs) { ...; Yield(rhs) } else { 0 }`,
      // stripping truthiness-preserving `Cmp::Ne(x, 0)` / `Cast(I1 -> I32)`
      // wrappers that Stan emits around boolean expressions.
      const auto is_const_zero = [&](ValueId v) -> bool {
        double z = 1.0;
        return v.v < is_const_val_.size() && is_const_val_[v.v] &&
               known_scalar(v, &z) && z == 0.0;
      };
      const auto unwrap_bool_tail = [&](vector<OpId>& ops, ValueId& cond) {
        while (!ops.empty()) {
          if (class_[ops.back().v] == kConst) {
            ops.pop_back();
            continue;
          }
          const Op last = m_.op(ops.back());
          if (last.n_out != 1 || m_.out(last, 0) != cond) break;
          if (last.kind == OpKind::Cmp && (CmpOp)last.sub == CmpOp::Ne &&
              last.n_in == 2) {
            const ValueId a = m_.in(last, 0), b = m_.in(last, 1);
            if (is_const_zero(b) &&
                (m_.type(a).elem == Elem::I32 || m_.type(a).elem == Elem::I1)) {
              cond = a;
              ops.pop_back();
              continue;
            }
            if (is_const_zero(a) &&
                (m_.type(b).elem == Elem::I32 || m_.type(b).elem == Elem::I1)) {
              cond = b;
              ops.pop_back();
              continue;
            }
          }
          if (last.kind == OpKind::Cast && (CastOp)last.sub == CastOp::ToI32 &&
              last.n_in == 1 && m_.type(m_.in(last, 0)).elem == Elem::I1) {
            cond = m_.in(last, 0);
            ops.pop_back();
            continue;
          }
          break;
        }
      };
      vector<OpId> cur_ops = std::move(g_prefix);
      ValueId cur_cond = m_.in(m_.op(g_if), 0);
      bool stages_ok = true;
      for (int unpack = 0; unpack < 8; ++unpack) {
        unwrap_bool_tail(cur_ops, cur_cond);
        if (!cur_ops.empty()) {
          const OpId last_oi = cur_ops.back();
          const Op last_o = m_.op(last_oi);
          if (last_o.kind == OpKind::If && last_o.n_regions == 2 &&
              last_o.n_out == 1 && m_.out(last_o, 0) == cur_cond) {
            const Region& er = m_.region(last_o, 1);
            const auto ey = yield_of(m_, er);
            bool else_const_zero = ey && ey->n_in == 1;
            for (size_t i = 0; else_const_zero && i + 1 < er.ops.size(); ++i)
              if (class_[er.ops[i].v] != kConst) else_const_zero = false;
            if (else_const_zero) else_const_zero = is_const_zero(m_.in(*ey, 0));
            const Region& tr = m_.region(last_o, 0);
            const auto ty = yield_of(m_, tr);
            if (else_const_zero && ty && ty->n_in == 1) {
              GuardStage st;
              st.ops.assign(cur_ops.begin(), cur_ops.end() - 1);
              st.cond = m_.in(last_o, 0);
              stages.push_back(std::move(st));
              cur_ops.assign(tr.ops.begin(), tr.ops.end() - 1);
              cur_cond = m_.in(*ty, 0);
              continue;
            }
          }
        }
        GuardStage st;
        st.ops = std::move(cur_ops);
        st.cond = cur_cond;
        stages.push_back(std::move(st));
        break;
      }
      if (!stages_ok) break;
      const Op go = m_.op(g_if);
      cur_carries = ins_of(m_, *yield_of(m_, m_.region(go, g_untaken)));
      cur_r = go.region_id(0);
    }

    if (stages.empty()) return p;

    // Recursive free-read and dependency summaries for any op `x` (including
    // nested If arms and unused-result checks like CheckIndex inside them).
    const auto collect_op_subtree_info = [&](OpId root, uint8_t* dep_out,
                                             vector<ValueId>* free_reads_out) {
      std::unordered_set<uint32_t> local_defs;
      std::unordered_set<uint32_t> seen_reads;
      uint8_t d = 0;
      std::function<void(OpId)> mark_defs = [&](OpId oi_sub) {
        const Op so = m_.op(oi_sub);
        for (int r_i = 0; r_i < so.n_regions; ++r_i) {
          for (ValueId a : m_.region(so, r_i).args) local_defs.insert(a.v);
          for (OpId sub : m_.region(so, r_i).ops) {
            const Op subo = m_.op(sub);
            for (int j = 0; j < subo.n_out; ++j)
              local_defs.insert(m_.out(subo, j).v);
            mark_defs(sub);
          }
        }
      };
      mark_defs(root);
      std::function<void(OpId)> scan = [&](OpId oi_sub) {
        const Op so = m_.op(oi_sub);
        for (int j = 0; j < so.n_in; ++j) {
          const ValueId v = m_.in(so, j);
          if (local_defs.count(v.v)) continue;
          d |= dep_of(v);
          if (free_reads_out && seen_reads.insert(v.v).second)
            free_reads_out->push_back(v);
        }
        for (int j = 0; j < so.n_out; ++j) d |= dep_of(m_.out(so, j));
        for (int r_i = 0; r_i < so.n_regions; ++r_i)
          for (OpId sub : m_.region(so, r_i).ops) scan(sub);
      };
      scan(root);
      *dep_out = d;
    };

    // Validate peeled stages (pure data, zero changed-carry dependence
    // including inside nested If arms) and find the first equi-join
    // Cmp::Eq(k_in, k_out) stage if any.
    for (size_t si = 0; si < stages.size(); ++si) {
      const GuardStage& st = stages[si];
      if (len(m_, st.cond) != 1 || !data_stage(st.cond) ||
          (dep_of(st.cond) & kDepCarry) != 0)
        break;
      bool ops_ok = true;
      for (OpId x : st.ops) {
        if (!is_pure_data_expr(x)) {
          ops_ok = false;
          break;
        }
        uint8_t d_sub = 0;
        collect_op_subtree_info(x, &d_sub, nullptr);
        if (d_sub & kDepCarry) {
          ops_ok = false;
          break;
        }
      }
      if (!ops_ok) break;

      // Check if st.cond is Cmp::Eq(k_in, k_out) on validated scalar I32/F64.
      bool matched_join = false;
      auto dit = def_op.find(st.cond.v);
      if (dit != def_op.end()) {
        const OpId cmp_oi = dit->second;
        const Op cmp_o = m_.op(cmp_oi);
        if (cmp_o.kind == OpKind::Cmp && (CmpOp)cmp_o.sub == CmpOp::Eq &&
            cmp_o.n_in == 2 && !st.ops.empty() && st.ops.back() == cmp_oi) {
          const ValueId a = m_.in(cmp_o, 0), b = m_.in(cmp_o, 1);
          const Type ta = m_.type(a), tb = m_.type(b);
          const bool scalar_ok =
              ta.elem == tb.elem &&
              (ta.elem == Elem::I32 || ta.elem == Elem::F64) &&
              len(m_, a) == 1 && len(m_, b) == 1;
          const uint8_t da = dep_of(a), db = dep_of(b);
          const bool a_in = (da & kDepIV) != 0 && (da & kDepCarry) == 0 &&
                            (db & (kDepIV | kDepCarry)) == 0;
          const bool b_in = (db & kDepIV) != 0 && (db & kDepCarry) == 0 &&
                            (da & (kDepIV | kDepCarry)) == 0;
          if (scalar_ok && (a_in || b_in)) {
            const ValueId kin = a_in ? a : b;
            const ValueId kout = a_in ? b : a;
            vector<OpId> in_ops, out_ops;
            std::unordered_set<uint32_t> out_defs;
            bool split_ok = true;
            for (size_t oi_i = 0; oi_i + 1 < st.ops.size(); ++oi_i) {
              const OpId x = st.ops[oi_i];
              if (class_[x.v] == kConst) {
                in_ops.push_back(x);
                out_ops.push_back(x);
                continue;
              }
              const Op xo = m_.op(x);
              uint8_t d_op = 0;
              vector<ValueId> free_reads;
              collect_op_subtree_info(x, &d_op, &free_reads);
              if (d_op & kDepCarry) {
                split_ok = false;
                break;
              }
              if (d_op & kDepIV) {
                // Ensure in_ops (including nested If free reads) does not read
                // any non-const value defined in out_ops.
                for (ValueId rv : free_reads)
                  if (out_defs.count(rv.v)) split_ok = false;
                in_ops.push_back(x);
              } else {
                // Ensure out_ops (including nested If free reads) is
                // self-contained (reads only consts, out_defs, pass-through
                // carries, or values outside body).
                for (ValueId rv : free_reads) {
                  if (rv.v < is_const_val_.size() && is_const_val_[rv.v])
                    continue;
                  if (is_defined_in_body(rv) && !out_defs.count(rv.v) &&
                      !passthrough_init.count(rv.v))
                    split_ok = false;
                }
                for (int j = 0; j < xo.n_out; ++j)
                  out_defs.insert(m_.out(xo, j).v);
                out_ops.push_back(x);
              }
            }
            if (split_ok &&
                !(kout.v < is_const_val_.size() && is_const_val_[kout.v]) &&
                is_defined_in_body(kout) && !out_defs.count(kout.v) &&
                !passthrough_init.count(kout.v))
              split_ok = false;
            if (split_ok) {
              p.has_index = true;
              p.has_join = true;
              p.join_stage_idx = p.filter_stages.size();
              p.k_in = kin;
              p.k_out = kout;
              p.in_ops = std::move(in_ops);
              p.out_ops = std::move(out_ops);
              matched_join = true;
            }
          }
        }
      }
      if (matched_join) break;
      p.filter_stages.push_back(st);
    }

    if (!p.has_join && !p.filter_stages.empty()) {
      // Filter-only index is useful only when at least one filter stage depends
      // on the inner IV.
      for (const GuardStage& st : p.filter_stages)
        if (dep_of(st.cond) & kDepIV) {
          p.has_index = true;
          break;
        }
    }
    if (!p.has_index) return p;

    // Collect external seeds for index construction and per-outer-trip k_out.
    vector<OpId> idx_ops;
    vector<ValueId> idx_extra;
    for (const GuardStage& st : p.filter_stages) {
      idx_ops.insert(idx_ops.end(), st.ops.begin(), st.ops.end());
      idx_extra.push_back(st.cond);
    }
    if (p.has_join) {
      idx_ops.insert(idx_ops.end(), p.in_ops.begin(), p.in_ops.end());
      idx_extra.push_back(p.k_in);
    }
    collect_ext_seeds(idx_ops, idx_extra, &p.index_ext_seeds);
    if (p.has_join) collect_ext_seeds(p.out_ops, {p.k_out}, &p.out_ext_seeds);

    // Conservative lower bound on ops unconditionally executed per skipped trip
    // (never overcrediting short-circuited stages).
    int64_t min_ops = p.has_fp_exit ? (int64_t)p.fp_prefix.size() + 1 : 0;
    if (!p.filter_stages.empty())
      min_ops += (int64_t)p.filter_stages[0].ops.size() + 1;
    else if (p.has_join)
      min_ops += (int64_t)p.in_ops.size() + (int64_t)p.out_ops.size() + 2;
    p.min_skipped_ops = std::max<int64_t>(1, min_ops);
    return p;
  }

  // Runs a sequence of pure data ops in active ScratchGuard, charging actual
  // work to `visits_`/`limit_`. Returns true on success; sets Fail::Stop if
  // budget ran out, or leaves fail_ == None if an op threw (so caller falls
  // back cleanly to standard unindexed op_for).
  bool run_scratch_ops(const vector<OpId>& ops) {
    for (OpId x : ops) {
      const Op xo = m_.op(x);
      if (class_[x.v] == kConst) {
        const ValueId out = m_.out(xo, 0);
        if (!ev_->has_prefilled(out) && !ev_->run_one(x)) return false;
        continue;
      }
      if (xo.kind == OpKind::If) {
        int64_t left = limit_ - visits_;
        const int64_t before = left;
        const bool ran = ev_->run_counted(x, &left);
        visits_ += before - left;
        if (!ran) {
          if (left <= 0) return fail(Fail::Stop);
          return false;
        }
        continue;
      }
      if (++visits_ > limit_) return fail(Fail::Stop);
      if (!ev_->run_one(x)) return false;
    }
    return true;
  }

  // Builds activation+bounds+scalar-ext cache key for `plan`. Returns false if
  // any external input is unknown or is a mutable non-scalar container within
  // the current recording attempt.
  bool build_index_cache_key(OpId oi, double lo, double hi,
                             const InnerForPlan& plan,
                             vector<uint64_t>* key) const {
    key->clear();
    key->reserve(3 + plan.index_ext_seeds.size());
    key->push_back(oi.v);
    key->push_back(bits_of(lo));
    key->push_back(bits_of(hi));
    for (const ExtSeed& s : plan.index_ext_seeds) {
      if (bind_[s.src.v] != kKnown) return false;
      const bool immutable =
          (s.src.v < is_const_val_.size() && is_const_val_[s.src.v]) ||
          stamp_[s.src.v] != epoch_;
      if (immutable) continue;
      if (len(m_, s.src) != 1) return false;
      key->push_back(bits_of(ev_->value(s.src)[0]));
    }
    return true;
  }

  // Looks up or builds the InnerScanIndex for `(oi, lo, hi, key)` in isolated
  // scratch storage. Returns nullptr if unindexable/cache-full/threw (caller
  // falls back to standard op_for), or sets Fail::Stop on budget exhaustion.
  const InnerScanIndex* get_or_build_inner_index(OpId oi, double lo, double hi,
                                                 const InnerForPlan& plan,
                                                 const vector<uint64_t>& key) {
    auto it = index_cache_.find(key);
    if (it != index_cache_.end())
      return it->second.failed ? nullptr : &it->second;
    if (index_cache_.size() >= kMaxCachedIndices) return nullptr;
    InnerScanIndex& idx = index_cache_[key];
    const Op o = m_.op(oi);
    const ValueId iv = m_.region(o, 0).args[0];
    FoldEvaluator::ScratchGuard guard(*ev_, scratch_vals_);
    for (const ExtSeed& s : plan.index_ext_seeds)
      guard.copy_from_main_to(s.src, s.dst);
    for (double t = lo; t <= hi; t += 1.0) {
      if (++visits_ > limit_) {
        idx.failed = true;
        fail(Fail::Stop);
        return nullptr;
      }
      ev_->set(iv, &t);
      bool passed = true;
      for (const GuardStage& st : plan.filter_stages) {
        if (!run_scratch_ops(st.ops)) {
          idx.failed = true;
          return nullptr;
        }
        if (ev_->value(st.cond)[0] == 0.0) {
          passed = false;
          break;
        }
      }
      if (!passed) continue;
      ++idx.n_filter_pass;
      if (plan.has_join) {
        if (!run_scratch_ops(plan.in_ops)) {
          idx.failed = true;
          return nullptr;
        }
        const double kv = ev_->value(plan.k_in)[0];
        if (std::isnan(kv)) continue;
        if (++total_index_entries_ > kMaxIndexEntries) {
          idx.failed = true;
          idx.hash_index.clear();
          return nullptr;
        }
        idx.hash_index[canonical_key_bits(kv)].push_back((int32_t)t);
      } else {
        if (++total_index_entries_ > kMaxIndexEntries) {
          idx.failed = true;
          idx.filtered_trips.clear();
          return nullptr;
        }
        idx.filtered_trips.push_back((int32_t)t);
      }
    }
    return &idx;
  }

  // Attempts indexed execution of nested inner For loop `oi` (depth > 0).
  // Returns: 1 = executed completely (outs bound), 0 = fallback to standard
  // op_for, -1 = hard failure (fail_ set).
  int try_indexed_op_for(OpId oi, int depth, double lo, double hi,
                         const InnerForPlan& plan, vector<ValueId>& cur) {
    if (depth <= 0 || !plan.has_index) return 0;
    if (!is_int_double(lo) || !is_int_double(hi) || !fits_i32((int64_t)lo) ||
        !fits_i32((int64_t)hi))
      return 0;
    const int64_t trips = (int64_t)hi - (int64_t)lo + 1;
    if (trips < kMinIndexedTrips) return 0;

    const Op o = m_.op(oi);
    const Region& body = m_.region(o, 0);
    const size_t k = body.args.size() - 1;
    const bool cut = depth == target_ && arm_ < 0;

    // If a fixed-point early-exit guard exists, check whether it is ALREADY in
    // its untaken state on entry (before trip `lo`): if so, 0 trips execute.
    if (plan.has_fp_exit) {
      for (const ExtSeed& s : plan.fp_ext_seeds)
        if (bind_[s.src.v] != kKnown) return 0;
      for (size_t j = 0; j < k; ++j)
        if (bind_[cur[j].v] == kUnbound) return 0;
      // Check every carry read by fp_prefix / fp_cond is known.
      bool fp_ready = true;
      {
        FoldEvaluator::ScratchGuard guard(*ev_, scratch_vals_);
        for (const ExtSeed& s : plan.fp_ext_seeds)
          guard.copy_from_main_to(s.src, s.dst);
        for (size_t j = 0; j < k; ++j) {
          if (bind_[cur[j].v] == kKnown)
            guard.copy_from_main_to(cur[j], body.args[j + 1]);
        }
        // Only run fp_prefix if all operands are known (any carry read must be
        // known); check statically via bind_.
        for (OpId x : plan.fp_prefix) {
          const Op xo = m_.op(x);
          for (int j = 0; j < xo.n_in; ++j) {
            const ValueId v = m_.in(xo, j);
            for (size_t c_i = 0; c_i < k; ++c_i)
              if (v == body.args[c_i + 1] && bind_[cur[c_i].v] != kKnown)
                fp_ready = false;
          }
        }
        for (size_t c_i = 0; c_i < k; ++c_i)
          if (plan.fp_cond == body.args[c_i + 1] && bind_[cur[c_i].v] != kKnown)
            fp_ready = false;
        if (fp_ready) {
          if (!run_scratch_ops(plan.fp_prefix))
            return fail_ == Fail::Stop ? -1 : 0;
          const double fpc = ev_->value(plan.fp_cond)[0];
          const bool untaken = (plan.fp_untaken == 1 && fpc == 0.0) ||
                               (plan.fp_untaken == 0 && fpc != 0.0);
          if (untaken) {
            resolved_ += trips;
            whole_ops_ += trips * plan.fp_skipped_ops;
            return bind_outs(o, cur) ? 1 : -1;
          }
        }
      }
      if (!fp_ready) return 0;
    }

    vector<uint64_t> cache_key;
    if (!build_index_cache_key(oi, lo, hi, plan, &cache_key)) return 0;
    const InnerScanIndex* idx =
        get_or_build_inner_index(oi, lo, hi, plan, cache_key);
    if (!idx) return fail_ == Fail::Stop ? -1 : 0;

    static const vector<int32_t> kEmptyTrips;
    const vector<int32_t>* matches = &kEmptyTrips;
    if (plan.has_join) {
      // Exact short-circuit throw preservation: if prior filter stages exist
      // and zero trips passed them, out_ops never executes in the original
      // program; otherwise evaluate out_ops once in isolated scratch (falling
      // back to standard op_for if it throws).
      if (plan.join_stage_idx == 0 || idx->n_filter_pass > 0) {
        for (const ExtSeed& s : plan.out_ext_seeds)
          if (bind_[s.src.v] != kKnown) return 0;
        double q = 0.0;
        {
          FoldEvaluator::ScratchGuard guard(*ev_, scratch_vals_);
          for (const ExtSeed& s : plan.out_ext_seeds)
            guard.copy_from_main_to(s.src, s.dst);
          if (!run_scratch_ops(plan.out_ops))
            return fail_ == Fail::Stop ? -1 : 0;
          q = ev_->value(plan.k_out)[0];
        }
        if (!std::isnan(q)) {
          auto hit = idx->hash_index.find(canonical_key_bits(q));
          if (hit != idx->hash_index.end()) matches = &hit->second;
        }
      }
    } else {
      matches = &idx->filtered_trips;
    }

    if (++visits_ > limit_) {
      fail(Fail::Stop);
      return -1;
    }

    int64_t executed = 0;
    for (int32_t ti : *matches) {
      if (visits_ > --limit_) {
        fail(Fail::Stop);
        return -1;
      }
      double t = (double)ti;
      if (!bind_all(body.args.data() + 1, k, cur)) return -1;
      ev_->set(body.args[0], &t);
      set_known(body.args[0]);
      if (cut && !begin_block(body)) return -1;
      std::optional<Op> y;
      if (!region(o.region_id(0), depth + 1, &y)) return -1;
      if (!y || (size_t)y->n_in != k) {
        fail(Fail::Stop);
        return -1;
      }
      if (cut && !end_block(body, *y)) return -1;
      for (size_t j = 0; j < k; ++j) cur[j] = m_.in(*y, (int)j);
      ++executed;
      double fpc = 0;
      if (plan.has_fp_exit && known_scalar(plan.fp_cond, &fpc) &&
          ((plan.fp_untaken == 1 && fpc == 0.0) ||
           (plan.fp_untaken == 0 && fpc != 0.0)))
        break;
    }

    const int64_t skipped = trips - executed;
    if (skipped > 0) {
      resolved_ += skipped;
      // If a fixed-point gate exists and at least one match ran, subsequent
      // trips may have been skipped by the fixed-point prefix alone (without
      // running the inner filter/join); conservatively credit fp_skipped_ops.
      const int64_t per_skipped =
          (plan.has_fp_exit && executed > 0)
              ? std::min(plan.min_skipped_ops, plan.fp_skipped_ops)
              : plan.min_skipped_ops;
      whole_ops_ += skipped * per_skipped;
    }
    return bind_outs(o, cur) ? 1 : -1;
  }

  bool op_for(OpId oi, int depth) {
    const Op o = m_.op(oi);
    if ((o.law & kForReverse) || o.n_regions != 1) return fail(Fail::Stop);
    double lo = 0, hi = 0;
    if (!known_scalar(m_.in(o, 0), &lo) || !known_scalar(m_.in(o, 1), &hi))
      return block_ >= 0 ? opaque(oi) : fail();
    if (known_whole(oi)) return run_known(oi);
    if (arm_ >= 0) return opaque(oi);
    if (depth > 0 && vector_loop(oi))
      return depth > target_ && block_ >= 0 ? opaque(oi) : fail();
    if (depth > target_ && block_ < 0) return fail();
    const Region& body = m_.region(o, 0);
    const size_t k = body.args.size() - 1;
    if ((size_t)o.n_in != k + 2 || (size_t)o.n_out != k)
      return fail(Fail::Stop);
    vector<ValueId> cur(&m_.operands[o.first_in + 2],
                        &m_.operands[o.first_in + 2] + k);
    const InnerForPlan& ip = analyze_inner_for(oi);
    if (depth > 0 && ip.has_index) {
      const int rc = try_indexed_op_for(oi, depth, lo, hi, ip, cur);
      if (rc > 0) return true;
      if (rc < 0) return false;
    }
    const bool cut = depth == target_ && arm_ < 0;
    for (double t = lo; t <= hi; t += 1.0) {
      // Two trips that resolve nothing, or record more than half of what
      // they visit, show a table loop that does not pay: stop rather than
      // record the rest.
      if (depth == 0 && t > lo + 1 && !data_carried_ &&
          (!resolved_ || 2 * recorded_ > visits_ + whole_ops_))
        return fail(Fail::Stop);
      // Each trip costs a visit, one with an empty body too.
      if (visits_ > --limit_) return fail(Fail::Stop);
      if (!bind_all(body.args.data() + 1, k, cur)) return false;
      ev_->set(body.args[0], &t);
      set_known(body.args[0]);
      if (cut && !begin_block(body)) return false;
      std::optional<Op> y;
      if (!region(o.region_id(0), depth + 1, &y)) return false;
      if (!y || (size_t)y->n_in != k) return fail(Fail::Stop);
      if (cut && !end_block(body, *y)) return false;
      for (size_t j = 0; j < k; ++j) cur[j] = m_.in(*y, (int)j);
      double fpc = 0;
      if (ip.has_fp_exit && known_scalar(ip.fp_cond, &fpc) &&
          ((ip.fp_untaken == 1 && fpc == 0.0) ||
           (ip.fp_untaken == 0 && fpc != 0.0))) {
        const int64_t rem = (int64_t)hi - (int64_t)t;
        if (rem > 0) {
          resolved_ += rem;
          whole_ops_ += rem * ip.fp_skipped_ops;
        }
        break;
      }
    }
    return bind_outs(o, cur);
  }

  bool op_while(OpId oi, int depth) {
    const Op o = m_.op(oi);
    const Region& before = m_.region(o, 0);
    const Region& after = m_.region(o, 1);
    vector<ValueId> cur = ins_of(m_, o), from;
    if (o.n_regions != 2 || cur.size() != before.args.size())
      return fail(Fail::Stop);
    for (;;) {
      if (!bind_all(before.args, cur)) return false;
      std::optional<Op> yb;
      if (!region(o.region_id(0), depth, &yb)) return false;
      double c = 0;
      if (!yb || yb->n_in != o.n_out + 1 ||
          (size_t)yb->n_in != after.args.size() + 1)
        return fail(Fail::Stop);
      if (!known_scalar(m_.in(*yb, 0), &c)) {
        unknown_cond_ = soft_;
        return fail();
      }
      from.clear();
      for (int j = 1; j < yb->n_in; ++j) from.push_back(m_.in(*yb, j));
      if (c == 0.0) return bind_outs(o, from);
      if (!bind_all(after.args, from)) return false;
      std::optional<Op> ya;
      if (!region(o.region_id(1), depth, &ya)) return false;
      if (!ya || (size_t)ya->n_in != cur.size()) return fail(Fail::Stop);
      for (size_t j = 0; j < cur.size(); ++j) cur[j] = m_.in(*ya, (int)j);
    }
  }

  // Appends op `oi` to the current block with the operands `vals` reads;
  // returns its index, or -1.
  int32_t add_inst(OpId oi, const ValueId* vals, uint32_t n_vals, bool opaque) {
    rec_depth_ = std::min(rec_depth_, depth_);
    const Op o = m_.op(oi);
    cur_.weight += opaque ? weight(oi) : 1 + out_len(o);
    if (block_ < 0 || cur_.weight > max_body_) {
      fail();
      return -1;
    }
    // Built in place: a copy assembled field by field and then moved as a
    // whole stalls store forwarding on x86-64.
    const uint32_t in_at = (uint32_t)cur_.ins.size();
    cur_.ins.resize(in_at + n_vals);
    for (uint32_t j = 0; j < n_vals; ++j)
      if (!read(vals[j], &cur_.ins[in_at + j])) return -1;
    cur_.insts.push_back(RecInst{oi,
                                 arm_ < 0 ? -1 : arm_ / 2,
                                 (uint8_t)(arm_ < 0 ? 0 : arm_ % 2),
                                 opaque,
                                 in_at,
                                 n_vals,
                                 {0, 0}});
    ++recorded_;
    const int32_t at = (int32_t)cur_.insts.size() - 1;
    local_syms(o, at);
    return at;
  }

  // Binds the results of op `o`, recorded as instance `at` of the current
  // block.
  void local_syms(const Op& o, int32_t at) {
    for (int j = 0; j < o.n_out; ++j) {
      Sym& s = syms_.emplace_back();
      s.block = block_;
      s.inst = at;
      s.out = j;
      set_bind(m_.out(o, j), (int32_t)syms_.size() - 1);
    }
  }

  int32_t instance(OpId oi) {
    const Op o = m_.op(oi);
    const uint32_t n = o.kind == OpKind::If ? 1u : (uint32_t)o.n_in;
    return add_inst(oi, n ? &m_.operands[o.first_in] : nullptr, n, false);
  }

  // A control op copied whole: its ops run as they did, so they count on
  // both sides of accept's comparison, by weight (their values' elements
  // measure their work), though the recording does not visit them.
  bool opaque(OpId oi) {
    const vector<ValueId>& r = reads(oi);
    if (add_inst(oi, r.data(), (uint32_t)r.size(), true) < 0) return false;
    cur_.inner += weight(oi);
    return true;
  }

  // Speculatively evaluates both arms of `If` `oi` in isolated scratch storage
  // before emitting any RecInst, returning true iff both arms are pure,
  // non-throwing, and yield known values for every output. Never mutates
  // `ev_`, `cur_`, `syms_`, `plan_`, or `rec_depth_`.
  bool try_eval_pure_if(OpId oi, vector<vector<double>>* y0,
                        vector<vector<double>>* y1, int64_t* ops_counted) {
    const Op o = m_.op(oi);
    if (o.kind != OpKind::If || o.n_regions != 2 ||
        op_tree_has_dyn(m_, o, reg_dyn_) || !whole_structure(oi))
      return false;
    FoldEvaluator::ScratchGuard guard(*ev_, scratch_vals_);
    scratch_known_.clear();
    const auto seed = [&](ValueId v) -> bool {
      if (scratch_known_.get(v.v) >= 0) return true;
      if (bind_[v.v] != kKnown) return false;
      guard.copy_from_main(v);
      scratch_known_.put(v.v, 1);
      return true;
    };
    std::function<bool(RegionId, int, vector<vector<double>>*)> eval_arm =
        [&](RegionId r, int n_out, vector<vector<double>>* yields) -> bool {
      for (OpId x : m_.region(r).ops) {
        const Op xo = m_.op(x);
        if (xo.kind == OpKind::Yield) {
          if (xo.n_in != n_out) return false;
          yields->resize((size_t)n_out);
          for (int j = 0; j < n_out; ++j) {
            const ValueId yv = m_.in(xo, j);
            if (!seed(yv)) return false;
            (*yields)[(size_t)j] = ev_->copy(yv);
          }
          return true;
        }
        if (class_[x.v] == kConst) {
          const ValueId out = m_.out(xo, 0);
          if (!ev_->has_prefilled(out)) {
            if (!ev_->run_one(x)) return false;
          }
          scratch_known_.put(out.v, 1);
          continue;
        }
        if (class_[x.v] == kLeaf) {
          for (int j = 0; j < xo.n_in; ++j)
            if (!seed(m_.in(xo, j))) return false;
          if (++visits_ > limit_) return fail(Fail::Stop);
          ++(*ops_counted);
          if (!ev_->run_one(x)) return false;
          for (int j = 0; j < xo.n_out; ++j)
            scratch_known_.put(m_.out(xo, j).v, 1);
          continue;
        }
        if (xo.kind == OpKind::If && xo.n_regions == 2) {
          const ValueId cv = m_.in(xo, 0);
          if (len(m_, cv) != 1 || !seed(cv)) return false;
          if (++visits_ > limit_) return fail(Fail::Stop);
          ++(*ops_counted);
          const double c = ev_->value(cv)[0];
          vector<vector<double>> sub_y;
          if (!eval_arm(xo.region_id(c != 0.0 ? 0 : 1), xo.n_out, &sub_y))
            return false;
          for (int j = 0; j < xo.n_out; ++j) {
            const ValueId out = m_.out(xo, j);
            if (!same_shape(
                    m_.type(out),
                    m_.type(m_.in(
                        *yield_of(m_, m_.region(xo, c != 0.0 ? 0 : 1)), j))))
              return false;
            ev_->set(out, sub_y[(size_t)j].data());
            scratch_known_.put(out.v, 1);
          }
          continue;
        }
        if ((xo.kind == OpKind::For || xo.kind == OpKind::While) &&
            whole_structure(x)) {
          for (ValueId rv : reads(x))
            if (!seed(rv)) return false;
          int64_t left = limit_ - visits_;
          const int64_t before = left;
          const bool ran = ev_->run_counted(x, &left);
          const int64_t spent = before - left;
          visits_ += spent;
          *ops_counted += spent;
          if (!ran) {
            if (left <= 0) return fail(Fail::Stop);
            return false;
          }
          for (int j = 0; j < xo.n_out; ++j)
            scratch_known_.put(m_.out(xo, j).v, 1);
          continue;
        }
        return false;
      }
      return false;
    };
    *ops_counted = 0;
    if (!eval_arm(o.region_id(0), o.n_out, y0)) return false;
    if (!eval_arm(o.region_id(1), o.n_out, y1)) return false;
    return true;
  }

  // An If on an unknown condition: both arms, each recorded as it would
  // run. Pure constant-join arms fold before creating any RecInst; an If
  // holding a non-data loop is copied whole.
  bool residual_if(OpId oi, int depth) {
    const Op o = m_.op(oi);
    vector<vector<double>> y0, y1;
    int64_t ops_counted = 0;
    if (try_eval_pure_if(oi, &y0, &y1, &ops_counted)) {
      bool all_equal = true;
      for (int j = 0; j < o.n_out && all_equal; ++j) {
        const ValueId out = m_.out(o, j);
        const int64_t n = len(m_, out);
        if ((int64_t)y0[(size_t)j].size() != n ||
            (int64_t)y1[(size_t)j].size() != n) {
          all_equal = false;
          break;
        }
        for (int64_t e = 0; e < n; ++e)
          if (bits_of(y0[(size_t)j][(size_t)e]) !=
              bits_of(y1[(size_t)j][(size_t)e])) {
            all_equal = false;
            break;
          }
      }
      if (all_equal) {
        for (int j = 0; j < o.n_out; ++j) {
          const ValueId out = m_.out(o, j);
          ev_->set(out, y0[(size_t)j].data());
          set_known(out);
        }
        ++resolved_;
        whole_ops_ += ops_counted;
        return true;
      }
      if (block_ >= 0) {
        const int32_t at = instance(oi);
        if (at < 0) return false;
        for (int b = 0; b < 2; ++b) {
          const auto& yb = (b == 0 ? y0 : y1);
          const uint32_t in_at = (uint32_t)cur_.ins.size();
          cur_.insts[(size_t)at].yield_at[b] = in_at;
          cur_.ins.resize(in_at + (uint32_t)o.n_out);
          for (int j = 0; j < o.n_out; ++j) {
            RecIn& in = cur_.ins[in_at + (uint32_t)j];
            in.v = m_.out(o, j);
            in.kind = RecIn::Known;
            in.a = n_known_++;
            plan_.known.push_back(known_value_raw(
                yb[(size_t)j].data(), (int64_t)yb[(size_t)j].size()));
          }
        }
        ++resolved_;
        whole_ops_ += ops_counted;
        return true;
      }
    }
    if (fail_ == Fail::Stop) return false;

    int32_t loops = loops_in_.get(oi.v);
    if (loops < 0) {
      loops = 0;
      walk_op_regions(m_, o, [&](OpId x, RegionId) {
        loops = loops || (is_loop(m_.op(x).kind) && !whole_structure(x));
      });
      loops_in_.put(oi.v, loops);
    }
    if (loops) return opaque(oi);
    const int32_t at = instance(oi);
    if (at < 0) return false;
    // Its outputs are defined after its arms.
    for (int b = 0; b < 2; ++b) {
      const int32_t saved = arm_;
      arm_ = at * 2 + b;
      std::optional<Op> y;
      const bool ok = region(o.region_id(b), depth, &y);
      arm_ = saved;
      if (!ok) return false;
      if (o.n_out > 0 && (!y || y->n_in != o.n_out)) return fail(Fail::Stop);
      const uint32_t in_at = (uint32_t)cur_.ins.size();
      cur_.insts[(size_t)at].yield_at[b] = in_at;
      cur_.ins.resize(in_at + (uint32_t)o.n_out);
      for (int j = 0; j < o.n_out; ++j)
        if (!read(m_.in(*y, j), &cur_.ins[in_at + (uint32_t)j])) return false;
    }
    local_syms(o, at);
    return true;
  }

  // The recorded loop's results: known values, a slot, or a value outside.
  bool results() {
    const Op o = m_.op(plan_.nest);
    for (int j = 0; j < o.n_out; ++j) {
      const ValueId v = m_.out(o, j);
      RecPlan::Result r;
      const int32_t b = bind_[v.v];
      if (b == kKnown) {
        r.is_known = true;
        r.known = ev_->copy(v);
      } else if (b >= 0 && syms_[(size_t)b].block == -1) {
        r.ext = syms_[(size_t)b].ext;
      } else if (b >= 0) {
        for (size_t s = 0; s < slot_cur_.size() && r.slot < 0; ++s)
          if (slot_cur_[s] == b) r.slot = (int32_t)s;
        if (r.slot < 0) return false;
      } else {
        return false;
      }
      plan_.results.push_back(std::move(r));
    }
    return true;
  }

  // ---- the decision and the table loop ----

  // The type of each known column of a shape.
  static vector<ValueId> columns(const RecShape& sh) {
    vector<ValueId> t((size_t)sh.n_known);
    for (const RecIn& in : sh.ins)
      if (in.kind == RecIn::Known) t[(size_t)in.a] = in.v;
    return t;
  }

  // Whether the plan pays: the blocks run at most half the ops that the
  // loop ran, within the code and table limits. Fills cols_ and entries_.
  bool accept() {
    RecPlan& p = plan_;
    const size_t S = p.shapes.size();
    const int64_t N = (int64_t)p.shape.size();
    p.entries.assign(S, {});
    for (int64_t e = 0; e < N; ++e)
      p.entries[(size_t)p.shape[(size_t)e]].push_back((int32_t)e);
    p.cols.assign(S, {});
    int64_t tables = S > 1 ? N * (int64_t)(S - 1) : 0, body = 0, after = 0,
            copies = 0;
    p.ranks = false;
    for (size_t sh = 0; sh < S; ++sh) {
      const RecShape& first = p.shapes[sh];
      const vector<ValueId> type = columns(first);
      const vector<int32_t>& es = p.entries[sh];
      int64_t cost = (int64_t)first.insts.size() + 1;
      body += first.weight;
      copies += first.inner;
      p.cols[sh].resize((size_t)first.n_known);
      for (int32_t j = 0; j < first.n_known; ++j) {
        const auto at = [&](int32_t e) {
          return p.known[p.known_at[(size_t)e] + (size_t)j];
        };
        const double x0 = at(es[0]);
        const uint64_t x0_bits = bits_of(x0);
        bool same = true;
        for (int32_t e : es) same = same && x0_bits == bits_of(at(e));
        Col& c = p.cols[sh][(size_t)j];
        if (same) continue;
        const int64_t L = len(m_, type[(size_t)j]);
        if (L == 1 && m_.type(type[(size_t)j]).elem == Elem::I32 &&
            es.size() > 1) {
          // Affine in the entry number.
          // k * b + a runs in int for each entry k: b, a and k * b at the
          // first and last entries must fit.
          const double slope = (at(es[1]) - x0) / (double)(es[1] - es[0]);
          bool affine = narrow<int32_t>(slope) &&
                        narrow<int32_t>(x0 - slope * (double)es[0]) &&
                        narrow<int32_t>(slope * (double)es.front()) &&
                        narrow<int32_t>(slope * (double)es.back());
          for (int32_t e : es)
            affine = affine && at(e) == x0 + slope * (double)(e - es[0]);
          if (affine) {
            c.kind = Linear;
            c.b = slope;
            c.a = x0 - slope * (double)es[0];
            cost += 2;
            continue;
          }
        }
        c.kind = Table;
        p.ranks = true;
        tables += (int64_t)es.size() * L;
        cost += L > 1 ? 2 : 1;
      }
      after += (int64_t)es.size() * cost;
    }
    // The dispatch: each shape but the last costs a read and a branch.
    p.order.resize(S);
    for (size_t sh = 0; sh < S; ++sh) p.order[sh] = (int32_t)sh;
    std::stable_sort(p.order.begin(), p.order.end(), [&](int32_t x, int32_t y) {
      return p.entries[(size_t)x].size() > p.entries[(size_t)y].size();
    });
    const size_t D = p.order.size();
    // Shapes used once or twice each are an unrolled copy, not a table.
    if (N > 0 && 2 * D > (size_t)N + 1) return false;
    for (size_t pos = 0; pos < D; ++pos)
      after += 2 * (int64_t)std::min(pos + 1, D - 1) *
               (int64_t)p.entries[(size_t)p.order[pos]].size();
    p.ranks = p.ranks && D > 1;
    if (p.ranks) {
      tables += N;
      after += N;
    }
    for (const auto& r : p.results) tables += (int64_t)r.known.size();
    // The recording must resolve control that data decide (a branch or a
    // block that does nothing) or save a function call, and the table loop
    // must run fewer ops than the loop did (copied control ops run as
    // before, so neither side counts them), within the code and table
    // limits; copied control ops may not grow the program. For a loop with
    // a modified data-stage carried container (data_carried_), accept a
    // single-shape table loop that eliminates a data-stage carried slot and
    // exposes a vector table column so slice hoisting can vectorize it.
    bool data_slice_ok = false;
    if (data_carried_ && D == 1 && N >= 2) {
      bool elim_data = false, has_vec_tbl = false;
      for (const auto& sl : p.slots)
        if (!sl.unknown && len(m_, sl.member) > 1) elim_data = true;
      const vector<ValueId> type = columns(p.shapes[0]);
      for (size_t j = 0; j < p.cols[0].size(); ++j)
        if (p.cols[0][j].kind == Table && len(m_, type[j]) > 1)
          has_vec_tbl = true;
      data_slice_ok = elim_data && has_vec_tbl;
    }
    const bool base_reject =
        (!resolved_ && N > 0) || after >= visits_ + whole_ops_;
    if ((!data_slice_ok && base_reject) || body > max_body_ ||
        copies > max_copied_ || tables > cap_)
      return false;
    cap_ -= tables;
    p.reserved_doubles = tables;
    p.speculative = data_slice_ok && base_reject;
    return true;
  }

  // Replaces plan `p`'s loop by the table loop; the results' renames go to
  // `rm`, and the constants to `entry` (the start of the function).
  OpId emit(RecPlan& p, Remap& rm, vector<OpId>& entry) {
    const Op fo = m_.op(p.nest);
    const int64_t N = (int64_t)p.shape.size();
    const auto constant = [&](Type t, const double* x) {
      return emit_const(m_, entry, t, x);
    };
    const Type ti = Type::scalar(Elem::I32);
    vector<int32_t> slot_pos(p.slots.size(), -1);
    vector<ValueId> inits, outs, args;
    for (size_t s = 0; s < p.slots.size(); ++s) {
      if (!p.slots[s].unknown) continue;
      slot_pos[s] = (int32_t)inits.size();
      const Type t = m_.type(p.slots[s].member);
      if (p.slots[s].init.valid()) {
        inits.push_back(p.slots[s].init);
      } else if (!p.slots[s].known.empty()) {
        inits.push_back(constant(t, p.slots[s].known.data()));
      } else {
        // Only read after a block writes it.
        const vector<double> zero((size_t)t.size(), 0.0);
        inits.push_back(constant(t, zero.data()));
      }
      outs.push_back(add_value(m_, t));
      args.push_back(add_value(m_, t));
    }
    const ValueId k = add_value(m_, ti);
    // Whether each entry has each shape but the last, and its rank among
    // the entries of its shape.
    const size_t D = p.order.size();
    vector<ValueId> cond(D);
    for (size_t pos = 0; pos + 1 < D; ++pos) {
      vector<double> x((size_t)N, 0.0);
      for (int32_t e : p.entries[(size_t)p.order[pos]]) x[(size_t)e] = 1.0;
      cond[pos] = constant(vec_type(N, Elem::I1), x.data());
    }
    vector<OpId> loop_ops;
    ValueId rank = k;
    if (p.ranks) {
      vector<double> x((size_t)N, 0.0);
      for (const auto& es : p.entries)
        for (size_t r = 0; r < es.size(); ++r) x[(size_t)es[r]] = (double)r;
      rank =
          emit_val(m_, ti, OpKind::Extract, 0,
                   {constant(vec_type(N, Elem::I32), x.data()), k}, loop_ops);
    }
    std::map<std::pair<size_t, int32_t>, ValueId> col_val;
    const auto column = [&](size_t sh, const RecIn& in, vector<OpId>& ops) {
      const Col& c = p.cols[sh][(size_t)in.a];
      const Type t = m_.type(in.v);
      const int64_t L = t.size();
      const auto value = [&](int32_t e) {
        return p.known[p.known_at[(size_t)e] + (size_t)in.a];
      };
      const auto data = [&](double x) {
        return L == 1 ? vector<double>{x} : big_[(size_t)x];
      };
      const auto key = std::make_pair(sh, in.a);
      if (c.kind == Literal) {
        // Equal literals share one constant.
        const double x = value(p.entries[sh][0]);
        const auto key = type_key(t, (int64_t)bits_of(x));
        auto it = literal_.find(key);
        if (it == literal_.end())
          it = literal_.emplace(key, constant(t, data(x).data())).first;
        return it->second;
      }
      if (c.kind == Linear) {
        ValueId v = k;
        if (c.b != 1.0)
          v = emit_i32_bin(m_, BinaryOp::IMul, v, constant(ti, &c.b), ops);
        if (c.a != 0.0)
          v = emit_i32_bin(m_, BinaryOp::IAdd, v, constant(ti, &c.a), ops);
        if (!same_shape(m_.type(v), t) || m_.type(v).flags != t.flags)
          v = emit_val(m_, t, OpKind::Copy, 0, {v}, ops);
        return v;
      }
      auto it = col_val.find(key);
      if (it == col_val.end()) {
        vector<double> x;
        for (int32_t e : p.entries[sh]) {
          const vector<double> d = data(value(e));
          x.insert(x.end(), d.begin(), d.end());
        }
        it = col_val
                 .emplace(key, constant(Type::vec((int32_t)x.size(), t.elem),
                                        x.data()))
                 .first;
      }
      if (L == 1)
        return emit_val(m_, t, OpKind::Extract, 0, {it->second, rank}, ops);
      const ValueId y = add_value(m_, t);
      // A run of the table at rank * L.
      emit_run_gather(
          m_, it->second, rank, y, L,
          [&](double w) { return constant(ti, &w); }, ops,
          /*copy_flags=*/false);
      return y;
    };
    auto make_if_arms = [&](auto&& build_arm) -> RegionId {
      const RegionId rr{(uint32_t)m_.regions.size()};
      m_.regions.resize(m_.regions.size() + 2);
      for (int b = 0; b < 2; ++b) {
        vector<OpId> arm_ops;
        const vector<ValueId> yv = build_arm(b, arm_ops);
        arm_ops.push_back(add_op(m_, OpKind::Yield, 0, yv, {}));
        m_.region(RegionId{rr.v + (uint32_t)b}).ops = std::move(arm_ops);
      }
      return rr;
    };
    // One shape's ops; returns the slots' values at its end.
    const auto emit_shape = [&](size_t sh, const vector<ValueId>& slot_vals,
                                vector<OpId>& ops) {
      const RecShape& s = p.shapes[sh];
      vector<vector<int32_t>> kids(2 * s.insts.size() + 1);  // last: the top
      for (size_t at = 0; at < s.insts.size(); ++at) {
        const RecInst& x = s.insts[at];
        kids[x.parent < 0 ? kids.size() - 1 : (size_t)(2 * x.parent + x.arm)]
            .push_back((int32_t)at);
      }
      vector<vector<ValueId>> local(s.insts.size());
      const auto val = [&](const RecIn& in, vector<OpId>& into) -> ValueId {
        switch (in.kind) {
          case RecIn::Local:
            return local[(size_t)in.a][(size_t)in.b];
          case RecIn::Slot:
            return slot_vals[(size_t)slot_pos[(size_t)in.a]];
          case RecIn::Ext:
            return in.ext;
          case RecIn::Known:
            break;
        }
        return column(sh, in, into);
      };
      auto list = [&](auto&& self, const vector<int32_t>& l,
                      vector<OpId>& into) -> void {
        for (int32_t at : l) {
          const RecInst& x = s.insts[(size_t)at];
          const Op o = m_.op(x.oi);
          vector<ValueId> ins;
          for (uint32_t j = 0; j < x.n_in; ++j)
            ins.push_back(val(s.ins[x.in_at + j], into));
          if (x.opaque) {
            DenseValueMap vmap;
            for (uint32_t j = 0; j < x.n_in; ++j)
              vmap[s.ins[x.in_at + j].v.v] = ins[j];
            const OpId no = clone_op(m_, x.oi, vmap);
            into.push_back(no);
            const Op nop = m_.op(no);
            // Its constants become one each, not one per copy.
            walk_op_regions(m_, nop, [&](OpId c, RegionId) {
              const Op co = m_.op(c);
              if (co.kind != OpKind::Const) return;
              const ValueId y = m_.out(co, 0);
              const auto key = type_key(m_.type(y), co.aux);
              auto it = cloned_.find(key);
              if (it == cloned_.end())
                it = cloned_
                         .emplace(key, emit_val(m_, m_.type(y), OpKind::Const,
                                                0, {}, entry, co.aux))
                         .first;
              rm.set(y, it->second);
            });
            local[(size_t)at] = outs_of(m_, nop);
            continue;
          }
          vector<ValueId> ys;
          ys.reserve((size_t)o.n_out);
          for (int j = 0; j < o.n_out; ++j)
            ys.push_back(add_value(m_, m_.type(m_.out(o, j))));
          uint32_t aux = o.aux;
          if (o.kind == OpKind::CallKernel || o.kind == OpKind::Rng) {
            m_.sites.push_back(m_.sites[o.aux]);
            aux = (uint32_t)m_.sites.size() - 1;
          }
          RegionId rr{};
          if (o.kind == OpKind::If) {
            rr = make_if_arms([&](int b, vector<OpId>& arm_ops) {
              self(self, kids[(size_t)(2 * at + b)], arm_ops);
              vector<ValueId> yv;
              for (int j = 0; j < o.n_out; ++j)
                yv.push_back(val(s.ins[x.yield_at[b] + (uint32_t)j], arm_ops));
              return yv;
            });
          }
          const OpId no =
              add_op(m_, o.kind, o.sub, ins, ys, aux, o.law, o.flags);
          if (o.kind == OpKind::If) m_.set_op_region(no, rr, 2);
          into.push_back(no);
          local[(size_t)at] = std::move(ys);
        }
      };
      list(list, kids.back(), ops);
      vector<ValueId> end = slot_vals;
      for (const auto& e : s.ends)
        if (slot_pos[(size_t)e.first] >= 0)
          end[(size_t)slot_pos[(size_t)e.first]] = val(e.second, ops);
      return end;
    };
    auto dispatch = [&](auto&& self, size_t pos,
                        const vector<ValueId>& slot_vals,
                        vector<OpId>& ops) -> vector<ValueId> {
      if (pos + 1 >= D) return emit_shape((size_t)p.order[pos], slot_vals, ops);
      const ValueId c = emit_val(m_, Type::scalar(Elem::I1), OpKind::Extract, 0,
                                 {cond[pos], k}, ops);
      const RegionId rr = make_if_arms([&](int b, vector<OpId>& arm_ops) {
        return b == 0 ? emit_shape((size_t)p.order[pos], slot_vals, arm_ops)
                      : self(self, pos + 1, slot_vals, arm_ops);
      });
      vector<ValueId> ys;
      ys.reserve(slot_vals.size());
      for (ValueId v : slot_vals) ys.push_back(add_value(m_, m_.type(v)));
      const OpId br = add_op(m_, OpKind::If, 0, {c}, ys);
      m_.set_op_region(br, rr, 2);
      ops.push_back(br);
      return ys;
    };
    vector<OpId>& pops = m_.region(p.parent).ops;
    const auto at = std::find(pops.begin(), pops.end(), p.nest);
    const size_t pos = (size_t)(at - pops.begin());
    pops.erase(at);
    OpId emitted_for{};
    if (N > 0) {
      const RegionId body_r{(uint32_t)m_.regions.size()};
      m_.regions.emplace_back();
      const vector<ValueId> end = dispatch(dispatch, 0, args, loop_ops);
      loop_ops.push_back(add_op(m_, OpKind::Yield, 0, end, {}));
      vector<ValueId> a{k};
      a.insert(a.end(), args.begin(), args.end());
      m_.region(body_r).args = std::move(a);
      m_.region(body_r).ops = std::move(loop_ops);
      const double lo = 0, hi = (double)(N - 1);
      vector<ValueId> ins{constant(ti, &lo), constant(ti, &hi)};
      ins.insert(ins.end(), inits.begin(), inits.end());
      const OpId fl = add_op(m_, OpKind::For, 0, ins, outs);
      m_.set_op_region(fl, body_r, 1);
      vector<OpId>& parent_ops = m_.region(p.parent).ops;
      parent_ops.insert(parent_ops.begin() + (std::ptrdiff_t)pos, fl);
      emitted_for = fl;
    } else {
      outs = inits;
    }
    for (int j = 0; j < fo.n_out; ++j) {
      const RecPlan::Result& r = p.results[(size_t)j];
      const ValueId out = m_.out(fo, j);
      if (r.slot >= 0)
        rm.set(out, outs[(size_t)slot_pos[(size_t)r.slot]]);
      else if (r.ext.valid())
        rm.set(out, r.ext);
      else
        rm.set(out, constant(m_.type(out), r.known.data()));
    }
    return emitted_for;
  }

  Module& m_;
  uint32_t fn_;
  PassStats* st_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  int64_t budget_ = 0, cap_ = 0;
  std::unique_ptr<FoldEvaluator> ev_;
  std::unique_ptr<StageMap> stage_;
  vector<uint8_t> reg_dyn_;
  vector<int32_t> bind_;
  vector<uint32_t> stamp_;  // the recording that bound each value
  uint32_t epoch_ = 0;
  // A map from op or value indices to int32_t (-1: none), which clears in
  // time proportional to its entries.
  struct IndexMap {
    vector<int32_t> at;
    vector<uint32_t> keys;
    int32_t get(uint32_t k) const { return k < at.size() ? at[k] : -1; }
    void put(uint32_t k, int32_t x) {
      if (k >= at.size()) at.resize(k + 1, -1);
      if (at[k] < 0) keys.push_back(k);
      at[k] = x;
    }
    void clear() {
      for (uint32_t k : keys) at[k] = -1;
      keys.clear();
    }
  };
  vector<vector<ValueId>> reads_;
  IndexMap reads_at_, loops_in_, whole_;
  vector<uint8_t> class_;
  vector<uint8_t> is_const_val_;
  vector<int64_t> weight_;
  bool vec_done_ = false;
  LoopPlan vec_plan_;
  vector<RecPlan> plans_;
  vector<std::pair<ValueId, vector<double>>> folds_;
  vector<OpId> checks_;
  // The constants of the table loops: literals by value (or container) and
  // type, and the constants that copied control ops hold, by pool offset.
  static vector<int64_t> type_key(const Type& t, int64_t x) {
    return {x,         (int64_t)t.elem, t.rank,    t.flags,
            t.dims[0], t.dims[1],       t.dims[2], t.dims[3]};
  }
  std::map<vector<int64_t>, ValueId> literal_, cloned_;
  vector<vector<double>> big_;  // known containers
  std::unordered_map<uint64_t, vector<uint32_t>> big_of_;
  // The recording in progress.
  RecPlan plan_;
  int target_ = 0, depth_ = 0, rec_depth_ = INT_MAX;
  int64_t max_body_ = 0, visits_ = 0, limit_ = 0;
  // The most that the shapes' copies of control ops may weigh together;
  // the control and work that the recording resolved, the ops it recorded
  // and the weight of its shapes.
  int64_t max_copied_ = 0, resolved_ = 0, recorded_ = 0, body_ = 0;
  // The ops that the control ops run whole (run_known) would have run.
  int64_t whole_ops_ = 0;
  Fail fail_ = Fail::None;
  vector<Sym> syms_;
  IndexMap alias_, slot_index_;
  vector<int32_t> slot_cur_;
  std::unordered_map<uint64_t, vector<int32_t>> shape_of_;
  bool soft_ = false, unknown_cond_ = false;
  RecShape cur_;
  int32_t block_ = -1, arm_ = -1, n_known_ = 0;
  vector<std::pair<int32_t, int32_t>> start_;  // the slot of each unknown
  vector<int32_t> binds_;
  vector<double> snap_;
  vector<size_t> snap_at_;
  bool data_carried_ = false;
  vector<double> scratch_vals_;
  IndexMap scratch_known_;
  std::unordered_map<uint32_t, InnerForPlan> inner_plans_;
  std::map<vector<uint64_t>, InnerScanIndex> index_cache_;
  int64_t total_index_entries_ = 0;
};

// Adjoint alias classes across Copy and Insert (matching stanlir_ad.cpp's
// copy_propagate and plan_cells). Every Copy(in0 -> out) and Insert(in0 -> out)
// unites in0 and out into one class; leaf_uses counts all non-Copy operand uses
// across the function (including nested regions) plus fn.results. The
// operand uses of each class are stored flat, grouped by root and in op order:
// the loop passes rebuild this after every rewrite, and one small vector per
// class made each rebuild cost an allocation per value.
struct AliasClasses {
  using Use = std::pair<OpId, int>;
  struct UseRange {
    const Use* b;
    const Use* e;
    const Use* begin() const { return b; }
    const Use* end() const { return e; }
  };
  vector<uint32_t> parent;
  vector<int> leaf_uses;
  vector<uint8_t> in_results;
  vector<uint8_t> req_comp;
  // The uses of root r are use_list[use_start[r] .. use_start[r + 1]).
  vector<uint32_t> use_start;
  vector<Use> use_list;

  uint32_t find(uint32_t v) const {
    while (parent[v] != v) v = parent[v];
    return v;
  }
  uint32_t find(ValueId v) const { return find(v.v); }
  int uses(ValueId v) const { return leaf_uses[find(v.v)]; }
  bool is_result(ValueId v) const { return in_results[find(v.v)] != 0; }
  bool requires_compensated(ValueId v) const {
    return v.valid() && v.v < req_comp.size() && req_comp[find(v.v)] != 0;
  }
  UseRange uses_of_root(uint32_t root) const {
    if (root + 1 >= use_start.size()) return {nullptr, nullptr};
    const Use* base = use_list.data();
    return {base + use_start[root], base + use_start[root + 1]};
  }
  UseRange uses_of(ValueId v) const { return uses_of_root(find(v.v)); }
};

AliasClasses build_alias_classes(const Module& m, uint32_t fn_idx,
                                 const FnInfo& I) {
  AliasClasses ac;
  const size_t nv = m.types.size();
  ac.parent.resize(nv);
  for (size_t v = 0; v < nv; ++v) ac.parent[v] = (uint32_t)v;
  auto valid_val = [nv](ValueId v) { return v.valid() && v.v < nv; };
  auto single_copy = [](const Op& op) {
    return op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1;
  };
  auto unite = [&](ValueId a, ValueId b) {
    if (!valid_val(a) || !valid_val(b)) return;
    const uint32_t ra = ac.find(a.v), rb = ac.find(b.v);
    if (ra != rb) ac.parent[std::max(ra, rb)] = std::min(ra, rb);
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if (single_copy(op) ||
        (op.kind == OpKind::Insert && op.n_in >= 1 && op.n_out == 1))
      unite(m.in(op, 0), m.out(op, 0));
  }
  for (size_t v = 0; v < nv; ++v) ac.parent[v] = ac.find((uint32_t)v);
  ac.leaf_uses.assign(nv, 0);
  ac.in_results.assign(nv, 0);
  ac.req_comp.assign(nv, 0);
  for (ValueId r : m.functions[fn_idx].results) {
    if (!valid_val(r)) continue;
    const uint32_t root = ac.parent[r.v];
    ++ac.leaf_uses[root];
    ac.in_results[root] = 1;
  }
  // Calls f(root, oi, k) for every operand use that counts, in op order.
  const auto for_each_use = [&](auto&& f) {
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (single_copy(op) && k == 0) continue;
        const ValueId in_v = m.in(op, k);
        if (!valid_val(in_v)) continue;
        f(ac.parent[in_v.v], oi, k);
      }
    }
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if ((op.flags & kRequiresCompensatedAdjoint) == 0) continue;
    for (int o = 0; o < op.n_out; ++o) {
      const ValueId out_v = m.out(op, o);
      if (valid_val(out_v)) ac.req_comp[ac.parent[out_v.v]] = 1;
    }
  }
  ac.use_start.assign(nv + 1, 0);
  for_each_use([&](uint32_t root, OpId, int) { ++ac.use_start[root + 1]; });
  for (size_t r = 0; r < nv; ++r) {
    ac.leaf_uses[r] += (int)ac.use_start[r + 1];
    ac.use_start[r + 1] += ac.use_start[r];
  }
  ac.use_list.resize(ac.use_start[nv]);
  vector<uint32_t> fill(ac.use_start.begin(), ac.use_start.end() - 1);
  for_each_use([&](uint32_t root, OpId oi, int k) {
    ac.use_list[fill[root]++] = {oi, k};
  });
  return ac;
}

// Elementwise ops inside a constant-bound For loop whose operands are
// contiguous trip slices Gather(kGatherRun)(X, L*iv + off) and (for Binary /
// Ternary / binary kernels) loop-invariant scalars move before the loop as one
// vector op over all T * L elements, and the body reads each trip's slice via
// Gather(kGatherRun). Preserves exact element values; in Default mode, active
// invariant scalars (or constant-index Extracts of invariant containers) must
// have a single use in a top-level loop that does not compensate that cell's
// adjoint fold (including across Copy/Insert aliases, with no conflicting
// reads of the same alias class/cell) and are spread via OP_GATHER variant 2
// (idata = {flat_idx, T, L, flags}, flags = grouped | (pairwise << 1)) so
// reverse AD accumulates in descending trip order, preserving per-trip sum
// boundaries when Extract is loop-local and add_sum pairwise reduction for
// OP_ADD/OP_SUB/OP_MUL kernels; active external slices require non-overlapping
// alias-class accesses across the loop body; and active scalar ops are not
// copied across trips. Ops that may throw or call checked Stan Math functions
// stay in the loop.
int hoist_trip_slices(Module& m, uint32_t fn_idx, OpId for_oi, const FnInfo& I,
                      std::optional<AliasClasses>& alias_cache) {
  int64_t lo = 0, hi = 0;
  if (!const_fwd_for(m, I, for_oi, &lo, &hi)) return 0;
  const Op fo = m.op(for_oi);
  const int64_t T = hi - lo + 1;
  if (T < 2 || T > INT32_MAX) return 0;
  const RegionId body = fo.region_id(0);
  if (m.region(body).args.empty()) return 0;
  if (!alias_cache) alias_cache = build_alias_classes(m, fn_idx, I);
  const AliasClasses& alias = *alias_cache;
  const FunctionRole fn_role = m.functions[fn_idx].role;
  bool in_enclosing_loop = false;
  for (RegionId r = I.op_region[for_oi.v]; r.valid();
       r = I.region_parent[r.v]) {
    const OpId owner = I.region_owner[r.v];
    if (owner.valid() && (m.op(owner).kind == OpKind::For ||
                          m.op(owner).kind == OpKind::While)) {
      in_enclosing_loop = true;
      break;
    }
  }
  const ValueId iv = m.region(body).args[0];
  const auto invariant = [&](ValueId v) {
    const RegionId r = I.region_of(v);
    return r.valid() && !I.within(r, body);
  };
  vector<OpId> before;
  // A scalar that the body computes from invariant values alone by pure
  // ops that cannot throw (e.g. Extract of a parameter vector at a constant
  // in-range index): a copy of its computation before the loop. In Default
  // mode, active scalar ops are never copied across trips.
  vector<ValueId> copied(m.types.size());
  auto can_outside = [&](auto&& self, ValueId v, int depth) -> bool {
    if (invariant(v)) return true;
    if (I.act(v)) return false;
    if (v.v < copied.size() && copied[v.v].valid()) return true;
    const OpId d = I.def(v);
    if (depth > 8 || !d.valid() || I.op_region[d.v] != body || len(m, v) != 1)
      return false;
    const Op op = m.op(d);
    const bool safe = (!(op.flags & kMayThrow) && !calls_checked_math(op)) ||
                      extract_const_idx(m, I, op) >= 0;
    if (op.n_out != 1 || op.n_regions != 0 || !safe || !pure_kind(m, op) ||
        op.kind == OpKind::CallKernel)
      return false;
    for (int k = 0; k < op.n_in; ++k)
      if (!self(self, m.in(op, k), depth + 1)) return false;
    return true;
  };
  auto outside = [&](auto&& self, ValueId v, int depth) -> ValueId {
    if (invariant(v)) return v;
    if (v.v < copied.size() && copied[v.v].valid()) return copied[v.v];
    const Op op = m.op(I.def(v));
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k)
      ins.push_back(self(self, m.in(op, k), depth + 1));
    const ValueId y =
        emit_val(m, m.type(v), op.kind, op.sub, ins, before, op.aux, op.law,
                 (uint8_t)(op.flags & ~kMayThrow));
    if (v.v >= copied.size()) copied.resize(v.v + 1);
    return copied[v.v] = y;
  };
  const auto in_body_op = [&](OpId oi) {
    return I.within(I.op_region[oi.v], body);
  };
  const auto match_run_slice = [&](const Op& uop, int64_t L, int64_t* s0_out) {
    Affine a;
    if (!is_gather2(uop) || uop.law != kGatherRun || L < 1 ||
        T > INT32_MAX / L || !affine_of(m, I, m.in(uop, 1), &a) ||
        a.iv != iv.v || a.coef != L)
      return false;
    const int64_t s0 = L * lo + a.off;
    if (s0 < 0 || s0 + T * L > len(m, m.in(uop, 0))) return false;
    *s0_out = s0;
    return true;
  };
  // Default mode: spread an active invariant scalar (or constant-index Extract
  // of an invariant container) into a length-(T*L) OP_GATHER variant-2 kernel
  // (idata = {flat_idx, T, L, flags}, flags = grouped | (pairwise << 1)) so
  // reverse AD accumulates in descending trip order, matching per-trip sum
  // boundaries when Extract is loop-local (grouped == 1) and add_sum pairwise
  // reduction for OP_ADD/OP_SUB/OP_MUL kernels (pairwise == 1).
  using CellKey = std::pair<uint32_t, int64_t>;  // (base_root, flat_idx)
  std::set<CellKey> claimed_cells;
  struct ActiveScalar {
    bool is_spread = false;
    ValueId base;
    int64_t flat_idx = 0;
    bool grouped = false;
    KernelSite site;
  };
  auto no_conflicting_read = [&](uint32_t root, OpId skip_op, int64_t lo_idx,
                                 int64_t hi_idx, bool allow_run_gather) {
    for (const auto& usr : alias.uses_of_root(root)) {
      if (!in_body_op(usr.first) || (usr.first == skip_op && usr.second == 0))
        continue;
      const Op uop = m.op(usr.first);
      int64_t s2_lo = 0;
      if (uop.kind == OpKind::Extract && usr.second == 0 && uop.n_in >= 2) {
        const int64_t fi = extract_const_idx(m, I, uop);
        if (fi >= 0 && (fi < lo_idx || fi >= hi_idx)) continue;
      } else if (allow_run_gather && usr.second == 0 &&
                 I.op_region[usr.first.v] == body && uop.n_out == 1) {
        const int64_t L2 = len(m, m.out(uop, 0));
        if (match_run_slice(uop, L2, &s2_lo) &&
            (s2_lo + T * L2 <= lo_idx || hi_idx <= s2_lo))
          continue;
      }
      return false;
    }
    return true;
  };
  const auto check_active_scalar = [&](OpId use_oi, int use_k, ValueId u,
                                       ActiveScalar* out) -> bool {
    ValueId base;
    int64_t flat_idx = 0;
    OpId extract_op;
    if (invariant(u)) {
      base = u;
      flat_idx = 0;
    } else {
      const OpId d = I.def(u);
      if (!d.valid() || I.op_region[d.v] != body) return false;
      const Op dop = m.op(d);
      if (dop.kind != OpKind::Extract || dop.n_in < 2 || dop.n_out != 1)
        return false;
      const ValueId src = m.in(dop, 0);
      if (!invariant(src) || !f64(m, src)) return false;
      const int64_t fi = extract_const_idx(m, I, dop);
      if (fi < 0) return false;
      base = src;
      flat_idx = fi;
      extract_op = d;
    }
    // Compensation safety guard in Default mode: if ReverseAd would fold
    // `base`'s adjoint cell with compensated accumulation (enclosing loop,
    // kRequiresCompensatedAdjoint on any Copy/Insert alias, or
    // T >= kFoldMinTerms * len(base)), keep the scalar in the loop so plain
    // accumulation in OP_GATHER variant 2 never diverges from a compensated
    // fold.
    const bool req_comp =
        fn_role != FunctionRole::Callback &&
        (alias.requires_compensated(u) || alias.requires_compensated(base));
    if (in_enclosing_loop || req_comp ||
        folds_compensated(fn_role, T, len(m, base), /*in_loop=*/false))
      return false;
    const uint32_t base_root = alias.find(base);
    if (claimed_cells.count({base_root, flat_idx})) return false;
    // Single-use-in-loop guard: u's entire Copy/Insert alias class must be
    // read only at (use_oi, use_k) inside `body` (including nested regions),
    // so hoisting cannot change cross-trip interleaving of adjoints.
    int u_body_uses = 0;
    for (const auto& usr : alias.uses_of(u)) {
      if (!in_body_op(usr.first)) continue;
      if (usr.first != use_oi || usr.second != use_k) return false;
      ++u_body_uses;
    }
    if (u_body_uses != 1) return false;
    // If u is an Extract(base, flat_idx) inside `body`, verify no other op in
    // `body` (including nested regions) reads `base`'s alias class at the same
    // or unknown index.
    if (extract_op.valid() &&
        !no_conflicting_read(base_root, extract_op, flat_idx, flat_idx + 1,
                             /*allow_run_gather=*/false))
      return false;
    out->is_spread = true;
    out->base = base;
    out->flat_idx = flat_idx;
    out->grouped = extract_op.valid();
    return true;
  };
  const auto emit_spread = [&](ActiveScalar& as, int64_t L) -> ValueId {
    m.sites.push_back(std::move(as.site));
    claimed_cells.insert({alias.find(as.base), as.flat_idx});
    return emit_val(m, vec_type(T * L, Elem::F64, static_flag(m.type(as.base))),
                    OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                    {as.base}, before, (uint32_t)m.sites.size() - 1);
  };
  struct Slice {
    ValueId x;                // the invariant vector (may be updated by whole)
    int64_t s0 = 0;           // where the first trip's slice starts
    ValueId start;            // the trip's start expression in the body
    bool zero_based = false;  // true iff start == (iv - lo) * L
    bool hoisted = false;     // true iff x was created by hoisting in this loop
    OpId slice_op;            // original Gather(kGatherRun) for external slices
    uint32_t orig_x_root = 0;  // alias.find(original x) for external slices
    int64_t orig_s0 = 0;       // original s0 before whole() mutation
    bool valid = false;
  };
  vector<Slice> slices(m.types.size());
  vector<OpId> replace(m.num_ops());
  auto get_slice = [&](ValueId v) -> Slice* {
    return (v.v < slices.size() && slices[v.v].valid) ? &slices[v.v] : nullptr;
  };
  const auto check_active_slice = [&](OpId use_oi, ValueId u, const Slice& s,
                                      int64_t L) -> bool {
    if (s.hoisted) {
      // Freshly hoisted intermediate: disjoint across trips. Ensure no earlier
      // non-hoisted op (or nested-region op) in `body` reads u's alias class,
      // which would reverse contribution order when `use_oi` moves before the
      // loop.
      for (const auto& usr : alias.uses_of(u)) {
        if (!in_body_op(usr.first) || usr.first == use_oi ||
            (usr.first.v < replace.size() && replace[usr.first.v].valid()) ||
            (I.op_region[usr.first.v] == body &&
             I.op_pos[usr.first.v] > I.op_pos[use_oi.v]))
          continue;
        return false;
      }
      return true;
    }
    // External invariant active slice: require u's alias class to be consumed
    // only by `use_oi` inside `body`, and verify no other read of the source
    // alias class inside `body` (including nested regions) overlaps
    // [orig_s0, orig_s0 + T * L).
    for (const auto& usr : alias.uses_of(u))
      if (in_body_op(usr.first) && usr.first != use_oi) return false;
    return no_conflicting_read(s.orig_x_root, s.slice_op, s.orig_s0,
                               s.orig_s0 + T * L, /*allow_run_gather=*/true);
  };
  vector<OpId> body_prefix;
  std::unordered_map<int64_t, ValueId> trip_start_for_L;
  const auto get_trip_start = [&](int64_t L, const Slice& first) -> ValueId {
    if (first.zero_based) return first.start;
    auto it = trip_start_for_L.find(L);
    if (it != trip_start_for_L.end()) return it->second;
    const ValueId idx =
        lo != 0
            ? emit_i32_bin(m, BinaryOp::ISub, iv,
                           emit_i32_const(m, (double)lo, before), body_prefix)
            : iv;
    return trip_start_for_L[L] =
               emit_i32_bin(m, BinaryOp::IMul, idx,
                            emit_i32_const(m, (double)L, before), body_prefix);
  };
  // The whole vector of a slice: X itself, or its T * L elements from s0.
  const auto whole = [&](const Slice& s, int64_t L) {
    if (s.s0 == 0 && len(m, s.x) == T * L) return s.x;
    return emit_val(m, vec_type(T * L, Elem::F64, static_flag(m.type(s.x))),
                    OpKind::Gather, 0,
                    {s.x, emit_i32_const(m, (double)s.s0, before)}, before, 0,
                    kGatherRun, kMayThrow);
  };
  int n = 0;
  const vector<OpId> body_ops = m.region(body).ops;
  for (OpId oi : body_ops) {
    const Op op = m.op(oi);
    if (op.n_out != 1 || op.n_regions != 0) continue;
    const ValueId y = m.out(op, 0);
    const int64_t L = len(m, y);
    if (L < 2 || T > INT32_MAX / L || m.type(y).rank != 1 || !f64(m, y))
      continue;
    if (is_gather2(op) && op.law == kGatherRun) {
      const ValueId x = m.in(op, 0);
      int64_t s0 = 0;
      if (!invariant(x) || !f64(m, x) || m.type(x).rank != 1 ||
          !match_run_slice(op, L, &s0))
        continue;
      slices[y.v] = Slice{
          x, s0, m.in(op, 1), s0 == 0, false, oi, alias.find(x), s0, true};
      continue;
    }
    if (op.kind == OpKind::Binary) {
      const BinaryOp b = (BinaryOp)op.sub;
      if (b >= BinaryOp::IAdd && b <= BinaryOp::TripCount) continue;
    } else if (op.kind == OpKind::Unary) {
      const UnaryOp u = (UnaryOp)op.sub;
      if (u == UnaryOp::INeg || u == UnaryOp::Not || u == UnaryOp::IAbs)
        continue;
    } else if (op.kind != OpKind::Ternary) {
      continue;
    }
    const bool checked =
        calls_checked_math(op) &&
        !(op.kind == OpKind::Unary && (UnaryOp)op.sub == UnaryOp::InvLogit);
    if (op_is_pinned(op) || checked) continue;
    const bool scalars_ok =
        op.kind == OpKind::Binary || op.kind == OpKind::Ternary;
    auto slice_of_len = [&](ValueId u) -> Slice* {
      Slice* sl = get_slice(u);
      return (sl && len(m, u) == L) ? sl : nullptr;
    };
    const Slice* first = nullptr;
    bool ok = true;
    // Phase 1: validate every slice and scalar operand and check kernel
    // rebinding before mutating Module.
    vector<ActiveScalar> active_scalars((size_t)op.n_in);
    std::set<CellKey> new_cells;
    const int64_t total_len = T * L;
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (const Slice* sl = slice_of_len(u)) {
        if (!first) first = sl;
        if (I.act(u)) ok = check_active_slice(oi, u, *sl, L);
        continue;
      }
      ok = scalars_ok && len(m, u) == 1 && f64(m, u);
      if (!ok) break;
      if (!I.act(u)) {
        ok = can_outside(can_outside, u, 0);
      } else {
        ok = check_active_scalar(oi, k, u, &active_scalars[(size_t)k]);
        auto& as = active_scalars[(size_t)k];
        const bool pairwise = op.kind == OpKind::Binary && op.law == 0 &&
                              L > kPairwiseBlock &&
                              ((BinaryOp)op.sub == BinaryOp::Add ||
                               (BinaryOp)op.sub == BinaryOp::Sub ||
                               (BinaryOp)op.sub == BinaryOp::Mul);
        const int64_t base_len = ok ? len(m, as.base) : 0;
        ok = ok &&
             new_cells.insert({alias.find(as.base), as.flat_idx}).second &&
             as.flat_idx >= 0 && as.flat_idx < base_len &&
             as.flat_idx <= INT32_MAX && fits_i32(base_len) &&
             bind_kernel_site(OP_GATHER, /*variant=*/2, {base_len}, total_len,
                              {(int32_t)as.flat_idx, (int32_t)T, (int32_t)L,
                               (as.grouped ? 1 : 0) | (pairwise ? 2 : 0)},
                              nullptr, &as.site);
        if (ok) {
          as.site.adjoint_mask = 0x1;
          as.site.may_throw = false;
        }
      }
    }
    if (!ok || !first) continue;
    // Phase 2: commit — guaranteed to succeed.
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (Slice* sl = slice_of_len(u)) {
        if (sl->s0 != 0 || len(m, sl->x) != total_len) {
          sl->x = whole(*sl, L);
          sl->s0 = 0;
        }
        ins.push_back(sl->x);
      } else if (active_scalars[(size_t)k].is_spread) {
        ins.push_back(emit_spread(active_scalars[(size_t)k], L));
      } else {
        ins.push_back(outside(outside, u, 0));
      }
    }
    const ValueId h =
        emit_val(m, vec_type(total_len, Elem::F64, static_flag(m.type(y))),
                 op.kind, op.sub, ins, before, op.aux, op.law, op.flags);
    const ValueId start = get_trip_start(L, *first);
    replace[oi.v] =
        add_op(m, OpKind::Gather, 0, {h, start}, {y}, 0, kGatherRun);
    if (y.v >= slices.size()) slices.resize(y.v + 1);
    slices[y.v] =
        Slice{h, 0, start, true, /*hoisted=*/true, {}, 0, 0, /*valid=*/true};
    ++n;
  }
  if (!n) return 0;
  vector<OpId>& bops = m.region(body).ops;
  for (OpId& oi : bops)
    if (oi.v < replace.size() && replace[oi.v].valid()) oi = replace[oi.v];
  prepend_ops(m, body, body_prefix);
  vector<OpId>& pops = m.region(I.op_region[for_oi.v]).ops;
  pops.insert(pops.begin() + (ptrdiff_t)I.op_pos[for_oi.v], before.begin(),
              before.end());
  return n;
}

// A copy loop: a constant-bound For loop carrying one f64 container `x` that
// only computes data indices and moves elements from `x` and outside f64
// containers into `x`. Runs once at compile time with element markers via
// FoldEvaluator::set (without mutating `m`) to compute the final permutation,
// then replaces the loop by one Gather (or identity if trivial). Keeps the
// loop if it throws, exceeds the shared evaluation/table budget, or (in
// Default mode) if any active source element feeds two outputs.
int gather_copy_loop(Module& m, uint32_t fn_idx, OpId for_oi, const FnInfo& I,
                     const PassOptions& opt, int64_t* rem_evals,
                     int64_t* rem_doubles,
                     std::optional<AliasClasses>& alias_cache) {
  int64_t lo = 0, hi = 0;
  if (!const_fwd_for(m, I, for_oi, &lo, &hi)) return 0;
  const Op fo = m.op(for_oi);
  if (fo.n_out != 1 || fo.n_in != 3) return 0;
  const RegionId body = fo.region_id(0);
  const Region& R = m.region(body);
  if (R.args.size() != 2 || R.ops.empty()) return 0;
  const std::optional<Op> yi = yield_of(m, R);
  if (!yi || yi->n_in != 1) return 0;
  const ValueId x = R.args[1], init = m.in(fo, 2), out = m.out(fo, 0);
  const Type xt = m.type(x);
  if (!f64(m, x)) return 0;
  const double* data = nullptr;
  int64_t data_size = 0;
  resolve_data_ptr(m, opt, &data, &data_size);
  vector<uint8_t> is_data(m.types.size(), 0), moved(m.types.size(), 0);
  vector<OpId> data_defs;
  vector<uint8_t> data_def_set(m.num_ops(), 0);
  vector<ValueId> sources{init};
  vector<uint8_t> source_set(m.types.size(), 0);
  source_set[init.v] = 1;
  is_data[R.args[0].v] = 1;
  moved[x.v] = 1;
  vector<uint8_t> data_read(m.types.size(), 0);
  const auto outside_data = [&](ValueId v) {
    const OpId d = I.def(v);
    if (!d.valid() || I.within(I.op_region[d.v], body)) return false;
    const Op op = m.op(d);
    return op.kind == OpKind::Const || is_data_arg(m, op, data, data_size);
  };
  auto add_data_def = [&](OpId d, vector<OpId>& dst) {
    if (d.valid() && !data_def_set[d.v]) {
      data_def_set[d.v] = 1;
      dst.push_back(d);
    }
  };
  const auto data_value = [&](ValueId v) {
    if (is_data[v.v]) return true;
    if (!outside_data(v)) return false;
    data_read[v.v] = 1;
    add_data_def(I.def(v), data_defs);
    return true;
  };
  const auto moved_value = [&](ValueId v) {
    if (moved[v.v]) return true;
    const RegionId r = I.region_of(v);
    if (!r.valid() || I.within(r, body) || !f64(m, v)) return false;
    if (!source_set[v.v]) {
      source_set[v.v] = 1;
      sources.push_back(v);
    }
    return true;
  };
  for (size_t p = 0; p + 1 < R.ops.size(); ++p) {
    const Op op = m.op(R.ops[p]);
    if (op.n_regions != 0 ||
        (op.kind != OpKind::CheckIndex && (op.flags & kEffect)))
      return 0;
    bool all_data = op.kind == OpKind::CheckIndex || pure_kind(m, op);
    for (int k = 0; all_data && k < op.n_in; ++k)
      all_data = data_value(m.in(op, k));
    if (all_data) {
      for (int j = 0; j < op.n_out; ++j) is_data[m.out(op, j).v] = 1;
      continue;
    }
    if (op.n_out != 1 || !f64(m, m.out(op, 0))) return 0;
    bool ok = true;
    switch (op.kind) {
      case OpKind::Extract:
      case OpKind::Gather:
      case OpKind::Reshape:
      case OpKind::Copy:
        ok = moved_value(m.in(op, 0));
        for (int k = 1; ok && k < op.n_in; ++k) ok = data_value(m.in(op, k));
        break;
      case OpKind::Insert:
        ok = op.n_in >= 3 && moved_value(m.in(op, 0)) &&
             moved_value(m.in(op, op.n_in - 1));
        for (int k = 1; ok && k + 1 < op.n_in; ++k)
          ok = data_value(m.in(op, k));
        break;
      case OpKind::Concat:
        for (int k = 0; ok && k < op.n_in; ++k) ok = moved_value(m.in(op, k));
        break;
      default:
        ok = false;
    }
    if (!ok) return 0;
    moved[m.out(op, 0).v] = 1;
  }
  if (!moved_value(m.in(*yi, 0))) return 0;
  for (ValueId v : sources)
    if (data_read[v.v]) return 0;
  int64_t total = 0;
  vector<int64_t> offset;
  for (ValueId s : sources) {
    offset.push_back(total);
    total += len(m, s);
  }
  vector<OpId> setup = data_defs;
  for (int k = 0; k < 2; ++k) add_data_def(I.def(m.in(fo, k)), setup);
  const int64_t setup_n = (int64_t)setup.size();
  const int64_t ops_per_trip = std::max<int64_t>(1, (int64_t)R.ops.size());
  if (total > (int64_t)INT32_MAX || (rem_doubles && total > *rem_doubles) ||
      (rem_evals && (*rem_evals <= setup_n ||
                     (hi - lo + 1) > (*rem_evals - setup_n) / ops_per_trip)))
    return 0;
  vector<double> codes;
  {
    vector<OpId> run = setup;
    run.push_back(for_oi);
    FoldEvaluator ev(m, data, run);
    for (OpId d : setup) {
      if (rem_evals) {
        if (*rem_evals <= 0) return 0;
        --*rem_evals;
      }
      if (!ev.run_one(d)) return 0;
    }
    for (size_t s = 0; s < sources.size(); ++s) {
      vector<double> v((size_t)len(m, sources[s]));
      for (size_t e = 0; e < v.size(); ++e)
        v[e] = (double)(offset[s] + (int64_t)e);
      ev.set(sources[s], v.data());
    }
    int64_t local_budget = rem_evals ? *rem_evals : (int64_t{1} << 24);
    const bool ok_run = ev.run_counted(for_oi, &local_budget);
    if (rem_evals) *rem_evals = local_budget;
    if (!ok_run) return 0;
    const double* p = ev.value(out);
    codes.assign(p, p + len(m, out));
  }
  auto source_of = [&](int64_t e) {
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    return s;
  };
  vector<int32_t> idx;
  idx.reserve(codes.size());
  vector<uint8_t> used(sources.size(), 0);
  std::set<std::pair<uint32_t, int64_t>> seen_active_cells;
  for (double c : codes) {
    if (!(c >= 0 && c < (double)total) || c != std::trunc(c)) return 0;
    const int64_t e = (int64_t)c;
    const size_t s = source_of(e);
    if (I.act(sources[s])) {
      if (!alias_cache) alias_cache = build_alias_classes(m, fn_idx, I);
      const int64_t elem_off = e - offset[s];
      if (!seen_active_cells.insert({alias_cache->find(sources[s]), elem_off})
               .second)
        return 0;
    }
    idx.push_back((int32_t)e);
    used[s] = 1;
  }
  vector<int64_t> shift(sources.size(), 0);
  int64_t at = 0;
  int used_parts = 0;
  for (size_t s = 0; s < sources.size(); ++s) {
    if (!used[s]) continue;
    shift[s] = at - offset[s];
    at += len(m, sources[s]);
    ++used_parts;
  }
  if (!used_parts) return 0;
  for (int32_t& e : idx) e = (int32_t)(e + shift[source_of(e)]);
  bool is_identity = (int64_t)idx.size() == at;
  for (size_t k = 0; is_identity && k < idx.size(); ++k)
    is_identity = idx[k] == (int32_t)k;
  if (!is_identity && rem_doubles && (int64_t)idx.size() > *rem_doubles)
    return 0;
  vector<OpId> ops;
  vector<ValueId> parts;
  for (size_t s = 0; s < sources.size(); ++s) {
    if (!used[s]) continue;
    ValueId v = sources[s];
    if (m.type(v).rank != 1)
      v = emit_val(m, vec_type(len(m, v), Elem::F64, static_flag(m.type(v))),
                   OpKind::Reshape, 0, {v}, ops);
    parts.push_back(v);
  }
  ValueId src = parts[0];
  if (parts.size() > 1) {
    uint8_t sv = 0;
    for (ValueId v : parts) sv |= static_flag(m.type(v));
    src =
        emit_val(m, vec_type(at, Elem::F64, sv), OpKind::Concat, 0, parts, ops);
  }
  const uint8_t gflags = (uint8_t)((m.type(src).flags | xt.flags) & kStaticVar);
  ValueId g = src;
  if (!is_identity) {
    if (rem_doubles) *rem_doubles -= (int64_t)idx.size();
    g = emit_val(m, vec_type((int64_t)idx.size(), Elem::F64, gflags),
                 OpKind::Gather, 0, {src, emit_ivec_const(m, idx, ops)}, ops);
  }
  if (!same_shape_flags(m.type(g), m.type(out))) {
    Type rt = m.type(out);
    rt.flags = (uint8_t)((m.type(g).flags | xt.flags) & kStaticVar);
    g = emit_val(m, rt, OpKind::Reshape, 0, {g}, ops);
  }
  vector<OpId>& pops = m.region(I.op_region[for_oi.v]).ops;
  const ptrdiff_t pos = (ptrdiff_t)I.op_pos[for_oi.v];
  pops.erase(pops.begin() + pos);
  pops.insert(pops.begin() + pos, ops.begin(), ops.end());
  Remap rm;
  rm.set(out, g);
  apply_remap(m, fn_idx, rm);
  return 1;
}

// Composes Gather(Gather(x, idx1), idx2) (looking through size-preserving
// Reshape/Copy) when both index operands are constant and in range. In Default
// mode with an active source `x`, requires both `idx1` and `idx2` to be
// injective, g1/g2 and hops to lie in the same region, and either:
//   (A) every intermediate value along the chain has sole use (placing the
//       fused Gather at g1's exact position so x_bar is accumulated at g1's
//       original reverse-mode point, and taking the identity shortcut only
//       when x itself has sole use); or
//   (B) x has sole use (g1 only) and one intermediate value fans out to
//       pairwise-disjoint same-region constant Gather/Extract consumers (so
//       each x_bar slot is written at most once).
// Collapses to kGatherRun when the composed indices are contiguous,
// eliminating intermediate transpose Gathers (e.g. dogs' row-major ->
// col-major -> row-slice round trip).
int fuse_const_gathers(Module& m, uint32_t fn_idx, int64_t* rem_doubles) {
  const FnInfo I = analyze(m, fn_idx, /*activity=*/true);
  const AliasClasses alias = build_alias_classes(m, fn_idx, I);
  auto read_i32_at = [&](size_t off, int32_t* out_v) {
    if (off >= m.pool.size() || !is_int_double(m.pool[off])) return false;
    const auto n = narrow<int32_t>(m.pool[off]);
    return n && (*out_v = *n, true);
  };
  const auto const_gather_indices = [&](const Op& g, int64_t src_len,
                                        vector<int32_t>* out) -> bool {
    if (!is_gather2(g)) return false;
    const int64_t out_len = len(m, m.out(g, 0));
    if (out_len <= 0 || src_len <= 0) return false;
    const ValueId idx_v = m.in(g, 1);
    const OpId idx_def = I.def(idx_v);
    if (!idx_def.valid() || m.op(idx_def).kind != OpKind::Const) return false;
    const Op co = m.op(idx_def);
    if (g.law & kGatherRun) {
      int32_t s0 = 0;
      if (len(m, idx_v) != 1 || !read_i32_at(co.aux, &s0) || s0 < 0 ||
          out_len > src_len - s0)
        return false;
      out->resize((size_t)out_len);
      for (int64_t k = 0; k < out_len; ++k)
        (*out)[(size_t)k] = (int32_t)(s0 + k);
      return true;
    }
    if (len(m, idx_v) != out_len ||
        (int64_t)co.aux + out_len > (int64_t)m.pool.size())
      return false;
    out->resize((size_t)out_len);
    for (int64_t k = 0; k < out_len; ++k) {
      int32_t e = 0;
      if (!read_i32_at(co.aux + (size_t)k, &e) || e < 0 || e >= src_len)
        return false;
      (*out)[(size_t)k] = e;
    }
    return true;
  };
  const auto is_injective = [](const vector<int32_t>& idx) {
    if (idx.size() <= 1) return true;
    vector<int32_t> s = idx;
    std::sort(s.begin(), s.end());
    return std::adjacent_find(s.begin(), s.end()) == s.end();
  };
  vector<OpId> entry;
  const size_t n_orig_ops = m.num_ops();
  vector<vector<OpId>> repl(n_orig_ops);
  vector<uint8_t> claimed_ops(n_orig_ops, 0);
  Remap rm;
  int n = 0;
  for (OpId oi : I.ops) {
    if (has_flag(claimed_ops, oi.v)) continue;
    const Op g2 = m.op(oi);
    if (!is_gather2(g2) || op_tree_has_dyn(m, g2, I.region_has_dyn)) continue;
    ValueId src2 = m.in(g2, 0);
    vector<int32_t> idx2;
    if (!const_gather_indices(g2, len(m, src2), &idx2)) continue;
    // Look through size- and element-type-preserving Reshape / Copy to an
    // underlying Gather.
    ValueId cur = src2;
    vector<ValueId> chain_vals{src2};
    vector<OpId> hop_ops;
    for (int hop = 0; hop < 4; ++hop) {
      const OpId d = I.def(cur);
      if (!d.valid()) break;
      const Op op = m.op(d);
      if (op.kind == OpKind::Reshape || op.kind == OpKind::Copy) {
        if (op.n_in != 1 || op.n_out != 1) break;
        const ValueId next = m.in(op, 0);
        const Type tc = m.type(cur), tn = m.type(next);
        if (tc.size() != tn.size() || tc.elem != tn.elem) break;
        hop_ops.push_back(d);
        cur = next;
        chain_vals.push_back(cur);
        continue;
      }
      break;
    }
    const OpId g1_id = I.def(cur);
    if (!g1_id.valid() || m.op(g1_id).kind != OpKind::Gather ||
        has_flag(claimed_ops, g1_id.v))
      continue;
    if (std::any_of(hop_ops.begin(), hop_ops.end(),
                    [&](OpId h) { return has_flag(claimed_ops, h.v); }))
      continue;
    const Op g1 = m.op(g1_id);
    const ValueId x = m.in(g1, 0);
    const ValueId out = m.out(g2, 0);
    const Type ot = m.type(out);
    if (m.type(x).rank != 1 || m.type(x).elem != m.type(cur).elem ||
        m.type(cur).elem != ot.elem)
      continue;
    const RegionId xr = I.region_of(x);
    if (!xr.valid() || !I.within(I.op_region[oi.v], xr)) continue;
    vector<int32_t> idx1;
    if (!const_gather_indices(g1, len(m, x), &idx1)) continue;
    bool bounds_ok = (int64_t)idx1.size() == len(m, cur);
    for (size_t k = 0; bounds_ok && k < idx2.size(); ++k)
      bounds_ok = idx2[k] >= 0 && (size_t)idx2[k] < idx1.size();
    if (!bounds_ok) continue;
    const bool active_default = I.act(x);
    bool place_at_g1 = false;
    if (active_default) {
      if (!is_injective(idx1) || !is_injective(idx2)) continue;
      if (I.op_region[g1_id.v] != I.op_region[oi.v] ||
          std::any_of(hop_ops.begin(), hop_ops.end(), [&](OpId h) {
            return I.op_region[h.v] != I.op_region[oi.v];
          }))
        continue;
      // Proof A: sole-use intermediate alias classes -> place fused Gather at
      // g1's exact position (preserving x_bar accumulation order even if x has
      // other consumers).
      ValueId fan;
      uint32_t fan_root = UINT32_MAX;
      int multi_classes = 0;
      for (ValueId v : chain_vals) {
        const uint32_t vr = alias.find(v);
        if (alias.uses(v) != 1 && vr != fan_root) {
          fan = v;
          fan_root = vr;
          ++multi_classes;
        }
      }
      if (multi_classes == 0) {
        place_at_g1 = true;
      } else if (multi_classes == 1 && alias.uses(x) == 1) {
        // Proof B: x's alias class has sole use (g1 only) and one intermediate
        // alias class `fan_root` fans out to pairwise-disjoint constant
        // Gather/Extract consumers in the same region -> each x_bar slot is
        // written at most once.
        auto check_disjoint = [&]() {
          if (alias.is_result(fan)) return false;
          vector<uint8_t> touched((size_t)len(m, fan), 0);
          auto mark = [&](int64_t e) {
            if (e < 0 || (size_t)e >= touched.size() || touched[(size_t)e])
              return false;
            touched[(size_t)e] = 1;
            return true;
          };
          for (const auto& usr : alias.uses_of_root(fan_root)) {
            const OpId uoi = usr.first;
            if (usr.second != 0 || I.op_region[uoi.v] != I.op_region[g1_id.v])
              return false;
            const Op uop = m.op(uoi);
            const ValueId u_in = m.in(uop, 0);
            if (len(m, u_in) != len(m, fan)) return false;
            if (uop.kind == OpKind::Gather) {
              vector<int32_t> uidx;
              if (!const_gather_indices(uop, len(m, u_in), &uidx) ||
                  !is_injective(uidx))
                return false;
              for (int32_t e : uidx)
                if (!mark(e)) return false;
            } else if (uop.kind == OpKind::Extract && uop.n_in >= 2) {
              if (!mark(extract_const_idx(m, I, uop))) return false;
            } else {
              return false;
            }
          }
          return true;
        };
        if (!check_disjoint()) continue;
      } else {
        continue;
      }
    }
    vector<int32_t> comp(idx2.size());
    bool run = true;
    for (size_t k = 0; k < idx2.size(); ++k) {
      comp[k] = idx1[(size_t)idx2[k]];
      if (k > 0 && comp[k] != comp[k - 1] + 1) run = false;
    }
    auto claim_chain = [&](vector<OpId> seq) {
      if (place_at_g1) {
        repl[g1_id.v] = std::move(seq);
        claimed_ops[g1_id.v] = 1;
        repl[oi.v].clear();
        for (OpId h : hop_ops) {
          repl[h.v].clear();
          claimed_ops[h.v] = 1;
        }
      } else {
        repl[oi.v] = std::move(seq);
      }
      claimed_ops[oi.v] = 1;
    };
    const bool identity_ok = run && comp[0] == 0 &&
                             (int64_t)comp.size() == len(m, x) &&
                             same_shape_flags(m.type(x), ot) &&
                             (!active_default || alias.uses(x) == 1);
    if (identity_ok) {
      claim_chain({});
      rm.set(out, x);
      ++n;
      continue;
    }
    const int64_t need = run ? 1 : (int64_t)comp.size();
    if (rem_doubles && need > *rem_doubles) continue;
    if (rem_doubles) *rem_doubles -= need;
    const Type gt =
        ot.rank == 1 ? ot
                     : vec_type((int64_t)comp.size(), ot.elem, static_flag(ot));
    const ValueId gv = ot.rank == 1 ? out : add_value(m, gt);
    const ValueId idx_c = run ? emit_i32_const(m, (double)comp[0], entry)
                              : emit_ivec_const(m, comp, entry);
    vector<OpId> seq{add_op(m, OpKind::Gather, 0, {x, idx_c}, {gv}, 0,
                            run ? kGatherRun : 0)};
    if (gv != out) seq.push_back(add_op(m, OpKind::Reshape, 0, {gv}, {out}));
    claim_chain(std::move(seq));
    ++n;
  }
  if (!n) return 0;
  rewrite_regions(m, m.functions[fn_idx].body, [&](OpId oi, vector<OpId>& ops) {
    if (has_flag(claimed_ops, oi.v))
      ops.insert(ops.end(), repl[oi.v].begin(), repl[oi.v].end());
    else
      ops.push_back(oi);
  });
  prepend_ops(m, m.functions[fn_idx].body, entry);
  if (!rm.empty()) apply_remap(m, fn_idx, rm);
  return n;
}

}  // namespace

namespace pass_detail {

int run_trip_slice_and_gather_rewrites(Module& m, uint32_t fn_idx,
                                       const PassOptions& opt, PassStats* stats,
                                       PrepEvalBudget* budget,
                                       const SpecOpMap* spec_by_op,
                                       vector<uint8_t>* failed_spec,
                                       int64_t* rem_evals_io,
                                       int64_t* rem_doubles_io) {
  int64_t local_evals =
      budget ? std::max<int64_t>(0, budget->max_eval_ops - budget->eval_ops)
             : PrepEvalBudget::kDefaultMaxEvalOps;
  int64_t local_doubles =
      budget ? std::max<int64_t>(
                   0, budget->max_table_bytes - budget->table_bytes) /
                   (int64_t)sizeof(double)
             : PrepEvalBudget::kDefaultMaxTableBytes / (int64_t)sizeof(double);
  const int64_t init_evals = local_evals;
  const int64_t init_doubles = local_doubles;
  int64_t& rem_evals = rem_evals_io ? *rem_evals_io : local_evals;
  int64_t& rem_doubles = rem_doubles_io ? *rem_doubles_io : local_doubles;

  vector<uint8_t> spec_helped;
  // Hoist per-trip vector ops over data tables and collapse copy loops to one
  // Gather (innermost loops first so nested loops can collapse bottom-up).
  vector<OpId> fors;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    if (m.op(oi).kind == OpKind::For) fors.push_back(oi);
  });
  int slice_changes = 0;
  std::optional<FnInfo> cached_I;
  std::optional<AliasClasses> cached_alias;
  const auto ensure_I = [&]() -> const FnInfo& {
    if (!cached_I) cached_I = analyze(m, fn_idx, /*activity=*/true);
    return *cached_I;
  };
  const auto record_change = [&](int delta) {
    if (!delta) return false;
    cached_I.reset();
    cached_alias.reset();
    slice_changes += delta;
    return true;
  };
  const vector<uint8_t> reg_dyn =
      compute_region_has_dyn(m, m.functions[fn_idx].body);
  for (auto it = fors.rbegin(); it != fors.rend(); ++it) {
    if (op_tree_has_dyn(m, m.op(*it), reg_dyn)) continue;
    const int h = hoist_trip_slices(m, fn_idx, *it, ensure_I(), cached_alias);
    if (record_change(h)) dead_code(m, fn_idx);
    const int g = gather_copy_loop(m, fn_idx, *it, ensure_I(), opt, &rem_evals,
                                   &rem_doubles, cached_alias);
    record_change(g);
    if ((h || g) && spec_by_op) {
      const size_t sid = spec_by_op->get(it->v);
      if (sid != ~size_t{0}) {
        if (sid >= spec_helped.size()) spec_helped.resize(sid + 1, 0);
        spec_helped[sid] = 1;
      }
    }
  }
  if (failed_spec && spec_by_op) {
    bool any_failed = false;
    for (size_t sid : spec_by_op->sids) {
      if (sid >= spec_helped.size() || !spec_helped[sid]) {
        if (sid >= failed_spec->size()) failed_spec->resize(sid + 1, 0);
        (*failed_spec)[sid] = 1;
        any_failed = true;
      }
    }
    if (any_failed) return 0;
  }
  if (slice_changes || !spec_by_op) {
    slice_changes += fuse_const_gathers(m, fn_idx, &rem_doubles);
    if (slice_changes) run_dead_code(m, fn_idx, stats);
  }
  if (budget && !rem_evals_io && !rem_doubles_io) {
    budget->eval_ops += std::max<int64_t>(0, init_evals - rem_evals);
    budget->table_bytes += std::max<int64_t>(0, init_doubles - rem_doubles) *
                           (int64_t)sizeof(double);
  }
  return slice_changes;
}

int loop_data_tables_with_budget(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt,
                                 const LoopTableOptions& topt, PassStats* stats,
                                 PrepEvalBudget* budget) {
  if (fn_idx >= m.functions.size()) return 0;
  LoopTableOptions eff_topt = topt;
  if (budget) {
    eff_topt.max_evals =
        std::min(topt.max_evals, budget->remaining_record_evals());
    eff_topt.cap_bytes =
        std::min(topt.cap_bytes, budget->remaining_record_table_bytes());
  }
  Recorder rec(m, fn_idx, opt, eff_topt, stats);
  rec.record();
  const bool has_spec = rec.has_speculative();
  Module snap;
  PassStats snap_stats;
  if (has_spec) {
    snap = m;
    if (stats) snap_stats = *stats;
  }
  // Share one evaluation budget across all follow-on attempts (including a
  // retry after speculative rollback); table-double budget resets on rollback
  // since rolling back `m` discards the first attempt's tables.
  int64_t rem_evals = rec.remaining_evals();
  int64_t final_rem_doubles = rec.remaining_doubles();
  const auto run_post = [&](int total,
                            const vector<std::pair<size_t, OpId>>& spec_loops,
                            vector<uint8_t>* failed_spec) -> int {
    if (total) run_dead_code(m, fn_idx, stats);
    int64_t rem_doubles = rec.remaining_doubles();
    SpecOpMap spec_by_op;
    for (const auto& kv : spec_loops) spec_by_op.set(kv.second.v, kv.first);
    const int slice_changes = run_trip_slice_and_gather_rewrites(
        m, fn_idx, opt, stats, budget, has_spec ? &spec_by_op : nullptr,
        failed_spec, &rem_evals, &rem_doubles);
    if (failed_spec && has_any(*failed_spec)) return 0;
    final_rem_doubles = rem_doubles;
    return total + slice_changes;
  };
  vector<std::pair<size_t, OpId>> spec_loops;
  int total = rec.apply(has_spec ? &spec_loops : nullptr);
  vector<uint8_t> failed_spec;
  total = run_post(total, spec_loops, has_spec ? &failed_spec : nullptr);
  if (has_any(failed_spec)) {
    m = std::move(snap);
    if (stats) *stats = snap_stats;
    rec.drop_plans(failed_spec);
    total = rec.apply(nullptr);
    total = run_post(total, {}, nullptr);
  }
  if (budget) {
    const int64_t spent_evals = std::max<int64_t>(
        0, eff_topt.max_evals - std::max<int64_t>(0, rem_evals));
    const int64_t init_doubles = eff_topt.cap_bytes / (int64_t)sizeof(double);
    const int64_t spent_bytes = std::max<int64_t>(
        0, (init_doubles - final_rem_doubles) * (int64_t)sizeof(double));
    budget->record_eval_ops += spent_evals;
    budget->record_table_bytes += spent_bytes;
  }
  return total;
}

LoopDataSliceEvaluator::LoopDataSliceEvaluator(Module& m, uint32_t fn_idx,
                                               const FnInfo& I,
                                               const StageMap& stage,
                                               const PassOptions& opt,
                                               PrepEvalBudget* budget)
    : m_(m), fn_(fn_idx), I_(I), stage_(stage), budget_(budget) {
  resolve_data_ptr(m, opt, &data_, &data_size_);
}

LoopDataSliceEvaluator::~LoopDataSliceEvaluator() = default;

void LoopDataSliceEvaluator::reset() {
  ev_.reset();
  outer_done_.clear();
  outer_failed_.clear();
}

FoldEvaluator& LoopDataSliceEvaluator::ensure_ev() {
  if (!ev_) {
    const RegionId fn_body = m_.functions[fn_].body;
    const vector<OpId> top_ops = m_.region(fn_body).ops;
    ev_ =
        std::make_unique<FoldEvaluator>(m_, data_, top_ops, &budget_->eval_ops);
    outer_done_.assign(m_.num_ops(), 0);
    outer_failed_.assign(m_.num_ops(), 0);
  }
  return *ev_;
}

bool LoopDataSliceEvaluator::collect_slice(const vector<ValueId>& roots,
                                           RegionId body_r, ValueId iv,
                                           LoopDataSlice* out,
                                           size_t max_slice_ops) const {
  out->outer_ops.clear();
  out->inner_ops.clear();
  if (roots.empty()) return false;
  struct SliceFrame {
    ValueId v{};
    bool expanded = false;
  };
  const size_t max_steps = max_slice_ops * 4;
  size_t steps = 0;
  vector<uint8_t> visited(m_.types.size(), 0);
  size_t visited_count = 0;
  vector<uint8_t> emitted_ops(m_.num_ops(), 0);
  vector<SliceFrame> work;
  work.reserve(roots.size() * 4);
  for (ValueId target : roots) {
    if (!target.valid() || len(m_, target) != 1 ||
        stage_.of(target).kind == Stage::Gradient)
      return false;
    work.push_back({target, false});
  }
  while (!work.empty()) {
    if (++steps > max_steps || work.size() > max_slice_ops) return false;
    const SliceFrame fr = work.back();
    work.pop_back();
    if (fr.expanded) {
      const OpId d_id = I_.def(fr.v);
      if (d_id.valid() && !emitted_ops[d_id.v]) {
        emitted_ops[d_id.v] = 1;
        const RegionId dr = I_.region_of(fr.v);
        if (dr.valid() && I_.within(dr, body_r))
          out->inner_ops.push_back(d_id);
        else
          out->outer_ops.push_back(d_id);
      }
      continue;
    }
    if (visited[fr.v.v]) continue;
    visited[fr.v.v] = 1;
    if (++visited_count > max_slice_ops) return false;
    const OpId d_id = I_.def(fr.v);
    if (!d_id.valid()) {
      if (fr.v != iv) return false;
      continue;
    }
    const Op d = m_.op(d_id);
    if (d.kind == OpKind::Arg || d.kind == OpKind::Const) {
      if (d.kind == OpKind::Arg && !is_data_arg(m_, d, data_, data_size_))
        return false;
      work.push_back({fr.v, true});
      continue;
    }
    if (d.n_regions != 0 || !pure_kind(m_, d) || (d.flags & kMayThrow) != 0 ||
        stage_.of(fr.v).kind == Stage::Gradient) {
      return false;
    }
    if (work.size() + 1 + (size_t)d.n_in > max_slice_ops) return false;
    work.push_back({fr.v, true});
    for (int k = d.n_in - 1; k >= 0; --k) work.push_back({m_.in(d, k), false});
  }
  return true;
}

bool LoopDataSliceEvaluator::check_and_eval_outer(const vector<OpId>& outer_ops,
                                                  int64_t inner_cost) {
  int64_t uncached_outer = 0;
  for (OpId oi : outer_ops) {
    if (has_flag(outer_failed_, oi.v)) return false;
    if (!has_flag(outer_done_, oi.v)) ++uncached_outer;
  }
  if (!budget_->can_eval(uncached_outer + inner_cost)) return false;
  FoldEvaluator& fe = ensure_ev();
  for (OpId oi : outer_ops) {
    if (outer_done_[oi.v]) continue;
    if (outer_failed_[oi.v]) return false;
    if (!fe.run_one(oi)) {
      outer_failed_[oi.v] = 1;
      return false;
    }
    outer_done_[oi.v] = 1;
  }
  return true;
}

namespace {
template <class EvalOuter>
bool prepare_slice(const LoopDataSliceEvaluator& ev,
                   const vector<ValueId>& roots, RegionId body_r, ValueId iv,
                   int64_t N, bool require_inner, LoopDataSlice* slice,
                   PrepEvalBudget* budget, EvalOuter&& eval_outer) {
  if (N < 1 || !ev.budget().can_eval(N) ||
      !ev.collect_slice(roots, body_r, iv, slice) ||
      (require_inner && slice->inner_ops.empty()))
    return false;
  const int64_t inner_cost =
      N * std::max<int64_t>(1, (int64_t)slice->inner_ops.size());
  if (!eval_outer(slice->outer_ops, inner_cost)) return false;
  if (slice->inner_ops.empty()) budget->eval_ops += N;
  return true;
}

double neumaier_err(double a, double b, double s) {
  return (std::abs(a) >= std::abs(b)) ? ((a - s) + b) : ((b - s) + a);
}

bool run_slice_trip(FoldEvaluator& fe, const LoopDataSlice& slice, ValueId iv,
                    int64_t iv_i) {
  const double iv_val = (double)iv_i;
  fe.set(iv, &iv_val);
  for (OpId oi : slice.inner_ops)
    if (!fe.run_one(oi)) return false;
  return true;
}
}  // namespace

LoopDataEvalSummary LoopDataSliceEvaluator::eval_scalar_summary(
    ValueId root, RegionId body_r, ValueId iv, int64_t lo, int64_t N) {
  LoopDataEvalSummary res;
  LoopDataSlice slice;
  const auto eo = [this](const vector<OpId>& ops, int64_t c) {
    return check_and_eval_outer(ops, c);
  };
  if (!prepare_slice(*this, {root}, body_r, iv, N, false, &slice, budget_, eo))
    return res;
  FoldEvaluator& fe = ensure_ev();

  // Neumaier compensated sum across iv = lo .. lo + N - 1.
  double sum = 0.0;
  double comp = 0.0;
  double sum_abs = 0.0;
  for (int64_t t = 0; t < N; ++t) {
    if (!run_slice_trip(fe, slice, iv, lo + t)) return res;
    const double val = *fe.value(root);
    if (!std::isfinite(val)) {
      res.all_finite = false;
    } else {
      if (val == 0.0)
        res.any_zero = true;
      else
        res.all_zero = false;
      if (val > 0.0) res.any_pos = true;
      if (val < 0.0) res.any_neg = true;
      const double aval = std::abs(val);
      res.max_abs = std::max(res.max_abs, aval);
      sum_abs += aval;
      const double next = sum + val;
      comp += neumaier_err(sum, val, next);
      sum = next;
    }
    if (val != 0.0) {
      ++res.true_count;
      if (t == 0) res.first_true = true;
    }
  }
  const double sum_hi = sum + comp;
  double sum_lo = 0.0;
  if (std::isfinite(sum_hi) && std::isfinite(sum) && std::isfinite(comp)) {
    sum_lo = neumaier_err(sum, comp, sum_hi);
    if (!std::isfinite(sum_lo)) sum_lo = 0.0;
  }
  res.sum = sum_hi;
  res.comp = sum_lo;
  res.sum_abs = sum_abs;
  res.ok = true;
  return res;
}

bool LoopDataSliceEvaluator::eval_any_conjunction(const vector<ValueId>& roots,
                                                  RegionId body_r, ValueId iv,
                                                  int64_t lo, int64_t N,
                                                  bool* any_true) {
  *any_true = false;
  LoopDataSlice slice;
  const auto eo = [this](const vector<OpId>& ops, int64_t c) {
    return check_and_eval_outer(ops, c);
  };
  if (!prepare_slice(*this, roots, body_r, iv, N, false, &slice, budget_, eo))
    return false;
  FoldEvaluator& fe = ensure_ev();
  for (int64_t t = 0; t < N; ++t) {
    if (!run_slice_trip(fe, slice, iv, lo + t)) return false;
    bool all_t = true;
    for (ValueId target : roots)
      if (*fe.value(target) == 0.0) {
        all_t = false;
        break;
      }
    if (all_t) {
      *any_true = true;
      return true;
    }
  }
  return true;
}

bool LoopDataSliceEvaluator::eval_partition(ValueId cond, RegionId body_r,
                                            ValueId iv, int64_t lo, int64_t N,
                                            vector<int32_t>* idx_true,
                                            vector<int32_t>* idx_false) {
  idx_true->clear();
  idx_false->clear();
  LoopDataSlice slice;
  const auto eo = [this](const vector<OpId>& ops, int64_t c) {
    return check_and_eval_outer(ops, c);
  };
  if (!prepare_slice(*this, {cond}, body_r, iv, N, true, &slice, budget_, eo))
    return false;
  FoldEvaluator& fe = ensure_ev();
  idx_true->reserve((size_t)N);
  idx_false->reserve((size_t)N);
  for (int64_t t = 0; t < N; ++t) {
    const int64_t iv_i = lo + t;
    if (!run_slice_trip(fe, slice, iv, iv_i)) return false;
    if (*fe.value(cond) != 0.0)
      idx_true->push_back((int32_t)iv_i);
    else
      idx_false->push_back((int32_t)iv_i);
  }
  return true;
}

}  // namespace pass_detail

int pass_loop_data_tables(Module& m, uint32_t fn_idx, const PassOptions& opt,
                          const LoopTableOptions& topt, PassStats* stats) {
  return pass_detail::loop_data_tables_with_budget(m, fn_idx, opt, topt, stats,
                                                   nullptr);
}

int pass_hoist_trip_slices_and_gathers(Module& m, uint32_t fn_idx,
                                       const PassOptions& opt,
                                       PassStats* stats) {
  pass_detail::PrepEvalBudget budget;
  return pass_detail::run_trip_slice_and_gather_rewrites(m, fn_idx, opt, stats,
                                                         &budget);
}

namespace {

bool data_pure_subtree(const Module& m, const Op& op) {
  return pure_subtree(m, op, /*allow_throw=*/true, /*allow_reject=*/false,
                      /*allow_check_index=*/true);
}

// Like data_pure_subtree, but also permits OpKind::Reject (throwing domain
// checks) for zero-table check-loop elimination and O(1) data reductions.
bool data_check_only_subtree(const Module& m, const Op& op) {
  return pure_subtree(m, op, /*allow_throw=*/true, /*allow_reject=*/true,
                      /*allow_check_index=*/true);
}

bool slices_bitwise_equal(const double* a, const double* b, int64_t n) {
  for (int64_t k = 0; k < n; ++k)
    if (bits_of(a[k]) != bits_of(b[k])) return false;
  return true;
}

class LoopDataHoistAndSpec {
 public:
  LoopDataHoistAndSpec(Module& m, uint32_t fn_idx, const PassOptions& opt,
                       PassStats* stats, const StageMap& stage,
                       PrepEvalBudget* budget)
      : m_(m), fn_(fn_idx), stats_(stats), stage_(stage), budget_(budget) {
    resolve_data_ptr(m, opt, &data_, &data_size_);
  }

  int run() {
    if (budget_->eval_ops >= budget_->max_eval_ops) return 0;
    const RegionId body = m_.functions[fn_].body;
    reg_dyn_ = compute_region_has_dyn(m_, body);
    {
      const vector<OpId> top_ops = m_.region(body).ops;
      ev_ = std::make_unique<FoldEvaluator>(m_, data_, top_ops,
                                            &budget_->eval_ops);
      Scope root;
      root.T = 1;
      root.tuples.push_back({});
      auto record_uniform = [&](ValueId y) {
        ValEntry ve;
        ve.uniform = true;
        ve.elem_len = len(m_, y);
        ve.iv_deps = 0;
        ve.data = ev_->copy(y);
        root.local_vals.emplace(y.v, std::move(ve));
      };
      // Populate all 0-input Const and valid Data Arg ops across the function.
      walk_region(m_, body, [&](OpId oi, RegionId) {
        if (budget_->eval_ops >= budget_->max_eval_ops) return;
        const Op op = m_.op(oi);
        if (op.n_out != 1 || op_tree_has_dyn(m_, op, reg_dyn_)) return;
        const ValueId y = m_.out(op, 0);
        const bool is_const = op.kind == OpKind::Const;
        if ((is_const || is_data_arg(m_, op, data_, data_size_)) &&
            (ev_->has_prefilled(y) || ev_->run_one(oi))) {
          record_uniform(y);
          if (is_const) {
            if (y.v >= is_const_val_.size()) is_const_val_.resize(y.v + 1, 0);
            is_const_val_[y.v] = 1;
          }
        }
      });
      walk(body, root);
      ev_.reset();
    }
    if (uniform_op_folds_.empty() && use_const_repls_.empty() &&
        dead_checks_.empty() && table_cands_.empty())
      return 0;
    return apply_rewrites();
  }

 private:
  struct LoopFrame {
    OpId loop_op{};
    ValueId iv{};
    int64_t lo = 0;
    int64_t hi = 0;
    int64_t trip = 0;
  };

  struct ValEntry {
    bool uniform = false;
    int heavy_count = 0;
    int64_t elem_len = 0;
    uint64_t iv_deps = 0;
    int cone_cost = 0;
    vector<double> data;
  };

  struct Scope {
    const Scope* parent = nullptr;
    bool inherit_nonuniform = true;
    // True iff every op walked in this scope is guaranteed effect-free and
    // non-throwing (either intrinsically pure/nothrow or proved/folded cleanly
    // across all active tuples).
    bool all_ops_clean = true;
    int64_t T = 1;
    vector<int32_t> parent_map;
    vector<LoopFrame> loops;
    vector<std::array<int64_t, PrepEvalBudget::kMaxLoopDepth>> tuples;
    mutable std::unordered_map<uint32_t, ValEntry> local_vals;
  };

  struct UseConstRepl {
    OpId user{};
    int operand_idx = 0;
    Type type{};
    vector<double> val;
  };

  struct TableCand {
    OpId oi{};
    ValueId y{};
    RegionId region{};
    vector<LoopFrame> deps;
    vector<double> table;
    int64_t entries = 0;
    int64_t elem_len = 0;
    int cone_cost = 0;
  };

  static constexpr int64_t kMaxDenseElems = 65536;

  // Unified streaming accumulator for O(L) uniformity detection with lazy
  // promotion to a bounded dense (T * L) buffer only on the first mismatch.
  struct StreamAcc {
    enum class State : uint8_t { Empty, Uniform, Dense, Unavailable };
    State state = State::Empty;
    int64_t elem_len = 0;
    int64_t total_T = 0;
    vector<double> data;

    StreamAcc() = default;
    StreamAcc(int64_t T, int64_t L) : elem_len(L), total_T(T) {}

    void push_seq(int64_t t, const double* src, int64_t* dense_elems_used) {
      if (state == State::Unavailable || elem_len <= 0 || total_T <= 0) {
        state = State::Unavailable;
        return;
      }
      if (state == State::Empty) {
        data.assign(src, src + elem_len);
        state = State::Uniform;
        return;
      }
      if (state == State::Uniform) {
        if (slices_bitwise_equal(data.data(), src, elem_len)) return;
        const int64_t rem = kMaxDenseElems - *dense_elems_used;
        if (rem <= 0 || total_T > rem / elem_len) {
          data.clear();
          state = State::Unavailable;
          return;
        }
        const int64_t need = total_T * elem_len;
        *dense_elems_used += need;
        vector<double> dense((size_t)need);
        for (int64_t i = 0; i < t; ++i)
          std::copy_n(data.data(), elem_len, dense.data() + i * elem_len);
        std::copy_n(src, elem_len, dense.data() + t * elem_len);
        data = std::move(dense);
        state = State::Dense;
        return;
      }
      std::copy_n(src, elem_len, data.data() + t * elem_len);
    }
  };

  const ValEntry* lookup(ValueId v, const Scope& sc) const {
    auto it = sc.local_vals.find(v.v);
    if (it != sc.local_vals.end()) return &it->second;
    if (sc.parent == nullptr) return nullptr;
    const ValEntry* pv = lookup(v, *sc.parent);
    if (pv == nullptr) return nullptr;
    if (pv->uniform) return pv;
    if (!sc.inherit_nonuniform || sc.T <= 0 || pv->elem_len <= 0)
      return nullptr;
    // Stream parent non-uniform entry along sc.parent_map in O(L) unless a
    // mismatch promotes it to a bounded dense buffer.
    StreamAcc acc(sc.T, pv->elem_len);
    int64_t dense_used = 0;
    for (int64_t t = 0; t < sc.T; ++t) {
      const int32_t pt = sc.parent_map[(size_t)t];
      acc.push_seq(t, pv->data.data() + (int64_t)pt * pv->elem_len,
                   &dense_used);
      if (acc.state == StreamAcc::State::Unavailable) return nullptr;
    }
    if (acc.state != StreamAcc::State::Uniform &&
        acc.state != StreamAcc::State::Dense)
      return nullptr;
    const bool is_unif = acc.state == StreamAcc::State::Uniform;
    ValEntry proj{is_unif,
                  is_unif ? 0 : pv->heavy_count,
                  pv->elem_len,
                  is_unif ? 0ULL : pv->iv_deps,
                  is_unif ? 0 : pv->cone_cost,
                  std::move(acc.data)};
    auto [ins_it, _] = sc.local_vals.emplace(v.v, std::move(proj));
    return &ins_it->second;
  }

  void set_ev_for_tuple(ValueId v, const ValEntry& ve, int64_t t) {
    if (ve.uniform)
      ev_->set(v, ve.data.data());
    else
      ev_->set(v, ve.data.data() + t * ve.elem_len);
  }

  bool can_replace_use_with_const(ValueId old_v, const ValEntry& ve) const {
    if (!ve.uniform || has_flag(is_const_val_, old_v.v)) return false;
    const Type& t = m_.type(old_v);
    if (t.flags & kStaticVar) return false;
    if (ve.elem_len <= 0 || ve.elem_len > 64) return false;
    return valid_const_elements(t.elem, ve.data.data(), ve.elem_len);
  }

  void maybe_replace_uniform_operands(OpId oi, const Op& op, const Scope& sc,
                                      int first_operand = 0) {
    for (int k = first_operand; k < op.n_in; ++k) {
      const ValueId in_v = m_.in(op, k);
      const ValEntry* ve = lookup(in_v, sc);
      if (ve && can_replace_use_with_const(in_v, *ve)) {
        use_const_repls_.push_back({oi, k, m_.type(in_v), ve->data});
      }
    }
  }

  static bool is_heavy_data_op(const Op& op) {
    switch (op.kind) {
      case OpKind::Extract:
      case OpKind::Gather:
      case OpKind::Select:
      case OpKind::Unary:
      case OpKind::CallKernel:
      case OpKind::Reduce:
      case OpKind::For:
      case OpKind::If:
      case OpKind::While:
        return true;
      default:
        return false;
    }
  }

  void try_record_table_cand(OpId oi, const Op& op, RegionId r,
                             const ValEntry& ve, const Scope& sc) {
    if (ve.uniform || ve.iv_deps == 0 || op.n_out != 1) return;
    const ValueId y = m_.out(op, 0);
    const Type& yt = m_.type(y);
    if (ve.elem_len <= 0) return;
    // Never replace pure integer arithmetic or a single direct Extract(data,
    // affine_iv) with a duplicate constant table: require either an expensive
    // op (Unary/CallKernel/Reduce/For/If/While) or >= 2 heavy ops (e.g.
    // indirect Gather/Extract, Extract + Cmp/Select/Cast).
    const bool always_worth =
        is_heavy_data_op(op) && op.kind != OpKind::Extract &&
        op.kind != OpKind::Gather && op.kind != OpKind::Select;
    if (!always_worth && ve.heavy_count < 2) return;

    auto try_build = [&](uint64_t mask, TableCand* out) -> bool {
      vector<int> dims;
      for (size_t d = 0; d < sc.loops.size(); ++d) {
        if (!((mask >> d) & 1ULL)) continue;
        const LoopFrame& lf = sc.loops[d];
        if (m_.type(lf.iv).elem != Elem::I32 || lf.trip <= 0) return false;
        dims.push_back((int)d);
      }
      if (dims.empty()) return false;
      const int64_t max_tuples = dims.size() == 1 ? budget_->max_1d_tuples
                                                  : budget_->max_nested_tuples;
      const int64_t max_bytes = dims.size() == 1
                                    ? budget_->max_1d_table_bytes
                                    : budget_->max_per_loop_table_bytes;
      int64_t P = 1;
      for (int d : dims) {
        const int64_t trip = sc.loops[(size_t)d].trip;
        if (P > max_tuples / trip) return false;
        P *= trip;
      }
      if (P < 2 || P > max_tuples) return false;
      // Only table-ize if the replaced cone is strictly heavier than the
      // flat-index + lookup ops we would emit (except for expensive ops).
      const int idx_cost = (int)dims.size() * 2 + (ve.elem_len > 1 ? 1 : 0);
      if (!always_worth && ve.cone_cost <= idx_cost) return false;
      if (P > max_bytes / ((int64_t)sizeof(double) * ve.elem_len)) return false;
      const int64_t cand_bytes = P * ve.elem_len * (int64_t)sizeof(double);
      if (budget_->table_bytes + reserved_table_bytes_ + cand_bytes >
          budget_->max_table_bytes)
        return false;
      vector<double> tbl((size_t)(P * ve.elem_len), 0.0);
      vector<uint8_t> filled((size_t)P, 0);
      for (int64_t t = 0; t < sc.T; ++t) {
        int64_t slot = 0;
        for (int d : dims) {
          const LoopFrame& lf = sc.loops[(size_t)d];
          const int64_t off = sc.tuples[(size_t)t][(size_t)d] - lf.lo;
          if (off < 0 || off >= lf.trip) return false;
          slot = slot * lf.trip + off;
        }
        const double* src = ve.data.data() + t * ve.elem_len;
        if (!valid_const_elements(yt.elem, src, ve.elem_len)) return false;
        double* dst = tbl.data() + slot * ve.elem_len;
        if (filled[(size_t)slot]) {
          for (int64_t k = 0; k < ve.elem_len; ++k)
            if (bits_of(dst[k]) != bits_of(src[k])) return false;
        } else {
          std::copy_n(src, ve.elem_len, dst);
          filled[(size_t)slot] = 1;
        }
      }
      out->oi = oi;
      out->y = y;
      out->region = r;
      out->deps.clear();
      for (int d : dims) out->deps.push_back(sc.loops[(size_t)d]);
      out->table = std::move(tbl);
      out->entries = P;
      out->elem_len = ve.elem_len;
      out->cone_cost = ve.cone_cost;
      return true;
    };

    auto commit = [&](uint64_t mask) {
      TableCand cand;
      if (!try_build(mask, &cand)) return false;
      reserved_table_bytes_ +=
          (int64_t)cand.table.size() * (int64_t)sizeof(double);
      table_cands_.push_back(std::move(cand));
      return true;
    };
    if (commit(ve.iv_deps)) return;
    // Retry with all loops that actually vary across sc.tuples.
    uint64_t all_varying = 0;
    for (size_t d = 0; d < sc.loops.size(); ++d) {
      const int64_t v0 = sc.tuples[0][d];
      for (int64_t t = 1; t < sc.T; ++t) {
        if (sc.tuples[(size_t)t][d] != v0) {
          all_varying |= (1ULL << d);
          break;
        }
      }
    }
    if (all_varying != ve.iv_deps) commit(all_varying);
  }

  struct OpReads {
    vector<ValueId> ids;
    vector<const ValEntry*> vals;
    bool all_uniform = true;
    uint64_t deps = 0;
  };

  void walk(RegionId r, Scope& sc) {
    if (sc.T <= 0) return;
    if (budget_->eval_ops >= budget_->max_eval_ops) {
      sc.all_ops_clean = false;
      return;
    }
    bool can_drop_top_check = (r == m_.functions[fn_].body && sc.loops.empty());
    for (OpId oi : m_.region(r).ops) {
      if (budget_->eval_ops >= budget_->max_eval_ops) {
        sc.all_ops_clean = false;
        return;
      }
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield || op.kind == OpKind::Const ||
          op.kind == OpKind::Arg)
        continue;
      if (can_drop_top_check && op.kind == OpKind::If && op.n_out == 0 &&
          !(op.law & kIfPushBit) && !(op.flags & kKeepUnread) &&
          !op_tree_has_dyn(m_, op, reg_dyn_) &&
          data_check_only_subtree(m_, op)) {
        OpReads reads;
        bool ok_reads = lookup_op_reads(op, sc, &reads) && reads.all_uniform;
        for (size_t k = 0; ok_reads && k < reads.ids.size(); ++k)
          if (stage_.of(reads.ids[k]).kind == Stage::Gradient) ok_reads = false;
        if (ok_reads) {
          set_ev_reads(reads, 0);
          int64_t budget = eval_budget();
          if (ev_->run_counted(oi, &budget)) {
            dead_checks_.push_back(oi);
            continue;
          }
          // Keep throwing (or over-budget) check intact and stop dropping
          // subsequent top-level checks past it.
          can_drop_top_check = false;
        }
      }
      walk_op(oi, op, r, sc);
    }
  }

  bool is_intrinsically_clean_leaf(const Op& op) const {
    if (op.n_regions != 0 || op.kind == OpKind::CheckIndex) return false;
    if (op.flags & (kMayThrow | kEffect | kKeepUnread)) return false;
    if (calls_checked_math(op)) return false;
    return pure_kind(m_, op);
  }

  // Structural no-throw / no-effect proof for an unexpanded control op:
  // applies the same calls_checked_math exclusions as
  // is_intrinsically_clean_leaf across nested regions and rejects unexpanded
  // While loops (which are not proven terminating).
  bool is_intrinsically_clean_subtree(const Op& root) const {
    if (root.flags & (kMayThrow | kEffect | kKeepUnread)) return false;
    if (root.kind == OpKind::For && (root.law & (kForReverse | kLoopPushTrip)))
      return false;
    if (root.kind == OpKind::If && (root.law & kIfPushBit)) return false;
    if (root.kind == OpKind::While) return false;
    for (int k = 0; k < root.n_regions; ++k) {
      for (OpId oi : m_.region(root, k).ops) {
        const Op x = m_.op(oi);
        if (x.kind == OpKind::Yield || x.kind == OpKind::Const ||
            x.kind == OpKind::Arg)
          continue;
        if (is_control(x.kind)) {
          if (!is_intrinsically_clean_subtree(x)) return false;
          continue;
        }
        if (!is_intrinsically_clean_leaf(x)) return false;
      }
    }
    return true;
  }

  void walk_op(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if (op_tree_has_dyn(m_, op, reg_dyn_)) {
      sc.all_ops_clean = false;
      return;
    }
    if (op.kind == OpKind::CheckIndex) {
      const ValueId in_v = m_.in(op, 0);
      const ValEntry* idx_v = lookup(in_v, sc);
      const double bound = (double)(int64_t)op.aux;
      if (idx_v) {
        bool all_ok = true;
        const int64_t n_chk = idx_v->uniform ? 1 : sc.T;
        for (int64_t t = 0; t < n_chk && all_ok; ++t) {
          const double raw = idx_v->data[(size_t)t];
          all_ok = (raw >= 1.0 && raw <= bound);
        }
        if (all_ok) {
          if (op.n_out == 0) {
            dead_checks_.push_back(oi);
            return;
          }
          const ValueId out_v = m_.out(op, 0);
          sc.local_vals[out_v.v] = *idx_v;
          if (idx_v->uniform && valid_const_elements(m_.type(out_v).elem,
                                                     idx_v->data.data(), 1)) {
            add_uniform_fold(oi.v, vector<vector<double>>{idx_v->data});
            return;
          }
          if (same_shape_flags(m_.type(out_v), m_.type(in_v))) {
            check_remaps_.set(out_v, in_v);
            dead_checks_.push_back(oi);
            return;
          }
          // Check passed on all active tuples even though output type differs.
          return;
        }
      }
      sc.all_ops_clean = false;
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }

    switch (op.kind) {
      case OpKind::If:
        walk_if(oi, op, sc);
        return;
      case OpKind::For:
        walk_for(oi, op, r, sc);
        return;
      case OpKind::While:
        walk_while(oi, op, sc);
        return;
      default:
        break;
    }

    bool eval_succeeded = false;
    if (!eval_leaf_op(oi, op, r, sc, &eval_succeeded))
      maybe_replace_uniform_operands(oi, op, sc);
    if (!eval_succeeded && !is_intrinsically_clean_leaf(op))
      sc.all_ops_clean = false;
  }

  bool eval_leaf_op(OpId oi, const Op& op, RegionId r, Scope& sc,
                    bool* eval_succeeded = nullptr) {
    if (!pure_kind(m_, op) || op.n_out == 0) return false;
    bool all_uniform = true;
    int heavy = is_heavy_data_op(op) ? 1 : 0;
    uint64_t deps = 0;
    int max_in_cone = 0, sum_in_cone = 0;
    vector<const ValEntry*> ins((size_t)op.n_in, nullptr);
    for (int k = 0; k < op.n_in; ++k) {
      const ValEntry* ve = lookup(m_.in(op, k), sc);
      if (!ve) return false;
      ins[(size_t)k] = ve;
      if (!ve->uniform) {
        all_uniform = false;
        heavy = std::min(100, heavy + ve->heavy_count);
        deps |= ve->iv_deps;
        sum_in_cone += ve->cone_cost;
        max_in_cone = std::max(max_in_cone, ve->cone_cost);
      }
    }
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      const int64_t L = len(m_, y);
      if (stage_.of(y).kind == Stage::Gradient || L <= 0 ||
          (!all_uniform && L > budget_->max_value_elems))
        return false;
    }
    const int64_t n_eval = all_uniform ? 1 : sc.T;
    if (n_eval <= 0) return false;
    if (!all_uniform && budget_->eval_ops + sc.T > budget_->max_eval_ops)
      return false;
    vector<StreamAcc> accs = make_stream_accs(op, n_eval);
    int64_t dense_used = 0;
    for (int k = 0; k < op.n_in; ++k)
      if (ins[(size_t)k]->uniform)
        ev_->set(m_.in(op, k), ins[(size_t)k]->data.data());
    for (int64_t t = 0; t < n_eval; ++t) {
      for (int k = 0; k < op.n_in; ++k)
        if (!ins[(size_t)k]->uniform)
          set_ev_for_tuple(m_.in(op, k), *ins[(size_t)k], t);
      if (!ev_->run_one(oi)) return false;
      if (!push_ev_outs(op, accs, t, &dense_used)) return false;
    }
    if (eval_succeeded) *eval_succeeded = true;
    const int cone =
        all_uniform ? 0 : std::min(100, std::max(max_in_cone, sum_in_cone) + 1);
    bool outs_uniform = false;
    return record_stream_outputs(oi, op, r, accs, all_uniform ? 0 : heavy,
                                 all_uniform ? 0 : deps, cone, sc,
                                 &outs_uniform) ||
           outs_uniform;
  }

  const ValEntry* publish_stream_entry(ValueId y, StreamAcc& acc, int heavy,
                                       uint64_t deps, int cone, Scope& sc,
                                       vector<double>& uval, bool* all_uniform,
                                       bool* all_valid) const {
    if (acc.state == StreamAcc::State::Uniform) {
      if (!valid_const_elements(m_.type(y).elem, acc.data.data(), acc.elem_len))
        *all_valid = false;
      uval = acc.data;
      ValEntry ve{true, 0, acc.elem_len, 0, 0, std::move(acc.data)};
      return &sc.local_vals.insert_or_assign(y.v, std::move(ve)).first->second;
    }
    *all_uniform = false;
    if (acc.state == StreamAcc::State::Dense) {
      ValEntry ve{false, heavy, acc.elem_len, deps, cone, std::move(acc.data)};
      return &sc.local_vals.insert_or_assign(y.v, std::move(ve)).first->second;
    }
    return nullptr;
  }

  bool record_stream_outputs(OpId oi, const Op& op, RegionId r,
                             vector<StreamAcc>& accs, int heavy, uint64_t deps,
                             int cone, Scope& sc,
                             bool* all_uniform_out = nullptr) {
    bool all_uniform = op.n_out > 0, all_valid = true;
    vector<vector<double>> uvals((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      const ValEntry* stored =
          publish_stream_entry(y, accs[(size_t)j], heavy, deps, cone, sc,
                               uvals[(size_t)j], &all_uniform, &all_valid);
      if (stored && !stored->uniform && op.n_out == 1)
        try_record_table_cand(oi, op, r, *stored, sc);
    }
    if (all_uniform_out) *all_uniform_out = all_uniform;
    if (all_uniform && all_valid) {
      add_uniform_fold(oi.v, std::move(uvals));
      return true;
    }
    return false;
  }

  Scope make_child_scope(Scope& sc, const vector<int32_t>* subset = nullptr) {
    Scope child;
    child.parent = &sc;
    child.inherit_nonuniform = true;
    child.loops = sc.loops;
    if (subset) {
      child.T = (int64_t)subset->size();
      child.parent_map = *subset;
      child.tuples.reserve(subset->size());
      for (int32_t pt : *subset) child.tuples.push_back(sc.tuples[(size_t)pt]);
    } else {
      child.T = sc.T;
      child.parent_map.resize((size_t)sc.T);
      for (int64_t t = 0; t < sc.T; ++t)
        child.parent_map[(size_t)t] = (int32_t)t;
      child.tuples = sc.tuples;
    }
    return child;
  }

  void walk_if(OpId oi, const Op& op, Scope& sc) {
    const ValueId cond = m_.in(op, 0);
    const ValEntry* cv = lookup(cond, sc);
    if (!cv) {
      // Stage::Gradient condition: walk both arms conservatively with same
      // active tuples, leaving outputs unknown.
      for (int arm = 0; arm < 2; ++arm) {
        Scope child = make_child_scope(sc);
        walk(op.region_id(arm), child);
        if (!child.all_ops_clean) sc.all_ops_clean = false;
      }
      return;
    }

    vector<int32_t> then_idx, else_idx;
    for (int64_t t = 0; t < sc.T; ++t) {
      const double c = cv->uniform ? cv->data[0] : cv->data[(size_t)t];
      if (c != 0.0)
        then_idx.push_back((int32_t)t);
      else
        else_idx.push_back((int32_t)t);
    }

    if (else_idx.empty() || then_idx.empty()) {
      const bool take_then = else_idx.empty();
      const double cval = take_then ? 1.0 : 0.0;
      if (!has_flag(is_const_val_, cond.v))
        use_const_repls_.push_back({oi, 0, m_.type(cond), {cval}});
      const RegionId live_r = op.region_id(take_then ? 0 : 1);
      Scope child = make_child_scope(sc);
      walk(live_r, child);
      if (!child.all_ops_clean) sc.all_ops_clean = false;
      const std::optional<Op> yop = yield_of(m_, m_.region(live_r));
      if (yop) {
        for (int j = 0; j < op.n_out; ++j) {
          const ValEntry* yv = lookup(m_.in(*yop, j), child);
          if (yv) sc.local_vals[m_.out(op, j).v] = *yv;
        }
      }
      return;
    }

    // Both arms are reachable on different subsets of active tuples.
    Scope s_then = make_child_scope(sc, &then_idx);
    Scope s_else = make_child_scope(sc, &else_idx);
    walk(op.region_id(0), s_then);
    walk(op.region_id(1), s_else);
    const bool arms_clean = s_then.all_ops_clean && s_else.all_ops_clean;
    if (!arms_clean) {
      sc.all_ops_clean = false;
      return;
    }

    const std::optional<Op> yt = yield_of(m_, m_.region(op.region_id(0)));
    const std::optional<Op> ye = yield_of(m_, m_.region(op.region_id(1)));
    if (!yt || !ye) return;
    // Only delete the entire If when both reachable arms evaluated cleanly
    // without surviving unproven/throwing checks or effects.
    bool all_outs_uniform = op.n_out > 0 && arms_clean &&
                            !(op.flags & (kEffect | kKeepUnread)) &&
                            !(op.law & kIfPushBit) && data_pure_subtree(m_, op);
    bool all_outs_valid = true;
    vector<vector<double>> uvals((size_t)op.n_out);
    int64_t dense_used = 0;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId out_v = m_.out(op, j);
      const ValEntry* vt = lookup(m_.in(*yt, j), s_then);
      const ValEntry* ve = lookup(m_.in(*ye, j), s_else);
      const int64_t L = len(m_, out_v);
      if (!vt || !ve || L <= 0 || L > budget_->max_value_elems) {
        all_outs_uniform = false;
        continue;
      }
      // Fast path: both reachable arms produced bitwise-identical uniform
      // values -> publish in O(L) without dense materialization.
      if (vt->uniform && ve->uniform && vt->elem_len == L &&
          ve->elem_len == L &&
          slices_bitwise_equal(vt->data.data(), ve->data.data(), L)) {
        StreamAcc acc(sc.T, L);
        acc.state = StreamAcc::State::Uniform;
        acc.data = vt->data;
        publish_stream_entry(out_v, acc, 0, 0, 0, sc, uvals[(size_t)j],
                             &all_outs_uniform, &all_outs_valid);
        continue;
      }
      // Both then_idx and else_idx are non-empty, and either an arm is
      // non-uniform or the two uniform arms differ -> merged output is
      // strictly non-uniform; enforce aggregate dense cap across outputs.
      all_outs_uniform = false;
      const int64_t rem = kMaxDenseElems - dense_used;
      if (rem <= 0 || sc.T > rem / L) continue;
      dense_used += sc.T * L;
      StreamAcc acc(sc.T, L);
      acc.state = StreamAcc::State::Dense;
      acc.data.resize((size_t)(sc.T * L));
      auto scatter = [&](const vector<int32_t>& idxs, const ValEntry* src_ve) {
        for (size_t i = 0; i < idxs.size(); ++i) {
          const double* src = src_ve->uniform
                                  ? src_ve->data.data()
                                  : src_ve->data.data() + (int64_t)i * L;
          std::copy_n(src, L, acc.data.data() + (int64_t)idxs[i] * L);
        }
      };
      scatter(then_idx, vt);
      scatter(else_idx, ve);
      const uint64_t deps = cv->iv_deps | vt->iv_deps | ve->iv_deps;
      const int cone =
          std::min(100, std::max(vt->cone_cost, ve->cone_cost) + 1);
      publish_stream_entry(out_v, acc, 0, deps, cone, sc, uvals[(size_t)j],
                           &all_outs_uniform, &all_outs_valid);
    }
    if (all_outs_uniform && all_outs_valid) {
      add_uniform_fold(oi.v, std::move(uvals));
    }
  }

  bool lookup_op_reads(const Op& op, const Scope& sc, OpReads* out) {
    out->ids = all_reads(m_, op);
    out->vals.clear();
    out->vals.reserve(out->ids.size());
    out->all_uniform = true;
    out->deps = 0;
    for (ValueId rv : out->ids) {
      const ValEntry* ve = lookup(rv, sc);
      if (!ve) return false;
      out->vals.push_back(ve);
      if (!ve->uniform) {
        out->all_uniform = false;
        out->deps |= ve->iv_deps;
      }
    }
    return true;
  }

  bool any_grad_out(const Op& op) const {
    for (int j = 0; j < op.n_out; ++j)
      if (stage_.of(m_.out(op, j)).kind == Stage::Gradient) return true;
    return false;
  }

  int64_t eval_budget(bool uncapped = false) const {
    const int64_t rem =
        std::max<int64_t>(0, budget_->max_eval_ops - budget_->eval_ops);
    return uncapped ? rem : std::min<int64_t>(rem, 65536);
  }

  void set_ev_reads(const OpReads& reads, int64_t t) {
    for (size_t k = 0; k < reads.ids.size(); ++k)
      set_ev_for_tuple(reads.ids[k], *reads.vals[k], t);
  }

  vector<StreamAcc> make_stream_accs(const Op& op, int64_t n_eval) const {
    vector<StreamAcc> accs;
    accs.reserve((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j)
      accs.emplace_back(n_eval, len(m_, m_.out(op, j)));
    return accs;
  }

  // Push all op outputs for trip `t`. Returns false when op.n_out > 0 and
  // every output has become Unavailable (so continuing would publish nothing).
  bool push_ev_outs(const Op& op, vector<StreamAcc>& accs, int64_t t,
                    int64_t* dense_used) const {
    if (op.n_out == 0) return true;
    bool any_live = false;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      accs[(size_t)j].push_seq(t, ev_->value(y), dense_used);
      if (accs[(size_t)j].state != StreamAcc::State::Unavailable)
        any_live = true;
    }
    return any_live;
  }

  bool eval_control_op(OpId oi, const Op& op, const OpReads& reads,
                       int64_t n_eval, bool uncapped,
                       vector<StreamAcc>* out_accs) {
    if (n_eval <= 0) return false;
    *out_accs = make_stream_accs(op, n_eval);
    int64_t dense_used = 0;
    int64_t budget = eval_budget(uncapped);
    for (int64_t t = 0; t < n_eval; ++t) {
      set_ev_reads(reads, t);
      if (!ev_->run_counted(oi, &budget)) return false;
      if (!push_ev_outs(op, *out_accs, t, &dense_used)) return false;
    }
    return true;
  }

  bool uniform_for_bounds(const ValEntry* lo_e, const ValEntry* hi_e,
                          int64_t* lo, int64_t* hi, int64_t* trip) const {
    if (!lo_e || !hi_e || !lo_e->uniform || !hi_e->uniform ||
        !is_int_double(lo_e->data[0]) || !is_int_double(hi_e->data[0]))
      return false;
    *lo = (int64_t)lo_e->data[0];
    *hi = (int64_t)hi_e->data[0];
    *trip = std::max<int64_t>(0, *hi - *lo + 1);
    return true;
  }

  ValEntry make_iv_entry(const Scope& child, size_t d, int64_t lo,
                         int64_t trip) const {
    ValEntry iv_ve;
    iv_ve.elem_len = 1;
    if (trip == 1) {
      iv_ve.uniform = true;
      iv_ve.data = {(double)lo};
    } else {
      iv_ve.iv_deps = 1ULL << d;
      iv_ve.data.resize((size_t)child.T);
      for (int64_t idx = 0; idx < child.T; ++idx)
        iv_ve.data[(size_t)idx] = (double)child.tuples[(size_t)idx][d];
    }
    return iv_ve;
  }

  Scope make_unexpanded_scope(Scope& sc) {
    Scope child;
    child.parent = &sc;
    child.inherit_nonuniform = false;
    child.T = 1;
    child.tuples.push_back({});
    return child;
  }

  void walk_for(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if ((op.law & (kForReverse | kLoopPushTrip)) || (op.flags & kKeepUnread) ||
        op.n_regions != 1) {
      sc.all_ops_clean = false;
      return;
    }
    int64_t lo = 0, hi = 0, trip = -1;
    const bool has_bounds = uniform_for_bounds(
        lookup(m_.in(op, 0), sc), lookup(m_.in(op, 1), sc), &lo, &hi, &trip);

    // Subcase 1: Entire For loop is a pure Stage::Data (or data-only check)
    // subtree!
    if (data_check_only_subtree(m_, op)) {
      OpReads reads;
      const bool all_known =
          lookup_op_reads(op, sc, &reads) && !any_grad_out(op);
      bool out_lens_ok = true;
      bool all_scalar_outs = (op.n_out > 0);
      for (int j = 0; j < op.n_out; ++j) {
        const int64_t L = len(m_, m_.out(op, j));
        if (L != 1) all_scalar_outs = false;
        if (L <= 0 || (!reads.all_uniform && L > budget_->max_value_elems))
          out_lens_ok = false;
      }
      // Zero-table check loops (n_out == 0) and O(1)-space scalar reductions
      // (uniform inputs, all carried outputs scalar) produce 0 bytes or 8 bytes
      // per output rather than an N-element table, so lift the 4096 trip cap.
      const bool o1_space =
          reads.all_uniform && (op.n_out == 0 || all_scalar_outs);
      const bool trip_within_cap =
          trip < 0 || trip <= (o1_space ? budget_->max_zero_table_trips
                                        : budget_->max_1d_tuples);
      if (all_known && out_lens_ok && trip_within_cap &&
          (reads.all_uniform ||
           budget_->eval_ops + sc.T <= budget_->max_eval_ops)) {
        const int64_t n_eval = reads.all_uniform ? 1 : sc.T;
        vector<StreamAcc> out_accs;
        if (eval_control_op(oi, op, reads, n_eval, o1_space, &out_accs)) {
          if (op.n_out == 0) {
            // Every trip of this pure data check loop passed without throwing:
            // delete the entire loop (0 bytes of table memory).
            dead_checks_.push_back(oi);
            return;
          }
          if (record_stream_outputs(oi, op, r, out_accs, 2, reads.deps, 10, sc))
            return;
          // Non-uniform pure Data loop: outputs are now known in `sc`;
          // still fall through to optimize inside if it stays.
        }
      }
    }

    // Subcase 2: Check whether loop bounds are uniform constants.
    maybe_replace_uniform_operands(oi, op, sc);

    const RegionId body_r = op.region_id(0);
    const Region& body = m_.region(body_r);
    const std::optional<Op> yop = yield_of(m_, body);

    if (has_bounds) {
      if (trip == 0) {
        for (int j = 0; j < op.n_out; ++j) {
          const ValEntry* iv = lookup(m_.in(op, 2 + j), sc);
          if (iv) sc.local_vals[m_.out(op, j).v] = *iv;
        }
        return;
      }
      const bool can_joint =
          sc.loops.size() < PrepEvalBudget::kMaxLoopDepth &&
          trip <= (sc.loops.empty() ? budget_->max_1d_tuples
                                    : budget_->max_nested_tuples) /
                      sc.T;
      if (can_joint ||
          (sc.T > 1 && trip >= 2 && trip <= budget_->max_1d_tuples)) {
        const size_t d = can_joint ? sc.loops.size() : 0;
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = can_joint;
        child.T = can_joint ? sc.T * trip : trip;
        if (can_joint) child.loops = sc.loops;
        child.loops.push_back({oi, body.args[0], lo, hi, trip});
        child.tuples.resize((size_t)child.T);
        if (can_joint) {
          child.parent_map.resize((size_t)child.T);
          for (int64_t t = 0; t < sc.T; ++t) {
            for (int64_t k = 0; k < trip; ++k) {
              const int64_t idx = t * trip + k;
              child.parent_map[(size_t)idx] = (int32_t)t;
              child.tuples[(size_t)idx] = sc.tuples[(size_t)t];
              child.tuples[(size_t)idx][d] = lo + k;
            }
          }
        } else {
          // Too many trips of enclosing loops: expand this loop alone so values
          // depending only on it and uniform outer values can still be tabled.
          for (int64_t k = 0; k < trip; ++k)
            child.tuples[(size_t)k][0] = lo + k;
        }
        child.local_vals[body.args[0].v] = make_iv_entry(child, d, lo, trip);
        // Unchanged carried values keep their initial value inside the body.
        if (can_joint && yop) {
          for (size_t k = 1; k < body.args.size(); ++k) {
            if (m_.in(*yop, (int)(k - 1)) == body.args[k]) {
              if (const ValEntry* proj = lookup(m_.in(op, (int)(1 + k)), child))
                child.local_vals[body.args[k].v] = *proj;
            }
          }
        }
        walk(body_r, child);
        if (!can_joint || !child.all_ops_clean) sc.all_ops_clean = false;
        return;
      }
    }

    // Unexpanded loop: only uniform outer values remain valid inside.
    Scope child = make_unexpanded_scope(sc);
    walk(body_r, child);
    if (!child.all_ops_clean || !is_intrinsically_clean_subtree(op))
      sc.all_ops_clean = false;
  }

  void walk_while(OpId oi, const Op& op, Scope& sc) {
    if (!(op.flags & (kEffect | kKeepUnread)) && !(op.law & kLoopPushTrip) &&
        data_pure_subtree(m_, op) && !any_grad_out(op)) {
      OpReads reads;
      if (lookup_op_reads(op, sc, &reads) && reads.all_uniform) {
        vector<StreamAcc> uaccs;
        if (eval_control_op(oi, op, reads, 1, false, &uaccs) &&
            record_stream_outputs(oi, op, RegionId{}, uaccs, 0, 0, 0, sc))
          return;
      }
    }
    // Any unexpanded While loop was not proven terminating and throw-free
    // across active tuples (it may throw via checked math, fail budget, or
    // diverge), so enclosing uniform-If folding must not delete it.
    sc.all_ops_clean = false;
    maybe_replace_uniform_operands(oi, op, sc);
    for (int k = 0; k < op.n_regions; ++k) {
      Scope child = make_unexpanded_scope(sc);
      walk(op.region_id(k), child);
    }
  }

  int apply_rewrites() {
    const RegionId fn_body = m_.functions[fn_].body;
    vector<uint8_t> dropped(m_.num_ops(), 0);
    auto mark_dropped = [&](OpId root) {
      dropped[root.v] = 1;
      walk_op_regions(m_, m_.op(root),
                      [&](OpId inner, RegionId) { dropped[inner.v] = 1; });
    };
    for (OpId oi : dead_checks_) mark_dropped(oi);
    for (const auto& [oid, _] : uniform_op_folds_) mark_dropped(OpId{oid});

    // Index table candidates by op id.
    vector<size_t> cand_of_op(m_.num_ops(), ~size_t{0});
    for (size_t i = 0; i < table_cands_.size(); ++i) {
      if (!dropped[table_cands_[i].oi.v]) cand_of_op[table_cands_[i].oi.v] = i;
    }

    // Track operands replaced by use_const_repls so frontier analysis does not
    // treat them as reading their old value.
    std::map<std::pair<uint32_t, int>, size_t> use_repl_at;
    for (size_t i = 0; i < use_const_repls_.size(); ++i) {
      if (!dropped[use_const_repls_[i].user.v])
        use_repl_at[{use_const_repls_[i].user.v,
                     use_const_repls_[i].operand_idx}] = i;
    }

    // Reverse-order frontier selection: emit tables only for boundary sinks
    // actually read by surviving residual ops.
    vector<OpId> all_ops;
    walk_region(m_, fn_body, [&](OpId oi, RegionId) { all_ops.push_back(oi); });
    vector<uint8_t> need_val(m_.types.size(), 0);
    for (ValueId r : m_.functions[fn_].results) need_val[r.v] = 1;
    vector<uint8_t> emit_table(table_cands_.size(), 0);

    for (auto it = all_ops.rbegin(); it != all_ops.rend(); ++it) {
      const OpId oi = *it;
      if (dropped[oi.v]) continue;
      const Op op = m_.op(oi);
      const size_t cidx =
          oi.v < cand_of_op.size() ? cand_of_op[oi.v] : ~size_t{0};
      if (cidx != ~size_t{0}) {
        const TableCand& cand = table_cands_[cidx];
        if (!need_val[cand.y.v]) continue;
        const int64_t bytes =
            (int64_t)cand.table.size() * (int64_t)sizeof(double);
        if (budget_->table_bytes + bytes <= budget_->max_table_bytes) {
          emit_table[cidx] = 1;
          budget_->table_bytes += bytes;
          continue;  // Inputs of oi are replaced by the table + loop IVs!
        }
      }
      for (int k = 0; k < op.n_in; ++k) {
        if (use_repl_at.count({oi.v, k})) continue;
        need_val[check_remaps_.get(m_.in(op, k)).v] = 1;
      }
    }

    int rewrites = 0;
    vector<OpId> entry_ops;

    // Deduplicated constant builder for entry_ops.
    std::map<vector<uint64_t>, ValueId> const_dedup;
    const auto make_entry_const = [&](Type t, const vector<double>& vals) {
      t.flags = (uint8_t)(t.flags & kStaticVar);
      if (!(t.flags & kStaticVar)) t.flags = kData;
      vector<uint64_t> key;
      key.reserve(8 + vals.size());
      key.push_back((uint64_t)t.elem | (uint64_t)t.rank << 8 |
                    (uint64_t)t.flags << 16);
      for (int k = 0; k < 4; ++k) key.push_back((uint64_t)t.dims[(size_t)k]);
      for (double x : vals) key.push_back(bits_of(x));
      auto it = const_dedup.find(key);
      if (it != const_dedup.end()) return it->second;
      const ValueId y = add_value(m_, t);
      entry_ops.push_back(const_op_for(m_, y, vals.data()));
      const_dedup.emplace(std::move(key), y);
      return y;
    };

    // 1. Apply use_const_repls on surviving ops.
    for (const auto& [key, idx] : use_repl_at) {
      const UseConstRepl& r = use_const_repls_[idx];
      const Op op = m_.op(r.user);
      const ValueId cv = make_entry_const(r.type, r.val);
      m_.operands[op.first_in + (uint32_t)r.operand_idx] = cv;
      ++rewrites;
    }

    // 2. Materialize uniform_op_folds as Const ops in entry_ops (reusing their
    // existing ValueIds so all uses automatically see them!).
    for (OpId oi : all_ops) {
      const int32_t fi =
          oi.v < uniform_op_fold_idx_.size() ? uniform_op_fold_idx_[oi.v] : -1;
      if (fi < 0) continue;
      const auto& fvals = uniform_op_folds_[(size_t)fi].second;
      const Op op = m_.op(oi);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        entry_ops.push_back(const_op_for(m_, y, fvals[(size_t)j].data()));
      }
      ++rewrites;
      if (stats_) ++stats_->data_folded;
    }

    // 3. Count dead checks removed.
    rewrites += (int)dead_checks_.size();
    if (stats_) stats_->ops_removed += (int)dead_checks_.size();

    // 4. Build table-replacement op sequences.
    vector<vector<OpId>> replace_with(m_.num_ops());
    const Type ti = Type::scalar(Elem::I32);
    for (size_t i = 0; i < table_cands_.size(); ++i) {
      if (!emit_table[i]) continue;
      const TableCand& c = table_cands_[i];
      const Type yt = m_.type(c.y);
      const ValueId tbl_v = make_entry_const(
          vec_type(c.entries * c.elem_len, yt.elem, kData), c.table);
      auto const_i32 = [&](double x) { return make_entry_const(ti, {x}); };
      vector<OpId> seq;
      ValueId flat_idx;
      for (size_t d = 0; d < c.deps.size(); ++d) {
        const LoopFrame& lf = c.deps[d];
        const ValueId term = lf.lo != 0
                                 ? emit_i32_bin(m_, BinaryOp::ISub, lf.iv,
                                                const_i32((double)lf.lo), seq)
                                 : lf.iv;
        flat_idx =
            d == 0 ? term
                   : emit_i32_bin(m_, BinaryOp::IAdd,
                                  emit_i32_bin(m_, BinaryOp::IMul, flat_idx,
                                               const_i32((double)lf.trip), seq),
                                  term, seq);
      }
      if (c.elem_len == 1) {
        if (yt.rank == 0) {
          seq.push_back(
              add_op(m_, OpKind::Extract, 0, {tbl_v, flat_idx}, {c.y}));
        } else {
          const ValueId sv =
              emit_val(m_, scalar_type(yt.elem, static_flag(yt)),
                       OpKind::Extract, 0, {tbl_v, flat_idx}, seq);
          seq.push_back(add_op(m_, OpKind::Reshape, 0, {sv}, {c.y}));
        }
      } else {
        emit_run_gather(m_, tbl_v, flat_idx, c.y, c.elem_len, const_i32, seq,
                        /*copy_flags=*/true);
      }
      replace_with[c.oi.v] = std::move(seq);
      ++rewrites;
    }

    if (rewrites == 0) return 0;

    // 5. Rewrite regions: drop folded/dead ops and splice table lookups.
    rewrite_regions(m_, fn_body, [&](OpId oi, vector<OpId>& ops) {
      if (dropped[oi.v]) return;
      if (oi.v < replace_with.size() && !replace_with[oi.v].empty())
        ops.insert(ops.end(), replace_with[oi.v].begin(),
                   replace_with[oi.v].end());
      else
        ops.push_back(oi);
    });

    // 6. Prepend new Const ops to fn_body and apply CheckIndex pass-through
    // remaps.
    prepend_ops(m_, fn_body, entry_ops);
    if (!check_remaps_.empty()) apply_remap(m_, fn_, check_remaps_);
    return rewrites;
  }

  Module& m_;
  uint32_t fn_;
  PassStats* stats_;
  const StageMap& stage_;
  vector<uint8_t> reg_dyn_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  PrepEvalBudget* budget_ = nullptr;
  int64_t reserved_table_bytes_ = 0;
  std::unique_ptr<FoldEvaluator> ev_;
  void add_uniform_fold(uint32_t oid, vector<vector<double>> vals) {
    if (oid >= uniform_op_fold_idx_.size())
      uniform_op_fold_idx_.resize(oid + 1, -1);
    if (uniform_op_fold_idx_[oid] >= 0) return;
    uniform_op_fold_idx_[oid] = (int32_t)uniform_op_folds_.size();
    uniform_op_folds_.push_back({oid, std::move(vals)});
  }
  vector<uint8_t> is_const_val_;
  vector<int32_t> uniform_op_fold_idx_;
  vector<std::pair<uint32_t, vector<vector<double>>>> uniform_op_folds_;
  vector<UseConstRepl> use_const_repls_;
  vector<OpId> dead_checks_;
  Remap check_remaps_;
  vector<TableCand> table_cands_;
};

}  // namespace

int pass_loop_data_hoist_and_spec(Module& m, uint32_t fn_idx,
                                  const PassOptions& opt, PassStats* stats,
                                  int64_t* total_table_bytes,
                                  int64_t* total_eval_ops) {
  PrepEvalBudget budget;
  if (total_table_bytes) budget.table_bytes = *total_table_bytes;
  if (total_eval_ops) budget.eval_ops = *total_eval_ops;
  StagedLoopEvalOptions sopt;
  sopt.hoist_and_spec = true;
  const StagedLoopEvalResult res =
      run_staged_loop_partial_eval(m, fn_idx, opt, sopt, &budget, stats);
  if (total_table_bytes) *total_table_bytes = budget.table_bytes;
  if (total_eval_ops) *total_eval_ops = budget.eval_ops;
  return res.hoist_and_spec_rewrites;
}

namespace {

bool is_heavy_partition_op(const Module& m, const Op& op) {
  if (op.kind == OpKind::Unary) return unary_is_heavy((UnaryOp)op.sub);
  if (op.kind == OpKind::Binary) return binary_is_heavy((BinaryOp)op.sub);
  if (op.kind == OpKind::CallKernel &&
      (KernelCall)op.sub == KernelCall::Forward && op.aux < m.sites.size()) {
    const uint16_t opc = m.sites[op.aux].opcode;
    return opc == OP_LBETA || opc == OP_LCHOOSE;
  }
  return false;
}

bool loop_safe_for_data_partition(const Module& m, RegionId r,
                                  bool top_level = true,
                                  bool allow_target_add = true) {
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Yield) continue;
    if (op.kind == OpKind::TargetAdd) {
      if (!top_level || !allow_target_add) return false;
      continue;
    }
    if (is_loop(op.kind) || op.kind == OpKind::Reject ||
        op.kind == OpKind::FatalError || op.kind == OpKind::Print ||
        op.kind == OpKind::Rng)
      return false;
    if (op.kind == OpKind::If) {
      if (op.law & kIfPushBit) return false;
      for (int k = 0; k < op.n_regions; ++k)
        if (!loop_safe_for_data_partition(m, op.region_id(k), false, false))
          return false;
      continue;
    }
    if (!pure_kind(m, op)) return false;
  }
  return true;
}

// Counts heavy transcendental ops reachable from TargetAdd roots (and an
// optional scalar reduction term root) in `body_r` when `cond` is forced to
// `force_val` (-1 = unforced, 0 = false, 1 = true).
int count_reachable_heavy_ops(const Module& m, const FnInfo& I, RegionId body_r,
                              ValueId cond, int force_val,
                              ValueId extra_root = {}) {
  vector<uint8_t> visited_vals(m.types.size(), 0);
  vector<uint8_t> visited_ops(m.num_ops(), 0);
  vector<ValueId> work;

  auto mark_val = [&](ValueId v) {
    if (!v.valid()) return;
    if (!I.within(I.region_of(v), body_r)) return;
    if (!visited_vals[v.v]) {
      visited_vals[v.v] = 1;
      work.push_back(v);
    }
  };

  if (extra_root.valid()) mark_val(extra_root);

  auto seed_region = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::TargetAdd) {
        for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
      } else if (is_forced_if(m, op, cond, force_val)) {
        self(self, op.region_id(force_val ? 0 : 1));
      } else if (op.kind == OpKind::If) {
        mark_val(m.in(op, 0));
        for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
      }
    }
  };
  seed_region(seed_region, body_r);

  int heavy = 0;
  while (!work.empty()) {
    const ValueId v = work.back();
    work.pop_back();
    const OpId def_id = I.def(v);
    if (!def_id.valid() || visited_ops[def_id.v]) continue;
    visited_ops[def_id.v] = 1;
    const Op op = m.op(def_id);
    if (is_heavy_partition_op(m, op)) ++heavy;
    if (is_forced_select(m, op, cond, force_val)) {
      mark_val(m.in(op, force_val ? 1 : 2));
      continue;
    }
    auto mark_arm_yields = [&](RegionId arm) {
      if (const auto y = yield_of(m, m.region(arm)))
        for (int k = 0; k < y->n_in; ++k) mark_val(m.in(*y, k));
    };
    if (is_forced_if(m, op, cond, force_val)) {
      mark_arm_yields(op.region_id(force_val ? 0 : 1));
      continue;
    }
    for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
    for (int r = 0; r < op.n_regions; ++r) mark_arm_yields(op.region_id(r));
  }
  return heavy;
}

// Evaluates a value `v` to a compile-time scalar constant assuming `cond` is
// forced to `force_val` (0 or 1), unwinding simple Select(cond, a, b) chains.
bool const_under_forced_cond(const Module& m, const FnInfo& I, ValueId v,
                             ValueId cond, int force_val, double* out,
                             int depth = 0) {
  if (depth > 6 || !v.valid()) return false;
  if (const_scalar(m, I, v, out)) return true;
  const OpId d = I.def(v);
  if (!d.valid()) return false;
  const Op op = m.op(d);
  if (is_forced_select(m, op, cond, force_val)) {
    return const_under_forced_cond(m, I, m.in(op, force_val ? 1 : 2), cond,
                                   force_val, out, depth + 1);
  }
  return false;
}

int count_reachable_throwing_ops_impl(const Module& m, const FnInfo& I,
                                      RegionId body_r, ValueId cond,
                                      int force_val, bool unflagged_only) {
  int throwing = 0;
  auto walk = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      if (unflagged_only && throwing) return;
      const Op op = m.op(oi);
      if (is_forced_if(m, op, cond, force_val)) {
        self(self, op.region_id(force_val ? 0 : 1));
        continue;
      }
      if ((!unflagged_only || (op.flags & kMayThrow) == 0) &&
          op_may_throw_at(m, I, op, oi)) {
        bool folds_safe = false;
        if (op.kind == OpKind::Unary && op.n_in == 1) {
          double c = 0.0;
          const auto u = (UnaryOp)op.sub;
          if ((u == UnaryOp::Log1p || u == UnaryOp::Log1m) &&
              const_under_forced_cond(m, I, m.in(op, 0), cond, force_val, &c) &&
              !std::isnan(c) && (u == UnaryOp::Log1p ? c >= -1.0 : c <= 1.0)) {
            folds_safe = true;
          }
        }
        if (!folds_safe) ++throwing;
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  walk(walk, body_r);
  return throwing;
}

// Counts kMayThrow ops that actually execute in `body_r` when `cond` is forced
// to `force_val` (0 or 1), skipping only untaken `If(cond)` arms.
int count_reachable_throwing_ops(const Module& m, const FnInfo& I,
                                 RegionId body_r, ValueId cond, int force_val) {
  return count_reachable_throwing_ops_impl(m, I, body_r, cond, force_val,
                                           /*unflagged_only=*/false);
}

// Returns true if `body_r` has an eager op (outside an `If(cond)` arm) that
// lacks `kMayThrow` yet still checks its domain (`op_may_throw_at`) and does
// not fold safe under `cond == force_val`.
bool has_unflagged_eager_throwing_op(const Module& m, const FnInfo& I,
                                     RegionId body_r, ValueId cond,
                                     int force_val) {
  return count_reachable_throwing_ops_impl(m, I, body_r, cond, force_val,
                                           /*unflagged_only=*/true) > 0;
}

}  // namespace

namespace pass_detail {

int partition_data_select_loops_once(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats,
                                     const FnInfo& I, const StageMap& stage,
                                     LoopDataSliceEvaluator& slice_ev) {
  constexpr int64_t kMinTrips = 16;
  constexpr int64_t kMaxTrips = 1 << 20;

  PrepEvalBudget& budget = slice_ev.budget();
  if (budget.eval_exhausted()) return 0;
  int total_rewrites = 0;
  int64_t reserved_table_bytes = 0;
  {
    struct PartitionPlan {
      OpId loop_oi{};
      RegionId parent_r{};
      RegionId body_r{};
      ValueId iv{};
      ValueId cond{};
      uint8_t loop_law = 0;
      int n_carried = 0;
      ValueId accs[2]{};
      ValueId yields[2]{};
      ValueId inits[2]{};
      ValueId outs[2]{};
      std::vector<int32_t> idx_true;
      std::vector<int32_t> idx_false;
    };
    vector<PartitionPlan> plans;

    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      if (op_tree_has_dyn(m, loop, I.region_has_dyn)) continue;
      int64_t lo = 0, hi = -1;
      if (!const_fwd_for(m, I, li, &lo, &hi) || !fits_i32(lo) ||
          !fits_i32(hi) ||
          (loop.n_out != 0 && loop.n_out != 1 && loop.n_out != 2) ||
          (loop.law & kLoopPushTrip) != 0)
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxTrips) continue;

      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      const std::optional<Op> y_op = yield_of(m, body);
      if (!y_op) continue;

      const bool is_carried_add = (loop.n_out == 1 || loop.n_out == 2);
      const bool is_twosum_carried = (loop.n_out == 2);
      ValueId acc_v{};
      ValueId comp_acc_v{};
      ValueId term_root{};
      ValueId yield_val{};
      ValueId yield_comp{};
      if (loop.n_out == 0) {
        if (body.args.size() != 1 || y_op->n_in != 0) continue;
      } else if (loop.n_out == 1) {
        if (body.args.size() != 2 || y_op->n_in != 1) continue;
        acc_v = body.args[1];
        if (len(m, acc_v) != 1 || !f64(m, acc_v) || I.n_uses(acc_v) != 1)
          continue;
        yield_val = m.in(*y_op, 0);
        const OpId add_oi = I.def(yield_val);
        if (!add_oi.valid() || I.region_of(yield_val) != body_r) continue;
        const Op add_op = m.op(add_oi);
        if (add_op.kind != OpKind::Binary ||
            (BinaryOp)add_op.sub != BinaryOp::Add || add_op.n_in != 2 ||
            add_op.law != 0)
          continue;
        if (m.in(add_op, 0) == acc_v)
          term_root = m.in(add_op, 1);
        else if (m.in(add_op, 1) == acc_v)
          term_root = m.in(add_op, 0);
        else
          continue;
      } else if (!match_twosum_carried_loop(m, I, loop, body_r, &acc_v,
                                            &comp_acc_v, &term_root, &yield_val,
                                            &yield_comp)) {
        continue;
      }
      if (!loop_safe_for_data_partition(m, body_r, true, !is_carried_add))
        continue;

      const ValueId iv = body.args[0];

      // Collect candidate Stage::Data boolean predicates, gradient vector
      // extracts, and TargetAdd terms in a single scan of body_r.
      vector<ValueId> candidates;
      vector<uint8_t> seen_cands(m.types.size(), 0);
      vector<ValueId> red_terms;
      if (is_carried_add) red_terms.push_back(term_root);
      bool has_grad_extract = false;
      for (OpId boi : body.ops) {
        const Op bop = m.op(boi);
        if (bop.kind == OpKind::Extract && bop.n_in >= 2 &&
            stage.of(m.in(bop, 0)).kind == Stage::Gradient) {
          has_grad_extract = true;
        } else if (!is_carried_add && bop.kind == OpKind::TargetAdd &&
                   bop.n_in == 1) {
          red_terms.push_back(m.in(bop, 0));
        } else if ((bop.kind == OpKind::Select && bop.n_in == 3) ||
                   (bop.kind == OpKind::If && bop.n_in == 1 &&
                    bop.n_regions == 2)) {
          const ValueId c = m.in(bop, 0);
          if (!c.valid() || seen_cands[c.v]) continue;
          seen_cands[c.v] = 1;
          if (m.type(c).elem == Elem::I1 && len(m, c) == 1 &&
              stage.of(c).kind != Stage::Gradient &&
              I.within(I.region_of(c), body_r))
            candidates.push_back(c);
        }
      }
      if (candidates.empty()) continue;

      // Find parent region of `li`.
      const RegionId parent_r =
          li.v < I.op_region.size() ? I.op_region[li.v] : RegionId{};
      if (!parent_r.valid()) continue;

      // When the loop does not index any Stage::Gradient vector (e.g., scalar
      // parameter like `bernoulli(theta)`), splitting lets
      // `pass_fold_target_terms` collapse each partition to O(1), so we split
      // down to N >= 4. When it does index a gradient vector, splitting
      // converts contiguous affine SIMD into indirect gather + scatter-add, so
      // we only split non-empty partitions when heavy transcendental work
      // drops by at least 25%.
      const int64_t min_split_trips =
          is_carried_add ? 2 : (has_grad_extract ? kMinTrips : 4);

      // Pick the first candidate that genuinely eliminates at least one heavy
      // transcendental op in at least one arm. Splitting into two loops
      // requires N >= min_split_trips and at most one throwing arm (so
      // exceptions are never reordered across arms); folding a 100%-constant
      // predicate in-place never reorders iterations and needs no gather
      // overhead.
      for (ValueId chosen_cond : candidates) {
        if (budget.eval_exhausted()) break;
        const int h_total =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, -1, term_root);
        if (h_total == 0) continue;
        const int h_true =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, 1, term_root);
        const int h_false =
            count_reachable_heavy_ops(m, I, body_r, chosen_cond, 0, term_root);
        if (h_true >= h_total && h_false >= h_total) continue;
        const int t_true =
            count_reachable_throwing_ops(m, I, body_r, chosen_cond, 1);
        const int t_false =
            count_reachable_throwing_ops(m, I, body_r, chosen_cond, 0);
        const bool reorder_safe =
            reduction_terms_reorder_safe(m, I, red_terms, N);
        const bool can_split = (N >= min_split_trips) &&
                               !(t_true > 0 && t_false > 0) && reorder_safe;

        std::vector<int32_t> idx_true, idx_false;
        if (!slice_ev.eval_partition(chosen_cond, body_r, iv, lo, N, &idx_true,
                                     &idx_false))
          continue;

        int64_t split_table_bytes = 0;
        const bool t_ne = !idx_true.empty(), f_ne = !idx_false.empty();
        if (t_ne && f_ne && !can_split) continue;
        if ((t_ne &&
             has_unflagged_eager_throwing_op(m, I, body_r, chosen_cond, 1)) ||
            (f_ne &&
             has_unflagged_eager_throwing_op(m, I, body_r, chosen_cond, 0)))
          continue;
        if (t_ne && f_ne) {
          auto idx_bytes = [&](const vector<int32_t>& v) -> int64_t {
            return (!is_carried_add || v.size() > 1)
                       ? (int64_t)v.size() * (int64_t)sizeof(double)
                       : 0;
          };
          split_table_bytes = idx_bytes(idx_true) + idx_bytes(idx_false);
          if (!budget.can_table(reserved_table_bytes + split_table_bytes))
            continue;
          if (has_grad_extract && !is_carried_add) {
            const int64_t unsplit_heavy = N * (int64_t)h_total;
            const int64_t split_heavy =
                (int64_t)idx_true.size() * (int64_t)h_true +
                (int64_t)idx_false.size() * (int64_t)h_false;
            // Splitting a gradient-vector loop turns contiguous affine SIMD
            // into indirect gather + scatter-add; require >= 25% reduction in
            // heavy transcendental ops.
            if ((unsplit_heavy - split_heavy) * 4 < unsplit_heavy) continue;
          }
        }

        PartitionPlan plan{li,
                           parent_r,
                           body_r,
                           iv,
                           chosen_cond,
                           loop.law,
                           is_carried_add ? (is_twosum_carried ? 2 : 1) : 0,
                           {acc_v, comp_acc_v},
                           {yield_val, yield_comp},
                           {},
                           {},
                           std::move(idx_true),
                           std::move(idx_false)};
        for (int i = 0; i < plan.n_carried; ++i) {
          plan.inits[i] = m.in(loop, 2 + i);
          plan.outs[i] = m.out(loop, i);
        }
        reserved_table_bytes += split_table_bytes;
        plans.push_back(std::move(plan));
        break;
      }
    }

    if (plans.empty()) return 0;

    // Release FoldEvaluator BEFORE mutating `m`!
    slice_ev.reset();
    budget.table_bytes += reserved_table_bytes;

    Builder b(m);
    // Group plans by parent region so we rewrite each parent region once.
    vector<const PartitionPlan*> plan_by_loop(m.num_ops(), nullptr);
    for (const auto& p : plans) plan_by_loop[p.loop_oi.v] = &p;

    vector<uint8_t> touched_parent_seen(m.regions.size(), 0);
    vector<uint32_t> touched_parents;
    for (const auto& p : plans) {
      if (p.idx_true.empty() || p.idx_false.empty()) {
        // One partition is empty: fold `cond` to constant true/false in-place
        // with ZERO gather overhead!
        const bool const_val = p.idx_false.empty();
        b.set_region(p.body_r);
        const ValueId c_val = inline_const_i1(b, const_val);
        auto& bops = m.region(p.body_r).ops;
        const OpId c_op = bops.back();
        bops.pop_back();
        // Insert c_op at the start of body_r and remap cond -> c_val in body_r.
        bops.insert(bops.begin(), c_op);
        Remap rm;
        rm.set(p.cond, c_val);
        apply_remap(m, fn_idx, rm);
        ++total_rewrites;
        continue;
      }
      if (!touched_parent_seen[p.parent_r.v]) {
        touched_parent_seen[p.parent_r.v] = 1;
        touched_parents.push_back(p.parent_r.v);
      }
    }

    for (uint32_t pr_v : touched_parents) {
      const RegionId pr{pr_v};
      const vector<OpId> orig_ops = m.region(pr).ops;
      m.region(pr).ops.clear();
      b.set_region(pr);
      for (OpId oi : orig_ops) {
        const PartitionPlan* pp =
            oi.v < plan_by_loop.size() ? plan_by_loop[oi.v] : nullptr;
        if (!pp || pp->idx_true.empty() || pp->idx_false.empty()) {
          m.region(pr).ops.push_back(oi);
          continue;
        }
        const PartitionPlan& p = *pp;
        const vector<OpId> orig_body = m.region(p.body_r).ops;
        const OpId cond_def = I.def(p.cond);

        auto clone_body = [&](RegionId dst_r, ValueId mapped_iv, bool cval,
                              const std::vector<ValueId>& carried) {
          DenseValueMap vmap;
          vmap[p.iv.v] = mapped_iv;
          vmap[p.cond.v] = inline_const_i1(b, cval);
          for (size_t i = 0; i < carried.size(); ++i)
            vmap[p.accs[i].v] = carried[i];
          for (OpId boi : orig_body) {
            if (boi == cond_def || m.op(boi).kind == OpKind::Yield) continue;
            const OpId cloned = clone_op(m, boi, vmap);
            m.region(dst_r).ops.push_back(cloned);
          }
          return vmap;
        };
        auto emit_part = [&](const std::vector<int32_t>& idxs, bool cval,
                             std::vector<ValueId>* cur,
                             const std::vector<ValueId>& yield_orig,
                             bool inline_single, uint16_t extra_law) {
          if (inline_single && idxs.size() == 1) {
            DenseValueMap vmap =
                clone_body(pr, b.constant_i32(idxs[0]), cval, *cur);
            for (size_t i = 0; i < cur->size(); ++i)
              (*cur)[i] = vmap.at(yield_orig[i].v);
            return;
          }
          const ValueId idx_vec = b.constant_ivec(idxs);
          std::vector<ValueId> new_carried;
          ValueId new_yield_s{};
          std::vector<ValueId> outs = b.for_loop(
              b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
              *cur,
              [&](ValueId k,
                  const std::vector<ValueId>& carried) -> std::vector<ValueId> {
                new_carried = carried;
                const ValueId mapped_iv =
                    b.emit1(OpKind::Extract, 0, {idx_vec, k},
                            Type::scalar(Elem::I32), 0, 0, 0u);
                DenseValueMap vmap =
                    clone_body(b.current_region(), mapped_iv, cval, carried);
                std::vector<ValueId> ys;
                ys.reserve(yield_orig.size());
                for (ValueId yv : yield_orig) ys.push_back(vmap.at(yv.v));
                if (!ys.empty()) new_yield_s = ys[0];
                return ys;
              });
          if (!outs.empty()) {
            const uint8_t vf =
                (uint8_t)(m.type(new_yield_s).flags & kStaticVar);
            for (ValueId cv : new_carried) m.types[cv.v].flags = vf;
            for (ValueId ov : outs) m.types[ov.v].flags = vf;
            *cur = std::move(outs);
          } else if (extra_law) {
            m.or_op_law(m.region(pr).ops.back(), extra_law);
          }
        };

        const bool has_carried = p.n_carried > 0;
        std::vector<ValueId> cur(p.inits, p.inits + p.n_carried);
        std::vector<ValueId> yorig(p.yields, p.yields + p.n_carried);
        const uint16_t law =
            (!has_carried && (p.loop_law & kForBlock)) ? kForBlock : 0;
        emit_part(p.idx_true, true, &cur, yorig, has_carried, law);
        emit_part(p.idx_false, false, &cur, yorig, has_carried, law);
        for (int i = 0; i < p.n_carried; ++i)
          b.emit(OpKind::Copy, 0, {cur[(size_t)i]}, {p.outs[i]});
        ++total_rewrites;
      }
    }

    // Immediately fold the newly constant conditions and eliminate dead
    // transcendental branches so subsequent sub-phases/rounds see clean IR.
    pass_const_fold_and_licm(m, fn_idx, opt, stats);
    pass_dce_and_cleanup(m, fn_idx, stats);
  }

  if (total_rewrites > 0) {
    assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                          "partition_data_select_loops");
  }
  return total_rewrites;
}

StagedLoopEvalResult run_staged_loop_partial_eval(
    Module& m, uint32_t fn_idx, const PassOptions& opt,
    const StagedLoopEvalOptions& sopt, PrepEvalBudget* budget,
    PassStats* stats) {
  StagedLoopEvalResult res;
  if (fn_idx >= m.functions.size()) return res;
  if (is_post_ad_role(m.functions[fn_idx].role)) return res;

  PrepEvalBudget local_budget;
  PrepEvalBudget* b = budget ? budget : &local_budget;

  const int rounds = std::max(1, sopt.max_rounds);
  for (int round = 0; round < rounds; ++round) {
    if (b->eval_exhausted() && !sopt.fold_carried_add_inv) break;

    std::optional<FnInfo> cached_I;
    std::optional<StageMap> cached_stage;
    std::unique_ptr<LoopDataSliceEvaluator> cached_ev;

    const auto invalidate = [&]() {
      cached_ev.reset();
      cached_stage.reset();
      cached_I.reset();
    };
    const auto ensure_I = [&]() -> const FnInfo& {
      if (!cached_I) cached_I = analyze(m, fn_idx);
      return *cached_I;
    };
    const auto ensure_stage = [&]() -> const StageMap& {
      if (!cached_stage) cached_stage.emplace(m, fn_idx);
      return *cached_stage;
    };
    const auto ensure_ev = [&]() -> LoopDataSliceEvaluator& {
      if (!cached_ev) {
        cached_ev = std::make_unique<LoopDataSliceEvaluator>(
            m, fn_idx, ensure_I(), ensure_stage(), opt, b);
      }
      return *cached_ev;
    };

    const auto total_rewrites = [&] {
      return res.slice_and_gather_rewrites + res.hoist_and_spec_rewrites +
             res.partition_rewrites + res.target_fold_rewrites;
    };
    const int prev_rewrites = total_rewrites();
    auto note = [&](int n, int& dst, bool dce = false) {
      if (n <= 0) return;
      dst += n;
      if (dce) {
        cached_ev.reset();
        pass_dce_and_cleanup(m, fn_idx, stats);
      }
      invalidate();
    };

    if (sopt.slice_and_gather && !b->eval_exhausted()) {
      cached_ev.reset();
      note(run_trip_slice_and_gather_rewrites(m, fn_idx, opt, stats, b),
           res.slice_and_gather_rewrites);
    }

    if (sopt.hoist_and_spec && !b->eval_exhausted()) {
      cached_ev.reset();
      note(LoopDataHoistAndSpec(m, fn_idx, opt, stats, ensure_stage(), b).run(),
           res.hoist_and_spec_rewrites, /*dce=*/true);
    }

    if (sopt.partition_selects && !b->eval_exhausted()) {
      note(partition_data_select_loops_once(m, fn_idx, opt, stats, ensure_I(),
                                            ensure_stage(), ensure_ev()),
           res.partition_rewrites);
    }

    int round_fold_rewrites = 0;
    if (sopt.fold_target_terms && !b->eval_exhausted()) {
      note(fold_loop_target_terms_once(m, fn_idx, opt, stats, ensure_I(),
                                       ensure_stage(), ensure_ev()),
           round_fold_rewrites);
    }

    if (sopt.fold_carried_add_inv) {
      note(fold_carried_add_invariant_loops(m, fn_idx, stats, ensure_I(),
                                            cached_ev.get()),
           round_fold_rewrites);
    }

    if (sopt.fold_bool_or && !b->eval_exhausted()) {
      note(fold_bool_or_reduction_loops(m, opt, stats, ensure_I(),
                                        ensure_stage(), ensure_ev()),
           round_fold_rewrites);
    }

    note(round_fold_rewrites, res.target_fold_rewrites, /*dce=*/true);
    if (total_rewrites() == prev_rewrites) break;
  }

  return res;
}

}  // namespace pass_detail

int pass_partition_data_select_loops(Module& m, uint32_t fn_idx,
                                     const PassOptions& opt, PassStats* stats) {
  PrepEvalBudget budget;
  StagedLoopEvalOptions sopt;
  sopt.partition_selects = true;
  return pass_detail::run_staged_loop_partial_eval(m, fn_idx, opt, sopt,
                                                   &budget, stats)
      .partition_rewrites;
}

}  // namespace ir
}  // namespace stanli
