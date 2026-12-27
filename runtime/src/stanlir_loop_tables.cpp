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
    data_ = opt.data_ptr;
    data_size_ = opt.data_size;
    if (!data_ && !m.data_pool.empty()) {
      data_ = m.data_pool.data();
      data_size_ = (int64_t)m.data_pool.size();
    }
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
    vector<OpId>& eops = m_.region(m_.functions[fn_].body).ops;
    eops.insert(eops.begin(), entry.begin(), entry.end());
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
    walk_region(m_, body, [&](OpId oi, RegionId) {
      const Op o = m_.op(oi);
      if (o.kind == OpKind::Const) {
        if (budget_ > 0 && ev_->run_counted(oi, &budget_)) {
          class_[oi.v] = kConst;
          set_known(m_.out(o, 0));
        }
        return;
      }
      if (o.n_regions) return;
      bool leaf =
          o.kind == OpKind::Arg
              ? data_ && (int64_t)o.aux + len(m_, m_.out(o, 0)) <= data_size_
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
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::CallKernel:
      case OpKind::Yield:
      case OpKind::TargetAdd:
      case OpKind::Reject:
      case OpKind::FatalError:
      case OpKind::Print:
      case OpKind::Rng:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::Count_:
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
          for (int j = 0; j < o.n_out; ++j) bind_[m_.out(o, j).v] = kSelf;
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
    for (int j = 0; j < o.n_out; ++j) bind_[m_.out(o, j).v] = kSelf;
  }

  // A known value outside the recorded loops, to become a constant.
  bool fold(ValueId v) {
    set_known(v);
    const double* x = ev_->value(v);
    if (cap_ < len(m_, v)) return false;
    cap_ -= len(m_, v);
    folds_.emplace_back(v, vector<double>(x, x + len(m_, v)));
    return true;
  }

  // ---- the lattice ----

  // A function call (a unary op or a kernel), which a table saves; moving,
  // indexing and plain arithmetic are not worth a table read.
  bool computes(const Op& o) const {
    return o.kind == OpKind::Unary || o.kind == OpKind::CallKernel;
  }

  void set_known(ValueId v) {
    bind_[v.v] = kKnown;
    stamp_[v.v] = epoch_;
  }
  void set_bind(ValueId v, int32_t b) {
    bind_[v.v] = b;
    stamp_[v.v] = epoch_;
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
  // A control op whose subtree holds only ops that the walk may evaluate
  // (known_op's class) and reads only known values: the evaluator runs it
  // whole.
  bool known_whole(OpId oi) {
    int32_t whole = whole_.get(oi.v);
    if (whole < 0) {
      const Op o = m_.op(oi);
      whole = !(o.kind == OpKind::For && (o.law & kForReverse));
      for (int k = 0; whole && k < o.n_regions; ++k)
        for (OpId x : m_.region(o, k).ops) {
          const OpKind xk = m_.op(x).kind;
          whole = whole && (class_[x.v] != kOther || xk == OpKind::Yield ||
                            (is_control(xk) && known_whole(x)));
        }
      whole_.put(oi.v, whole);
    }
    if (!whole) return false;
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
      Module trial = m_;
      if (vectorize_loops(trial, fn_, nullptr)) {
        // A vectorized loop is no longer in the function; op indices are
        // stable, since passes only append ops.
        std::vector<uint8_t> kept(trial.num_ops(), 0);
        walk_region(trial, trial.functions[fn_].body, [&](OpId x, RegionId) {
          if (x.v < kept.size()) kept[x.v] = 1;
        });
        vec_.assign(m_.num_ops(), 0);
        walk_region(m_, m_.functions[fn_].body, [&](OpId x, RegionId) {
          if (m_.op(x).kind == OpKind::For &&
              (x.v >= kept.size() || !kept[x.v]))
            vec_[x.v] = 1;
        });
      }
    }
    return (oi.v < vec_.size() && vec_[oi.v]) ||
           loop_runs_better_in_blocks(m_, fn_, oi);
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
      fail_ = Fail::None;
      visits_ = resolved_ = recorded_ = body_ = whole_ops_ = 0;
      rec_depth_ = INT_MAX;
      limit_ = budget_;
      block_ = -1;
      arm_ = -1;
      const bool ok = op(nest, 0) && results();
      budget_ = limit_ - visits_;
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
  double known_value(ValueId v) {
    const double* x = ev_->value(v);
    const int64_t n = len(m_, v);
    if (n == 1) return x[0];
    uint64_t h = (uint64_t)n;
    for (int64_t i = 0; i < n; i += n / 16 + 1) {
      uint64_t bits;
      std::memcpy(&bits, &x[i], sizeof bits);
      h = (h ^ bits) * 1099511628211ull;
    }
    vector<uint32_t>& same = big_of_[h];
    for (uint32_t k : same)
      if ((int64_t)big_[k].size() == n &&
          std::memcmp(big_[k].data(), x, (size_t)n * sizeof(double)) == 0)
        return (double)k;
    big_.emplace_back(x, x + n);
    same.push_back((uint32_t)big_.size() - 1);
    return (double)same.back();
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
        const double* x = ev_->value(a);
        plan_.slots[(size_t)s].known.assign(x, x + len(m_, a));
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
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Unary:
      case OpKind::Binary:
      case OpKind::Ternary:
      case OpKind::Cmp:
      case OpKind::Select:
      case OpKind::Cast:
      case OpKind::Extract:
      case OpKind::Insert:
      case OpKind::Gather:
      case OpKind::ScatterAdd:
      case OpKind::Broadcast:
      case OpKind::Reshape:
      case OpKind::Concat:
      case OpKind::Reduce:
      case OpKind::CallKernel:
      case OpKind::Yield:
      case OpKind::TapePushF64:
      case OpKind::TapePopF64:
      case OpKind::TapePushBit:
      case OpKind::TapePopBit:
      case OpKind::TapePushTrip:
      case OpKind::TapePopTrip:
      case OpKind::TapeReadF64:
      case OpKind::TapeReadBit:
      case OpKind::TapeReadTrip:
      case OpKind::AdjAccum:
      case OpKind::AdjZero:
      case OpKind::AdjRead:
      case OpKind::Copy:
      case OpKind::CheckIndex:
      case OpKind::DotRun:
      case OpKind::Count_:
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
    for (int j = 0; j < o.n_out; ++j) set_known(m_.out(o, j));
    resolved_ += computes(o);
    return true;
  }

  // A control op that data decide whole: its work moves to prep, and its
  // ops count toward what the loop ran, inner loops for one trip.
  bool run_known(OpId oi) {
    int64_t left = limit_ - visits_;
    const bool ran = ev_->run_counted(oi, &left);
    limit_ = visits_ + left;
    if (!ran) return fail(Fail::Stop);
    ++resolved_;
    const Op w = m_.op(oi);
    double lo = 0, hi = 0;
    const int64_t trips = w.kind == OpKind::For &&
                                  known_scalar(m_.in(w, 0), &lo) &&
                                  known_scalar(m_.in(w, 1), &hi)
                              ? std::max<int64_t>(0, (int64_t)(hi - lo) + 1)
                              : 1;
    int64_t n = 0;
    for (int k = 0; k < w.n_regions; ++k)
      walk_region(m_, w.region_id(k), [&](OpId, RegionId) { ++n; });
    whole_ops_ += trips * n;
    for (int j = 0; j < w.n_out; ++j) set_known(m_.out(w, j));
    return true;
  }

  bool op_for(OpId oi, int depth) {
    const Op o = m_.op(oi);
    if ((o.law & kForReverse) || o.n_regions != 1) return fail(Fail::Stop);
    double lo = 0, hi = 0;
    if (!known_scalar(m_.in(o, 0), &lo) || !known_scalar(m_.in(o, 1), &hi))
      return block_ >= 0 ? opaque(oi) : fail();
    if (known_whole(oi)) return run_known(oi);
    if (depth > 0 && vector_loop(oi))
      return depth > target_ && block_ >= 0 ? opaque(oi) : fail();
    if (depth > target_ && block_ < 0) return fail();
    const Region& body = m_.region(o, 0);
    const size_t k = body.args.size() - 1;
    if ((size_t)o.n_in != k + 2 || (size_t)o.n_out != k)
      return fail(Fail::Stop);
    vector<ValueId> cur(&m_.operands[o.first_in + 2],
                        &m_.operands[o.first_in + 2] + k);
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
    RecInst& x = cur_.insts.emplace_back();
    x.oi = oi;
    x.parent = arm_ < 0 ? -1 : arm_ / 2;
    x.arm = (uint8_t)(arm_ < 0 ? 0 : arm_ % 2);
    x.opaque = opaque;
    x.in_at = in_at;
    x.n_in = n_vals;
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

  // An If on an unknown condition: both arms, each recorded as it would
  // run. One that holds a loop is copied whole.
  bool residual_if(OpId oi, int depth) {
    int32_t loops = loops_in_.get(oi.v);
    if (loops < 0) {
      loops = 0;
      const Op o = m_.op(oi);
      for (int k = 0; k < o.n_regions; ++k)
        walk_region(m_, o.region_id(k), [&](OpId x, RegionId) {
          loops = loops || is_loop(m_.op(x).kind);
        });
      loops_in_.put(oi.v, loops);
    }
    if (loops) return opaque(oi);
    const int32_t at = instance(oi);
    if (at < 0) return false;
    const Op o = m_.op(oi);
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
        const double* x = ev_->value(v);
        r.is_known = true;
        r.known.assign(x, x + len(m_, v));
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
    entries_.assign(S, {});
    for (int64_t e = 0; e < N; ++e)
      entries_[(size_t)p.shape[(size_t)e]].push_back((int32_t)e);
    cols_.assign(S, {});
    int64_t tables = S > 1 ? N * (int64_t)(S - 1) : 0, body = 0, after = 0,
            copies = 0;
    ranks_ = false;
    for (size_t sh = 0; sh < S; ++sh) {
      const RecShape& first = p.shapes[sh];
      const vector<ValueId> type = columns(first);
      const vector<int32_t>& es = entries_[sh];
      int64_t cost = (int64_t)first.insts.size() + 1;
      body += first.weight;
      copies += first.inner;
      cols_[sh].resize((size_t)first.n_known);
      for (int32_t j = 0; j < first.n_known; ++j) {
        const auto at = [&](int32_t e) {
          return p.known[p.known_at[(size_t)e] + (size_t)j];
        };
        const double x0 = at(es[0]);
        bool same = true;
        for (int32_t e : es)
          same = same &&
                 std::memcmp(&x0, &p.known[p.known_at[(size_t)e] + (size_t)j],
                             sizeof x0) == 0;
        Col& c = cols_[sh][(size_t)j];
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
        ranks_ = true;
        tables += (int64_t)es.size() * L;
        cost += L > 1 ? 2 : 1;
      }
      after += (int64_t)es.size() * cost;
    }
    // The dispatch: each shape but the last costs a read and a branch.
    order_.resize(S);
    for (size_t sh = 0; sh < S; ++sh) order_[sh] = (int32_t)sh;
    std::stable_sort(order_.begin(), order_.end(), [&](int32_t x, int32_t y) {
      return entries_[(size_t)x].size() > entries_[(size_t)y].size();
    });
    const size_t D = order_.size();
    // Shapes used once or twice each are an unrolled copy, not a table.
    if (N > 0 && 2 * D > (size_t)N + 1) return false;
    for (size_t pos = 0; pos < D; ++pos)
      after += 2 * (int64_t)std::min(pos + 1, D - 1) *
               (int64_t)entries_[(size_t)order_[pos]].size();
    ranks_ = ranks_ && D > 1;
    if (ranks_) {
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
      for (size_t j = 0; j < cols_[0].size(); ++j)
        if (cols_[0][j].kind == Table && len(m_, type[j]) > 1)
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
    p.cols = std::move(cols_);
    p.entries = std::move(entries_);
    p.order = std::move(order_);
    p.ranks = ranks_;
    p.speculative = data_slice_ok && base_reject;
    return true;
  }

  // Replaces plan `p`'s loop by the table loop; the results' renames go to
  // `rm`, and the constants to `entry` (the start of the function).
  OpId emit(RecPlan& p, Remap& rm, vector<OpId>& entry) {
    const Op fo = m_.op(p.nest);
    const int64_t N = (int64_t)p.shape.size();
    const auto constant = [&](Type t, const double* x) {
      const auto c = new_const(m_, t, x);
      entry.push_back(c.first);
      return c.second;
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
      cond[pos] = constant(Type::vec((int32_t)N, Elem::I1), x.data());
    }
    vector<OpId> loop_ops;
    ValueId rank = k;
    if (p.ranks) {
      vector<double> x((size_t)N, 0.0);
      for (const auto& es : p.entries)
        for (size_t r = 0; r < es.size(); ++r) x[(size_t)es[r]] = (double)r;
      rank = add_value(m_, ti);
      loop_ops.push_back(add_op(
          m_, OpKind::Extract, 0,
          {constant(Type::vec((int32_t)N, Elem::I32), x.data()), k}, {rank}));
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
        int64_t bits;
        std::memcpy(&bits, &x, sizeof bits);
        auto it = literal_.find(type_key(t, bits));
        if (it == literal_.end())
          it = literal_.emplace(type_key(t, bits), constant(t, data(x).data()))
                   .first;
        return it->second;
      }
      if (c.kind == Linear) {
        ValueId v = k;
        const auto arith = [&](BinaryOp op, double x) {
          const ValueId y = add_value(m_, ti);
          ops.push_back(add_op(m_, OpKind::Binary, (uint16_t)op,
                               {v, constant(ti, &x)}, {y}));
          v = y;
        };
        if (c.b != 1.0) arith(BinaryOp::IMul, c.b);
        if (c.a != 0.0) arith(BinaryOp::IAdd, c.a);
        if (!same_shape(m_.type(v), t) || m_.type(v).flags != t.flags) {
          const ValueId y = add_value(m_, t);
          ops.push_back(add_op(m_, OpKind::Copy, 0, {v}, {y}));
          v = y;
        }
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
      const ValueId y = add_value(m_, t);
      if (L == 1) {
        ops.push_back(add_op(m_, OpKind::Extract, 0, {it->second, rank}, {y}));
        return y;
      }
      // A run of the table at rank * L.
      const double w = (double)L;
      const ValueId start = add_value(m_, ti);
      ops.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                           {rank, constant(ti, &w)}, {start}));
      const ValueId g =
          t.rank == 1 ? y : add_value(m_, Type::vec((int32_t)L, t.elem));
      ops.push_back(add_op(m_, OpKind::Gather, 0, {it->second, start}, {g}, 0,
                           kGatherRun));
      if (g != y) ops.push_back(add_op(m_, OpKind::Reshape, 0, {g}, {y}));
      return y;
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
            for (int r = 0; r < nop.n_regions; ++r)
              walk_region(m_, nop.region_id(r), [&](OpId c, RegionId) {
                const Op co = m_.op(c);
                if (co.kind != OpKind::Const) return;
                const ValueId y = m_.out(co, 0);
                auto it = cloned_.find(type_key(m_.type(y), co.aux));
                if (it == cloned_.end()) {
                  const ValueId z = add_value(m_, m_.type(y));
                  entry.push_back(
                      add_op(m_, OpKind::Const, 0, {}, {z}, co.aux));
                  it = cloned_.emplace(type_key(m_.type(y), co.aux), z).first;
                }
                rm.set(y, it->second);
              });
            local[(size_t)at] = outs_of(m_, nop);
            continue;
          }
          vector<ValueId> ys;
          for (int j = 0; j < o.n_out; ++j)
            ys.push_back(add_value(m_, m_.type(m_.out(o, j))));
          uint32_t aux = o.aux;
          if (o.kind == OpKind::CallKernel || o.kind == OpKind::Rng) {
            m_.sites.push_back(m_.sites[o.aux]);
            aux = (uint32_t)m_.sites.size() - 1;
          }
          RegionId rr{};
          if (o.kind == OpKind::If) {
            rr = RegionId{(uint32_t)m_.regions.size()};
            m_.regions.resize(m_.regions.size() + 2);
            for (int b = 0; b < 2; ++b) {
              vector<OpId> arm_ops;
              self(self, kids[(size_t)(2 * at + b)], arm_ops);
              vector<ValueId> yv;
              for (int j = 0; j < o.n_out; ++j)
                yv.push_back(val(s.ins[x.yield_at[b] + (uint32_t)j], arm_ops));
              arm_ops.push_back(add_op(m_, OpKind::Yield, 0, yv, {}));
              m_.region(RegionId{rr.v + (uint32_t)b}).ops = std::move(arm_ops);
            }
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
      const ValueId c = add_value(m_, Type::scalar(Elem::I1));
      ops.push_back(add_op(m_, OpKind::Extract, 0, {cond[pos], k}, {c}));
      const RegionId rr{(uint32_t)m_.regions.size()};
      m_.regions.resize(m_.regions.size() + 2);
      vector<ValueId> ys;
      for (ValueId v : slot_vals) ys.push_back(add_value(m_, m_.type(v)));
      for (int b = 0; b < 2; ++b) {
        vector<OpId> arm_ops;
        const vector<ValueId> end =
            b == 0 ? emit_shape((size_t)p.order[pos], slot_vals, arm_ops)
                   : self(self, pos + 1, slot_vals, arm_ops);
        arm_ops.push_back(add_op(m_, OpKind::Yield, 0, end, {}));
        m_.region(RegionId{rr.v + (uint32_t)b}).ops = std::move(arm_ops);
      }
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
  vector<int64_t> weight_;
  bool vec_done_ = false;
  vector<uint8_t> vec_;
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
  vector<vector<Col>> cols_;
  vector<vector<int32_t>> entries_;
  vector<int32_t> order_;
  bool ranks_ = false;
  bool data_carried_ = false;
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
  auto unite = [&](ValueId a, ValueId b) {
    if (!a.valid() || !b.valid() || a.v >= nv || b.v >= nv) return;
    const uint32_t ra = ac.find(a.v), rb = ac.find(b.v);
    if (ra != rb) ac.parent[std::max(ra, rb)] = std::min(ra, rb);
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if ((op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1) ||
        (op.kind == OpKind::Insert && op.n_in >= 1 && op.n_out == 1))
      unite(m.in(op, 0), m.out(op, 0));
  }
  for (size_t v = 0; v < nv; ++v) ac.parent[v] = ac.find((uint32_t)v);
  ac.leaf_uses.assign(nv, 0);
  ac.in_results.assign(nv, 0);
  ac.req_comp.assign(nv, 0);
  for (ValueId r : m.functions[fn_idx].results) {
    if (!r.valid() || r.v >= nv) continue;
    const uint32_t root = ac.parent[r.v];
    ++ac.leaf_uses[root];
    ac.in_results[root] = 1;
  }
  // Calls f(root, oi, k) for every operand use that counts, in op order.
  const auto for_each_use = [&](auto&& f) {
    for (OpId oi : I.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        if (op.kind == OpKind::Copy && op.n_in == 1 && op.n_out == 1 && k == 0)
          continue;
        const ValueId in_v = m.in(op, k);
        if (!in_v.valid() || in_v.v >= nv) continue;
        f(ac.parent[in_v.v], oi, k);
      }
    }
  };
  for (OpId oi : I.ops) {
    const Op op = m.op(oi);
    if ((op.flags & kRequiresCompensatedAdjoint) == 0) continue;
    for (int o = 0; o < op.n_out; ++o) {
      const ValueId out_v = m.out(op, o);
      if (out_v.valid() && out_v.v < nv) ac.req_comp[ac.parent[out_v.v]] = 1;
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
  if (for_oi.v >= I.op_region.size() || !I.op_region[for_oi.v].valid())
    return 0;
  const Op fo = m.op(for_oi);
  int64_t lo = 0, hi = 0;
  if ((fo.law & kForReverse) || !for_bounds(m, I, fo, &lo, &hi) || hi < lo ||
      fo.n_regions != 1)
    return 0;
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
    const bool safe =
        (!(op.flags & kMayThrow) && !calls_checked_math(op)) ||
        (op.kind == OpKind::Extract && op.n_in >= 2 &&
         const_flat_index(m, I, op, 1, op.n_in - 1, m.type(m.in(op, 0))) >= 0);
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
    const OpId d = I.def(v);
    const Op op = m.op(d);
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k)
      ins.push_back(self(self, m.in(op, k), depth + 1));
    const ValueId y = add_value(m, m.type(v));
    before.push_back(add_op(m, op.kind, op.sub, ins, {y}, op.aux, op.law,
                            (uint8_t)(op.flags & ~kMayThrow)));
    if (v.v >= copied.size()) copied.resize(v.v + 1);
    copied[v.v] = y;
    return y;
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
      const int64_t fi =
          const_flat_index(m, I, dop, 1, dop.n_in - 1, m.type(src));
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
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first != use_oi || usr.second != use_k) return false;
      ++u_body_uses;
    }
    if (u_body_uses != 1) return false;
    // If u is an Extract(base, flat_idx) inside `body`, verify no other op in
    // `body` (including nested regions) reads `base`'s alias class at the same
    // or unknown index.
    if (extract_op.valid()) {
      for (const auto& usr : alias.uses_of_root(base_root)) {
        if (!I.within(I.op_region[usr.first.v], body)) continue;
        if (usr.first == extract_op && usr.second == 0) continue;
        const Op uop = m.op(usr.first);
        if (uop.kind == OpKind::Extract && usr.second == 0 && uop.n_in >= 2) {
          const int64_t fi2 = const_flat_index(m, I, uop, 1, uop.n_in - 1,
                                               m.type(m.in(uop, 0)));
          if (fi2 >= 0 && fi2 != flat_idx) continue;
        }
        return false;
      }
    }
    out->is_spread = true;
    out->base = base;
    out->flat_idx = flat_idx;
    out->grouped = extract_op.valid();
    return true;
  };
  const auto emit_spread = [&](ActiveScalar& as, int64_t L) -> ValueId {
    const int64_t total_len = T * L;
    Type gt = Type::vec((int32_t)total_len);
    gt.flags = (uint8_t)(m.type(as.base).flags & kStaticVar);
    const ValueId g = add_value(m, gt);
    m.sites.push_back(std::move(as.site));
    before.push_back(add_op(m, OpKind::CallKernel,
                            (uint16_t)KernelCall::Forward, {as.base}, {g},
                            (uint32_t)m.sites.size() - 1));
    claimed_cells.insert({alias.find(as.base), as.flat_idx});
    return g;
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
        if (!I.within(I.op_region[usr.first.v], body)) continue;
        if (usr.first == use_oi ||
            (usr.first.v < replace.size() && replace[usr.first.v].valid()))
          continue;
        if (I.op_region[usr.first.v] == body &&
            I.op_pos[usr.first.v] > I.op_pos[use_oi.v])
          continue;
        return false;
      }
      return true;
    }
    // External invariant active slice: require u's alias class to be consumed
    // only by `use_oi` inside `body`, and verify no other read of the source
    // alias class inside `body` (including nested regions) overlaps
    // [orig_s0, orig_s0 + T * L).
    for (const auto& usr : alias.uses_of(u)) {
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first != use_oi) return false;
    }
    const int64_t lo_idx = s.orig_s0;
    const int64_t hi_idx = s.orig_s0 + T * L;
    for (const auto& usr : alias.uses_of_root(s.orig_x_root)) {
      if (!I.within(I.op_region[usr.first.v], body)) continue;
      if (usr.first == s.slice_op && usr.second == 0) continue;
      const Op uop = m.op(usr.first);
      if (uop.kind == OpKind::Extract && usr.second == 0 && uop.n_in >= 2) {
        const int64_t fi =
            const_flat_index(m, I, uop, 1, uop.n_in - 1, m.type(m.in(uop, 0)));
        if (fi >= 0 && (fi < lo_idx || fi >= hi_idx)) continue;
      } else if (uop.kind == OpKind::Gather && uop.law == kGatherRun &&
                 usr.second == 0 && uop.n_in == 2 && uop.n_out == 1 &&
                 I.op_region[usr.first.v] == body) {
        const int64_t L2 = len(m, m.out(uop, 0));
        Affine a2;
        if (L2 >= 1 && T <= INT32_MAX / L2 &&
            affine_of(m, I, m.in(uop, 1), &a2) && a2.iv == iv.v &&
            a2.coef == L2) {
          const int64_t s2_lo = L2 * lo + a2.off;
          const int64_t s2_hi = s2_lo + T * L2;
          if (s2_lo >= 0 && s2_hi <= len(m, m.in(uop, 0)) &&
              (s2_hi <= lo_idx || hi_idx <= s2_lo))
            continue;
        }
      }
      return false;
    }
    return true;
  };
  vector<OpId> body_prefix;
  std::unordered_map<int64_t, ValueId> trip_start_for_L;
  const auto get_trip_start = [&](int64_t L, const Slice& first) -> ValueId {
    if (first.zero_based) return first.start;
    auto it = trip_start_for_L.find(L);
    if (it != trip_start_for_L.end()) return it->second;
    const Type ti = Type::scalar(Elem::I32);
    ValueId idx = iv;
    if (lo != 0) {
      const double lo_d = (double)lo;
      const auto lo_c = new_const(m, ti, &lo_d);
      before.push_back(lo_c.first);
      const ValueId sub = add_value(m, ti);
      body_prefix.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                                   {iv, lo_c.second}, {sub}));
      idx = sub;
    }
    const double l_d = (double)L;
    const auto l_c = new_const(m, ti, &l_d);
    before.push_back(l_c.first);
    const ValueId st = add_value(m, ti);
    body_prefix.push_back(add_op(m, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                                 {idx, l_c.second}, {st}));
    trip_start_for_L[L] = st;
    return st;
  };
  // The whole vector of a slice: X itself, or its T * L elements from s0.
  const auto whole = [&](const Slice& s, int64_t L) {
    if (s.s0 == 0 && len(m, s.x) == T * L) return s.x;
    const double s0 = (double)s.s0;
    const auto c = new_const(m, Type::scalar(Elem::I32), &s0);
    before.push_back(c.first);
    Type t = Type::vec((int32_t)(T * L));
    t.flags = (uint8_t)(m.type(s.x).flags & kStaticVar);
    const ValueId w = add_value(m, t);
    before.push_back(add_op(m, OpKind::Gather, 0, {s.x, c.second}, {w}, 0,
                            kGatherRun, kMayThrow));
    return w;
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
    if (op.kind == OpKind::Gather && op.law == kGatherRun && op.n_in == 2) {
      const ValueId x = m.in(op, 0);
      Affine a;
      if (!invariant(x) || !f64(m, x) || m.type(x).rank != 1 ||
          !affine_of(m, I, m.in(op, 1), &a) || a.iv != iv.v || a.coef != L)
        continue;
      const int64_t s0 = L * lo + a.off;
      if (s0 < 0 || s0 + T * L > len(m, x)) continue;
      slices[y.v] = Slice{x,
                          s0,
                          m.in(op, 1),
                          s0 == 0,
                          /*hoisted=*/false,
                          oi,
                          alias.find(x),
                          s0,
                          /*valid=*/true};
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
    const Slice* first = nullptr;
    bool ok = true;
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (const Slice* sl = get_slice(u); sl && len(m, u) == L) {
        if (!first) first = sl;
        continue;
      }
      ok = scalars_ok && len(m, u) == 1 && f64(m, u);
    }
    if (!ok || !first) continue;
    // Phase 1: validate every slice and scalar operand and check kernel
    // rebinding before mutating Module.
    vector<ActiveScalar> active_scalars((size_t)op.n_in);
    std::set<CellKey> new_cells;
    const int64_t total_len = T * L;
    for (int k = 0; ok && k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (const Slice* sl = get_slice(u); sl && len(m, u) == L) {
        if (I.act(u)) ok = check_active_slice(oi, u, *sl, L);
        continue;
      }
      if (!I.act(u)) {
        ok = can_outside(can_outside, u, 0);
      } else {
        ok = check_active_scalar(oi, k, u, &active_scalars[(size_t)k]);
        if (ok) {
          auto& as = active_scalars[(size_t)k];
          const CellKey ck{alias.find(as.base), as.flat_idx};
          if (!new_cells.insert(ck).second) {
            ok = false;
            break;
          }
          const bool pairwise = op.kind == OpKind::Binary && op.law == 0 &&
                                L > kPairwiseBlock &&
                                ((BinaryOp)op.sub == BinaryOp::Add ||
                                 (BinaryOp)op.sub == BinaryOp::Sub ||
                                 (BinaryOp)op.sub == BinaryOp::Mul);
          const int32_t spread_flags =
              (as.grouped ? 1 : 0) | (pairwise ? 2 : 0);
          const int64_t base_len = len(m, as.base);
          if (as.flat_idx < 0 || as.flat_idx >= base_len ||
              as.flat_idx > INT32_MAX || !fits_i32(base_len) || T > INT32_MAX ||
              L > INT32_MAX ||
              !bind_kernel_site(
                  OP_GATHER, /*variant=*/2, {base_len}, total_len,
                  {(int32_t)as.flat_idx, (int32_t)T, (int32_t)L, spread_flags},
                  nullptr, &as.site)) {
            ok = false;
            break;
          }
          as.site.adjoint_mask = 0x1;
          as.site.may_throw = false;
        }
      }
    }
    if (!ok) continue;
    vector<int64_t> lens;
    lens.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if ((get_slice(u) && len(m, u) == L) ||
          active_scalars[(size_t)k].is_spread)
        lens.push_back(total_len);
      else
        lens.push_back(1);
    }
    // Phase 2: commit — guaranteed to succeed.
    vector<ValueId> scalar((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      if (get_slice(u) && len(m, u) == L) continue;
      if (active_scalars[(size_t)k].is_spread) {
        scalar[(size_t)k] = emit_spread(active_scalars[(size_t)k], L);
      } else {
        scalar[(size_t)k] = outside(outside, u, 0);
      }
    }
    vector<ValueId> ins;
    ins.reserve((size_t)op.n_in);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId u = m.in(op, k);
      Slice* sl = get_slice(u);
      ValueId v = scalar[(size_t)k].valid() ? scalar[(size_t)k] : u;
      if (sl && len(m, u) == L) {
        if (sl->s0 != 0 || len(m, sl->x) != T * L) {
          sl->x = whole(*sl, L);
          sl->s0 = 0;
        }
        v = sl->x;
      }
      ins.push_back(v);
    }
    Type ht = Type::vec((int32_t)(T * L));
    ht.flags = (uint8_t)(m.type(y).flags & kStaticVar);
    const ValueId h = add_value(m, ht);
    before.push_back(
        add_op(m, op.kind, op.sub, ins, {h}, op.aux, op.law, op.flags));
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
  for (OpId& oi : bops) {
    if (oi.v < replace.size() && replace[oi.v].valid()) oi = replace[oi.v];
  }
  if (!body_prefix.empty())
    bops.insert(bops.begin(), body_prefix.begin(), body_prefix.end());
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
  if (for_oi.v >= I.op_region.size() || !I.op_region[for_oi.v].valid())
    return 0;
  const Op fo = m.op(for_oi);
  int64_t lo = 0, hi = 0;
  if ((fo.law & kForReverse) || !for_bounds(m, I, fo, &lo, &hi) || hi < lo ||
      fo.n_regions != 1 || fo.n_out != 1 || fo.n_in != 3)
    return 0;
  const RegionId body = fo.region_id(0);
  const Region& R = m.region(body);
  if (R.args.size() != 2 || R.ops.empty()) return 0;
  const Op yi = m.op(R.ops.back());
  if (yi.kind != OpKind::Yield || yi.n_in != 1) return 0;
  const ValueId x = R.args[1], init = m.in(fo, 2), out = m.out(fo, 0);
  const Type xt = m.type(x);
  if (!f64(m, x)) return 0;
  const double* data = opt.data_ptr;
  int64_t data_size = opt.data_size;
  if (!data && !m.data_pool.empty()) {
    data = m.data_pool.data();
    data_size = (int64_t)m.data_pool.size();
  }
  vector<uint8_t> is_data(m.types.size(), 0), moved(m.types.size(), 0);
  vector<OpId> data_defs;
  vector<uint8_t> data_def_set(m.num_ops(), 0);
  vector<ValueId> sources{init};
  vector<uint8_t> source_set(m.types.size(), 0);
  source_set[init.v] = 1;
  is_data[R.args[0].v] = 1;
  moved[x.v] = 1;
  vector<uint8_t> data_read(m.types.size(), 0);
  vector<uint8_t> moved_read(m.types.size(), 0);
  vector<uint32_t> moved_read_list{init.v};
  moved_read[init.v] = 1;
  const auto outside_data = [&](ValueId v) {
    const OpId d = I.def(v);
    if (!d.valid() || I.within(I.op_region[d.v], body)) return false;
    const Op op = m.op(d);
    return op.kind == OpKind::Const ||
           (op.kind == OpKind::Arg && data &&
            (int64_t)op.aux + len(m, v) <= data_size);
  };
  const auto data_value = [&](ValueId v) {
    if (is_data[v.v]) return true;
    if (!outside_data(v)) return false;
    data_read[v.v] = 1;
    const OpId d = I.def(v);
    if (!data_def_set[d.v]) {
      data_def_set[d.v] = 1;
      data_defs.push_back(d);
    }
    return true;
  };
  const auto moved_value = [&](ValueId v) {
    if (moved[v.v]) return true;
    const RegionId r = I.region_of(v);
    if (!r.valid() || I.within(r, body) || !f64(m, v)) return false;
    if (!moved_read[v.v]) {
      moved_read[v.v] = 1;
      moved_read_list.push_back(v.v);
    }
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
  if (!moved_value(m.in(yi, 0))) return 0;
  for (uint32_t v : moved_read_list)
    if (data_read[v]) return 0;
  int64_t total = 0;
  vector<int64_t> offset;
  for (ValueId s : sources) {
    offset.push_back(total);
    total += len(m, s);
  }
  vector<OpId> setup = data_defs;
  for (int k = 0; k < 2; ++k) {
    const OpId d = I.def(m.in(fo, k));
    if (d.valid() && !data_def_set[d.v]) {
      data_def_set[d.v] = 1;
      setup.push_back(d);
    }
  }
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
  vector<int32_t> idx;
  idx.reserve(codes.size());
  vector<uint8_t> used(sources.size(), 0);
  std::set<std::pair<uint32_t, int64_t>> seen_active_cells;
  for (double c : codes) {
    if (!(c >= 0 && c < (double)total) || c != std::trunc(c)) return 0;
    const int64_t e = (int64_t)c;
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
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
  for (int32_t& e : idx) {
    size_t s = sources.size() - 1;
    while (offset[s] > e) --s;
    e = (int32_t)(e + shift[s]);
  }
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
    if (m.type(v).rank != 1) {
      Type ft = Type::vec((int32_t)len(m, v));
      ft.flags = (uint8_t)(m.type(v).flags & kStaticVar);
      const ValueId f = add_value(m, ft);
      ops.push_back(add_op(m, OpKind::Reshape, 0, {v}, {f}));
      v = f;
    }
    parts.push_back(v);
  }
  ValueId src = parts[0];
  if (parts.size() > 1) {
    uint8_t sv = 0;
    for (ValueId v : parts) sv |= (uint8_t)(m.type(v).flags & kStaticVar);
    Type ct = Type::vec((int32_t)at);
    ct.flags = sv;
    src = add_value(m, ct);
    ops.push_back(add_op(m, OpKind::Concat, 0, parts, {src}));
  }
  ValueId g;
  if (is_identity) {
    g = src;
  } else {
    if (rem_doubles) *rem_doubles -= (int64_t)idx.size();
    vector<double> fi(idx.begin(), idx.end());
    const auto ic =
        new_const(m, Type::vec((int32_t)idx.size(), Elem::I32), fi.data());
    ops.push_back(ic.first);
    Type gt = Type::vec((int32_t)idx.size());
    gt.flags = (uint8_t)((m.type(src).flags | xt.flags) & kStaticVar);
    g = add_value(m, gt);
    ops.push_back(add_op(m, OpKind::Gather, 0, {src, ic.second}, {g}));
  }
  if (!same_shape(m.type(g), m.type(out)) ||
      (m.type(g).flags & kStaticVar) != (m.type(out).flags & kStaticVar)) {
    Type rt = m.type(out);
    rt.flags = (uint8_t)((m.type(g).flags | xt.flags) & kStaticVar);
    const ValueId r = add_value(m, rt);
    ops.push_back(add_op(m, OpKind::Reshape, 0, {g}, {r}));
    g = r;
  }
  vector<OpId>& pops = m.region(I.op_region[for_oi.v]).ops;
  const size_t pos = I.op_pos[for_oi.v];
  pops.erase(pops.begin() + (ptrdiff_t)pos);
  pops.insert(pops.begin() + (ptrdiff_t)pos, ops.begin(), ops.end());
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
  const auto const_gather_indices = [&](const Op& g, int64_t src_len,
                                        vector<int32_t>* out) -> bool {
    if (g.kind != OpKind::Gather || g.n_in != 2 || g.n_out != 1) return false;
    const int64_t out_len = len(m, m.out(g, 0));
    if (out_len <= 0 || src_len <= 0) return false;
    const ValueId idx_v = m.in(g, 1);
    const OpId idx_def = I.def(idx_v);
    if (!idx_def.valid() || m.op(idx_def).kind != OpKind::Const) return false;
    const Op co = m.op(idx_def);
    if (g.law & kGatherRun) {
      if (len(m, idx_v) != 1 || co.aux >= m.pool.size()) return false;
      const double s = m.pool[co.aux];
      if (!std::isfinite(s) || std::trunc(s) != s || !narrow<int32_t>(s))
        return false;
      const int64_t s0 = (int64_t)s;
      if (s0 < 0 || out_len > src_len - s0) return false;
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
      const double v = m.pool[co.aux + (size_t)k];
      if (!std::isfinite(v) || std::trunc(v) != v || !narrow<int32_t>(v) ||
          v < 0 || v >= (double)src_len)
        return false;
      (*out)[(size_t)k] = (int32_t)v;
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
    if (oi.v < claimed_ops.size() && claimed_ops[oi.v]) continue;
    const Op g2 = m.op(oi);
    if (g2.kind != OpKind::Gather || g2.n_in != 2 || g2.n_out != 1) continue;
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
    if (!g1_id.valid() || m.op(g1_id).kind != OpKind::Gather) continue;
    if (g1_id.v < claimed_ops.size() && claimed_ops[g1_id.v]) continue;
    bool hop_claimed = false;
    for (OpId h : hop_ops)
      if (h.v < claimed_ops.size() && claimed_ops[h.v]) hop_claimed = true;
    if (hop_claimed) continue;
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
      if (I.op_region[g1_id.v] != I.op_region[oi.v]) continue;
      bool hops_same_region = true;
      for (OpId h : hop_ops)
        if (I.op_region[h.v] != I.op_region[oi.v]) hops_same_region = false;
      if (!hops_same_region) continue;
      // Proof A: sole-use intermediate alias classes -> place fused Gather at
      // g1's exact position (preserving x_bar accumulation order even if x has
      // other consumers).
      ValueId fan;
      uint32_t fan_root = UINT32_MAX;
      int multi_classes = 0;
      for (ValueId v : chain_vals) {
        const uint32_t vr = alias.find(v);
        if (alias.uses(v) != 1) {
          if (vr != fan_root) {
            fan = v;
            fan_root = vr;
            ++multi_classes;
          }
        }
      }
      if (multi_classes == 0) {
        place_at_g1 = true;
      } else if (multi_classes == 1 && alias.uses(x) == 1) {
        // Proof B: x's alias class has sole use (g1 only) and one intermediate
        // alias class `fan_root` fans out to pairwise-disjoint constant
        // Gather/Extract consumers in the same region -> each x_bar slot is
        // written at most once.
        bool disjoint_ok = !alias.is_result(fan);
        vector<uint8_t> touched((size_t)len(m, fan), 0);
        for (const auto& usr : alias.uses_of_root(fan_root)) {
          if (!disjoint_ok) break;
          const OpId uoi = usr.first;
          if (usr.second != 0 || I.op_region[uoi.v] != I.op_region[g1_id.v]) {
            disjoint_ok = false;
            break;
          }
          const Op uop = m.op(uoi);
          const ValueId u_in = m.in(uop, 0);
          if (len(m, u_in) != len(m, fan)) {
            disjoint_ok = false;
            break;
          }
          if (uop.kind == OpKind::Gather) {
            vector<int32_t> uidx;
            if (!const_gather_indices(uop, len(m, u_in), &uidx) ||
                !is_injective(uidx)) {
              disjoint_ok = false;
              break;
            }
            for (int32_t e : uidx) {
              if (e < 0 || (size_t)e >= touched.size() || touched[(size_t)e]) {
                disjoint_ok = false;
                break;
              }
              touched[(size_t)e] = 1;
            }
          } else if (uop.kind == OpKind::Extract && uop.n_in >= 2) {
            const int64_t fi =
                const_flat_index(m, I, uop, 1, uop.n_in - 1, m.type(u_in));
            if (fi < 0 || (size_t)fi >= touched.size() || touched[(size_t)fi]) {
              disjoint_ok = false;
              break;
            }
            touched[(size_t)fi] = 1;
          } else {
            disjoint_ok = false;
            break;
          }
        }
        if (!disjoint_ok) continue;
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
    vector<OpId> seq;
    const bool identity_ok =
        run && comp[0] == 0 && (int64_t)comp.size() == len(m, x) &&
        same_shape(m.type(x), ot) &&
        (m.type(x).flags & kStaticVar) == (ot.flags & kStaticVar) &&
        (!active_default || alias.uses(x) == 1);
    if (identity_ok) {
      repl[oi.v].clear();
      claimed_ops[oi.v] = 1;
      if (place_at_g1) {
        repl[g1_id.v].clear();
        claimed_ops[g1_id.v] = 1;
        for (OpId h : hop_ops) {
          repl[h.v].clear();
          claimed_ops[h.v] = 1;
        }
      }
      rm.set(out, x);
      ++n;
      continue;
    }
    const int64_t need = run ? 1 : (int64_t)comp.size();
    if (rem_doubles && need > *rem_doubles) continue;
    if (rem_doubles) *rem_doubles -= need;
    const Type gt = ot.rank == 1 ? ot : [&] {
      Type t = Type::vec((int32_t)comp.size(), ot.elem);
      t.flags = (uint8_t)(ot.flags & kStaticVar);
      return t;
    }();
    const ValueId gv = ot.rank == 1 ? out : add_value(m, gt);
    if (run) {
      const double s0 = (double)comp[0];
      const auto sc = new_const(m, Type::scalar(Elem::I32), &s0);
      entry.push_back(sc.first);
      seq.push_back(
          add_op(m, OpKind::Gather, 0, {x, sc.second}, {gv}, 0, kGatherRun));
    } else {
      vector<double> fi(comp.begin(), comp.end());
      const auto ic =
          new_const(m, Type::vec((int32_t)comp.size(), Elem::I32), fi.data());
      entry.push_back(ic.first);
      seq.push_back(add_op(m, OpKind::Gather, 0, {x, ic.second}, {gv}));
    }
    if (gv != out) seq.push_back(add_op(m, OpKind::Reshape, 0, {gv}, {out}));
    if (place_at_g1) {
      repl[g1_id.v] = std::move(seq);
      repl[oi.v].clear();
      claimed_ops[g1_id.v] = 1;
      claimed_ops[oi.v] = 1;
      for (OpId h : hop_ops) {
        repl[h.v].clear();
        claimed_ops[h.v] = 1;
      }
    } else {
      repl[oi.v] = std::move(seq);
      claimed_ops[oi.v] = 1;
    }
    ++n;
  }
  if (!n) return 0;
  vector<RegionId> regions;
  walk_regions(m, m.functions[fn_idx].body,
               [&](RegionId r) { regions.push_back(r); });
  for (RegionId r : regions) {
    vector<OpId> ops;
    ops.reserve(m.region(r).ops.size());
    for (OpId oi : m.region(r).ops) {
      if (oi.v < claimed_ops.size() && claimed_ops[oi.v])
        ops.insert(ops.end(), repl[oi.v].begin(), repl[oi.v].end());
      else
        ops.push_back(oi);
    }
    m.region(r).ops = std::move(ops);
  }
  if (!entry.empty()) {
    vector<OpId>& eops = m.region(m.functions[fn_idx].body).ops;
    eops.insert(eops.begin(), entry.begin(), entry.end());
  }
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
  for (auto it = fors.rbegin(); it != fors.rend(); ++it) {
    const int h = hoist_trip_slices(m, fn_idx, *it, ensure_I(), cached_alias);
    if (h) {
      dead_code(m, fn_idx);
      cached_I.reset();
      cached_alias.reset();
      slice_changes += h;
    }
    const int g = gather_copy_loop(m, fn_idx, *it, ensure_I(), opt, &rem_evals,
                                   &rem_doubles, cached_alias);
    if (g) {
      cached_I.reset();
      cached_alias.reset();
      slice_changes += g;
    }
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
    if (slice_changes) {
      const int removed = dead_code(m, fn_idx);
      if (stats) stats->ops_removed += removed;
    }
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
    if (total) {
      const int removed = dead_code(m, fn_idx);
      if (stats) stats->ops_removed += removed;
    }
    int64_t rem_doubles = rec.remaining_doubles();
    SpecOpMap spec_by_op;
    for (const auto& kv : spec_loops) spec_by_op.set(kv.second.v, kv.first);
    const int slice_changes = run_trip_slice_and_gather_rewrites(
        m, fn_idx, opt, stats, budget, has_spec ? &spec_by_op : nullptr,
        failed_spec, &rem_evals, &rem_doubles);
    if (failed_spec && std::find(failed_spec->begin(), failed_spec->end(), 1) !=
                           failed_spec->end())
      return 0;
    final_rem_doubles = rem_doubles;
    return total + slice_changes;
  };
  vector<std::pair<size_t, OpId>> spec_loops;
  int total = rec.apply(has_spec ? &spec_loops : nullptr);
  vector<uint8_t> failed_spec;
  total = run_post(total, spec_loops, has_spec ? &failed_spec : nullptr);
  if (std::find(failed_spec.begin(), failed_spec.end(), 1) !=
      failed_spec.end()) {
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
  data_ = opt.data_ptr;
  data_size_ = opt.data_size;
  if (!data_ && !m.data_pool.empty()) {
    data_ = m.data_pool.data();
    data_size_ = (int64_t)m.data_pool.size();
  }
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
    if (d.kind == OpKind::Arg) {
      if (!data_ || (int64_t)d.aux + len(m_, fr.v) > data_size_) return false;
      work.push_back({fr.v, true});
      continue;
    }
    if (d.kind == OpKind::Const) {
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
    if (oi.v < outer_failed_.size() && outer_failed_[oi.v]) return false;
    if (oi.v >= outer_done_.size() || !outer_done_[oi.v]) ++uncached_outer;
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

LoopDataEvalSummary LoopDataSliceEvaluator::eval_scalar_summary(
    ValueId root, RegionId body_r, ValueId iv, int64_t lo, int64_t N) {
  LoopDataEvalSummary res;
  if (N < 1 || !budget_->can_eval(N)) return res;
  LoopDataSlice slice;
  if (!collect_slice({root}, body_r, iv, &slice)) return res;
  const int64_t inner_cost =
      N * std::max<int64_t>(1, (int64_t)slice.inner_ops.size());
  if (!check_and_eval_outer(slice.outer_ops, inner_cost)) return res;

  FoldEvaluator& fe = ensure_ev();
  if (slice.inner_ops.empty()) budget_->eval_ops += N;

  // Neumaier compensated sum across iv = lo .. lo + N - 1.
  double sum = 0.0;
  double comp = 0.0;
  double sum_abs = 0.0;
  for (int64_t t = 0; t < N; ++t) {
    const double iv_val = (double)(lo + t);
    fe.set(iv, &iv_val);
    for (OpId oi : slice.inner_ops) {
      if (!fe.run_one(oi)) return res;
    }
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
      if (std::abs(sum) >= aval)
        comp += (sum - next) + val;
      else
        comp += (val - next) + sum;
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
    sum_lo = (std::abs(sum) >= std::abs(comp)) ? ((sum - sum_hi) + comp)
                                               : ((comp - sum_hi) + sum);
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
  if (N < 1 || !budget_->can_eval(N)) return false;
  LoopDataSlice slice;
  if (!collect_slice(roots, body_r, iv, &slice)) return false;
  const int64_t inner_cost =
      N * std::max<int64_t>(1, (int64_t)slice.inner_ops.size());
  if (!check_and_eval_outer(slice.outer_ops, inner_cost)) return false;

  FoldEvaluator& fe = ensure_ev();
  if (slice.inner_ops.empty()) budget_->eval_ops += N;
  for (int64_t t = 0; t < N; ++t) {
    const double iv_val = (double)(lo + t);
    fe.set(iv, &iv_val);
    for (OpId oi : slice.inner_ops) {
      if (!fe.run_one(oi)) return false;
    }
    bool all_t = true;
    for (ValueId target : roots) {
      if (*fe.value(target) == 0.0) {
        all_t = false;
        break;
      }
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
  if (N < 1 || !budget_->can_eval(N)) return false;
  LoopDataSlice slice;
  if (!collect_slice({cond}, body_r, iv, &slice) || slice.inner_ops.empty())
    return false;
  const int64_t inner_cost =
      N * std::max<int64_t>(1, (int64_t)slice.inner_ops.size());
  if (!check_and_eval_outer(slice.outer_ops, inner_cost)) return false;

  FoldEvaluator& fe = ensure_ev();
  idx_true->reserve((size_t)N);
  idx_false->reserve((size_t)N);
  for (int64_t t = 0; t < N; ++t) {
    const int64_t iv_i = lo + t;
    const double iv_val = (double)iv_i;
    fe.set(iv, &iv_val);
    for (OpId oi : slice.inner_ops) {
      if (!fe.run_one(oi)) return false;
    }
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
  for (int k = 0; k < op.n_regions; ++k)
    for (OpId oi : m.region(op, k).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Yield || x.kind == OpKind::CheckIndex) continue;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & (kForReverse | kLoopPushTrip)))
          return false;
        if (x.kind == OpKind::While && (x.law & kLoopPushTrip)) return false;
        if (x.kind == OpKind::If && (x.law & kIfPushBit)) return false;
        if (!data_pure_subtree(m, x)) return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

// Like data_pure_subtree, but also permits OpKind::Reject (throwing domain
// checks). Used for zero-table check-loop elimination and O(1) data reductions
// that are only rewritten when every trip succeeds without throwing.
bool data_check_only_subtree(const Module& m, const Op& op) {
  for (int k = 0; k < op.n_regions; ++k)
    for (OpId oi : m.region(op, k).ops) {
      const Op x = m.op(oi);
      if (x.kind == OpKind::Yield || x.kind == OpKind::CheckIndex ||
          x.kind == OpKind::Reject)
        continue;
      if (is_control(x.kind)) {
        if (x.kind == OpKind::For && (x.law & (kForReverse | kLoopPushTrip)))
          return false;
        if (x.kind == OpKind::While && (x.law & kLoopPushTrip)) return false;
        if (x.kind == OpKind::If && (x.law & kIfPushBit)) return false;
        if (!data_check_only_subtree(m, x)) return false;
        continue;
      }
      if (!pure_kind(m, x)) return false;
    }
  return true;
}

bool all_slices_identical(const vector<double>& data, int64_t T,
                          int64_t elem_len) {
  if (T <= 1) return true;
  const double* base = data.data();
  for (int64_t t = 1; t < T; ++t) {
    const double* cur = base + t * elem_len;
    for (int64_t k = 0; k < elem_len; ++k)
      if (bits_of(base[k]) != bits_of(cur[k])) return false;
  }
  return true;
}

class LoopDataHoistAndSpec {
 public:
  LoopDataHoistAndSpec(Module& m, uint32_t fn_idx, const PassOptions& opt,
                       PassStats* stats, const StageMap& stage,
                       PrepEvalBudget* budget)
      : m_(m),
        fn_(fn_idx),
        stats_(stats),
        stage_(stage),
        budget_(budget),
        total_table_bytes_(&budget->table_bytes),
        eval_count_(&budget->eval_ops) {
    data_ = opt.data_ptr;
    data_size_ = opt.data_size;
    if (!data_ && !m.data_pool.empty()) {
      data_ = m.data_pool.data();
      data_size_ = (int64_t)m.data_pool.size();
    }
  }

  int run() {
    if (*eval_count_ >= budget_->max_eval_ops) return 0;
    const RegionId body = m_.functions[fn_].body;
    {
      const vector<OpId> top_ops = m_.region(body).ops;
      ev_ = std::make_unique<FoldEvaluator>(m_, data_, top_ops, eval_count_);
      Scope root;
      root.T = 1;
      root.tuples.push_back({});
      // Populate all 0-input Const and valid Data Arg ops across the function.
      walk_region(m_, body, [&](OpId oi, RegionId) {
        if (*eval_count_ >= budget_->max_eval_ops) return;
        const Op op = m_.op(oi);
        if (op.kind == OpKind::Const && op.n_out == 1) {
          const ValueId y = m_.out(op, 0);
          if (ev_->has_prefilled(y) || ev_->run_one(oi)) {
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = len(m_, y);
            ve.iv_deps = 0;
            ve.data = ev_->copy(y);
            root.local_vals.emplace(y.v, std::move(ve));
            if (y.v >= is_const_val_.size()) is_const_val_.resize(y.v + 1, 0);
            is_const_val_[y.v] = 1;
          }
        } else if (op.kind == OpKind::Arg && op.n_out == 1) {
          const ValueId y = m_.out(op, 0);
          if (data_ && (int64_t)op.aux + len(m_, y) <= data_size_ &&
              (ev_->has_prefilled(y) || ev_->run_one(oi))) {
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = len(m_, y);
            ve.iv_deps = 0;
            ve.data = ev_->copy(y);
            root.local_vals.emplace(y.v, std::move(ve));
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

  const ValEntry* lookup(ValueId v, const Scope& sc) const {
    auto it = sc.local_vals.find(v.v);
    if (it != sc.local_vals.end()) return &it->second;
    if (sc.parent == nullptr) return nullptr;
    const ValEntry* pv = lookup(v, *sc.parent);
    if (pv == nullptr) return nullptr;
    if (pv->uniform) return pv;
    if (!sc.inherit_nonuniform) return nullptr;
    // Project parent non-uniform entry along sc.parent_map.
    ValEntry proj;
    proj.heavy_count = pv->heavy_count;
    proj.elem_len = pv->elem_len;
    proj.iv_deps = pv->iv_deps;
    proj.cone_cost = pv->cone_cost;
    proj.data.resize((size_t)(sc.T * pv->elem_len));
    for (int64_t t = 0; t < sc.T; ++t) {
      const int32_t pt = sc.parent_map[(size_t)t];
      std::copy_n(pv->data.data() + (int64_t)pt * pv->elem_len, pv->elem_len,
                  proj.data.data() + t * pv->elem_len);
    }
    if (all_slices_identical(proj.data, sc.T, pv->elem_len)) {
      proj.uniform = true;
      proj.heavy_count = 0;
      proj.iv_deps = 0;
      proj.data.resize((size_t)pv->elem_len);
    }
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
    if (!ve.uniform ||
        (old_v.v < is_const_val_.size() && is_const_val_[old_v.v]))
      return false;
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
        op.kind == OpKind::CallKernel || op.kind == OpKind::Unary ||
        op.kind == OpKind::Reduce || op.kind == OpKind::For ||
        op.kind == OpKind::If || op.kind == OpKind::While;
    if (!always_worth && ve.heavy_count < 2) return;

    auto try_build = [&](uint64_t mask, TableCand* out) -> bool {
      vector<int> dims;
      for (size_t d = 0; d < sc.loops.size(); ++d) {
        if ((mask >> d) & 1ULL) {
          if (m_.type(sc.loops[d].iv).elem != Elem::I32) return false;
          if (sc.loops[d].trip <= 0) return false;
          dims.push_back((int)d);
        }
      }
      if (dims.empty()) return false;
      const int64_t max_tuples = dims.size() == 1 ? budget_->max_1d_tuples
                                                  : budget_->max_nested_tuples;
      const int64_t max_bytes = dims.size() == 1
                                    ? budget_->max_1d_table_bytes
                                    : budget_->max_per_loop_table_bytes;
      int64_t P = 1;
      for (int d : dims) {
        if (P > max_tuples / sc.loops[(size_t)d].trip) return false;
        P *= sc.loops[(size_t)d].trip;
      }
      if (P < 2 || P > max_tuples) return false;
      // Only table-ize if the replaced cone is strictly heavier than the
      // flat-index + lookup ops we would emit (except for expensive ops).
      const int idx_cost = (int)dims.size() * 2 + (ve.elem_len > 1 ? 1 : 0);
      if (!always_worth && ve.cone_cost <= idx_cost) return false;
      if (P > max_bytes / ((int64_t)sizeof(double) * ve.elem_len)) return false;
      const int64_t cand_bytes = P * ve.elem_len * (int64_t)sizeof(double);
      if (*total_table_bytes_ + reserved_table_bytes_ + cand_bytes >
          budget_->max_table_bytes)
        return false;
      vector<double> tbl((size_t)(P * ve.elem_len), 0.0);
      vector<uint8_t> filled((size_t)P, 0);
      for (int64_t t = 0; t < sc.T; ++t) {
        int64_t slot = 0;
        for (int d : dims) {
          const int64_t off =
              sc.tuples[(size_t)t][(size_t)d] - sc.loops[(size_t)d].lo;
          if (off < 0 || off >= sc.loops[(size_t)d].trip) return false;
          slot = slot * sc.loops[(size_t)d].trip + off;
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

    TableCand cand;
    if (try_build(ve.iv_deps, &cand)) {
      reserved_table_bytes_ +=
          (int64_t)cand.table.size() * (int64_t)sizeof(double);
      table_cands_.push_back(std::move(cand));
      return;
    }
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
    if (all_varying != ve.iv_deps && try_build(all_varying, &cand)) {
      reserved_table_bytes_ +=
          (int64_t)cand.table.size() * (int64_t)sizeof(double);
      table_cands_.push_back(std::move(cand));
    }
  }

  void walk(RegionId r, Scope& sc) {
    if (sc.T <= 0 || *eval_count_ >= budget_->max_eval_ops) return;
    bool can_drop_top_check = (r == m_.functions[fn_].body && sc.loops.empty());
    for (OpId oi : m_.region(r).ops) {
      if (*eval_count_ >= budget_->max_eval_ops) return;
      const Op op = m_.op(oi);
      if (op.kind == OpKind::Yield || op.kind == OpKind::Const ||
          op.kind == OpKind::Arg)
        continue;
      if (can_drop_top_check && op.kind == OpKind::If && op.n_out == 0 &&
          !(op.law & kIfPushBit) && !(op.flags & kKeepUnread) &&
          data_check_only_subtree(m_, op)) {
        const vector<ValueId> reads = all_reads(m_, op);
        bool all_known_uniform = true;
        vector<const ValEntry*> rvals;
        rvals.reserve(reads.size());
        for (ValueId rv : reads) {
          const ValEntry* ve = lookup(rv, sc);
          if (!ve || !ve->uniform || stage_.of(rv).kind == Stage::Gradient) {
            all_known_uniform = false;
            break;
          }
          rvals.push_back(ve);
        }
        if (all_known_uniform) {
          for (size_t k = 0; k < reads.size(); ++k)
            ev_->set(reads[k], rvals[k]->data.data());
          int64_t budget = std::min<int64_t>(
              std::max<int64_t>(0, budget_->max_eval_ops - *eval_count_),
              65536);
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

  void walk_op(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if (op.kind == OpKind::CheckIndex) {
      const ValueId in_v = m_.in(op, 0);
      const ValEntry* idx_v = lookup(in_v, sc);
      const double bound = (double)(int64_t)op.aux;
      if (idx_v) {
        bool all_ok = true;
        if (idx_v->uniform) {
          const double raw = idx_v->data[0];
          all_ok = (raw >= 1.0 && raw <= bound);
        } else {
          for (int64_t t = 0; t < sc.T; ++t) {
            const double raw = idx_v->data[(size_t)t];
            if (!(raw >= 1.0 && raw <= bound)) {
              all_ok = false;
              break;
            }
          }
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
          if (same_shape(m_.type(out_v), m_.type(in_v)) &&
              (m_.type(out_v).flags & kStaticVar) ==
                  (m_.type(in_v).flags & kStaticVar)) {
            check_remaps_.set(out_v, in_v);
            dead_checks_.push_back(oi);
            return;
          }
        }
      }
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }

    if (op.kind == OpKind::If) {
      walk_if(oi, op, sc);
      return;
    }

    if (op.kind == OpKind::For) {
      walk_for(oi, op, r, sc);
      return;
    }

    if (op.kind == OpKind::While) {
      walk_while(oi, op, sc);
      return;
    }

    // Non-control leaf op.
    if (!pure_kind(m_, op) || op.n_out == 0) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    bool all_known = true;
    bool all_uniform = true;
    int heavy = is_heavy_data_op(op) ? 1 : 0;
    uint64_t deps = 0;
    int max_in_cone = 0;
    int sum_in_cone = 0;
    vector<const ValEntry*> ins((size_t)op.n_in, nullptr);
    for (int k = 0; k < op.n_in; ++k) {
      const ValueId iv = m_.in(op, k);
      const ValEntry* ve = lookup(iv, sc);
      if (!ve) {
        all_known = false;
        break;
      }
      ins[(size_t)k] = ve;
      if (!ve->uniform) {
        all_uniform = false;
        heavy = std::min(100, heavy + ve->heavy_count);
        deps |= ve->iv_deps;
        sum_in_cone += ve->cone_cost;
        max_in_cone = std::max(max_in_cone, ve->cone_cost);
      }
    }
    if (!all_known) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    // Check stage and size bounds.
    int64_t total_out_len = 0;
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      if (stage_.of(y).kind == Stage::Gradient) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      const int64_t L = len(m_, y);
      if (L <= 0 || (!all_uniform && L > budget_->max_value_elems)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      total_out_len += L;
    }

    if (all_uniform) {
      for (int k = 0; k < op.n_in; ++k)
        ev_->set(m_.in(op, k), ins[(size_t)k]->data.data());
      if (!ev_->run_one(oi)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      vector<vector<double>> out_vals;
      bool valid_const = true;
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        vector<double> v = ev_->copy(y);
        if (!valid_const_elements(m_.type(y).elem, v.data(), (int64_t)v.size()))
          valid_const = false;
        ValEntry ve;
        ve.uniform = true;
        ve.elem_len = (int64_t)v.size();
        ve.iv_deps = 0;
        ve.cone_cost = 0;
        ve.data = v;
        sc.local_vals[y.v] = std::move(ve);
        out_vals.push_back(std::move(v));
      }
      if (valid_const) {
        add_uniform_fold(oi.v, std::move(out_vals));
      }
      return;
    }

    // Non-uniform inputs across sc.T active tuples.
    if (sc.T * total_out_len > 65536 ||
        *eval_count_ + sc.T > budget_->max_eval_ops) {
      maybe_replace_uniform_operands(oi, op, sc);
      return;
    }
    vector<vector<double>> out_bufs((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j)
      out_bufs[(size_t)j].resize((size_t)(sc.T * len(m_, m_.out(op, j))));
    // Set uniform inputs once.
    for (int k = 0; k < op.n_in; ++k)
      if (ins[(size_t)k]->uniform)
        ev_->set(m_.in(op, k), ins[(size_t)k]->data.data());
    for (int64_t t = 0; t < sc.T; ++t) {
      for (int k = 0; k < op.n_in; ++k)
        if (!ins[(size_t)k]->uniform)
          set_ev_for_tuple(m_.in(op, k), *ins[(size_t)k], t);
      if (!ev_->run_one(oi)) {
        maybe_replace_uniform_operands(oi, op, sc);
        return;
      }
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        const int64_t L = len(m_, y);
        std::copy_n(ev_->value(y), L, out_bufs[(size_t)j].data() + t * L);
      }
    }

    bool all_outs_uniform = true;
    bool all_outs_valid_const = true;
    vector<vector<double>> uniform_vals((size_t)op.n_out);
    const int cone = std::min(100, std::max(max_in_cone, sum_in_cone) + 1);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId y = m_.out(op, j);
      const int64_t L = len(m_, y);
      ValEntry ve;
      ve.elem_len = L;
      if (all_slices_identical(out_bufs[(size_t)j], sc.T, L)) {
        ve.uniform = true;
        ve.iv_deps = 0;
        ve.cone_cost = 0;
        ve.data.assign(out_bufs[(size_t)j].begin(),
                       out_bufs[(size_t)j].begin() + L);
        if (!valid_const_elements(m_.type(y).elem, ve.data.data(), L))
          all_outs_valid_const = false;
        uniform_vals[(size_t)j] = ve.data;
      } else {
        all_outs_uniform = false;
        ve.uniform = false;
        ve.heavy_count = heavy;
        ve.iv_deps = deps;
        ve.cone_cost = cone;
        ve.data = std::move(out_bufs[(size_t)j]);
      }
      auto [it, _] = sc.local_vals.emplace(y.v, std::move(ve));
      if (!it->second.uniform && op.n_out == 1)
        try_record_table_cand(oi, op, r, it->second, sc);
    }
    if (all_outs_uniform && all_outs_valid_const) {
      add_uniform_fold(oi.v, std::move(uniform_vals));
    } else if (!all_outs_uniform) {
      maybe_replace_uniform_operands(oi, op, sc);
    }
  }

  void walk_if(OpId oi, const Op& op, Scope& sc) {
    const ValueId cond = m_.in(op, 0);
    const ValEntry* cv = lookup(cond, sc);
    if (!cv) {
      // Stage::Gradient condition: walk both arms conservatively with same
      // active tuples, leaving outputs unknown.
      for (int arm = 0; arm < 2; ++arm) {
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = true;
        child.T = sc.T;
        child.parent_map.resize((size_t)sc.T);
        for (int64_t t = 0; t < sc.T; ++t)
          child.parent_map[(size_t)t] = (int32_t)t;
        child.loops = sc.loops;
        child.tuples = sc.tuples;
        walk(op.region_id(arm), child);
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
      if (cond.v >= is_const_val_.size() || !is_const_val_[cond.v]) {
        use_const_repls_.push_back({oi, 0, m_.type(cond), {cval}});
      }
      const RegionId live_r = op.region_id(take_then ? 0 : 1);
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = true;
      child.T = sc.T;
      child.parent_map.resize((size_t)sc.T);
      for (int64_t t = 0; t < sc.T; ++t)
        child.parent_map[(size_t)t] = (int32_t)t;
      child.loops = sc.loops;
      child.tuples = sc.tuples;
      walk(live_r, child);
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
    auto make_sub = [&](const vector<int32_t>& idx) {
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = true;
      child.T = (int64_t)idx.size();
      child.parent_map = idx;
      child.loops = sc.loops;
      child.tuples.reserve(idx.size());
      for (int32_t pt : idx) child.tuples.push_back(sc.tuples[(size_t)pt]);
      return child;
    };
    Scope s_then = make_sub(then_idx);
    Scope s_else = make_sub(else_idx);
    walk(op.region_id(0), s_then);
    walk(op.region_id(1), s_else);

    const std::optional<Op> yt = yield_of(m_, m_.region(op.region_id(0)));
    const std::optional<Op> ye = yield_of(m_, m_.region(op.region_id(1)));
    if (!yt || !ye) return;
    bool all_outs_uniform = op.n_out > 0 && data_pure_subtree(m_, op);
    bool all_outs_valid = true;
    vector<vector<double>> uvals((size_t)op.n_out);
    for (int j = 0; j < op.n_out; ++j) {
      const ValueId out_v = m_.out(op, j);
      const ValEntry* vt = lookup(m_.in(*yt, j), s_then);
      const ValEntry* ve = lookup(m_.in(*ye, j), s_else);
      const int64_t L = len(m_, out_v);
      if (!vt || !ve || L <= 0 || L > budget_->max_value_elems ||
          sc.T * L > 65536) {
        all_outs_uniform = false;
        continue;
      }
      ValEntry merged;
      merged.elem_len = L;
      merged.iv_deps = cv->iv_deps | vt->iv_deps | ve->iv_deps;
      merged.cone_cost =
          std::min(100, std::max(vt->cone_cost, ve->cone_cost) + 1);
      merged.data.resize((size_t)(sc.T * L));
      for (size_t i = 0; i < then_idx.size(); ++i) {
        const double* src =
            vt->uniform ? vt->data.data() : vt->data.data() + (int64_t)i * L;
        std::copy_n(src, L, merged.data.data() + (int64_t)then_idx[i] * L);
      }
      for (size_t i = 0; i < else_idx.size(); ++i) {
        const double* src =
            ve->uniform ? ve->data.data() : ve->data.data() + (int64_t)i * L;
        std::copy_n(src, L, merged.data.data() + (int64_t)else_idx[i] * L);
      }
      if (all_slices_identical(merged.data, sc.T, L)) {
        merged.uniform = true;
        merged.iv_deps = 0;
        merged.cone_cost = 0;
        merged.data.resize((size_t)L);
        if (!valid_const_elements(m_.type(out_v).elem, merged.data.data(), L))
          all_outs_valid = false;
        uvals[(size_t)j] = merged.data;
      } else {
        all_outs_uniform = false;
      }
      sc.local_vals[out_v.v] = std::move(merged);
    }
    if (all_outs_uniform && all_outs_valid) {
      add_uniform_fold(oi.v, std::move(uvals));
    }
  }

  void walk_for(OpId oi, const Op& op, RegionId r, Scope& sc) {
    if ((op.law & kForReverse) || op.n_regions != 1) return;

    // Subcase 1: Entire For loop is a pure Stage::Data (or data-only check)
    // subtree!
    if (data_check_only_subtree(m_, op)) {
      const vector<ValueId> reads = all_reads(m_, op);
      bool all_known = true;
      bool all_uniform = true;
      uint64_t deps = 0;
      vector<const ValEntry*> rvals;
      rvals.reserve(reads.size());
      for (ValueId rv : reads) {
        const ValEntry* ve = lookup(rv, sc);
        if (!ve) {
          all_known = false;
          break;
        }
        rvals.push_back(ve);
        if (!ve->uniform) {
          all_uniform = false;
          deps |= ve->iv_deps;
        }
      }
      int64_t sum_out = 0;
      bool all_scalar_outs = (op.n_out > 0);
      for (int j = 0; j < op.n_out; ++j) {
        const ValueId y = m_.out(op, j);
        if (stage_.of(y).kind == Stage::Gradient) all_known = false;
        const int64_t L = len(m_, y);
        if (L != 1) all_scalar_outs = false;
        sum_out += L;
      }
      // Zero-table check loops (n_out == 0) and O(1)-space scalar reductions
      // (uniform inputs, all carried outputs scalar) produce 0 bytes or 8 bytes
      // per output rather than an N-element table, so lift the 4096 trip cap.
      const bool o1_space = all_uniform && (op.n_out == 0 || all_scalar_outs);
      int64_t known_trip = -1;
      const ValEntry* lo_chk = lookup(m_.in(op, 0), sc);
      const ValEntry* hi_chk = lookup(m_.in(op, 1), sc);
      if (lo_chk && hi_chk && lo_chk->uniform && hi_chk->uniform &&
          std::isfinite(lo_chk->data[0]) && std::isfinite(hi_chk->data[0]) &&
          std::trunc(lo_chk->data[0]) == lo_chk->data[0] &&
          std::trunc(hi_chk->data[0]) == hi_chk->data[0]) {
        known_trip = std::max<int64_t>(
            0, (int64_t)hi_chk->data[0] - (int64_t)lo_chk->data[0] + 1);
      }
      const bool trip_within_cap =
          known_trip < 0 ||
          known_trip <= (o1_space ? budget_->max_zero_table_trips
                                  : budget_->max_1d_tuples);
      if (all_known && trip_within_cap &&
          (all_uniform || sc.T * sum_out <= 65536)) {
        const int64_t n_eval = all_uniform ? 1 : sc.T;
        vector<vector<double>> out_bufs((size_t)op.n_out);
        for (int j = 0; j < op.n_out; ++j)
          out_bufs[(size_t)j].resize((size_t)(n_eval * len(m_, m_.out(op, j))));
        bool ok = true;
        int64_t budget =
            o1_space
                ? std::max<int64_t>(0, budget_->max_eval_ops - *eval_count_)
                : std::min<int64_t>(std::max<int64_t>(0, budget_->max_eval_ops -
                                                             *eval_count_),
                                    65536);
        for (int64_t t = 0; t < n_eval && ok; ++t) {
          for (size_t k = 0; k < reads.size(); ++k)
            set_ev_for_tuple(reads[k], *rvals[k], t);
          if (!ev_->run_counted(oi, &budget)) {
            ok = false;
            break;
          }
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            const int64_t L = len(m_, y);
            std::copy_n(ev_->value(y), L, out_bufs[(size_t)j].data() + t * L);
          }
        }
        if (ok) {
          if (op.n_out == 0) {
            // Every trip of this pure data check loop passed without throwing:
            // delete the entire loop (0 bytes of table memory).
            dead_checks_.push_back(oi);
            return;
          }
          bool all_u = true;
          bool all_valid = true;
          vector<vector<double>> uvals((size_t)op.n_out);
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            const int64_t L = len(m_, y);
            ValEntry ve;
            ve.elem_len = L;
            if (all_slices_identical(out_bufs[(size_t)j], n_eval, L)) {
              ve.uniform = true;
              ve.iv_deps = 0;
              ve.cone_cost = 0;
              ve.data.assign(out_bufs[(size_t)j].begin(),
                             out_bufs[(size_t)j].begin() + L);
              if (!valid_const_elements(m_.type(y).elem, ve.data.data(), L))
                all_valid = false;
              uvals[(size_t)j] = ve.data;
            } else {
              all_u = false;
              ve.uniform = false;
              ve.heavy_count = 2;
              ve.iv_deps = deps;
              ve.cone_cost = 10;
              ve.data = std::move(out_bufs[(size_t)j]);
            }
            auto [it, _] = sc.local_vals.emplace(y.v, std::move(ve));
            if (!it->second.uniform && op.n_out == 1)
              try_record_table_cand(oi, op, r, it->second, sc);
          }
          if (all_u && all_valid) {
            add_uniform_fold(oi.v, std::move(uvals));
            return;
          }
          // Non-uniform pure Data loop: outputs are now known in `sc`;
          // still fall through to optimize inside if it stays.
        }
      }
    }

    // Subcase 2: Check whether loop bounds are uniform constants.
    const ValueId lo_v = m_.in(op, 0), hi_v = m_.in(op, 1);
    const ValEntry* lo_e = lookup(lo_v, sc);
    const ValEntry* hi_e = lookup(hi_v, sc);
    maybe_replace_uniform_operands(oi, op, sc);

    const RegionId body_r = op.region_id(0);
    const Region& body = m_.region(body_r);
    const std::optional<Op> yop = yield_of(m_, body);

    if (lo_e && hi_e && lo_e->uniform && hi_e->uniform &&
        std::isfinite(lo_e->data[0]) && std::isfinite(hi_e->data[0]) &&
        std::trunc(lo_e->data[0]) == lo_e->data[0] &&
        std::trunc(hi_e->data[0]) == hi_e->data[0]) {
      const int64_t lo = (int64_t)lo_e->data[0];
      const int64_t hi = (int64_t)hi_e->data[0];
      const int64_t trip = std::max<int64_t>(0, hi - lo + 1);
      if (trip == 0) {
        for (int j = 0; j < op.n_out; ++j) {
          const ValEntry* iv = lookup(m_.in(op, 2 + j), sc);
          if (iv) sc.local_vals[m_.out(op, j).v] = *iv;
        }
        return;
      }
      const int64_t max_t = sc.loops.empty() ? budget_->max_1d_tuples
                                             : budget_->max_nested_tuples;
      if (sc.loops.size() < PrepEvalBudget::kMaxLoopDepth &&
          trip <= max_t / sc.T) {
        const size_t d = sc.loops.size();
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = true;
        child.T = sc.T * trip;
        child.loops = sc.loops;
        child.loops.push_back({oi, body.args[0], lo, hi, trip});
        child.parent_map.resize((size_t)child.T);
        child.tuples.resize((size_t)child.T);
        for (int64_t t = 0; t < sc.T; ++t) {
          for (int64_t k = 0; k < trip; ++k) {
            const int64_t idx = t * trip + k;
            child.parent_map[(size_t)idx] = (int32_t)t;
            child.tuples[(size_t)idx] = sc.tuples[(size_t)t];
            child.tuples[(size_t)idx][d] = lo + k;
          }
        }
        // Populate IV value.
        ValEntry iv_ve;
        iv_ve.elem_len = 1;
        if (trip == 1) {
          iv_ve.uniform = true;
          iv_ve.iv_deps = 0;
          iv_ve.data = {(double)lo};
        } else {
          iv_ve.uniform = false;
          iv_ve.iv_deps = 1ULL << d;
          iv_ve.cone_cost = 0;
          iv_ve.data.resize((size_t)child.T);
          for (int64_t idx = 0; idx < child.T; ++idx)
            iv_ve.data[(size_t)idx] = (double)child.tuples[(size_t)idx][d];
        }
        child.local_vals[body.args[0].v] = std::move(iv_ve);
        // Unchanged carried values keep their initial value inside the body.
        if (yop) {
          for (size_t k = 1; k < body.args.size(); ++k) {
            if (m_.in(*yop, (int)(k - 1)) == body.args[k]) {
              const ValEntry* init_e = lookup(m_.in(op, (int)(1 + k)), sc);
              if (init_e) {
                if (init_e->uniform) {
                  child.local_vals[body.args[k].v] = *init_e;
                } else {
                  const ValEntry* proj = lookup(m_.in(op, (int)(1 + k)), child);
                  if (proj) child.local_vals[body.args[k].v] = *proj;
                }
              }
            }
          }
        }
        walk(body_r, child);
        return;
      }
      // Too many trips of the enclosing loops to expand together: expand
      // this loop alone. Its values that depend only on its own index and
      // on uniform outer values are the same on every outer trip, so they
      // can still become a table of `trip` entries indexed by this loop.
      if (sc.T > 1 && trip >= 2 && trip <= budget_->max_1d_tuples) {
        Scope child;
        child.parent = &sc;
        child.inherit_nonuniform = false;
        child.T = trip;
        child.loops.push_back({oi, body.args[0], lo, hi, trip});
        child.tuples.resize((size_t)trip);
        ValEntry iv_ve;
        iv_ve.elem_len = 1;
        iv_ve.uniform = false;
        iv_ve.iv_deps = 1;
        iv_ve.cone_cost = 0;
        iv_ve.data.resize((size_t)trip);
        for (int64_t k = 0; k < trip; ++k) {
          child.tuples[(size_t)k] = {};
          child.tuples[(size_t)k][0] = lo + k;
          iv_ve.data[(size_t)k] = (double)(lo + k);
        }
        child.local_vals[body.args[0].v] = std::move(iv_ve);
        walk(body_r, child);
        return;
      }
    }

    // Unexpanded loop: only uniform outer values remain valid inside.
    Scope child;
    child.parent = &sc;
    child.inherit_nonuniform = false;
    child.T = 1;
    child.tuples.push_back({});
    walk(body_r, child);
  }

  void walk_while(OpId oi, const Op& op, Scope& sc) {
    if (data_pure_subtree(m_, op)) {
      const vector<ValueId> reads = all_reads(m_, op);
      bool all_known = true;
      bool all_uniform = true;
      vector<const ValEntry*> rvals;
      for (ValueId rv : reads) {
        const ValEntry* ve = lookup(rv, sc);
        if (!ve) {
          all_known = false;
          break;
        }
        rvals.push_back(ve);
        if (!ve->uniform) all_uniform = false;
      }
      for (int j = 0; j < op.n_out; ++j)
        if (stage_.of(m_.out(op, j)).kind == Stage::Gradient) all_known = false;
      if (all_known && all_uniform) {
        for (size_t k = 0; k < reads.size(); ++k)
          ev_->set(reads[k], rvals[k]->data.data());
        int64_t budget = std::min<int64_t>(
            std::max<int64_t>(0, budget_->max_eval_ops - *eval_count_), 65536);
        if (ev_->run_counted(oi, &budget)) {
          vector<vector<double>> uvals;
          bool valid = true;
          for (int j = 0; j < op.n_out; ++j) {
            const ValueId y = m_.out(op, j);
            vector<double> v = ev_->copy(y);
            if (!valid_const_elements(m_.type(y).elem, v.data(),
                                      (int64_t)v.size()))
              valid = false;
            ValEntry ve;
            ve.uniform = true;
            ve.elem_len = (int64_t)v.size();
            ve.data = v;
            sc.local_vals[y.v] = std::move(ve);
            uvals.push_back(std::move(v));
          }
          if (valid) {
            add_uniform_fold(oi.v, std::move(uvals));
            return;
          }
        }
      }
    }
    maybe_replace_uniform_operands(oi, op, sc);
    for (int k = 0; k < op.n_regions; ++k) {
      Scope child;
      child.parent = &sc;
      child.inherit_nonuniform = false;
      child.T = 1;
      child.tuples.push_back({});
      walk(op.region_id(k), child);
    }
  }

  int apply_rewrites() {
    const RegionId fn_body = m_.functions[fn_].body;
    vector<uint8_t> dropped(m_.num_ops(), 0);
    auto mark_dropped = [&](OpId root) {
      dropped[root.v] = 1;
      const Op rop = m_.op(root);
      for (int k = 0; k < rop.n_regions; ++k)
        walk_region(m_, rop.region_id(k),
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
        if (*total_table_bytes_ + bytes <= budget_->max_table_bytes) {
          emit_table[cidx] = 1;
          *total_table_bytes_ += bytes;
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
      Type tbl_t = Type::vec((int32_t)(c.entries * c.elem_len), yt.elem);
      tbl_t.flags = kData;
      const ValueId tbl_v = make_entry_const(tbl_t, c.table);

      vector<OpId> seq;
      ValueId flat_idx;
      for (size_t d = 0; d < c.deps.size(); ++d) {
        const LoopFrame& lf = c.deps[d];
        ValueId term = lf.iv;
        if (lf.lo != 0) {
          const ValueId lo_c = make_entry_const(ti, {(double)lf.lo});
          term = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::ISub,
                               {lf.iv, lo_c}, {term}));
        }
        if (d == 0) {
          flat_idx = term;
        } else {
          const ValueId trip_c = make_entry_const(ti, {(double)lf.trip});
          const ValueId prod = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                               {flat_idx, trip_c}, {prod}));
          const ValueId sum = add_value(m_, ti);
          seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IAdd,
                               {prod, term}, {sum}));
          flat_idx = sum;
        }
      }
      if (c.elem_len == 1) {
        if (yt.rank == 0) {
          seq.push_back(
              add_op(m_, OpKind::Extract, 0, {tbl_v, flat_idx}, {c.y}));
        } else {
          Type st = Type::scalar(yt.elem);
          st.flags = (uint8_t)(yt.flags & kStaticVar);
          const ValueId sv = add_value(m_, st);
          seq.push_back(
              add_op(m_, OpKind::Extract, 0, {tbl_v, flat_idx}, {sv}));
          seq.push_back(add_op(m_, OpKind::Reshape, 0, {sv}, {c.y}));
        }
      } else {
        const ValueId w_c = make_entry_const(ti, {(double)c.elem_len});
        const ValueId start = add_value(m_, ti);
        seq.push_back(add_op(m_, OpKind::Binary, (uint16_t)BinaryOp::IMul,
                             {flat_idx, w_c}, {start}));
        if (yt.rank == 1) {
          seq.push_back(add_op(m_, OpKind::Gather, 0, {tbl_v, start}, {c.y}, 0,
                               kGatherRun));
        } else {
          Type gt = Type::vec((int32_t)c.elem_len, yt.elem);
          gt.flags = (uint8_t)(yt.flags & kStaticVar);
          const ValueId gv = add_value(m_, gt);
          seq.push_back(add_op(m_, OpKind::Gather, 0, {tbl_v, start}, {gv}, 0,
                               kGatherRun));
          seq.push_back(add_op(m_, OpKind::Reshape, 0, {gv}, {c.y}));
        }
      }
      replace_with[c.oi.v] = std::move(seq);
      ++rewrites;
    }

    if (rewrites == 0) return 0;

    // 5. Rewrite regions: drop folded/dead ops and splice table lookups.
    vector<RegionId> regions;
    walk_regions(m_, fn_body, [&](RegionId r) { regions.push_back(r); });
    for (RegionId r : regions) {
      vector<OpId> ops;
      ops.reserve(m_.region(r).ops.size());
      for (OpId oi : m_.region(r).ops) {
        if (dropped[oi.v]) continue;
        if (oi.v < replace_with.size() && !replace_with[oi.v].empty()) {
          ops.insert(ops.end(), replace_with[oi.v].begin(),
                     replace_with[oi.v].end());
        } else {
          ops.push_back(oi);
        }
      }
      m_.region(r).ops = std::move(ops);
    }

    // 6. Prepend new Const ops to fn_body and apply CheckIndex pass-through
    // remaps.
    if (!entry_ops.empty()) {
      vector<OpId>& eops = m_.region(fn_body).ops;
      eops.insert(eops.begin(), entry_ops.begin(), entry_ops.end());
    }
    if (!check_remaps_.empty()) {
      apply_remap(m_, fn_, check_remaps_);
    }
    return rewrites;
  }

  Module& m_;
  uint32_t fn_;
  PassStats* stats_;
  const StageMap& stage_;
  const double* data_ = nullptr;
  int64_t data_size_ = 0;
  PrepEvalBudget* budget_ = nullptr;
  int64_t* total_table_bytes_ = nullptr;
  int64_t reserved_table_bytes_ = 0;
  int64_t* eval_count_ = nullptr;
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
      } else if (op.kind == OpKind::If) {
        if (force_val >= 0 && op.n_in == 1 && m.in(op, 0) == cond &&
            op.n_regions == 2) {
          self(self, op.region_id(force_val ? 0 : 1));
        } else {
          mark_val(m.in(op, 0));
          for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
        }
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
    if (op.kind == OpKind::Select && op.n_in == 3 && force_val >= 0 &&
        m.in(op, 0) == cond) {
      mark_val(m.in(op, force_val ? 1 : 2));
      continue;
    }
    if (op.kind == OpKind::If && op.n_in == 1 && op.n_regions == 2 &&
        force_val >= 0 && m.in(op, 0) == cond) {
      const RegionId arm = op.region_id(force_val ? 0 : 1);
      for (OpId aoi : m.region(arm).ops) {
        const Op aop = m.op(aoi);
        if (aop.kind == OpKind::Yield) {
          for (int k = 0; k < aop.n_in; ++k) mark_val(m.in(aop, k));
        }
      }
      continue;
    }
    for (int k = 0; k < op.n_in; ++k) mark_val(m.in(op, k));
    for (int r = 0; r < op.n_regions; ++r) {
      const RegionId arm = op.region_id(r);
      for (OpId aoi : m.region(arm).ops) {
        const Op aop = m.op(aoi);
        if (aop.kind == OpKind::Yield) {
          for (int k = 0; k < aop.n_in; ++k) mark_val(m.in(aop, k));
        }
      }
    }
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
  if (op.kind == OpKind::Select && op.n_in == 3 && m.in(op, 0) == cond) {
    return const_under_forced_cond(m, I, m.in(op, force_val ? 1 : 2), cond,
                                   force_val, out, depth + 1);
  }
  return false;
}

// Counts kMayThrow ops that actually execute in `body_r` when `cond` is forced
// to `force_val` (0 or 1). Walks all ops in `body_r` (skipping only untaken
// `If(cond)` arms) because eager `kMayThrow` ops feeding an unselected `Select`
// operand remain DCE roots and still execute unless their inputs fold to a
// provably non-throwing constant under `cond = force_val`.
int count_reachable_throwing_ops(const Module& m, const FnInfo& I,
                                 RegionId body_r, ValueId cond, int force_val) {
  int throwing = 0;
  auto walk = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::If && op.n_in == 1 && m.in(op, 0) == cond &&
          op.n_regions == 2) {
        self(self, op.region_id(force_val ? 0 : 1));
        continue;
      }
      if (op_may_throw_at(m, I, op, oi)) {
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

// Returns true if `body_r` has an eager op (outside an `If(cond)` arm) that
// lacks `kMayThrow` yet still checks its domain (`op_may_throw_at`) and does
// not fold safe under `cond == force_val`. Specializing an eager `Select` on
// a uniform `cond` would let DCE delete such an op and suppress its exception.
bool has_unflagged_eager_throwing_op(const Module& m, const FnInfo& I,
                                     RegionId body_r, ValueId cond,
                                     int force_val) {
  bool found = false;
  auto walk = [&](auto&& self, RegionId r) -> void {
    for (OpId oi : m.region(r).ops) {
      if (found) return;
      const Op op = m.op(oi);
      if (op.kind == OpKind::If && op.n_in == 1 && m.in(op, 0) == cond &&
          op.n_regions == 2) {
        self(self, op.region_id(force_val ? 0 : 1));
        continue;
      }
      if ((op.flags & kMayThrow) == 0 && op_may_throw_at(m, I, op, oi)) {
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
        if (!folds_safe) {
          found = true;
          return;
        }
      }
      for (int k = 0; k < op.n_regions; ++k) self(self, op.region_id(k));
    }
  };
  walk(walk, body_r);
  return found;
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
      bool is_carried_add = false;
      bool is_twosum_carried = false;
      ValueId acc{};
      ValueId comp_acc{};
      ValueId yield_val{};
      ValueId yield_comp{};
      ValueId orig_init{};
      ValueId orig_init_comp{};
      ValueId orig_out{};
      ValueId orig_out_comp{};
      std::vector<int32_t> idx_true;
      std::vector<int32_t> idx_false;
    };
    vector<PartitionPlan> plans;

    for (OpId li : I.ops) {
      if (budget.eval_exhausted()) break;
      const Op loop = m.op(li);
      int64_t lo = 0, hi = -1;
      if (loop.kind != OpKind::For ||
          (loop.n_out != 0 && loop.n_out != 1 && loop.n_out != 2) ||
          (loop.law & (kForReverse | kLoopPushTrip)) != 0 ||
          loop.n_regions != 1 || !for_bounds(m, I, loop, &lo, &hi) || hi < lo ||
          !fits_i32(lo) || !fits_i32(hi))
        continue;
      const int64_t N = hi - lo + 1;
      if (N < 1 || N > kMaxTrips) continue;

      const RegionId body_r = loop.region_id(0);
      const Region& body = m.region(body_r);
      if (body.ops.empty()) continue;
      const Op y_op = m.op(body.ops.back());
      if (y_op.kind != OpKind::Yield) continue;

      const bool is_carried_add = (loop.n_out == 1 || loop.n_out == 2);
      const bool is_twosum_carried = (loop.n_out == 2);
      ValueId acc_v{};
      ValueId comp_acc_v{};
      ValueId term_root{};
      ValueId yield_val{};
      ValueId yield_comp{};
      if (loop.n_out == 0) {
        if (body.args.size() != 1 || y_op.n_in != 0) continue;
        if (!loop_safe_for_data_partition(m, body_r, true, true)) continue;
      } else if (loop.n_out == 1) {
        if (body.args.size() != 2 || y_op.n_in != 1) continue;
        acc_v = body.args[1];
        if (len(m, acc_v) != 1 || !f64(m, acc_v) || I.n_uses(acc_v) != 1)
          continue;
        yield_val = m.in(y_op, 0);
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
        if (!loop_safe_for_data_partition(m, body_r, true, false)) continue;
      } else {
        if (!match_twosum_carried_loop(m, I, loop, body_r, &acc_v, &comp_acc_v,
                                       &term_root, &yield_val, &yield_comp))
          continue;
        if (!loop_safe_for_data_partition(m, body_r, true, false)) continue;
      }

      const ValueId iv = body.args[0];

      // Collect candidate Stage::Data boolean predicates defined inside body_r
      // that gate a Select or pure If.
      vector<ValueId> candidates;
      vector<uint8_t> seen_cands(m.types.size(), 0);
      for (OpId boi : body.ops) {
        const Op bop = m.op(boi);
        ValueId c{};
        if (bop.kind == OpKind::Select && bop.n_in == 3) {
          c = m.in(bop, 0);
        } else if (bop.kind == OpKind::If && bop.n_in == 1 &&
                   bop.n_regions == 2) {
          c = m.in(bop, 0);
        } else {
          continue;
        }
        if (!c.valid() || seen_cands[c.v]) continue;
        seen_cands[c.v] = 1;
        if (m.type(c).elem != Elem::I1 || len(m, c) != 1) continue;
        if (stage.of(c).kind == Stage::Gradient) continue;
        if (!I.within(I.region_of(c), body_r)) continue;
        candidates.push_back(c);
      }
      if (candidates.empty()) continue;

      // Find parent region of `li`.
      const RegionId parent_r =
          li.v < I.op_region.size() ? I.op_region[li.v] : RegionId{};
      if (!parent_r.valid()) continue;

      // Check whether the loop indexes any Stage::Gradient vector. When it
      // does not (e.g., scalar parameter like `bernoulli(theta)`), splitting
      // lets `pass_fold_target_terms` collapse each partition to O(1), so we
      // split down to N >= 4. When it does index a gradient vector, splitting
      // converts contiguous affine SIMD into indirect gather + scatter-add, so
      // we only split non-empty partitions when heavy transcendental work
      // drops by at least 25%.
      bool has_grad_extract = false;
      for (OpId boi : body.ops) {
        const Op bop = m.op(boi);
        if (bop.kind == OpKind::Extract && bop.n_in >= 2 &&
            stage.of(m.in(bop, 0)).kind == Stage::Gradient) {
          has_grad_extract = true;
          break;
        }
      }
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
        std::vector<ValueId> red_terms;
        if (is_carried_add) {
          red_terms.push_back(term_root);
        } else {
          for (OpId boi : body.ops) {
            const Op bop = m.op(boi);
            if (bop.kind == OpKind::TargetAdd && bop.n_in == 1)
              red_terms.push_back(m.in(bop, 0));
          }
        }
        const bool reorder_safe =
            reduction_terms_reorder_safe(m, I, red_terms, N);
        const bool can_split = (N >= min_split_trips) &&
                               !(t_true > 0 && t_false > 0) && reorder_safe;

        std::vector<int32_t> idx_true, idx_false;
        if (!slice_ev.eval_partition(chosen_cond, body_r, iv, lo, N, &idx_true,
                                     &idx_false))
          continue;

        int64_t split_table_bytes = 0;
        if (idx_true.empty() || idx_false.empty()) {
          const int force_val = idx_false.empty() ? 1 : 0;
          if (has_unflagged_eager_throwing_op(m, I, body_r, chosen_cond,
                                              force_val))
            continue;
        } else {
          if (!can_split) continue;
          if (has_unflagged_eager_throwing_op(m, I, body_r, chosen_cond, 1) ||
              has_unflagged_eager_throwing_op(m, I, body_r, chosen_cond, 0))
            continue;
          if (is_carried_add) {
            if (idx_true.size() > 1)
              split_table_bytes +=
                  (int64_t)idx_true.size() * (int64_t)sizeof(double);
            if (idx_false.size() > 1)
              split_table_bytes +=
                  (int64_t)idx_false.size() * (int64_t)sizeof(double);
          } else {
            split_table_bytes = (int64_t)(idx_true.size() + idx_false.size()) *
                                (int64_t)sizeof(double);
          }
          if (!budget.can_table(reserved_table_bytes + split_table_bytes))
            continue;
          if (has_grad_extract && !is_carried_add) {
            const int64_t unsplit_heavy = N * (int64_t)h_total;
            const int64_t split_heavy =
                (int64_t)idx_true.size() * (int64_t)h_true +
                (int64_t)idx_false.size() * (int64_t)h_false;
            const int64_t saved_heavy = unsplit_heavy - split_heavy;
            // Splitting a gradient-vector loop turns contiguous affine SIMD
            // into indirect gather + scatter-add; require >= 25% reduction in
            // heavy transcendental ops.
            if (saved_heavy * 4 < unsplit_heavy) continue;
          }
        }

        PartitionPlan plan;
        plan.loop_oi = li;
        plan.parent_r = parent_r;
        plan.body_r = body_r;
        plan.iv = iv;
        plan.cond = chosen_cond;
        plan.loop_law = loop.law;
        plan.is_carried_add = is_carried_add;
        plan.is_twosum_carried = is_twosum_carried;
        if (is_carried_add) {
          plan.acc = acc_v;
          plan.yield_val = yield_val;
          plan.orig_init = m.in(loop, 2);
          plan.orig_out = m.out(loop, 0);
          if (is_twosum_carried) {
            plan.comp_acc = comp_acc_v;
            plan.yield_comp = yield_comp;
            plan.orig_init_comp = m.in(loop, 3);
            plan.orig_out_comp = m.out(loop, 1);
          }
        }
        plan.idx_true = std::move(idx_true);
        plan.idx_false = std::move(idx_false);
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
        const OpId c_op = m.region(p.body_r).ops.back();
        m.region(p.body_r).ops.pop_back();
        // Insert c_op at the start of body_r and remap cond -> c_val in body_r.
        m.region(p.body_r).ops.insert(m.region(p.body_r).ops.begin(), c_op);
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

        if (p.is_twosum_carried) {
          ValueId cur_sum = p.orig_init;
          ValueId cur_comp = p.orig_init_comp;
          auto emit_twosum_part = [&](const std::vector<int32_t>& idxs,
                                      bool cval) {
            if (idxs.size() == 1) {
              const ValueId mapped_iv = b.constant_i32(idxs[0]);
              const ValueId const_c = inline_const_i1(b, cval);
              DenseValueMap vmap;
              vmap[p.iv.v] = mapped_iv;
              vmap[p.cond.v] = const_c;
              vmap[p.acc.v] = cur_sum;
              vmap[p.comp_acc.v] = cur_comp;
              for (OpId boi : orig_body) {
                if (boi == cond_def) continue;
                if (m.op(boi).kind == OpKind::Yield) continue;
                const OpId cloned = clone_op(m, boi, vmap);
                m.region(pr).ops.push_back(cloned);
              }
              cur_sum = vmap.at(p.yield_val.v);
              cur_comp = vmap.at(p.yield_comp.v);
              return;
            }
            const ValueId idx_vec = b.constant_ivec(idxs);
            ValueId new_sum_c{};
            ValueId new_comp_c{};
            ValueId new_yield_s{};
            std::vector<ValueId> outs = b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {cur_sum, cur_comp},
                [&](ValueId k, const std::vector<ValueId>& carried)
                    -> std::vector<ValueId> {
                  new_sum_c = carried[0];
                  new_comp_c = carried[1];
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  DenseValueMap vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  vmap[p.acc.v] = carried[0];
                  vmap[p.comp_acc.v] = carried[1];
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  new_yield_s = vmap.at(p.yield_val.v);
                  return {new_yield_s, vmap.at(p.yield_comp.v)};
                });
            const uint8_t vf =
                (uint8_t)(m.type(new_yield_s).flags & kStaticVar);
            m.types[new_sum_c.v].flags = vf;
            m.types[new_comp_c.v].flags = vf;
            m.types[outs[0].v].flags = vf;
            m.types[outs[1].v].flags = vf;
            cur_sum = outs[0];
            cur_comp = outs[1];
          };
          emit_twosum_part(p.idx_true, true);
          emit_twosum_part(p.idx_false, false);
          b.emit(OpKind::Copy, 0, {cur_sum}, {p.orig_out});
          b.emit(OpKind::Copy, 0, {cur_comp}, {p.orig_out_comp});
        } else if (p.is_carried_add) {
          ValueId cur_acc = p.orig_init;
          auto emit_carried_part = [&](const std::vector<int32_t>& idxs,
                                       bool cval) {
            if (idxs.size() == 1) {
              const ValueId mapped_iv = b.constant_i32(idxs[0]);
              const ValueId const_c = inline_const_i1(b, cval);
              DenseValueMap vmap;
              vmap[p.iv.v] = mapped_iv;
              vmap[p.cond.v] = const_c;
              vmap[p.acc.v] = cur_acc;
              for (OpId boi : orig_body) {
                if (boi == cond_def) continue;
                if (m.op(boi).kind == OpKind::Yield) continue;
                const OpId cloned = clone_op(m, boi, vmap);
                m.region(pr).ops.push_back(cloned);
              }
              cur_acc = vmap.at(p.yield_val.v);
              return;
            }
            const ValueId idx_vec = b.constant_ivec(idxs);
            ValueId new_carried{};
            ValueId new_yield{};
            std::vector<ValueId> outs = b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {cur_acc},
                [&](ValueId k, const std::vector<ValueId>& carried)
                    -> std::vector<ValueId> {
                  new_carried = carried[0];
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  DenseValueMap vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  vmap[p.acc.v] = carried[0];
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  new_yield = vmap.at(p.yield_val.v);
                  return {new_yield};
                });
            const uint8_t vf = (uint8_t)(m.type(new_yield).flags & kStaticVar);
            m.types[new_carried.v].flags = vf;
            m.types[outs[0].v].flags = vf;
            cur_acc = outs[0];
          };
          emit_carried_part(p.idx_true, true);
          emit_carried_part(p.idx_false, false);
          b.emit(OpKind::Copy, 0, {cur_acc}, {p.orig_out});
        } else {
          auto emit_part = [&](const std::vector<int32_t>& idxs, bool cval) {
            const ValueId idx_vec = b.constant_ivec(idxs);
            b.for_loop(
                b.constant_i32(0), b.constant_i32((int32_t)(idxs.size() - 1)),
                {},
                [&](ValueId k,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  const ValueId mapped_iv =
                      b.emit1(OpKind::Extract, 0, {idx_vec, k},
                              Type::scalar(Elem::I32), 0, 0, 0u);
                  const ValueId const_c = inline_const_i1(b, cval);
                  DenseValueMap vmap;
                  vmap[p.iv.v] = mapped_iv;
                  vmap[p.cond.v] = const_c;
                  const RegionId cur_r = b.current_region();
                  for (OpId boi : orig_body) {
                    if (boi == cond_def) continue;
                    if (m.op(boi).kind == OpKind::Yield) continue;
                    const OpId cloned = clone_op(m, boi, vmap);
                    m.region(cur_r).ops.push_back(cloned);
                  }
                  return {};
                });
            const OpId new_loop = m.region(pr).ops.back();
            if (p.loop_law & kForBlock) m.or_op_law(new_loop, kForBlock);
          };

          emit_part(p.idx_true, true);
          emit_part(p.idx_false, false);
        }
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

    int round_rewrites = 0;

    if (sopt.slice_and_gather && !b->eval_exhausted()) {
      cached_ev.reset();
      const int n =
          run_trip_slice_and_gather_rewrites(m, fn_idx, opt, stats, b);
      if (n > 0) {
        res.slice_and_gather_rewrites += n;
        round_rewrites += n;
        invalidate();
      }
    }

    if (sopt.hoist_and_spec && !b->eval_exhausted()) {
      cached_ev.reset();
      const int n =
          LoopDataHoistAndSpec(m, fn_idx, opt, stats, ensure_stage(), b).run();
      if (n > 0) {
        res.hoist_and_spec_rewrites += n;
        round_rewrites += n;
        pass_dce_and_cleanup(m, fn_idx, stats);
        invalidate();
      }
    }

    if (sopt.partition_selects && !b->eval_exhausted()) {
      const int n = partition_data_select_loops_once(
          m, fn_idx, opt, stats, ensure_I(), ensure_stage(), ensure_ev());
      if (n > 0) {
        res.partition_rewrites += n;
        round_rewrites += n;
        invalidate();
      }
    }

    int round_fold_rewrites = 0;
    if (sopt.fold_target_terms && !b->eval_exhausted()) {
      const int n = fold_loop_target_terms_once(
          m, fn_idx, opt, stats, ensure_I(), ensure_stage(), ensure_ev());
      if (n > 0) {
        round_fold_rewrites += n;
        invalidate();
      }
    }

    if (sopt.fold_carried_add_inv) {
      const int n = fold_carried_add_invariant_loops(
          m, fn_idx, stats, ensure_I(), cached_ev.get());
      if (n > 0) {
        round_fold_rewrites += n;
        invalidate();
      }
    }

    if (sopt.fold_bool_or && !b->eval_exhausted()) {
      const int n = fold_bool_or_reduction_loops(m, opt, stats, ensure_I(),
                                                 ensure_stage(), ensure_ev());
      if (n > 0) {
        round_fold_rewrites += n;
        invalidate();
      }
    }

    if (round_fold_rewrites > 0) {
      res.target_fold_rewrites += round_fold_rewrites;
      round_rewrites += round_fold_rewrites;
      cached_ev.reset();
      pass_dce_and_cleanup(m, fn_idx, stats);
      invalidate();
    }

    if (round_rewrites == 0) break;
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
