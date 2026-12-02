// Structured op graph: the runtime's IR and, during reverse mode, its tape.
// Lowering (lower.cpp) emits it from stanc3's transformed MIR; tests build
// the same structure programmatically.
#ifndef STANLI_GRAPH_HPP
#define STANLI_GRAPH_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/message.hpp>
#include <stanli/structured_check.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

// Non-owning view over integer op payload data so lowering call sites can pass
// `{offset}` or an existing std::vector<int> without heap-allocating a
// temporary vector per emitted op.
struct IntSpan {
  const int* data = nullptr;
  size_t size = 0;

  constexpr IntSpan() = default;
  constexpr IntSpan(std::initializer_list<int> il)
      : data(il.begin()), size(il.size()) {}
  IntSpan(const std::vector<int>& v) : data(v.data()), size(v.size()) {}
  constexpr IntSpan(const int* p, size_t n) : data(p), size(n) {}
  constexpr bool empty() const { return size == 0; }
};

struct Graph {
  struct IdataSlab {
    std::unique_ptr<int[]> data;
    size_t cap = 0;
    size_t used = 0;
  };
  struct IdataMark {
    size_t pool_size = 0;
    size_t slab_count = 0;
    size_t last_slab_used = 0;
    size_t slab_arrays = 0;
  };
  static constexpr size_t kIdataSlabInts = 16384;

  std::vector<Slot> slots;
  std::vector<Op> ops;
  // Mutable construction storage for per-op integer arrays. Owned views into
  // this pool always name data(), not an interior element. Copies rebind them
  // into copied vectors. compact_idata() can replace this pool at the final
  // execution boundary with immutable storage shared by Graph copies.
  std::vector<std::vector<int>> idata_pool;
  // Owns per-op opaque payloads. Graph copies share these immutable payloads,
  // so the raw pointers in copied ops continue to name the shared objects.
  std::vector<std::shared_ptr<void>> udata_pool;
  int result_slot = -1;
  // Set for a graph that only ever runs forward, such as write_array. Its
  // executor allocates no adjoints and refuses a gradient.
  bool forward_only = false;
  // The parallel_blas model option (CompileOptions::parallel_blas): the
  // accelerated BLAS calls of this program may use Accelerate's own threads
  // while the chains leave cores free (stanli/dense_blas.hpp).
  bool parallel_blas = false;

  Graph() = default;

  Graph(const Graph& src)
      : slots(src.slots),
        ops(src.ops),
        idata_pool(src.idata_pool),
        udata_pool(src.udata_pool),
        result_slot(src.result_slot),
        forward_only(src.forward_only),
        parallel_blas(src.parallel_blas),
        idata_slab_arrays_(src.idata_slab_arrays_),
        compact_idata_(src.compact_idata_) {
    // Finalized graphs usually have no mutable pool or slabs: their raw idata
    // views remain valid through the shared immutable owner, with no rebinding.
    if (src.idata_pool.empty() && src.idata_slabs_.empty()) return;
    if (!src.idata_slabs_.empty()) {
      struct SlabRange {
        const int* begin;
        const int* end;
        const int* dst;
      };
      idata_slabs_.reserve(src.idata_slabs_.size());
      std::vector<SlabRange> ranges;
      ranges.reserve(src.idata_slabs_.size());
      for (const IdataSlab& s : src.idata_slabs_) {
        IdataSlab copy;
        if (s.used != 0) {
          copy.data = std::make_unique<int[]>(s.used);
          std::memcpy(copy.data.get(), s.data.get(), s.used * sizeof(int));
          copy.cap = s.used;
          copy.used = s.used;
          ranges.push_back(
              {s.data.get(), s.data.get() + s.used, copy.data.get()});
        }
        idata_slabs_.push_back(std::move(copy));
      }
      const auto before_slab = [](const SlabRange& a, const SlabRange& b) {
        return std::less<const int*>{}(a.begin, b.begin);
      };
      std::sort(ranges.begin(), ranges.end(), before_slab);
      for (size_t i = 0; i < src.ops.size(); ++i) {
        const int* p = src.ops[i].idata;
        if (p == nullptr) continue;
        const auto it =
            std::upper_bound(ranges.begin(), ranges.end(), p,
                             [](const int* ptr, const SlabRange& r) {
                               return std::less<const int*>{}(ptr, r.begin);
                             });
        if (it != ranges.begin()) {
          const SlabRange& r = *(it - 1);
          if (!std::less<const int*>{}(p, r.begin) &&
              std::less<const int*>{}(p, r.end)) {
            ops[i].idata = r.dst + (p - r.begin);
          }
        }
      }
    }
    if (src.idata_pool.empty()) return;
    // One sorted, contiguous temporary keeps graph cloning O(P log P) without
    // one hash-node allocation per integer payload. External Op::idata
    // pointers, if a hand-built graph has one, retain their caller-owned
    // lifetime; pointers owned by idata_pool are rebound to this graph.
    using Rebind = std::pair<const int*, const int*>;
    std::vector<Rebind> rebind;
    rebind.reserve(src.idata_pool.size());
    for (size_t i = 0; i < src.idata_pool.size(); ++i) {
      if (!src.idata_pool[i].empty())
        rebind.emplace_back(src.idata_pool[i].data(), idata_pool[i].data());
    }
    const auto before = [](const Rebind& a, const Rebind& b) {
      return std::less<const int*>{}(a.first, b.first);
    };
    std::sort(rebind.begin(), rebind.end(), before);
    for (size_t i = 0; i < src.ops.size(); ++i) {
      const int* p = src.ops[i].idata;
      if (p == nullptr) continue;
      const auto it = std::lower_bound(rebind.begin(), rebind.end(),
                                       Rebind{p, nullptr}, before);
      if (it != rebind.end() && it->first == p) ops[i].idata = it->second;
    }
  }

  Graph(Graph&&) noexcept = default;
  Graph& operator=(Graph&&) noexcept = default;

  Graph& operator=(const Graph& src) {
    if (this != &src) {
      Graph copy(src);
      *this = std::move(copy);
    }
    return *this;
  }

  // Append an integer payload into the contiguous chunked slab arena.
  // Returned pointers remain stable until compact_idata() or destruction.
  const int* push_idata(IntSpan span) {
    if (span.empty()) return nullptr;
    if (idata_slabs_.empty() ||
        idata_slabs_.back().cap - idata_slabs_.back().used < span.size) {
      const size_t cap = std::max(kIdataSlabInts, span.size);
      idata_slabs_.push_back({std::make_unique<int[]>(cap), cap, 0});
    }
    IdataSlab& slab = idata_slabs_.back();
    int* dst = slab.data.get() + slab.used;
    std::memcpy(dst, span.data, span.size * sizeof(int));
    slab.used += span.size;
    ++idata_slab_arrays_;
    return dst;
  }

  IdataMark idata_mark() const {
    return IdataMark{idata_pool.size(), idata_slabs_.size(),
                     idata_slabs_.empty() ? 0 : idata_slabs_.back().used,
                     idata_slab_arrays_};
  }

  void idata_rollback(IdataMark m) {
    idata_pool.resize(m.pool_size);
    idata_slabs_.resize(m.slab_count);
    if (!idata_slabs_.empty()) idata_slabs_.back().used = m.last_slab_used;
    idata_slab_arrays_ = m.slab_arrays;
  }

  bool has_mutable_idata() const {
    return !idata_pool.empty() || !idata_slabs_.empty();
  }

  size_t idata_array_count() const {
    return idata_pool.size() + idata_slab_arrays_;
  }

  // Finalize integer ownership after all graph rewrites have returned. This
  // invalidates views into idata_pool/idata_slabs_ other than the ones in ops;
  // custom opaque payloads must own their integer data, not borrow from them.
  // Exact owned bases are packed once, dead arrays are released, and copies
  // share the resulting immutable buffer. Borrowed/unrecognized views or
  // invalid lengths conservatively leave the whole graph unchanged.
  //
  // Idempotent and one-shot: a finalized graph can still be copied/extended,
  // but any subsequently appended mutable arrays keep their ordinary deep-
  // copy ownership rather than moving existing finalized views again.
  void compact_idata();

  // Retained integer elements and nonempty buffers, excluding borrowed data.
  // These expose storage accounting without exposing the compact owner.
  size_t integer_storage_size() const {
    size_t size = compact_idata_ ? compact_idata_->size() : 0;
    for (const auto& payload : idata_pool) size += payload.size();
    for (const auto& slab : idata_slabs_) size += slab.used;
    return size;
  }
  size_t integer_storage_blocks() const {
    size_t blocks = compact_idata_ ? 1 : 0;
    for (const auto& payload : idata_pool) blocks += !payload.empty();
    for (const auto& slab : idata_slabs_) blocks += (slab.used != 0);
    return blocks;
  }

  int add_slot(int64_t len, bool is_param) {
    slots.push_back(Slot{0, len, is_param});
    return static_cast<int>(slots.size()) - 1;
  }

  int add_op(uint16_t opcode, std::initializer_list<int> ins, int out,
             std::vector<int> idata = {}) {
    Op op;
    op.opcode = opcode;
    op.out = out;
    op.n_in = 0;
    // Op::in is fixed-size and this used to write past it without a
    // word: a 7-input op corrupted n_in and whatever followed, and the
    // failure surfaced as a SIGBUS inside the kernel rather than here.
    // Six is a real ceiling on the lowering, so say so at the point that
    // knows.
    if (ins.size() > sizeof(op.in) / sizeof(op.in[0]))
      throw std::length_error("op has more inputs than Op::in holds");
    for (int s : ins) op.in[op.n_in++] = s;
    if (!idata.empty()) {
      idata_pool.push_back(std::move(idata));
      op.idata = idata_pool.back().data();
      op.n_idata = static_cast<int64_t>(idata_pool.back().size());
    }
    ops.push_back(op);
    return static_cast<int>(ops.size()) - 1;
  }

 private:
  std::vector<IdataSlab> idata_slabs_;
  size_t idata_slab_arrays_ = 0;
  std::shared_ptr<const std::vector<int>> compact_idata_;
};

// Payload for generated runtime bound and dimension checks.
struct BoundCheckSpec {
  std::string name;
  bool bound_is_scalar = false;
  bool shapes_match = false;
  CheckGeometry geometry;
};

// OP_CONSTRAIN_UNIT_VECTOR variant: CmdStan runs the double overload, which
// checks that the norm is positive and finite. The var overload does not.
inline constexpr uint8_t kUnitVectorChecksNorm = 1;

class Executor;
// Whether `chains` chains should take turns with one forward-only executor
// instead of each copying it. Copies run in parallel but each costs
// storage_bytes(); chains share once the copies would take 1 GiB.
// STANLI_SHARE_WRITE_ARRAY=1 or =0 overrides the choice.
bool share_across_chains(const Executor& ex, int chains);

class Executor {
 public:
  explicit Executor(Graph g);
  // Borrowed data must outlive this executor and its clones.
  struct Borrow {
    int slot;
    const double* data;
  };
  Executor(Graph g, std::vector<Borrow> borrows);
  // Binds a graph whose unwritten data slots are exactly `source`'s, in the
  // same order, over the same shared data. Writable access detaches as for a
  // copy.
  Executor(Graph g, const Executor& source);
  // Copies share unwritten data slots unless a writable pointer escaped.
  // Parameters, outputs, adjoints, scratch and kernel state remain private.
  // Writable data access detaches before exposing a pointer; later clones of
  // that instance copy its data, so even retained pointers remain isolated.
  Executor(const Executor& src);
  Executor& operator=(const Executor&) = delete;

  int64_t n_params() const { return n_params_; }
  // Number of doubles in the reverse-mode arena. This is intentionally
  // observable: inactive data and slots left behind by graph rewrites must
  // not silently return to the per-gradient clear path.
  int64_t adjoint_storage_size() const {
    return static_cast<int64_t>(adjoints_.size());
  }
  // Doubles of kernel scratch, for the same accounting.
  int64_t scratch_storage_size() const {
    return static_cast<int64_t>(scratch_.size());
  }
  // Bytes a copy of this executor allocates for itself: values, adjoints,
  // scratch and kernel contexts. Kernel state, such as the recordings of
  // retained loops, comes on top.
  int64_t storage_bytes() const;
  // Bytes an executor of `g` keeps for its program rather than its values:
  // the ops, one kernel context and one forward entry per op, and one
  // backward step per op unless the graph only runs forward. Lowering reads
  // it before any executor exists. An op without a backward has no backward
  // step, so a bound executor may keep a little less.
  static int64_t program_bytes(const Graph& g);
  // The bound graph, so a second executor over the same model can be
  // built without re-lowering. Multi-chain sampling needs one executor
  // per chain -- the arenas are mutable per-evaluation state -- and
  // copying the op list is far cheaper than compiling the model again.
  const Graph& graph() const { return graph_; }
  // The unconstrained parameter vector: the first n_params() arena entries,
  // in parameter-slot declaration order.
  double* params_data() { return values_.data(); }
  double* param_ptr(int slot) { return value_ptr(slot); }
  double* value_ptr(int slot);
  const double* value_ptr(int slot) const { return slot_data_(slot); }
  // Fill without exposing a writable pointer. Used by compiled-model binding.
  void set_values(int slot, const double* data, size_t size);
  // Redirect every op input reading an unwritten, non-result slot to external
  // storage (e.g., reduce_sum children borrowing parent input buffers without
  // copying). Returns false if the slot is written or is the result slot.
  bool rebind_read_only_slot(int slot, const double* data);
  int64_t shared_data_size() const { return data_->size(); }
  int64_t mutable_value_size() const { return values_.size(); }

  // Forward through all ops; returns value of result_slot (must be scalar).
  double forward();
  // The value from CmdStan's log_prob<double> instantiation. Kernels may
  // skip partials or select a double-only overload. OP_CATEGORICAL thereby
  // observes propto's compile-time scalar type, while OP_ODE solves states
  // alone instead of the coupled state-plus-sensitivity system. Use this
  // where CmdStan uses the double path, chiefly when deciding whether an
  // initial point is valid.
  //
  // Safe to interleave with gradient(): that always runs a full forward
  // first, so nothing stale survives into a reverse sweep.
  double forward_value_only();
  // Forward for graphs whose result is not a scalar, chiefly write_array.
  // The overload supplies caller-owned per-evaluation resources such as the
  // generated-quantities RNG stream.
  void run_forward_only();
  void run_forward_only(EvalState state);
  // forward() + reverse sweep. grad_out receives d result / d params in
  // param-slot declaration order. Returns the forward value.
  double gradient(double* grad_out);
  // Consume a successful differentiable forward with the actual incoming
  // scalar adjoint. Another forward/value-only call invalidates prior state.
  void reverse(double* grad_out, double seed);
  // Non-owning per-chain execution resource; clones start with no context.
  void set_reduce_context(ReduceExecutionContext* context) {
    reduce_context_ = context;
  }
  int64_t n_grad_evals() const { return n_grad_evals_; }

  // Opt-in per-opcode accounting (calls, forward/backward ns, elements).
  // Off by default and off the fast path when off; STANLI_PROFILE=1 makes
  // the CLI tools enable it and print the report. Toggling off stops
  // accumulation but keeps what was collected.
  void set_profile(bool on);
  // Human-readable table sorted by total time; empty when nothing was
  // collected.
  std::string profile_report() const;
  // Cached copies whose pullback runs as compact accumulations.
  size_t fused_backward_ops() const { return fused_.size(); }

 private:
  void bind_();
  void detach_data_();
  void refresh_micros_();
  double* slot_data_(int slot) const {
    const auto offset = data_offsets_[slot];
    if (offset >= 0) return data_->data() + offset;
    if (!borrowed_.empty() && borrowed_[slot])
      return const_cast<double*>(borrowed_[slot]);
    return const_cast<double*>(values_.data()) + graph_.slots[slot].offset;
  }
  int64_t reuse_values_(const std::vector<char>& written,
                        const std::vector<int>& primal_sources, int64_t end);
  KernelCtx make_ctx_(const Op& op, int64_t scratch_offset,
                      const std::vector<char>& written,
                      const std::vector<int64_t>& adjoint_offsets);

  struct ProfEntry {
    int64_t calls = 0;  // forward invocations
    int64_t fwd_ns = 0;
    int64_t bwd_ns = 0;
    int64_t elems = 0;  // output elements per forward call, summed
  };

  ReduceExecutionContext* reduce_context_ = nullptr;
  bool reverse_ready_ = false;
  Graph graph_;
  std::vector<double> values_;
  std::shared_ptr<std::vector<double>> data_;
  std::vector<int64_t> data_offsets_;
  std::vector<const double*> borrowed_;
  bool data_pointer_exposed_ = false;
  std::vector<double> adjoints_;
  int64_t result_adjoint_offset_ = -1;
  std::vector<double> scratch_;
  // Only stateful kernels are represented here; ordinary graph operations do
  // not pay for a parallel null unique_ptr. KernelCtx retains stable raw views
  // into these heap-owned objects.
  std::vector<std::unique_ptr<KernelState>> kernel_states_;
  // One context per op, assembled at bind. Private arenas never move; shared
  // data input pointers are rebound only when a caller detaches that buffer.
  // The sweeps only refresh the two scalar adjoints passed by value.
  std::vector<KernelCtx> ctx_;
  // The dispatch tables, resolved at bind. The sweeps walk these instead
  // of reading each op's opcode and indexing the global kernel table:
  // per op that saved an opcode load, a table index, a 3-pointer Kernel
  // struct load, and (backward) a null test, which is a real fraction of
  // the ~5 ns of executor overhead that sits on top of a small kernel.
  std::vector<void (*)(KernelCtx&)> fwd_fn_;  // parallel to ctx_
  // Reverse execution order, ops with no backward already dropped.
  struct BwdStep {
    void (*fn)(KernelCtx&);
    KernelCtx* ctx;
    const double* out2_adj;  // null when the op has no second output
  };
  std::vector<BwdStep> bwd_;
  // A step with a null fn stands for the next run of micro-ops, taken in
  // order from micro_runs_ ([begin, end) into micro_), and `at` is that
  // step's index in bwd_.
  struct MicroRun {
    uint32_t begin, end, at;
  };
  struct FusedOp {
    const KernelCtx* ctx;
    CachedMicroFn fn;
    uint16_t opcode;
  };
  std::vector<BwdMicro> micro_;
  std::vector<MicroRun> micro_runs_;
  std::vector<FusedOp> fused_;
  std::vector<uint16_t> ctx_opcodes_;  // parallel to ctx_; profiling only
  bool profile_ = false;
  // Only the accelerated kernels read the parallel_blas scope, and only the
  // graph that holds such an op runs them, so the sweeps of any other graph
  // skip the scope and its thread-local writes.
  bool accelerated_ops_ = false;
  std::vector<ProfEntry> prof_;  // indexed by opcode; empty until enabled
  int64_t n_grad_evals_ = 0;
  int64_t n_params_ = 0;
  // Every bound KernelCtx points here. A run copies the caller's lightweight
  // state into this stable cell, so contexts stay preassembled and only the
  // caller-owned resources behind the pointers are mutated.
  EvalState eval_state_;
};

}  // namespace stanli

#endif
