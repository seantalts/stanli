#include <stanli/dense_blas.hpp>
#include <stanli/debug_switch.hpp>
#include <stanli/graph.hpp>
#include <stanli/optable.hpp>
#include <stanli/kernel_call.hpp>
#include <stanli/packet.hpp>
#include <stanli/stanlir_lower_graph.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/whiten.hpp>

#include <algorithm>
#include <array>
#include <cassert>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace stanli {

static Kernel g_table[OP_COUNT_];

Kernel& kernel(uint16_t opcode) {
  assert(opcode < OP_COUNT_);
  return g_table[opcode];
}

// Atomic so that a test flipping it cannot race a kernel on another thread.
static std::atomic<bool> g_fixed_small_matrices{true};
bool fixed_small_matrices() {
  return g_fixed_small_matrices.load(std::memory_order_relaxed);
}
void set_fixed_small_matrices(bool on) {
  g_fixed_small_matrices.store(on, std::memory_order_relaxed);
}

const char* opcode_name(uint16_t opcode) {
  static const char* const names[] = {
      "OP_NONE_",
#define STANLI_OPCODE_NAME(name) #name,
#define STANLI_DENSITY_OPCODE_NAME(code, fn, ...) #code,
#define STANLI_UNARY_OPCODE_NAME(code, fn, value, delta, topology) #code,
      STANLI_ALL_OPCODES(STANLI_OPCODE_NAME, STANLI_DENSITY_OPCODE_NAME,
                         STANLI_UNARY_OPCODE_NAME)
#undef STANLI_OPCODE_NAME
#undef STANLI_DENSITY_OPCODE_NAME
#undef STANLI_UNARY_OPCODE_NAME
  };
  return opcode < OP_COUNT_ ? names[opcode] : "OP_?";
}

void register_kernel(uint16_t opcode, Kernel k) {
  if (opcode >= OP_COUNT_)
    throw std::logic_error("register_kernel: opcode out of range");
  if (g_table[opcode].forward != nullptr)
    throw std::logic_error(std::string("register_kernel: ") +
                           opcode_name(opcode) + " is already registered");
  g_table[opcode] = k;
}

static void ensure_registered();

const Kernel* find_kernel(uint16_t opcode) {
  ensure_registered();
  if (opcode >= OP_COUNT_) return nullptr;
  const Kernel& k = g_table[opcode];
  return k.forward ? &k : nullptr;
}

// Kernel-call support (kernel_call.hpp): the MIR interpreter invoking a graph
// kernel over a flat buffer.
// Only pointer fields vary with a register-file base. Dispatch and the
// integer/shape metadata are immutable call-site facts, so builders resolve
// the former once and a program invocation reuses one context packet across
// all of its CALL instructions.
void bind_call_fwd_ctx(const KernelCall& call, double* reg, KernelCtx& ctx,
                       EvalState* state) {
  ctx.n_in = call.n_in;
  for (int k = 0; k < call.n_in; ++k)
    ctx.in[k] = Desc{reg + call.in[k], call.in_len[k]};
  ctx.out = Desc{reg + call.out, call.out_len};
  ctx.variant = call.variant;
  ctx.scratch = reg + call.scratch;
  ctx.idata = call.idata.data();
  ctx.n_idata = (int64_t)call.idata.size();
  ctx.udata = call.udata_owner.get();
  // Not a call-site fact: the draw stream belongs to the evaluation, so it
  // is rebound with the pointer fields rather than resolved once.
  ctx.eval_state = state;
}

bool bind_call(KernelCall& call) {
  call.forward = nullptr;
  call.backward = nullptr;
  const Kernel* k = find_kernel(call.opcode);
  if (k == nullptr || k->forward == nullptr) return false;
  call.forward = k->forward;
  call.backward = k->backward;
  return true;
}

int64_t kernel_call_scratch(int64_t (*scratch_size)(const Op&, const Slot*),
                            uint16_t opcode, uint8_t variant, int8_t n_in,
                            const int32_t* in_len, int32_t out_len,
                            const int* idata, int64_t n_idata,
                            const void* udata) {
  if (scratch_size == nullptr) return 0;
  Op op;
  op.opcode = opcode;
  op.variant = variant;
  op.n_in = n_in;
  op.out = n_in;
  op.idata = idata;
  op.n_idata = n_idata;
  op.udata = udata;
  std::vector<Slot> slots((size_t)n_in + 1);
  for (int k = 0; k < n_in; ++k) {
    op.in[k] = k;
    slots[(size_t)k].len = in_len[k];
  }
  slots.back().len = out_len;
  return scratch_size(op, slots.data());
}

void run_call_var(const KernelCall& call, stan::math::var* reg) {
  using ArenaDoubles = stan::arena_t<std::vector<double>>;
  using ArenaVaris = stan::arena_t<std::vector<stan::math::vari*>>;
  if (call.forward == nullptr || call.backward == nullptr)
    throw std::logic_error("unbound kernel call var replay");

  std::array<int32_t, 6> in_offset{};
  int32_t total = 0;
  for (int k = 0; k < call.n_in; ++k) {
    in_offset[(size_t)k] = total;
    total += call.in_len[k];
  }
  const int32_t out_offset = total;
  total += call.out_len;
  const int32_t scratch_offset = total;
  total += call.scratch_len;

  ArenaDoubles values((size_t)total, 0.0);
  ArenaVaris input_varis;
  const bool active = call.input_adjoint_mask != 0;
  if (active) input_varis.reserve((size_t)out_offset);
  for (int k = 0; k < call.n_in; ++k) {
    for (int i = 0; i < call.in_len[k]; ++i) {
      const stan::math::var& x = reg[(size_t)(call.in[k] + i)];
      values[(size_t)(in_offset[(size_t)k] + i)] = x.val();
      if (active) input_varis.push_back(x.vi_);
    }
  }

  KernelCtx ctx;
  double* const value_base = values.empty() ? nullptr : values.data();
  ctx.n_in = call.n_in;
  for (int k = 0; k < call.n_in; ++k)
    ctx.in[k] = Desc{value_base ? value_base + in_offset[(size_t)k] : nullptr,
                     call.in_len[k]};
  ctx.out = Desc{value_base ? value_base + out_offset : nullptr, call.out_len};
  ctx.variant = call.variant;
  ctx.scratch = value_base ? value_base + scratch_offset : nullptr;
  ctx.idata = call.idata.data();
  ctx.n_idata = (int64_t)call.idata.size();
  ctx.udata = call.udata_owner.get();
  call.forward(ctx);

  ArenaVaris output_varis(active ? (size_t)call.out_len : 0);
  for (int i = 0; i < call.out_len; ++i) {
    reg[(size_t)(call.out + i)] =
        stan::math::var(values[(size_t)(out_offset + i)]);
    if (active) output_varis[(size_t)i] = reg[(size_t)(call.out + i)].vi_;
  }
  // Inactive calls still perform their forward computation and validation.
  // Their fresh constant outputs have no reverse edges to retain.
  if (!active) return;

  ArenaDoubles adjoints((size_t)total, 0.0);
  const KernelFn backward = call.backward;
  const uint8_t variant = call.variant;
  const uint8_t input_adjoint_mask = call.input_adjoint_mask;
  const int8_t n_in = call.n_in;
  std::array<int32_t, 6> in_len{};
  for (int k = 0; k < n_in; ++k) in_len[(size_t)k] = call.in_len[k];
  const int32_t out_len = call.out_len;
  const stan::arena_t<std::vector<int>> idata(call.idata.begin(),
                                              call.idata.end());
  const void* const udata = call.udata_owner.get();
  stan::math::reverse_pass_callback([backward, variant, input_adjoint_mask,
                                     n_in, in_len, out_len, idata, udata,
                                     values, adjoints, input_varis,
                                     output_varis, in_offset, out_offset,
                                     scratch_offset]() mutable {
    std::fill(adjoints.begin(), adjoints.end(), 0.0);
    KernelCtx reverse;
    double* const value_base = values.empty() ? nullptr : values.data();
    double* const adjoint_base = adjoints.empty() ? nullptr : adjoints.data();
    reverse.n_in = n_in;
    for (int k = 0; k < n_in; ++k) {
      reverse.in[k] =
          Desc{value_base ? value_base + in_offset[(size_t)k] : nullptr,
               in_len[(size_t)k]};
      reverse.in_adj[k] =
          (input_adjoint_mask & (uint8_t)(1u << k))
              ? Desc{adjoint_base ? adjoint_base + in_offset[(size_t)k]
                                  : nullptr,
                     in_len[(size_t)k]}
              : Desc{nullptr, in_len[(size_t)k]};
    }
    reverse.out = Desc{value_base ? value_base + out_offset : nullptr, out_len};
    reverse.variant = variant;
    reverse.scratch = value_base ? value_base + scratch_offset : nullptr;
    reverse.idata = idata.data();
    reverse.n_idata = (int64_t)idata.size();
    reverse.udata = udata;
    for (int i = 0; i < out_len; ++i)
      adjoints[(size_t)(out_offset + i)] = output_varis[(size_t)i]->adj_;
    reverse.out_adj_vec =
        Desc{adjoint_base ? adjoint_base + out_offset : nullptr, out_len};
    reverse.out_adj = out_len == 1 ? output_varis[0]->adj_ : 0.0;
    backward(reverse);

    size_t vari_at = input_varis.size();
    for (int k = n_in; k-- > 0;) {
      vari_at -= (size_t)in_len[(size_t)k];
      if (!(input_adjoint_mask & (uint8_t)(1u << k))) continue;
      for (int i = in_len[(size_t)k]; i-- > 0;)
        input_varis[vari_at + (size_t)i]->adj_ +=
            adjoints[(size_t)(in_offset[(size_t)k] + i)];
    }
  });
}

void run_call(const KernelCall& call, double* reg, KernelCtx& ctx,
              EvalState* state) {
  if (call.forward == nullptr)
    throw std::logic_error("unbound kernel call forward");
  bind_call_fwd_ctx(call, reg, ctx, state);
  call.forward(ctx);
}

void run_call(const KernelCall& call, double* reg, EvalState* state) {
  KernelCtx ctx;
  run_call(call, reg, ctx, state);
}

void register_elementwise_kernels();
void register_density_kernels();
void register_probability_fns_kernels();
void register_legacy_kernels();
void register_matrix_kernels();
void register_library_kernels();
void register_algebra_kernels();
void register_quadrature_kernels();
void register_ode_kernels();
void register_dae_kernels();
void register_ode_adjoint_kernels();
void register_constrain_kernels();
void register_eltwise_kernels();
void register_scalar_binary_kernels();
void register_scalar_unary_ad_kernels();
void register_mixture_kernels();
void register_message_kernels();
void register_rng_kernel();
void register_island_kernel();
void register_region_map_kernel();
void register_structured_loop_kernel();
void register_reduce_sum_kernel();
void register_whiten_kernel();

static void register_all_kernels() {
  register_elementwise_kernels();
  register_density_kernels();
  register_probability_fns_kernels();
  register_legacy_kernels();
  register_matrix_kernels();
  register_library_kernels();
  register_algebra_kernels();
  register_quadrature_kernels();
  register_ode_kernels();
  register_dae_kernels();
  register_ode_adjoint_kernels();
  register_constrain_kernels();
  register_message_kernels();
  register_rng_kernel();
  register_eltwise_kernels();
  register_scalar_binary_kernels();
  register_scalar_unary_ad_kernels();
  register_mixture_kernels();
  register_island_kernel();
  register_region_map_kernel();
  register_structured_loop_kernel();
  register_reduce_sum_kernel();
  register_whiten_kernel();
}

// A built-in opcode registered twice is a build defect. The registration
// runs once, and every later call throws the same error: a second attempt
// would start from a half-filled table and report the wrong opcode. The
// runtime may not write to stderr or abort (tools/check_no_stdio.sh).
static void ensure_registered() {
  static const std::string error = []() -> std::string {
    try {
      register_all_kernels();
    } catch (const std::exception& e) {
      return e.what();
    }
    return {};
  }();
  if (!error.empty()) throw std::logic_error(error);
}

void Graph::compact_idata() {
  if (compact_idata_ || (idata_pool.empty() && idata_slabs_.empty())) return;

  bool has_views = false;
  for (const Op& op : ops) {
    if (op.n_idata < 0 || (op.n_idata > 0 && op.idata == nullptr)) return;
    has_views |= op.idata != nullptr;
  }
  if (!has_views) {
    // Rewrites can remove every integer-using op but leave its pool behind.
    // No lookup or temporary allocation is needed to release an all-dead pool.
    std::vector<std::vector<int>>{}.swap(idata_pool);
    std::vector<IdataSlab>{}.swap(idata_slabs_);
    idata_slab_arrays_ = 0;
    return;
  }

  // Exact bases are the mutable idata_pool's ownership contract; slabs own
  // contiguous non-overlapping allocations exclusively. In particular, do not
  // infer ownership for unrecognized pointers: const-folding subgraphs borrow
  // parent payloads, and hand-built graphs can borrow external data.
  constexpr size_t unused = std::numeric_limits<size_t>::max();
  struct Entry {
    const int* data;
    size_t pool_index;
    size_t offset = unused;
  };
  std::vector<Entry> entries;
  if (!idata_pool.empty()) {
    entries.reserve(idata_pool.size());
    for (size_t i = 0; i < idata_pool.size(); ++i)
      if (!idata_pool[i].empty()) entries.push_back({idata_pool[i].data(), i});
    std::sort(entries.begin(), entries.end(),
              [](const Entry& a, const Entry& b) {
                return std::less<const int*>{}(a.data, b.data);
              });
  }
  const auto find_pool = [&](const int* p) {
    return std::lower_bound(entries.begin(), entries.end(), p,
                            [](const Entry& entry, const int* value) {
                              return std::less<const int*>{}(entry.data, value);
                            });
  };

  struct SlabRange {
    const int* begin;
    const int* end;
  };
  std::vector<SlabRange> slab_ranges;
  if (!idata_slabs_.empty()) {
    slab_ranges.reserve(idata_slabs_.size());
    for (const IdataSlab& s : idata_slabs_)
      if (s.used != 0)
        slab_ranges.push_back({s.data.get(), s.data.get() + s.used});
    std::sort(slab_ranges.begin(), slab_ranges.end(),
              [](const SlabRange& a, const SlabRange& b) {
                return std::less<const int*>{}(a.begin, b.begin);
              });
  }
  const auto in_slab = [&](const int* p, int64_t n) -> bool {
    if (slab_ranges.empty()) return false;
    const auto it =
        std::upper_bound(slab_ranges.begin(), slab_ranges.end(), p,
                         [](const int* ptr, const SlabRange& r) {
                           return std::less<const int*>{}(ptr, r.begin);
                         });
    if (it == slab_ranges.begin()) return false;
    const SlabRange& r = *(it - 1);
    if (std::less<const int*>{}(p, r.begin) ||
        !std::less<const int*>{}(p, r.end))
      return false;
    return static_cast<uint64_t>(n) <= static_cast<uint64_t>(r.end - p);
  };

  size_t total = 0;
  const size_t max_size = std::vector<int>{}.max_size();
  std::vector<size_t> op_offsets(ops.size(), unused);
  std::unordered_map<const int*, std::pair<size_t, size_t>> slab_dedup;
  for (size_t i = 0; i < ops.size(); ++i) {
    const Op& op = ops[i];
    if (op.idata == nullptr) continue;
    if (!entries.empty()) {
      const auto entry = find_pool(op.idata);
      if (entry != entries.end() && entry->data == op.idata) {
        const size_t size = idata_pool[entry->pool_index].size();
        if (static_cast<uint64_t>(op.n_idata) > size) return;
        if (entry->offset == unused) {
          if (size > max_size - total)
            throw std::length_error("integer payload storage is too large");
          entry->offset = total;
          total += size;
        }
        op_offsets[i] = entry->offset;
        continue;
      }
    }
    if (in_slab(op.idata, op.n_idata)) {
      const size_t size = static_cast<size_t>(op.n_idata);
      auto [it, inserted] =
          slab_dedup.emplace(op.idata, std::pair{total, size});
      if (inserted) {
        if (size > max_size - total)
          throw std::length_error("integer payload storage is too large");
        total += size;
        op_offsets[i] = it->second.first;
      } else if (size <= it->second.second) {
        op_offsets[i] = it->second.first;
      } else {
        if (size > max_size - total)
          throw std::length_error("integer payload storage is too large");
        op_offsets[i] = total;
        it->second = {total, size};
        total += size;
      }
      continue;
    }
    return;
  }

  std::shared_ptr<std::vector<int>> compact;
  if (total != 0) {
    compact = std::make_shared<std::vector<int>>(total);
    for (const Entry& entry : entries) {
      if (entry.offset == unused) continue;
      const auto& payload = idata_pool[entry.pool_index];
      std::copy(payload.begin(), payload.end(), compact->data() + entry.offset);
    }
    for (size_t i = 0; i < ops.size(); ++i) {
      if (ops[i].idata == nullptr || op_offsets[i] == unused ||
          ops[i].n_idata == 0)
        continue;
      if (!entries.empty()) {
        const auto entry = find_pool(ops[i].idata);
        if (entry != entries.end() && entry->data == ops[i].idata) continue;
      }
      std::memcpy(compact->data() + op_offsets[i], ops[i].idata,
                  static_cast<size_t>(ops[i].n_idata) * sizeof(int));
    }
  }

  // Every allocation and refusal precedes publication. The remaining raw
  // pointer assignments, shared_ptr move and vector swap cannot throw.
  compact_idata_ = std::move(compact);
  for (size_t i = 0; i < ops.size(); ++i) {
    if (ops[i].idata == nullptr) continue;
    assert(op_offsets[i] != unused);
    ops[i].idata =
        compact_idata_ ? compact_idata_->data() + op_offsets[i] : nullptr;
  }
  // clear() would retain the outer vector's per-payload metadata capacity.
  std::vector<std::vector<int>>{}.swap(idata_pool);
  std::vector<IdataSlab>{}.swap(idata_slabs_);
  idata_slab_arrays_ = 0;
}

// ---------------------------------------------------------------------------
// Executor: the graph's StanLIR program and one runner of it.

Executor::Executor(Graph g) {
  ensure_registered();
  if (g.direct) {
    direct_graph_ = std::make_shared<Graph>(std::move(g));
    bind_direct_();
    return;
  }
  program_ = ir::lower_graph(std::move(g));
  bind_();
}

// A whole-model program (Graph::direct): one runner, the parameters in,
// the outputs out. Data lives in the program's Module::data_pool.
void Executor::bind_direct_() {
  direct_ = true;
  program_ = direct_graph_->direct;
  runner_ = std::make_unique<ir::StanLirRunner>(program_);
  const Graph& g = *direct_graph_;
  n_params_ = g.slots.empty() ? 0 : g.slots[0].len;
  if (program_->n_inputs() != n_params_)
    throw std::invalid_argument(
        "a whole-model program reads other inputs than the parameters");
  direct_in_.assign((size_t)n_params_, 0.0);
  // A forward-only program (write_array) has no gradient to hold.
  direct_grad_.assign(g.forward_only ? 0 : (size_t)n_params_, 0.0);
  direct_at_.clear();
  int64_t at = 0;
  for (size_t k = 1; k < g.slots.size(); ++k) {
    direct_at_.push_back(at);
    at += g.slots[k].len;
  }
  if (at != program_->n_outputs())
    throw std::invalid_argument(
        "a whole-model program's outputs do not match its slots: " +
        std::to_string(program_->n_outputs()) + " values, slots hold " +
        std::to_string(at));
  direct_out_.assign((size_t)at, 0.0);
  if (g.whiten) {
    direct_q_.assign((size_t)n_params_, 0.0);
    direct_w_.assign((size_t)(n_params_ + g.whiten->k), 0.0);
  }
  values_ = direct_in_.data();
  forward_only_ = g.forward_only;
  parallel_blas_ = g.parallel_blas;
}

Executor::Executor(Graph g, std::vector<Borrow> borrows) {
  ensure_registered();
  if (g.direct) {
    if (!borrows.empty())
      throw std::invalid_argument("a whole-model program has no data slots");
    direct_graph_ = std::make_shared<Graph>(std::move(g));
    bind_direct_();
    return;
  }
  const size_t n_slots = g.slots.size();
  borrowed_.assign(n_slots, nullptr);
  for (const auto& borrow : borrows) {
    if (borrow.slot < 0 || size_t(borrow.slot) >= n_slots || !borrow.data)
      throw std::invalid_argument("borrowed slot is not in the graph");
    borrowed_[size_t(borrow.slot)] = borrow.data;
  }
  std::vector<uint8_t> mask(n_slots, 0);
  for (size_t i = 0; i < n_slots; ++i) mask[i] = borrowed_[i] != nullptr;
  program_ = ir::lower_graph(std::move(g), std::move(mask));
  bind_();
}

Executor::Executor(Graph g, const Executor& source)
    : data_(source.data_pointer_exposed_
                ? std::make_shared<std::vector<double>>(*source.data_)
                : source.data_),
      borrowed_(source.borrowed_) {
  ensure_registered();
  if (g.direct) {
    direct_graph_ = std::make_shared<Graph>(std::move(g));
    bind_direct_();
    return;
  }
  std::vector<uint8_t> mask;
  if (!borrowed_.empty()) {
    borrowed_.resize(g.slots.size(), nullptr);
    mask.assign(g.slots.size(), 0);
    for (size_t i = 0; i < g.slots.size(); ++i)
      mask[i] = borrowed_[i] != nullptr;
  }
  program_ = ir::lower_graph(std::move(g), std::move(mask));
  bind_();
}

Executor::Executor(const Executor& src)
    : program_(src.program_),
      data_(src.data_pointer_exposed_
                ? std::make_shared<std::vector<double>>(*src.data_)
                : src.data_),
      borrowed_(src.borrowed_) {
  ensure_registered();
  if (src.direct_) {
    direct_graph_ = src.direct_graph_;
    bind_direct_();
    direct_in_ = src.direct_in_;
    values_ = direct_in_.data();
    return;
  }
  bind_();
  run_->copy_state_from(*src.run_);
  if (src.run_->interpreting()) run_->set_interpret(true);
}

Executor::~Executor() = default;

void Executor::bind_() {
  const ir::GraphProgram& p = *program_->graph;
  if (!data_) data_ = std::make_shared<std::vector<double>>(p.n_data, 0.0);
  if (static_cast<int64_t>(data_->size()) != p.n_data)
    throw std::invalid_argument("shared data does not match the graph");
  // The outer program always runs in this process's interpreter: the native
  // backend does not take graph programs.
  runner_ = std::make_unique<ir::StanLirRunner>(program_,
                                                /*allow_native=*/false);
  run_ = runner_->graph_runner();
  if (run_ == nullptr)
    throw std::logic_error("StanLIR: no graph runner for a graph program");
  run_->bind(data_->data(), borrowed_);
  values_ = run_->values();
  n_params_ = p.n_params;
  forward_only_ = p.forward_only;
  accelerated_ops_ = p.accelerated_ops;
  parallel_blas_ = p.graph.parallel_blas;
  result_slot_ = p.graph.result_slot;
  result_ptr_ = result_slot_ >= 0 ? slot_data_(result_slot_) : nullptr;
}

// The program's parameters: z itself, or q of a whitened model.
const double* Executor::direct_params_() {
  const WhitenSpec* s = direct_graph_->whiten.get();
  if (!s) return direct_in_.data();
  s->to_q(direct_in_.data(), direct_q_.data());
  return direct_q_.data();
}

// d/dz from d/dq, in place: the reverse of whiten_fwd (whiten_bwd).
void Executor::direct_unwhiten_(double* grad) {
  const WhitenSpec* s = direct_graph_->whiten.get();
  if (!s) return;
  double* w = direct_w_.data();
  for (int64_t i = 0; i < s->n; ++i) w[i] = grad[s->perm[(size_t)i]];
  s->solve_lower(w);
  if (s->has_c()) s->solve_c(w, w + s->n);
  std::copy_n(w, s->n, grad);
}

const Graph& Executor::graph() const {
  return direct_ ? *direct_graph_ : program_->graph->graph;
}

double* Executor::slot_data_(int slot) const {
  if (direct_) {
    auto* self = const_cast<Executor*>(this);
    if (slot == 0) return self->direct_in_.data();
    if (slot < 1 || (size_t)slot > direct_at_.size())
      throw std::out_of_range("no such slot of a whole-model program");
    return self->direct_out_.data() + direct_at_[(size_t)slot - 1];
  }
  return run_->slot_data(slot);
}

int64_t Executor::adjoint_storage_size() const {
  return direct_ ? (int64_t)direct_grad_.size() : run_->adjoint_storage_size();
}

int64_t Executor::scratch_storage_size() const {
  return direct_ ? 0 : run_->scratch_storage_size();
}

int64_t Executor::mutable_value_size() const {
  return direct_ ? (int64_t)(direct_in_.size() + direct_out_.size())
                 : run_->value_storage_size();
}

size_t Executor::fused_backward_ops() const {
  return direct_ ? 0 : run_->fused_backward_ops();
}

void Executor::detach_data_() {
  if (direct_ || data_.use_count() == 1) return;
  data_ = std::make_shared<std::vector<double>>(*data_);
  // Bound contexts hold input pointers. No output can belong to data_.
  run_->rebind_data(data_->data());
  if (result_slot_ >= 0) result_ptr_ = slot_data_(result_slot_);
}

const double* Executor::value_ptr(int slot) const { return slot_data_(slot); }

double* Executor::value_ptr(int slot) {
  if (direct_) return slot_data_(slot);
  if (!borrowed_.empty() && borrowed_[slot])
    throw std::logic_error("borrowed slot is read-only");
  if (program_->graph->data_offsets[(size_t)slot] >= 0) {
    detach_data_();
    data_pointer_exposed_ = true;
  }
  return slot_data_(slot);
}

void Executor::set_values(int slot, const double* data, size_t size) {
  const Graph& g = graph();
  if (slot < 0 || static_cast<size_t>(slot) >= g.slots.size() ||
      size > static_cast<uint64_t>(g.slots[slot].len))
    throw std::out_of_range("executor fill exceeds slot");
  if (direct_) {
    if (size) std::copy_n(data, size, slot_data_(slot));
    return;
  }
  if (!borrowed_.empty() && borrowed_[slot])
    throw std::logic_error("borrowed slot is read-only");
  if (program_->graph->data_offsets[(size_t)slot] >= 0) detach_data_();
  if (size) std::copy_n(data, size, slot_data_(slot));
}

bool Executor::rebind_read_only_slot(int slot, const double* data) {
  const Graph& g = graph();
  if (slot < 0 || static_cast<size_t>(slot) >= g.slots.size() ||
      slot == g.result_slot || data == nullptr || direct_)
    return false;
  if (program_->graph->written[(size_t)slot]) return false;
  run_->rebind_input(slot, data);
  return true;
}

void Executor::set_profile(bool on) {
  if (!direct_) run_->set_profile(on);
}

std::string Executor::profile_report() const {
  return direct_ ? std::string() : run_->profile_report();
}

int64_t Executor::storage_bytes() const {
  if (direct_)
    return (int64_t)(sizeof(double) * (direct_in_.size() + direct_out_.size() +
                                       direct_grad_.size()));
  return run_->storage_bytes();
}

int64_t Executor::program_bytes(const Graph& g) {
  return static_cast<int64_t>(g.ops.size()) *
         (static_cast<int64_t>(sizeof(Op)) +
          ir::GraphRunner::bytes_per_op(g.forward_only));
}

bool share_across_chains(const Executor& ex, int chains) {
  if (const char* forced = debug_env("STANLI_SHARE_WRITE_ARRAY"))
    return chains > 1 && forced[0] == '1';
  constexpr int64_t kCopyBudget = int64_t{1} << 30;
  return chains > 1 && ex.graph().forward_only &&
         (chains - 1) * ex.storage_bytes() >= kCopyBudget;
}

void Executor::run_forward_only() {
  run_forward_only(EvalState{nullptr, reduce_context_});
}

void Executor::run_forward_only(EvalState state) {
  reverse_ready_ = false;
  // These graphs cannot be reversed, but must retain their selected forward
  // arithmetic. Keep this distinct from log_prob<double>'s values_only mode.
  state.no_reverse = state.no_reverse || forward_only_;
  if (direct_) {
    const ParallelBlasScope parallel_blas(parallel_blas_);
    runner_->set_reduce_context(state.reduce);
    if (program_->wa_fn != ir::kNone)
      runner_->write_array(direct_params_(), direct_out_.data(), state.wa_rng);
    else
      direct_lp_ =
          runner_->forward_values(direct_params_(), direct_out_.data());
    return;
  }
  std::optional<ParallelBlasScope> parallel_blas;
  if (accelerated_ops_) parallel_blas.emplace(parallel_blas_);
  run_->run_forward(state);
}

double Executor::forward_value_only() {
  EvalState state{nullptr, reduce_context_};
  state.values_only = true;
  run_forward_only(state);
  if (direct_) return direct_lp_;
  assert(graph().slots[result_slot_].len == 1);
  return result_();
}

double Executor::forward() {
  if (direct_) {
    if (forward_only_)
      throw std::logic_error("a forward-only graph has no log density");
    reverse_ready_ = false;
    const ParallelBlasScope parallel_blas(parallel_blas_);
    runner_->set_reduce_context(reduce_context_);
    direct_lp_ = runner_->forward(direct_params_(), direct_out_.data());
    reverse_ready_ = true;
    return direct_lp_;
  }
  run_forward_only();
  assert(graph().slots[result_slot_].len == 1);
  reverse_ready_ = true;
  return result_();
}

double Executor::gradient(double* grad_out) {
  if (forward_only_)
    throw std::logic_error("a forward-only graph has no gradient");
  ++n_grad_evals_;
  EvalState state{nullptr, reduce_context_};
  state.unit_reverse_follows = true;
  // forward() and reverse(grad_out, 1) in one call: a failed forward
  // leaves the reverse gate closed, and the sweep consumes it.
  reverse_ready_ = false;
  if (direct_) {
    const ParallelBlasScope parallel_blas(parallel_blas_);
    runner_->set_reduce_context(reduce_context_);
    const double lp = runner_->forward(direct_params_(), direct_out_.data());
    double* grad = grad_out ? grad_out : direct_grad_.data();
    runner_->reverse(nullptr, 1.0, grad);
    direct_unwhiten_(grad);
    return lp;
  }
  std::optional<ParallelBlasScope> parallel_blas;
  if (accelerated_ops_) parallel_blas.emplace(parallel_blas_);
  return run_->run_gradient(state, grad_out);
}

void Executor::reverse(double* grad_out, double seed) {
  if (forward_only_)
    throw std::logic_error("a forward-only graph has no gradient");
  if (!reverse_ready_)
    throw std::logic_error("reverse requires a fresh forward");
  reverse_ready_ = false;
  if (direct_) {
    const ParallelBlasScope parallel_blas(parallel_blas_);
    double* grad = grad_out ? grad_out : direct_grad_.data();
    runner_->reverse(nullptr, seed, grad);
    direct_unwhiten_(grad);
    return;
  }
  std::optional<ParallelBlasScope> parallel_blas;
  if (accelerated_ops_) parallel_blas.emplace(parallel_blas_);
  run_->run_reverse(seed, grad_out, reduce_context_);
}

}  // namespace stanli
