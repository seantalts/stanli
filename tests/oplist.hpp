// A test-only list of kernel calls over flat slots, run through StanLIR.
//
// Kernel tests describe a computation as slots (flat double buffers) and
// kernel ops between them (OpListSlot and OpListOp below), set the data slots,
// and take a gradient. OpList holds that description. lower_oplist turns it
// into a whole-model StanLIR program in the shape that compile_model
// produces: one input with the parameter slots in slot order, every op a
// CallKernel bound with bind_kernel_site, data slots as constants, the
// result slot added to the target, and every op output as a program output.
// A stdlib density's call is then inlined, as in every compiled model.
// OpListRunner runs it with the shipped Executor, so a test exercises the
// same kernel binding, AD and runner as a compiled model.
#ifndef STANLI_TESTS_OPLIST_HPP
#define STANLI_TESTS_OPLIST_HPP

#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {

void ensure_kernels_registered();  // kernel_registry.cpp

// A flat value of a test graph: the parameter vector's slots (is_param),
// in declaration order, or a data or intermediate buffer.
struct OpListSlot {
  int64_t len = 0;
  bool is_param = false;
};

// A kernel call between slots of a test graph.
struct OpListOp {
  uint16_t opcode = 0;
  uint8_t variant = 0;
  int out = -1;
  int out2 = -1;  // optional second output (e.g. constrain jacobian term)
  int in[6] = {-1, -1, -1, -1, -1, -1};
  int n_in = 0;
  const int* idata = nullptr;
  int64_t n_idata = 0;
  const void* udata = nullptr;
  // KernelSite::dyn_capacity, dyn_extent_in and dyn_lengths.
  int64_t dyn_capacity = 0;
  int8_t dyn_extent_in = -1;
  uint8_t dyn_lengths = 0;
  uint8_t unit_seed = 0;
};

// Test-only ops that lower_oplist builds from StanLIR ops instead of a
// kernel call. Their numbers lie above every Opcode.
// A scalar: the sum of the scalar inputs, added in input order.
constexpr uint16_t OPLIST_ADD = 0xF000;
// A scalar: in[0][idata[0]], 0-based.
constexpr uint16_t OPLIST_INDEX = 0xF001;
// A copy of in[0] with element idata[0] (0-based) set to the scalar in[1].
constexpr uint16_t OPLIST_SET_INDEX = 0xF002;
// in[0] followed by in[1].
constexpr uint16_t OPLIST_CONCAT = 0xF003;
static_assert((uint16_t)OP_COUNT_ < OPLIST_ADD,
              "OpList's own ops collide with Opcode");

// The KernelShape of `op`, reading input and output lengths from `slots`.
inline KernelShape op_shape(const OpListOp& op, const OpListSlot* slots) {
  KernelShape shape;
  shape.opcode = op.opcode;
  shape.variant = op.variant;
  shape.unit_seed = op.unit_seed;
  shape.n_in = op.n_in;
  for (int k = 0; k < op.n_in; ++k) shape.in_len[k] = slots[op.in[k]].len;
  if (op.out >= 0) shape.out_len = slots[op.out].len;
  shape.idata = op.idata;
  shape.n_idata = op.n_idata;
  shape.udata = op.udata;
  return shape;
}

struct OpList {
  std::vector<OpListSlot> slots;
  std::vector<OpListOp> ops;
  // Owners of OpListOp::idata and OpListOp::udata.
  std::vector<std::vector<int>> idata_pool;
  std::vector<std::shared_ptr<void>> udata_pool;
  int result_slot = -1;
  // Per op index: the inputs that may receive an adjoint, intersected with
  // the inputs that depend on a parameter. A pass that rewires a call can
  // restrict them (pass_eigen_share's reader takes A's adjoint only).
  std::map<int, uint8_t> adjoint_masks;

  OpList() = default;
  OpList(OpList&&) = default;
  OpList& operator=(OpList&&) = default;
  // A copy owns its own immediates: each OpListOp::idata that points into the
  // source's pool points into the copy's.
  OpList(const OpList& src)
      : slots(src.slots),
        ops(src.ops),
        idata_pool(src.idata_pool),
        udata_pool(src.udata_pool),
        result_slot(src.result_slot),
        adjoint_masks(src.adjoint_masks) {
    for (OpListOp& op : ops) {
      if (op.idata == nullptr) continue;
      for (size_t k = 0; k < src.idata_pool.size(); ++k) {
        const std::vector<int>& from = src.idata_pool[k];
        if (from.empty() || op.idata < from.data() ||
            op.idata >= from.data() + from.size())
          continue;
        op.idata = idata_pool[k].data() + (op.idata - from.data());
        break;
      }
    }
  }
  OpList& operator=(const OpList& src) {
    if (this != &src) *this = OpList(src);
    return *this;
  }

  int add_slot(int64_t len, bool is_param) {
    OpListSlot s;
    s.len = len;
    s.is_param = is_param;
    slots.push_back(s);
    return (int)slots.size() - 1;
  }
  int add_op(uint16_t opcode, std::initializer_list<int> ins, int out,
             std::vector<int> idata = {}) {
    OpListOp op;
    op.opcode = opcode;
    op.out = out;
    op.n_in = 0;
    for (int s : ins) op.in[op.n_in++] = s;
    if (!idata.empty()) {
      idata_pool.push_back(std::move(idata));
      op.idata = idata_pool.back().data();
      op.n_idata = (int64_t)idata_pool.back().size();
    }
    ops.push_back(op);
    return (int)ops.size() - 1;
  }
};

// Where each OpList slot lives once the list is lowered.
struct OpListLayout {
  enum class Kind { Param, Data, Output };
  std::vector<Kind> kind;
  // Param: offset in the parameter vector. Output: the ModelProgram slot.
  std::vector<int64_t> at;
};

inline OpListLayout oplist_layout(const OpList& g) {
  OpListLayout l;
  l.kind.assign(g.slots.size(), OpListLayout::Kind::Data);
  l.at.assign(g.slots.size(), -1);
  int64_t n_par = 0;
  for (size_t s = 0; s < g.slots.size(); ++s)
    if (g.slots[s].is_param) {
      l.kind[s] = OpListLayout::Kind::Param;
      l.at[s] = n_par;
      n_par += g.slots[s].len;
    }
  int next = 1;
  auto mark = [&](int s) {
    if (s < 0 || l.kind[(size_t)s] != OpListLayout::Kind::Data) return;
    l.kind[(size_t)s] = OpListLayout::Kind::Output;
    l.at[(size_t)s] = next++;
  };
  for (const OpListOp& op : g.ops) {
    mark(op.out);
    mark(op.out2);
  }
  return l;
}

// `data[s]` holds data slot s's values (empty: zeros).
inline ModelProgram lower_oplist(const OpList& g,
                                 const std::vector<std::vector<double>>& data,
                                 bool gradient = true) {
  ensure_kernels_registered();
  const OpListLayout l = oplist_layout(g);
  auto m = std::make_shared<ir::Module>();
  ir::Builder b(*m);
  const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
  int64_t n_par = 0;
  for (const OpListSlot& s : g.slots)
    if (s.is_param) n_par += s.len;
  std::vector<ir::ValueId> value(g.slots.size(), ir::ValueId{ir::kNone});
  std::vector<bool> active(g.slots.size(), false);
  auto type_of = [](int64_t len) {
    return len == 1 ? ir::Type::scalar() : ir::Type::vec((int32_t)len);
  };
  ir::ValueId q{ir::kNone};
  if (n_par > 0) q = b.param(type_of(n_par), true, true);
  for (size_t s = 0; s < g.slots.size(); ++s) {
    const int64_t len = g.slots[s].len;
    if (l.kind[s] == OpListLayout::Kind::Param && len == 0) {
      // An empty container is a constant, as the lowering materializes one.
      value[s] = b.constant_vec({});
    } else if (l.kind[s] == OpListLayout::Kind::Param) {
      active[s] = true;
      if (len == n_par) {
        value[s] = q;
      } else {
        std::vector<int32_t> idx;
        for (int64_t k = 0; k < len; ++k) idx.push_back((int32_t)(l.at[s] + k));
        value[s] = b.gather(q, b.constant_ivec(idx));
        if (len == 1) value[s] = b.reshape(value[s], ir::Type::scalar());
      }
    } else if (l.kind[s] == OpListLayout::Kind::Data) {
      std::vector<double> v = s < data.size() ? data[s] : std::vector<double>{};
      v.resize((size_t)len, 0.0);
      value[s] = b.constant_vec(v);
    }
  }
  for (const OpListOp& op : g.ops) {
    std::vector<ir::ValueId> ins;
    std::vector<int64_t> lens;
    uint8_t mask = 0;
    bool any = false;
    for (int j = 0; j < op.n_in; ++j) {
      const int s = op.in[j];
      if (value[(size_t)s].v == ir::kNone)
        throw std::logic_error(
            "oplist: op " + std::to_string(&op - g.ops.data()) +
            " reads slot " + std::to_string(s) + ", which has no value");
      ins.push_back(value[(size_t)s]);
      lens.push_back(g.slots[(size_t)s].len);
      if (active[(size_t)s]) {
        mask |= (uint8_t)(1u << j);
        any = true;
      }
    }
    if (op.opcode >= OPLIST_ADD) {
      const int64_t out_len = g.slots[(size_t)op.out].len;
      ir::ValueId y{ir::kNone};
      switch (op.opcode) {
        case OPLIST_ADD:
          y = b.copy(ins.at(0));
          for (size_t j = 1; j < ins.size(); ++j)
            y = b.binary(ir::BinaryOp::Add, y, ins[j]);
          break;
        case OPLIST_INDEX:
          y = m->type(ins.at(0)).rank == 0
                  ? b.copy(ins[0])
                  : b.extract(ins[0], {b.constant_i32(op.idata[0])});
          break;
        case OPLIST_SET_INDEX:
          y = b.insert(ins.at(0), {b.constant_i32(op.idata[0])},
                       m->type(ins.at(1)).rank == 0
                           ? ins[1]
                           : b.reshape(ins[1], ir::Type::scalar()));
          break;
        case OPLIST_CONCAT:
          y = b.concat({ins.at(0), ins.at(1)});
          break;
        default:
          throw std::logic_error("oplist: unknown native op " +
                                 std::to_string(op.opcode));
      }
      if (m->type(y).rank != 0 && out_len == 1)
        y = b.reshape(y, ir::Type::scalar());
      value[(size_t)op.out] = y;
      active[(size_t)op.out] = any;
      continue;
    }
    std::vector<int32_t> idata(op.idata, op.idata + op.n_idata);
    std::shared_ptr<const void> udata;
    for (const auto& p : g.udata_pool)
      if (p.get() == op.udata) udata = p;
    if (op.udata && !udata)
      udata = std::shared_ptr<const void>(op.udata, [](const void*) {});
    ir::KernelSite site;
    if (!ir::bind_kernel_site(op.opcode, op.variant, lens,
                              g.slots[(size_t)op.out].len, std::move(idata),
                              std::move(udata), &site))
      throw std::logic_error("oplist: no kernel for opcode " +
                             std::to_string(op.opcode));
    const auto restricted = g.adjoint_masks.find((int)(&op - g.ops.data()));
    if (restricted != g.adjoint_masks.end()) mask &= restricted->second;
    site.adjoint_mask = mask;
    site.unit_seed = op.unit_seed != 0;
    // bind_kernel_site sized the scratch for an unmarked op; a kernel may
    // need more for the forward gradient that a unit seed allows.
    if (site.unit_seed) {
      const Kernel* k = find_kernel(op.opcode);
      if (k && k->scratch_size)
        site.scratch_len = k->scratch_size(op_shape(op, g.slots.data()));
    }
    site.dyn_lengths = op.dyn_lengths;
    site.dyn_extent_in = op.dyn_extent_in;
    site.dyn_capacity = op.dyn_capacity;
    std::vector<ir::Type> outs{type_of(g.slots[(size_t)op.out].len)};
    if (op.out2 >= 0) outs.push_back(type_of(g.slots[(size_t)op.out2].len));
    const std::vector<ir::ValueId> ys =
        b.call_kernel(b.add_site(std::move(site)), ins, outs);
    value[(size_t)op.out] = ys[0];
    active[(size_t)op.out] = any;
    if (op.out2 >= 0) {
      value[(size_t)op.out2] = ys[1];
      active[(size_t)op.out2] = any;
    }
  }
  if (g.result_slot >= 0) b.target_add(value[(size_t)g.result_slot]);
  ModelProgram mp;
  mp.add_slot(n_par);
  std::vector<ir::ValueId> results;
  std::vector<ir::LiveOut> outs;
  // Outputs in the order that oplist_layout numbered them.
  std::vector<size_t> by_at;
  for (size_t s = 0; s < g.slots.size(); ++s)
    if (l.kind[s] == OpListLayout::Kind::Output) by_at.push_back(s);
  std::sort(by_at.begin(), by_at.end(),
            [&](size_t a, size_t b) { return l.at[a] < l.at[b]; });
  for (size_t s : by_at) {
    const int64_t len = g.slots[s].len;
    mp.add_slot(len);
    results.push_back(value[s]);
    outs.push_back(ir::LiveOut{"s" + std::to_string(s), len, false});
  }
  b.set_results(results);
  // A stdlib density has no kernel: its calls become StanLIR here, as every
  // compiled model's do.
  ir::pass_inline_stdlib_densities(*m, fn, ir::PassOptions{});
  auto p = ir::make_program(m, fn, gradient, false);
  p->kind = ir::ProgramKind::Function;
  if (n_par > 0) p->ins = {ir::LiveIn{"params", n_par, true, true}};
  p->outs = std::move(outs);
  p->has_target = g.result_slot >= 0;
  mp.program = std::move(p);
  mp.forward_only = !gradient;
  return mp;
}

// Runs an OpList with the shipped Executor. Data slots written through
// value_ptr take effect at the next evaluation, which lowers the list again
// with the new values.
class OpListRunner {
 public:
  explicit OpListRunner(OpList g)
      : g_(std::move(g)), layout_(oplist_layout(g_)) {
    int64_t n_par = 0;
    for (const OpListSlot& s : g_.slots)
      if (s.is_param) n_par += s.len;
    params_.assign((size_t)n_par, 0.0);
    data_.resize(g_.slots.size());
    for (size_t s = 0; s < g_.slots.size(); ++s)
      if (layout_.kind[s] == OpListLayout::Kind::Data)
        data_[s].assign((size_t)g_.slots[s].len, 0.0);
  }

  const OpList& list() const { return g_; }
  int64_t n_params() const { return (int64_t)params_.size(); }
  double* params_data() { return params_.data(); }
  double* param_ptr(int slot) { return value_ptr(slot); }
  double* value_ptr(int slot) {
    switch (layout_.kind[(size_t)slot]) {
      case OpListLayout::Kind::Param:
        return params_.data() + layout_.at[(size_t)slot];
      case OpListLayout::Kind::Data:
        return data_[(size_t)slot].data();
      case OpListLayout::Kind::Output:
        return executor().value_ptr((int)layout_.at[(size_t)slot]);
    }
    return nullptr;
  }
  void set_values(int slot, const double* v, size_t n) {
    double* p = value_ptr(slot);
    for (size_t k = 0; k < n; ++k) p[k] = v[k];
  }

  // The Executor for the current data, with the current parameters.
  Executor& executor() {
    if (!ex_ || !same_bits(lowered_data_, data_)) {
      ex_ = std::make_unique<Executor>(lower_oplist(g_, data_));
      lowered_data_ = data_;
    }
    for (size_t k = 0; k < params_.size(); ++k)
      ex_->params_data()[k] = params_[k];
    return *ex_;
  }
  const ir::StanLirProgram& program() { return executor().program(); }

  // Each evaluation returns the result slot's own value, as the list
  // computes it. The target that the program adds it to starts at +0, so
  // the target alone would turn a -0 result into +0.
  double forward() {
    executor().forward();
    return result_();
  }
  double forward_value_only() {
    executor().forward_value_only();
    return result_();
  }
  double gradient(double* grad_out) {
    executor().gradient(grad_out);
    return result_();
  }
  void reverse(double* grad_out, double seed) { ex_->reverse(grad_out, seed); }

 private:
  // Bitwise, so that a NaN in the data compares equal to itself.
  static bool same_bits(const std::vector<std::vector<double>>& a,
                        const std::vector<std::vector<double>>& b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k)
      if (a[k].size() != b[k].size() ||
          (!a[k].empty() && std::memcmp(a[k].data(), b[k].data(),
                                        a[k].size() * sizeof(double)) != 0))
        return false;
    return true;
  }

  double result_() {
    const int r = g_.result_slot;
    if (r < 0) return 0.0;
    switch (layout_.kind[(size_t)r]) {
      case OpListLayout::Kind::Param:
        return params_[(size_t)layout_.at[(size_t)r]];
      case OpListLayout::Kind::Data:
        return data_[(size_t)r].empty() ? 0.0 : data_[(size_t)r][0];
      case OpListLayout::Kind::Output:
        return ex_->value_ptr((int)layout_.at[(size_t)r])[0];
    }
    return 0.0;
  }

  OpList g_;
  OpListLayout layout_;
  std::vector<double> params_;
  std::vector<std::vector<double>> data_, lowered_data_;
  std::unique_ptr<Executor> ex_;
};

namespace testutil {

// Fills for data and constant slots, applied after construction.
using Fills = std::vector<std::pair<int, std::vector<double>>>;

// Executes gradient at fixed params; returns {lp, grads...}. `fill_at(i)`
// picks the evaluation point.
template <class FillAt>
inline std::vector<double> run_grad(OpList g, const Fills& fills,
                                    FillAt fill_at) {
  OpListRunner ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> out(1 + (size_t)ex.n_params());
  out[0] = ex.gradient(out.data() + 1);
  // A second evaluation on the same runner must reproduce the first bit
  // for bit.
  std::vector<double> again(out.size());
  again[0] = ex.gradient(again.data() + 1);
  if (again != out) {
    std::fprintf(stderr, "run_grad: second evaluation diverged\n");
    std::abort();
  }
  return out;
}

// Chained ADD_N reduction.
inline void reduce_into_result(OpList& g, const std::vector<int>& terms) {
  int acc = terms[0];
  for (size_t k = 1; k < terms.size(); ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(OPLIST_ADD, {acc, terms[k]}, s);
    acc = s;
  }
  g.result_slot = acc;
}

struct RunResult {
  double value;
  std::vector<double> grad;
};

inline RunResult run_list(OpList g, const std::vector<int>& slots,
                          const std::vector<std::vector<double>>& vals,
                          int64_t n_par) {
  OpListRunner ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i) {
    double* p = ex.value_ptr(slots[i]);
    for (size_t j = 0; j < vals[i].size(); ++j) p[j] = vals[i][j];
  }
  RunResult r;
  r.grad.assign((size_t)n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  return r;
}

// One op, scalar output at result_slot. vals[i]/params[i] describe inputs.
// variant is the op's plan byte (densities: propto bit 0x80 and the
// per-argument activity mask in the low bits).
inline RunResult run_one_op(uint16_t opcode,
                            const std::vector<std::vector<double>>& vals,
                            const std::vector<bool>& params,
                            std::vector<int> idata = {}, uint8_t variant = 0) {
  OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  const int lp = g.add_slot(1, false);
  OpListOp op;
  op.opcode = opcode;
  op.out = lp;
  op.n_in = 0;
  op.variant = variant;
  for (int s : slots) op.in[op.n_in++] = s;
  if (!idata.empty()) {
    g.idata_pool.push_back(std::move(idata));
    op.idata = g.idata_pool.back().data();
    op.n_idata = (int64_t)g.idata_pool.back().size();
  }
  g.ops.push_back(op);
  g.result_slot = lp;
  return run_list(std::move(g), slots, vals, n_par);
}

// The density variant that marks exactly the parameter inputs active.
inline uint8_t density_activity(const std::vector<bool>& params,
                                bool propto = false) {
  uint8_t active = 0;
  for (size_t k = 0; k < params.size(); ++k)
    if (params[k]) active |= (uint8_t)(1u << k);
  return DensityMode{active, false, propto}.byte();
}

inline RunResult run_density(uint16_t opcode,
                             const std::vector<std::vector<double>>& vals,
                             const std::vector<bool>& params,
                             std::vector<int> idata = {}) {
  return run_one_op(opcode, vals, params, std::move(idata),
                    density_activity(params));
}

// One elementwise op feeding OP_SUM_VEC so vector outputs reduce to a scalar
// lp (sum), matching a var reference of sum(f(args)).
inline RunResult run_op_sum(uint16_t opcode, int64_t out_len,
                            const std::vector<std::vector<double>>& vals,
                            const std::vector<bool>& params,
                            std::vector<int> idata = {}, uint8_t variant = 0) {
  OpList g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  const int out = g.add_slot(out_len, false);
  const int lp = g.add_slot(1, false);
  OpListOp op;
  op.opcode = opcode;
  op.variant = variant;
  op.out = out;
  op.n_in = 0;
  for (int s : slots) op.in[op.n_in++] = s;
  if (!idata.empty()) {
    g.idata_pool.push_back(std::move(idata));
    op.idata = g.idata_pool.back().data();
    op.n_idata = (int64_t)g.idata_pool.back().size();
  }
  g.ops.push_back(op);
  if (out_len == 1) {
    g.add_op(OPLIST_ADD, {out}, lp);
  } else {
    g.add_op(OP_SUM_VEC, {out}, lp);
  }
  g.result_slot = lp;
  return run_list(std::move(g), slots, vals, n_par);
}

}  // namespace testutil
}  // namespace stanli

#endif
