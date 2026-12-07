// Shared helper: build and run a one-op graph, returning value + gradient.
#ifndef STANLI_TESTS_GRAPH_HELPERS_HPP
#define STANLI_TESTS_GRAPH_HELPERS_HPP

#include <stanli/graph.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_lower_mir.hpp>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace testutil {

// Slot fills for data and constant slots, applied after construction.
using Fills = std::vector<std::pair<int, std::vector<double>>>;

// Executes gradient at fixed params; returns {lp, grads...}. `fill_at(i)`
// picks the evaluation point and stays a per-file callable: a before/after
// pair is only a comparison if both halves run at the same point, and each
// pass test picks its own.
template <class FillAt>
inline std::vector<double> run_grad(Graph g, const Fills& fills,
                                    FillAt fill_at) {
  Executor ex(std::move(g));
  for (const auto& f : fills) {
    double* p = ex.value_ptr(f.first);
    for (size_t j = 0; j < f.second.size(); ++j) p[j] = f.second[j];
  }
  for (int64_t i = 0; i < ex.n_params(); ++i) ex.params_data()[i] = fill_at(i);
  std::vector<double> out(1 + (size_t)ex.n_params());
  out[0] = ex.gradient(out.data() + 1);
  // A second evaluation on the same executor must reproduce the first bit
  // for bit. A pass that lets per-evaluation writes reach a bind-time
  // buffer is correct on the first evaluation and wrong from the second,
  // and every other gate in the project evaluates once per process.
  std::vector<double> again(out.size());
  again[0] = ex.gradient(again.data() + 1);
  if (again != out) {
    std::fprintf(stderr, "run_grad: second evaluation diverged\n");
    std::abort();
  }
  return out;
}

// Chained ADD_N reduction, as lower.cpp's reduce_terms does.
inline void reduce_into_result(Graph& g, const std::vector<int>& terms) {
  int acc = terms[0];
  for (size_t k = 1; k < terms.size(); ++k) {
    const int s = g.add_slot(1, false);
    g.add_op(OP_ADD_N, {acc, terms[k]}, s);
    acc = s;
  }
  g.result_slot = acc;
}

struct RunResult {
  double value;
  std::vector<double> grad;
};

// One op, scalar output at result_slot. vals[i]/params[i] describe inputs.
// variant is the op's plan byte (densities: propto bit 0x80 and the
// per-argument activity mask in the low bits).
inline RunResult run_one_op(uint16_t opcode,
                            const std::vector<std::vector<double>>& vals,
                            const std::vector<bool>& params,
                            std::vector<int> idata = {}, uint8_t variant = 0) {
  Graph g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  const int lp = g.add_slot(1, false);
  Op op;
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

  Executor ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i) {
    double* p = ex.value_ptr(slots[i]);
    for (size_t j = 0; j < vals[i].size(); ++j) p[j] = vals[i][j];
  }
  RunResult r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  return r;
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
  Graph g;
  std::vector<int> slots;
  int64_t n_par = 0;
  for (size_t i = 0; i < vals.size(); ++i) {
    slots.push_back(g.add_slot((int64_t)vals[i].size(), params[i]));
    if (params[i]) n_par += (int64_t)vals[i].size();
  }
  const int out = g.add_slot(out_len, false);
  const int lp = g.add_slot(1, false);
  Op op;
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
    g.add_op(OP_ADD_N, {out}, lp);
  } else {
    g.add_op(OP_SUM_VEC, {out}, lp);
  }
  g.result_slot = lp;

  Executor ex(std::move(g));
  for (size_t i = 0; i < vals.size(); ++i) {
    double* p = ex.value_ptr(slots[i]);
    for (size_t j = 0; j < vals[i].size(); ++j) p[j] = vals[i][j];
  }
  RunResult r;
  r.grad.assign(n_par, 0.0);
  r.value = ex.gradient(r.grad.data());
  return r;
}

// An island payload built directly in StanLIR. Parameter k is a vector
// (or a scalar when its length is 1) of in_lens[k] values that reads all of
// op input k. `body` returns the program's results, which become the op's
// output in order.
inline std::shared_ptr<SlrIsland> make_island(
    const std::vector<int64_t>& in_lens,
    const std::function<std::vector<ir::ValueId>(
        ir::Builder&, const std::vector<ir::ValueId>&)>& body,
    bool gradient = true) {
  auto m = std::make_shared<ir::Module>();
  ir::Builder b(*m);
  const uint32_t fn = b.begin_function(ir::FunctionRole::LogProb);
  std::vector<ir::ValueId> params;
  std::vector<ir::LiveIn> ins;
  auto island = std::make_shared<SlrIsland>();
  for (size_t k = 0; k < in_lens.size(); ++k) {
    const int64_t n = in_lens[k];
    params.push_back(
        b.param(n == 1 ? ir::Type::scalar() : ir::Type::vec((int32_t)n)));
    ins.push_back(ir::LiveIn{"x" + std::to_string(k), n, true, true});
    island->ins.push_back(SlrIsland::Input{(int)k, 0, n});
  }
  const std::vector<ir::ValueId> results = body(b, params);
  b.set_results(results);
  std::vector<ir::LiveOut> outs;
  for (size_t r = 0; r < results.size(); ++r)
    outs.push_back(ir::LiveOut{"y" + std::to_string(r),
                               m->types[results[r].v].size(), false});
  auto program = ir::make_program(m, fn, gradient, false);
  program->kind = ir::ProgramKind::Island;
  program->ins = std::move(ins);
  program->outs = std::move(outs);
  island->program = std::move(program);
  return island;
}

}  // namespace testutil
}  // namespace stanli

#endif
