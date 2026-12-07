// OP_ISLAND: one op for a region that runs as a StanLIR program (island.hpp).
//
// The payload is immutable and shared by every executor of the model; each
// executor's op owns a StanLirRunner (in its KernelState), so the frame and
// the tape of one activation never meet another's. The forward records the
// tape, and the backward replays it once: graph ops are a DAG, so an island
// op never runs a second forward before its backward. Islands do not occur
// inside structured loop bodies (lower_structured_loop.cpp refuses them),
// the one place where an op runs more than once per sweep.
//
// The forward reads its inputs into a contiguous buffer before it runs, so
// the backward never reads the arena: the in-place pass may have licensed a
// later overwrite of an input buffer.
//
// The backward continues each input's adjoint from the value it already has
// (StanLirRunner::reverse_continue), so the contributions of the region add
// in the order in which CmdStan's vars would add them, after those of later
// ops. That is only valid when no two inputs share adjoint storage; when
// they do, the region's adjoint is added as one subtotal per input.
#include <stanli/graph.hpp>
#include <stanli/callback.hpp>
#include <stanli/island.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir_runner.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>

namespace stanli {
namespace {

struct IslandRun : KernelState {
  std::optional<ir::StanLirRunner> runner;
  std::vector<double> in;
  std::vector<double> out;
  std::vector<double> adj;
  // The program's input and output counts, summed once.
  int64_t n_in = 0, n_out = 0;
  bool ran_forward = false;

  ir::StanLirRunner& get(const SlrIsland& island) {
    if (!runner) {
      runner.emplace(island.program);
      n_in = island.program->n_inputs();
      n_out = island.program->n_outputs();
    }
    return *runner;
  }
};

const SlrIsland& payload(const void* udata) {
  return *static_cast<const SlrIsland*>(udata);
}

KernelState* island_state(const Op&, const Slot*) { return new IslandRun; }

void gather_inputs(const SlrIsland& island, const KernelCtx& ctx,
                   std::vector<double>& in) {
  int64_t total = 0;
  for (const auto& k : island.ins) total += k.len;
  in.resize((size_t)total);
  int64_t at = 0;
  for (const auto& k : island.ins) {
    const double* src = ctx.in[k.input].data + k.offset;
    std::copy(src, src + k.len, in.begin() + at);
    at += k.len;
  }
}

void island_fwd(KernelCtx& ctx) {
  const SlrIsland& island = payload(ctx.udata);
  const ir::StanLirProgram& program = *island.program;
  auto* run = static_cast<IslandRun*>(ctx.state);
  if (!run) throw std::logic_error("OP_ISLAND: no kernel state");
  ir::StanLirRunner& runner = run->get(island);
  gather_inputs(island, ctx, run->in);
  const int64_t n_out = run->n_out;
  double* out = ctx.out.data;
  run->ran_forward = false;
  double lp = 0.0;
  if (program.wa_fn != ir::kNone && program.ad.fwd_fn == ir::kNone) {
    run->out.resize((size_t)std::max<int64_t>(n_out, 1));
    runner.write_array(run->in.data(), run->out.data(),
                       ctx.eval_state ? ctx.eval_state->wa_rng : nullptr);
    std::copy(run->out.begin(), run->out.begin() + n_out, out);
  } else if (program.ad.fwd_fn == ir::kNone ||
             (ctx.eval_state &&
              (ctx.eval_state->values_only || ctx.eval_state->no_reverse))) {
    lp = runner.forward_values(run->in.data(), out);
  } else {
    lp = runner.forward(run->in.data(), out);
    run->ran_forward = true;
  }
  if (island.target_out) out[n_out] = lp;
}

// Whether two inputs that receive an adjoint share storage, so that the
// adjoint of one cannot be continued separately from the other's.
bool inputs_alias(const SlrIsland& island, const KernelCtx& ctx) {
  const auto span = [&](size_t k, uintptr_t* lo, uintptr_t* hi) {
    const SlrIsland::Input& in = island.ins[k];
    const Desc& d = ctx.in_adj[in.input];
    if (!d.data || in.len == 0) return false;
    *lo = reinterpret_cast<uintptr_t>(d.data + in.offset);
    *hi = *lo + (uintptr_t)in.len * sizeof(double);
    return true;
  };
  for (size_t i = 0; i < island.ins.size(); ++i) {
    uintptr_t ilo, ihi;
    if (!span(i, &ilo, &ihi)) continue;
    for (size_t j = 0; j < i; ++j) {
      uintptr_t jlo, jhi;
      if (span(j, &jlo, &jhi) && ilo < jhi && jlo < ihi) return true;
    }
  }
  return false;
}

void island_bwd(KernelCtx& ctx) {
  const SlrIsland& island = payload(ctx.udata);
  auto* run = static_cast<IslandRun*>(ctx.state);
  if (!run || !run->ran_forward) return;  // a value-only forward
  ir::StanLirRunner& runner = *run->runner;
  run->ran_forward = false;
  const int64_t n_out = run->n_out;
  const double* seeds = ctx.out_adj_vec.data;
  double scalar_seed[2] = {ctx.out_adj, 0.0};
  if (!seeds && n_out + (island.target_out ? 1 : 0) == 1) seeds = scalar_seed;
  const double lp_adj = island.target_out && seeds ? seeds[n_out] : 0.0;
  run->adj.assign((size_t)run->n_in, 0.0);
  const bool alias = inputs_alias(island, ctx);
  if (!alias) {
    int64_t at = 0;
    for (const auto& k : island.ins) {
      const Desc& d = ctx.in_adj[k.input];
      if (d.data)
        std::copy(d.data + k.offset, d.data + k.offset + k.len,
                  run->adj.begin() + at);
      at += k.len;
    }
    runner.reverse_continue(n_out ? seeds : nullptr, lp_adj, run->adj.data());
  } else {
    runner.reverse(n_out ? seeds : nullptr, lp_adj, run->adj.data());
  }
  int64_t at = 0;
  for (const auto& k : island.ins) {
    const Desc& d = ctx.in_adj[k.input];
    if (d.data) {
      double* dst = d.data + k.offset;
      for (int64_t i = 0; i < k.len; ++i) {
        if (alias)
          dst[i] += run->adj[(size_t)(at + i)];
        else
          dst[i] = run->adj[(size_t)(at + i)];
      }
    }
    at += k.len;
  }
}

}  // namespace

bool island_has_effect(const SlrIsland& island) {
  if (!island.program) return false;
  if (island.program->has_effect) return true;
  // A solver that the region calls may print or reject in its callback.
  for (const ir::KernelSite& site : island.program->module->sites)
    if (solver_callback_has_effect(site.opcode, site.udata.get())) return true;
  return false;
}

std::string describe_island(const SlrIsland& island) {
  std::ostringstream out;
  const ir::StanLirProgram& p = *island.program;
  out << "stanlir " << (p.ad.fwd_fn != ir::kNone ? "reverse" : "values") << ", "
      << p.ins.size() << " inputs (" << p.n_inputs() << " values), "
      << p.outs.size() << " outputs (" << p.n_outputs() << " values)"
      << (island.target_out ? " + target" : "")
      << (p.has_effect ? ", effects" : "") << "\n  live-ins:";
  for (size_t k = 0; k < p.ins.size() && k < island.ins.size(); ++k)
    out << " " << p.ins[k].name << "[in" << island.ins[k].input << "+"
        << island.ins[k].offset << " len " << island.ins[k].len
        << (p.ins[k].active ? "" : " data") << "]";
  out << "\n  live-outs:";
  for (const auto& o : p.outs) out << " " << o.name << "[len " << o.len << "]";
  out << "\n";
  return out.str();
}

void island_kernel_forward(KernelCtx& ctx) { island_fwd(ctx); }
void island_kernel_backward(KernelCtx& ctx) { island_bwd(ctx); }
KernelState* island_kernel_state(const Op& op, const Slot* slots) {
  return island_state(op, slots);
}

void register_island_kernel() {
  register_kernel(OP_ISLAND,
                  Kernel{island_fwd, island_bwd, nullptr, island_state});
}

}  // namespace stanli
