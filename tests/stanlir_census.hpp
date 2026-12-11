// What a whole-model StanLIR program (ModelProgram::program) calls.
//
// compile_model lowers MIR straight to one StanLIR program for log_prob and
// one for write_array. Tests that checked which
// kernels a model reached count the program's kernel sites instead: the
// distinct KernelSite of every CallKernel and Rng op that the program's
// entry function reaches (write_array's function, or the log density
// before autodiff).
#ifndef STANLI_TESTS_STANLIR_CENSUS_HPP
#define STANLI_TESTS_STANLIR_CENSUS_HPP

#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_runner.hpp>

#include <cstdint>
#include <set>
#include <vector>

namespace stanli {
namespace testutil {

inline void collect_ops(const ir::Module& m, ir::RegionId region,
                        std::set<uint32_t>& sites, std::vector<ir::Op>* ops) {
  for (ir::OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if (ops) ops->push_back(op);
    if (op.kind == ir::OpKind::CallKernel || op.kind == ir::OpKind::Rng)
      sites.insert(op.aux);
    for (uint16_t r = 0; r < op.n_regions; ++r)
      collect_ops(m, op.region_id(r), sites, ops);
  }
}

// The entry function: write_array's, else log_prob before autodiff, else
// the forward sweep.
inline uint32_t direct_entry(const ir::StanLirProgram& p) {
  if (p.wa_fn != ir::kNone) return p.wa_fn;
  if (p.plain_fn != ir::kNone) return p.plain_fn;
  return p.ad.fwdbwd_fn != ir::kNone ? p.ad.fwdbwd_fn : p.ad.fwd_fn;
}

// The kernel sites that the entry function of g.s program reaches.
inline std::vector<const ir::KernelSite*> direct_sites(const ModelProgram& g) {
  std::vector<const ir::KernelSite*> out;
  if (!g.program || !g.program->module) return out;
  const ir::Module& m = *g.program->module;
  const uint32_t fn = direct_entry(*g.program);
  if (fn == ir::kNone) return out;
  std::set<uint32_t> sites;
  collect_ops(m, m.functions[fn].body, sites, nullptr);
  for (uint32_t s : sites) out.push_back(&m.sites[s]);
  return out;
}

// The ops that the entry function reaches, nested regions included.
inline std::vector<ir::Op> direct_ops(const ModelProgram& g) {
  std::vector<ir::Op> ops;
  if (!g.program || !g.program->module) return ops;
  const ir::Module& m = *g.program->module;
  const uint32_t fn = direct_entry(*g.program);
  if (fn == ir::kNone) return ops;
  std::set<uint32_t> sites;
  collect_ops(m, m.functions[fn].body, sites, &ops);
  return ops;
}

// Reduce ops of `op` (Sum, Min, Max, ...) with the grouping `grouping`
// (Op::law), or any grouping when it is negative. Matches both pre-Core
// OpKind::Reduce and post-Core CallKernel sites emitted by lower_to_core.
inline int count_direct_reductions(const ModelProgram& g, ir::ReduceOp op,
                                   int grouping = -1) {
  if (!g.program || !g.program->module) return 0;
  const ir::Module& m = *g.program->module;
  int n = 0;
  for (const ir::Op& o : direct_ops(g)) {
    if (o.kind == ir::OpKind::Reduce) {
      n += o.sub == (uint16_t)op && (grouping < 0 || o.law == grouping);
      continue;
    }
    if (o.kind == ir::OpKind::CallKernel &&
        o.sub == (uint16_t)ir::KernelCall::Forward && o.aux < m.sites.size()) {
      const ir::KernelSite& s = m.sites[o.aux];
      int site_op = -1, site_law = -1;
      if (s.forward == &ir::reduce_short_lse_fwd_kernel) {
        site_op = (int)ir::ReduceOp::LogSumExp;
        site_law = 0;
      } else if (s.forward == &ir::reduce_plain_sum_fwd_kernel) {
        site_op = (int)ir::ReduceOp::Sum;
        site_law = 0;
      } else if (s.forward == &ir::reduce_plain_max_fwd_kernel) {
        site_op = (int)ir::ReduceOp::Max;
        site_law = 0;
      } else if (s.forward == &ir::reduce_plain_min_fwd_kernel) {
        site_op = (int)ir::ReduceOp::Min;
        site_law = 0;
      } else if (s.forward == &ir::reduce_generic_fwd_kernel &&
                 s.idata.size() >= 2) {
        site_op = s.idata[0];
        site_law = s.idata[1];
      }
      if (site_op == (int)op && (grouping < 0 || site_law == grouping)) ++n;
    }
  }
  return n;
}

// Ops of `kind`.
inline int count_direct_ops(const ModelProgram& g, ir::OpKind kind) {
  int n = 0;
  for (const ir::Op& o : direct_ops(g)) n += o.kind == kind;
  return n;
}

// Extract and Insert ops with an index that is a runtime value rather than
// a constant.
inline int count_dynamic_indexing(const ModelProgram& g) {
  if (!g.program || !g.program->module) return 0;
  const ir::Module& m = *g.program->module;
  std::vector<ir::OpId> def(m.types.size());
  for (uint32_t oi = 0; oi < m.num_ops(); ++oi) {
    const ir::OpId id{oi};
    const ir::Op op = m.op(id);
    for (uint16_t k = 0; k < op.n_out; ++k) {
      const ir::ValueId v = m.out(op, k);
      if (v.valid() && v.v < def.size()) def[v.v] = id;
    }
  }
  int n = 0;
  for (const ir::Op& o : direct_ops(g)) {
    if (o.kind != ir::OpKind::Extract && o.kind != ir::OpKind::Insert) continue;
    // Extract (x, i..); Insert (x, i.., v).
    const int last = o.kind == ir::OpKind::Insert ? o.n_in - 1 : o.n_in;
    for (int k = 1; k < last; ++k) {
      const ir::ValueId i = m.in(o, k);
      const ir::OpId d = i.valid() && i.v < def.size() ? def[i.v] : ir::OpId{};
      if (!d.valid() || m.op(d).kind != ir::OpKind::Const) {
        ++n;
        break;
      }
    }
  }
  return n;
}

// Calls of `opcode` (CallKernel and Rng ops) that the entry function
// reaches: {outside every loop, inside a For or While}. A call inside a loop
// runs once per trip.
inline void count_calls_in(const ir::Module& m, ir::RegionId region,
                           uint16_t opcode, bool in_loop, int* outside,
                           int* inside) {
  for (ir::OpId oi : m.region(region).ops) {
    const ir::Op op = m.op(oi);
    if ((op.kind == ir::OpKind::CallKernel || op.kind == ir::OpKind::Rng) &&
        m.sites[op.aux].opcode == opcode)
      ++*(in_loop ? inside : outside);
    const bool loop =
        in_loop || op.kind == ir::OpKind::For || op.kind == ir::OpKind::While;
    for (uint16_t r = 0; r < op.n_regions; ++r)
      count_calls_in(m, op.region_id(r), opcode, loop, outside, inside);
  }
}

struct CallCount {
  int outside = 0;
  int inside = 0;
};

inline CallCount count_direct_calls(const ModelProgram& g, uint16_t opcode) {
  CallCount c;
  if (!g.program || !g.program->module) return c;
  const ir::Module& m = *g.program->module;
  const uint32_t fn = direct_entry(*g.program);
  if (fn == ir::kNone) return c;
  count_calls_in(m, m.functions[fn].body, opcode, false, &c.outside, &c.inside);
  return c;
}

// Sites that call `opcode`, of `variant` when it is not negative.
inline int count_direct_sites(const ModelProgram& g, uint16_t opcode,
                              int variant = -1) {
  int n = 0;
  for (const ir::KernelSite* s : direct_sites(g))
    n += s->opcode == opcode && (variant < 0 || s->variant == variant);
  return n;
}

}  // namespace testutil
}  // namespace stanli

#endif
