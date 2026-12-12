// Print a model's execution manifest (execution_report.hpp) as JSON: which
// engine runs each part of log_prob and write_array, and which parts ran in
// the MIR interpreter while the model compiled.
//
//   execution_manifest model.mir data.json [--forbid-mir] [--execution-report]
//   execution_manifest model.mir data.json --program [--messages]
//                      [--cse-regroup]
//
// --forbid-mir refuses to construct the MIR interpreter at all;
// --execution-report also emits the compiler's own manifest, from a scope
// nested inside this one. --program prints the prepared log_prob and
// write_array programs as text instead: every op of every function with its
// operands and value types, every kernel site with its immediates, and the
// constants. Two builds that prepare the same programs print the same text,
// which is what tools/bench_select.py compares. --cse-regroup prepares them
// with CompileOptions::cse_regroup, as tools/stdlib_emit/gen_stdlib.py does.
#include <stanli/compile.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_model_runner.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <unordered_map>
#include <unordered_set>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

static std::string slurp(const char* p) {
  std::ifstream f(p);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

namespace {

std::string bits(double v) {
  uint64_t b;
  std::memcpy(&b, &v, sizeof b);
  char buf[24];
  std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)b);
  return buf;
}

std::string type_text(const stanli::ir::Type& t) {
  std::ostringstream o;
  o << "e" << (int)t.elem << "r" << (int)t.rank << "l" << (int)t.layout << "f"
    << (int)t.flags << "s" << (int)t.size_class;
  for (int k = 0; k < t.rank; ++k) o << (k ? "x" : "[") << t.dims[(size_t)k];
  if (t.rank) o << "]";
  return o.str();
}

// OpKind's names, in enum order.
constexpr const char* kOpKindNames[] = {
    "Const",        "Arg",         "Unary",       "Binary",      "Ternary",
    "Cmp",          "Select",      "Cast",        "Extract",     "Insert",
    "Gather",       "ScatterAdd",  "Broadcast",   "Reshape",     "Concat",
    "Reduce",       "CallKernel",  "For",         "While",       "If",
    "Yield",        "TargetAdd",   "Reject",      "FatalError",  "Print",
    "Rng",          "TapePushF64", "TapePopF64",  "TapePushBit", "TapePopBit",
    "TapePushTrip", "TapePopTrip", "TapeReadF64", "TapeReadBit", "TapeReadTrip",
    "AdjAccum",     "AdjZero",     "AdjRead",     "Copy",        "CheckIndex",
    "DotRun"};
static_assert(std::size(kOpKindNames) == (size_t)stanli::ir::OpKind::Count_,
              "kOpKindNames must name every OpKind");

void print_region(std::ostringstream& o, const stanli::ir::Module& m,
                  stanli::ir::RegionId region, int depth) {
  using namespace stanli::ir;
  const std::string pad((size_t)depth * 2, ' ');
  const Region& r = m.region(region);
  o << pad << "region " << region.v << " args";
  for (ValueId a : r.args) o << " %" << a.v << ":" << type_text(m.type(a));
  o << "\n";
  for (OpId oi : r.ops) {
    const Op op = m.op(oi);
    o << pad << " ";
    for (uint16_t k = 0; k < op.n_out; ++k) {
      const ValueId v = m.out(op, k);
      o << " %" << v.v << ":" << type_text(m.type(v));
    }
    o << " = " << kOpKindNames[(size_t)op.kind] << "." << op.sub
      << " law=" << (int)op.law << " flags=" << (int)op.flags
      << " aux=" << op.aux;
    if (op.kind == OpKind::CallKernel || op.kind == OpKind::Rng)
      o << " (" << stanli::opcode_name(m.sites[op.aux].opcode) << ")";
    for (uint16_t k = 0; k < op.n_in; ++k) o << " %" << m.in(op, k).v;
    o << "\n";
    for (uint16_t k = 0; k < op.n_regions; ++k)
      print_region(o, m, op.region_id(k), depth + 2);
  }
}

// With --messages, each message of the log density program as a line:
// "message K error=E integer=0,1,... chunks=<JSON strings>" for a template,
// "message K text=<JSON string>" for plain text.
bool g_messages = false;
bool g_adj_cells = false;

std::string json_string(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\')
      o += '\\', o += c;
    else if (c == '\n')
      o += "\\n";
    else
      o += c;
  }
  return o + "\"";
}

std::string program_text(const char* name, const stanli::ModelProgram& mp) {
  using namespace stanli::ir;
  std::ostringstream o;
  o << "program " << name << " forward_only=" << mp.forward_only
    << " parallel_blas=" << mp.parallel_blas << " slots";
  for (int64_t n : mp.slot_lens) o << " " << n;
  o << "\n";
  if (!mp.program || !mp.program->module) return o.str() + "none\n";
  const StanLirProgram& p = *mp.program;
  const Module& m = *p.module;
  o << "kind=" << (int)p.kind << " plain=" << p.plain_fn << " wa=" << p.wa_fn
    << " fwd=" << p.ad.fwd_fn << " bwd=" << p.ad.bwd_fn
    << " fwdbwd=" << p.ad.fwdbwd_fn << " target=" << p.has_target
    << " effect=" << p.has_effect << "\n";
  for (const LiveIn& in : p.ins)
    o << "in " << in.name << " " << in.len << " " << in.active << " "
      << in.static_var << "\n";
  for (const LiveOut& out : p.outs)
    o << "out " << out.name << " " << out.len << " " << out.is_int << "\n";
  for (size_t f = 0; f < m.functions.size(); ++f) {
    const Function& fn = m.functions[f];
    o << "function " << f << " role=" << (int)fn.role << " params";
    for (ValueId v : fn.params) o << " %" << v.v;
    o << " results";
    for (ValueId v : fn.results) o << " %" << v.v;
    o << "\n";
    if (g_adj_cells && fn.n_adj_cells > 0) {
      o << "adj_cells n=" << fn.n_adj_cells;
      for (size_t v = 0; v < fn.val_to_adj_cell.size(); ++v)
        if (fn.val_to_adj_cell[v] != kNone)
          o << " " << v << ":" << fn.val_to_adj_cell[v];
      o << "\n";
      if (!fn.comp_cell.empty()) {
        o << "comp_cells";
        for (size_t c = 0; c < fn.comp_cell.size(); ++c)
          if (fn.comp_cell[c] != kNone) o << " " << c << ":" << fn.comp_cell[c];
        o << "\n";
      }
    }
    if (fn.body.valid()) print_region(o, m, fn.body, 1);
  }
  for (size_t k = 0; k < m.sites.size(); ++k) {
    const KernelSite& site = m.sites[k];
    o << "site " << k << " " << stanli::opcode_name(site.opcode)
      << " variant=" << (int)site.variant << " mask=" << (int)site.adjoint_mask
      << " unit=" << site.unit_seed << " udata=" << (site.udata != nullptr)
      << " in";
    for (int j = 0; j < site.n_in; ++j) o << " " << site.in_len[(size_t)j];
    o << " out " << site.out_len << " idata";
    for (int32_t v : site.idata) o << " " << v;
    o << "\n";
  }
  o << "pool";
  for (double v : m.pool) o << " " << bits(v);
  o << "\nidata";
  for (int32_t v : m.idata) o << " " << v;
  // The data pool holds the model's data; its size and a hash are enough to
  // show a change.
  uint64_t h = 1469598103934665603ull;
  for (double v : m.data_pool) {
    uint64_t b;
    std::memcpy(&b, &v, sizeof b);
    for (int k = 0; k < 8; ++k) {
      h ^= (b >> (8 * k)) & 0xffu;
      h *= 1099511628211ull;
    }
  }
  o << "\ndata_pool " << m.data_pool.size() << " " << std::hex << h << std::dec
    << "\n";
  for (size_t k = 0; g_messages && k < m.messages.size(); ++k) {
    o << "message " << k;
    if (k < m.message_specs.size() && !m.message_specs[k].chunks.empty()) {
      const stanli::MessageSpec& spec = m.message_specs[k];
      o << " error=" << (int)spec.error << " integer=";
      for (size_t j = 0; j < spec.shapes.size(); ++j) {
        const stanli::MessageShape& sh = spec.shapes[j];
        if (!sh.dims.empty() || !spec.items.empty())
          throw std::runtime_error("--messages: only scalar operands");
        o << (j ? "," : "") << (int)sh.integer;
      }
      o << " chunks=[";
      for (size_t j = 0; j < spec.chunks.size(); ++j)
        o << (j ? "," : "") << json_string(spec.chunks[j]);
      o << "]\n";
    } else {
      o << " text=" << json_string(m.messages[k]) << "\n";
    }
  }
  return o.str();
}

int print_programs(const char* mir, const stanli::DataMap& data,
                   const stanli::CompileOptions& options) {
  try {
    const auto cm = stanli::compile_model(mir, data, 1, options);
    std::string text = program_text("log_prob", cm.program);
    if (cm.write_array && cm.write_array->truncated)
      text +=
          "program write_array refused: " + *cm.write_array->truncated + "\n";
    else if (cm.write_array)
      text += program_text("write_array", cm.write_array->program);
    else
      text += "program write_array none\n";
    std::fputs(text.c_str(), stdout);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

}  // namespace

// The standard-library densities, for tools/stdlib_emit/gen_stdlib.py: a
// line per STANLI_STDLIB_DENSITY_LIST entry, its row of
// STANLI_STDLIB_DENSITY_ARGS, and a line per row that the list lacks.

std::string module_program_text(
    const char* name, const std::shared_ptr<stanli::ir::StanLirProgram>& sp) {
  stanli::ModelProgram mp;
  mp.program = sp;
  return program_text(name, mp);
}

// Helper: build a map from ValueId.v -> OpId for all Const ops in a region.
void collect_consts_rec(
    const stanli::ir::Module& m, stanli::ir::RegionId r,
    std::unordered_map<uint32_t, stanli::ir::OpId>& const_def) {
  for (stanli::ir::OpId oi : m.region(r).ops) {
    const stanli::ir::Op op = m.op(oi);
    if (op.kind == stanli::ir::OpKind::Const && op.n_out == 1) {
      const_def[m.out(op, 0).v] = oi;
    }
    for (uint16_t k = 0; k < op.n_regions; ++k)
      collect_consts_rec(m, op.region_id(k), const_def);
  }
}

// Clone a straight-line op from `src` into `b` using `vmap`, lazily cloning
// any Const operand from `const_def`. Propagates kNeedsAdjoint / kStaticVar
// from inputs.
stanli::ir::OpId clone_straight_op(
    const stanli::ir::Module& src, stanli::ir::OpId oi, stanli::ir::Builder& b,
    std::unordered_map<uint32_t, stanli::ir::ValueId>& vmap,
    const std::unordered_map<uint32_t, stanli::ir::OpId>& const_def) {
  using namespace stanli::ir;
  auto resolve = [&](ValueId v) -> ValueId {
    auto it = vmap.find(v.v);
    if (it != vmap.end()) return it->second;
    auto cit = const_def.find(v.v);
    if (cit != const_def.end()) {
      const Op cop = src.op(cit->second);
      const Type ct = src.type(v);
      ValueId nv = (ct.elem == Elem::I32)
                       ? b.constant_i32(static_cast<int32_t>(src.pool[cop.aux]))
                       : b.constant(src.pool[cop.aux]);
      vmap[v.v] = nv;
      return nv;
    }
    throw std::runtime_error("stdlib-bcast: unresolved value %" +
                             std::to_string(v.v));
  };
  const Op op = src.op(oi);
  if (op.kind == OpKind::Const) {
    if (op.n_out == 1) resolve(src.out(op, 0));
    return OpId{};
  }
  if (op.kind == OpKind::Yield) return OpId{};
  if (op.kind == OpKind::TargetAdd) {
    b.target_add(resolve(src.in(op, 0)));
    return OpId{};
  }
  std::vector<ValueId> ins;
  ins.reserve(op.n_in);
  bool any_act = false;
  bool any_sv = false;
  for (uint16_t k = 0; k < op.n_in; ++k) {
    ValueId iv = resolve(src.in(op, k));
    ins.push_back(iv);
    const uint8_t fl = b.module().type(iv).flags;
    if (fl & kNeedsAdjoint) any_act = true;
    if (fl & kStaticVar) any_sv = true;
  }
  std::vector<ValueId> outs;
  outs.reserve(op.n_out);
  for (uint16_t k = 0; k < op.n_out; ++k) {
    Type t = src.type(src.out(op, k));
    if (t.elem == Elem::F64) {
      if (any_act)
        t.flags |= kNeedsAdjoint;
      else
        t.flags &= ~kNeedsAdjoint;
      if (any_sv)
        t.flags |= kStaticVar;
      else
        t.flags &= ~kStaticVar;
    } else {
      t.flags &= ~(kNeedsAdjoint | kStaticVar);
    }
    outs.push_back(b.new_value(t));
  }
  uint32_t aux = op.aux;
  if (op.kind == OpKind::CallKernel) aux = b.add_site(src.sites[op.aux]);
  OpId noi = b.emit(op.kind, op.sub, ins, outs, aux, op.law, op.flags);
  for (uint16_t k = 0; k < op.n_out; ++k) vmap[src.out(op, k).v] = outs[k];
  return noi;
}

int print_stdlib_bcast(const char* mir, const stanli::DataMap& data, int n_int,
                       unsigned scalar_mask,
                       const stanli::CompileOptions& options) {
  using namespace stanli::ir;
  try {
    const auto cm = stanli::compile_model(mir, data, 1, options);
    if (!cm.program.program || !cm.program.program->module)
      throw std::runtime_error("stdlib-bcast: no log_prob program");
    const Module& src = *cm.program.program->module;
    const uint32_t plain_idx = cm.program.program->plain_fn;
    const Function& fn0 = src.functions[plain_idx];
    const int K = static_cast<int>(cm.program.slot_lens[0]);

    std::unordered_map<uint32_t, OpId> src_consts;
    collect_consts_rec(src, fn0.body, src_consts);

    // Map src Extract(%0, k) -> k (for K == 1, %0 itself may be used directly)
    std::unordered_map<uint32_t, int> src_arg_of_val;
    std::vector<ValueId> src_arg_val((size_t)K);
    for (OpId oi : src.region(fn0.body).ops) {
      const Op op = src.op(oi);
      if (op.kind == OpKind::Extract && op.n_in == 2 &&
          src.in(op, 0) == fn0.params[0]) {
        const Op cop = src.op(src_consts.at(src.in(op, 1).v));
        const int k = static_cast<int>(src.pool[cop.aux]);
        src_arg_of_val[src.out(op, 0).v] = k;
        src_arg_val[(size_t)k] = src.out(op, 0);
      }
    }
    if (K == 1 && !src_arg_val[0].valid()) {
      src_arg_of_val[fn0.params[0].v] = 0;
      src_arg_val[0] = fn0.params[0];
    }

    // Case 1: scalar_mask == 0 -> baseline element with dead data-arg pullback
    // DCE.
    if (scalar_mask == 0u) {
      auto m = std::make_shared<Module>();
      Builder b(*m);
      const uint32_t fn = b.begin_function(FunctionRole::LogProb);
      const ValueId p = b.param(Type::vec(K, Elem::F64), true, true);
      const ValueId p_int =
          (n_int > 0) ? b.param(Type::vec(n_int, Elem::F64), false, false)
                      : ValueId{};
      std::unordered_map<uint32_t, ValueId> vmap;
      vmap[fn0.params[0].v] = p;
      for (int k = 0; k < K; ++k) {
        const ValueId xk = (k < n_int) ? b.extract(p_int, {b.constant_i32(k)})
                                       : b.extract(p, {b.constant_i32(k)});
        if (k < n_int) m->types[xk.v].flags = kData;
        if (src_arg_val[(size_t)k].valid()) vmap[src_arg_val[(size_t)k].v] = xk;
      }
      for (OpId oi : src.region(fn0.body).ops) {
        const Op op = src.op(oi);
        if (op.kind == OpKind::Const) continue;
        if (op.kind == OpKind::Extract && op.n_in == 2 &&
            src.in(op, 0) == fn0.params[0])
          continue;
        clone_straight_op(src, oi, b, vmap, src_consts);
      }
      auto prog = make_program(m, fn, /*gradient=*/true, /*multi_sweep=*/false);
      std::fputs(module_program_text("log_prob", prog).c_str(), stdout);
      return 0;
    }

    // Case 2: scalar_mask != 0 -> build canonical For(1..64) loop with scalar
    // args outside and vector args indexed inside, then run C++ StanLIR passes
    // (pass_const_fold_and_licm, pass_cse, pass_dce_and_cleanup,
    // pass_hoist_loop_inv_div).
    constexpr int32_t kN = 64;
    std::vector<int32_t> off((size_t)K);
    int32_t total_len = 0;
    for (int k = 0; k < K; ++k) {
      off[(size_t)k] = total_len;
      total_len += ((scalar_mask >> k) & 1u) ? 1 : kN;
    }

    Module m_loop;
    Builder b(m_loop);
    const uint32_t fn = b.begin_function(FunctionRole::LogProb);
    const ValueId p = b.param(Type::vec(total_len, Elem::F64), true, true);
    std::vector<ValueId> arg_v((size_t)K);
    std::unordered_map<uint32_t, int> loop_scalar_arg_of;
    std::unordered_map<uint32_t, int> loop_vec_arg_of;
    for (int k = 0; k < K; ++k) {
      const bool is_sc = ((scalar_mask >> k) & 1u) != 0u;
      const bool is_act = (k >= n_int);
      if (is_sc) {
        arg_v[(size_t)k] = b.extract(p, {b.constant_i32(off[(size_t)k])});
        loop_scalar_arg_of[arg_v[(size_t)k].v] = k;
      } else {
        arg_v[(size_t)k] = b.gather_run(p, b.constant_i32(off[(size_t)k]), kN);
        loop_vec_arg_of[arg_v[(size_t)k].v] = k;
      }
      if (!is_act)
        m_loop.types[arg_v[(size_t)k].v].flags &= ~(kNeedsAdjoint | kStaticVar);
    }

    // Record scalar args used as RHS of rewritten MultiplyLog(data_a, scalar_b)
    // so emit_prologue guards x[k] > 0.0 BEFORE evaluating log(x[k]).
    std::vector<int> lmul_guarded_args;
    std::unordered_set<int> lmul_guarded_arg_set;

    const size_t before_for = m_loop.region(b.current_region()).ops.size();
    b.for_loop(
        b.constant_i32(1), b.constant_i32(kN), {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          const ValueId iv0 = b.binary(BinaryOp::Sub, iv, b.constant_i32(1));
          std::unordered_map<uint32_t, ValueId> vmap;
          for (int k = 0; k < K; ++k) {
            if (!src_arg_val[(size_t)k].valid()) continue;
            if ((scalar_mask >> k) & 1u) {
              vmap[src_arg_val[(size_t)k].v] = arg_v[(size_t)k];
            } else {
              const ValueId ek = b.extract(arg_v[(size_t)k], {iv0});
              if (k < n_int)
                m_loop.types[ek.v].flags &= ~(kNeedsAdjoint | kStaticVar);
              vmap[src_arg_val[(size_t)k].v] = ek;
            }
          }
          for (OpId oi : src.region(fn0.body).ops) {
            const Op op = src.op(oi);
            if (op.kind == OpKind::Const) continue;
            if (op.kind == OpKind::Extract && op.n_in == 2 &&
                src.in(op, 0) == fn0.params[0])
              continue;
            // Lower MultiplyLog(data_a, scalar_b) -> Select(a == 0, 0, a *
            // log(b)) ONLY when left operand a is inactive/data (so an active a
            // never drops its log(b) derivative at a == 0). C++ LICM then
            // hoists log(b) and AD produces a * (1/b).
            if (op.kind == OpKind::Binary &&
                (BinaryOp)op.sub == BinaryOp::MultiplyLog && op.n_in == 2) {
              const ValueId yv = vmap.at(src.in(op, 0).v);
              const bool lhs_is_data = (m_loop.types[yv.v].flags &
                                        (kNeedsAdjoint | kStaticVar)) == 0;
              auto rhs_it = src_arg_of_val.find(src.in(op, 1).v);
              if (lhs_is_data && rhs_it != src_arg_of_val.end() &&
                  ((scalar_mask >> rhs_it->second) & 1u)) {
                if (lmul_guarded_arg_set.insert(rhs_it->second).second)
                  lmul_guarded_args.push_back(rhs_it->second);
                const ValueId lamv = vmap.at(src.in(op, 1).v);
                const ValueId c0 = b.constant(0.0);
                const ValueId eq0 = b.cmp(CmpOp::Eq, yv, c0);
                const ValueId lg = b.unary(UnaryOp::Log, lamv);
                // Early prologue guard x[k] > 0.0 runs BEFORE log(lam), so
                // clear kMayThrow so pass_const_fold_and_licm hoists it.
                const OpId lg_oi = m_loop.region(b.current_region()).ops.back();
                m_loop.clear_op_flags(lg_oi, kMayThrow);
                const ValueId prod = b.binary(BinaryOp::Mul, yv, lg);
                const ValueId sel = b.select(eq0, c0, prod);
                vmap[src.out(op, 0).v] = sel;
                continue;
              }
            }
            clone_straight_op(src, oi, b, vmap, src_consts);
          }
          return {};
        });
    const OpId for_oi = m_loop.region(b.current_region()).ops.back();
    m_loop.or_op_law(for_oi, kForBlock);

    // Run C++ StanLIR passes!
    PassOptions popt;
    popt.cse_regroup = true;
    popt.licm = true;
    popt.const_fold = true;
    popt.cse = true;
    pass_const_fold_and_licm(m_loop, fn, popt);
    pass_cse(m_loop, fn, popt);
    pass_dce_and_cleanup(m_loop, fn);
    pass_hoist_loop_inv_div(m_loop, fn);
    pass_dce_and_cleanup(m_loop, fn);

    // Inspect m_loop to separate prologue ops, guard, and loop body ops.
    std::unordered_map<uint32_t, OpId> loop_consts;
    collect_consts_rec(m_loop, m_loop.functions[fn].body, loop_consts);

    std::vector<OpId> prologue_ops;
    std::vector<ValueId> guards;
    RegionId loop_body{};
    const Region& root_reg = m_loop.region(m_loop.functions[fn].body);
    for (OpId oi : root_reg.ops) {
      const Op op = m_loop.op(oi);
      if (op.kind == OpKind::For) {
        loop_body = op.region_id(0);
        break;
      }
      if (op.kind == OpKind::If) {
        guards.push_back(m_loop.in(op, 0));
        const Region& then_reg = m_loop.region(op.region_id(0));
        for (OpId toi : then_reg.ops) {
          const Op top = m_loop.op(toi);
          if (top.kind == OpKind::For) {
            loop_body = top.region_id(0);
            break;
          }
          prologue_ops.push_back(toi);
        }
        break;
      }
      prologue_ops.push_back(oi);
    }
    if (!loop_body.valid()) {
      std::fputs("no_hoist\n", stdout);
      return 0;
    }

    // Collect values defined in prologue_ops (excluding Const, p, arg_v[k]).
    std::unordered_set<uint32_t> pro_defs;
    for (OpId oi : prologue_ops) {
      const Op op = m_loop.op(oi);
      if (op.kind == OpKind::Const) continue;
      for (uint16_t j = 0; j < op.n_out; ++j) {
        const ValueId v = m_loop.out(op, j);
        if (loop_scalar_arg_of.count(v.v) || loop_vec_arg_of.count(v.v))
          continue;
        pro_defs.insert(v.v);
      }
    }

    // Find all prologue-defined values used inside loop_body, in deterministic
    // order.
    std::vector<ValueId> pre_vals;
    std::unordered_set<uint32_t> pre_seen;
    for (OpId oi : m_loop.region(loop_body).ops) {
      const Op op = m_loop.op(oi);
      for (uint16_t j = 0; j < op.n_in; ++j) {
        const ValueId v = m_loop.in(op, j);
        if (pro_defs.count(v.v) && pre_seen.insert(v.v).second)
          pre_vals.push_back(v);
      }
    }

    // Only emit a broadcast-hoisted variant when the C++ passes hoisted at
    // least one expensive op (Div, Pow, Log, Exp, Sqrt, Table/lgamma, etc.),
    // avoiding code bloat for trivial add/sub/neg/mul-only prologues.
    auto is_profitable_hoist = [&](OpId oi) -> bool {
      const Op op = m_loop.op(oi);
      if (op.kind == OpKind::CallKernel) return true;
      if (op.kind == OpKind::Binary) {
        const BinaryOp bo = static_cast<BinaryOp>(op.sub);
        return bo == BinaryOp::Div || bo == BinaryOp::Pow ||
               bo == BinaryOp::Lbeta || bo == BinaryOp::MultiplyLog ||
               bo == BinaryOp::LogSumExp || bo == BinaryOp::LogDiffExp ||
               bo == BinaryOp::Hypot;
      }
      if (op.kind == OpKind::Unary) {
        const UnaryOp uo = static_cast<UnaryOp>(op.sub);
        return uo != UnaryOp::Neg && uo != UnaryOp::Fabs &&
               uo != UnaryOp::Square && uo != UnaryOp::Not;
      }
      return false;
    };
    bool profitable = !guards.empty() || !lmul_guarded_args.empty();
    if (!profitable) {
      for (OpId oi : prologue_ops) {
        if (is_profitable_hoist(oi)) {
          profitable = true;
          break;
        }
      }
    }
    if (pre_vals.empty() || !profitable) {
      std::fputs("no_hoist\n", stdout);
      return 0;
    }

    const int P = static_cast<int>(pre_vals.size());

    // 1. Build prologue_val module: computes guard (if any) and
    // pre_vals[0..P-1].
    auto m_pro = std::make_shared<Module>();
    Builder b_pro(*m_pro);
    const uint32_t fn_pro = b_pro.begin_function(FunctionRole::LogProb);
    const ValueId p_pro = b_pro.param(Type::vec(K, Elem::F64), true, true);
    std::unordered_map<uint32_t, ValueId> pro_vmap;
    std::vector<ValueId> pro_x((size_t)K);
    for (int k = 0; k < K; ++k) {
      pro_x[(size_t)k] = b_pro.extract(p_pro, {b_pro.constant_i32(k)});
      if (k < n_int)
        m_pro->types[pro_x[(size_t)k].v].flags &= ~(kNeedsAdjoint | kStaticVar);
      if ((scalar_mask >> k) & 1u)
        pro_vmap[arg_v[(size_t)k].v] = pro_x[(size_t)k];
    }
    for (OpId oi : prologue_ops) {
      const Op op = m_loop.op(oi);
      if (op.kind == OpKind::Const) continue;
      if (op.n_out == 1 && (loop_scalar_arg_of.count(m_loop.out(op, 0).v) ||
                            loop_vec_arg_of.count(m_loop.out(op, 0).v)))
        continue;
      clone_straight_op(m_loop, oi, b_pro, pro_vmap, loop_consts);
    }
    ValueId guard_out{};
    for (ValueId g : guards) {
      const ValueId gv = pro_vmap.at(g.v);
      guard_out =
          guard_out.valid() ? b_pro.binary(BinaryOp::And, guard_out, gv) : gv;
    }
    std::vector<ValueId> pro_results;
    if (guard_out.valid()) pro_results.push_back(guard_out);
    for (ValueId pv : pre_vals) pro_results.push_back(pro_vmap.at(pv.v));
    b_pro.set_results(pro_results);
    pass_dce_and_cleanup(*m_pro, fn_pro);

    std::ostringstream out_ss;
    out_ss << "bcast_meta k=" << K << " n_pre=" << P << " guard="
           << (guard_out.valid() ? static_cast<int>(guard_out.v) : -1)
           << " pre";
    for (ValueId pv : pre_vals) out_ss << " " << pro_vmap.at(pv.v).v;
    out_ss << "\n";
    if (!lmul_guarded_args.empty()) {
      out_ss << "bcast_lmul_pos";
      for (int k : lmul_guarded_args) out_ss << " " << k;
      out_ss << "\n";
    }
    {
      auto sp = make_program(m_pro, fn_pro, /*gradient=*/false, false);
      out_ss << module_program_text("prologue_val", sp);
    }

    // 2. Build prologue_grad_j for each active pre_vals[j].
    int next_slot = P;
    for (int j = 0; j < P; ++j) {
      if ((m_loop.type(pre_vals[(size_t)j]).flags &
           (kStaticVar | kNeedsAdjoint)) == 0)
        continue;
      auto m_pg = std::make_shared<Module>();
      Builder b_pg(*m_pg);
      const uint32_t fn_pg = b_pg.begin_function(FunctionRole::LogProb);
      const ValueId p_pg = b_pg.param(Type::vec(K, Elem::F64), true, true);
      std::unordered_map<uint32_t, ValueId> pg_vmap;
      for (int k = 0; k < K; ++k) {
        const ValueId xk = b_pg.extract(p_pg, {b_pg.constant_i32(k)});
        if (k < n_int) m_pg->types[xk.v].flags &= ~(kNeedsAdjoint | kStaticVar);
        if ((scalar_mask >> k) & 1u) pg_vmap[arg_v[(size_t)k].v] = xk;
      }
      for (OpId oi : prologue_ops) {
        const Op op = m_loop.op(oi);
        if (op.kind == OpKind::Const) continue;
        if (op.n_out == 1 && (loop_scalar_arg_of.count(m_loop.out(op, 0).v) ||
                              loop_vec_arg_of.count(m_loop.out(op, 0).v)))
          continue;
        clone_straight_op(m_loop, oi, b_pg, pg_vmap, loop_consts);
      }
      b_pg.target_add(pg_vmap.at(pre_vals[(size_t)j].v));
      pass_dce_and_cleanup(*m_pg, fn_pg);
      auto sp_pg = make_program(m_pg, fn_pg, /*gradient=*/true, false);

      // Find which scalar args k receive an AdjAccum.2 %0 ... at index k.
      const Module& pgm = *sp_pg->module;
      const uint32_t bwd_idx = (sp_pg->ad.fwdbwd_fn != kNone)
                                   ? sp_pg->ad.fwdbwd_fn
                                   : sp_pg->ad.bwd_fn;
      if (bwd_idx == kNone || bwd_idx >= pgm.functions.size()) continue;
      const Function& pg_fb = pgm.functions[bwd_idx];
      std::unordered_map<uint32_t, OpId> pg_consts;
      collect_consts_rec(pgm, pgm.functions[fn_pg].body, pg_consts);
      collect_consts_rec(pgm, pg_fb.body, pg_consts);
      std::vector<int> touched_args;
      for (OpId oi : pgm.region(pg_fb.body).ops) {
        const Op op = pgm.op(oi);
        if (op.kind == OpKind::AdjAccum && op.sub == 2 && op.n_in == 3 &&
            pgm.in(op, 0) == p_pg) {
          auto cit = pg_consts.find(pgm.in(op, 2).v);
          if (cit != pg_consts.end()) {
            const int k = static_cast<int>(pgm.pool[pgm.op(cit->second).aux]);
            if (k >= n_int &&
                std::find(touched_args.begin(), touched_args.end(), k) ==
                    touched_args.end()) {
              touched_args.push_back(k);
            }
          }
        }
      }
      if (!touched_args.empty()) {
        for (int k : touched_args) {
          out_ss << "bcast_grad_slot pre_idx=" << j << " arg=" << k
                 << " slot=" << next_slot++ << "\n";
        }
        const std::string pname = "prologue_grad_" + std::to_string(j);
        out_ss << module_program_text(pname.c_str(), sp_pg);
      }
    }

    // 3. Build element module: K + P inputs (x[0..K-1], pre[0..P-1]).
    auto m_elem = std::make_shared<Module>();
    Builder b_el(*m_elem);
    const uint32_t fn_el = b_el.begin_function(FunctionRole::LogProb);
    const ValueId p_el = b_el.param(Type::vec(K + P, Elem::F64), true, true);
    const ValueId p_el_int =
        (n_int > 0) ? b_el.param(Type::vec(n_int, Elem::F64), false, false)
                    : ValueId{};
    std::unordered_map<uint32_t, ValueId> el_vmap;
    std::vector<ValueId> el_x((size_t)K);
    for (int k = 0; k < K; ++k) {
      el_x[(size_t)k] = (k < n_int)
                            ? b_el.extract(p_el_int, {b_el.constant_i32(k)})
                            : b_el.extract(p_el, {b_el.constant_i32(k)});
      if (k < n_int) m_elem->types[el_x[(size_t)k].v].flags = kData;
      if ((scalar_mask >> k) & 1u)
        el_vmap[arg_v[(size_t)k].v] = el_x[(size_t)k];
    }
    for (int j = 0; j < P; ++j) {
      const ValueId pj = b_el.extract(p_el, {b_el.constant_i32(K + j)});
      if ((m_loop.type(pre_vals[(size_t)j]).flags &
           (kStaticVar | kNeedsAdjoint)) == 0)
        m_elem->types[pj.v].flags &= ~(kNeedsAdjoint | kStaticVar);
      el_vmap[pre_vals[(size_t)j].v] = pj;
    }
    const ValueId loop_iv = m_loop.region(loop_body).args[0];
    std::unordered_set<uint32_t> iv_vals = {loop_iv.v};
    for (OpId oi : m_loop.region(loop_body).ops) {
      const Op op = m_loop.op(oi);
      if (op.kind == OpKind::Const || op.kind == OpKind::Yield) continue;
      // Skip iv0 = iv - 1
      if (op.kind == OpKind::Binary && op.n_in == 2 &&
          iv_vals.count(m_loop.in(op, 0).v)) {
        if (op.n_out == 1) iv_vals.insert(m_loop.out(op, 0).v);
        continue;
      }
      // Map Extract(vec_k, iv0) -> el_x[k]
      if (op.kind == OpKind::Extract && op.n_in == 2) {
        auto vit = loop_vec_arg_of.find(m_loop.in(op, 0).v);
        if (vit != loop_vec_arg_of.end()) {
          el_vmap[m_loop.out(op, 0).v] = el_x[(size_t)vit->second];
          continue;
        }
      }
      clone_straight_op(m_loop, oi, b_el, el_vmap, loop_consts);
    }
    auto sp_el = make_program(m_elem, fn_el, /*gradient=*/true, false);
    out_ss << module_program_text("log_prob", sp_el);
    std::fputs(out_ss.str().c_str(), stdout);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}

int print_stdlib_table() {
  static const char* const kChecks[] = {"First", "AfterEmpty", "AfterBoth"};
  std::vector<std::string> listed;
#define STANLI_PRINT_STDLIB(code, fn, n, tier)                              \
  {                                                                         \
    const stanli::StdlibDensityArgs* r = stanli::stdlib_args(#fn);          \
    listed.push_back(#fn);                                                  \
    if (r)                                                                  \
      std::printf("family %s opcode=%s arity=%d checks=%s args=%s\n", #fn,  \
                  #code, n, kChecks[(int)r->checks], r->names);             \
    else                                                                    \
      std::printf("family %s opcode=%s arity=%d no-args-row\n", #fn, #code, \
                  n);                                                       \
  }
  STANLI_STDLIB_DENSITY_LIST(STANLI_PRINT_STDLIB)
#undef STANLI_PRINT_STDLIB
#define STANLI_PRINT_STDLIB_LPMF(code, fn, n_int, n_real, tier)                \
  {                                                                            \
    const stanli::StdlibDensityArgs* r = stanli::stdlib_args(#fn);             \
    listed.push_back(#fn);                                                     \
    if (r)                                                                     \
      std::printf("family %s opcode=%s arity=%d n_int=%d checks=%s args=%s\n", \
                  #fn, #code, (n_int) + (n_real), n_int,                       \
                  kChecks[(int)r->checks], r->names);                          \
    else                                                                       \
      std::printf("family %s opcode=%s arity=%d n_int=%d no-args-row\n", #fn,  \
                  #code, (n_int) + (n_real), n_int);                           \
  }
  STANLI_STDLIB_LPMF_LIST(STANLI_PRINT_STDLIB_LPMF)
#undef STANLI_PRINT_STDLIB_LPMF
#define STANLI_PRINT_STDLIB_CDF(code, fn, n)                                   \
  {                                                                            \
    const stanli::StdlibDensityArgs* r = stanli::stdlib_args(#fn);             \
    listed.push_back(#fn);                                                     \
    if (r)                                                                     \
      std::printf(                                                             \
          "family %s opcode=%s arity=%d no_propto=1 checks=%s args=%s\n", #fn, \
          #code, n, kChecks[(int)r->checks], r->names);                        \
    else                                                                       \
      std::printf("family %s opcode=%s arity=%d no_propto=1 no-args-row\n",    \
                  #fn, #code, n);                                              \
  }
  STANLI_STDLIB_CDF_LIST(STANLI_PRINT_STDLIB_CDF)
#undef STANLI_PRINT_STDLIB_CDF
  for (const stanli::StdlibDensityArgs& r : stanli::kStdlibDensityArgs)
    if (std::find(listed.begin(), listed.end(), r.fn) == listed.end())
      std::printf("unlisted %s\n", r.fn);
  for (const stanli::StdlibCheckBoundFormat& r :
       stanli::kStdlibCheckBoundFormats)
    std::printf("bound %s check=%d format=ToString\n", r.fn, r.check);
  // Every opcode's number in this build, so that the generator can name an
  // opcode that a program holds only as a number (a table row's aux).
  for (uint16_t c = 1; c < stanli::OP_COUNT_; ++c)
    std::printf("opcode %s=%u\n", stanli::opcode_name(c), (unsigned)c);
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--stdlib-table")
    return print_stdlib_table();
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: execution_manifest model.mir data.json "
                 "[--forbid-mir] [--execution-report] | --program "
                 "[--messages] [--cse-regroup]\n");
    return 2;
  }
  stanli::DataMap data = stanli::DataMap::from_json(slurp(argv[2]));
  if (argc >= 6 && std::string(argv[3]) == "--stdlib-bcast") {
    const int n_int = std::stoi(argv[4]);
    const unsigned scalar_mask = static_cast<unsigned>(std::stoul(argv[5]));
    stanli::CompileOptions options;
    options.cse_regroup = true;
    options.stdlib_emit_primitives = true;
    return print_stdlib_bcast(slurp(argv[1]).c_str(), data, n_int, scalar_mask,
                              options);
  }
  if (argc >= 4 && std::string(argv[3]) == "--program") {
    stanli::CompileOptions options;
    for (int i = 4; i < argc; ++i) {
      const std::string flag = argv[i];
      if (flag == "--messages") {
        g_messages = true;
      } else if (flag == "--cse-regroup") {
        options.cse_regroup = true;
      } else if (flag == "--adj-cells") {
        g_adj_cells = true;
      } else if (flag == "--stdlib-primitives") {
        options.stdlib_emit_primitives = true;
      } else {
        std::fprintf(stderr,
                     "execution_manifest --program accepts only --messages, "
                     "--cse-regroup, --adj-cells, and --stdlib-primitives\n");
        return 2;
      }
    }
    return print_programs(slurp(argv[1]).c_str(), data, options);
  }
  stanli::ExecutionTrace trace;
  stanli::CompileOptions options;
  for (int i = 3; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--forbid-mir") {
      trace.forbid_mir = true;
    } else if (flag == "--execution-report") {
      options.execution_report = true;
    } else {
      std::fprintf(stderr,
                   "execution_manifest accepts only --forbid-mir and "
                   "--execution-report, or --program alone\n");
      return 2;
    }
  }
  stanli::ExecutionTraceScope scope(trace);
  try {
    const auto cm = stanli::compile_model(slurp(argv[1]), data, 1, options);
    trace.check();
    std::puts(stanli::execution_report(cm, &trace).c_str());
    return 0;
  } catch (const std::exception& e) {
    std::puts(stanli::execution_trace_report(trace).c_str());
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
