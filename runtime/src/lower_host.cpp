// The host of the direct lowering (lower_host.hpp): data preparation,
// compile-time evaluation of sizes and data-only expressions, and the
// parameter layout.
#include "lower_host.hpp"

#include <stanli/execution_report.hpp>
#include <stanli/int_arith.hpp>
#include <stanli/stanlir_runner.hpp>

namespace stanli {
namespace lower_detail {

namespace {

DataMap::Entry entry_from_graph(const ir::OuterValue& ov,
                                std::vector<double> graph_vals) {
  DataMap::Entry entry;
  entry.is_int = ov.is_int;
  if (ov.kind == ViewKind::Array) {
    entry.dims = ov.dims;
    if (ov.dims.size() > 1 && !graph_vals.empty()) {
      const size_t outer_rank =
          ov.dims.size() - (ov.leaf == ViewKind::Matrix ? 2u : 0u);
      entry.r = serialized_container_order(graph_vals, ov.dims, outer_rank);
    } else {
      entry.r = std::move(graph_vals);
    }
  } else if (ov.kind == ViewKind::Matrix) {
    entry.dims = {ov.rows, ov.cols};
    entry.r = std::move(graph_vals);
  } else if (ov.kind == ViewKind::Vector || ov.kind == ViewKind::RowVector) {
    entry.dims = {ov.len};
    entry.r = std::move(graph_vals);
  } else {
    entry.dims.clear();
    entry.r = std::move(graph_vals);
  }
  if (entry.is_int) {
    entry.i.reserve(entry.r.size());
    for (double x : entry.r) entry.i.push_back(static_cast<int>(x));
  }
  return entry;
}

}  // namespace

Lowering::Lowering(const DataMap& d, PrepTrace& p, PassDumper& dump_to,
                   const char* graph_name, WaRng stream,
                   std::shared_ptr<ShapeInterner> pool)
    : data(d),
      shape_pool(std::move(pool)),
      prep(p),
      dumper(dump_to),
      prep_graph(graph_name),
      td_rng(std::move(stream)) {}
Lowering Lowering::fork_region_trial() {
  Lowering copy(data, prep, dumper, prep_graph, td_rng,
                std::make_shared<ShapeInterner>(*shape_pool));
  copy.compile_options = compile_options;
  copy.reshaped_data = reshaped_data;
  copy.fun_defs = fun_defs;
  copy.decls = decls;
  copy.td_env = td_env;
  copy.td_decl_dims = td_decl_dims;
  copy.int_env = int_env;
  copy.int_env_data = int_env_data;
  copy.prepared_names = prepared_names;
  copy.propto_ctx = propto_ctx;
  return copy;
}
bool Lowering::bind_td_entry(const std::string& name, ir::OuterValue* ov,
                             std::vector<double>* values) const {
  const DataMap::Entry* en = td_find(name);
  if (!en) {
    auto it = int_env.find(name);
    if (it == int_env.end()) return false;
    *ov = ir::OuterValue{};
    ov->kind = ViewKind::Flat;
    ov->len = 1;
    ov->is_int = true;
    ov->active = false;
    ov->static_var = false;
    *values = {static_cast<double>(it->second)};
    return true;
  }
  const auto dl = decls.find(name);
  if (dl != decls.end()) {
    const SlotInfo& si = dl->second.si;
    DataMap::Entry tmp = *en;
    if (tmp.is_int && tmp.r.size() != tmp.i.size())
      tmp.r.assign(tmp.i.begin(), tmp.i.end());
    const bool nested_matrix =
        is_array(si) && array_shape(si).leaf == ViewKind::Matrix;
    const int64_t expected_len = si.kind == ViewKind::Flat ? 1 : dl->second.len;
    if (static_cast<int64_t>(tmp.r.size()) != expected_len) return false;
    *values = graph_order(tmp, is_matrix(si), nested_matrix);
    *ov = ir::OuterValue{};
    ov->len = dl->second.len;
    ov->kind = si.kind;
    ov->rows = si.rows;
    ov->cols = si.cols;
    if (is_array(si)) {
      const ArrayShape& arr = array_shape(si);
      ov->dims = arr.dims;
      ov->leaf = arr.leaf;
    }
    ov->is_int = tmp.is_int;
    ov->active = false;
    ov->static_var = false;
    return true;
  }
  // Not in `decls`: scalar int (always omitted from decls) or a local
  // variable without a recorded DeclView.
  std::vector<double> r = en->r;
  if (en->is_int && r.size() != en->i.size())
    r.assign(en->i.begin(), en->i.end());
  *ov = ir::OuterValue{};
  ov->is_int = en->is_int;
  ov->active = false;
  ov->static_var = false;
  if (en->dims.empty()) {
    if (r.size() != 1) return false;
    ov->kind = ViewKind::Flat;
    ov->len = 1;
    *values = std::move(r);
    return true;
  }
  ov->kind = ViewKind::Array;
  ov->leaf = ViewKind::Flat;
  ov->dims = en->dims;
  ov->len = static_cast<int64_t>(r.size());
  if (en->dims.size() > 1 && !r.empty())
    *values = graph_container_order(r, en->dims, en->dims.size());
  else
    *values = std::move(r);
  return true;
}
std::optional<DataMap::Entry> Lowering::eval_via_stanlir(const mir::Expr& e,
                                                         bool allow_rng,
                                                         bool suppress_print) {
  ir::EvalExprOptions opts;
  opts.funs = &fun_defs;
  opts.suppress_print = suppress_print;
  opts.propto = propto_ctx;
  opts.refuse_propto = true;
  opts.allow_rng = allow_rng;
  opts.rng = allow_rng ? &td_rng : nullptr;
  opts.bind_data = [this](const std::string& name, ir::OuterValue* ov,
                          std::vector<double>* values) {
    return bind_td_entry(name, ov, values);
  };
  opts.higher_order = [this](const mir::Expr& x, ir::RegionCalls& c,
                             ir::RegionValue* out_val) {
    return region_higher_order(x, c, out_val);
  };
  ir::EvalExprResult res = ir::eval_mir_expr(e, opts);
  if (!res.ok) return std::nullopt;
  if (res.used_rng) out.transformed_data_draws = true;
  return entry_from_graph(res.view, std::move(res.values));
}
long Lowering::eval_int_via_stanlir(const mir::Expr& e, bool allow_rng) {
  auto evaluated = eval_via_stanlir(e, allow_rng, data_extent_scope);
  if (!evaluated) fail("size expression could not be evaluated", e.raw);
  if (evaluated->is_int && evaluated->i.size() == 1) return evaluated->i[0];
  if (evaluated->r.size() == 1) return static_cast<long>(evaluated->r[0]);
  fail("size expression did not evaluate to a scalar integer", e.raw);
}
void Lowering::validate_data_dims(const std::string& name,
                                  const mir::SizedType& t) {
  if (!data.has(name)) return;
  const std::vector<int64_t> declared = sized_dims(t);
  for (int64_t d : declared)
    if (d < 0) fail("negative extent for data " + name, t.raw);
  check_declared_dims(
      VarStage::Data, name, declared, data.at(name),
      t.base == "SInt" || (t.base == "SArray" && t.elem_base == "SInt"));
}
void Lowering::report_missing_data(const mir::Program& p) {
  std::string names;
  std::set<std::string> seen;
  for (const auto& input : p.input_vars) {
    const std::string& key = mir::detail::data_key(p, input.first);
    if (!data_entry(key)) {
      const mir::detail::TupleLeaf* leaf =
          p.tuples ? p.tuples->leaf(input.first) : nullptr;
      const std::string& report =
          (leaf && leaf->is_complex) ? leaf->complex_source_key : key;
      if (seen.insert(report).second)
        names += (names.empty() ? "" : ", ") + report;
    }
  }
  fail("missing data for " + names +
       "; the data must give every variable in the data block");
}
namespace {
struct ExtentScope {
  bool& flag;
  explicit ExtentScope(bool& f) : flag(f) { flag = true; }
  ~ExtentScope() { flag = false; }
};
}  // namespace
#if defined(__GNUC__) || defined(__clang__)
#define LH_COLD __attribute__((noinline, cold))
#else
#define LH_COLD
#endif

LH_COLD void Lowering::bind_declared_shape(const std::string& key,
                                           const mir::SizedType& type,
                                           const mir::detail::TupleLeaf* leaf) {
  std::vector<int64_t> dims;
  try {
    ExtentScope extents(data_extent_scope);
    dims = sized_dims(type);
  } catch (const CompileError&) {
    return;
  }
  if (leaf && leaf->is_complex) {
    const std::string& src_key = leaf->complex_source_key;
    if (!data.has(src_key)) return;
    const DataMap::Entry& src = data.at(src_key);
    int64_t half = 1;
    for (int64_t d : dims) {
      if (d < 0) fail("negative extent for data " + src_key, type.raw);
      half *= d;
    }
    DataMap::Entry part;
    part.dims = dims;
    if (half == 0) {
      if (!src.r.empty() || !src.i.empty())
        fail("data variable " + src_key +
                 " has non-empty values for zero-size complex variable",
             type.raw);
      reshaped_data->set(key, std::move(part));
      return;
    }
    std::vector<int64_t> expected = dims;
    expected.push_back(2);
    check_declared_dims(VarStage::Data, src_key, expected, src, false);
    const std::vector<double>* vals = &src.r;
    std::vector<double> promoted;
    if (vals->empty() && !src.i.empty()) {
      promoted.assign(src.i.begin(), src.i.end());
      vals = &promoted;
    }
    if (static_cast<int64_t>(vals->size()) != 2 * half)
      fail("complex data variable " + src_key + " has " +
               std::to_string(vals->size()) + " values, expected " +
               std::to_string(2 * half),
           type.raw);
    const size_t offset = leaf->is_imag ? static_cast<size_t>(half) : 0u;
    part.r.assign(vals->begin() + static_cast<std::ptrdiff_t>(offset),
                  vals->begin() + static_cast<std::ptrdiff_t>(offset + half));
    reshaped_data->set(key, std::move(part));
    return;
  }
  const bool int_declared = type.base == "SInt" ||
                            (type.base == "SArray" && type.elem_base == "SInt");
  std::optional<DataMap::Entry> value = declared_shape_value(
      dims, int_declared, data.has(key) ? &data.at(key) : nullptr, [&] {
        return leaf ? mir::detail::reader_order(*leaf, dims)
                    : std::vector<size_t>{};
      });
  if (value) reshaped_data->set(key, std::move(*value));
}
LH_COLD void Lowering::bind_data(const mir::Program& p) {
  std::set<std::string> input_names;
  bool all_inputs_bound = true;
  bool use_prebound = debug_env("STANLI_NO_DATA_PRELOAD") == nullptr;
  for (const auto& [name, type] : p.input_vars) {
    input_names.insert(name);
    // A tuple's leaf is read under its CmdStan key.
    const std::string& key = mir::detail::data_key(p, name);
    bind_declared_shape(key, type, p.tuples ? p.tuples->leaf(name) : nullptr);
    if (!data_entry(key)) {
      all_inputs_bound = false;
      continue;
    }
    // DataMap does not have the Stan schema, so JSON values spelled with
    // integer tokens carry an int mirror even when the declaration is
    // real. Reconstruct the typed value directly, without copying an
    // irrelevant mirror for a large real matrix.
    const DataMap::Entry& src = *data_entry(key);
    if (!use_prebound) {
      td_env[name] = src;
      continue;
    }
    DataMap::Entry dst;
    const bool want_int = type.base == "SInt" ||
                          (type.base == "SArray" && type.elem_base == "SInt");
    dst.is_int = want_int;
    dst.r = src.r;
    dst.dims = src.dims;
    if (want_int) {
      if (!src.i.empty()) {
        dst.i = src.i;
      } else if (!src.r.empty()) {
        // Preserve the checked error behavior for malformed data instead of
        // silently truncating real values here.
        use_prebound = false;
      }
    }
    td_env[name] = std::move(dst);
  }
  use_prebound = use_prebound && all_inputs_bound;
  if (use_prebound) {
    // The generated reconstruction allocated the MIR-declared shape and
    // copied exactly that many flat elements. Normalize to the same shape;
    // a malformed length or a size that cannot be computed, such as a
    // negative one, falls back to the declaration-order checked path.
    ExtentScope extents(data_extent_scope);
    try {
      for (const auto& [name, type] : p.input_vars) {
        DataMap::Entry& dst = td_env.at(name);
        if (static_cast<int64_t>(dst.r.size()) !=
            sized_len(type, nullptr, nullptr, name)) {
          use_prebound = false;
          break;
        }
        dst.dims.clear();
        if (type.base != "SInt" && type.base != "SReal")
          for (const auto& d : type.dims) dst.dims.push_back(eval_int(d));
      }
    } catch (const std::exception&) {
      use_prebound = false;
    }
  }
  if (use_prebound) {
    // Preserve declaration geometry explicitly so checks on an empty outer
    // array still see its trailing vector/matrix extents, which JSON []
    // cannot represent.
    for (const auto& input : p.input_vars) {
      const std::string& name = input.first;
      td_decl_dims[name] = td_env.at(name).dims;
    }
  }
  auto record = [&](const std::string& name, const mir::SizedType& type) {
    if (type.base == "SInt") return;
    DeclView sh;
    sh.len = sized_len(type, nullptr, nullptr, name);
    sh.si = view_of(type);
    decls[name] = sh;
  };
  std::map<std::string, const mir::SizedType*> input_types;
  {
    // Record each input's view now, for a program whose prepare_data does
    // not declare it. A size that cannot be computed yet is reported at
    // the input's declaration below, in CmdStan's order.
    ExtentScope extents(data_extent_scope);
    for (const auto& [name, type] : p.input_vars) {
      input_types[name] = &type;
      try {
        record(name, type);
      } catch (const std::exception&) {
      }
    }
  }
  std::set<std::string> checked;
  const auto check_input = [&](const std::string& name) {
    if (!checked.insert(name).second) return;
    const std::string& key = mir::detail::data_key(p, name);
    if (!data_entry(key)) report_missing_data(p);
    validate_data_dims(key, *input_types.at(name));
  };
  bool all_inputs_valid_upfront = use_prebound;
  if (all_inputs_valid_upfront) {
    ExtentScope extents(data_extent_scope);
    try {
      for (const auto& [name, type] : p.input_vars) {
        const std::string& key = mir::detail::data_key(p, name);
        if (!data_entry(key)) {
          all_inputs_valid_upfront = false;
          break;
        }
        validate_data_dims(key, type);
      }
    } catch (const std::exception&) {
      all_inputs_valid_upfront = false;
    }
  }

  // Higher-order calls in transformed data are values-only (no autodiff).
  const bool saved_in_wa = in_write_array;
  in_write_array = true;
  ScopeExit restore_wa{[&] { in_write_array = saved_in_wa; }};

  const auto apply_prepare_result = [&](const ir::PrepareDataResult& res) {
    if (res.used_rng) out.transformed_data_draws = true;
    std::vector<double> out_buf;
    std::vector<size_t> out_offsets;
    if (res.needs_run && res.program) {
      const int64_t total_out = res.program->n_outputs();
      out_buf.resize(static_cast<size_t>(total_out), 0.0);
      ir::StanLirRunner runner(res.program, /*allow_native=*/false);
      runner.forward_values(nullptr, out_buf.empty() ? nullptr : out_buf.data(),
                            &td_rng);
      out_offsets.reserve(res.program->outs.size());
      size_t off = 0;
      for (const ir::LiveOut& lo_out : res.program->outs) {
        out_offsets.push_back(off);
        off += static_cast<size_t>(lo_out.len);
      }
    }
    for (const ir::PrepareDataOutput& ov : res.outputs) {
      std::vector<double> graph_vals;
      if (ov.known) {
        graph_vals = ov.known_values;
      } else if (ov.output_index >= 0 && res.program) {
        const size_t idx = static_cast<size_t>(ov.output_index);
        const size_t off = out_offsets[idx];
        const size_t len = static_cast<size_t>(res.program->outs[idx].len);
        graph_vals.assign(
            out_buf.begin() + static_cast<std::ptrdiff_t>(off),
            out_buf.begin() + static_cast<std::ptrdiff_t>(off + len));
      }
      DataMap::Entry entry = entry_from_graph(ov.view, std::move(graph_vals));
      td_decl_dims[ov.name] = entry.dims;
      td_env[ov.name] = std::move(entry);
      if (!(ov.view.kind == ViewKind::Flat && ov.view.is_int)) {
        DeclView dv;
        dv.len = ov.view.len;
        dv.si.kind = ov.view.kind;
        dv.si.rows = ov.view.rows;
        dv.si.cols = ov.view.cols;
        if (ov.view.kind == ViewKind::Array)
          dv.si.shape = shape_pool->intern(ov.view.dims, ov.view.leaf);
        decls[ov.name] = dv;
      }
    }
  };

  const auto make_prepare_opts = [&](const std::set<std::string>* skip_prebound,
                                     bool fold_reals, bool with_fallback_int) {
    ir::PrepareDataOptions opts;
    opts.funs = &fun_defs;
    opts.allow_rng = true;
    opts.rng = &td_rng;
    opts.suppress_print = false;
    opts.fold_reals = fold_reals;
    opts.propto = propto_ctx;
    opts.refuse_propto = true;
    opts.skip_prebound_inputs = skip_prebound;
    opts.input_names = &input_names;
    opts.bind_data = [this](const std::string& name, ir::OuterValue* ov,
                            std::vector<double>* values) {
      return bind_td_entry(name, ov, values);
    };
    opts.read_data = [this](const std::string& key, DataMap::Entry* dst) {
      const DataMap::Entry* found = data_entry(key);
      if (!found) return false;
      *dst = *found;
      return true;
    };
    opts.higher_order = [this](const mir::Expr& x, ir::RegionCalls& c,
                               ir::RegionValue* out_val) {
      return region_higher_order(x, c, out_val);
    };
    if (with_fallback_int) {
      opts.fallback_int = [this](const mir::Expr& x, long* out_val) {
        auto evaluated = eval_via_stanlir(x, /*allow_rng=*/false,
                                          /*suppress_print=*/false);
        if (!evaluated || !evaluated->is_int || evaluated->i.size() != 1)
          return false;
        *out_val = evaluated->i[0];
        return true;
      };
    }
    return opts;
  };

  enum class PrepFlow { Next, Break, Continue };
  std::function<PrepFlow(const std::vector<mir::Stmt>&, size_t, size_t,
                         const std::set<std::string>*)>
      exec_prepare_slice;
  exec_prepare_slice =
      [&](const std::vector<mir::Stmt>& stmts, size_t start, size_t end,
          const std::set<std::string>* skip_prebound) -> PrepFlow {
    size_t pos = start;
    while (pos < end) {
      ir::PrepareDataOptions opts =
          make_prepare_opts(skip_prebound, /*fold_reals=*/false,
                            /*with_fallback_int=*/false);
      ir::PrepareDataResult res =
          ir::lower_mir_prepare_data(stmts, pos, end, opts);
      if (res.ok) {
        apply_prepare_result(res);
        return PrepFlow::Next;
      }
      if (!res.recoverable_refusal) fail(res.why);
      const size_t k = res.refused_stmt_index;
      if (k > pos) {
        ir::PrepareDataResult prefix =
            ir::lower_mir_prepare_data(stmts, pos, k, opts);
        if (!prefix.ok) fail(prefix.why);
        apply_prepare_result(prefix);
        pos = k;
        continue;
      }
      const mir::Stmt& st = stmts[pos];
      if (st.kind == mir::Stmt::SList || st.kind == mir::Stmt::Block) {
        const PrepFlow flow =
            exec_prepare_slice(st.body, 0, st.body.size(), nullptr);
        if (flow != PrepFlow::Next) return flow;
        ++pos;
        continue;
      }
      if (st.kind == mir::Stmt::IfElse) {
        if (!st.body.empty()) {
          auto cond = eval_via_stanlir(st.cond, /*allow_rng=*/true);
          if (!cond || cond->r.empty())
            fail("if condition in transformed data could not be evaluated",
                 st.raw);
          const size_t arm = cond->r[0] != 0.0 ? 0 : 1;
          if (arm < st.body.size()) {
            const PrepFlow flow =
                exec_prepare_slice(st.body, arm, arm + 1, nullptr);
            if (flow != PrepFlow::Next) return flow;
          }
        }
        ++pos;
        continue;
      }
      if (st.kind == mir::Stmt::For) {
        const long lo = eval_int_via_stanlir(st.lower, /*allow_rng=*/true);
        for (int64_t iv = lo;
             iv <= eval_int_via_stanlir(st.upper, /*allow_rng=*/true); ++iv) {
          DataMap::Entry lv;
          lv.is_int = true;
          lv.i = {static_cast<int>(iv)};
          lv.r = {static_cast<double>(iv)};
          td_env[st.loopvar] = std::move(lv);
          const PrepFlow flow =
              exec_prepare_slice(st.body, 0, st.body.size(), nullptr);
          if (flow == PrepFlow::Break) break;
        }
        td_env.erase(st.loopvar);
        ++pos;
        continue;
      }
      if (st.kind == mir::Stmt::While) {
        int64_t guard = 0;
        while (true) {
          if (++guard > 100000000) fail("while loop did not terminate");
          auto cond = eval_via_stanlir(st.cond, /*allow_rng=*/true);
          if (!cond || cond->r.empty())
            fail("while condition in transformed data could not be evaluated",
                 st.raw);
          if (cond->r[0] == 0.0) break;
          const PrepFlow flow =
              exec_prepare_slice(st.body, 0, st.body.size(), nullptr);
          if (flow == PrepFlow::Break) break;
        }
        ++pos;
        continue;
      }
      if (st.kind == mir::Stmt::Break) return PrepFlow::Break;
      if (st.kind == mir::Stmt::Continue) return PrepFlow::Continue;
      if (st.kind == mir::Stmt::Skip) {
        ++pos;
        continue;
      }
      ir::PrepareDataOptions retry_opts =
          make_prepare_opts(skip_prebound, /*fold_reals=*/true,
                            /*with_fallback_int=*/true);
      ir::PrepareDataResult retry =
          ir::lower_mir_prepare_data(stmts, pos, pos + 1, retry_opts);
      if (!retry.ok) fail(retry.why);
      apply_prepare_result(retry);
      ++pos;
    }
    return PrepFlow::Next;
  };

  // CmdStan reads the data block in declaration order: it computes each
  // variable's sizes, checks that the variable is there and has those dims,
  // and checks its constraints before it moves to the next variable. When all
  // inputs already passed pre-check, run the whole section as one StanLIR VM
  // chunk; otherwise flush before each input declaration so prints and checks
  // happen in exact CmdStan order.
  if (all_inputs_valid_upfront) {
    exec_prepare_slice(p.prepare_data, 0, p.prepare_data.size(), &input_names);
  } else {
    size_t seg_start = 0;
    const std::set<std::string>* skip = use_prebound ? &input_names : nullptr;
    for (size_t i = 0; i < p.prepare_data.size(); ++i) {
      const mir::Stmt& st = p.prepare_data[i];
      if (st.kind == mir::Stmt::Decl && input_names.count(st.decl_id)) {
        if (i > seg_start)
          exec_prepare_slice(p.prepare_data, seg_start, i, skip);
        {
          ExtentScope extents(data_extent_scope);
          record(st.decl_id, st.decl_type);
          check_input(st.decl_id);
        }
        seg_start = use_prebound ? i + 1 : i;
      }
    }
    if (seg_start < p.prepare_data.size())
      exec_prepare_slice(p.prepare_data, seg_start, p.prepare_data.size(),
                         skip);
  }
  if (!all_inputs_valid_upfront) {
    ExtentScope extents(data_extent_scope);
    for (const auto& input : p.input_vars) check_input(input.first);
  }
  // Drop block-scoped locals after prepare_data ends, so a later local of the
  // same name cannot start from transformed data's last value for it.
  prepared_names = input_names;
  const auto top_level = [&](const auto& self, const mir::Stmt& st) -> void {
    if (st.kind == mir::Stmt::Decl) prepared_names.insert(st.decl_id);
    if (st.kind == mir::Stmt::SList)
      for (const auto& k : st.body) self(self, k);
  };
  for (const auto& st : p.prepare_data) top_level(top_level, st);
  for (auto it = td_env.begin(); it != td_env.end();)
    it = prepared_names.count(it->first) ? std::next(it) : td_env.erase(it);
  for (auto it = decls.begin(); it != decls.end();)
    it = prepared_names.count(it->first) ? std::next(it) : decls.erase(it);
  for (auto& [name, e] : td_env) {
    if (e.is_int && e.i.size() == 1 && e.dims.empty()) int_env[name] = e.i[0];
  }
  int_env_data = int_env;
}
CompiledModel::ParamView Lowering::parameter_view(const mir::Stmt& s, int slot,
                                                  int64_t len) {
  using Naming = CompiledModel::ParamView::Naming;
  CompiledModel::ParamView view{parameter_name(s.decl_id), slot, len};
  if (view.name != s.decl_id) view.binding = s.decl_id;
  if (s.decl_type.base == "SReal" || s.decl_type.base == "SInt" ||
      s.decl_type.base == "SComplex") {
    view.naming = Naming::Scalar;
    return view;
  }
  view.naming = Naming::Container;
  std::vector<int64_t> dims;
  for (const auto& dim : s.decl_type.dims) dims.push_back(eval_int(dim));
  int64_t declared_len = 1;
  for (int64_t dim : dims) declared_len *= dim;
  if (declared_len != len)
    fail("constrained shape does not match its flattened length", s.raw);
  const bool matrix_storage =
      s.decl_type.base == "SMatrix" ||
      (s.decl_type.base == "SArray" && s.decl_type.elem_base == "SMatrix");
  view.set_serial_layout(std::move(dims), matrix_storage);
  if (matrix_storage) {
    view.naming = Naming::Matrix;
    view.rows = view.dims.at(view.dims.size() - 2);
  }
  return view;
}
LH_COLD Lowering::ParamShape Lowering::param_shape(
    const mir::SizedType& type, const mir::Transform& tr,
    const std::vector<mir::Expr>& read_dims, const std::string& raw) {
  ParamShape shape;
  std::vector<int64_t>& declared_dims = shape.declared_dims;
  declared_dims = sized_dims(type);
  ViewKind& leaf = shape.leaf;
  leaf =
      type.base == "SArray" ? leaf_kind(type.elem_base) : leaf_kind(type.base);
  const size_t leaf_dims = static_cast<size_t>(leaf_rank(leaf));
  if (declared_dims.size() < leaf_dims)
    fail("parameter declaration has incomplete leaf dimensions", raw);
  const std::vector<int64_t> outer_dims(declared_dims.begin(),
                                        declared_dims.end() - leaf_dims);
  int64_t& n_batch = shape.n_batch;
  n_batch = checked_product(outer_dims, "parameter batch");

  // Unstructured transforms use FnReadParam's declared raw shape. A
  // structured leaf replaces only its innermost dimensions below; the
  // outer array geometry remains declaration-owned and orthogonal.
  std::vector<int64_t>& raw_dims = shape.raw_dims;
  for (const auto& d : read_dims) raw_dims.push_back(eval_int(d));
  std::vector<int64_t> expected_read_dims = declared_dims;
  if (tr.kind == mir::Transform::CholeskyCorr ||
      tr.kind == mir::Transform::Correlation ||
      tr.kind == mir::Transform::Covariance) {
    if (leaf != ViewKind::Matrix || expected_read_dims.size() < 2)
      fail("matrix parameter transform has a non-matrix declaration", raw);
    expected_read_dims.pop_back();
  }
  if (raw_dims != expected_read_dims)
    fail("parameter read dimensions do not match its declaration", raw);
  int64_t& con_len = shape.con_len;
  int64_t& raw_len = shape.raw_len;
  int64_t& inner_raw = shape.inner_raw;
  int64_t& inner_con = shape.inner_con;
  int64_t& matrix_rows = shape.matrix_rows;
  int64_t& matrix_cols = shape.matrix_cols;
  con_len = checked_product(raw_dims, "parameter read shape");
  raw_len = con_len;

  auto vector_leaf = [&](int64_t free_size) {
    if (leaf != ViewKind::Vector || declared_dims.empty())
      fail("vector parameter transform has a non-vector declaration", raw);
    inner_raw = free_size;
    inner_con = declared_dims.back();
    raw_dims = outer_dims;
    raw_dims.push_back(inner_raw);
    raw_len = checked_product({n_batch, inner_raw}, "parameter raw shape");
    con_len =
        checked_product({n_batch, inner_con}, "parameter constrained shape");
  };
  // The free size of a correlation, covariance or Cholesky-factor leaf,
  // from the formula that every other transform caller shares.
  auto triangular_free_size = [&](int64_t rows, int64_t cols) {
    CallableTransformKind kind{};
    int64_t free_rows = 0, free_cols = 0;
    bool free_matrix = false;
    if (!mir::to_callable_transform(tr.kind, &kind) ||
        !free_leaf_shape(kind, rows, cols, /*is_matrix=*/true, &free_rows,
                         &free_cols, &free_matrix))
      fail("parameter free shape: invalid or overflowing extent", raw);
    return free_rows;
  };
  auto flat_matrix_leaf = [&](int64_t free_size) {
    if (leaf != ViewKind::Matrix || declared_dims.size() < 2)
      fail("matrix parameter transform has a non-matrix declaration", raw);
    matrix_rows = declared_dims[declared_dims.size() - 2];
    matrix_cols = declared_dims.back();
    inner_raw = free_size;
    inner_con =
        checked_product({matrix_rows, matrix_cols}, "parameter matrix leaf");
    raw_dims = outer_dims;
    raw_dims.push_back(inner_raw);
    raw_len = checked_product({n_batch, inner_raw}, "parameter raw shape");
    con_len =
        checked_product({n_batch, inner_con}, "parameter constrained shape");
  };

  if (tr.kind == mir::Transform::Simplex ||
      tr.kind == mir::Transform::SumToZero) {
    if (leaf == ViewKind::Vector) {
      vector_leaf(declared_dims.back() - 1);
    } else if (tr.kind == mir::Transform::SumToZero &&
               leaf == ViewKind::Matrix) {
      matrix_rows = declared_dims[declared_dims.size() - 2];
      matrix_cols = declared_dims.back();
      inner_raw = checked_product({matrix_rows - 1, matrix_cols - 1},
                                  "sum-to-zero matrix raw shape");
      inner_con = checked_product({matrix_rows, matrix_cols},
                                  "sum-to-zero matrix leaf");
      raw_dims = outer_dims;
      raw_dims.push_back(matrix_rows - 1);
      raw_dims.push_back(matrix_cols - 1);
      raw_len = checked_product({n_batch, inner_raw}, "parameter raw shape");
      con_len =
          checked_product({n_batch, inner_con}, "parameter constrained shape");
    } else {
      fail("sum-to-zero or simplex transform has an invalid declaration", raw);
    }
  } else if (tr.kind == mir::Transform::Ordered ||
             tr.kind == mir::Transform::PositiveOrdered ||
             tr.kind == mir::Transform::UnitVector) {
    if (leaf != ViewKind::Vector || declared_dims.empty())
      fail("vector parameter transform has a non-vector declaration", raw);
    vector_leaf(declared_dims.back());
  } else if (tr.kind == mir::Transform::CholeskyCorr ||
             tr.kind == mir::Transform::Correlation ||
             tr.kind == mir::Transform::Covariance) {
    if (leaf != ViewKind::Matrix || declared_dims.size() < 2)
      fail("matrix parameter transform has a non-matrix declaration", raw);
    const int64_t K = declared_dims.back();
    if (declared_dims[declared_dims.size() - 2] != K)
      fail("square matrix transform has a rectangular declaration", raw);
    flat_matrix_leaf(triangular_free_size(K, K));
  } else if (tr.kind == mir::Transform::StochasticColumn ||
             tr.kind == mir::Transform::StochasticRow) {
    if (leaf != ViewKind::Matrix || declared_dims.size() < 2)
      fail("matrix parameter transform has a non-matrix declaration", raw);
    matrix_rows = declared_dims[declared_dims.size() - 2];
    matrix_cols = declared_dims.back();
    const bool column = tr.kind == mir::Transform::StochasticColumn;
    const int64_t raw_rows = matrix_rows - (column ? 1 : 0);
    const int64_t raw_cols = matrix_cols - (column ? 0 : 1);
    inner_raw =
        checked_product({raw_rows, raw_cols}, "stochastic matrix raw shape");
    inner_con =
        checked_product({matrix_rows, matrix_cols}, "stochastic matrix leaf");
    raw_dims = outer_dims;
    raw_dims.push_back(raw_rows);
    raw_dims.push_back(raw_cols);
    raw_len = checked_product({n_batch, inner_raw}, "parameter raw shape");
    con_len =
        checked_product({n_batch, inner_con}, "parameter constrained shape");
  } else if (tr.kind == mir::Transform::CholeskyCov) {
    if (leaf != ViewKind::Matrix || declared_dims.size() < 2)
      fail("matrix parameter transform has a non-matrix declaration", raw);
    const int64_t M = declared_dims[declared_dims.size() - 2];
    const int64_t N = declared_dims.back();
    if (M < N) fail("cholesky-factor-cov rows are smaller than columns", raw);
    flat_matrix_leaf(triangular_free_size(M, N));
  }

  return shape;
}
LH_COLD void Lowering::tuple_parameter_views(
    const mir::detail::TupleLeaf& leaf) {
  using Naming = CompiledModel::ParamView::Naming;
  const TupleBlock& block = tuple_blocks.at(leaf.base);
  const std::vector<std::string>& names = tuples->leaves_of.at(leaf.base);
  const CompiledModel::UncParam* free = nullptr;
  for (const CompiledModel::UncParam& u : out.unc_params)
    if (u.name == leaf.base) free = &u;
  if (free == nullptr) fail("tuple parameter " + leaf.base + " has no block");
  // The constrained geometry has the free one's tuple structure.
  CompiledModel::UncParam constrained;
  constrained.name = leaf.base;
  for (size_t k = 0; k < names.size(); ++k) {
    const mir::detail::TupleLeaf& each = tuples->leaves.at(names[k]);
    const auto& [slot, shape] = block.constrained.at(names[k]);
    CompiledModel::UncParam::Leaf whole = free->leaves[k];
    whole.dims = shape.declared_dims;
    whole.len = shape.con_len;
    constrained.leaves.push_back(whole);
    const bool matrix = shape.leaf == ViewKind::Matrix;
    CompiledModel::ParamView view{names[k], slot, shape.con_len};
    if (shape.declared_dims.empty()) {
      view.naming = Naming::Scalar;
    } else {
      view.naming = matrix ? Naming::Matrix : Naming::Container;
      view.set_serial_layout(shape.declared_dims, matrix);
      if (matrix) view.rows = view.dims.at(view.dims.size() - 2);
    }
    out.param_leaves.push_back({-1, std::move(view), free->leaves[k].len,
                                free->leaves[k].transform, each.key});
  }
  constrained.for_each_element([&](size_t k,
                                   const std::vector<int64_t>& index) {
    const mir::detail::TupleLeaf& each = tuples->leaves.at(names[k]);
    const auto& [slot, shape] = block.constrained.at(names[k]);
    const CompiledModel::UncParam::Leaf& whole = constrained.leaves[k];
    const int64_t per = whole.len / whole.elements();
    const bool matrix = shape.leaf == ViewKind::Matrix;
    int64_t element = 0;
    std::vector<int64_t> position;
    const bool complex_matrix_index = matrix && each.is_complex &&
                                      index.size() >= 2 &&
                                      index.size() == whole.dims.size();
    const size_t row_major_end =
        complex_matrix_index ? index.size() - 2 : index.size();
    for (size_t d = 0; d < row_major_end; ++d)
      element = element * whole.dims[d] + index[d];
    if (complex_matrix_index) {
      const int64_t rows = whole.dims[index.size() - 2];
      const int64_t cols = whole.dims[index.size() - 1];
      element = element * (rows * cols) + index[index.size() - 1] * rows +
                index[index.size() - 2];
    }
    for (size_t d = 0; d < index.size(); ++d) position.push_back(index[d] + 1);
    auto named = mir::detail::output_name(leaf.base, &each, position);
    if (!named) fail("cannot name a column of tuple parameter " + leaf.base);
    CompiledModel::ParamView view{std::move(named->name), slot, per};
    view.variable = std::move(named->variable);
    view.index = std::move(named->index);
    view.binding = names[k];
    const std::vector<int64_t> own(
        whole.dims.begin() + (std::ptrdiff_t)index.size(), whole.dims.end());
    if (own.empty()) {
      view.naming = Naming::Scalar;
    } else {
      view.naming = matrix ? Naming::Matrix : Naming::Container;
      view.set_serial_layout(own, matrix);
      if (matrix) view.rows = own.at(own.size() - 2);
    }
    if (element != 0 || index.size() > 0) {
      std::vector<int64_t> order((size_t)per);
      for (int64_t j = 0; j < per; ++j)
        order[(size_t)j] = element * per + view.storage_index(j);
      view.storage_order = std::move(order);
    }
    out.views.push_back(std::move(view));
  });
}
bool Lowering::scalar_shape_query(const mir::Expr& e) {
  if (e.name == "FnLength") return true;
  const BuiltinSpec* query =
      shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::ShapeQuery);
  return query != nullptr && query->shape_query != BuiltinShapeQueryKind::Dims;
}
long Lowering::answer_shape_query(const mir::Expr& e, const SlotInfo& si,
                                  int64_t len) {
  const BuiltinSpec* query =
      shaped_builtin_spec(e.name == "FnLength" ? "size" : e.name, 1,
                          BuiltinShapePolicy::ShapeQuery);
  try {
    return (long)builtin_shape_query(
               *query, view_argument_shape(si, len, BuiltinArgumentKind::Real))
        .front();
  } catch (const std::invalid_argument& error) {
    fail(e.name + ": " + error.what(), e.raw);
  }
}
long Lowering::eval_int(const mir::Expr& e) {
  if (e.kind == mir::Expr::LitInt) return e.lit_i;
  if (e.kind == mir::Expr::Var && fun_defs.empty()) {
    auto it = int_env.find(e.name);
    if (it != int_env.end()) return it->second;
  }
  if (const unsigned effects = expr_effects(e)) {
    if (!data_extent_scope || effects != kMessageEffect)
      fail("effectful expression cannot be used as a compile-time integer",
           e.raw);
    return eval_int_via_stanlir(e);
  }
  switch (e.kind) {
    case mir::Expr::LitInt:
      return e.lit_i;
    case mir::Expr::Var: {
      auto it = int_env.find(e.name);
      if (it != int_env.end()) return it->second;
      DataMap::Entry* en = td_find(e.name);
      if (en && en->is_int && en->i.size() == 1) return en->i[0];
      fail("size expression needs unknown int " + e.name);
    }
    case mir::Expr::Indexed: {
      // O1 can leave an empty Indexed wrapper around a fully composed
      // integer access, just as it does for real-valued expressions.
      if (e.args.size() == 1) return eval_int(e.args[0]);
      const DataMap::Entry* en =
          e.args[0].kind == mir::Expr::Var ? td_find(e.args[0].name) : nullptr;
      bool all_single = en && en->is_int;
      // A computed base, such as the result of a user function call.
      std::optional<DataMap::Entry> computed;
      if (e.args[0].kind != mir::Expr::Var &&
          (computed = try_eval_pure(e.args[0]))) {
        en = &*computed;
        all_single = en->is_int || en->i.empty();
      }
      const size_t stored = !en ? 0 : en->is_int ? en->i.size() : en->r.size();
      for (size_t k = 1; all_single && k < e.args.size(); ++k)
        all_single = e.args[k].kind == mir::Expr::IndexSingle;
      const size_t rank = en ? std::max<size_t>(en->dims.size(), 1) : 0;
      if (all_single && e.args.size() - 1 == rank) {
        size_t offset = 0, stride = 1;
        for (size_t d = 0; d < rank; ++d) {
          const int64_t extent =
              en->dims.empty() ? (int64_t)stored : en->dims[d];
          const long index = eval_int(e.args[d + 1].args[0]);
          if (index < 1 || index > extent)
            reject(MessageError::OutOfRange,
                   index_out_of_range_message("array[uni, ...] index", extent,
                                              index),
                   e.raw);
          offset += (size_t)(index - 1) * stride;
          stride *= (size_t)extent;
        }
        if (offset >= stored) fail("integer index storage", e.raw);
        return en->is_int ? en->i[offset] : static_cast<long>(en->r[offset]);
      }
      // An index outside a local array's declared extent is Stan's error
      // whatever the array holds, so it needs no values.
      if (const auto dl = e.args[0].kind == mir::Expr::Var
                              ? decls.find(e.args[0].name)
                              : decls.end();
          !en && dl != decls.end() && is_array(dl->second.si)) {
        const std::vector<int64_t>& dims = array_shape(dl->second.si).dims;
        for (size_t d = 0; d < dims.size() && d + 1 < e.args.size() &&
                           e.args[d + 1].kind == mir::Expr::IndexSingle;
             ++d) {
          const long index = eval_int(e.args[d + 1].args[0]);
          if (index < 1 || index > dims[d])
            reject(MessageError::OutOfRange,
                   index_out_of_range_message("array[uni, ...] index", dims[d],
                                              index),
                   e.raw);
        }
      }
      // dims(x)[k] and friends: evaluate the base as a compile-time
      // sequence, then index it.
      {
        std::vector<int> vals = const_ints(e.args[0]);
        if (e.args.size() == 2 && e.args[1].kind == mir::Expr::IndexSingle) {
          const long ix = eval_int(e.args[1].args[0]);
          if (ix >= 1 && (size_t)ix <= vals.size()) return vals[ix - 1];
        }
      }
      fail("unsupported int index expression", e.raw);
    }
    case mir::Expr::TernaryIf: {
      if (e.args.size() != 3)
        fail("malformed conditional size expression", e.raw);
      const bool condition = eval_int(e.args[0]) != 0;
      return eval_int(e.args[condition ? 1 : 2]);
    }
    case mir::Expr::EOr: {
      if (e.args.size() != 2) fail("malformed logical size expression", e.raw);
      return eval_int(e.args[0]) != 0 || eval_int(e.args[1]) != 0;
    }
    case mir::Expr::EAnd: {
      if (e.args.size() != 2) fail("malformed logical size expression", e.raw);
      return eval_int(e.args[0]) != 0 && eval_int(e.args[1]) != 0;
    }
    case mir::Expr::FunApp:
      if (const FunctionSpec* function = function_spec(e);
          function != nullptr && function->builtin() != nullptr &&
          function->builtin()->shape == BuiltinShapePolicy::Elementwise &&
          function->result() == FunctionArgumentKind::Integer) {
        const BuiltinSpec& spec = *function->builtin();
        if (spec.arity == 1 && !builtin_argument_is_integer(spec, 0)) {
          const std::vector<double> value = const_values(e.args[0]);
          if (value.size() != 1)
            fail(e.name + ": expected a scalar argument", e.raw);
          return evaluate_real_to_integer_builtin(spec, value[0]);
        }
        if (spec.arity == 1)
          return evaluate_integer_unary_builtin(
              spec, static_cast<int>(eval_int(e.args[0])));
        if (spec.arity == 2)
          return evaluate_integer_binary_builtin(
              spec, static_cast<int>(eval_int(e.args[0])),
              static_cast<int>(eval_int(e.args[1])));
        fail(e.name + ": unsupported integer builtin arity", e.raw);
      }
      if (const mir::ExtremaCall extrema = mir::extrema_call(e);
          extrema.surface == mir::ExtremaSurface::IntPair) {
        const long a = eval_int(e.args[0]), b = eval_int(e.args[1]);
        return extrema.kind == mir::ExtremaKind::Max ? std::max(a, b)
                                                     : std::min(a, b);
      }
      if (e.name == "sum" && e.args.size() == 1) {
        int acc = 0;
        for (int v : const_ints(e.args[0])) acc = int_arith(IntOp::Add, acc, v);
        return acc;
      }
      // Stock stanc's --O1 folds an integer a * b + c into fma(a, b, c).
      if (e.name == "fma" && e.args.size() == 3 &&
          std::all_of(e.args.begin(), e.args.end(), [](const mir::Expr& a) {
            return mir::is_unsized(a, mir::UnsizedLeaf::Int);
          }))
        return int_arith(
            IntOp::Add,
            int_arith(IntOp::Mul, static_cast<int>(eval_int(e.args[0])),
                      static_cast<int>(eval_int(e.args[1]))),
            static_cast<int>(eval_int(e.args[2])));
      if (const BuiltinSpec* pred =
              e.args.size() == 2 ? shaped_builtin_spec(
                                       e.name, 2, BuiltinShapePolicy::Predicate)
                                 : nullptr) {
        const auto scalar = [&](const mir::Expr& arg) -> double {
          if (mir::is_unsized(arg, mir::UnsizedLeaf::Int))
            return (double)eval_int(arg);
          if (auto evaluated = try_eval_pure(arg)) {
            if (evaluated->r.size() == 1) return evaluated->r[0];
          }
          fail("comparison operand is not known data", arg.raw);
        };
        const double lhs = scalar(e.args[0]), rhs = scalar(e.args[1]);
        return evaluate_predicate_builtin(*pred, lhs, rhs);
      }
      // Shape queries on a data variable answer from its declared view
      // before the interpreter, which cannot recover vector orientation.
      if (scalar_shape_query(e) && e.args.size() == 1 &&
          e.args[0].kind == mir::Expr::Var) {
        auto dl = decls.find(e.args[0].name);
        if (dl != decls.end())
          return answer_shape_query(e, dl->second.si, dl->second.len);
        // A name td_env knows but decls does not: the scalar `int` input, which
        // has no declared view. The data_only branch below does not catch
        // it, because a shape query in a real-valued context is not
        // data_only (`real p = size(n)` in transformed parameters).
        if (td_find(e.args[0].name)) {
          try {
            return eval_int_via_stanlir(e);
          } catch (const CompileError&) {
          }
        }
      }
      // Anything else data-only that StanLIR can evaluate (sum of an
      // int array in a size expression, etc.).
      if (e.data_only) {
        try {
          return eval_int_via_stanlir(e);
        } catch (const CompileError&) {
        }
      }
      // A user function of integers: its arguments may be known only here
      // (a shape of a parameter, an int formal), so pass them as literals.
      if (e.fn_lib == mir::Expr::Lib::UserDefined &&
          std::all_of(e.args.begin(), e.args.end(), [](const mir::Expr& a) {
            return mir::is_unsized(a, mir::UnsizedLeaf::Int);
          })) {
        mir::Expr call = e;
        for (mir::Expr& a : call.args) {
          const long value = eval_int(a);
          a.kind = mir::Expr::LitInt;
          a.lit_i = value;
          a.args.clear();
          a.data_only = true;
        }
        call.data_only = true;
        return eval_int_via_stanlir(call);
      }
      fail("unsupported int size function " + e.name, e.raw);
    default:
      fail("unsupported size expression", e.raw);
  }
}
int64_t Lowering::sized_len(const mir::SizedType& t, int64_t* rows,
                            int64_t* cols, const std::string& var) {
  if (t.base == "SInt" || t.base == "SReal") return 1;
  if (t.base == "SVector" || t.base == "SRowVector") {
    const int64_t n = eval_int(t.dims[0]);
    if (n < 0) fail("negative vector extent", t.raw);
    return n;
  }
  if (t.base == "SMatrix") {
    const int64_t r = eval_int(t.dims[0]), c = eval_int(t.dims[1]);
    if (r < 0 || c < 0) fail("negative matrix extent", t.raw);
    if (rows) *rows = r;
    if (cols) *cols = c;
    return checked_product({r, c}, "matrix shape");
  }
  const std::string where = var.empty() ? "" : " (in variable " + var + ")";
  if (mir::is_complex(t))
    fail("complex numbers are not supported yet" + where, t.raw);
  if (t.base == "SArray") return checked_product(sized_dims(t), "array shape");
  fail("this variable type is not supported yet" + where, t.raw);
}
SlotInfo Lowering::view_of(const mir::SizedType& t) {
  SlotInfo si;
  if (t.base == "SVector")
    si.kind = ViewKind::Vector;
  else if (t.base == "SRowVector")
    si.kind = ViewKind::RowVector;
  else if (t.base == "SMatrix") {
    si.kind = ViewKind::Matrix;
    si.rows = eval_int(t.dims[0]);
    si.cols = eval_int(t.dims[1]);
  } else if (t.base == "SArray") {
    const std::vector<int64_t> dims = sized_dims(t);
    si.kind = ViewKind::Array;
    si.shape = shape_pool->intern(dims, leaf_kind(t.elem_base));
  }
  return si;
}
void Lowering::validate_view(const SlotInfo& si, int64_t len,
                             const std::string& what) {
  if (is_array(si) != (si.shape != 0))
    fail(what + ": array kind and shape id disagree");
  if (si.kind == ViewKind::Flat) {
    if (len != 1) fail(what + ": flat logical value is not a scalar");
    return;
  }
  if (is_matrix(si)) {
    if (checked_product({si.rows, si.cols}, what) != len)
      fail(what + ": matrix extents do not match storage length");
    return;
  }
  if (is_array(si)) {
    if (checked_product(array_shape(si).dims, what) != len)
      fail(what + ": array extents do not match storage length");
    return;
  }
}
void Lowering::validate_view(const SlotInfo& si, int64_t len, const char* kind,
                             const std::string& name) {
  // Scalars and matrices are checked here without building the message;
  // anything else, and any view that fails, takes the full check.
  if (is_array(si) == (si.shape != 0)) {
    if (si.kind == ViewKind::Flat && len == 1) return;
    if (is_matrix(si) && si.rows >= 0 && si.cols >= 0 &&
        (si.cols == 0 ||
         si.rows <= std::numeric_limits<int64_t>::max() / si.cols) &&
        si.rows * si.cols == len)
      return;
    if (si.kind != ViewKind::Flat && !is_matrix(si) && !is_array(si)) return;
  }
  validate_view(si, len, kind + name);
}
bool Lowering::missing_input(const mir::Expr& e) {
  if (e.kind == mir::Expr::Var)
    return !td_env.count(e.name) && !int_env.count(e.name);
  if (e.kind == mir::Expr::EAnd || e.kind == mir::Expr::EOr ||
      e.kind == mir::Expr::TernaryIf)
    return !e.args.empty() && missing_input(e.args[0]);
  if (e.kind == mir::Expr::FunApp &&
      (e.fn_lib == mir::Expr::Lib::Internal || mir::higher_order_call(e)))
    return false;
  for (const auto& arg : e.args)
    if (missing_input(arg)) return true;
  return false;
}
Lowering::LogicalDims Lowering::logical_dims(const SlotInfo& si, int64_t len,
                                             const std::string& what) {
  if (si.kind == ViewKind::Flat) {
    if (si.shape != 0 || len != 1) fail(what + ": malformed scalar view");
    return {1, 1};
  }
  if (is_vector(si)) return {len, 1};
  if (is_row_vector(si)) return {1, len};
  if (is_matrix(si)) {
    if (checked_product({si.rows, si.cols}, what) != len)
      fail(what + ": malformed matrix view");
    return {si.rows, si.cols};
  }
  fail(what + ": array values do not have one rows/cols view");
}
std::optional<DataMap::Entry> Lowering::try_eval_interpreter(
    const mir::Expr& e) {
  if (expr_effectful(e)) return std::nullopt;
  // Unknown variables are an ordinary answer to a speculative probe, not
  // an evaluation error.
  if (missing_input(e)) return std::nullopt;
  try {
    return eval_via_stanlir(e, /*allow_rng=*/false, data_extent_scope);
  } catch (const CompileError&) {
    return std::nullopt;
  } catch (const std::domain_error&) {
    return std::nullopt;
  } catch (const std::invalid_argument&) {
    return std::nullopt;
  } catch (const std::out_of_range&) {
    return std::nullopt;
  }
}
Lowering::StaticProbe<Lowering::StaticSelector> Lowering::try_static_selector(
    const mir::Expr& index, int64_t extent) {
  if (index.kind == mir::Expr::IndexAll)
    return {StaticProbeState::Known, {extent, false}, {}};
  if (index.kind == mir::Expr::IndexSingle && index.args.size() == 1) {
    const auto at = try_static_int(index.args[0]);
    if (at.state == StaticProbeState::Invalid) return {at.state, {}, at.error};
    // A single index drops its dimension whichever element it selects.
    if (at.state != StaticProbeState::Known)
      return {StaticProbeState::Known, {1, true}, {}};
    if (at.value < 1 || at.value > extent)
      return {
          StaticProbeState::Invalid, {}, "static matrix index out of bounds"};
    return {StaticProbeState::Known, {1, true}, {}};
  }
  if ((index.kind == mir::Expr::IndexBetween && index.args.size() == 2) ||
      (index.kind == mir::Expr::IndexUpfrom && index.args.size() == 1)) {
    const auto lo = try_static_int(index.args[0]);
    if (lo.state != StaticProbeState::Known) return {lo.state, {}, lo.error};
    std::optional<int64_t> upper;
    if (index.kind == mir::Expr::IndexBetween) {
      const auto hi = try_static_int(index.args[1]);
      if (hi.state != StaticProbeState::Known) return {hi.state, {}, hi.error};
      upper = hi.value;
    }
    // Both matrix axes follow the same rule.
    const RangeSelection range = resolve_range_selector(
        SelectorSite::MatrixRow, extent, lo.value, upper);
    if (!range.ok())
      return {
          StaticProbeState::Invalid, {}, "static matrix range out of bounds"};
    return {StaticProbeState::Known, {range.count, false}, {}};
  }
  if (index.kind == mir::Expr::IndexMulti && index.args.size() == 1) {
    auto evaluated = try_eval_interpreter(index.args[0]);
    if (!evaluated) return {};
    if (!evaluated->is_int || evaluated->i.size() != evaluated->r.size())
      return {StaticProbeState::Invalid,
              {},
              "static matrix gather index is not integer data"};
    for (int at : evaluated->i)
      if (at < 1 || at > extent)
        return {StaticProbeState::Invalid,
                {},
                "static matrix gather index out of bounds"};
    return {StaticProbeState::Known,
            {static_cast<int64_t>(evaluated->i.size()), false},
            {}};
  }
  return {};
}
// The shape of whichever operand carries one, like the binaries.
Lowering::StaticProbe<Lowering::StaticView> Lowering::try_static_broadcast_view(
    const mir::Expr& e) {
  for (const mir::Expr& arg : e.args) {
    if (mir::type_spelling(arg.unsized) != mir::type_spelling(e.unsized))
      continue;
    const auto view = try_static_view(arg);
    if (view.state == StaticProbeState::Known) return view;
  }
  return {};
}
Lowering::StaticProbe<Lowering::StaticView> Lowering::try_static_view(
    const mir::Expr& e) {
  if (e.kind == mir::Expr::Var) {
    auto declaration = decls.find(e.name);
    if (declaration != decls.end())
      return {StaticProbeState::Known,
              {declaration->second.len, declaration->second.si},
              {}};
    return {};
  }
  if (e.kind == mir::Expr::FunApp) {
    if (e.name == "FnMakeRowVec" && !e.args.empty() &&
        std::all_of(e.args.begin(), e.args.end(), [](const mir::Expr& a) {
          return mir::language_scalar(a);
        })) {
      SlotInfo si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector});
      return {StaticProbeState::Known, {(int64_t)e.args.size(), si}, {}};
    }
    if ((e.name == "rep_vector" || e.name == "rep_row_vector") &&
        e.args.size() == 2 && mir::language_scalar(e.args[0])) {
      const auto n = try_static_int(e.args[1]);
      if (n.state != StaticProbeState::Known || n.value < 0) return {};
      SlotInfo si = view_of(mir::UnsizedView{
          0, e.name == "rep_vector" ? mir::UnsizedLeaf::Vector
                                    : mir::UnsizedLeaf::RowVector});
      return {StaticProbeState::Known, {n.value, si}, {}};
    }
    if (e.name == "rep_matrix" && e.args.size() == 3 &&
        mir::language_scalar(e.args[0])) {
      const auto m = try_static_int(e.args[1]);
      const auto n = try_static_int(e.args[2]);
      if (m.state != StaticProbeState::Known ||
          n.state != StaticProbeState::Known || m.value < 0 || n.value < 0)
        return {};
      return {StaticProbeState::Known,
              {checked_product({m.value, n.value}, "rep_matrix"),
               matrix_view(m.value, n.value)},
              {}};
    }
    if ((e.name == "transpose" || e.name == "Transpose__") &&
        e.args.size() == 1) {
      auto base = try_static_view(e.args[0]);
      if (base.state != StaticProbeState::Known) return base;
      std::swap(base.value.si.rows, base.value.si.cols);
      if (is_vector(base.value.si))
        base.value.si.kind = ViewKind::RowVector;
      else if (is_row_vector(base.value.si))
        base.value.si.kind = ViewKind::Vector;
      return base;
    }
    // Elementwise and WholeValue calls preserve their argument's geometry,
    // so a unary one answers with its argument's view and a binary one with
    // the broadcast of its arguments' views.
    const BuiltinSpec* elementwise = shaped_builtin_spec(
        e.name, e.args.size(), BuiltinShapePolicy::Elementwise);
    if (elementwise == nullptr && e.args.size() == 1)
      elementwise =
          shaped_builtin_spec(e.name, 1, BuiltinShapePolicy::WholeValue);
    if (elementwise != nullptr && e.args.size() == 1)
      return try_static_view(e.args[0]);
    const bool scalar_factor =
        e.args.size() == 2 &&
        (mir::language_scalar(e.args[0]) || mir::language_scalar(e.args[1]));
    if (elementwise != nullptr || (e.name == "fma" && e.args.size() == 3) ||
        ((e.name == "Times__" || e.name == "multiply") && scalar_factor))
      return try_static_broadcast_view(e);
  }
  if (e.kind != mir::Expr::Indexed || e.args.size() < 2 || e.args.size() > 3)
    return {};
  const auto base = try_static_view(e.args[0]);
  if (base.state != StaticProbeState::Known)
    return {base.state, {}, base.error};
  if (!is_matrix(base.value.si)) return {};

  const auto rows = try_static_selector(e.args[1], base.value.si.rows);
  if (rows.state != StaticProbeState::Known)
    return {rows.state, {}, rows.error};
  StaticProbe<StaticSelector> cols{
      StaticProbeState::Known, {base.value.si.cols, false}, {}};
  if (e.args.size() == 3)
    cols = try_static_selector(e.args[2], base.value.si.cols);
  if (cols.state != StaticProbeState::Known)
    return {cols.state, {}, cols.error};

  const bool rd = rows.value.drops_dimension;
  const bool cd = cols.value.drops_dimension;
  StaticView out;
  out.len = checked_product({rows.value.count, cols.value.count},
                            "static matrix subview");
  if (!rd && !cd) {
    if (!mir::is_unsized(e, mir::UnsizedLeaf::Matrix))
      return {StaticProbeState::Invalid,
              {},
              "static matrix subview has an inconsistent result type"};
    out.si = matrix_view(rows.value.count, cols.value.count);
  } else if (rd && !cd) {
    if (!mir::is_unsized(e, mir::UnsizedLeaf::RowVector))
      return {StaticProbeState::Invalid,
              {},
              "static matrix row has an inconsistent result type"};
    out.si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::RowVector});
  } else if (!rd && cd) {
    if (!mir::is_unsized(e, mir::UnsizedLeaf::Vector))
      return {StaticProbeState::Invalid,
              {},
              "static matrix column has an inconsistent result type"};
    out.si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Vector});
  } else {
    if (!mir::is_unsized(e, mir::UnsizedLeaf::Real))
      return {StaticProbeState::Invalid,
              {},
              "static matrix element has an inconsistent result type"};
    out.si = view_of(mir::UnsizedView{0, mir::UnsizedLeaf::Real});
  }
  return {StaticProbeState::Known, out, {}};
}
Lowering::StaticProbe<int64_t> Lowering::try_static_shape_query(
    const mir::Expr& e) {
  if (!is_shape_query(e)) return {};
  const auto view = try_static_view(e.args[0]);
  if (view.state != StaticProbeState::Known) return {view.state, 0, view.error};
  const StaticView& v = view.value;
  if (is_array(v.si)) {
    const ArrayShape& shape = array_shape(v.si);
    if (e.name == "size" || e.name == "FnLength")
      return {StaticProbeState::Known, shape.dims.front(), {}};
    if (e.name == "num_elements") return {StaticProbeState::Known, v.len, {}};
    return {StaticProbeState::Invalid, 0,
            e.name + " is undefined for an array value"};
  }
  const LogicalDims dims = logical_dims(v.si, v.len, e.name);
  if (e.name == "rows") return {StaticProbeState::Known, dims.rows, {}};
  if (e.name == "cols") return {StaticProbeState::Known, dims.cols, {}};
  return {StaticProbeState::Known, v.len, {}};
}
// Replace only shape queries proven from immutable logical geometry.  The
// walk is lazy across Stan's short-circuit forms: an invalid subview in a
// dead RHS/arm must not become a bind-time error merely because this probe
// visited it.
bool Lowering::specialize_static_shapes(mir::Expr* e) {
  bool changed = false;
  if (e->kind == mir::Expr::EAnd || e->kind == mir::Expr::EOr) {
    if (e->args.size() != 2) return false;
    changed = specialize_static_shapes(&e->args[0]);
    auto lhs = try_eval_interpreter(e->args[0]);
    if (!lhs || lhs->r.size() != 1) return changed;
    const bool value = lhs->r[0] != 0.0;
    const bool reaches_rhs = e->kind == mir::Expr::EAnd ? value : !value;
    if (reaches_rhs) changed |= specialize_static_shapes(&e->args[1]);
    return changed;
  }
  if (e->kind == mir::Expr::TernaryIf) {
    if (e->args.size() != 3) return false;
    changed = specialize_static_shapes(&e->args[0]);
    auto condition = try_eval_interpreter(e->args[0]);
    if (!condition || condition->r.size() != 1) return changed;
    const size_t arm = condition->r[0] != 0.0 ? 1 : 2;
    changed |= specialize_static_shapes(&e->args[arm]);
    return changed;
  }
  if (is_shape_query(*e)) {
    const auto value = try_static_shape_query(*e);
    if (value.state == StaticProbeState::Invalid) fail(value.error, e->raw);
    if (value.state == StaticProbeState::Known) {
      if (value.value < std::numeric_limits<int>::min() ||
          value.value > std::numeric_limits<int>::max())
        fail("static shape query exceeds the Stan integer range", e->raw);
      mir::Expr literal;
      literal.kind = mir::Expr::LitInt;
      literal.lit_i = static_cast<long>(value.value);
      literal.unsized = {0, mir::UnsizedLeaf::Int};
      literal.data_only = true;
      literal.raw = e->raw;
      *e = std::move(literal);
      return true;
    }
  }
  for (mir::Expr& arg : e->args) changed |= specialize_static_shapes(&arg);
  return changed;
}
std::vector<double> Lowering::const_values(const mir::Expr& e) {
  if (expr_effectful(e))
    fail("effectful expression cannot be demanded at compile time", e.raw);
  if (auto evaluated = try_eval_pure(e)) {
    DataMap::Entry en = std::move(*evaluated);
    return en.r;
  }
  fail("value must be known at compile time: " +
           (e.kind == mir::Expr::Var ? e.name : ("<" + e.name + ">")),
       e.raw);
}
std::vector<int> Lowering::const_ints(const mir::Expr& e) {
  if (expr_effectful(e))
    fail("effectful expression cannot be demanded as compile-time integers",
         e.raw);
  if (auto evaluated = try_eval_pure(e)) {
    DataMap::Entry en = std::move(*evaluated);
    if (en.is_int) return en.i;
    std::vector<int> out;
    for (double d : en.r) out.push_back((int)d);
    return out;
  }
  std::vector<int> out;
  for (double d : const_values(e)) out.push_back((int)d);
  return out;
}
unsigned Lowering::expr_effects(const mir::Expr& e) {
  if (e.kind == mir::Expr::LitInt || e.kind == mir::Expr::LitReal) return 0;
  if (e.kind == mir::Expr::Var) {
    if (fun_defs.empty()) return 0;
    if (const mir::FunDef* callback = mir::find_function(fun_defs, e))
      return fun_effects(mir::function_key(*callback));
    return 0;
  }
  unsigned effects = 0;
  if (e.kind == mir::Expr::FunApp) {
    if (mir::stateful_intrinsic_kind(e)) effects |= kStatefulEffect;
    if (e.fn_suffix == mir::FnSuffix::Rng) effects |= kRngEffect;
    if (e.fn_lib == mir::Expr::Lib::UserDefined)
      effects |= fun_effects(mir::function_key(e));
    if (mir::is_reduce_sum(e) && reduce_sum_effectful(e))
      effects |= kStatefulEffect;
  }
  for (const auto& a : e.args) effects |= expr_effects(a);
  return effects;
}
unsigned Lowering::fun_effects(const std::string& name) {
  auto memo = effectful_cache.find(name);
  if (memo != effectful_cache.end()) return memo->second;

  // Recursion is not itself an observable effect.  Walk the complete
  // reachable call graph for this query, treating an edge back into the
  // active component as already being examined.  Memoize a node only when
  // its walk reached no function above it on the active path: inside an
  // effectful recursive component, a node's answer can depend on statements
  // that an outer frame has not visited yet.
  std::map<std::string, size_t> visiting;  // active path, name -> depth
  size_t highest_reached = SIZE_MAX;
  std::function<unsigned(const std::string&)> visit_fun;
  std::function<unsigned(const mir::Expr&)> visit_expr;
  std::function<unsigned(const mir::Stmt&)> visit_stmt;

  visit_fun = [&](const std::string& called) -> unsigned {
    auto known = effectful_cache.find(called);
    if (known != effectful_cache.end()) return known->second;
    const size_t depth = visiting.size();
    const auto [active, fresh] = visiting.emplace(called, depth);
    if (!fresh) {
      highest_reached = std::min(highest_reached, active->second);
      return 0;
    }
    const size_t outer_reached = highest_reached;
    highest_reached = SIZE_MAX;
    unsigned found = 0;
    auto f = fun_defs.find(called);
    if (f != fun_defs.end())
      for (const auto& s : f->second->body) found |= visit_stmt(s);
    visiting.erase(called);
    if (highest_reached >= depth) effectful_cache[called] = found;
    highest_reached = std::min(outer_reached, highest_reached);
    return found;
  };

  visit_expr = [&](const mir::Expr& e) -> unsigned {
    unsigned found = 0;
    if (mir::stateful_intrinsic_kind(e)) found |= kStatefulEffect;
    if (e.kind == mir::Expr::FunApp && e.fn_suffix == mir::FnSuffix::Rng)
      found |= kRngEffect;
    if (e.kind == mir::Expr::FunApp && e.fn_lib == mir::Expr::Lib::UserDefined)
      found |= visit_fun(mir::function_key(e));
    if (e.kind == mir::Expr::Var)
      if (const mir::FunDef* callback = mir::find_function(fun_defs, e))
        found |= visit_fun(mir::function_key(*callback));
    if (mir::is_reduce_sum(e)) {
      if (e.args.empty() || e.args[0].kind != mir::Expr::Var) {
        found |= kStatefulEffect;
      } else {
        const mir::FunDef* partial = mir::find_function(fun_defs, e.args[0]);
        if (partial == nullptr)
          found |= kStatefulEffect;
        else if (visit_fun(mir::function_key(*partial)))
          found |= kStatefulEffect;
      }
    }
    for (const auto& a : e.args) found |= visit_expr(a);
    return found;
  };

  visit_stmt = [&](const mir::Stmt& s) -> unsigned {
    unsigned found = 0;
    if (s.kind == mir::Stmt::TargetPE) found |= kStatefulEffect;
    if (message_action(mir::internal_name(s))) found |= kMessageEffect;
    if (const auto call = mir::user_defined_statement_call(s))
      found |= visit_expr(*call);
    for (const auto& e : s.fn_args) found |= visit_expr(e);
    if (s.has_init) found |= visit_expr(s.init);
    found |= visit_expr(s.rhs) | visit_expr(s.target) | visit_expr(s.lower) |
             visit_expr(s.upper) | visit_expr(s.cond);
    for (const auto& e : s.lhs_idx) found |= visit_expr(e);
    for (const auto& child : s.body) found |= visit_stmt(child);
    return found;
  };

  return visit_fun(name);
}

#undef LH_COLD

}  // namespace lower_detail
}  // namespace stanli
