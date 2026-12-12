// compile_model: MIR to the compiled model. The host (lower_host.hpp)
// prepares the data and lower_direct lowers log_prob and write_array to one
// StanLIR program each.
#include "lower_host.hpp"

#include "build_id.hpp"
#include <stanli/debug_switch.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/large_stack.hpp>
#include <stanli/threading.hpp>

#include <stan/math/rev/core/chainablestack.hpp>

#include <cstring>

namespace stanli {

using namespace lower_detail;

namespace {

std::string fallback_items(const CompiledModel& cm) {
  std::string items;
  for (const std::string& note : cm.interpreter_fallbacks)
    items += (items.empty() ? "" : "; ") + note;
  return items;
}

std::string report_request() {
  return "Please report this at https://github.com/seantalts/stanli/issues "
         "with this message and the model. stanli build " +
         std::string(runtime_build_id()) + ".";
}

// Whether a user function can reach itself through calls, directly or
// through other functions. Any spelling of a defined function's key counts
// as a call, which includes a callback passed to a higher-order function.
bool has_recursive_functions(const mir::Program& p) {
  std::map<std::string, std::set<std::string>> callees;
  for (const mir::FunDef& f : p.fun_defs) callees[mir::function_key(f)];
  for (const mir::FunDef& f : p.fun_defs) {
    std::set<std::string>& out = callees[mir::function_key(f)];
    const auto called = [&](const std::string& key) {
      if (callees.count(key)) out.insert(key);
    };
    std::function<void(const mir::Expr&)> expr = [&](const mir::Expr& e) {
      called(mir::function_key(e));
      for (const mir::Expr& arg : e.args) expr(arg);
    };
    std::function<void(const mir::Stmt&)> stmt = [&](const mir::Stmt& s) {
      if (!s.fn_name.empty()) called(mir::function_key(s));
      mir::for_each_expr(s, expr);
      for (const mir::Stmt& child : s.body) stmt(child);
    };
    for (const mir::Stmt& s : f.body) stmt(s);
  }
  // Depth-first search for a back edge: 1 is on the current path, 2 done.
  std::map<std::string, int> state;
  std::function<bool(const std::string&)> cycle = [&](const std::string& f) {
    int& here = state[f];
    if (here) return here == 1;
    here = 1;
    for (const std::string& g : callees[f])
      if (cycle(g)) return true;
    state[f] = 2;
    return false;
  };
  for (const auto& [f, unused] : callees)
    if (cycle(f)) return true;
  return false;
}

// The inverse parameter transforms. Nothing is interpreted here: the
// section runs only when a caller actually supplies constrained starting
// values, so a model nobody inits by name never pays for a bound expression
// this build cannot evaluate.
CompiledModel::TransformInits transform_inits_of(
    const CompiledModel& cm, const std::shared_ptr<mir::Program>& prog,
    std::shared_ptr<const std::map<std::string, DataMap::Entry>> env) {
  // The inverse parameter transforms. Nothing is interpreted here: the
  // section runs only when a caller actually supplies constrained starting
  // values, so a model nobody inits by name never pays for a bound
  // expression this build cannot evaluate.
  CompiledModel::TransformInits ti;
  std::vector<InitParam> params;
  for (const CompiledModel::ParamLeaf& leaf : cm.param_leaves) {
    const CompiledModel::ParamView& view = cm.leaf_view(leaf);
    InitParam p;
    p.name = view.key();
    p.key = leaf.init_key;
    p.dims = view.dims;
    p.constrained_len = view.len;
    p.free_len = leaf.free_len;
    // The leaf is the unit the arena keeps contiguous inside each
    // element of the surrounding array. An innermost matrix is one
    // whatever the transform is -- the arena stores it column-major
    // while a serial init lists it first-index-fastest, and an
    // elementwise transform over an array of matrices has to cross that
    // permutation too. Otherwise only a structured transform has a leaf;
    // an elementwise one treats each value on its own, which for a
    // vector or a plain array is the same enumeration either way.
    p.leaf_rank = view.matrix_storage                   ? 2
                  : is_structured_check(leaf.transform) ? 1
                                                        : 0;
    if ((size_t)p.leaf_rank > p.dims.size()) {
      ti.truncated = view.name +
                     " declares fewer dimensions than its "
                     "transform needs";
      break;
    }
    params.push_back(std::move(p));
  }
  if (!ti.truncated)
    ti.interp = std::make_shared<InitInterp>(prog, env, std::move(params));
  return ti;
}

}  // namespace

CompiledModel compile_model(const std::string& mir_text, const DataMap& data,
                            unsigned seed) {
  return compile_model(mir_text, data, seed, CompileOptions{});
}
CompiledModel compile_model(const std::string& mir_text, const DataMap& data,
                            unsigned seed, const CompileOptions& options) {
  std::optional<stan::math::ChainableStack> autodiff_stack_of_caller;
  if (thread_safe_build() && stan::math::ChainableStack::instance_ == nullptr)
    autodiff_stack_of_caller.emplace();
  // The program without the Jacobian is a second compile of a model that
  // was reported already.
  const bool report_enabled =
      options.include_jacobian &&
      (options.execution_report || execution_reporting_enabled());
  ExecutionTrace execution_trace;
  std::optional<ExecutionTraceScope> execution_scope;
  if (report_enabled) execution_scope.emplace(execution_trace);
  if (options.reduce_sum_threads < 1 || options.reduce_sum_min_chunk_ns < 0 ||
      options.reduce_sum_max_chunks < 1)
    throw std::invalid_argument("invalid reduce_sum compilation options");
  const char* prep_env = debug_env("STANLI_PROFILE_PREP");
  PrepTrace prep(prep_env && prep_env[0] != '0');
  PassDumper dumper = options.dump_passes.empty()
                          ? PassDumper(debug_env("STANLI_DUMP_PASSES"),
                                       debug_env("STANLI_DUMP_STAGES"))
                          : PassDumper(options.dump_passes.c_str(),
                                       options.dump_stages.c_str());
  if (dumper.enabled()) dumper.write("mir", "mir.txt", mir_text);
  const auto compile_time = prep.start();
  // Shared because the interpreted write_array fallback, when needed,
  // keeps the generate_quantities statements and UDF bodies alive for the
  // model's whole life.
  const auto parse_time = prep.start();
  auto prog = std::make_shared<mir::Program>(decode_program(mir_text));
  if (needs_large_stack(prog->nesting) ||
      (can_move_to_large_stack() && has_recursive_functions(*prog))) {
    try {
      run_on_large_stack([&] { prog.reset(); });
      return run_on_large_stack(
          [&] { return compile_model(mir_text, data, seed, options); });
    } catch (const NestingTooDeep& e) {
      throw CompileError(e.what());
    }
  }
  prep.plain("compile", "parse_mir", parse_time, PrepTrace::Extra::MirBytes,
             static_cast<int64_t>(mir_text.size()));
  Lowering lo(data, prep, dumper, "log_prob", WaRng(seed));
  lo.compile_options = options;
  if (const char* refuse = std::getenv("STANLI_NO_INTERPRETER");
      refuse != nullptr && refuse[0] != '\0' && std::strcmp(refuse, "0") != 0)
    lo.compile_options.allow_interpreter = false;
  // Every model lowers directly from MIR to one StanLIR program per entry
  // point (lower_direct.cpp); MirInterp runs only transformed data and the
  // constrained inits.
  CompiledModel cm = lower_direct(lo, *prog, lo.compile_options);
  for (const mir::OutputVar& out : prog->output_vars)
    if (!out.annotations.empty())
      cm.annotations.emplace_back(out.name, out.annotations);
  cm.transform_inits = transform_inits_of(
      cm, prog,
      std::make_shared<const std::map<std::string, DataMap::Entry>>(
          std::move(lo.td.env())));
  prep.plain("compile", "total", compile_time);
  prep.report();
  cm.execution_report = report_enabled;
  if (report_enabled) {
    execution_trace.check();
    emit_diagnostic(execution_report(cm, &execution_trace));
  }
  return cm;
}

namespace {

// The names of free values with logical shape `dims`, after `prefix`.
// Structured matrix leaves are flat in `dims`, so a simplex contributes K-1
// indices and a structured matrix its flat raw width.
void append_free_names(const std::string& prefix,
                       const std::vector<int64_t>& dims, int64_t len,
                       std::vector<std::string>& out) {
  int64_t prod = 1;
  bool sane = true;
  for (int64_t d : dims) {
    if (d < 0) sane = false;
    prod *= d;
  }
  if (sane && prod == len && !dims.empty()) {
    // Last-index-major, the way Stan serializes everything: the FIRST
    // index varies fastest, so matrix[2,3] m is m.1.1, m.2.1, m.1.2, ...
    std::vector<int64_t> idx(dims.size(), 0);
    for (int64_t k = 0; k < len; ++k) {
      std::string s = prefix;
      for (size_t d = 0; d < idx.size(); ++d)
        s += "." + std::to_string(idx[d] + 1);
      out.push_back(std::move(s));
      for (size_t d = 0; d < idx.size(); ++d) {
        if (++idx[d] < dims[d]) break;
        idx[d] = 0;
      }
    }
    return;
  }
  if (dims.empty() && len == 1) {
    out.push_back(prefix);
    return;
  }
  for (int64_t i = 0; i < len; ++i)
    out.push_back(prefix + "." + std::to_string(i + 1));
}

}  // namespace

void CompiledModel::UncParam::append_names(
    std::vector<std::string>& out) const {
  if (leaves.empty()) return append_free_names(name, dims, len, out);
  // A tuple element is named by each array index before a slot and the
  // slot after ':', then its own free values: g.2.1:2.3.
  for_each_element([&](size_t k, const std::vector<int64_t>& index) {
    const Leaf& leaf = leaves[k];
    std::string prefix = name;
    size_t used = 0;
    for (const auto& [before, component] : leaf.path) {
      for (; used < before; ++used)
        prefix += "." + std::to_string(index[used] + 1);
      prefix += ":" + std::to_string(component);
    }
    const std::vector<int64_t> own(leaf.dims.begin() + (std::ptrdiff_t)used,
                                   leaf.dims.end());
    append_free_names(prefix, own, leaf.len / leaf.elements(), out);
  });
}

std::string interpreter_error(const CompiledModel& cm) {
  return "stanli: the MIR interpreter is not allowed (allow_interpreter is "
         "false, or STANLI_NO_INTERPRETER is set) and parts of this model "
         "have no compiled path: " +
         fallback_items(cm) +
         ". Allow it to run them through the MIR interpreter, which is far "
         "slower. " +
         report_request();
}

std::string interpreter_warning(const CompiledModel& cm) {
  if (cm.interpreter_fallbacks.empty()) return "";
  return "stanli: parts of this model have no compiled path and run through "
         "the MIR interpreter, which is far slower: " +
         fallback_items(cm) + ". " + report_request() +
         " Set STANLI_NO_INTERPRETER=1 to refuse such models.";
}

}  // namespace stanli
