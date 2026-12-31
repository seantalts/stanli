#include <stanli/function.hpp>

#if __has_include(<stanli/capi.h>)
#include <stanli/capi.h>
#define STANLI_FUNCTION_HAS_CAPI 1
#else
// Source-only consumers may deliberately omit the separately exported C API
// while compiling runtime/src/*.cpp as a library. Function::from_mir remains
// usable there; only the convenience constructor from Stan source is absent.
#define STANLI_FUNCTION_HAS_CAPI 0
#endif
#include <stanli/container_shape.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/message_sink.hpp>

#include "lower_host.hpp"
#include "mir_desugar_complex.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void put_err(char* err, size_t err_len, const std::string& what) {
  if (err == nullptr || err_len == 0) return;
  std::strncpy(err, what.c_str(), err_len - 1);
  err[err_len - 1] = '\0';
}

size_t leaf_rank(stanli::mir::UnsizedLeaf leaf) {
  using Leaf = stanli::mir::UnsizedLeaf;
  switch (leaf) {
    case Leaf::Int:
    case Leaf::Real:
      return 0;
    case Leaf::Vector:
    case Leaf::RowVector:
      return 1;
    case Leaf::Matrix:
      return 2;
    case Leaf::Complex:
    case Leaf::ComplexVector:
    case Leaf::ComplexRowVector:
    case Leaf::ComplexMatrix:
      throw std::runtime_error(
          "complex numbers are not supported yet in function arguments");
    case Leaf::Unknown:
      throw std::runtime_error("function has unknown argument type");
  }
  throw std::runtime_error("function has invalid argument type");
}

int64_t checked_elements(const std::vector<int64_t>& dims,
                         const std::string& name) {
  int64_t n = 1;
  for (int64_t dim : dims) {
    if (dim < 0)
      throw std::runtime_error("argument '" + name +
                               "' has a negative dimension");
    if (dim != 0 && n > std::numeric_limits<int64_t>::max() / dim)
      throw std::runtime_error("argument '" + name + "' is too large");
    n *= dim;
  }
  return n;
}

// Why `value` cannot be the argument `name`, or nothing when it can.
std::optional<std::string> argument_mismatch(
    const std::string& name, const stanli::mir::UnsizedView& view,
    const stanli::DataMap::Entry& value) {
  using Leaf = stanli::mir::UnsizedLeaf;
  const size_t rank = static_cast<size_t>(view.depth) + leaf_rank(view.leaf);
  if (value.dims.size() != rank)
    return "argument '" + name + "' has rank " +
           std::to_string(value.dims.size()) + ", expected " +
           std::to_string(rank);
  const int64_t expected = checked_elements(value.dims, name);
  if (value.r.size() != static_cast<size_t>(expected))
    return "argument '" + name + "' storage does not match its dimensions";
  if (view.leaf == Leaf::Int) {
    if (!value.is_int) return "argument '" + name + "' must be integer";
    if (value.i.size() != static_cast<size_t>(expected))
      return "integer argument '" + name + "' has no matching integer storage";
  }
  return std::nullopt;
}

void validate_argument(const std::string& name,
                       const stanli::mir::UnsizedView& view,
                       const stanli::DataMap::Entry& value) {
  if (auto why = argument_mismatch(name, view, value))
    throw std::runtime_error(*why);
}

bool is_complex_leaf(stanli::mir::UnsizedLeaf leaf) {
  using Leaf = stanli::mir::UnsizedLeaf;
  return leaf == Leaf::Complex || leaf == Leaf::ComplexVector ||
         leaf == Leaf::ComplexRowVector || leaf == Leaf::ComplexMatrix;
}

struct FunctionCandidate {
  const stanli::mir::FunDef* def = nullptr;
  std::string original_key;
  std::vector<std::pair<std::string, std::string>> complex_pairs;
};

bool named(const FunctionCandidate& c, std::string_view requested) {
  return c.def->name == requested || c.original_key == requested;
}

std::optional<std::string> extra_argument_error(
    const stanli::mir::FunDef& f, const stanli::DataMap& arguments) {
  if (arguments.entries().size() <= f.arg_names.size()) return std::nullopt;
  for (const auto& [k, _] : arguments.entries()) {
    if (std::find(f.arg_names.begin(), f.arg_names.end(), k) ==
        f.arg_names.end())
      return "unexpected argument '" + k + "'";
  }
  return std::nullopt;
}

std::optional<std::string> complex_pair_mismatch(
    const FunctionCandidate& c, const stanli::DataMap& arguments) {
  for (const auto& [re_name, im_name] : c.complex_pairs) {
    if (!arguments.has(re_name) || !arguments.has(im_name)) continue;
    if (arguments.at(re_name).dims != arguments.at(im_name).dims)
      return "complex argument halves '" + re_name + "' and '" + im_name +
             "' must have matching dimensions";
  }
  return std::nullopt;
}

const FunctionCandidate* select_function(
    const std::vector<FunctionCandidate>& candidates,
    const std::string& requested, const stanli::DataMap* arguments) {
  // An explicitly resolved signature, e.g. foo(real,vector) or foo(complex),
  // selects one definition using its pre-desugaring Stan signature.
  for (const auto& c : candidates)
    if (c.original_key == requested) return &c;
  if (arguments == nullptr) {
    if (candidates.size() == 1) return &candidates.front();
    throw std::runtime_error("Stan function '" + requested +
                             "' is overloaded; use a resolved signature");
  }

  std::vector<const FunctionCandidate*> matches;
  std::string refusals;
  int best_promotions = std::numeric_limits<int>::max();
  for (const auto& c : candidates) {
    const stanli::mir::FunDef* f = c.def;
    std::optional<std::string> why;
    int promotions = 0;
    for (size_t i = 0; i < f->arg_names.size() && !why; ++i) {
      if (!arguments->has(f->arg_names[i])) {
        why = "no argument '" + f->arg_names[i] + "'";
        break;
      }
      const auto& value = arguments->at(f->arg_names[i]);
      why = argument_mismatch(f->arg_names[i], f->arg_views[i], value);
      // Match stanc's ordinary numeric promotion preference: an integer
      // argument selects an integer overload ahead of a real overload.
      if (value.is_int &&
          f->arg_views[i].leaf == stanli::mir::UnsizedLeaf::Real)
        ++promotions;
    }
    if (!why) why = extra_argument_error(*f, *arguments);
    if (!why) why = complex_pair_mismatch(c, *arguments);
    if (why) {
      refusals += "; " + f->name + ": " + *why;
      continue;
    }
    if (promotions < best_promotions) {
      best_promotions = promotions;
      matches.clear();
    }
    if (promotions == best_promotions) matches.push_back(&c);
  }
  if (matches.size() == 1) return matches.front();
  if (matches.empty())
    throw std::runtime_error("no overload of Stan function '" + requested +
                             "' matches the arguments" + refusals);
  throw std::runtime_error(
      "arguments ambiguously match overloaded Stan function '" + requested +
      "'; use a resolved signature");
}

// Values remain runtime inputs. Only integer formals and complete dimensions
// specialize a program; promotion has already happened before this boundary.
struct FunctionKey {
  const stanli::mir::FunDef* definition = nullptr;
  std::vector<std::vector<int64_t>> dims;
  std::vector<std::vector<int>> integers;
  size_t fingerprint() const {
    size_t hash = std::hash<const stanli::mir::FunDef*>{}(definition);
    const auto mix = [&](size_t value) {
      hash ^= value + (size_t)0x9e3779b9 + (hash << 6) + (hash >> 2);
    };
    const auto mix_all = [&](const auto& seq) {
      for (const auto& v : seq) {
        mix(v.size());
        for (auto x : v) mix(std::hash<decltype(x)>{}(x));
      }
    };
    mix_all(dims);
    mix_all(integers);
    return hash;
  }
  bool operator==(const FunctionKey& other) const {
    return definition == other.definition && dims == other.dims &&
           integers == other.integers;
  }
};

struct FunctionPlan {
  std::shared_ptr<const stanli::ir::StanLirProgram> program;
  // For each real argument: its index and, when its serialized order differs
  // from graph order, the graph position of each serialized value.
  struct MappedInput {
    size_t argument;
    std::vector<int> order;
  };
  // One logical return value (0 for void, 1 for ordinary, N for tuple).
  struct Output {
    // Serialized position k of this output reads graph position order[k]
    // within this output's slice; empty when the orders agree.
    std::vector<int> order;
    std::vector<int64_t> dims;
    int64_t len = 0;
    bool integer = false;
  };
  std::vector<MappedInput> inputs;
  std::vector<Output> outputs;
  bool ok = false;
  std::string refusal;
  size_t storage = 0;
};

struct Refusal {
  std::string why;
};

bool direct_function_view(const stanli::mir::UnsizedView& view) {
  using Leaf = stanli::mir::UnsizedLeaf;
  return view.leaf == Leaf::Real || view.leaf == Leaf::Int ||
         view.leaf == Leaf::Vector || view.leaf == Leaf::RowVector ||
         view.leaf == Leaf::Matrix;
}

// The graph position of each serialized value of a container with `dims`
// and `depth` array levels, or nothing when the two orders agree.
std::vector<int> graph_positions(const std::vector<int64_t>& dims, int depth,
                                 size_t len) {
  if (depth == 0 || dims.size() <= 1) return {};
  std::vector<int> positions(len);
  std::iota(positions.begin(), positions.end(), 0);
  positions = stanli::serialized_container_order(positions, dims, depth);
  for (size_t k = 0; k < len; ++k)
    if (positions[k] != (int)k) return positions;
  return {};
}

void apply_order(const double* src, double* dst, size_t n,
                 const std::vector<int>& order, bool gather) {
  if (order.empty()) {
    std::copy(src, src + n, dst);
    return;
  }
  for (size_t k = 0; k < n; ++k)
    (gather ? dst[k] : dst[order[k]]) = (gather ? src[order[k]] : src[k]);
}

std::shared_ptr<const FunctionPlan> compile_function(
    const stanli::mir::FunDef& definition,
    const std::map<std::string, const stanli::mir::FunDef*>& functions,
    const std::vector<stanli::DataMap::Entry>& values,
    bool fold_reals = false) {
  using namespace stanli;
  auto out = std::make_shared<FunctionPlan>();
  auto reset_refusal = [&](const std::string& why) {
    *out = FunctionPlan{};
    out->refusal = why;
    out->storage = sizeof(FunctionPlan) + out->refusal.size();
  };
  try {
    for (const auto& result_type : definition.results)
      if (!direct_function_view(result_type))
        throw Refusal{
            "standalone return has unsupported or missing type metadata"};
    std::vector<RhsArg> args;
    args.reserve(values.size());
    for (size_t k = 0; k < values.size(); ++k) {
      const auto& value = values[k];
      const auto& view = definition.arg_views[k];
      if (!direct_function_view(view))
        throw Refusal{"standalone argument has unsupported type metadata"};
      RhsArg arg;
      arg.is_int = view.leaf == mir::UnsizedLeaf::Int;
      arg.len = (int)value.r.size();
      if (arg.is_int) arg.ints.assign(value.i.begin(), value.i.end());
      if (view.depth != 0) arg.dims = value.dims;
      if (view.depth == 0 && view.leaf == mir::UnsizedLeaf::Matrix) {
        arg.rows = value.dims[0];
        arg.cols = value.dims[1];
      }
      if (fold_reals && !value.r.empty()) {
        arg.reals.resize(value.r.size());
        apply_order(value.r.data(), arg.reals.data(), value.r.size(),
                    graph_positions(value.dims, view.depth, value.r.size()),
                    false);
      }
      args.push_back(std::move(arg));
    }
    ir::LowerResult lowered = ir::compile_standalone_function(
        definition, functions, args, fold_reals, false,
        lower_detail::standalone_higher_order_hook(functions));
    if (!lowered.ok) throw Refusal{lowered.why};
    if (lowered.out_views.size() != definition.results.size())
      throw Refusal{
          "standalone program returned an unexpected number of values"};
    int64_t total_out_len = 0;
    size_t order_storage = 0;
    out->outputs.reserve(definition.results.size());
    for (size_t k = 0; k < definition.results.size(); ++k) {
      const auto& result_type = definition.results[k];
      const ir::OuterValue& result = lowered.out_views[k];
      FunctionPlan::Output item;
      item.integer = result_type.leaf == mir::UnsizedLeaf::Int;
      item.len = result.len;
      if (result.kind == ViewKind::Array)
        item.dims = result.dims.empty() ? std::vector<int64_t>{result.len}
                                        : result.dims;
      else if (result.kind == ViewKind::Matrix)
        item.dims = {result.rows, result.cols};
      else if (result.kind == ViewKind::Vector ||
               result.kind == ViewKind::RowVector)
        item.dims = {result.len};
      const size_t result_rank =
          static_cast<size_t>(result_type.depth) + leaf_rank(result_type.leaf);
      if (item.dims.size() != result_rank)
        throw Refusal{
            "standalone result disagrees with its typed logical view"};
      item.order = graph_positions(item.dims, result_type.depth,
                                   static_cast<size_t>(result.len));
      order_storage += item.order.size() * sizeof(int);
      total_out_len += result.len;
      out->outputs.push_back(std::move(item));
    }
    const auto& program = *lowered.program;
    // Real arguments reach the program by formal name. The lowerer omits
    // formals that the body never reads or that concrete specialization folded.
    for (const auto& in : program.ins) {
      const auto it = std::find(definition.arg_names.begin(),
                                definition.arg_names.end(), in.name);
      const size_t k = static_cast<size_t>(it - definition.arg_names.begin());
      if (it == definition.arg_names.end() ||
          (size_t)in.len != values[k].r.size())
        throw Refusal{"standalone live-in does not match an argument"};
      out->inputs.push_back(
          {k, graph_positions(values[k].dims, definition.arg_views[k].depth,
                              values[k].r.size())});
    }
    if (program.n_outputs() != total_out_len)
      throw Refusal{"standalone program has an unexpected result"};
    out->program = lowered.program;
    out->storage =
        sizeof(FunctionPlan) + program.module->types.size() * sizeof(double) +
        out->outputs.size() * sizeof(FunctionPlan::Output) + order_storage;
    for (const auto& input : out->inputs)
      out->storage +=
          sizeof(FunctionPlan::MappedInput) + input.order.size() * sizeof(int);
    out->ok = true;
  } catch (const Refusal& failure) {
    reset_refusal(failure.why);
  } catch (const std::bad_alloc&) {
    throw;  // Resource exhaustion is not a reusable semantic refusal.
  } catch (const std::exception& failure) {
    reset_refusal("standalone compilation refused: " +
                  std::string(failure.what()));
  }
  return out;
}

}  // namespace

struct stanli_function {
  // Select diagnostics at handle construction, not inside the repeated call.
  bool report_execution = stanli::execution_reporting_enabled();
  bool has_print = false;
  std::shared_ptr<const stanli::mir::Program> program;
  std::string requested_name;
  // Built once, then read-only. The immutable Program owns every pointed-to
  // definition and outlives these tables. Overload winners are deliberately
  // NOT cached: type/rank/promotion validation still runs on each call.
  std::map<std::string, const stanli::mir::FunDef*> functions;
  std::vector<FunctionCandidate> candidates;
  struct CachedPlan {
    FunctionKey key;
    std::shared_ptr<const FunctionPlan> plan;
    size_t storage;
  };
  mutable std::mutex cache_mutex;
  mutable std::vector<CachedPlan> cache;
  mutable size_t cache_storage = 0;
  mutable bool cache_saturated = false;
  mutable std::optional<size_t> pending_fingerprint;
};

namespace {

struct PlanResult {
  std::shared_ptr<const FunctionPlan> plan;
  bool allow_native = true;
  std::string note;
};

std::shared_ptr<const FunctionPlan> compile_ephemeral(
    const stanli::mir::FunDef& definition,
    const std::map<std::string, const stanli::mir::FunDef*>& functions,
    const std::vector<stanli::DataMap::Entry>& values, bool fold_reals) {
  if (!fold_reals) {
    auto plan = compile_function(definition, functions, values, false);
    if (plan->ok) return plan;
  }
  return compile_function(definition, functions, values, true);
}

// Assumes function.cache_mutex is held.
std::shared_ptr<const FunctionPlan> find_cached_plan(
    const stanli_function& fn, const FunctionKey& key,
    std::optional<std::string>& refusal) {
  for (const auto& c : fn.cache)
    if (c.key == key) {
      if (c.plan->ok) return c.plan;
      refusal = c.plan->refusal;
      break;
    }
  return nullptr;
}

PlanResult resolve_plan(const stanli_function& function,
                        const stanli::mir::FunDef& definition,
                        const std::vector<stanli::DataMap::Entry>& values) {
  constexpr size_t capacity = 8;
  constexpr size_t storage_budget = 4 * 1024 * 1024;
  auto eph = [&](bool fold, std::string note) -> PlanResult {
    return {compile_ephemeral(definition, function.functions, values, fold),
            false, std::move(note)};
  };
  FunctionKey key;
  key.definition = &definition;
  size_t key_storage = sizeof(FunctionKey);
  for (const auto& value : values) {
    if (value.is_int)
      for (size_t i = 0; i < value.i.size(); ++i)
        if (value.r[i] != (double)value.i[i] ||
            (value.r[i] == 0 && std::signbit(value.r[i])))
          return eph(true,
                     "standalone integer input mirrors require concrete "
                     "specialization");
    key_storage +=
        value.dims.size() * sizeof(int64_t) + value.i.size() * sizeof(int);
    if (key_storage > storage_budget)
      return eph(false,
                 "standalone specialization key exceeds the cache budget");
    key.dims.push_back(value.dims);
    key.integers.push_back(value.i);
  }
  std::optional<std::string> cached_refusal;
  bool awaiting_repeat = false;
  {
    std::lock_guard<std::mutex> lock(function.cache_mutex);
    if (auto hit = find_cached_plan(function, key, cached_refusal))
      return {std::move(hit), true, ""};
    if (!cached_refusal &&
        (function.cache.size() >= capacity || function.cache_saturated)) {
      const size_t fp = key.fingerprint();
      if (function.pending_fingerprint != fp) {
        function.pending_fingerprint = fp;
        awaiting_repeat = true;
      } else {
        function.pending_fingerprint.reset();
      }
    }
  }
  if (cached_refusal) return eph(true, std::move(*cached_refusal));
  if (awaiting_repeat)
    return eph(false, "standalone cache awaiting a repeated signature");
  auto plan = compile_function(definition, function.functions, values, false);
  const size_t storage = plan->storage + key_storage;
  if (storage > storage_budget)
    return plan->ok
               ? PlanResult{std::move(plan), false,
                            "standalone compiled program exceeds the cache "
                            "budget"}
               : eph(true, plan->refusal);
  {
    std::lock_guard<std::mutex> lock(function.cache_mutex);
    if (auto hit = find_cached_plan(function, key, cached_refusal))
      return {std::move(hit), true, ""};
    if (!cached_refusal) {
      while (!function.cache.empty() &&
             (function.cache.size() >= capacity ||
              function.cache_storage + storage > storage_budget)) {
        function.cache_saturated = true;
        function.cache_storage -= function.cache.front().storage;
        function.cache.erase(function.cache.begin());
      }
      function.cache.push_back({std::move(key), plan, storage});
      function.cache_storage += storage;
    }
  }
  if (cached_refusal) return eph(true, std::move(*cached_refusal));
  return plan->ok ? PlanResult{std::move(plan), true, ""}
                  : eph(true, plan->refusal);
}

std::vector<stanli::DataMap::Entry> run_function(
    const FunctionPlan& plan, const std::vector<stanli::DataMap::Entry>& values,
    bool allow_native) {
  size_t total = 0;
  for (const auto& input : plan.inputs)
    total += values[input.argument].r.size();
  std::vector<double> in(total);
  size_t at = 0;
  for (const auto& input : plan.inputs) {
    const auto& r = values[input.argument].r;
    apply_order(r.data(), in.data() + at, r.size(), input.order, false);
    at += r.size();
  }
  stanli::ir::StanLirRunner runner(plan.program, allow_native);
  std::vector<double> graph(static_cast<size_t>(plan.program->n_outputs()));
  runner.forward_values(in.empty() ? nullptr : in.data(),
                        graph.empty() ? nullptr : graph.data());
  std::vector<stanli::DataMap::Entry> results;
  results.reserve(plan.outputs.size());
  size_t offset = 0;
  for (const auto& output : plan.outputs) {
    stanli::DataMap::Entry result;
    result.dims = output.dims;
    const size_t len = static_cast<size_t>(output.len);
    result.r.resize(len);
    apply_order(graph.data() + offset, result.r.data(), len, output.order,
                true);
    offset += len;
    if (output.integer) {
      result.is_int = true;
      result.i.reserve(len);
      for (double value : result.r) result.i.push_back(static_cast<int>(value));
    }
    results.push_back(std::move(result));
  }
  return results;
}
bool stmt_has_print(const stanli::mir::Stmt& s,
                    const std::vector<stanli::mir::FunDef>& fun_defs,
                    std::set<const stanli::mir::FunDef*>* seen);
bool expr_has_print(const stanli::mir::Expr& e,
                    const std::vector<stanli::mir::FunDef>& fun_defs,
                    std::set<const stanli::mir::FunDef*>* seen);

bool body_has_print(const stanli::mir::FunDef& f,
                    const std::vector<stanli::mir::FunDef>& fun_defs,
                    std::set<const stanli::mir::FunDef*>* seen) {
  if (!seen->insert(&f).second) return false;
  for (const auto& st : f.body)
    if (stmt_has_print(st, fun_defs, seen)) return true;
  return false;
}

bool any_matching_fn_has_print(const std::vector<stanli::mir::FunDef>& fun_defs,
                               std::set<const stanli::mir::FunDef*>* seen,
                               std::string_view name,
                               std::string_view key = {}) {
  for (const auto& f : fun_defs)
    if ((f.name == name ||
         (!key.empty() && stanli::mir::function_key(f) == key)) &&
        body_has_print(f, fun_defs, seen))
      return true;
  return false;
}

bool stmt_has_print(const stanli::mir::Stmt& s,
                    const std::vector<stanli::mir::FunDef>& fun_defs,
                    std::set<const stanli::mir::FunDef*>* seen) {
  if (s.kind == stanli::mir::Stmt::NRFunApp && s.fn_name == "FnPrint")
    return true;
  bool found = false;
  stanli::mir::for_each_expr(s, [&](const stanli::mir::Expr& e) {
    if (!found) found = expr_has_print(e, fun_defs, seen);
  });
  if (found) return true;
  if (s.kind == stanli::mir::Stmt::NRFunApp &&
      s.fn_lib == stanli::mir::Expr::Lib::UserDefined &&
      any_matching_fn_has_print(
          fun_defs, seen, s.fn_name,
          stanli::mir::function_key(s.fn_name, s.fn_overload)))
    return true;
  for (const auto& child : s.body)
    if (stmt_has_print(child, fun_defs, seen)) return true;
  return false;
}

bool expr_has_print(const stanli::mir::Expr& e,
                    const std::vector<stanli::mir::FunDef>& fun_defs,
                    std::set<const stanli::mir::FunDef*>* seen) {
  if (e.kind == stanli::mir::Expr::Var &&
      any_matching_fn_has_print(fun_defs, seen, e.name))
    return true;
  if (e.kind == stanli::mir::Expr::FunApp &&
      e.fn_lib == stanli::mir::Expr::Lib::UserDefined &&
      any_matching_fn_has_print(fun_defs, seen, e.name,
                                stanli::mir::function_key(e)))
    return true;
  for (const auto& a : e.args)
    if (expr_has_print(a, fun_defs, seen)) return true;
  return false;
}

bool function_candidates_have_print(
    const std::vector<FunctionCandidate>& candidates,
    const std::vector<stanli::mir::FunDef>& fun_defs) {
  std::set<const stanli::mir::FunDef*> seen;
  for (const auto& c : candidates)
    if (body_has_print(*c.def, fun_defs, &seen)) return true;
  return false;
}

}  // namespace

extern "C" {

stanli_function* stanli_function_new_from_mir(const char* mir_text,
                                              const char* function_name,
                                              char* err, size_t err_len) {
  try {
    if (mir_text == nullptr || function_name == nullptr)
      throw std::runtime_error("function MIR and name must not be null");
    auto out = std::make_unique<stanli_function>();
    stanli::mir::Program program = stanli::decode_program(mir_text);
    // Capture public pre-desugaring signatures and complex (.real, .imag)
    // argument pairs before desugar_complex rewrites FunDef formals in place.
    std::vector<std::string> orig_keys;
    std::vector<std::vector<std::pair<std::string, std::string>>> complex_pairs;
    orig_keys.reserve(program.fun_defs.size());
    complex_pairs.reserve(program.fun_defs.size());
    for (const auto& f : program.fun_defs) {
      orig_keys.push_back(stanli::mir::function_key(f));
      std::vector<std::pair<std::string, std::string>> pairs;
      for (size_t k = 0; k < f.arg_names.size() && k < f.arg_views.size(); ++k)
        if (is_complex_leaf(f.arg_views[k].leaf))
          pairs.emplace_back(f.arg_names[k] + ".real",
                             f.arg_names[k] + ".imag");
      complex_pairs.push_back(std::move(pairs));
    }
    stanli::mir::desugar_complex(program);
    out->program = std::make_shared<stanli::mir::Program>(std::move(program));
    out->requested_name = function_name;
    // Fail at construction for a missing name. Overloads are intentionally
    // selected later, when their argument values are present.
    for (size_t i = 0; i < out->program->fun_defs.size(); ++i) {
      const auto& f = out->program->fun_defs[i];
      out->functions.emplace(stanli::mir::function_key(f), &f);
      FunctionCandidate cand{&f, orig_keys[i], std::move(complex_pairs[i])};
      if (named(cand, function_name))
        out->candidates.push_back(std::move(cand));
    }
    if (out->candidates.empty())
      throw std::runtime_error("Stan function not found: " +
                               std::string(function_name));
    out->has_print =
        function_candidates_have_print(out->candidates, out->program->fun_defs);
    return out.release();
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return nullptr;
  }
}

stanli_function* stanli_function_new_from_stan(const char* stan_code,
                                               const char* function_name,
                                               char* err, size_t err_len) {
  if (stan_code == nullptr || function_name == nullptr) {
    put_err(err, err_len, "function source and name must not be null");
    return nullptr;
  }
#if STANLI_FUNCTION_HAS_CAPI
  stanli_compilation* comp =
      stanli_compile_stan(stan_code, nullptr, nullptr, 0, 0);
  if (comp == nullptr) {
    put_err(err, err_len, "out of memory");
    return nullptr;
  }
  const int64_t n_msg = stanli_compilation_n_messages(comp);
  for (int64_t i = 0; i < n_msg; ++i) {
    if (const char* msg = stanli_compilation_message(comp, i))
      stanli::emit_diagnostic(msg);
  }
  const char* mir = stanli_compilation_mir(comp);
  if (mir == nullptr) {
    const char* ce = stanli_compilation_error(comp);
    put_err(err, err_len, ce != nullptr ? ce : "compilation failed");
    stanli_compilation_free(comp);
    return nullptr;
  }
  stanli_function* out =
      stanli_function_new_from_mir(mir, function_name, err, err_len);
  stanli_compilation_free(comp);
  return out;
#else
  put_err(err, err_len,
          "Stan source compilation is unavailable without the Stanli C API; "
          "construct the function from MIR instead");
  return nullptr;
#endif
}

void stanli_function_free(stanli_function* function) { delete function; }

void stanli_function_set_execution_report(stanli_function* function,
                                          int enabled) {
  if (function != nullptr) function->report_execution = enabled != 0;
}

int stanli_function_has_print(const stanli_function* function) {
  return function != nullptr && function->has_print ? 1 : 0;
}

int stanli_function_call(const stanli_function* function,
                         const stanli::DataMap* arguments,
                         stanli_function_result_writer write_result,
                         void* result_context, char* err, size_t err_len) {
  stanli::ExecutionTrace trace;
  const bool report_trace = function && function->report_execution;
  try {
    if (function == nullptr || arguments == nullptr || write_result == nullptr)
      throw std::runtime_error(
          "function, arguments, and result writer must not be null");
    const FunctionCandidate* cand = select_function(
        function->candidates, function->requested_name, arguments);
    const stanli::mir::FunDef* selected = cand->def;

    std::vector<stanli::DataMap::Entry> values;
    values.reserve(selected->arg_names.size());
    for (size_t i = 0; i < selected->arg_names.size(); ++i) {
      auto value = arguments->at(selected->arg_names[i]);
      validate_argument(selected->arg_names[i], selected->arg_views[i], value);
      // DataMap keeps an integer mirror so integer data can be promoted to a
      // real formal. Once selected, the formal owns the type: leaving the
      // mirror set would make a real identity function return an integer and
      // could make later interpreter operations choose integer semantics.
      if (selected->arg_views[i].leaf != stanli::mir::UnsizedLeaf::Int) {
        value.is_int = false;
        value.i.clear();
      }
      values.push_back(std::move(value));
    }
    if (auto extra = extra_argument_error(*selected, *arguments))
      throw std::runtime_error(*extra);
    if (auto cm = complex_pair_mismatch(*cand, *arguments))
      throw std::runtime_error(*cm);

    const PlanResult resolved = resolve_plan(*function, *selected, values);
    const bool ok = resolved.plan && resolved.plan->ok;
    const std::string why =
        ok ? resolved.note
           : (resolved.plan && !resolved.plan->refusal.empty()
                  ? resolved.plan->refusal
                  : (!resolved.note.empty()
                         ? resolved.note
                         : "standalone function compilation failed"));
    if (function->report_execution)
      stanli::report_execution_function(
          selected->name, ok, why,
          ok && resolved.plan->program
              ? (int64_t)resolved.plan->program->module->types.size()
              : 0);
    if (!ok) throw std::runtime_error(why);
    // Execution errors propagate. Never repeat effects through a fallback.
    std::vector<stanli::DataMap::Entry> results =
        run_function(*resolved.plan, values, resolved.allow_native);
    if (results.empty()) results.emplace_back();
    for (const stanli::DataMap::Entry& r : results)
      if (write_result(result_context, r.is_int ? 1 : 0,
                       r.r.empty() ? nullptr : r.r.data(), r.r.size(),
                       r.i.empty() ? nullptr : r.i.data(), r.i.size(),
                       r.dims.empty() ? nullptr : r.dims.data(),
                       r.dims.size()) != 0)
        throw std::runtime_error("function result writer failed");
    if (report_trace)
      stanli::emit_diagnostic(stanli::execution_trace_report(trace));
    return 0;
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    if (report_trace) {
      try {
        stanli::emit_diagnostic(stanli::execution_trace_report(trace));
      } catch (...) {
      }  // Preserve the original C-API error even if a sink fails.
    }
    return 1;
  }
}

int stanli_function_call_values(const stanli_function* function,
                                const stanli_function_argument* arguments,
                                size_t argument_size,
                                stanli_function_result_writer write_result,
                                void* result_context, char* err,
                                size_t err_len) {
  try {
    if (argument_size != 0 && arguments == nullptr)
      throw std::runtime_error("function arguments must not be null");
    stanli::DataMap values;
    for (size_t i = 0; i < argument_size; ++i) {
      const auto& arg = arguments[i];
      if (arg.name == nullptr || arg.name[0] == '\0')
        throw std::runtime_error("function argument name must not be empty");
      const std::string name = arg.name;
      if (values.has(name))
        throw std::runtime_error("duplicate function argument: " + name);
      if (arg.dim_size != 0 && arg.dims == nullptr)
        throw std::runtime_error("argument '" + name + "' dimensions are null");
      std::vector<int64_t> dims;
      if (arg.dim_size != 0) dims.assign(arg.dims, arg.dims + arg.dim_size);
      if (static_cast<uint64_t>(checked_elements(dims, name)) != arg.size)
        throw std::runtime_error("argument '" + name +
                                 "' storage does not match its dimensions");
      if (arg.is_int != 0 && arg.is_int != 1)
        throw std::runtime_error("argument '" + name + "' has invalid is_int");
      if (arg.size != 0 &&
          (arg.is_int ? (arg.ints == nullptr) : (arg.reals == nullptr)))
        throw std::runtime_error(std::string(arg.is_int ? "integer" : "real") +
                                 " argument '" + name + "' is null");
      if (arg.is_int) {
        if (dims.empty())
          values.set_int(name, arg.ints[0]);
        else
          values.set_int_array(
              name,
              arg.size ? std::vector<int>(arg.ints, arg.ints + arg.size)
                       : std::vector<int>{},
              std::move(dims));
      } else if (dims.empty()) {
        values.set_real(name, arg.reals[0]);
      } else {
        values.set_real_array(
            name,
            arg.size ? std::vector<double>(arg.reals, arg.reals + arg.size)
                     : std::vector<double>{},
            std::move(dims));
      }
    }
    return stanli_function_call(function, &values, write_result, result_context,
                                err, err_len);
  } catch (const std::exception& e) {
    put_err(err, err_len, e.what());
    return 1;
  }
}

}  // extern "C"
