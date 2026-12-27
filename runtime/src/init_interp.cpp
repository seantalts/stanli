#include <stanli/init_interp.hpp>

#include "mir_tuples.hpp"

#include <stanli/compile.hpp>
#include <stanli/container_shape.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stanli/unconstrain.hpp>

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stanli {
namespace {

[[noreturn]] void refuse(const std::string& what) { throw CompileError(what); }

void collect_decl_types(const std::vector<mir::Stmt>& stmts,
                        std::map<std::string, const mir::SizedType*>* out) {
  for (const mir::Stmt& s : stmts) {
    if (s.kind == mir::Stmt::Decl && !s.decl_id.empty()) {
      (*out)[s.decl_id] = &s.decl_type;
    } else if (s.kind == mir::Stmt::Block || s.kind == mir::Stmt::SList) {
      collect_decl_types(s.body, out);
    }
  }
}

ViewKind leaf_kind_of(const std::string& base) {
  if (base == "SVector") return ViewKind::Vector;
  if (base == "SRowVector") return ViewKind::RowVector;
  if (base == "SMatrix") return ViewKind::Matrix;
  return ViewKind::Flat;
}

bool bind_base_env_entry(
    const std::string& name, const std::map<std::string, DataMap::Entry>& env,
    const std::map<std::string, const mir::SizedType*>& types,
    ir::OuterValue* ov, std::vector<double>* values) {
  const auto it = env.find(name);
  if (it == env.end()) return false;
  const DataMap::Entry& e = it->second;
  std::vector<double> r = e.r;
  if (r.empty() && !e.i.empty()) r.assign(e.i.begin(), e.i.end());

  ir::OuterValue out;
  out.active = false;
  out.static_var = false;

  const auto bt = types.find(name);
  const mir::SizedType* st = bt != types.end() ? bt->second : nullptr;
  if (st != nullptr && st->base == "SInt") {
    out.kind = ViewKind::Flat;
    out.len = 1;
    out.is_int = true;
  } else if (st != nullptr && st->base == "SReal") {
    out.kind = ViewKind::Flat;
    out.len = 1;
    out.is_int = false;
  } else if (st != nullptr &&
             (st->base == "SVector" || st->base == "SRowVector")) {
    out.kind = st->base == "SVector" ? ViewKind::Vector : ViewKind::RowVector;
    out.len = static_cast<int64_t>(r.size());
  } else if (st != nullptr && st->base == "SMatrix") {
    out.kind = ViewKind::Matrix;
    if (e.dims.size() == 2) {
      out.rows = e.dims[0];
      out.cols = e.dims[1];
    } else if (r.empty()) {
      out.rows = 0;
      out.cols = 0;
    } else {
      out.rows = static_cast<int64_t>(r.size());
      out.cols = 1;
    }
    out.len = out.rows * out.cols;
  } else if (st != nullptr && st->base == "SArray") {
    out.kind = ViewKind::Array;
    out.leaf = leaf_kind_of(st->elem_base);
    out.is_int = st->elem_base == "SInt";
    out.dims = e.dims;
    if (out.dims.size() < st->dims.size() && r.empty())
      out.dims.assign(st->dims.size(), 0);
    out.len = static_cast<int64_t>(r.size());
    if (out.leaf == ViewKind::Matrix && out.dims.size() >= 2) {
      out.rows = out.dims[out.dims.size() - 2];
      out.cols = out.dims.back();
    }
  } else {
    out.is_int = e.is_int;
    if (e.dims.empty()) {
      out.kind = ViewKind::Flat;
      out.len = 1;
    } else {
      out.kind = ViewKind::Array;
      out.leaf = ViewKind::Flat;
      out.dims = e.dims;
      out.len = static_cast<int64_t>(r.size());
    }
  }

  if (out.kind == ViewKind::Array && out.dims.size() > 1 && !r.empty()) {
    const size_t outer_rank =
        out.dims.size() - (out.leaf == ViewKind::Matrix ? 2u : 0u);
    *values = graph_container_order(r, out.dims, outer_rank);
  } else {
    *values = std::move(r);
  }
  *ov = std::move(out);
  return true;
}

}  // namespace

InitInterp::InitInterp(
    std::shared_ptr<const mir::Program> prog,
    std::shared_ptr<const std::map<std::string, DataMap::Entry>> base_env,
    std::vector<InitParam> params)
    : prog_(std::move(prog)),
      base_env_(std::move(base_env)),
      params_(std::move(params)) {
  for (const auto& f : prog_->fun_defs) funs_[mir::function_key(f)] = &f;
}

std::shared_ptr<const InitInterp::CachedPlan> InitInterp::plan_for(
    bool partial, const std::set<std::string>& omitted,
    int64_t total_free) const {
  CacheKey key{partial, omitted};
  {
    std::lock_guard<std::mutex> lock(cache_mu_);
    const auto it = cache_.find(key);
    if (it != cache_.end()) return it->second;
  }

  std::map<std::string, const mir::SizedType*> base_types;
  for (const auto& iv : prog_->input_vars) base_types[iv.first] = &iv.second;
  collect_decl_types(prog_->prepare_data, &base_types);

  auto plan = std::make_shared<CachedPlan>();
  plan->total_free = total_free;

  ir::TransformInitsOptions opts;
  opts.funs = &funs_;
  opts.partial = partial;
  opts.total_free = total_free;
  opts.params.reserve(params_.size());
  for (size_t i = 0; i < params_.size(); ++i) {
    const InitParam& p = params_[i];
    ir::TransformInitsParam tp;
    tp.name = p.name;
    tp.key = p.key;
    tp.dims = p.dims;
    tp.constrained_len = p.constrained_len;
    tp.free_len = p.free_len;
    tp.leaf_rank = p.leaf_rank;
    tp.omitted = omitted.count(p.name) != 0;
    if (!tp.omitted && p.constrained_len > 0) {
      tp.supplied_offset = plan->total_supplied;
      plan->total_supplied += p.constrained_len;
      plan->supplied_indices.push_back(i);
    }
    opts.params.push_back(std::move(tp));
  }
  opts.total_supplied = plan->total_supplied;
  opts.free_leaf_size = free_leaf_size;
  if (base_env_) {
    opts.bind_data = [&](const std::string& name, ir::OuterValue* ov,
                         std::vector<double>* values) {
      return bind_base_env_entry(name, *base_env_, base_types, ov, values);
    };
  }

  ir::LowerResult lowered =
      ir::lower_mir_transform_inits(prog_->transform_inits, opts);
  if (!lowered.ok) refuse(lowered.why);
  plan->program = std::move(lowered.program);

  std::lock_guard<std::mutex> lock(cache_mu_);
  const auto [it, inserted] = cache_.emplace(std::move(key), std::move(plan));
  return it->second;
}

std::vector<double> InitInterp::eval(
    const std::map<std::string, DataMap::Entry>& inits) const {
  return eval_impl(inits, nullptr, 0, false);
}

std::vector<double> InitInterp::eval_partial(
    const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len) const {
  return eval_impl(inits, fallback_q, fallback_len, true);
}

std::vector<double> InitInterp::eval_impl(
    const std::map<std::string, DataMap::Entry>& raw_inits,
    const double* fallback_q, size_t fallback_len, bool partial) const {
  std::map<std::string, DataMap::Entry> split_inits;
  const std::map<std::string, DataMap::Entry>* inits_ptr = &raw_inits;
  if (prog_->tuples) {
    bool has_complex_param = false;
    for (const InitParam& p : params_) {
      const mir::detail::TupleLeaf* leaf = prog_->tuples->leaf(p.name);
      if (leaf && leaf->is_complex) {
        has_complex_param = true;
        break;
      }
    }
    if (has_complex_param) {
      split_inits = raw_inits;
      std::set<std::string> consumed_sources;
      for (const InitParam& p : params_) {
        const mir::detail::TupleLeaf* leaf = prog_->tuples->leaf(p.name);
        if (!leaf || !leaf->is_complex) continue;
        const auto it = raw_inits.find(leaf->complex_source_key);
        if (it == raw_inits.end()) continue;
        consumed_sources.insert(leaf->complex_source_key);
        const DataMap::Entry& src = it->second;
        DataMap::Entry part;
        part.dims = p.dims;
        if (p.constrained_len > 0) {
          std::vector<int64_t> expected = p.dims;
          expected.push_back(2);
          check_declared_dims(VarStage::ParameterInit, leaf->complex_source_key,
                              expected, src, false);
          std::vector<double> vals = src.r;
          if (vals.empty() && !src.i.empty())
            vals.assign(src.i.begin(), src.i.end());
          if (static_cast<int64_t>(vals.size()) != 2 * p.constrained_len)
            refuse(leaf->complex_source_key + " needs " +
                   std::to_string(2 * p.constrained_len) +
                   " starting values, got " + std::to_string(vals.size()));
          const size_t offset =
              leaf->is_imag ? static_cast<size_t>(p.constrained_len) : 0u;
          part.r.assign(vals.begin() + static_cast<std::ptrdiff_t>(offset),
                        vals.begin() + static_cast<std::ptrdiff_t>(
                                           offset + p.constrained_len));
        }
        split_inits[p.key] = std::move(part);
      }
      for (const std::string& src_key : consumed_sources)
        split_inits.erase(src_key);
      inits_ptr = &split_inits;
    }
  }
  const std::map<std::string, DataMap::Entry>& inits = *inits_ptr;
  // Validate before running. stanc3 synthesizes these checks in its C++
  // backend rather than in the MIR (Lower_program.ml's `validate_dims`), so
  // the section carries none: an undersized value would fail deep inside the
  // program, and an oversized one would pass unnoticed.
  int64_t total_free = 0;
  std::set<std::string> omitted;
  for (const InitParam& p : params_) {
    total_free += p.free_len;
    const auto it = inits.find(p.key);
    if (it == inits.end()) {
      // CmdStan draws a parameter that the inits leave out. A zero-size one
      // has nothing to draw; in partial mode still mark it omitted so we do
      // not evaluate its unused bounds (which may reference omitted params).
      if (partial) {
        omitted.insert(p.name);
        continue;
      }
      if (p.constrained_len == 0) continue;
      refuse("no starting value for parameter " + p.key);
    }
    // The data rule: any value with no elements, or a scalar, satisfies a
    // zero-size parameter and gives it no values.
    check_declared_dims(VarStage::ParameterInit, p.key, p.dims, it->second,
                        false);
    if (p.constrained_len == 0) continue;
    const int64_t got = static_cast<int64_t>(
        std::max(it->second.r.size(), it->second.i.size()));
    if (got != p.constrained_len)
      refuse(p.key + " needs " + std::to_string(p.constrained_len) +
             " starting values, got " + std::to_string(got));
  }
  for (const auto& supplied : inits) {
    const std::string& key = supplied.first;
    const bool declared =
        std::any_of(params_.begin(), params_.end(),
                    [&key](const InitParam& p) { return p.key == key; });
    if (!declared) refuse(key + " is not a parameter of this model");
  }
  if (partial) {
    if (static_cast<int64_t>(fallback_len) != total_free)
      refuse("fallback_q length " + std::to_string(fallback_len) +
             " does not match unconstrained parameter count " +
             std::to_string(total_free));
    if (total_free > 0 && fallback_q == nullptr)
      refuse("null fallback_q for partial starting values");
  }

  const std::shared_ptr<const CachedPlan> plan =
      plan_for(partial, omitted, total_free);

  // Pack supplied constrained values (converted once from serial order to
  // StanLIR graph order) followed by fallback_q when partial.
  std::vector<double> input_buf;
  input_buf.reserve(static_cast<size_t>(plan->total_supplied +
                                        (partial ? plan->total_free : 0)));
  for (const size_t idx : plan->supplied_indices) {
    const InitParam& p = params_[idx];
    const DataMap::Entry& given = inits.at(p.key);
    std::vector<double> vals = given.r;
    if (vals.empty() && !given.i.empty())
      vals.assign(given.i.begin(), given.i.end());
    if (const mir::detail::TupleLeaf* leaf =
            mir::detail::tuple_leaf(*prog_, p.name)) {
      const std::vector<size_t> source =
          mir::detail::reader_order(*leaf, p.dims);
      if (!source.empty()) {
        std::vector<double> reordered(source.size());
        for (size_t k = 0; k < source.size(); ++k)
          reordered[k] = vals[source[k]];
        vals = std::move(reordered);
      }
    }
    if (vals.size() > 1 && p.dims.size() > 1) {
      const size_t outer_rank =
          p.dims.size() - static_cast<size_t>(p.leaf_rank);
      if (outer_rank > 0)
        vals = graph_container_order(vals, p.dims, outer_rank);
    }
    input_buf.insert(input_buf.end(), vals.begin(), vals.end());
  }
  if (partial && total_free > 0)
    input_buf.insert(input_buf.end(), fallback_q, fallback_q + total_free);

  std::vector<double> free_values(static_cast<size_t>(total_free), 0.0);
  ir::StanLirRunner runner(plan->program, /*allow_native=*/false);
  runner.forward_values(input_buf.empty() ? nullptr : input_buf.data(),
                        free_values.empty() ? nullptr : free_values.data());
  return free_values;
}

namespace {

const InitInterp& transform_inits_interp(const CompiledModel& cm) {
  if (!cm.transform_inits)
    throw std::runtime_error(
        "this model has no inverse parameter transforms: its MIR carries no "
        "transform_inits section");
  if (!cm.transform_inits->interp)
    throw std::runtime_error(
        "this model's inverse parameter transforms are unavailable: " +
        cm.transform_inits->truncated.value_or(""));
  return *cm.transform_inits->interp;
}

}  // namespace

void unconstrain_inits(const CompiledModel& cm,
                       const std::map<std::string, DataMap::Entry>& inits,
                       double* out) {
  const std::vector<double> unc = transform_inits_interp(cm).eval(inits);
  if (static_cast<int64_t>(unc.size()) != cm.n_unconstrained)
    throw std::runtime_error("the inverse transforms produced " +
                             std::to_string(unc.size()) +
                             " unconstrained values, expected " +
                             std::to_string(cm.n_unconstrained));
  std::copy(unc.begin(), unc.end(), out);
}

void unconstrain_inits_partial(
    const CompiledModel& cm, const std::map<std::string, DataMap::Entry>& inits,
    const double* fallback_q, size_t fallback_len, double* out,
    size_t out_len) {
  if (static_cast<int64_t>(out_len) != cm.n_unconstrained)
    throw std::invalid_argument(
        "out_q length " + std::to_string(out_len) +
        " does not match unconstrained parameter count " +
        std::to_string(cm.n_unconstrained));
  if (cm.n_unconstrained > 0 && out == nullptr)
    throw std::invalid_argument("null out_q in unconstrain_inits_partial");
  const std::vector<double> unc =
      transform_inits_interp(cm).eval_partial(inits, fallback_q, fallback_len);
  if (static_cast<int64_t>(unc.size()) != cm.n_unconstrained)
    throw std::runtime_error("the inverse transforms produced " +
                             std::to_string(unc.size()) +
                             " unconstrained values, expected " +
                             std::to_string(cm.n_unconstrained));
  if (!unc.empty()) std::copy(unc.begin(), unc.end(), out);
}

}  // namespace stanli
