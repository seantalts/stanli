// The solver hooks of the direct lowering (lower_direct.cpp): StanLIR
// calls of the ODE, DAE, algebraic-solver and quadrature kernels, whose
// callbacks compile to StanLIR programs of their own (callback_compile.cpp).
#include "lower_host.hpp"
#include <stanli/debug_switch.hpp>
#include <stanli/laplace_marginal.hpp>
#include <stanli/threading.hpp>
#include <cstring>

namespace stanli {
namespace lower_detail {
namespace {
bool region_scalar(const ir::RegionValue& v) {
  return v.view.kind == ViewKind::Flat;
}

ir::RegionValue region_vector(ir::ValueId v, int64_t len) {
  ir::RegionValue r;
  r.v = v;
  r.view.kind = ViewKind::Vector;
  r.view.len = len;
  return r;
}

// Solver controls [begin, begin + count) packed into one vector.
ir::RegionValue region_solver_controls(ir::RegionCalls& c, const mir::Expr& e,
                                       size_t begin, size_t count = 3) {
  std::vector<ir::ValueId> parts;
  for (size_t k = 0; k < count; ++k) {
    const ir::RegionValue value = c.value(e.args[begin + k]);
    if (!region_scalar(value))
      c.refuse(e.name + ": solver control must be scalar");
    ir::ValueId x = c.materialize(value);
    if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
    parts.push_back(x);
  }
  return region_vector(c.builder().concat(parts), (int64_t)count);
}
// True when every solver control in [begin, begin + count) is compile-time
// known on the host.
bool all_controls_known(Lowering& host, ir::RegionCalls& c, const mir::Expr& e,
                        size_t begin, size_t count) {
  for (size_t k = 0; k < count; ++k) {
    if (!host.region_eval(c, e.args[begin + k])) return false;
  }
  return true;
}

struct CallbackDepthGuard {
  int& depth;
  explicit CallbackDepthGuard(int& d) : depth(d) { ++depth; }
  ~CallbackDepthGuard() { --depth; }
};

struct ActiveCallbackGuard {
  std::set<std::pair<const mir::FunDef*, int>>& active;
  std::pair<const mir::FunDef*, int> key;
  bool inserted = false;
  ActiveCallbackGuard(std::set<std::pair<const mir::FunDef*, int>>& s,
                      const mir::FunDef* fn, int fam)
      : active(s), key{fn, fam} {
    inserted = active.insert(key).second;
  }
  ~ActiveCallbackGuard() {
    if (inserted) active.erase(key);
  }
};

struct BoolGuard {
  bool& flag;
  bool prev;
  BoolGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
  ~BoolGuard() { flag = prev; }
};

#if defined(__GNUC__) || defined(__clang__)
#define LSH_COLD __attribute__((noinline, cold))
#else
#define LSH_COLD
#endif

constexpr int kMaxCallbackDepth = 8;

const mir::FunDef* resolve_callback_fn(
    const std::map<std::string, const mir::FunDef*>& fun_defs,
    ir::RegionCalls& c, const mir::Expr& e, size_t idx, const char* role,
    bool check_var = true, bool use_key = false) {
  if (check_var && e.args[idx].kind != mir::Expr::Var)
    c.refuse(e.name + ": " + role + " is not a function name");
  const mir::FunDef* fn = mir::find_function(fun_defs, e.args[idx]);
  if (fn == nullptr)
    c.refuse(e.name + ": unknown " + role + " " +
             (use_key ? mir::function_key(e.args[idx]) : e.args[idx].name));
  return fn;
}

}  // namespace

ir::HigherOrderFn Lowering::higher_order_hook() {
  // Nested solvers run inside a differentiated solver callback (whose own
  // Jacobian the outer solver needs even when the outer call is in generated
  // quantities or a standalone function), so never inherit in_write_array.
  return [this](const mir::Expr& x, ir::RegionCalls& rc,
                ir::RegionValue* out_val) {
    const BoolGuard guard(in_write_array, false);
    return region_higher_order(x, rc, out_val);
  };
}

ir::HigherOrderFn standalone_higher_order_hook(const ir::FunMap& funs) {
  return [&funs](const mir::Expr& x, ir::RegionCalls& rc,
                 ir::RegionValue* out_val) {
    DataMap empty_data;
    PrepTrace trace(false);
    PassDumper dumper(nullptr, nullptr);
    Lowering host(empty_data, trace, dumper, "standalone", WaRng(0));
    host.fun_defs = funs;
    host.in_write_array = true;
    return host.region_higher_order(x, rc, out_val);
  };
}

namespace {

bool rhs_args_equal_bitwise(const std::vector<RhsArg>& a,
                            const std::vector<RhsArg>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    const RhsArg& x = a[i];
    const RhsArg& y = b[i];
    if (x.is_int != y.is_int || x.is_param != y.is_param ||
        x.is_runtime_data != y.is_runtime_data || x.is_dyn != y.is_dyn ||
        x.rank != y.rank || x.matrix_leaf != y.matrix_leaf || x.len != y.len ||
        x.rows != y.rows || x.cols != y.cols || x.dims != y.dims ||
        x.ints != y.ints || x.reals.size() != y.reals.size())
      return false;
    if (!x.reals.empty() && std::memcmp(x.reals.data(), y.reals.data(),
                                        x.reals.size() * sizeof(double)) != 0)
      return false;
  }
  return true;
}

}  // namespace

LSH_COLD bool Lowering::compile_cached_callback(RetainedCallback& spec,
                                                CallbackFamily family,
                                                const mir::FunDef& f, int n_y,
                                                const std::vector<RhsArg>& args,
                                                bool values_only) {
  if (callback_depth_ == 1) {
    for (const CachedCallbackEntry& entry : callback_cache_) {
      if (entry.fn == &f && entry.family == family && entry.n_y == n_y &&
          entry.values_only == values_only &&
          rhs_args_equal_bitwise(entry.args, args)) {
        if (entry.prog) {
          std::vector<double> x_r;
          std::string why;
          if (!filter_callback_xr(args, spec.x_r, nullptr, nullptr, &x_r, &why))
            throw std::logic_error(why);
          if (x_r.size() != static_cast<size_t>(entry.prog->callback.n_xr))
            throw std::logic_error("callback x_r does not match its program");
          spec.prog = entry.prog;
          spec.prog_why.clear();
          spec.x_r = std::move(x_r);
        } else {
          spec.prog.reset();
          spec.prog_why = entry.why;
        }
        return spec.prog != nullptr;
      }
    }
  }
  const bool ok = compile_callback_program(spec, family, f, fun_defs, n_y, args,
                                           values_only, higher_order_hook());
  if (callback_depth_ == 1) {
    callback_cache_.push_back(CachedCallbackEntry{
        &f, family, n_y, values_only, args, spec.prog, spec.prog_why});
  }
  return ok;
}

LSH_COLD ir::RegionValue Lowering::region_callback_theta(
    ir::RegionCalls& c, const mir::Expr& e, size_t begin, size_t end,
    RetainedCallback& spec, int* parameter_count, int* active_parameter_count) {
  // A real argument that is data at the call and that the host can
  // evaluate becomes a constant of the callback. One that is data only
  // through an inlined function's formal and that the host cannot evaluate
  // still travels in theta, marked is_runtime_data so it never produces
  // spurious sensitivity lanes or AD tape nodes.
  std::map<size_t, DataMap::Entry> constants;
  // Reuse any RegionValue lowered by get_ints when falling back to get_active
  // so effectful integer callback arguments (e.g. _lp functions) execute once.
  std::map<size_t, ir::RegionValue> lowered_values;
  std::vector<bool> active_is_diff;
  const auto is_data = [&](size_t i) {
    const mir::Expr& arg = e.args[i];
    if (arg.unsized.leaf == mir::UnsizedLeaf::Int) return true;
    if (constants.count(i)) return true;
    if (c.autodiff(arg)) return false;
    auto evaluated = region_eval(c, arg);
    if (!evaluated) return false;
    constants.emplace(i, std::move(*evaluated));
    return true;
  };
  std::vector<ir::RegionValue> active =
      pack_callback_arguments<ir::RegionValue>(
          spec, e.args, begin, end, is_data,
          [&](size_t i, RhsArg& binding) {
            auto cached = lowered_values.find(i);
            ir::RegionValue value;
            if (cached != lowered_values.end()) {
              value = std::move(cached->second);
              lowered_values.erase(cached);
            } else {
              value = c.value(e.args[i]);
            }
            const bool is_diff = !value.view.is_int && c.autodiff(e.args[i]);
            binding.is_runtime_data = !is_diff;
            active_is_diff.push_back(is_diff);
            if (value.view.is_dyn) {
              binding.is_dyn = true;
              binding.rank = value.view.dyn_rank;
              binding.matrix_leaf = value.view.matrix_leaf;
              binding.is_param = is_diff;
              return std::make_pair(std::move(value), int64_t{0});
            }
            if (e.args[i].unsized.depth) binding.dims = value.view.dims;
            if (value.view.kind == ViewKind::Matrix) {
              binding.rows = value.view.rows;
              binding.cols = value.view.cols;
            }
            const int64_t len = value.view.len;
            return std::make_pair(std::move(value), len);
          },
          [&](size_t i, RhsArg& binding) {
            const auto cached = constants.find(i);
            auto evaluated =
                cached != constants.end()
                    ? std::optional<DataMap::Entry>(std::move(cached->second))
                    : region_eval(c, e.args[i]);
            if (!evaluated)
              c.refuse(e.name +
                       " data argument must be data-only and known at compile "
                       "time");
            // An integer argument for a real formal promotes, as in Stan.
            DataMap::Entry& value = *evaluated;
            if (value.is_int) {
              value.r.assign(value.i.begin(), value.i.end());
              value.i.clear();
              value.is_int = false;
            }
            if (e.args[i].unsized.depth) binding.dims = value.dims;
            const bool matrix =
                e.args[i].unsized.depth == 0 &&
                e.args[i].unsized.leaf == mir::UnsizedLeaf::Matrix;
            if (matrix) {
              if (value.dims.size() != 2)
                c.refuse(e.name +
                         ": matrix callback argument has incomplete logical "
                         "dimensions");
              binding.rows = value.dims[0];
              binding.cols = value.dims[1];
            }
            const bool nested_matrix =
                e.args[i].unsized.depth != 0 &&
                e.args[i].unsized.leaf == mir::UnsizedLeaf::Matrix;
            return graph_order(value, matrix, nested_matrix);
          },
          [&](size_t i, RhsArg& binding) -> std::optional<std::vector<int>> {
            ir::RegionValue value = c.value(e.args[i]);
            if (!value.known || !value.view.is_int) {
              lowered_values.emplace(i, std::move(value));
              return std::nullopt;
            }
            std::vector<int> ints(value.kv.begin(), value.kv.end());
            if (e.args[i].unsized.depth == 0) return ints;
            binding.dims = value.view.dims.empty()
                               ? std::vector<int64_t>{value.view.len}
                               : value.view.dims;
            // Integer constants keep Stan's serialized order (rhs_arg.hpp).
            if (binding.dims.size() > 1)
              ints = serialized_container_order(ints, binding.dims,
                                                binding.dims.size());
            return ints;
          },
          [&](const std::string& message) {
            c.refuse(e.name + ": " + message);
          },
          in_write_array);
  bool any_dyn = false;
  for (const ir::RegionValue& value : active)
    if (value.view.is_dyn) any_dyn = true;
  if (any_dyn) {
    // Pack [dims_hdr..., static_theta..., dyn_0..., dyn_1...] into one
    // Type::dyn_vec(F64) buffer. Static solvers never enter this branch.
    ir::Builder& b = c.builder();
    int64_t static_total = 0;
    int64_t hdr_len = 0;
    std::vector<ir::ValueId> static_parts;
    std::vector<const ir::RegionValue*> dyn_vals;
    std::vector<ir::ValueId> dyn_lens;
    ir::ValueId total_i32 = b.constant_i32(0);
    bool has_dyn_arg = false;
    bool has_active_dyn = false;
    int64_t active_static_total = 0;
    for (size_t ai = 0; ai < active.size(); ++ai) {
      const ir::RegionValue& value = active[ai];
      const bool is_diff = active_is_diff[ai];
      if (value.view.is_dyn) {
        has_dyn_arg = true;
        hdr_len += value.view.dyn_rank;
        dyn_vals.push_back(&value);
        ir::ValueId dlen = b.constant_i32(1);
        for (uint32_t d = 0; d < value.view.dyn_rank; ++d)
          dlen = b.binary(ir::BinaryOp::IMul, dlen, b.dyn_dim(value.v, d));
        dyn_lens.push_back(dlen);
        total_i32 = b.binary(ir::BinaryOp::IAdd, total_i32, dlen);
        if (is_diff) has_active_dyn = true;
        continue;
      }
      if (value.view.len > std::numeric_limits<int>::max() - static_total)
        c.refuse(e.name + ": active callback arguments are too large");
      static_total += value.view.len;
      if (is_diff) active_static_total += value.view.len;
      if (value.view.len == 0) continue;
      ir::ValueId x = c.materialize(value);
      if (value.view.is_int) x = b.cast(ir::CastOp::ToF64, x);
      static_parts.push_back(x);
    }
    const int64_t prefix_len = hdr_len + static_total;
    total_i32 = b.binary(ir::BinaryOp::IAdd, total_i32,
                         b.constant_i32((int32_t)prefix_len));
    ir::ValueId packed =
        b.dyn_alloc({total_i32}, ir::Elem::F64, ir::DynInitKind::Zero);
    // 1. Write runtime dimension header (inactive I32 -> F64).
    int32_t h_at = 0;
    for (const ir::RegionValue* dv : dyn_vals) {
      for (uint32_t d = 0; d < dv->view.dyn_rank; ++d) {
        packed = b.dyn_store(packed, {b.constant_i32(h_at++)},
                             b.cast(ir::CastOp::ToF64, b.dyn_dim(dv->v, d)));
      }
    }
    // 2. Write static theta elements.
    if (static_total > 0) {
      const ir::ValueId st =
          static_parts.size() == 1 ? static_parts[0] : b.concat(static_parts);
      packed = b.for_loop(
          b.constant_i32(0), b.constant_i32((int32_t)(static_total - 1)),
          {packed}, [&](ir::ValueId i, const std::vector<ir::ValueId>& carry) {
            const ir::ValueId elem = b.extract(st, {i});
            return std::vector<ir::ValueId>{
                b.dyn_store(carry[0],
                            {b.binary(ir::BinaryOp::IAdd,
                                      b.constant_i32((int32_t)hdr_len), i)},
                            elem)};
          })[0];
    }
    // 3. Copy each dynamic argument in flat storage order via DynView.
    ir::ValueId off = b.constant_i32((int32_t)prefix_len);
    for (size_t di = 0; di < dyn_vals.size(); ++di) {
      const ir::RegionValue* dv = dyn_vals[di];
      const ir::ValueId dlen = dyn_lens[di];
      const ir::ValueId flat =
          dv->view.dyn_rank == 1
              ? dv->v
              : b.dyn_view(dv->v, b.constant_i32(0), dlen,
                           dv->view.is_int ? ir::Elem::I32 : ir::Elem::F64);
      const ir::ValueId cur_off = off;
      packed = b.for_loop(
          b.constant_i32(0),
          b.binary(ir::BinaryOp::ISub, dlen, b.constant_i32(1)), {packed},
          [&](ir::ValueId i, const std::vector<ir::ValueId>& carry) {
            ir::ValueId elem = b.dyn_load(flat, {i});
            if (dv->view.is_int) elem = b.cast(ir::CastOp::ToF64, elem);
            return std::vector<ir::ValueId>{b.dyn_store(
                carry[0], {b.binary(ir::BinaryOp::IAdd, cur_off, i)}, elem)};
          })[0];
      off = b.binary(ir::BinaryOp::IAdd, off, dlen);
    }
    *parameter_count =
        has_dyn_arg || static_total > 0 ? std::max(1, (int)static_total) : 0;
    if (active_parameter_count) {
      *active_parameter_count = has_active_dyn || active_static_total > 0
                                    ? std::max(1, (int)active_static_total)
                                    : 0;
    }
    ir::RegionValue out_rv;
    out_rv.v = packed;
    out_rv.view.kind = ViewKind::Vector;
    out_rv.view.is_dyn = true;
    out_rv.view.dyn_rank = 1;
    out_rv.view.len = -1;
    out_rv.view.active = has_active_dyn || active_static_total > 0;
    return out_rv;
  }
  int64_t total = 0;
  int64_t active_total = 0;
  std::vector<ir::ValueId> parts;
  for (size_t ai = 0; ai < active.size(); ++ai) {
    const ir::RegionValue& value = active[ai];
    if (value.view.len > std::numeric_limits<int>::max() - total)
      c.refuse(e.name + ": active callback arguments are too large");
    total += value.view.len;
    if (active_is_diff[ai]) active_total += value.view.len;
    if (value.view.len == 0) continue;
    ir::ValueId x = c.materialize(value);
    if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
    parts.push_back(x);
  }
  *parameter_count = (int)total;
  if (active_parameter_count) *active_parameter_count = (int)active_total;
  if (total == 0) {
    ir::RegionValue zero;
    zero.known = true;
    zero.kv = {0.0};
    zero.view.kind = ViewKind::Vector;
    zero.view.len = 1;
    return zero;
  }
  return region_vector(parts.size() == 1 ? parts[0] : c.builder().concat(parts),
                       total);
}

LSH_COLD bool Lowering::region_variadic_algebra(const mir::Expr& e,
                                                ir::RegionCalls& c,
                                                ir::RegionValue* out) {
  const auto call = mir::algebra_call(e.name);
  if (!call || call->legacy) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a callback and an initial guess");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Vector)
    c.refuse(e.name + ": result must be a vector");
  const mir::FunDef* system =
      resolve_callback_fn(fun_defs, c, e, 0, "algebraic system", false);

  auto spec = std::make_shared<AlgebraSpec>();
  spec->system_name = mir::function_key(*system);
  spec->select(*call);
  ir::RegionValue controls;
  const bool runtime_controls =
      call->with_tolerance &&
      (in_write_array || !all_controls_known(*this, c, e, 2, 3));
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 2);
  } else if (call->with_tolerance) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[2], e.name + " relative tolerance");
    spec->function_tolerance =
        region_scalar_real(c, e.args[3], e.name + " function tolerance");
    spec->max_num_steps =
        region_scalar_int(c, e.args[4], e.name + " maximum steps");
  }

  int parameter_count = 0;
  int active_count = 0;
  const ir::RegionValue theta =
      region_callback_theta(c, e, call->callback_args_begin, e.args.size(),
                            *spec, &parameter_count, &active_count);
  const ir::RegionValue x = c.value(e.args[1]);
  if (x.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial guess must be a vector");
  const uint8_t active = in_write_array || active_count == 0 ? 0u : 0x1u;
  const ActiveCallbackGuard cb_guard(active_callbacks_, system,
                                     (int)CallbackFamily::Algebra);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Algebra, *system,
                            (int)x.view.len, spec->args,
                            active == 0 || c.values_only());
    if (!spec->prog)
      refuse_callback("the algebraic system " + spec->system_name,
                      spec->prog_why);
  }

  ir::OuterValue result;
  result.kind = ViewKind::Vector;
  result.len = x.view.len;
  std::vector<ir::RegionValue> inputs{x, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ALGEBRA_SOLVER, inputs, result, active,
                  in_write_array ? 0u : 0x2u, {}, spec, e.name);
  return true;
}

LSH_COLD bool Lowering::region_quadrature(const mir::Expr& e,
                                          ir::RegionCalls& c,
                                          ir::RegionValue* out) {
  const auto call = mir::quadrature_call(e.name);
  if (!call) return false;
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Real)
    c.refuse(e.name + ": result must be a real");

  size_t callback_end = e.args.size();
  if (call->legacy) {
    if (e.args.size() != 6 && e.args.size() != 7)
      c.refuse(e.name + ": expected 6 or 7 arguments");
    callback_end = 6;
  } else if (call->with_tolerance) {
    if (e.args.size() < 6)
      c.refuse(e.name + ": expected controls followed by callback arguments");
  } else if (e.args.size() < 3) {
    c.refuse(e.name + ": expected callback and integration bounds");
  }
  const mir::FunDef* integrand =
      resolve_callback_fn(fun_defs, c, e, 0, "integrand");

  auto spec = std::make_shared<QuadratureSpec>();
  spec->callback_name = mir::function_key(*integrand);
  spec->method = call->method;
  ir::RegionValue controls;
  const bool has_controls =
      call->legacy ? e.args.size() == 7 : call->with_tolerance;
  const size_t ctrl_begin = call->legacy ? 6 : 3;
  const size_t ctrl_count = call->legacy ? 1 : 3;
  const bool runtime_controls =
      has_controls &&
      (in_write_array ||
       !all_controls_known(*this, c, e, ctrl_begin, ctrl_count));
  if (runtime_controls) {
    controls = region_solver_controls(c, e, ctrl_begin, ctrl_count);
  } else if (call->legacy && e.args.size() == 7) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[6], "quadrature tolerance");
  } else if (call->with_tolerance) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[3], "quadrature relative tolerance");
    spec->absolute_tolerance =
        region_scalar_real(c, e.args[4], "quadrature absolute tolerance");
    spec->max_steps = static_cast<int>(
        region_scalar_int(c, e.args[5], "quadrature maximum steps"));
  }

  int active_count = 0;
  const ir::RegionValue theta =
      region_callback_theta(c, e, call->callback_args_begin, callback_end,
                            *spec, &spec->parameter_count, &active_count);
  const uint8_t variant =
      in_write_array
          ? 0u
          : static_cast<uint8_t>((c.autodiff(e.args[1]) ? 0x1u : 0u) |
                                 (c.autodiff(e.args[2]) ? 0x2u : 0u) |
                                 (active_count != 0 ? 0x4u : 0u));
  const ActiveCallbackGuard cb_guard(active_callbacks_, integrand,
                                     (int)CallbackFamily::Quadrature);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Quadrature, *integrand, 1,
                            spec->args, variant == 0 || c.values_only());
    if (!spec->prog) {
      refuse_callback("the quadrature integrand " + spec->callback_name,
                      spec->prog_why);
    } else if (!in_write_array) {
      spec->direct_adj = direct_callback_program(*spec, &spec->direct_adj_why);
      spec->direct_adj_enabled =
          spec->direct_adj && !debug_env("STANLI_NO_QUADRATURE_DIRECT");
    }
  }

  const ir::RegionValue a = c.value(e.args[1]);
  const ir::RegionValue b = c.value(e.args[2]);
  if (!region_scalar(a) || !region_scalar(b))
    c.refuse(e.name + ": integration bounds must be scalar");
  ir::OuterValue result;
  std::vector<ir::RegionValue> inputs{a, b, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_QUADRATURE, inputs, result, variant, variant, {}, spec,
                  e.name);
  return true;
}

LSH_COLD bool Lowering::region_laplace(const mir::Expr& e, ir::RegionCalls& c,
                                       ir::RegionValue* out) {
  const auto call = mir::laplace_call(e.name);
  if (!call) return false;
  if (!call->is_builtin()) {
    // General user-defined likelihood:
    //   laplace_marginal(ll_fun, ll_args..., b, K_fun, K_args... [,
    //   options...]) laplace_latent_rng(ll_fun, ll_args..., b, K_fun, K_args...
    //   [, options...]) laplace_latent_solve(ll_fun, ll_args..., b, K_fun,
    //   K_args... [, options...])
    const size_t tol_count = call->with_tol ? 6 : 0;
    if (e.args.size() < 4 + tol_count) c.refuse(e.name + ": too few arguments");
    const mir::FunDef* ll_fun =
        resolve_callback_fn(fun_defs, c, e, 0, "likelihood function");
    if (ll_fun->arg_names.empty())
      c.refuse(e.name + ": likelihood function must take latent theta first");

    const size_t n_ll_args = ll_fun->arg_names.size() - 1;
    const size_t blk_idx = 1 + n_ll_args;
    const size_t k_fun_idx = blk_idx + 1;
    const size_t cov_begin = k_fun_idx + 1;
    if (e.args.size() < cov_begin + tol_count)
      c.refuse(e.name + ": argument count does not match likelihood signature");
    const size_t cov_end = e.args.size() - tol_count;
    const mir::FunDef* k_fun =
        resolve_callback_fn(fun_defs, c, e, k_fun_idx, "covariance function");

    auto as_f64 = [&](const ir::RegionValue& rv) {
      ir::RegionValue r = rv;
      if (r.view.is_int) {
        r.v = c.builder().cast(ir::CastOp::ToF64, c.materialize(r));
        r.view.is_int = false;
      }
      return r;
    };

    const ir::RegionValue blk = c.value(e.args[blk_idx]);
    if (!region_scalar(blk))
      c.refuse(e.name + ": hessian_block_size must be a scalar integer");

    // Infer n_theta from theta_0 (for *_tol) or from covariance matrix shape.
    int64_t n_theta = -1;
    ir::RegionValue t0;
    if (call->with_tol) {
      t0 = c.value(e.args[cov_end]);
      if (t0.view.kind != ViewKind::Vector)
        c.refuse(e.name + ": theta_0 must be a vector");
      n_theta = t0.view.len;
    } else if (call->is_rng && e.unsized.leaf == mir::UnsizedLeaf::Vector) {
      // Fall through to K_fun probing below if dynamic.
    }

    auto spec = std::make_shared<LaplaceMarginalSpec>();
    spec->callback_name = mir::function_key(*k_fun);
    spec->likelihood = mir::LaplaceLikelihood::General;
    spec->with_tol = call->with_tol;
    spec->is_rng = call->is_rng;
    spec->is_solve = call->is_solve;

    int cov_param_count = 0;
    const ir::RegionValue cov_theta = region_callback_theta(
        c, e, cov_begin, cov_end, *spec, &cov_param_count);
    spec->cov_theta_len = cov_param_count;

    // Compile K_fun once (probing output matrix dimension when n_theta == -1).
    const bool values_only =
        call->is_rng || call->is_solve || in_write_array || c.values_only();
    const uint8_t cov_act = !values_only && cov_param_count > 0
                                ? LaplaceMarginalSpec::kCovActive
                                : 0u;
    {
      const ActiveCallbackGuard cov_guard(active_callbacks_, k_fun,
                                          (int)CallbackFamily::Covariance);
      if (!cov_guard.inserted) {
        if (n_theta < 0)
          c.refuse(e.name +
                   ": cannot infer covariance dimension on recursive callback");
        spec->prog.reset();
        spec->prog_why = "deferred recursive solver callback";
      } else {
        compile_cached_callback(*spec, CallbackFamily::Covariance, *k_fun,
                                n_theta > 0 ? (int)n_theta : 0, spec->args,
                                cov_act == 0u || values_only);
        if (!spec->prog)
          refuse_callback("the covariance function " + spec->callback_name,
                          spec->prog_why);
        if (n_theta < 0) {
          // Covariance matrix outputs n_theta * n_theta entries.
          int64_t total_out = 0;
          for (const auto& o : spec->prog->outs) total_out += o.len;
          int64_t d = 0;
          while (d * d < total_out) ++d;
          if (d <= 0 || d * d != total_out)
            c.refuse(e.name +
                     ": covariance function must return a square matrix");
          n_theta = d;
        }
      }
    }
    spec->n_theta = n_theta;

    // Pack ll_args using a separate RetainedCallback descriptor.
    RetainedCallback ll_cb;
    int ll_eta_count = 0;
    const ir::RegionValue ll_eta =
        region_callback_theta(c, e, 1, 1 + n_ll_args, ll_cb, &ll_eta_count);
    spec->ll_eta_len = ll_eta_count;

    const bool need_h2 = !values_only;
    const ActiveCallbackGuard ll_guard(active_callbacks_, ll_fun,
                                       (int)CallbackFamily::LaplaceLl);
    if (!ll_guard.inserted) {
      spec->prog.reset();
      spec->prog_why = "deferred recursive solver callback";
    } else {
      auto ll_res = ir::compile_laplace_ll_programs(
          *ll_fun, fun_defs, (int)n_theta, ll_cb.args, ll_cb.x_r, need_h2,
          higher_order_hook());
      if (!ll_res.ok)
        refuse_callback("the likelihood function " + mir::function_key(*ll_fun),
                        ll_res.why);

      auto lp = std::make_shared<LaplaceGeneralPrograms>();
      lp->primal = std::move(ll_res.primal);
      lp->jvp = std::move(ll_res.jvp);
      lp->h2 = std::move(ll_res.h2);
      lp->n_theta = ll_res.n_theta;
      lp->n_eta = ll_res.n_eta;
      lp->n_xr = ll_res.n_xr;
      lp->x_r = std::move(ll_res.x_r);
      lp->theta_off = ll_res.theta_off;
      lp->eta_off = ll_res.eta_off;
      lp->xr_off = ll_res.xr_off;
      lp->jvp_v1_off = ll_res.jvp_v1_off;
      lp->h2_v1_off = ll_res.h2_v1_off;
      lp->h2_v2_off = ll_res.h2_v2_off;
      lp->primal_in_len = ll_res.primal_in_len;
      lp->jvp_in_len = ll_res.jvp_in_len;
      lp->h2_in_len = ll_res.h2_in_len;
      spec->ll_progs = std::move(lp);
    }

    const uint8_t eta_act =
        !values_only && ll_eta_count > 0 ? LaplaceMarginalSpec::kEtaActive : 0u;
    const uint8_t variant = (call->is_rng || call->is_solve)
                                ? 0u
                                : static_cast<uint8_t>(eta_act | cov_act);

    // Pack into at most 4 inputs (KernelCtx::in[6]):
    //   in[0]: controls ([block_size] or [block_size, tol, max_num_steps,
    //                    solver, max_ls, allow_fallthrough])
    //   optional theta_0 (iff with_tol)
    //   optional ll_eta (iff ll_eta_len > 0)
    //   optional cov_theta (iff cov_theta_len > 0)
    std::vector<ir::RegionValue> inputs;
    std::vector<ir::ValueId> ctrl_parts{c.materialize(as_f64(blk))};
    if (call->with_tol) {
      for (size_t k = 1; k < 6; ++k) {
        ir::RegionValue cv = c.value(e.args[cov_end + k]);
        if (!region_scalar(cv))
          c.refuse(e.name + ": laplace options field must be scalar");
        ctrl_parts.push_back(c.materialize(as_f64(cv)));
      }
    }
    inputs.push_back(region_vector(c.builder().concat(ctrl_parts),
                                   (int64_t)ctrl_parts.size()));
    if (call->with_tol) inputs.push_back(as_f64(t0));
    uint8_t in_mask = 0u;
    if (ll_eta_count > 0 || ll_eta.view.is_dyn) {
      if (eta_act) in_mask |= static_cast<uint8_t>(1u << inputs.size());
      inputs.push_back(ll_eta);
    }
    if (cov_param_count > 0 || cov_theta.view.is_dyn) {
      if (cov_act) in_mask |= static_cast<uint8_t>(1u << inputs.size());
      inputs.push_back(cov_theta);
    }

    ir::OuterValue result;
    if (call->is_solve) {
      result.kind = ViewKind::Vector;
      result.len = n_theta + n_theta * n_theta;
      *out = c.kernel(OP_LAPLACE_LATENT_SOLVE, inputs, result, 0u, 0u, {}, spec,
                      e.name);
    } else if (call->is_rng) {
      result.kind = ViewKind::Vector;
      result.len = n_theta;
      *out = c.kernel(OP_LAPLACE_LATENT_RNG, inputs, result, 0u, 0u, {}, spec,
                      e.name);
    } else {
      result.kind = ViewKind::Flat;
      result.len = 1;
      *out = c.kernel(OP_LAPLACE_MARGINAL, inputs, result, variant, in_mask, {},
                      spec, e.name);
    }
    return true;
  }
  const bool has_phi = call->has_phi();
  const size_t k_fun_idx = has_phi ? 5 : 4;
  const size_t cov_begin = k_fun_idx + 1;
  const size_t tol_count = call->with_tol ? 6 : 0;
  if (e.args.size() < cov_begin + tol_count)
    c.refuse(e.name + ": too few arguments");
  const size_t cov_end = e.args.size() - tol_count;
  const mir::FunDef* k_fun =
      resolve_callback_fn(fun_defs, c, e, k_fun_idx, "covariance function");

  auto as_f64 = [&](const ir::RegionValue& rv) {
    ir::RegionValue r = rv;
    if (r.view.is_int) {
      r.v = c.builder().cast(ir::CastOp::ToF64, c.materialize(r));
      r.view.is_int = false;
    }
    return r;
  };

  const ir::RegionValue y = c.value(e.args[0]);
  const ir::RegionValue y_idx = c.value(e.args[1]);
  if (y.view.kind != ViewKind::Array || y_idx.view.kind != ViewKind::Array ||
      y.view.len != y_idx.view.len)
    c.refuse(e.name + ": y and y_index must be matching 1D integer arrays");
  const size_t phi_arg = has_phi ? 2 : 0;
  const size_t mean_arg = has_phi ? 3 : 2;
  const size_t blk_arg = has_phi ? 4 : 3;
  ir::RegionValue phi;
  if (has_phi) {
    phi = c.value(e.args[phi_arg]);
    if (!region_scalar(phi)) c.refuse(e.name + ": phi must be a scalar");
  }
  const ir::RegionValue mean = c.value(e.args[mean_arg]);
  if (mean.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": mean must be a vector");
  const ir::RegionValue blk = c.value(e.args[blk_arg]);
  if (!region_scalar(blk))
    c.refuse(e.name + ": hessian_block_size must be a scalar integer");

  auto spec = std::make_shared<LaplaceMarginalSpec>();
  spec->callback_name = mir::function_key(*k_fun);
  spec->likelihood = call->likelihood;
  spec->with_tol = call->with_tol;
  spec->is_rng = call->is_rng;
  spec->has_phi = has_phi;
  spec->n_y = y.view.len;
  spec->n_theta = mean.view.len;

  int cov_param_count = 0;
  const ir::RegionValue cov_theta =
      region_callback_theta(c, e, cov_begin, cov_end, *spec, &cov_param_count);
  spec->cov_theta_len = cov_param_count;

  const bool values_only = call->is_rng || in_write_array || c.values_only();
  const uint8_t mean_act = !values_only && c.autodiff(e.args[mean_arg])
                               ? LaplaceMarginalSpec::kMeanActive
                               : 0u;
  const uint8_t phi_act = has_phi && !values_only && c.autodiff(e.args[phi_arg])
                              ? LaplaceMarginalSpec::kPhiActive
                              : 0u;
  const uint8_t cov_act = !values_only && cov_param_count > 0
                              ? LaplaceMarginalSpec::kCovActive
                              : 0u;
  const uint8_t variant =
      call->is_rng ? 0u : static_cast<uint8_t>(mean_act | phi_act | cov_act);

  const ActiveCallbackGuard cov_guard(active_callbacks_, k_fun,
                                      (int)CallbackFamily::Covariance);
  if (!cov_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Covariance, *k_fun,
                            (int)spec->n_theta, spec->args,
                            variant == 0u || values_only);
    if (!spec->prog)
      refuse_callback("the covariance function " + spec->callback_name,
                      spec->prog_why);
  }

  // Pack into at most 6 inputs (KernelCtx::in[6]):
  //   in[0]: y_and_idx (2 * n_y, double-encoded ints)
  //   in[1]: mean (vector[n_theta])
  //   in[2]: phi (scalar, iff has_phi)
  //   in[2/3]: controls ([block_size] or [block_size, tol, max_num_steps,
  //            solver, max_ls, allow_fallthrough])
  //   in[3/4]: theta_0 (vector[n_theta], iff with_tol)
  //   last:    cov_theta (iff cov_param_count > 0)
  std::vector<ir::RegionValue> inputs;
  const ir::RegionValue y_f = as_f64(y);
  const ir::RegionValue yi_f = as_f64(y_idx);
  std::vector<ir::ValueId> y_parts;
  if (y.view.len > 0) {
    y_parts.push_back(c.materialize(y_f));
    y_parts.push_back(c.materialize(yi_f));
  }
  ir::RegionValue y_packed =
      y.view.len > 0
          ? region_vector(c.builder().concat(y_parts), 2 * y.view.len)
          : region_vector(c.builder().constant_vec({}), 0);
  inputs.push_back(y_packed);
  inputs.push_back(as_f64(mean));
  const size_t mean_slot = 1;
  size_t phi_slot = 0;
  if (has_phi) {
    phi_slot = inputs.size();
    inputs.push_back(as_f64(phi));
  }
  std::vector<ir::ValueId> ctrl_parts{c.materialize(as_f64(blk))};
  if (call->with_tol) {
    for (size_t k = 1; k < 6; ++k) {
      ir::RegionValue cv = c.value(e.args[cov_end + k]);
      if (!region_scalar(cv))
        c.refuse(e.name + ": laplace options field must be scalar");
      ctrl_parts.push_back(c.materialize(as_f64(cv)));
    }
  }
  inputs.push_back(region_vector(c.builder().concat(ctrl_parts),
                                 (int64_t)ctrl_parts.size()));
  if (call->with_tol) {
    ir::RegionValue t0 = c.value(e.args[cov_end]);
    if (t0.view.kind != ViewKind::Vector)
      c.refuse(e.name + ": theta_0 must be a vector");
    inputs.push_back(as_f64(t0));
  }
  if (cov_param_count > 0 || cov_theta.view.is_dyn) inputs.push_back(cov_theta);

  ir::OuterValue result;
  if (call->is_rng) {
    result.kind = ViewKind::Vector;
    result.len = spec->n_theta;
    *out = c.kernel(OP_LAPLACE_LATENT_RNG, inputs, result, 0u, 0u, {}, spec,
                    e.name);
  } else {
    result.kind = ViewKind::Flat;
    result.len = 1;
    uint8_t in_mask = 0u;
    if (mean_act) in_mask |= static_cast<uint8_t>(1u << mean_slot);
    if (phi_act) in_mask |= static_cast<uint8_t>(1u << phi_slot);
    if (cov_act) in_mask |= static_cast<uint8_t>(1u << (inputs.size() - 1));
    *out = c.kernel(OP_LAPLACE_MARGINAL, inputs, result, variant, in_mask, {},
                    spec, e.name);
  }
  return true;
}

LSH_COLD bool Lowering::region_ode(const mir::Expr& e, ir::RegionCalls& c,
                                   ir::RegionValue* out) {
  const auto call = mir::ode_call(e.name);
  if (!call || call->method == mir::OdeMethod::Adjoint) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a right-hand side, state, and times");

  const mir::FunDef* rhs =
      resolve_callback_fn(fun_defs, c, e, 0, "right-hand side", false, true);

  auto spec = std::make_shared<OdeSpec>();
  spec->rhs_name = mir::function_key(*rhs);
  spec->solver = ode_solver(call->method);
  spec->legacy = call->legacy;
  spec->with_tolerance = call->with_tolerance;
  spec->stiff = spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS;
  stamp_ode_defaults(*spec);
  const ir::RegionValue z0 = c.value(e.args[1]);
  if ((!call->legacy && z0.view.kind != ViewKind::Vector) ||
      (call->legacy && z0.view.kind != ViewKind::Array))
    c.refuse(e.name + ": initial state has the wrong logical type");
  const int64_t S = z0.view.len;
  const ir::RegionValue t0 = c.value(e.args[2]);
  const ir::RegionValue ts = c.value(e.args[3]);
  if (!region_scalar(t0)) c.refuse("ODE initial time must be scalar");
  if (ts.view.kind != ViewKind::Array)
    c.refuse("ODE output times must be an array");
  spec->ts.resize((size_t)ts.view.len);
  const int64_t N = ts.view.len;
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");
  if (c.unreachable()) {
    // An earlier error always throws first, as Stan's does, so the solver
    // never runs and its right-hand side need not compile.
    out->view.kind = ViewKind::Array;
    out->view.len = N * S;
    out->view.dims = {N, S};
    out->view.leaf = call->legacy ? ViewKind::Flat : ViewKind::Vector;
    out->known = true;
    out->kv.assign((size_t)(N * S), std::numeric_limits<double>::quiet_NaN());
    return true;
  }
  if (S == 0 || N == 0) {
    // Stan Math's check_nonzero_size, which the solver runs before it
    // integrates, naming the function that the model called. The result
    // has no values, so no kernel runs to raise it.
    MessageSpec reject;
    reject.chunks = {e.name + ": " + (S == 0 ? "initial state" : "times") +
                     " has size 0, but must have a non-zero size"};
    reject.error = MessageError::InvalidArgument;
    c.builder().message(ir::OpKind::Reject, reject, {});
    out->view.kind = ViewKind::Array;
    out->view.len = 0;
    out->view.dims = {N, S};
    out->view.leaf = call->legacy ? ViewKind::Flat : ViewKind::Vector;
    out->known = true;
    out->kv.clear();
    return true;
  }

  ir::RegionValue theta, controls;
  const bool has_controls =
      call->legacy ? e.args.size() == 10 : call->with_tolerance;
  const size_t ctrl_begin = call->legacy ? 7 : 4;
  const bool runtime_controls =
      has_controls &&
      (in_write_array || !all_controls_known(*this, c, e, ctrl_begin, 3));
  bool theta_active = false;
  if (call->legacy) {
    if (e.args.size() != 7 && e.args.size() != 10)
      c.refuse(e.name + ": expected 7 or 10 arguments");
    theta = c.value(e.args[4]);
    if (theta.view.kind != ViewKind::Array)
      c.refuse(e.name + ": parameters are not an array");
    theta_active = c.autodiff(e.args[4]);
    spec->x_r = region_vector_real(c, e.args[5], "ODE real data");
    auto xi = region_eval(c, e.args[6]);
    if (!xi) c.refuse("ODE integer data must be data-only and known");
    if (!xi->is_int) c.refuse(e.name + ": integer data is real-valued");
    spec->x_i.assign(xi->i.begin(), xi->i.end());
    if (runtime_controls) {
      controls = region_solver_controls(c, e, 7);
    } else if (e.args.size() == 10) {
      spec->rtol = region_scalar_real(c, e.args[7], "ODE relative tolerance");
      spec->atol = region_scalar_real(c, e.args[8], "ODE absolute tolerance");
      spec->max_steps = static_cast<long>(
          region_scalar_real(c, e.args[9], "ODE maximum steps"));
    }
    spec->args.resize(3);
    spec->args[0].is_param = true;
    spec->args[0].len = (int)theta.view.len;
    spec->args[1].len = (int)spec->x_r.size();
    spec->args[1].reals = spec->x_r;
    spec->args[2].is_int = true;
    spec->args[2].ints = spec->x_i;
  } else {
    if (runtime_controls) {
      controls = region_solver_controls(c, e, 4);
    } else if (call->with_tolerance) {
      spec->rtol = region_scalar_real(c, e.args[4], "ODE relative tolerance");
      spec->atol = region_scalar_real(c, e.args[5], "ODE absolute tolerance");
      spec->max_steps = region_scalar_int(c, e.args[6], "ODE maximum steps");
    }
    int parameter_count = 0;
    int active_count = 0;
    theta =
        region_callback_theta(c, e, call->callback_args_begin, e.args.size(),
                              *spec, &parameter_count, &active_count);
    theta_active = active_count != 0;
  }
  const uint8_t activity =
      in_write_array
          ? 0u
          : static_cast<uint8_t>((c.autodiff(e.args[1]) ? 0x1u : 0u) |
                                 (theta_active ? 0x2u : 0u) |
                                 (c.autodiff(e.args[2]) ? 0x4u : 0u) |
                                 (c.autodiff(e.args[3]) ? 0x8u : 0u));
  const ActiveCallbackGuard cb_guard(active_callbacks_, rhs,
                                     (int)CallbackFamily::Ode);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Ode, *rhs, (int)S,
                            spec->args, activity == 0 || c.values_only());
    if (!spec->prog)
      refuse_callback("the ODE right-hand side " + spec->rhs_name,
                      spec->prog_why);
  }
  // The generated derivative program, as emit_ode attaches it.
  if (spec->prog &&
      (spec->solver == OdeSpec::RK45 || spec->solver == OdeSpec::CKRK ||
       spec->solver == OdeSpec::BDF || spec->solver == OdeSpec::ADAMS)) {
    spec->direct_rk = direct_callback_program(*spec, &spec->direct_rk_why);
    spec->direct_rk_enabled =
        spec->direct_rk && !debug_env("STANLI_NO_ODE_DIRECT_RK");
  }

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = call->legacy ? ViewKind::Flat : ViewKind::Vector;
  std::vector<ir::RegionValue> inputs{z0, theta, t0, ts};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ODE, inputs, result, SolverActivity{activity}.byte(),
                  activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

LSH_COLD bool Lowering::region_ode_adjoint(const mir::Expr& e,
                                           ir::RegionCalls& c,
                                           ir::RegionValue* out) {
  const auto call = mir::ode_call(e.name);
  if (!call || call->method != mir::OdeMethod::Adjoint) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a right-hand side and solver controls");

  const mir::FunDef* rhs =
      resolve_callback_fn(fun_defs, c, e, 0, "right-hand side", false, true);

  auto spec = std::make_shared<OdeAdjointSpec>();
  spec->rhs_name = mir::function_key(*rhs);
  spec->callback_name = spec->rhs_name;
  const auto real = [&](size_t i, const char* role) {
    return region_scalar_real(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  const auto reals = [&](size_t i, const char* role) {
    return region_vector_real(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  const auto integer = [&](size_t i, const char* role) {
    return region_scalar_int(c, e.args[i], std::string("adjoint ODE ") + role);
  };
  const bool runtime_controls =
      in_write_array || !all_controls_known(*this, c, e, 4, 11);
  if (!runtime_controls) {
    spec->relative_tolerance_forward = real(4, "forward relative tolerance");
    spec->absolute_tolerance_forward = reals(5, "forward absolute tolerance");
    spec->relative_tolerance_backward = real(6, "backward relative tolerance");
    spec->absolute_tolerance_backward = reals(7, "backward absolute tolerance");
    spec->relative_tolerance_quadrature =
        real(8, "quadrature relative tolerance");
    spec->absolute_tolerance_quadrature =
        real(9, "quadrature absolute tolerance");
    spec->max_num_steps = integer(10, "maximum steps");
    spec->num_steps_between_checkpoints = integer(11, "checkpoint interval");
    spec->interpolation_polynomial =
        (int)integer(12, "interpolation polynomial");
    spec->solver_forward = (int)integer(13, "forward solver");
    spec->solver_backward = (int)integer(14, "backward solver");
  }

  const ir::RegionValue y0 = c.value(e.args[1]);
  const ir::RegionValue t0 = c.value(e.args[2]);
  const ir::RegionValue ts = c.value(e.args[3]);
  if (y0.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial state must be a vector");
  if (!region_scalar(t0)) c.refuse(e.name + ": initial time must be scalar");
  if (ts.view.kind != ViewKind::Array)
    c.refuse(e.name + ": output times must be an array");
  const int64_t S = y0.view.len;
  const int64_t N = ts.view.len;
  if (!runtime_controls &&
      ((int64_t)spec->absolute_tolerance_forward.size() != S ||
       (int64_t)spec->absolute_tolerance_backward.size() != S))
    c.refuse(e.name + ": absolute tolerance vectors must match state size");
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");

  ir::RegionValue controls;
  if (runtime_controls) {
    std::vector<ir::ValueId> parts;
    for (size_t k = 4; k < 15; ++k) {
      const ir::RegionValue value = c.value(e.args[k]);
      const bool vector = k == 5 || k == 7;
      if (vector ? value.view.kind != ViewKind::Vector || value.view.len != S
                 : !region_scalar(value))
        c.refuse("adjoint ODE control shape mismatch");
      if (value.view.len == 0) continue;
      ir::ValueId x = c.materialize(value);
      if (value.view.is_int) x = c.builder().cast(ir::CastOp::ToF64, x);
      parts.push_back(x);
    }
    controls = region_vector(c.builder().concat(parts), 2 * S + 9);
  }

  int parameter_count = 0;
  int active_count = 0;
  const ir::RegionValue theta =
      region_callback_theta(c, e, call->callback_args_begin, e.args.size(),
                            *spec, &parameter_count, &active_count);
  const uint8_t activity =
      in_write_array
          ? 0u
          : static_cast<uint8_t>((c.autodiff(e.args[1]) ? 0x1u : 0u) |
                                 (c.autodiff(e.args[2]) ? 0x2u : 0u) |
                                 (c.autodiff(e.args[3]) ? 0x4u : 0u) |
                                 (active_count != 0 ? 0x8u : 0u));
  const ActiveCallbackGuard cb_guard(active_callbacks_, rhs,
                                     (int)CallbackFamily::Ode);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Ode, *rhs, (int)S,
                            spec->args, activity == 0 || c.values_only());
    if (!spec->prog)
      refuse_callback("the adjoint ODE right-hand side " + spec->rhs_name,
                      spec->prog_why);
  }

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = ViewKind::Vector;
  std::vector<ir::RegionValue> inputs{y0, t0, ts, theta};
  if (runtime_controls) inputs.push_back(controls);
  *out =
      c.kernel(OP_ODE_ADJOINT, inputs, result, SolverActivity{activity}.byte(),
               activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

LSH_COLD bool Lowering::region_dae(const mir::Expr& e, ir::RegionCalls& c,
                                   ir::RegionValue* out) {
  const auto call = mir::dae_call(e.name);
  if (!call) return false;
  if (e.args.size() < call->callback_args_begin ||
      e.args[0].kind != mir::Expr::Var)
    c.refuse(e.name + ": expected a residual, initial conditions, and times");

  const mir::FunDef* residual =
      resolve_callback_fn(fun_defs, c, e, 0, "residual", false, true);

  auto spec = std::make_shared<DaeSpec>();
  spec->residual_name = mir::function_key(*residual);
  spec->callback_name = spec->residual_name;
  const ir::RegionValue t0 = c.value(e.args[3]);
  const ir::RegionValue ts = c.value(e.args[4]);
  if (!region_scalar(t0)) c.refuse("DAE initial time must be scalar");
  if (ts.view.kind != ViewKind::Array)
    c.refuse("DAE output times must be an array");
  if (c.autodiff(e.args[3]) || c.autodiff(e.args[4]))
    c.refuse(e.name + ": initial time and output times must be data");
  spec->ts.resize((size_t)ts.view.len);
  ir::RegionValue controls;
  const bool runtime_controls =
      call->with_tolerance &&
      (in_write_array || !all_controls_known(*this, c, e, 5, 3));
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 5);
  } else if (call->with_tolerance) {
    spec->rtol = region_scalar_real(c, e.args[5], "DAE relative tolerance");
    spec->atol = region_scalar_real(c, e.args[6], "DAE absolute tolerance");
    spec->max_steps = region_scalar_int(c, e.args[7], "DAE maximum steps");
  }

  const ir::RegionValue y0 = c.value(e.args[1]);
  const ir::RegionValue yp0 = c.value(e.args[2]);
  if (y0.view.kind != ViewKind::Vector || yp0.view.kind != ViewKind::Vector)
    c.refuse(e.name + ": initial state and derivative must be vectors");
  if (y0.view.len != yp0.view.len)
    c.refuse(e.name + ": initial state and derivative sizes differ");
  const int64_t S = y0.view.len;
  const int64_t N = ts.view.len;
  if (S < 0 || N < 0 || (N && S > std::numeric_limits<int32_t>::max() / N))
    c.refuse(e.name + ": result is too large");

  int parameter_count = 0;
  int active_count = 0;
  const ir::RegionValue theta =
      region_callback_theta(c, e, call->callback_args_begin, e.args.size(),
                            *spec, &parameter_count, &active_count);
  const uint8_t activity =
      in_write_array
          ? 0u
          : static_cast<uint8_t>((c.autodiff(e.args[1]) ? 0x1u : 0u) |
                                 (c.autodiff(e.args[2]) ? 0x2u : 0u) |
                                 (active_count != 0 ? 0x4u : 0u));
  const ActiveCallbackGuard cb_guard(active_callbacks_, residual,
                                     (int)CallbackFamily::Dae);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Dae, *residual, (int)S,
                            spec->args, activity == 0 || c.values_only());
    if (!spec->prog)
      refuse_callback("the DAE residual " + spec->residual_name,
                      spec->prog_why);
  }

  ir::OuterValue result;
  result.kind = ViewKind::Array;
  result.len = N * S;
  result.dims = {N, S};
  result.leaf = ViewKind::Vector;
  std::vector<ir::RegionValue> inputs{y0, yp0, theta, t0, ts};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_DAE, inputs, result, SolverActivity{activity}.byte(),
                  activity, {(int32_t)N, (int32_t)S}, spec, e.name);
  return true;
}

LSH_COLD bool Lowering::region_higher_order(const mir::Expr& e,
                                            ir::RegionCalls& c,
                                            ir::RegionValue* out) {
  const auto higher_order = mir::higher_order_call(e);
  if (!higher_order) return false;
  if (callback_depth_ >= kMaxCallbackDepth)
    c.refuse(e.name + ": solver callback nesting exceeds limit");
  const CallbackDepthGuard depth_guard(callback_depth_);
  if (higher_order->family == mir::HigherOrderFamily::Integrate1D)
    return region_quadrature(e, c, out);
  if (higher_order->family == mir::HigherOrderFamily::Laplace)
    return region_laplace(e, c, out);
  if (higher_order->family == mir::HigherOrderFamily::Ode)
    return region_ode_adjoint(e, c, out) || region_ode(e, c, out);
  if (higher_order->family == mir::HigherOrderFamily::Dae)
    return region_dae(e, c, out);
  if (higher_order->family != mir::HigherOrderFamily::Algebra) return false;
  if (region_variadic_algebra(e, c, out)) return true;
  if (e.name != "algebra_solver" && e.name != "algebra_solver_newton")
    return false;
  if (e.args.size() != 5 && e.args.size() != 8)
    c.refuse("algebra_solver: expected 5 or 8 arguments");
  if (e.args[0].kind != mir::Expr::Var)
    c.refuse("algebra_solver: system is not a function name");
  if (e.unsized.depth != 0 || e.unsized.leaf != mir::UnsizedLeaf::Vector)
    c.refuse("algebra_solver: result must be a vector");
  const mir::FunDef* system =
      resolve_callback_fn(fun_defs, c, e, 0, "algebraic system", false);
  if (system->arg_names.size() != 4)
    c.refuse("algebra_solver: system argument metadata is incomplete");

  auto spec = std::make_shared<AlgebraSpec>();
  spec->system_name = mir::function_key(*system);
  spec->select(*mir::algebra_call(e.name));
  spec->x_r = region_vector_real(c, e.args[3], "algebra_solver x_r");
  auto xi = region_eval(c, e.args[4]);
  if (!xi || !xi->is_int || xi->i.size() != xi->r.size())
    c.refuse("algebra_solver: malformed integer data argument");
  spec->x_i.assign(xi->i.begin(), xi->i.end());
  ir::RegionValue controls;
  const bool runtime_controls =
      e.args.size() == 8 &&
      (in_write_array || !all_controls_known(*this, c, e, 5, 3));
  if (runtime_controls) {
    controls = region_solver_controls(c, e, 5);
  } else if (e.args.size() == 8) {
    spec->relative_tolerance =
        region_scalar_real(c, e.args[5], "algebra_solver relative tolerance");
    spec->function_tolerance =
        region_scalar_real(c, e.args[6], "algebra_solver function tolerance");
    spec->max_num_steps = static_cast<long>(
        region_scalar_real(c, e.args[7], "algebra_solver maximum steps"));
  }

  const ir::RegionValue x = c.value(e.args[1]);
  const ir::RegionValue y = c.value(e.args[2]);
  if (x.view.kind != ViewKind::Vector || y.view.kind != ViewKind::Vector)
    c.refuse("algebra_solver: initial guess and parameters must be vectors");
  if (spec->x_r.size() > (size_t)std::numeric_limits<int>::max())
    c.refuse("algebra_solver: argument is too large");

  std::vector<RhsArg> args(3);
  args[0].is_param = true;
  args[0].len = (int)y.view.len;
  args[1].len = (int)spec->x_r.size();
  args[2].is_int = true;
  args[2].ints = spec->x_i;
  const uint8_t active = in_write_array || !c.autodiff(e.args[2]) ? 0u : 0x1u;
  const ActiveCallbackGuard cb_guard(active_callbacks_, system,
                                     (int)CallbackFamily::Algebra);
  if (!cb_guard.inserted) {
    spec->prog.reset();
    spec->prog_why = "deferred recursive solver callback";
  } else {
    compile_cached_callback(*spec, CallbackFamily::Algebra, *system,
                            (int)x.view.len, args,
                            active == 0 || c.values_only());
    if (!spec->prog)
      refuse_callback("the algebraic system " + spec->system_name,
                      spec->prog_why);
  }

  ir::OuterValue result;
  result.kind = ViewKind::Vector;
  result.len = x.view.len;
  std::vector<ir::RegionValue> inputs{x, y};
  if (runtime_controls) inputs.push_back(controls);
  *out = c.kernel(OP_ALGEBRA_SOLVER, inputs, result, active,
                  in_write_array ? 0u : 0x2u, {}, spec, e.name);
  return true;
}

std::optional<DataMap::Entry> Lowering::region_eval(ir::RegionCalls& c,
                                                    const mir::Expr& arg) {
  mir::Expr literal;
  if (!c.literal(arg, &literal)) return std::nullopt;
  return try_eval_pure(literal);
}

double Lowering::region_scalar_real(ir::RegionCalls& c, const mir::Expr& arg,
                                    const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) c.refuse(role + " must be data-only and known at compile time");
  if (value->is_int) {
    if (value->i.size() != 1) c.refuse(role + " must be one real");
    return static_cast<double>(value->i[0]);
  }
  if (value->r.size() != 1) c.refuse(role + " must be one real");
  return value->r[0];
}

long Lowering::region_scalar_int(ir::RegionCalls& c, const mir::Expr& arg,
                                 const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) c.refuse(role + " must be data-only and known at compile time");
  if (!value->is_int || value->i.size() != 1)
    c.refuse(role + " must be one integer");
  return value->i[0];
}

std::vector<double> Lowering::region_vector_real(ir::RegionCalls& c,
                                                 const mir::Expr& arg,
                                                 const std::string& role) {
  auto value = region_eval(c, arg);
  if (!value) {
    // An argument that Stan Math rejects (segment(ts, 0, N)) lowers to an
    // error that the region throws before the call runs, and a known
    // stand-in value.
    const ir::RegionValue lowered = c.value(arg);
    if (!lowered.known)
      c.refuse(role + " must be data-only and known at compile time");
    return lowered.kv;
  }
  // An integer array promotes to real, as in Stan (x_r of algebra_solver
  // takes an array[] int).
  if (value->is_int)
    return std::vector<double>(value->i.begin(), value->i.end());
  return std::move(value->r);
}

#undef LSH_COLD

}  // namespace lower_detail
}  // namespace stanli
