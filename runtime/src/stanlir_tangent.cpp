#include <stanli/stanlir_builder.hpp>
#include <stanli/stanlir_kernels.hpp>
#include <stanli/stanlir_tangent.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {
namespace {

struct TangentAbort {
  std::string why;
};

[[noreturn]] void fail(std::string why) { throw TangentAbort{std::move(why)}; }

// Cloned primal value plus optional forward tangent (invalid ValueId means 0).
struct TanPair {
  ValueId p;
  ValueId t;
};

inline bool is_f64_type(const Type& t) { return t.elem == Elem::F64; }

inline Type inactive_copy(Type t) {
  t.flags &= static_cast<uint8_t>(~(kStaticVar | kNeedsAdjoint));
  return t;
}

struct UdfTanKey {
  uint32_t src_fn = 0;
  std::vector<uint32_t> active_params;
  bool operator==(const UdfTanKey& o) const {
    return src_fn == o.src_fn && active_params == o.active_params;
  }
};

struct UdfTanKeyHash {
  size_t operator()(const UdfTanKey& k) const {
    size_t h = std::hash<uint32_t>{}(k.src_fn);
    for (uint32_t p : k.active_params)
      h ^= std::hash<uint32_t>{}(p) + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
  }
};

struct UdfTanEntry {
  uint32_t tan_fn = kNone;
  std::vector<uint8_t> act_out;
};

using UdfTanMemo = std::unordered_map<UdfTanKey, UdfTanEntry, UdfTanKeyHash>;

class TangentCloner {
 public:
  TangentCloner(Module& m, const Function& src, const TangentOptions& opts,
                std::shared_ptr<UdfTanMemo> udf_memo = nullptr)
      : m_(m),
        src_(src),
        opts_(opts),
        b_(m),
        udf_memo_(udf_memo ? std::move(udf_memo)
                           : std::make_shared<UdfTanMemo>()) {}

  TangentResult run() {
    if (opts_.result_index >= src_.results.size())
      fail("build_tangent_ir: result_index out of range");

    // Snapshot source regions & ops indices up front (m_.regions / ops grow).
    const Region src_body = m_.region(src_.body);
    const std::vector<ValueId> src_params = src_.params;
    const std::vector<uint8_t> src_active = src_.param_active;
    const std::vector<ValueId> src_results = src_.results;

    const uint32_t fn_idx = b_.begin_function(opts_.role);
    init_params(fn_idx, src_params, src_active, opts_.active_params,
                opts_.tangent_params_active, &tan_param_indices_,
                &tan_param_values_);

    clone_region_body(src_body);

    const ValueId src_res = src_results[opts_.result_index];
    const Type res_t = m_.type(src_res);
    ValueId out_t = lookup_t(src_res);
    if (!out_t.valid()) out_t = zero_of(res_t, lookup_p(src_res));
    b_.set_results({out_t});

    TangentResult res;
    res.ok = true;
    res.fn_idx = fn_idx;
    res.tangent_param_indices = std::move(tan_param_indices_);
    res.tangent_param_values = std::move(tan_param_values_);
    res.out_tangent = out_t;
    return res;
  }

  // Differentiate a callable_udf into a pre-allocated function returning
  // [primal_results..., active_tangent_results...]. Safe under recursion.
  void run_udf(uint32_t prealloc_fn, const std::vector<uint8_t>& act_out) {
    const Region src_body = m_.region(src_.body);
    const std::vector<ValueId> src_params = src_.params;
    const std::vector<uint8_t> src_active = src_.param_active;
    const std::vector<ValueId> src_results = src_.results;

    b_.set_region(m_.functions[prealloc_fn].body);
    // Attach builder's active function index to prealloc_fn.
    b_.resume_function(prealloc_fn);
    init_params(prealloc_fn, src_params, src_active, opts_.active_params,
                opts_.tangent_params_active, &tan_param_indices_,
                &tan_param_values_);

    clone_region_body(src_body);

    std::vector<ValueId> res_vals;
    res_vals.reserve(src_results.size() * 2);
    for (ValueId sr : src_results) res_vals.push_back(lookup_p(sr));
    for (size_t j = 0; j < src_results.size(); ++j) {
      if (j < act_out.size() && act_out[j]) {
        const ValueId sr = src_results[j];
        ValueId ot = lookup_t(sr);
        if (!ot.valid()) ot = zero_of(m_.type(sr), lookup_p(sr));
        res_vals.push_back(ot);
      }
    }
    b_.set_results(res_vals);
  }

 private:
  void init_params(uint32_t fn_idx, const std::vector<ValueId>& src_params,
                   const std::vector<uint8_t>& src_active,
                   const std::vector<uint32_t>& active_params,
                   bool tangent_params_active,
                   std::vector<uint32_t>* tan_param_indices,
                   std::vector<ValueId>* tan_param_values) {
    m_.functions[fn_idx].params.reserve(src_params.size() +
                                        active_params.size());
    m_.functions[fn_idx].param_active.reserve(src_params.size() +
                                              active_params.size());
    for (size_t i = 0; i < src_params.size(); ++i) {
      const ValueId sp = src_params[i];
      const Type st = m_.type(sp);
      const bool sv = st.has(kStaticVar);
      const bool act =
          src_active.empty() ? sv : (i < src_active.size() && src_active[i]);
      const ValueId np = b_.param(st, sv, act);
      pmap_[sp.v] = np;
    }
    for (uint32_t pi : active_params) {
      if (pi >= src_params.size())
        fail("build_tangent_ir: active_params index out of range");
      const ValueId sp = src_params[pi];
      const Type st = m_.type(sp);
      if (!is_f64_type(st))
        fail("build_tangent_ir: active parameter must have F64 element type");
      Type tt = st;
      if (!tangent_params_active) tt = inactive_copy(tt);
      const uint32_t new_idx =
          static_cast<uint32_t>(m_.functions[fn_idx].params.size());
      const ValueId tp =
          b_.param(tt, tangent_params_active, tangent_params_active);
      tmap_[sp.v] = tp;
      tan_param_indices->push_back(new_idx);
      tan_param_values->push_back(tp);
    }
  }
  ValueId lookup_p(ValueId sv) const {
    if (!sv.valid()) return ValueId{};
    auto it = pmap_.find(sv.v);
    if (it == pmap_.end()) fail("build_tangent_ir: unmapped primal value");
    return it->second;
  }

  ValueId lookup_t(ValueId sv) const {
    if (!sv.valid()) return ValueId{};
    auto it = tmap_.find(sv.v);
    return it == tmap_.end() ? ValueId{} : it->second;
  }

  void set_p(ValueId sv, ValueId np) { pmap_[sv.v] = np; }
  void set_t(ValueId sv, ValueId nt) {
    if (nt.valid()) tmap_[sv.v] = nt;
  }

  // Zero tangent matching `t` (using `primal` shape when `t.is_dyn()`).
  // Takes `t` by value because emitting ops can reallocate `m_.types`.
  ValueId zero_of(Type t, ValueId primal) {
    if (!is_f64_type(t))
      fail("build_tangent_ir: zero_of requested for non-F64 type");
    if (t.is_dyn()) {
      if (!primal.valid())
        fail("build_tangent_ir: dynamic zero tangent requires primal shape");
      std::vector<ValueId> dims;
      dims.reserve(t.rank);
      for (uint32_t ax = 0; ax < t.rank; ++ax)
        dims.push_back(b_.dyn_dim(primal, ax));
      return b_.dyn_alloc(dims, Elem::F64, DynInitKind::Zero, ValueId{},
                          t.has(kMatrixLeaf));
    }
    const ValueId z = b_.constant(0.0);
    if (t.rank == 0) return z;
    return b_.broadcast(z, inactive_copy(t));
  }

  // Broadcast a tangent value to match the primal result shape (by value so
  // emitting ops cannot invalidate `out_t`).
  ValueId broadcast_to_result(ValueId v, Type out_t, ValueId y_primal) {
    if (!v.valid()) return v;
    const Type vt = m_.type(v);
    if (vt.rank == out_t.rank && vt.dims == out_t.dims &&
        vt.is_dyn() == out_t.is_dyn())
      return v;
    if (out_t.is_dyn()) {
      if (vt.rank == 0 && y_primal.valid()) {
        std::vector<ValueId> dims;
        dims.reserve(out_t.rank);
        for (uint32_t ax = 0; ax < out_t.rank; ++ax)
          dims.push_back(b_.dyn_dim(y_primal, ax));
        return b_.dyn_alloc(dims, Elem::F64, DynInitKind::ScalarFill, v,
                            out_t.has(kMatrixLeaf));
      }
      fail("build_tangent_ir: unsupported dynamic broadcast shape mismatch");
    }
    if (vt.rank == 0) return b_.broadcast(v, inactive_copy(out_t));
    if (vt.dims == out_t.dims) return v;
    fail("build_tangent_ir: incompatible tangent broadcast shape");
  }

  // Returns tangent value or materializes zero if null.
  ValueId tan_or_zero(ValueId sv, ValueId primal_new) {
    ValueId t = lookup_t(sv);
    if (t.valid()) return t;
    return zero_of(m_.type(sv), primal_new);
  }

  ValueId add_opt(ValueId a, ValueId b) {
    if (!a.valid()) return b;
    if (!b.valid()) return a;
    return b_.binary(BinaryOp::Add, a, b);
  }

  ValueId sub_opt(ValueId a, ValueId b) {
    if (!b.valid()) return a;
    if (!a.valid()) return b_.unary(UnaryOp::Neg, b);
    return b_.binary(BinaryOp::Sub, a, b);
  }

  ValueId mul_t(ValueId coeff, ValueId dx) {
    if (!dx.valid()) return ValueId{};
    return b_.binary(BinaryOp::Mul, coeff, dx);
  }

  // Emit `op` directly cloning operands from `in_p` (and keeping sub/law/aux).
  std::vector<ValueId> clone_op_primal(const Op& op,
                                       const std::vector<ValueId>& in_p,
                                       const std::vector<ValueId>& src_outs,
                                       uint16_t n_regions = 0,
                                       RegionId first_region = {}) {
    std::vector<ValueId> outs;
    outs.reserve(src_outs.size());
    for (ValueId so : src_outs) {
      const Type st = m_.type(so);
      const ValueId no = b_.new_value(st);
      set_p(so, no);
      outs.push_back(no);
    }
    b_.emit(op.kind, op.sub, in_p, outs, op.aux, op.law, op.flags, n_regions,
            first_region);
    return outs;
  }

  // Validate a CallUdf callee (and any transitively called CallUdf callees)
  // via shared callee_effects() plus CallUdf mode/law/callable_udf checks.
  const char* check_udf_forbidden_effects(uint32_t root_fn) const {
    std::vector<uint8_t> visited(m_.functions.size(), 0);
    std::vector<uint32_t> work{root_fn};
    while (!work.empty()) {
      const uint32_t fn_id = work.back();
      work.pop_back();
      if (fn_id >= m_.functions.size())
        return "build_tangent_ir: CallUdf callee FuncId out of range";
      if (visited[fn_id]) continue;
      visited[fn_id] = 1;
      const Function& fn = m_.functions[fn_id];
      if (!fn.callable_udf)
        return "build_tangent_ir: CallUdf target is not marked callable_udf";
      std::vector<RegionId> stack{fn.body};
      while (!stack.empty()) {
        const RegionId r = stack.back();
        stack.pop_back();
        for (OpId oi : m_.region(r).ops) {
          const Op op = m_.op(oi);
          if (op.kind == OpKind::CallUdf) {
            if (op.sub != static_cast<uint16_t>(CallUdfMode::Forward) ||
                (op.law & kCallUdfLp) != 0)
              return "build_tangent_ir: unsupported CallUdf mode/law inside "
                     "callee";
            if (op.aux >= m_.functions.size())
              return "build_tangent_ir: CallUdf callee FuncId out of range";
            if (!visited[op.aux]) work.push_back(op.aux);
          }
          for (int k = 0; k < op.n_regions; ++k)
            stack.push_back(op.region_id(k));
        }
      }
    }
    const uint16_t eff = callee_effects(m_, root_fn);
    if (eff & kEffTargetAdd)
      return "build_tangent_ir: target += inside CallUdf callee is not "
             "supported";
    if (eff & kEffRng)
      return "build_tangent_ir: RNG calls inside CallUdf callee are not "
             "supported";
    if (eff & kEffCustomVjp)
      return "build_tangent_ir: custom VJP regions inside CallUdf callee "
             "are not supported";
    return nullptr;
  }

  // Pre-scan a region tree to check whether any source value in `sv_set` can
  // receive a non-zero tangent given current `tmap_`.
  bool region_reads_active(const Region& reg) const {
    for (OpId oi : reg.ops) {
      const Op op = m_.op(oi);
      for (int k = 0; k < op.n_in; ++k) {
        const ValueId si = m_.in(op, k);
        if (lookup_t(si).valid()) return true;
      }
      for (int k = 0; k < op.n_regions; ++k) {
        if (region_reads_active(m_.region(op, k))) return true;
      }
    }
    return false;
  }

  bool mark_act(std::unordered_map<uint32_t, bool>& act, ValueId sv) const {
    if (!sv.valid()) return false;
    bool& slot = act[sv.v];
    if (slot) return false;
    slot = true;
    return true;
  }

  bool probe_active_in_region(const Region& reg,
                              std::unordered_map<uint32_t, bool>& act) const {
    auto is_act = [&](ValueId sv) {
      if (!sv.valid()) return false;
      auto it = act.find(sv.v);
      return (it != act.end() && it->second) || lookup_t(sv).valid();
    };
    bool any_changed = false;
    for (OpId oi : reg.ops) {
      const Op op = m_.op(oi);
      if (op.n_out == 0 && op.kind != OpKind::Yield &&
          op.kind != OpKind::DynStore && op.kind != OpKind::DynScatterAdd &&
          op.kind != OpKind::DynScatterAssign)
        continue;
      if (op.kind == OpKind::For) {
        const Region body = m_.region(op, 0);
        const size_t n_car = op.n_in > 2 ? static_cast<size_t>(op.n_in - 2) : 0;
        for (size_t k = 0; k < n_car; ++k) {
          if (is_act(m_.in(op, 2 + static_cast<int>(k)))) {
            if (1 + k < body.args.size())
              any_changed |= mark_act(act, body.args[1 + k]);
            // A 0-iteration For loop passes its initial carry straight to
            // op.out.
            if (k < op.n_out)
              any_changed |= mark_act(act, m_.out(op, static_cast<int>(k)));
          }
        }
        // Iterate nested For body to a fixed point so multi-step carry swaps
        // (e.g. (a, b) -> (b, theta)) propagate to all outputs.
        for (;;) {
          bool step_changed = probe_active_in_region(body, act);
          if (!body.ops.empty()) {
            const Op yld = m_.op(body.ops.back());
            if (yld.kind == OpKind::Yield) {
              for (size_t k = 0; k < n_car && k < yld.n_in && k < op.n_out;
                   ++k) {
                if (is_act(m_.in(yld, static_cast<int>(k)))) {
                  step_changed |=
                      mark_act(act, m_.out(op, static_cast<int>(k)));
                  if (1 + k < body.args.size())
                    step_changed |= mark_act(act, body.args[1 + k]);
                }
              }
            }
          }
          any_changed |= step_changed;
          if (!step_changed) break;
        }
        continue;
      }
      if (op.kind == OpKind::While) {
        const Region before = m_.region(op, 0);
        const Region after = m_.region(op, 1);
        const size_t n_car = op.n_in;
        for (size_t k = 0; k < n_car; ++k) {
          if (is_act(m_.in(op, static_cast<int>(k)))) {
            if (k < before.args.size())
              any_changed |= mark_act(act, before.args[k]);
            if (k < op.n_out)
              any_changed |= mark_act(act, m_.out(op, static_cast<int>(k)));
          }
        }
        // Iterate nested While before/after regions to a fixed point.
        for (;;) {
          bool step_changed = probe_active_in_region(before, act);
          if (!before.ops.empty()) {
            const Op by = m_.op(before.ops.back());
            if (by.kind == OpKind::Yield) {
              for (size_t k = 0; k + 1 < by.n_in && k < after.args.size();
                   ++k) {
                if (is_act(m_.in(by, 1 + static_cast<int>(k))))
                  step_changed |= mark_act(act, after.args[k]);
              }
            }
          }
          step_changed |= probe_active_in_region(after, act);
          if (!after.ops.empty()) {
            const Op ay = m_.op(after.ops.back());
            if (ay.kind == OpKind::Yield) {
              for (size_t k = 0;
                   k < n_car && k < ay.n_in && k < before.args.size(); ++k) {
                if (is_act(m_.in(ay, static_cast<int>(k))))
                  step_changed |= mark_act(act, before.args[k]);
              }
            }
          }
          if (!before.ops.empty()) {
            const Op by = m_.op(before.ops.back());
            if (by.kind == OpKind::Yield) {
              for (size_t k = 0; k < op.n_out && k + 1 < by.n_in; ++k) {
                if (is_act(m_.in(by, 1 + static_cast<int>(k))))
                  step_changed |=
                      mark_act(act, m_.out(op, static_cast<int>(k)));
              }
            }
          }
          any_changed |= step_changed;
          if (!step_changed) break;
        }
        continue;
      }
      if (op.kind == OpKind::If) {
        const Region th = m_.region(op, 0);
        const Region el = m_.region(op, 1);
        any_changed |= probe_active_in_region(th, act);
        any_changed |= probe_active_in_region(el, act);
        const Op ty = th.ops.empty() ? Op{} : m_.op(th.ops.back());
        const Op ey = el.ops.empty() ? Op{} : m_.op(el.ops.back());
        for (int k = 0; k < op.n_out; ++k) {
          const bool ta = !th.ops.empty() && ty.kind == OpKind::Yield &&
                          k < ty.n_in && is_act(m_.in(ty, k));
          const bool ea = !el.ops.empty() && ey.kind == OpKind::Yield &&
                          k < ey.n_in && is_act(m_.in(ey, k));
          if (ta || ea) any_changed |= mark_act(act, m_.out(op, k));
        }
        continue;
      }
      if (op.kind == OpKind::DynStore || op.kind == OpKind::DynScatterAdd ||
          op.kind == OpKind::DynScatterAssign) {
        if (op.n_out > 0 && ((op.n_in > 0 && is_act(m_.in(op, 0))) ||
                             (op.n_in > 0 && is_act(m_.in(op, op.n_in - 1)))))
          any_changed |= mark_act(act, m_.out(op, 0));
        continue;
      }
      bool any_in = false;
      for (int k = 0; k < op.n_in; ++k) {
        if (is_act(m_.in(op, k))) {
          any_in = true;
          break;
        }
      }
      if (!any_in) continue;
      if (op.kind == OpKind::Cmp || op.kind == OpKind::Cast ||
          op.kind == OpKind::CheckIndex || op.kind == OpKind::DynDim)
        continue;
      for (int k = 0; k < op.n_out; ++k) {
        const ValueId so = m_.out(op, k);
        if (is_f64_type(m_.type(so))) any_changed |= mark_act(act, so);
      }
    }
    return any_changed;
  }

  void clone_region_body(const Region& reg) {
    // Copy op list since emitting ops mutates module vectors.
    const std::vector<OpId> ops = reg.ops;
    for (OpId oi : ops) clone_op(m_.op(oi));
  }

  void clone_op(const Op& op) {
    std::vector<ValueId> src_in;
    src_in.reserve(op.n_in);
    for (int k = 0; k < op.n_in; ++k) src_in.push_back(m_.in(op, k));
    std::vector<ValueId> src_out;
    src_out.reserve(op.n_out);
    for (int k = 0; k < op.n_out; ++k) src_out.push_back(m_.out(op, k));

    std::vector<ValueId> in_p;
    in_p.reserve(src_in.size());
    for (ValueId sv : src_in) in_p.push_back(lookup_p(sv));

    switch (op.kind) {
      case OpKind::Const:
      case OpKind::Arg:
      case OpKind::Cmp:
      case OpKind::Cast:
      case OpKind::CheckIndex:
      case OpKind::DynDim:
        clone_op_primal(op, in_p, src_out);
        return;

      case OpKind::Copy: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        (void)outs;
        const ValueId dt = lookup_t(src_in[0]);
        if (dt.valid()) set_t(src_out[0], b_.copy(dt));
        return;
      }

      case OpKind::Unary: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId dt = lookup_t(src_in[0]);
        if (!dt.valid()) return;
        const ValueId nt = emit_unary_tangent(static_cast<UnaryOp>(op.sub),
                                              in_p[0], outs[0], dt);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::Binary: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId da = lookup_t(src_in[0]);
        const ValueId db = lookup_t(src_in[1]);
        if (!da.valid() && !db.valid()) return;
        const Type out_t = m_.type(src_out[0]);
        const ValueId nt = broadcast_to_result(
            emit_binary_tangent(static_cast<BinaryOp>(op.sub), op.law, in_p[0],
                                in_p[1], outs[0], out_t, da, db),
            out_t, outs[0]);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::Ternary: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId da = lookup_t(src_in[0]);
        const ValueId db = lookup_t(src_in[1]);
        const ValueId dc = lookup_t(src_in[2]);
        if (!da.valid() && !db.valid() && !dc.valid()) return;
        const auto top = static_cast<TernaryOp>(op.sub);
        const Type out_t = m_.type(src_out[0]);
        if (top == TernaryOp::Fma) {
          const bool neg_p = (op.aux & kFmaNegProduct) != 0;
          const bool neg_a = (op.aux & kFmaNegAddend) != 0;
          ValueId pa = in_p[0], pb = in_p[1];
          if (neg_p) pa = b_.unary(UnaryOp::Neg, pa);
          ValueId t = mul_t(neg_p ? b_.unary(UnaryOp::Neg, pb) : pb, da);
          t = add_opt(t, mul_t(pa, db));
          t = add_opt(t,
                      (dc.valid() && neg_a) ? b_.unary(UnaryOp::Neg, dc) : dc);
          set_t(src_out[0], broadcast_to_result(t, out_t, outs[0]));
          return;
        }
        if (top == TernaryOp::LogMix) {
          // Shift by m = fmax(a, b) so large equal inputs (e.g. 1e16) preserve
          // exact weights when y rounds back to m; keep the smooth (ea-eb)/s
          // formula whenever s > 0 (including p == 0 / p == 1 with finite
          // exp(b-a)) so 2nd-order derivatives wrt p stay exact and no eager
          // exp(a - b) overflows in unselected branches.
          const ValueId p = in_p[0], a = in_p[1], bb = in_p[2];
          const ValueId c0 = b_.constant(0.0), c1 = b_.constant(1.0);
          const ValueId m = b_.binary(BinaryOp::Fmax, a, bb);
          const ValueId ea =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, a, m));
          const ValueId eb =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, bb, m));
          const ValueId q = b_.binary(BinaryOp::Sub, c1, p);
          const ValueId pea = b_.binary(BinaryOp::Mul, p, ea);
          const ValueId qeb = b_.binary(BinaryOp::Mul, q, eb);
          const ValueId s = b_.binary(BinaryOp::Add, pea, qeb);
          const ValueId s_zero = b_.cmp(CmpOp::Eq, s, c0);
          const ValueId safe_s = b_.select(s_zero, c1, s);
          const ValueId p_one = b_.cmp(CmpOp::Eq, p, c1);
          ValueId t;
          if (da.valid()) {
            const ValueId dp_mid = b_.binary(
                BinaryOp::Div, b_.binary(BinaryOp::Sub, ea, eb), safe_s);
            const ValueId inf_v =
                b_.constant(std::numeric_limits<double>::infinity());
            const ValueId dp_deg = b_.select(
                p_one, b_.constant(-std::numeric_limits<double>::infinity()),
                inf_v);
            const ValueId dp_c = b_.select(s_zero, dp_deg, dp_mid);
            t = add_opt(t, mul_t(dp_c, da));
          }
          if (db.valid()) {
            const ValueId da_c =
                b_.select(s_zero, b_.select(p_one, c1, c0),
                          b_.binary(BinaryOp::Div, pea, safe_s));
            t = add_opt(t, mul_t(da_c, db));
          }
          if (dc.valid()) {
            const ValueId db_c =
                b_.select(s_zero, b_.select(p_one, c0, c1),
                          b_.binary(BinaryOp::Div, qeb, safe_s));
            t = add_opt(t, mul_t(db_c, dc));
          }
          set_t(src_out[0], broadcast_to_result(t, out_t, outs[0]));
          return;
        }
        fail("build_tangent_ir: unsupported TernaryOp");
      }

      case OpKind::Select: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId da = lookup_t(src_in[1]);
        const ValueId db = lookup_t(src_in[2]);
        if (!da.valid() && !db.valid()) return;
        const ValueId za =
            da.valid() ? da : zero_of(m_.type(src_in[1]), in_p[1]);
        const ValueId zb =
            db.valid() ? db : zero_of(m_.type(src_in[2]), in_p[2]);
        set_t(src_out[0], b_.select(in_p[0], za, zb));
        (void)outs;
        return;
      }

      case OpKind::Extract: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        (void)outs;
        const ValueId dt = lookup_t(src_in[0]);
        if (!dt.valid()) return;
        std::vector<ValueId> idx(in_p.begin() + 1, in_p.end());
        set_t(src_out[0], b_.extract(dt, idx));
        return;
      }

      case OpKind::Insert: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        const ValueId dv = lookup_t(src_in.back());
        if (!db.valid() && !dv.valid()) return;
        const ValueId tb =
            db.valid() ? db : zero_of(m_.type(src_in[0]), in_p[0]);
        const ValueId tv =
            dv.valid() ? dv : zero_of(m_.type(src_in.back()), in_p.back());
        std::vector<ValueId> t_in;
        t_in.reserve(in_p.size());
        t_in.push_back(tb);
        for (size_t k = 1; k + 1 < in_p.size(); ++k) t_in.push_back(in_p[k]);
        t_in.push_back(tv);
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::Insert, op.sub, t_in, {nt}, op.aux, op.law,
                op.flags & static_cast<uint8_t>(~kStaticVar));
        set_t(src_out[0], nt);
        (void)outs;
        return;
      }

      case OpKind::Gather: {
        clone_op_primal(op, in_p, src_out);
        const ValueId dx = lookup_t(src_in[0]);
        if (!dx.valid()) return;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::Gather, op.sub, {dx, in_p[1]}, {nt}, op.aux, op.law,
                op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::ScatterAdd: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        const ValueId dv = lookup_t(src_in[2]);
        if (!db.valid() && !dv.valid()) return;
        const ValueId tb =
            db.valid() ? db : zero_of(m_.type(src_in[0]), in_p[0]);
        const ValueId tv =
            dv.valid() ? dv : zero_of(m_.type(src_in[2]), in_p[2]);
        set_t(src_out[0], b_.scatter_add(tb, in_p[1], tv));
        return;
      }

      case OpKind::Broadcast: {
        clone_op_primal(op, in_p, src_out);
        const ValueId dx = lookup_t(src_in[0]);
        if (!dx.valid()) return;
        set_t(src_out[0], b_.broadcast(dx, inactive_copy(m_.type(src_out[0]))));
        return;
      }

      case OpKind::Reshape: {
        clone_op_primal(op, in_p, src_out);
        const ValueId dx = lookup_t(src_in[0]);
        if (!dx.valid()) return;
        set_t(src_out[0], b_.reshape(dx, inactive_copy(m_.type(src_out[0]))));
        return;
      }

      case OpKind::Concat: {
        clone_op_primal(op, in_p, src_out);
        bool any = false;
        for (ValueId sv : src_in)
          if (lookup_t(sv).valid()) any = true;
        if (!any) return;
        std::vector<ValueId> parts;
        parts.reserve(src_in.size());
        for (size_t k = 0; k < src_in.size(); ++k)
          parts.push_back(tan_or_zero(src_in[k], in_p[k]));
        set_t(src_out[0], b_.concat(parts));
        return;
      }

      case OpKind::Reduce: {
        const auto outs = clone_op_primal(op, in_p, src_out);
        const ValueId dx = lookup_t(src_in[0]);
        if (!dx.valid()) return;
        const auto rop = static_cast<ReduceOp>(op.sub);
        if (rop == ReduceOp::Sum) {
          const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
          b_.emit(OpKind::Reduce, op.sub, {dx}, {nt}, op.aux, op.law, op.flags);
          set_t(src_out[0], nt);
          return;
        }
        if (rop == ReduceOp::LogSumExp) {
          // Shift by the already-computed primal y = lse(x) and normalize by
          // sum(exp(x - y)) so large equal inputs (where lse(x) rounds back to
          // max(x)) preserve unit weight sum while remaining 2nd-order RoFoF
          // composable without ReduceOp::Max.
          const ValueId yb =
              b_.broadcast(outs[0], inactive_copy(m_.type(src_in[0])));
          const ValueId e =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, in_p[0], yb));
          const ValueId s = b_.reduce(ReduceOp::Sum, e);
          const ValueId num =
              b_.reduce(ReduceOp::Sum, b_.binary(BinaryOp::Mul, e, dx));
          set_t(src_out[0], b_.binary(BinaryOp::Div, num, s));
          return;
        }
        fail(std::string("build_tangent_ir: unsupported ReduceOp ") +
             reduce_op_name(rop));
      }

      case OpKind::DotRun: {
        clone_op_primal(op, in_p, src_out);
        const ValueId da = lookup_t(src_in[0]);
        const ValueId db = lookup_t(src_in[2]);
        if (!da.valid() && !db.valid()) return;
        ValueId t;
        if (da.valid()) {
          const ValueId d1 = b_.new_value(Type::scalar());
          b_.emit(OpKind::DotRun, op.sub, {da, in_p[1], in_p[2], in_p[3]}, {d1},
                  op.aux, op.law, op.flags);
          t = d1;
        }
        if (db.valid()) {
          const ValueId d2 = b_.new_value(Type::scalar());
          b_.emit(OpKind::DotRun, op.sub, {in_p[0], in_p[1], db, in_p[3]}, {d2},
                  op.aux, op.law, op.flags);
          t = add_opt(t, d2);
        }
        set_t(src_out[0], t);
        return;
      }

      case OpKind::For: {
        clone_for(op, src_in, src_out, in_p);
        return;
      }

      case OpKind::If: {
        clone_if(op, src_in, src_out, in_p);
        return;
      }

      case OpKind::While: {
        clone_while(op, src_in, src_out, in_p);
        return;
      }

      case OpKind::Yield: {
        // Handled explicitly inside clone_for/clone_if/clone_while.
        fail("build_tangent_ir: unexpected standalone Yield op");
      }

      case OpKind::Reject:
      case OpKind::FatalError: {
        // Preserve domain checks and error traps verbatim.
        b_.emit(op.kind, op.sub, in_p, {}, op.aux, op.law, op.flags);
        return;
      }

      case OpKind::Print:
        // Policy: Print statements are intentionally suppressed in tangent
        // sweeps so Newton/Hessian evaluations do not duplicate stdout/stderr
        // side effects emitted by the primal evaluation.
        return;

      case OpKind::DynAlloc: {
        clone_op_primal(op, in_p, src_out);
        const Type ot = m_.type(src_out[0]);
        if (!is_f64_type(ot)) return;
        const auto init = static_cast<DynInitKind>(op.aux);
        std::vector<ValueId> dims(in_p.begin(), init == DynInitKind::ScalarFill
                                                    ? in_p.end() - 1
                                                    : in_p.end());
        if (init == DynInitKind::ScalarFill) {
          const ValueId df = lookup_t(src_in.back());
          if (df.valid()) {
            set_t(src_out[0],
                  b_.dyn_alloc(dims, Elem::F64, DynInitKind::ScalarFill, df,
                               ot.has(kMatrixLeaf)));
            return;
          }
        }
        set_t(src_out[0], b_.dyn_alloc(dims, Elem::F64, DynInitKind::Zero,
                                       ValueId{}, ot.has(kMatrixLeaf)));
        return;
      }

      case OpKind::DynView: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        if (!db.valid()) return;
        std::vector<ValueId> t_in = in_p;
        t_in[0] = db;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::DynView, op.sub, t_in, {nt}, op.aux, op.law, op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::DynLoad: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        if (!db.valid()) return;
        std::vector<ValueId> t_in = in_p;
        t_in[0] = db;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::DynLoad, op.sub, t_in, {nt}, op.aux, op.law, op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::DynStore: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        const ValueId dv = lookup_t(src_in.back());
        if (!db.valid() && !dv.valid()) return;
        const ValueId tb =
            db.valid() ? db : zero_of(m_.type(src_in[0]), in_p[0]);
        const ValueId tv =
            dv.valid() ? dv : zero_of(m_.type(src_in.back()), in_p.back());
        std::vector<ValueId> t_in = in_p;
        t_in[0] = tb;
        t_in.back() = tv;
        if (!src_out.empty()) {
          const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
          b_.emit(OpKind::DynStore, op.sub, t_in, {nt}, op.aux, op.law,
                  op.flags);
          set_t(src_out[0], nt);
        } else {
          b_.emit(OpKind::DynStore, op.sub, t_in, {}, op.aux, op.law, op.flags);
        }
        return;
      }

      case OpKind::DynGather: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        if (!db.valid()) return;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::DynGather, op.sub, {db, in_p[1]}, {nt}, op.aux, op.law,
                op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::DynScatterAdd: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        const ValueId dv = lookup_t(src_in[2]);
        if (!db.valid() && !dv.valid()) return;
        const ValueId tb =
            db.valid() ? db : zero_of(m_.type(src_in[0]), in_p[0]);
        const ValueId tv =
            dv.valid() ? dv : zero_of(m_.type(src_in[2]), in_p[2]);
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::DynScatterAdd, op.sub, {tb, in_p[1], tv}, {nt}, op.aux,
                op.law, op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::DynScatterAssign: {
        clone_op_primal(op, in_p, src_out);
        const ValueId db = lookup_t(src_in[0]);
        const ValueId dv = lookup_t(src_in[2]);
        if (!db.valid() && !dv.valid()) return;
        const ValueId tb =
            db.valid() ? db : zero_of(m_.type(src_in[0]), in_p[0]);
        const ValueId tv =
            dv.valid() ? dv : zero_of(m_.type(src_in[2]), in_p[2]);
        const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[0])));
        b_.emit(OpKind::DynScatterAssign, op.sub, {tb, in_p[1], tv}, {nt},
                op.aux, op.law, op.flags);
        set_t(src_out[0], nt);
        return;
      }

      case OpKind::DynMaterialize: {
        clone_op_primal(op, in_p, src_out);
        const ValueId ds = lookup_t(src_in[0]);
        if (!ds.valid()) return;
        set_t(src_out[0], b_.dyn_materialize(ds, Elem::F64));
        return;
      }

      case OpKind::DynNarrowToStatic: {
        clone_op_primal(op, in_p, src_out);
        const ValueId ds = lookup_t(src_in[0]);
        if (!ds.valid()) return;
        set_t(src_out[0],
              b_.dyn_narrow_to_static(ds, inactive_copy(m_.type(src_out[0]))));
        return;
      }

      case OpKind::CallKernel: {
        const KernelSite site = m_.site(op.site_id());
        bool any_active = false;
        for (size_t k = 0; k < src_in.size(); ++k) {
          if (is_f64_type(m_.type(src_in[k])) && lookup_t(src_in[k]).valid()) {
            any_active = true;
            break;
          }
        }
        const std::vector<ValueId> out_p = clone_op_primal(op, in_p, src_out);
        if (!any_active) return;
        emit_kernel_tangent(site, src_in, src_out, in_p, out_p);
        return;
      }

      case OpKind::CallUdf: {
        if (op.sub != static_cast<uint16_t>(CallUdfMode::Forward) ||
            (op.law & kCallUdfLp) != 0)
          fail("build_tangent_ir: unsupported CallUdf mode/law");
        if (op.aux >= m_.functions.size())
          fail("build_tangent_ir: CallUdf callee FuncId out of range");
        if (const char* why = check_udf_forbidden_effects(op.aux)) fail(why);
        std::vector<uint32_t> act_in;
        for (size_t k = 0; k < src_in.size(); ++k) {
          if (is_f64_type(m_.type(src_in[k])) && lookup_t(src_in[k]).valid())
            act_in.push_back(static_cast<uint32_t>(k));
        }
        if (act_in.empty()) {
          clone_op_primal(op, in_p, src_out);
          return;
        }
        const UdfTanEntry entry = get_or_build_udf_tangent(op.aux, act_in);
        std::vector<ValueId> call_ins = in_p;
        for (uint32_t k : act_in) call_ins.push_back(lookup_t(src_in[k]));
        std::vector<ValueId> outs;
        outs.reserve(src_out.size() * 2);
        for (ValueId so : src_out) {
          const ValueId np = b_.new_value(m_.type(so));
          set_p(so, np);
          outs.push_back(np);
        }
        for (size_t j = 0; j < src_out.size(); ++j) {
          if (j < entry.act_out.size() && entry.act_out[j]) {
            const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[j])));
            set_t(src_out[j], nt);
            outs.push_back(nt);
          }
        }
        b_.emit(OpKind::CallUdf, static_cast<uint16_t>(CallUdfMode::Forward),
                call_ins, outs, entry.tan_fn, op.law, op.flags);
        return;
      }

      case OpKind::TargetAdd:
        fail(
            "build_tangent_ir: target += inside likelihood callback is not "
            "supported");
      case OpKind::Rng:
        fail(
            "build_tangent_ir: RNG calls inside likelihood callback are not "
            "supported");
      case OpKind::CustomVjp:
        fail(
            "build_tangent_ir: custom VJP regions inside likelihood callback "
            "are not supported");
      default:
        fail(std::string("build_tangent_ir: unsupported High-stage op ") +
             op_kind_name(op.kind));
    }
  }

  void clone_for(const Op& op, const std::vector<ValueId>& src_in,
                 const std::vector<ValueId>& src_out,
                 const std::vector<ValueId>& in_p) {
    const Region src_body = m_.region(op, 0);
    const size_t n_car = src_in.size() >= 2 ? src_in.size() - 2 : 0;

    // Fixed-point discover which carried values may carry non-zero tangents.
    std::vector<uint8_t> carry_t(n_car, 0);
    std::unordered_map<uint32_t, bool> act;
    for (size_t k = 0; k < n_car; ++k) {
      if (is_f64_type(m_.type(src_in[2 + k])) &&
          lookup_t(src_in[2 + k]).valid())
        carry_t[k] = 1;
    }
    for (;;) {
      act.clear();
      for (size_t k = 0; k < n_car; ++k) {
        if (carry_t[k] && 1 + k < src_body.args.size())
          act[src_body.args[1 + k].v] = true;
      }
      probe_active_in_region(src_body, act);
      bool changed = false;
      if (!src_body.ops.empty()) {
        const Op yld = m_.op(src_body.ops.back());
        if (yld.kind == OpKind::Yield) {
          for (size_t k = 0; k < n_car && k < yld.n_in; ++k) {
            const ValueId yv = m_.in(yld, static_cast<int>(k));
            if (!carry_t[k] && is_f64_type(m_.type(yv)) &&
                (act[yv.v] || lookup_t(yv).valid())) {
              carry_t[k] = 1;
              changed = true;
            }
          }
        }
      }
      if (!changed) break;
    }

    // Build new inputs: [lo, hi, primal_carried..., tangent_carried...]
    std::vector<ValueId> new_in = in_p;
    for (size_t k = 0; k < n_car; ++k) {
      if (carry_t[k]) new_in.push_back(tan_or_zero(src_in[2 + k], in_p[2 + k]));
    }

    // Build new body region.
    const RegionId body_id{static_cast<uint32_t>(m_.regions.size())};
    m_.regions.emplace_back();
    {
      Region& nb = m_.region(body_id);
      const ValueId idx = b_.new_value(m_.type(src_body.args[0]));
      nb.args.push_back(idx);
      set_p(src_body.args[0], idx);
      for (size_t k = 0; k < n_car; ++k) {
        const ValueId np = b_.new_value(m_.type(src_body.args[1 + k]));
        nb.args.push_back(np);
        set_p(src_body.args[1 + k], np);
      }
      for (size_t k = 0; k < n_car; ++k) {
        if (!carry_t[k]) continue;
        const ValueId nt =
            b_.new_value(inactive_copy(m_.type(src_body.args[1 + k])));
        nb.args.push_back(nt);
        set_t(src_body.args[1 + k], nt);
      }
    }

    const RegionId saved = b_.current_region();
    b_.set_region(body_id);
    const std::vector<OpId> bops = src_body.ops;
    for (size_t i = 0; i < bops.size(); ++i) {
      const Op bo = m_.op(bops[i]);
      if (bo.kind == OpKind::Yield) {
        std::vector<ValueId> yi;
        for (int k = 0; k < bo.n_in; ++k) yi.push_back(lookup_p(m_.in(bo, k)));
        for (size_t k = 0; k < n_car && k < bo.n_in; ++k) {
          if (!carry_t[k]) continue;
          const ValueId sy = m_.in(bo, static_cast<int>(k));
          yi.push_back(tan_or_zero(sy, lookup_p(sy)));
        }
        b_.emit(OpKind::Yield, 0, yi, {});
      } else {
        clone_op(bo);
      }
    }
    b_.set_region(saved);

    std::vector<ValueId> new_out;
    for (size_t k = 0; k < src_out.size(); ++k) {
      const ValueId no = b_.new_value(m_.type(src_out[k]));
      set_p(src_out[k], no);
      new_out.push_back(no);
    }
    for (size_t k = 0; k < n_car && k < src_out.size(); ++k) {
      if (!carry_t[k]) continue;
      const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[k])));
      set_t(src_out[k], nt);
      new_out.push_back(nt);
    }
    b_.emit(OpKind::For, op.sub, new_in, new_out, op.aux, op.law, op.flags, 1,
            body_id);
  }

  void clone_if(const Op& op, const std::vector<ValueId>& /*src_in*/,
                const std::vector<ValueId>& src_out,
                const std::vector<ValueId>& in_p) {
    const Region sth = m_.region(op, 0);
    const Region sel = m_.region(op, 1);

    std::unordered_map<uint32_t, bool> act;
    probe_active_in_region(sth, act);
    probe_active_in_region(sel, act);

    const Op ty = sth.ops.empty() ? Op{} : m_.op(sth.ops.back());
    const Op ey = sel.ops.empty() ? Op{} : m_.op(sel.ops.back());
    std::vector<uint8_t> out_t(src_out.size(), 0);
    for (size_t k = 0; k < src_out.size(); ++k) {
      if (!is_f64_type(m_.type(src_out[k]))) continue;
      const bool ta = !sth.ops.empty() && ty.kind == OpKind::Yield &&
                      static_cast<int>(k) < ty.n_in &&
                      (act[m_.in(ty, static_cast<int>(k)).v] ||
                       lookup_t(m_.in(ty, static_cast<int>(k))).valid());
      const bool ea = !sel.ops.empty() && ey.kind == OpKind::Yield &&
                      static_cast<int>(k) < ey.n_in &&
                      (act[m_.in(ey, static_cast<int>(k)).v] ||
                       lookup_t(m_.in(ey, static_cast<int>(k))).valid());
      if (ta || ea) out_t[k] = 1;
    }

    const RegionId th_id{static_cast<uint32_t>(m_.regions.size())};
    m_.regions.emplace_back();
    const RegionId el_id{static_cast<uint32_t>(m_.regions.size())};
    m_.regions.emplace_back();

    const RegionId saved = b_.current_region();
    auto emit_branch = [&](RegionId rid, const Region& sreg) {
      b_.set_region(rid);
      const std::vector<OpId> bops = sreg.ops;
      for (OpId oi : bops) {
        const Op bo = m_.op(oi);
        if (bo.kind == OpKind::Yield) {
          std::vector<ValueId> yi;
          for (int k = 0; k < bo.n_in; ++k)
            yi.push_back(lookup_p(m_.in(bo, k)));
          for (size_t k = 0;
               k < src_out.size() && static_cast<int>(k) < bo.n_in; ++k) {
            if (!out_t[k]) continue;
            const ValueId sy = m_.in(bo, static_cast<int>(k));
            yi.push_back(tan_or_zero(sy, lookup_p(sy)));
          }
          b_.emit(OpKind::Yield, 0, yi, {});
        } else {
          clone_op(bo);
        }
      }
    };
    emit_branch(th_id, sth);
    emit_branch(el_id, sel);
    b_.set_region(saved);

    std::vector<ValueId> new_out;
    for (size_t k = 0; k < src_out.size(); ++k) {
      const ValueId no = b_.new_value(m_.type(src_out[k]));
      set_p(src_out[k], no);
      new_out.push_back(no);
    }
    for (size_t k = 0; k < src_out.size(); ++k) {
      if (!out_t[k]) continue;
      const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[k])));
      set_t(src_out[k], nt);
      new_out.push_back(nt);
    }
    b_.emit(OpKind::If, op.sub, in_p, new_out, op.aux, op.law, op.flags, 2,
            th_id);
  }

  void clone_while(const Op& op, const std::vector<ValueId>& src_in,
                   const std::vector<ValueId>& src_out,
                   const std::vector<ValueId>& in_p) {
    const Region sb = m_.region(op, 0);
    const Region sa = m_.region(op, 1);
    const size_t n_car = src_in.size();
    const Op by_src = sb.ops.empty() ? Op{} : m_.op(sb.ops.back());
    const size_t n_fwd = (by_src.kind == OpKind::Yield && by_src.n_in >= 1)
                             ? static_cast<size_t>(by_src.n_in - 1)
                             : 0;

    std::vector<uint8_t> carry_t(n_car, 0);
    std::vector<uint8_t> fwd_t(n_fwd, 0);
    for (size_t k = 0; k < n_car; ++k) {
      if (is_f64_type(m_.type(src_in[k])) && lookup_t(src_in[k]).valid())
        carry_t[k] = 1;
    }
    std::unordered_map<uint32_t, bool> act;
    for (;;) {
      act.clear();
      for (size_t k = 0; k < n_car; ++k)
        if (carry_t[k] && k < sb.args.size()) act[sb.args[k].v] = true;
      for (size_t k = 0; k < n_fwd; ++k)
        if (fwd_t[k] && k < sa.args.size()) act[sa.args[k].v] = true;
      probe_active_in_region(sb, act);
      probe_active_in_region(sa, act);
      bool changed = false;
      if (by_src.kind == OpKind::Yield) {
        for (size_t k = 0; k < n_fwd; ++k) {
          const ValueId sy = m_.in(by_src, 1 + static_cast<int>(k));
          if (!fwd_t[k] && is_f64_type(m_.type(sy)) &&
              (act[sy.v] || lookup_t(sy).valid())) {
            fwd_t[k] = 1;
            changed = true;
          }
        }
      }
      if (!sa.ops.empty()) {
        const Op ay_src = m_.op(sa.ops.back());
        if (ay_src.kind == OpKind::Yield) {
          for (size_t k = 0; k < n_car && static_cast<int>(k) < ay_src.n_in;
               ++k) {
            const ValueId sy = m_.in(ay_src, static_cast<int>(k));
            if (!carry_t[k] && is_f64_type(m_.type(sy)) &&
                (act[sy.v] || lookup_t(sy).valid())) {
              carry_t[k] = 1;
              changed = true;
            }
          }
        }
      }
      if (!changed) break;
    }

    std::vector<ValueId> new_in = in_p;
    for (size_t k = 0; k < n_car; ++k)
      if (carry_t[k]) new_in.push_back(tan_or_zero(src_in[k], in_p[k]));

    const RegionId b_id{static_cast<uint32_t>(m_.regions.size())};
    m_.regions.emplace_back();
    const RegionId a_id{static_cast<uint32_t>(m_.regions.size())};
    m_.regions.emplace_back();

    {
      Region& nb = m_.region(b_id);
      for (size_t k = 0; k < n_car; ++k) {
        const ValueId np = b_.new_value(m_.type(sb.args[k]));
        nb.args.push_back(np);
        set_p(sb.args[k], np);
      }
      for (size_t k = 0; k < n_car; ++k) {
        if (!carry_t[k]) continue;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(sb.args[k])));
        nb.args.push_back(nt);
        set_t(sb.args[k], nt);
      }
      Region& na = m_.region(a_id);
      for (size_t k = 0; k < n_fwd; ++k) {
        const ValueId np = b_.new_value(m_.type(sa.args[k]));
        na.args.push_back(np);
        set_p(sa.args[k], np);
      }
      for (size_t k = 0; k < n_fwd; ++k) {
        if (!fwd_t[k]) continue;
        const ValueId nt = b_.new_value(inactive_copy(m_.type(sa.args[k])));
        na.args.push_back(nt);
        set_t(sa.args[k], nt);
      }
    }

    const RegionId saved = b_.current_region();
    b_.set_region(b_id);
    for (OpId oi : sb.ops) {
      const Op bo = m_.op(oi);
      if (bo.kind == OpKind::Yield) {
        std::vector<ValueId> yi;
        for (int k = 0; k < bo.n_in; ++k) yi.push_back(lookup_p(m_.in(bo, k)));
        for (size_t k = 0; k < n_fwd; ++k) {
          if (!fwd_t[k]) continue;
          const ValueId sy = m_.in(bo, 1 + static_cast<int>(k));
          yi.push_back(tan_or_zero(sy, lookup_p(sy)));
        }
        b_.emit(OpKind::Yield, 0, yi, {});
      } else {
        clone_op(bo);
      }
    }
    b_.set_region(a_id);
    for (OpId oi : sa.ops) {
      const Op ao = m_.op(oi);
      if (ao.kind == OpKind::Yield) {
        std::vector<ValueId> yi;
        for (int k = 0; k < ao.n_in; ++k) yi.push_back(lookup_p(m_.in(ao, k)));
        for (size_t k = 0; k < n_car && static_cast<int>(k) < ao.n_in; ++k) {
          if (!carry_t[k]) continue;
          const ValueId sy = m_.in(ao, static_cast<int>(k));
          yi.push_back(tan_or_zero(sy, lookup_p(sy)));
        }
        b_.emit(OpKind::Yield, 0, yi, {});
      } else {
        clone_op(ao);
      }
    }
    b_.set_region(saved);

    std::vector<ValueId> new_out;
    for (size_t k = 0; k < src_out.size(); ++k) {
      const ValueId no = b_.new_value(m_.type(src_out[k]));
      set_p(src_out[k], no);
      new_out.push_back(no);
    }
    for (size_t k = 0; k < n_fwd && k < src_out.size(); ++k) {
      if (!fwd_t[k]) continue;
      const ValueId nt = b_.new_value(inactive_copy(m_.type(src_out[k])));
      set_t(src_out[k], nt);
      new_out.push_back(nt);
    }
    b_.emit(OpKind::While, op.sub, new_in, new_out, op.aux, op.law, op.flags, 2,
            b_id);
  }

  ValueId emit_unary_tangent(UnaryOp op, ValueId x, ValueId y, ValueId dx) {
    switch (op) {
      case UnaryOp::Neg:
        return b_.unary(UnaryOp::Neg, dx);
      case UnaryOp::Exp:
        return b_.binary(BinaryOp::Mul, y, dx);
      case UnaryOp::Log:
        return b_.binary(BinaryOp::Div, dx, x);
      case UnaryOp::Log1p:
        return b_.binary(BinaryOp::Div, dx,
                         b_.binary(BinaryOp::Add, b_.constant(1.0), x));
      case UnaryOp::Expm1:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::Exp, x), dx);
      case UnaryOp::Sin:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::Cos, x), dx);
      case UnaryOp::Cos:
        return b_.binary(BinaryOp::Mul,
                         b_.unary(UnaryOp::Neg, b_.unary(UnaryOp::Sin, x)), dx);
      case UnaryOp::Tan: {
        const ValueId sec2 = b_.binary(BinaryOp::Add, b_.constant(1.0),
                                       b_.unary(UnaryOp::Square, y));
        return b_.binary(BinaryOp::Mul, sec2, dx);
      }
      case UnaryOp::Sqrt:
        return b_.binary(BinaryOp::Div, dx,
                         b_.binary(BinaryOp::Mul, b_.constant(2.0), y));
      case UnaryOp::Square:
        return b_.binary(BinaryOp::Mul,
                         b_.binary(BinaryOp::Mul, b_.constant(2.0), x), dx);
      case UnaryOp::Fabs: {
        const ValueId pos = b_.cmp(CmpOp::Gt, x, b_.constant(0.0));
        const ValueId neg = b_.cmp(CmpOp::Lt, x, b_.constant(0.0));
        const ValueId sgn =
            b_.select(pos, b_.constant(1.0),
                      b_.select(neg, b_.constant(-1.0), b_.constant(0.0)));
        return b_.binary(BinaryOp::Mul, sgn, dx);
      }
      case UnaryOp::Tanh: {
        const ValueId c = b_.unary(UnaryOp::Cosh, x);
        return b_.binary(BinaryOp::Div, dx, b_.unary(UnaryOp::Square, c));
      }
      case UnaryOp::Sinh:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::Cosh, x), dx);
      case UnaryOp::Cosh:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::Sinh, x), dx);
      case UnaryOp::Atan:
        return b_.binary(BinaryOp::Div, dx,
                         b_.binary(BinaryOp::Add, b_.constant(1.0),
                                   b_.unary(UnaryOp::Square, x)));
      case UnaryOp::Asin:
        return b_.binary(
            BinaryOp::Div, dx,
            b_.unary(UnaryOp::Sqrt, b_.binary(BinaryOp::Sub, b_.constant(1.0),
                                              b_.unary(UnaryOp::Square, x))));
      case UnaryOp::Acos:
        return b_.binary(
            BinaryOp::Div, b_.unary(UnaryOp::Neg, dx),
            b_.unary(UnaryOp::Sqrt, b_.binary(BinaryOp::Sub, b_.constant(1.0),
                                              b_.unary(UnaryOp::Square, x))));
      case UnaryOp::Lgamma:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::Digamma, x), dx);
      case UnaryOp::Erf: {
        constexpr double kTwoOverSqrtPi = 1.12837916709551257390;
        const ValueId e = b_.unary(
            UnaryOp::Exp, b_.unary(UnaryOp::Neg, b_.unary(UnaryOp::Square, x)));
        return b_.binary(
            BinaryOp::Mul,
            b_.binary(BinaryOp::Mul, b_.constant(kTwoOverSqrtPi), e), dx);
      }
      case UnaryOp::Erfc: {
        constexpr double kNegTwoOverSqrtPi = -1.12837916709551257390;
        const ValueId e = b_.unary(
            UnaryOp::Exp, b_.unary(UnaryOp::Neg, b_.unary(UnaryOp::Square, x)));
        return b_.binary(
            BinaryOp::Mul,
            b_.binary(BinaryOp::Mul, b_.constant(kNegTwoOverSqrtPi), e), dx);
      }
      case UnaryOp::Inv: {
        const ValueId neg_dx = b_.unary(UnaryOp::Neg, dx);
        return b_.binary(BinaryOp::Div, neg_dx, b_.unary(UnaryOp::Square, x));
      }
      case UnaryOp::InvLogit: {
        const ValueId p = y;
        const ValueId q =
            b_.unary(UnaryOp::InvLogit, b_.unary(UnaryOp::Neg, x));
        return b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Mul, p, q), dx);
      }
      case UnaryOp::Logit: {
        const ValueId denom = b_.binary(
            BinaryOp::Mul, x, b_.binary(BinaryOp::Sub, b_.constant(1.0), x));
        return b_.binary(BinaryOp::Div, dx, denom);
      }
      case UnaryOp::Log1m:
        return b_.binary(BinaryOp::Div, b_.unary(UnaryOp::Neg, dx),
                         b_.binary(BinaryOp::Sub, b_.constant(1.0), x));
      case UnaryOp::Log1pExp:
        return b_.binary(BinaryOp::Mul, b_.unary(UnaryOp::InvLogit, x), dx);
      case UnaryOp::Phi: {
        constexpr double kInvSqrtTwoPi = 0.39894228040143267794;
        const ValueId e =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Mul, b_.constant(-0.5),
                                             b_.unary(UnaryOp::Square, x)));
        return b_.binary(
            BinaryOp::Mul,
            b_.binary(BinaryOp::Mul, b_.constant(kInvSqrtTwoPi), e), dx);
      }
      case UnaryOp::InvPhi: {
        constexpr double kInvSqrtTwoPi = 0.39894228040143267794;
        const ValueId e =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Mul, b_.constant(-0.5),
                                             b_.unary(UnaryOp::Square, y)));
        const ValueId pdf =
            b_.binary(BinaryOp::Mul, b_.constant(kInvSqrtTwoPi), e);
        return b_.binary(BinaryOp::Div, dx, pdf);
      }
      case UnaryOp::Floor:
      case UnaryOp::Ceil:
      case UnaryOp::Trunc:
      case UnaryOp::Round:
      case UnaryOp::INeg:
      case UnaryOp::Not:
      case UnaryOp::IAbs:
        return ValueId{};
      case UnaryOp::Digamma:
        fail(
            "build_tangent_ir: active derivative of digamma (trigamma) is not "
            "yet supported");
      case UnaryOp::Table:
        fail(
            "build_tangent_ir: active derivative of UnaryOp::Table is not "
            "supported");
      default:
        fail(std::string("build_tangent_ir: unsupported UnaryOp ") +
             unary_op_name(op));
    }
  }

  ValueId emit_binary_tangent(BinaryOp op, uint8_t law, ValueId a, ValueId bb,
                              ValueId y, Type out_t, ValueId da, ValueId db) {
    switch (op) {
      case BinaryOp::Add:
        return add_opt(da, db);
      case BinaryOp::Sub:
        return sub_opt(da, db);
      case BinaryOp::Mul:
        return add_opt(mul_t(bb, da), mul_t(a, db));
      case BinaryOp::Div: {
        // (da * b - a * db) / b^2 = da / b - (y / b) * db
        ValueId t = da.valid() ? b_.binary(BinaryOp::Div, da, bb) : ValueId{};
        if (db.valid()) {
          const ValueId term =
              b_.binary(BinaryOp::Mul, b_.binary(BinaryOp::Div, y, bb), db);
          t = sub_opt(t, term);
        }
        return t;
      }
      case BinaryOp::Pow: {
        ValueId t;
        if (da.valid()) {
          // Guard b == 0 -> 0 so d/da (a^0) does not produce 0 * Inf = NaN
          // at a = 0, b = 0 (common at default Laplace mode theta = 0).
          const ValueId b_zero = b_.cmp(CmpOp::Eq, bb, b_.constant(0.0));
          const ValueId safe_b = b_.select(b_zero, b_.constant(1.0), bb);
          const ValueId bm1 =
              b_.binary(BinaryOp::Sub, safe_b, b_.constant(1.0));
          const ValueId coeff =
              b_.binary(BinaryOp::Mul, bb, b_.binary(BinaryOp::Pow, a, bm1));
          t = b_.select(b_zero, b_.constant(0.0),
                        b_.binary(BinaryOp::Mul, coeff, da));
        }
        if (db.valid()) {
          const ValueId a_pos = b_.cmp(CmpOp::Gt, a, b_.constant(0.0));
          const ValueId safe_a = b_.select(a_pos, a, b_.constant(1.0));
          const ValueId term = b_.select(
              a_pos,
              b_.binary(
                  BinaryOp::Mul,
                  b_.binary(BinaryOp::Mul, y, b_.unary(UnaryOp::Log, safe_a)),
                  db),
              b_.constant(0.0));
          t = add_opt(t, term);
        }
        return t;
      }
      case BinaryOp::Fmax:
      case BinaryOp::Fmin: {
        // Match extremum_route() in adjoint_rules.hpp: preserve op.law
        // tie-breaking (var,double favors lhs on tie; var,var favors rhs),
        // route fmax(x, NaN) / fmin(x, NaN) to x, and propagate NaN when
        // both operands are NaN.
        const bool maximum = (op == BinaryOp::Fmax);
        const bool a_act = law == 0 || (law & 0x1u) != 0;
        const bool b_act = law == 0 || (law & 0x2u) != 0;
        const ValueId a_nan = b_.cmp(CmpOp::Ne, a, a);
        const ValueId b_nan = b_.cmp(CmpOp::Ne, bb, bb);
        const ValueId both_nan = b_.binary(BinaryOp::And, a_nan, b_nan);
        const ValueId beats =
            (a_act && !b_act) ? b_.cmp(maximum ? CmpOp::Ge : CmpOp::Le, a, bb)
                              : b_.cmp(maximum ? CmpOp::Gt : CmpOp::Lt, a, bb);
        const ValueId not_a_nan = b_.unary(UnaryOp::Not, a_nan);
        const ValueId a_wins = b_.binary(
            BinaryOp::Or, b_nan, b_.binary(BinaryOp::And, not_a_nan, beats));
        const ValueId ta =
            broadcast_to_result(da.valid() ? da : b_.constant(0.0), out_t, y);
        const ValueId tb =
            broadcast_to_result(db.valid() ? db : b_.constant(0.0), out_t, y);
        const ValueId chosen = b_.select(a_wins, ta, tb);
        const ValueId nan_v = broadcast_to_result(
            b_.constant(std::numeric_limits<double>::quiet_NaN()), out_t, y);
        return b_.select(both_nan, nan_v, chosen);
      }
      case BinaryOp::Atan2: {
        // Scale by s = max(|a|, |b|) so a^2 + b^2 never overflows or
        // underflows; multiply by bs/d (in [-1, 1]) before dividing by s so
        // subnormal magnitudes like 4e-309 do not overflow prematurely.
        const ValueId s = b_.binary(BinaryOp::Fmax, b_.unary(UnaryOp::Fabs, a),
                                    b_.unary(UnaryOp::Fabs, bb));
        const ValueId safe_s = b_.select(b_.cmp(CmpOp::Eq, s, b_.constant(0.0)),
                                         b_.constant(1.0), s);
        const ValueId as = b_.binary(BinaryOp::Div, a, safe_s);
        const ValueId bs = b_.binary(BinaryOp::Div, bb, safe_s);
        const ValueId d =
            b_.binary(BinaryOp::Add, b_.unary(UnaryOp::Square, as),
                      b_.unary(UnaryOp::Square, bs));
        const ValueId num = sub_opt(mul_t(b_.binary(BinaryOp::Div, bs, d), da),
                                    mul_t(b_.binary(BinaryOp::Div, as, d), db));
        return num.valid() ? b_.binary(BinaryOp::Div, num, safe_s) : ValueId{};
      }
      case BinaryOp::Hypot: {
        // Scale by s = max(|a|, |b|) for extreme finite magnitudes (e.g.
        // 1e308) and guard infinite operands so hypot(x, +Inf) yields 0.
        const ValueId c0 = b_.constant(0.0), c1 = b_.constant(1.0);
        const ValueId inf_v =
            b_.constant(std::numeric_limits<double>::infinity());
        const ValueId nan_v =
            b_.constant(std::numeric_limits<double>::quiet_NaN());
        const ValueId aa = b_.unary(UnaryOp::Fabs, a);
        const ValueId ab = b_.unary(UnaryOp::Fabs, bb);
        const ValueId s = b_.binary(BinaryOp::Fmax, aa, ab);
        const ValueId a_inf = b_.cmp(CmpOp::Eq, aa, inf_v);
        const ValueId b_inf = b_.cmp(CmpOp::Eq, ab, inf_v);
        const ValueId s_inf = b_.binary(BinaryOp::Or, a_inf, b_inf);
        const ValueId s_bad =
            b_.binary(BinaryOp::Or, b_.cmp(CmpOp::Eq, s, c0), s_inf);
        const ValueId safe_s = b_.select(s_bad, c1, s);
        const ValueId as =
            b_.select(s_inf, c0, b_.binary(BinaryOp::Div, a, safe_s));
        const ValueId bs =
            b_.select(s_inf, c0, b_.binary(BinaryOp::Div, bb, safe_s));
        const ValueId ys = b_.select(
            s_inf, c1,
            b_.unary(UnaryOp::Sqrt,
                     b_.binary(BinaryOp::Add, b_.unary(UnaryOp::Square, as),
                               b_.unary(UnaryOp::Square, bs))));
        ValueId t;
        if (da.valid()) {
          const ValueId wa = b_.select(s_inf, b_.select(a_inf, nan_v, c0),
                                       b_.binary(BinaryOp::Div, as, ys));
          t = b_.binary(BinaryOp::Mul, wa, da);
        }
        if (db.valid()) {
          const ValueId wb = b_.select(s_inf, b_.select(b_inf, nan_v, c0),
                                       b_.binary(BinaryOp::Div, bs, ys));
          t = add_opt(t, b_.binary(BinaryOp::Mul, wb, db));
        }
        return t;
      }
      case BinaryOp::LogSumExp: {
        // Exact 2-element softmax via inv_logit(a - b): handles equal 1e16
        // inputs (0.5 each), +Inf inactive operands (0), and 2nd-order RoFoF.
        ValueId t;
        if (da.valid())
          t = b_.binary(
              BinaryOp::Mul,
              b_.unary(UnaryOp::InvLogit, b_.binary(BinaryOp::Sub, a, bb)), da);
        if (db.valid())
          t = add_opt(t, b_.binary(BinaryOp::Mul,
                                   b_.unary(UnaryOp::InvLogit,
                                            b_.binary(BinaryOp::Sub, bb, a)),
                                   db));
        return t;
      }
      case BinaryOp::LogDiffExp: {
        const ValueId wa =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, a, y));
        const ValueId wb =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, bb, y));
        return sub_opt(mul_t(wa, da), mul_t(wb, db));
      }
      case BinaryOp::MultiplyLog: {
        ValueId t = da.valid() ? b_.binary(BinaryOp::Mul,
                                           b_.unary(UnaryOp::Log, bb), da)
                               : ValueId{};
        if (db.valid()) {
          const ValueId az = b_.cmp(CmpOp::Eq, a, b_.constant(0.0));
          const ValueId safe_b = b_.select(az, b_.constant(1.0), bb);
          const ValueId term =
              b_.select(az, b_.constant(0.0),
                        b_.binary(BinaryOp::Mul,
                                  b_.binary(BinaryOp::Div, a, safe_b), db));
          t = add_opt(t, term);
        }
        return t;
      }
      case BinaryOp::Lbeta: {
        const ValueId dab =
            b_.unary(UnaryOp::Digamma, b_.binary(BinaryOp::Add, a, bb));
        ValueId t;
        if (da.valid())
          t = b_.binary(
              BinaryOp::Mul,
              b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Digamma, a), dab), da);
        if (db.valid()) {
          const ValueId term = b_.binary(
              BinaryOp::Mul,
              b_.binary(BinaryOp::Sub, b_.unary(UnaryOp::Digamma, bb), dab),
              db);
          t = add_opt(t, term);
        }
        return t;
      }
      case BinaryOp::IAdd:
      case BinaryOp::ISub:
      case BinaryOp::IMul:
      case BinaryOp::IDiv:
      case BinaryOp::IMod:
      case BinaryOp::And:
      case BinaryOp::Or:
      case BinaryOp::TripCount:
        return ValueId{};
      default:
        fail(std::string("build_tangent_ir: unsupported BinaryOp ") +
             binary_op_name(op));
    }
  }

  // Helper to emit a bound CallKernel with explicit opcode/variant/idata.
  ValueId emit_kernel1(uint16_t opcode, uint8_t variant,
                       const std::vector<ValueId>& ins, Type out_t,
                       std::vector<int32_t> idata = {}) {
    out_t = inactive_copy(out_t);
    std::vector<int64_t> in_lens;
    in_lens.reserve(ins.size());
    for (ValueId v : ins) {
      const Type& vt = m_.type(v);
      if (vt.is_dyn())
        fail("build_tangent_ir: dynamic CallKernel tangent not supported");
      in_lens.push_back(vt.size());
    }
    KernelSite s;
    if (!bind_kernel_site(opcode, variant, in_lens, out_t.size(),
                          std::move(idata), nullptr, &s))
      fail("build_tangent_ir: failed to bind helper kernel opcode " +
           std::to_string(opcode));
    s.adjoint_mask =
        ins.size() < 8 ? static_cast<uint8_t>((1u << ins.size()) - 1) : 0xFFu;
    const uint32_t sid = b_.add_site(std::move(s));
    return b_.call_kernel(sid, ins, {out_t})[0];
  }

  // Constant n x n lower-triangular mask: 1 strictly below, diag_val on diag.
  ValueId tril_mask(int64_t n, double diag_val) {
    std::vector<double> w(static_cast<size_t>(n * n), 0.0);
    for (int64_t j = 0; j < n; ++j)
      for (int64_t i = j; i < n; ++i)
        w[static_cast<size_t>(j * n + i)] = (i == j) ? diag_val : 1.0;
    return b_.reshape(b_.constant_vec(w), Type::mat(n, n));
  }

  void emit_kernel_tangent(const KernelSite& site,
                           const std::vector<ValueId>& src_in,
                           const std::vector<ValueId>& src_out,
                           const std::vector<ValueId>& in_p,
                           const std::vector<ValueId>& out_p) {
    if (src_out.size() != 1)
      fail("build_tangent_ir: unsupported multi-output active CallKernel " +
           std::to_string(site.opcode));
    for (ValueId v : src_in)
      if (m_.type(v).is_dyn())
        fail("build_tangent_ir: unsupported dynamic active CallKernel " +
             std::to_string(site.opcode));
    const Type out_t = inactive_copy(m_.type(src_out[0]));
    const ValueId yp = out_p[0];
    const auto tan_of = [&](size_t i) { return lookup_t(src_in[i]); };
    const auto mat_t = [&](int64_t r, int64_t c) { return Type::mat(r, c); };

    switch (site.opcode) {
      case OP_GEMM: {
        if (src_in.size() != 2 || site.idata.size() < 3) break;
        const std::vector<int32_t> id = {site.idata[0], site.idata[1],
                                         site.idata[2]};
        const ValueId da = tan_of(0), db = tan_of(1);
        ValueId res;
        if (da.valid())
          res = emit_kernel1(OP_GEMM, 0, {da, in_p[1]}, out_t, id);
        if (db.valid())
          res = add_opt(res, emit_kernel1(OP_GEMM, site.variant, {in_p[0], db},
                                          out_t, id));
        set_t(src_out[0], res);
        return;
      }
      case OP_TRANSPOSE: {
        if (src_in.size() != 1 || site.idata.size() < 2) break;
        const ValueId da = tan_of(0);
        set_t(src_out[0], emit_kernel1(OP_TRANSPOSE, 0, {da}, out_t,
                                       {site.idata[0], site.idata[1]}));
        return;
      }
      case OP_MATVEC: {
        if (src_in.size() != 2 || site.idata.size() < 2) break;
        // Use OP_GEMM (cb=1) rather than OP_MATVEC so reverse-over-forward
        // accumulates adjoints into both matrix and vector operands.
        const std::vector<int32_t> id = {site.idata[0], site.idata[1], 1};
        const ValueId da = tan_of(0), dx = tan_of(1);
        ValueId res;
        if (da.valid())
          res = emit_kernel1(OP_GEMM, 0, {da, in_p[1]}, out_t, id);
        if (dx.valid())
          res =
              add_opt(res, emit_kernel1(OP_GEMM, 0, {in_p[0], dx}, out_t, id));
        set_t(src_out[0], res);
        return;
      }
      case OP_DOT: {
        if (site.variant == 1 && src_in.size() == 1) {
          const ValueId da = tan_of(0);
          const ValueId d = emit_kernel1(OP_DOT, 0, {in_p[0], da}, out_t);
          set_t(src_out[0], b_.binary(BinaryOp::Mul, b_.constant(2.0), d));
          return;
        }
        if (src_in.size() == 2) {
          const ValueId da = tan_of(0), db = tan_of(1);
          ValueId res;
          if (da.valid()) res = emit_kernel1(OP_DOT, 0, {da, in_p[1]}, out_t);
          if (db.valid())
            res = add_opt(res, emit_kernel1(OP_DOT, 0, {in_p[0], db}, out_t));
          set_t(src_out[0], res);
          return;
        }
        break;
      }
      case OP_SOFTMAX: {
        if (src_in.size() != 1 || !site.idata.empty()) break;
        const ValueId dx = tan_of(0);
        const ValueId dp = emit_kernel1(OP_DOT, 0, {yp, dx}, Type::scalar());
        const ValueId shift =
            b_.binary(BinaryOp::Sub, dx, broadcast_to_result(dp, out_t, yp));
        set_t(src_out[0], b_.binary(BinaryOp::Mul, yp, shift));
        return;
      }
      case OP_LOG_SUM_EXP: {
        if (src_in.size() != 1 || !site.idata.empty()) break;
        const ValueId dx = tan_of(0);
        const Type xt = inactive_copy(m_.type(src_in[0]));
        const ValueId p = emit_kernel1(OP_SOFTMAX, 0, {in_p[0]}, xt);
        set_t(src_out[0], emit_kernel1(OP_DOT, 0, {p, dx}, out_t));
        return;
      }
      case OP_QUAD_FORM:
      case OP_QUAD_FORM_SYM: {
        if (src_in.size() != 2 || site.idata.size() < 2) break;
        const int32_t n = site.idata[0], k = site.idata[1];
        const ValueId a = in_p[0], bb = in_p[1];
        const ValueId da = tan_of(0), db = tan_of(1);
        const bool vec_b = (site.variant & 1u) != 0 ||
                           (m_.type(src_out[0]).rank == 0 && k == 1);
        if (vec_b) {
          // Use OP_GEMM (cb=1) so reverse-over-forward propagates matrix
          // adjoints through A * b and A * db.
          const std::vector<int32_t> gm = {n, n, 1};
          ValueId res;
          if (db.valid()) {
            const ValueId ab =
                emit_kernel1(OP_GEMM, 0, {a, bb}, Type::vec(n), gm);
            res = emit_kernel1(OP_DOT, 0, {db, ab}, out_t);
            const ValueId adb =
                emit_kernel1(OP_GEMM, 0, {a, db}, Type::vec(n), gm);
            res = add_opt(res, emit_kernel1(OP_DOT, 0, {bb, adb}, out_t));
          }
          if (da.valid()) {
            const ValueId dab =
                emit_kernel1(OP_GEMM, 0, {da, bb}, Type::vec(n), gm);
            res = add_opt(res, emit_kernel1(OP_DOT, 0, {bb, dab}, out_t));
          }
          set_t(src_out[0], res);
          return;
        }
        const std::vector<int32_t> tr_id = {n, k};
        const std::vector<int32_t> gemm_nk = {n, n, k};
        const std::vector<int32_t> gemm_kk = {k, n, k};
        const ValueId bt =
            emit_kernel1(OP_TRANSPOSE, 0, {bb}, mat_t(k, n), tr_id);
        ValueId res;
        if (db.valid()) {
          const ValueId dbt =
              emit_kernel1(OP_TRANSPOSE, 0, {db}, mat_t(k, n), tr_id);
          const ValueId ab =
              emit_kernel1(OP_GEMM, 0, {a, bb}, mat_t(n, k), gemm_nk);
          res = emit_kernel1(OP_GEMM, 0, {dbt, ab}, out_t, gemm_kk);
          const ValueId adb =
              emit_kernel1(OP_GEMM, 0, {a, db}, mat_t(n, k), gemm_nk);
          res =
              add_opt(res, emit_kernel1(OP_GEMM, 0, {bt, adb}, out_t, gemm_kk));
        }
        if (da.valid()) {
          const ValueId dab =
              emit_kernel1(OP_GEMM, 0, {da, bb}, mat_t(n, k), gemm_nk);
          res =
              add_opt(res, emit_kernel1(OP_GEMM, 0, {bt, dab}, out_t, gemm_kk));
        }
        if (site.opcode == OP_QUAD_FORM_SYM && res.valid()) {
          const ValueId res_t =
              emit_kernel1(OP_TRANSPOSE, 0, {res}, out_t, {k, k});
          res = b_.binary(BinaryOp::Mul, b_.constant(0.5),
                          b_.binary(BinaryOp::Add, res, res_t));
        }
        set_t(src_out[0], res);
        return;
      }
      case OP_CHOLESKY: {
        if (src_in.size() != 1 || site.idata.size() < 1) break;
        const int32_t n = site.idata[0];
        if (n <= 0) {
          set_t(src_out[0], zero_of(out_t, yp));
          return;
        }
        const ValueId da = tan_of(0);
        const Type mt = mat_t(n, n);
        const std::vector<int32_t> id2 = {n, n};
        const std::vector<int32_t> id3 = {n, n, n};
        const ValueId x =
            emit_kernel1(OP_MDIVIDE_LEFT_TRI_LOW, 0, {yp, da}, mt, id2);
        const ValueId xt = emit_kernel1(OP_TRANSPOSE, 0, {x}, mt, id2);
        const ValueId yt =
            emit_kernel1(OP_MDIVIDE_LEFT_TRI_LOW, 0, {yp, xt}, mt, id2);
        const ValueId y = emit_kernel1(OP_TRANSPOSE, 0, {yt}, mt, id2);
        const ValueId m = b_.binary(BinaryOp::Mul, y, tril_mask(n, 0.5));
        const ValueId dl =
            emit_kernel1(OP_GEMM, kGemmLeftLowerTri, {yp, m}, out_t, id3);
        set_t(src_out[0], dl);
        return;
      }
      case OP_MDIVIDE_LEFT:
      case OP_MDIVIDE_LEFT_SPD:
      case OP_MDIVIDE_LEFT_TRI_LOW: {
        if (src_in.size() != 2 || site.idata.size() < 2) break;
        const int32_t n = site.idata[0], k = site.idata[1];
        const ValueId a = in_p[0];
        const ValueId da = tan_of(0), db = tan_of(1);
        const bool vec_b = m_.type(src_in[1]).rank == 1;
        ValueId rhs = db;
        if (da.valid()) {
          const ValueId eff_da =
              site.opcode == OP_MDIVIDE_LEFT_TRI_LOW
                  ? b_.binary(BinaryOp::Mul, da, tril_mask(n, 1.0))
                  : da;
          const ValueId dax = emit_kernel1(OP_GEMM, 0, {eff_da, yp}, out_t,
                                           {n, n, vec_b ? 1 : k});
          rhs = sub_opt(rhs, dax);
        }
        if (!rhs.valid()) return;
        set_t(src_out[0],
              emit_kernel1(site.opcode, 0, {a, rhs}, out_t, {n, k}));
        return;
      }
      default:
        break;
    }
    fail("build_tangent_ir: unsupported active CallKernel opcode " +
         std::to_string(site.opcode));
  }

  // Fixed-point active-output computation and memoized cloning for CallUdf.
  UdfTanEntry get_or_build_udf_tangent(
      uint32_t callee_id, const std::vector<uint32_t>& active_params) {
    UdfTanKey key{callee_id, active_params};
    auto it = udf_memo_->find(key);
    if (it != udf_memo_->end()) return it->second;

    // Determine which F64 outputs of callee_id can be active. For straight-line
    // pure callees compute exact dataflow; if the callee contains control flow,
    // loops, nested CallUdfs, or dynamic writes, conservatively mark all F64
    // outputs active (sound zero-tangent fallback in run_udf).
    std::vector<uint8_t> act_out(m_.functions[callee_id].results.size(), 0);
    {
      bool has_cf = false;
      std::function<void(const Region&)> scan_cf = [&](const Region& reg) {
        for (OpId oi : reg.ops) {
          const Op op = m_.op(oi);
          if (op.kind == OpKind::For || op.kind == OpKind::While ||
              op.kind == OpKind::If || op.kind == OpKind::CallUdf ||
              op.kind == OpKind::DynStore || op.kind == OpKind::DynScatterAdd ||
              op.kind == OpKind::DynScatterAssign) {
            has_cf = true;
            return;
          }
          for (int k = 0; k < op.n_regions; ++k) scan_cf(m_.region(op, k));
        }
      };
      const Function& fn = m_.functions[callee_id];
      scan_cf(m_.region(fn.body));
      if (has_cf) {
        for (size_t j = 0; j < fn.results.size(); ++j)
          if (is_f64_type(m_.type(fn.results[j]))) act_out[j] = 1;
      } else {
        std::unordered_map<uint32_t, bool> act;
        for (uint32_t pi : active_params)
          if (pi < fn.params.size()) act[fn.params[pi].v] = true;
        for (OpId oi : m_.region(fn.body).ops) {
          const Op op = m_.op(oi);
          if (op.kind == OpKind::Cmp || op.kind == OpKind::Cast ||
              op.kind == OpKind::CheckIndex || op.kind == OpKind::DynDim)
            continue;
          bool any_in = false;
          for (int k = 0; k < op.n_in; ++k)
            if (act[m_.in(op, k).v]) any_in = true;
          if (any_in) {
            for (int k = 0; k < op.n_out; ++k) {
              const ValueId so = m_.out(op, k);
              if (is_f64_type(m_.type(so))) act[so.v] = true;
            }
          }
        }
        for (size_t j = 0; j < fn.results.size(); ++j)
          if (is_f64_type(m_.type(fn.results[j])) && act[fn.results[j].v])
            act_out[j] = 1;
      }
    }

    // Pre-allocate tan_fn and record in memo BEFORE recursing (recursion-safe).
    const Function callee_copy = m_.functions[callee_id];
    Builder tb(m_);
    const uint32_t tan_fn = tb.begin_function(callee_copy.role);
    m_.functions[tan_fn].callable_udf = true;
    UdfTanEntry entry{tan_fn, act_out};
    (*udf_memo_)[key] = entry;

    TangentOptions copt;
    copt.role = callee_copy.role;
    copt.active_params = active_params;
    copt.tangent_params_active = opts_.tangent_params_active;
    TangentCloner sub(m_, callee_copy, copt, udf_memo_);
    sub.run_udf(tan_fn, act_out);
    return entry;
  }

  Module& m_;
  const Function& src_;
  const TangentOptions& opts_;
  Builder b_;
  std::shared_ptr<UdfTanMemo> udf_memo_;
  std::vector<uint32_t> tan_param_indices_;
  std::vector<ValueId> tan_param_values_;
  std::unordered_map<uint32_t, ValueId> pmap_;
  std::unordered_map<uint32_t, ValueId> tmap_;
};

}  // namespace

TangentResult build_tangent_ir(Module& m, uint32_t src_fn,
                               const TangentOptions& opts) {
  if (src_fn >= m.functions.size()) {
    TangentResult r;
    r.why = "build_tangent_ir: src_fn out of range";
    return r;
  }
  const Function src_copy = m.functions[src_fn];
  const size_t n_fns = m.functions.size();
  const size_t n_regs = m.regions.size();
  const size_t n_ops = m.ops.size();
  const size_t n_types = m.types.size();
  const size_t n_in = m.in_ids.size();
  const size_t n_out = m.out_ids.size();
  const size_t n_reg_ids = m.reg_ids.size();
  const size_t n_consts = m.consts.size();
  try {
    TangentCloner cloner(m, src_copy, opts);
    return cloner.run();
  } catch (const TangentAbort& a) {
    m.functions.resize(n_fns);
    m.regions.resize(n_regs);
    m.ops.resize(n_ops);
    m.types.resize(n_types);
    m.in_ids.resize(n_in);
    m.out_ids.resize(n_out);
    m.reg_ids.resize(n_reg_ids);
    m.consts.resize(n_consts);
    TangentResult r;
    r.why = a.why;
    return r;
  }
}

}  // namespace ir
}  // namespace stanli
