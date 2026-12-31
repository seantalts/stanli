#include <stanli/stanlir_tangent.hpp>

#include <stanli/stanlir_builder.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

class TangentCloner {
 public:
  TangentCloner(Module& m, const Function& src, const TangentOptions& opts)
      : m_(m), src_(src), opts_(opts), b_(m) {}

  TangentResult run() {
    if (opts_.result_index >= src_.results.size())
      fail("build_tangent_ir: result_index out of range");

    // Snapshot source regions & ops indices up front (m_.regions / ops grow).
    const Region src_body = m_.region(src_.body);
    const std::vector<ValueId> src_params = src_.params;
    const std::vector<uint8_t> src_active = src_.param_active;
    const std::vector<ValueId> src_results = src_.results;

    const uint32_t fn_idx = b_.begin_function(opts_.role);
    m_.functions[fn_idx].params.reserve(src_params.size() +
                                        opts_.active_params.size());
    m_.functions[fn_idx].param_active.reserve(src_params.size() +
                                              opts_.active_params.size());

    // Clone original parameters in place with exact types and activity flags.
    for (size_t i = 0; i < src_params.size(); ++i) {
      const ValueId sp = src_params[i];
      const Type st = m_.type(sp);
      const bool sv = st.has(kStaticVar);
      const bool act =
          src_active.empty() ? sv : (i < src_active.size() && src_active[i]);
      const ValueId np = b_.param(st, sv, act);
      pmap_[sp.v] = np;
    }

    // Append tangent parameters aligned with opts_.active_params.
    std::vector<uint32_t> tan_param_indices;
    std::vector<ValueId> tan_param_values;
    for (uint32_t pi : opts_.active_params) {
      if (pi >= src_params.size())
        fail("build_tangent_ir: active_params index out of range");
      const ValueId sp = src_params[pi];
      const Type st = m_.type(sp);
      if (!is_f64_type(st))
        fail("build_tangent_ir: active parameter must have F64 element type");
      Type tt = st;
      if (!opts_.tangent_params_active) tt = inactive_copy(tt);
      const uint32_t new_idx =
          static_cast<uint32_t>(m_.functions[fn_idx].params.size());
      const ValueId tp = b_.param(tt, opts_.tangent_params_active,
                                  opts_.tangent_params_active);
      tmap_[sp.v] = tp;
      tan_param_indices.push_back(new_idx);
      tan_param_values.push_back(tp);
    }

    clone_region_body(src_body);

    const ValueId src_res = src_results[opts_.result_index];
    const Type res_t = m_.type(src_res);
    ValueId out_t = lookup_t(src_res);
    if (!out_t.valid()) out_t = zero_of(res_t, lookup_p(src_res));
    b_.set_results({out_t});

    TangentResult res;
    res.ok = true;
    res.fn_idx = fn_idx;
    res.tangent_param_indices = std::move(tan_param_indices);
    res.tangent_param_values = std::move(tan_param_values);
    res.out_tangent = out_t;
    return res;
  }

 private:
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
      return b_.dyn_alloc(dims, Elem::F64, DynInitKind::Zero);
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
        return b_.dyn_alloc(dims, Elem::F64, DynInitKind::ScalarFill, v);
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

  // Walk a CallUdf callee (and any transitively called CallUdf callees) to
  // reject target +=, RNG, CustomVjp, and non-Forward/LP CallUdf ops.
  const char* check_udf_forbidden_effects(uint32_t root_fn) const {
    std::vector<uint8_t> visited(m_.functions.size(), 0);
    std::vector<uint32_t> work{root_fn};
    auto scan = [&](const auto& self, const Region& reg) -> const char* {
      for (OpId oi : reg.ops) {
        const Op op = m_.op(oi);
        if (op.kind == OpKind::TargetAdd)
          return "build_tangent_ir: target += inside CallUdf callee is not "
                 "supported";
        if (op.kind == OpKind::Rng)
          return "build_tangent_ir: RNG calls inside CallUdf callee are not "
                 "supported";
        if (op.kind == OpKind::CustomVjp)
          return "build_tangent_ir: custom VJP regions inside CallUdf callee "
                 "are not supported";
        if (op.kind == OpKind::CallUdf) {
          if (op.sub != static_cast<uint16_t>(CallUdfMode::Forward) ||
              (op.law & kCallUdfLp) != 0)
            return "build_tangent_ir: unsupported CallUdf mode/law inside "
                   "callee";
          if (op.aux >= m_.functions.size())
            return "build_tangent_ir: CallUdf callee FuncId out of range";
          if (!visited[op.aux]) work.push_back(op.aux);
        }
        for (int k = 0; k < op.n_regions; ++k) {
          if (const char* why = self(self, m_.region(op, k))) return why;
        }
      }
      return nullptr;
    };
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
      if (const char* why = scan(scan, m_.region(fn.body))) return why;
    }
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
        if (op.n_in > 0 && is_act(m_.in(op, op.n_in - 1)))
          any_changed |= mark_act(act, m_.in(op, 0));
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
          ValueId t = mul_t(in_p[1], da);
          t = add_opt(t, mul_t(in_p[0], db));
          t = add_opt(t, dc);
          set_t(src_out[0], broadcast_to_result(t, out_t, outs[0]));
          return;
        }
        if (top == TernaryOp::LogMix) {
          const ValueId p = in_p[0], a = in_p[1], bb = in_p[2], y = outs[0];
          const ValueId ea =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, a, y));
          const ValueId eb =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, bb, y));
          ValueId t = mul_t(b_.binary(BinaryOp::Sub, ea, eb), da);
          t = add_opt(t, mul_t(b_.binary(BinaryOp::Mul, p, ea), db));
          t = add_opt(
              t, mul_t(b_.binary(BinaryOp::Mul,
                                 b_.binary(BinaryOp::Sub, b_.constant(1.0), p),
                                 eb),
                       dc));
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
          const ValueId yb =
              b_.broadcast(outs[0], inactive_copy(m_.type(src_in[0])));
          const ValueId w =
              b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, in_p[0], yb));
          const ValueId nt =
              b_.reduce(ReduceOp::Sum, b_.binary(BinaryOp::Mul, w, dx));
          set_t(src_out[0], nt);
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
                  b_.dyn_alloc(dims, Elem::F64, DynInitKind::ScalarFill, df));
            return;
          }
        }
        set_t(src_out[0], b_.dyn_alloc(dims, Elem::F64, DynInitKind::Zero));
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
        clone_op_primal(op, in_p, src_out);
        if (!any_active) return;
        fail("build_tangent_ir: unsupported active CallKernel opcode " +
             std::to_string(site.opcode));
      }

      case OpKind::CallUdf: {
        if (op.sub != static_cast<uint16_t>(CallUdfMode::Forward) ||
            (op.law & kCallUdfLp) != 0)
          fail("build_tangent_ir: unsupported CallUdf mode/law");
        if (op.aux >= m_.functions.size())
          fail("build_tangent_ir: CallUdf callee FuncId out of range");
        if (const char* why = check_udf_forbidden_effects(op.aux)) fail(why);
        bool any_active = false;
        for (size_t k = 0; k < src_in.size(); ++k) {
          if (is_f64_type(m_.type(src_in[k])) && lookup_t(src_in[k]).valid()) {
            any_active = true;
            break;
          }
        }
        if (any_active) fail("build_tangent_ir: unsupported active CallUdf");
        clone_op_primal(op, in_p, src_out);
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
        const ValueId denom =
            b_.binary(BinaryOp::Add, b_.unary(UnaryOp::Square, a),
                      b_.unary(UnaryOp::Square, bb));
        ValueId num = sub_opt(mul_t(bb, da), mul_t(a, db));
        return num.valid() ? b_.binary(BinaryOp::Div, num, denom) : ValueId{};
      }
      case BinaryOp::Hypot: {
        ValueId num = add_opt(mul_t(a, da), mul_t(bb, db));
        return num.valid() ? b_.binary(BinaryOp::Div, num, y) : ValueId{};
      }
      case BinaryOp::LogSumExp: {
        const ValueId wa =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, a, y));
        const ValueId wb =
            b_.unary(UnaryOp::Exp, b_.binary(BinaryOp::Sub, bb, y));
        return add_opt(mul_t(wa, da), mul_t(wb, db));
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

  Module& m_;
  const Function& src_;
  const TangentOptions& opts_;
  Builder b_;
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
  try {
    TangentCloner cloner(m, src_copy, opts);
    return cloner.run();
  } catch (const TangentAbort& a) {
    TangentResult r;
    r.why = a.why;
    return r;
  }
}

}  // namespace ir
}  // namespace stanli
