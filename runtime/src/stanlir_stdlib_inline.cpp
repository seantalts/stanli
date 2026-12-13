// Stdlib density inlining pass (pass_inline_stdlib_densities) and
// speculative checked block-loop emission
// (emit_speculative_checked_block_loop), split out of stanlir_passes.cpp.
#include "stanlir_passes_internal.hpp"

#include <stanli/density_registry.hpp>
#include <stanli/optable.hpp>
#include <stanli/packet_unary.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_stage.hpp>
#include <stanli/stanlir_verify.hpp>
#include <stanli/stdlib_mir.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <initializer_list>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stanli {
namespace ir {

namespace {

using std::vector;

bool is_loop(OpKind k) { return k == OpKind::For || k == OpKind::While; }

vector<ValueId> ins_of(const Module& m, const Op& op) {
  vector<ValueId> v((size_t)op.n_in);
  for (int k = 0; k < op.n_in; ++k) v[(size_t)k] = m.in(op, k);
  return v;
}

int64_t len(const Module& m, ValueId v) { return m.type(v).size(); }

template <typename F>
void walk_region(const Module& m, RegionId r, F&& f) {
  for (OpId oi : m.region(r).ops) {
    f(oi, r);
    const Op op = m.op(oi);
    for (int k = 0; k < op.n_regions; ++k) walk_region(m, op.region_id(k), f);
  }
}

bool stateful_kernel(const Module& m, const Op& op) {
  if (op.kind != OpKind::CallKernel) return false;
  return m.site(op.site_id()).stateful;
}

}  // namespace

namespace {

ValueId inline_const_i1(Builder& b, bool v) {
  const double d = v ? 1.0 : 0.0;
  const uint32_t at = (uint32_t)b.module().pool.size();
  b.module().pool.push_back(d);
  Type t = Type::scalar(Elem::I1);
  t.flags = kData;
  return b.emit1(OpKind::Const, 0, {}, t, at);
}

bool stdlib_region_always_rejects(const Module& m, RegionId rr) {
  for (OpId oi : m.region(rr).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::Reject) return true;
    if (op.kind == OpKind::For && op.n_regions == 1 &&
        stdlib_region_always_rejects(m, op.region_id(0)))
      return true;
    if (op.kind == OpKind::If && op.n_regions == 2 &&
        stdlib_region_always_rejects(m, op.region_id(0)) &&
        stdlib_region_always_rejects(m, op.region_id(1)))
      return true;
  }
  return false;
}

// Rewrites a freshly emitted raw check sequence (containing If(cond){Reject})
// in `b.current_region()` starting at `start_idx` into a pure Elem::I1
// failure predicate `is_bad` (stripping the Reject branches).
ValueId extract_reject_pred_from_emitted(Builder& b, size_t start_idx) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  ValueId pred{};
  auto or_pred = [&](ValueId c) {
    if (!pred.valid())
      pred = c;
    else
      pred = b.binary(BinaryOp::Or, pred, c);
  };

  std::function<void(const std::vector<OpId>&)> process =
      [&](const std::vector<OpId>& ops) {
        for (OpId oi : ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Yield) continue;
          if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
              stdlib_region_always_rejects(m, op.region_id(0))) {
            or_pred(m.in(op, 0));
            const std::vector<OpId> else_ops = m.region(op.region_id(1)).ops;
            process(else_ops);
            continue;
          }
          m.region(r).ops.push_back(oi);
        }
      };
  process(emitted);
  return pred.valid() ? pred : inline_const_i1(b, false);
}

// Picks the single matching Reject op inside a stdlib check's always-rejecting
// region `r` given whether the named argument is a vector (`is_vec_name`).
OpId pick_check_reject_op(const Module& m, RegionId r, bool is_vec_name) {
  auto first_reject_in = [&](RegionId rr) -> OpId {
    for (OpId oi : m.region(rr).ops) {
      if (m.op(oi).kind == OpKind::Reject) return oi;
    }
    return OpId{};
  };
  OpId direct_rej{};
  for (OpId oi : m.region(r).ops) {
    const Op op = m.op(oi);
    if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2) {
      if (is_vec_name) {
        if (OpId r_vec = first_reject_in(op.region_id(0)); r_vec.valid())
          return r_vec;
      } else {
        if (OpId r_sca = first_reject_in(op.region_id(1)); r_sca.valid())
          return r_sca;
      }
      continue;
    }
    if (op.kind == OpKind::Reject && !direct_rej.valid()) direct_rej = oi;
  }
  return direct_rej;
}

// Rewrites a freshly emitted stdlib check sequence in `b.current_region()`
// starting at `start_idx` so every rejecting If(cond) has a single Reject +
// empty Yield in its then-arm (100% is_reject_only for kForBlock SIMD) and an
// empty else-arm (flattening any chained checks in else-arms sequentially).
void simplify_emitted_inline_check(Builder& b, size_t start_idx,
                                   bool is_vec_name) {
  Module& m = b.module();
  const RegionId r = b.current_region();
  std::vector<OpId> emitted(m.region(r).ops.begin() + (ptrdiff_t)start_idx,
                            m.region(r).ops.end());
  m.region(r).ops.resize(start_idx);

  std::function<void(const std::vector<OpId>&)> process =
      [&](const std::vector<OpId>& ops) {
        for (OpId oi : ops) {
          const Op op = m.op(oi);
          if (op.kind == OpKind::Yield) continue;
          if (op.kind == OpKind::If && op.n_out == 0 && op.n_regions == 2 &&
              stdlib_region_always_rejects(m, op.region_id(0))) {
            const RegionId rt = op.region_id(0);
            const RegionId re = op.region_id(1);
            const OpId rej = pick_check_reject_op(m, rt, is_vec_name);
            if (rej.valid()) {
              // The reject, after the straight-line ops of the branch that
              // its message reads (constants the lowering made there).
              std::vector<OpId> defs;
              std::function<void(RegionId)> collect = [&](RegionId rr) {
                for (OpId o : m.region(rr).ops) {
                  const Op& d = m.op(o);
                  if (d.n_regions > 0) {
                    for (uint32_t k = 0; k < d.n_regions; ++k)
                      collect(d.region_id(k));
                  } else if (d.kind != OpKind::Yield &&
                             d.kind != OpKind::Reject && d.n_out > 0) {
                    defs.push_back(o);
                  }
                }
              };
              collect(rt);
              std::unordered_set<uint32_t> need;
              const Op& rop = m.op(rej);
              for (int k = 0; k < (int)rop.n_in; ++k)
                need.insert(m.in(rop, k).v);
              std::vector<OpId> kept;
              for (size_t k = defs.size(); k-- > 0;) {
                const Op& d = m.op(defs[k]);
                bool used = false;
                for (int j = 0; j < (int)d.n_out; ++j)
                  used |= need.count(m.out(d, j).v) > 0;
                if (!used) continue;
                kept.push_back(defs[k]);
                for (int j = 0; j < (int)d.n_in; ++j) need.insert(m.in(d, j).v);
              }
              std::vector<OpId> new_then(kept.rbegin(), kept.rend());
              new_then.push_back(rej);
              if (!m.region(rt).ops.empty() &&
                  m.op(m.region(rt).ops.back()).kind == OpKind::Yield)
                new_then.push_back(m.region(rt).ops.back());
              m.region(rt).ops = std::move(new_then);

              const std::vector<OpId> else_ops = m.region(re).ops;
              std::vector<OpId> new_else;
              if (!else_ops.empty() &&
                  m.op(else_ops.back()).kind == OpKind::Yield)
                new_else.push_back(else_ops.back());
              m.region(re).ops = std::move(new_else);

              m.region(r).ops.push_back(oi);
              process(else_ops);
              continue;
            }
          }
          m.region(r).ops.push_back(oi);
        }
      };
  process(emitted);
}

thread_local ValueId* g_stdlib_vec_out = nullptr;

struct ScopedStdlibVecOut {
  ValueId* prev;
  explicit ScopedStdlibVecOut(ValueId* out) : prev(g_stdlib_vec_out) {
    g_stdlib_vec_out = out;
  }
  ~ScopedStdlibVecOut() { g_stdlib_vec_out = prev; }
};

// ---- The densities that runtime/stdlib/scalar defines (stdlib_mir.hpp),
// lowered from the parts of their Stan functions.

ValueId as_i1(Builder& b, ValueId v) {
  const Elem e = b.module().type(v).elem;
  if (e == Elem::I1) return v;
  return b.cmp(CmpOp::Ne, v,
               e == Elem::I32 ? b.constant_i32(0) : b.constant(0.0));
}

// Stan Math's return of 0 for a propto call with no autodiff argument.
bool propto_returns(const StdlibDensity& d, uint32_t active, bool propto) {
  return !d.no_propto && propto && (active & d.propto_args) == 0;
}

// The size of the terms of `d`: the ops that they lower to with every real
// argument autodiff and no propto, counting the ops inside regions (a @vjp
// call's pullback is code at every call site too), and whether they are
// straight-line.
struct TermSize {
  size_t ops = 0;
  bool straight = true;
};
TermSize term_size(const StdlibDensity& d) {
  static std::mutex lock;
  static std::map<uint16_t, TermSize> measured;
  const std::lock_guard<std::mutex> guard(lock);
  const auto it = measured.find(d.opcode);
  if (it != measured.end()) return it->second;
  Module m;
  Builder b(m);
  const uint32_t fn = b.begin_function(FunctionRole::LogProb);
  StdlibPartCall call;
  call.funs = d.funs;
  for (size_t k = 0; k < d.f->arg_names.size(); ++k) {
    const bool is_int = (int)k < d.n_int;
    call.args.push_back(b.param(Type::scalar(is_int ? Elem::I32 : Elem::F64),
                                !is_int, !is_int));
    if (!is_int) call.autodiff |= 1u << k;
  }
  lower_stdlib_part(b, fn, d.terms, call);
  TermSize s;
  walk_region(m, m.functions[fn].body, [&](OpId oi, RegionId) {
    ++s.ops;
    if (m.op(oi).n_regions > 0) s.straight = false;
  });
  return measured.emplace(d.opcode, s).first->second;
}

// The ops that the scalar calls of one CDF in one function may inline in
// all (call sites times the size of its terms); past it they stay kernel
// calls. A density (_lpdf, _lpmf) always inlines, so that propto prunes its
// terms. Measured on Apple M-series, JIT on:
//   - rmsb_ormcon_probit inlines its 4 std_normal_lcdf calls (4 x 472 =
//     1888 ops) and takes 15% less time per gradient than with kernel
//     calls;
//   - epinow2_estimate_infections, inlining its 58 lognormal_lcdf calls
//     (58 x 121 = 7018 ops), takes 4-11% more time per gradient, and its
//     preparation goes from 34 ms to 54 ms;
//   - epinow2_estimate_secondary has 122 such calls (14762 ops).
// The budget sits between the win and the loss.
constexpr size_t kStdlibCdfInlineBudget = 4096;

bool is_density(const StdlibDensity& d) { return !d.no_propto; }

// A vectorized call runs its terms as a SIMD loop, which needs straight-line
// terms; a _cdf's product does not fit the loop's sum.
bool mir_vec_inline(const StdlibDensity& d) {
  return !d.multiplicative && term_size(d).straight;
}

ValueId emit_mir_density(const StdlibDensity& d, Builder& b, uint32_t fn,
                         const std::vector<ValueId>& args, uint32_t active,
                         bool propto) {
  const bool zero = propto_returns(d, active, propto);
  if (zero && d.order == StdlibDensity::Order::AfterBoth)
    return b.constant(0.0);
  StdlibPartCall call;
  call.funs = d.funs;
  call.args = args;
  call.autodiff = active;
  call.propto = propto;
  for (const StdlibDensity::Check& c : d.checks)
    lower_stdlib_part(b, fn, c.fn, call);
  if (zero) return b.constant(0.0);
  if (!d.support) return lower_stdlib_part(b, fn, d.terms, call);
  const ValueId outside = as_i1(b, lower_stdlib_part(b, fn, *d.support, call));
  return b.if_else(
      outside,
      [&]() -> std::vector<ValueId> {
        return {b.constant(-std::numeric_limits<double>::infinity())};
      },
      [&]() -> std::vector<ValueId> {
        return {lower_stdlib_part(b, fn, d.terms, call)};
      })[0];
}

// A vectorized call (N > 1) as emit_speculative_checked_block_loop's
// checked loop.
void emit_mir_density_vec(const StdlibDensity& d, Builder& b, uint32_t fn,
                          const std::vector<ValueId>& args, int64_t N,
                          uint32_t active, bool propto,
                          uint8_t target_add_flags, uint32_t data_mask) {
  const bool zero = propto_returns(d, active, propto);
  if (zero && d.order == StdlibDensity::Order::AfterBoth) {
    if (g_stdlib_vec_out) *g_stdlib_vec_out = b.constant(0.0);
    return;
  }
  const size_t K = args.size();
  std::vector<bool> is_vec(K);
  uint32_t vec_mask = 0;
  for (size_t k = 0; k < K; ++k) {
    is_vec[k] = len(b.module(), args[k]) > 1;
    if (is_vec[k]) vec_mask |= 1u << k;
  }
  // The arguments of trip iv that `mask` names (all of them for 0); the
  // others stay invalid, which the lowering reads as 0.
  const auto elems = [&, args](Builder& bb, ValueId iv,
                               uint32_t mask) -> StdlibPartCall {
    StdlibPartCall call;
    call.funs = d.funs;
    call.autodiff = active;
    call.propto = propto;
    call.args.resize(K);
    for (size_t k = 0; k < K; ++k) {
      if (mask != 0u && ((mask >> k) & 1u) == 0u) continue;
      if (!is_vec[k]) {
        call.args[k] = args[k];
        continue;
      }
      Type et = Type::scalar(bb.module().type(args[k]).elem);
      et.flags = (uint8_t)(bb.module().type(args[k]).flags & kStaticVar);
      call.args[k] = bb.emit1(OpKind::Extract, 0, {args[k], iv}, et, 0, 0, 0u);
    }
    return call;
  };
  SpeculativeCheckedLoopSpec spec;
  spec.lo = b.constant_i32(0);
  spec.hi = b.constant_i32((int32_t)(N - 1));
  spec.target_add_flags = target_add_flags;
  spec.out_value = g_stdlib_vec_out;
  for (const StdlibDensity::Check& c : d.checks) {
    const bool vec_name = is_vec[(size_t)c.named];
    SpeculativeArgCheck chk;
    chk.is_scalar = (vec_mask & c.args) == 0u;
    chk.is_data = (c.args & ~data_mask) == 0u;
    chk.is_bad = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      lower_stdlib_part(bb, fn, c.fn, elems(bb, iv, c.args));
      return extract_reject_pred_from_emitted(bb, start);
    };
    const auto at = [&, elems, vec_name](Builder& bb, ValueId iv) {
      StdlibPartCall call = elems(bb, iv, c.args);
      if (vec_name)
        call.idx = bb.binary(BinaryOp::IAdd, iv, bb.constant_i32(1));
      lower_stdlib_part(bb, fn, c.fn, call);
    };
    chk.reject_at = at;
    chk.emit_inline_check = [&, at, vec_name](Builder& bb, ValueId iv) {
      const size_t start = bb.module().region(bb.current_region()).ops.size();
      at(bb, iv);
      simplify_emitted_inline_check(bb, start, vec_name);
    };
    spec.checks.push_back(std::move(chk));
  }
  if (!zero && d.support) {
    spec.oos_is_scalar = (vec_mask & d.support_args) == 0u;
    spec.oos_is_data = (d.support_args & ~data_mask) == 0u;
    spec.is_outside_support = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      return as_i1(bb, lower_stdlib_part(bb, fn, *d.support,
                                         elems(bb, iv, d.support_args)));
    };
  }
  if (!zero)
    spec.emit_body = [&, elems](Builder& bb, ValueId iv) -> ValueId {
      return lower_stdlib_part(bb, fn, d.terms, elems(bb, iv, 0u));
    };
  emit_speculative_checked_block_loop(b, spec);
}

// The density of `opcode` that the pass inlines: the stdlib's Stan
// function. density_n_int does not decode it, so that a call that cannot
// inline (a vectorized call of a density off the graduated list) decodes
// nothing: decoding and splitting cost 0.1-0.3 ms per density.
int density_n_int(uint16_t opcode) {
  return std::max(stdlib_density_n_int(opcode), 0);
}
bool density_inline(uint16_t opcode) { return stdlib_density(opcode); }
// Whether `sites` scalar calls of `opcode` in one function inline.
bool density_within_budget(uint16_t opcode, size_t sites) {
  const StdlibDensity* d = stdlib_density(opcode);
  return d == nullptr || is_density(*d) ||
         sites * term_size(*d).ops <= kStdlibCdfInlineBudget;
}
bool density_vec_inline(uint16_t opcode) {
  const StdlibDensity* d = stdlib_density(opcode);
  return d && mir_vec_inline(*d);
}
ValueId emit_density(uint16_t opcode, Builder& b, uint32_t fn,
                     const std::vector<ValueId>& args, uint8_t active,
                     bool propto) {
  return emit_mir_density(*stdlib_density(opcode), b, fn, args, active, propto);
}
bool emit_density_vec(uint16_t opcode, Builder& b, uint32_t fn,
                      const std::vector<ValueId>& args, int64_t N,
                      uint8_t active, bool propto, uint8_t target_add_flags,
                      uint32_t data_mask) {
  const StdlibDensity* d = stdlib_density(opcode);
  if (!d) return false;
  emit_mir_density_vec(*d, b, fn, args, N, active, propto, target_add_flags,
                       data_mask);
  return true;
}
// bernoulli_lpmf's check of theta, for the elementwise calls that
// pass_reroll_densities makes.
void emit_bernoulli_theta_check(Builder& b, uint32_t fn,
                                const std::vector<ValueId>& args, ValueId idx) {
  const StdlibDensity* d = stdlib_density(OP_BERNOULLI_LPMF);
  for (const StdlibDensity::Check& c : d->checks)
    if (c.named == 1) {
      StdlibPartCall call;
      call.funs = d->funs;
      call.args = args;
      call.idx = idx;
      lower_stdlib_part(b, fn, c.fn, call);
    }
}

}  // namespace

bool is_lgamma_discrete_lpmf(uint16_t opcode) {
  switch (opcode) {
    case OP_POISSON_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
    case OP_NEG_BINOMIAL_2_LPMF:
    case OP_NEG_BINOMIAL_2_LOG_LPMF:
      return true;
    default:
      return false;
  }
}

bool stdlib_vec_inline_graduated(uint16_t opcode) {
  switch (opcode) {
    case OP_BERNOULLI_LPMF:
    case OP_BERNOULLI_LOGIT_LPMF:
    case OP_BINOMIAL_LPMF:
    case OP_BINOMIAL_LOGIT_LPMF:
    case OP_POISSON_LPMF:
    case OP_POISSON_LOG_LPMF:
    case OP_NEG_BINOMIAL_2_LPMF:
    case OP_NEG_BINOMIAL_2_LOG_LPMF:
    case OP_BETA_LPDF:
    case OP_CAUCHY_LPDF:
    case OP_LOGNORMAL_LPDF:
    case OP_GAMMA_LPDF:
    case OP_INV_GAMMA_LPDF:
    case OP_NORMAL_LPDF:
    case OP_STD_NORMAL_LPDF:
    case OP_STUDENT_T_LPDF:
      return true;
    default:
      return false;
  }
}

int pass_inline_stdlib_densities(Module& m, uint32_t fn_idx,
                                 const PassOptions& opt, PassStats* stats) {
  const FunctionRole role = m.functions.at(fn_idx).role;
  if (role == FunctionRole::Fwd || role == FunctionRole::Bwd ||
      role == FunctionRole::Jvp || role == FunctionRole::FwdBwd)
    return 0;

  std::vector<uint8_t> act_flags;
  std::vector<uint32_t> use_counts;
  std::vector<OpId> single_user;
  pass_detail_analyze_for_stdlib_inline(m, fn_idx, &act_flags, &use_counts,
                                        &single_user);
  auto is_active = [&](ValueId v) -> bool {
    return v.v < act_flags.size() && act_flags[v.v] != 0;
  };
  const StageMap stage(m, fn_idx);

  // Determine if `op` is a scalar (N == 1) or vectorized (N > 1) stdlib
  // density call eligible for StanLIR inlining. Returns N (> 0) if eligible,
  // or 0 if not eligible.
  auto classify_any = [&](const Op& op, bool allow_vec) -> int64_t {
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward ||
        (op.flags & (kEffect | kKeepUnread)) != 0 || op.n_out != 1 ||
        op.n_regions != 0)
      return 0;
    const Type& out_t = m.type(m.out(op, 0));
    if (out_t.size_class != SizeClass::Static || out_t.size() != 1 ||
        out_t.elem != Elem::F64)
      return 0;
    const KernelSite& site = m.site(op.site_id());
    if (site.stateful || site.make_state != nullptr || site.dyn_lengths != 0 ||
        site.dyn_extent_in >= 0)
      return 0;

    if (site.opcode == OP_RUNTIME_INT_DENSITY &&
        site.forward == &runtime_outcome_fwd && site.udata != nullptr) {
      const auto& call =
          *static_cast<const RuntimeOutcomeCall*>(site.udata.get());
      const int n_int = density_n_int(call.opcode);
      if (n_int <= 0 || call.n_int != n_int ||
          DensityMode::of(call.variant).elementwise || op.n_in < 1)
        return 0;
      const Type& it0 = m.type(m.in(op, 0));
      if (it0.size_class != SizeClass::Static || it0.elem != Elem::F64)
        return 0;
      // For RuntimeOutcomeCall, only support scalar runtime integer slots
      // (either all n_int slots scalar for N == 1, or N > 1 where int args
      // are scalar runtime slots / known constant vectors).
      if ((int)call.slots.size() != n_int || it0.size() != n_int) return 0;
      int64_t N = 1;
      for (int k = 1; k < op.n_in; ++k) {
        const ValueId in_v = m.in(op, k);
        const Type& it = m.type(in_v);
        if (it.size_class != SizeClass::Static || it.elem != Elem::F64)
          return 0;
        const int64_t L = it.size();
        if (L <= 0) return 0;
        if (L > 1) {
          if (N == 1)
            N = L;
          else if (N != L)
            return 0;
        }
        if (is_active(in_v) && ((site.adjoint_mask >> k) & 1u) == 0) return 0;
      }
      if (N == 1) return density_inline(call.opcode) ? 1 : 0;
      if (!allow_vec ||
          (!opt.inline_all_vec_stdlib &&
           !stdlib_vec_inline_graduated(call.opcode)) ||
          !density_vec_inline(call.opcode))
        return 0;
      return N;
    }

    if (DensityMode::of(site.variant).elementwise ||
        stdlib_density_n_int(site.opcode) < 0)
      return 0;

    int64_t N = 1;
    const int n_int = density_n_int(site.opcode);
    if (n_int == 1) {
      const int64_t L = (int64_t)site.idata.size();
      if (L <= 0) return 0;
      if (L > 1) N = L;
    } else if (n_int == 2) {
      IntGroups groups;
      if (!try_int_groups(site.idata.data(), (int64_t)site.idata.size(), 2,
                          &groups))
        return 0;
      for (int g = 0; g < 2; ++g) {
        const int64_t L = groups.group[g].count;
        if (L <= 0) return 0;
        if (L > 1) {
          if (N == 1)
            N = L;
          else if (N != L)
            return 0;
        }
      }
    } else if (n_int > 2) {
      return 0;
    }

    for (int k = 0; k < op.n_in; ++k) {
      const ValueId in_v = m.in(op, k);
      const Type& it = m.type(in_v);
      if (it.size_class != SizeClass::Static || it.elem != Elem::F64) return 0;
      const int64_t L = it.size();
      if (L <= 0) return 0;
      if (L > 1) {
        if (N == 1)
          N = L;
        else if (N != L)
          return 0;
      }
      // Do not inline if the kernel site intentionally suppresses adjoint flow
      // into an active argument: inlined ops propagate adjoints through all
      // active operands.
      if (is_active(in_v) && ((site.adjoint_mask >> k) & 1u) == 0) return 0;
    }
    if (N == 1) return density_inline(site.opcode) ? 1 : 0;
    return allow_vec &&
                   (opt.inline_all_vec_stdlib ||
                    stdlib_vec_inline_graduated(site.opcode)) &&
                   density_vec_inline(site.opcode)
               ? N
               : 0;
  };
  // The density that a call computes.
  auto call_opcode = [&](const Op& op) -> uint16_t {
    const KernelSite& site = m.site(op.site_id());
    if (site.opcode == OP_RUNTIME_INT_DENSITY &&
        site.forward == &runtime_outcome_fwd && site.udata != nullptr)
      return static_cast<const RuntimeOutcomeCall*>(site.udata.get())->opcode;
    return site.opcode;
  };
  // The calls of each density that the function could inline, for the
  // budget (density_within_budget).
  std::unordered_map<uint16_t, size_t> sites;
  walk_region(m, m.functions[fn_idx].body, [&](OpId oi, RegionId) {
    const Op op = m.op(oi);
    if (classify_any(op, opt.inline_vec_stdlib) > 0) ++sites[call_opcode(op)];
  });
  auto classify_call = [&](const Op& op, bool allow_vec) -> int64_t {
    const int64_t N = classify_any(op, allow_vec);
    if (N > 0) {
      const uint16_t opcode = call_opcode(op);
      if (!density_within_budget(opcode, sites[opcode])) return 0;
    }
    return N;
  };

  // Determine if `op` is an elementwise vectorized OP_BERNOULLI_LPMF call
  // (e.g. produced by pass_reroll_densities for Mb_model / Mt_model).
  auto is_elementwise_bernoulli = [&](const Op& op) -> int64_t {
    if (op.kind != OpKind::CallKernel ||
        (KernelCall)op.sub != KernelCall::Forward ||
        (op.flags & (kEffect | kKeepUnread)) != 0 || op.n_out != 1 ||
        op.n_in != 1 || op.n_regions != 0)
      return 0;
    const Type& out_t = m.type(m.out(op, 0));
    if (out_t.size_class != SizeClass::Static || out_t.rank != 1 ||
        out_t.elem != Elem::F64 || out_t.size() <= 1)
      return 0;
    const KernelSite& site = m.site(op.site_id());
    if (site.stateful || site.make_state != nullptr || site.dyn_lengths != 0 ||
        site.dyn_extent_in >= 0 || site.opcode != OP_BERNOULLI_LPMF ||
        !DensityMode::of(site.variant).elementwise)
      return 0;
    const int64_t N = out_t.size();
    if (site.idata.size() != 1 && (int64_t)site.idata.size() != N) return 0;
    const ValueId p_v = m.in(op, 0);
    const Type& pt = m.type(p_v);
    if (pt.size_class != SizeClass::Static || pt.elem != Elem::F64 ||
        (pt.size() != 1 && pt.size() != N))
      return 0;
    if (is_active(p_v) && ((site.adjoint_mask & 1u) == 0)) return 0;
    // Only inline elementwise OP_BERNOULLI_LPMF when every integer outcome
    // y[i] is already verified in {0, 1} at compile/prep time (so y can never
    // reject and lane-first validation reduces identically to checking p in
    // lane order 0..N-1). Also leave mixed-y with broadcast scalar p on the
    // kernel so per-lane weighted pullbacks cancel in reverse lane order, and
    // require N >= 64 for mixed-y vector p to amortize the check loop.
    bool all_zero = true, all_one = true;
    for (int32_t yv : site.idata) {
      if (yv != 0 && yv != 1) return 0;
      if (yv != 0) all_zero = false;
      if (yv != 1) all_one = false;
    }
    if (!all_zero && !all_one) {
      if (pt.size() == 1 || N < 64) return 0;
    }
    return N;
  };

  Builder b(m);
  int n_inlined = 0;
  int n_norm_hoisted = 0;
  std::function<void(RegionId)> rewrite = [&](RegionId r) {
    const vector<OpId> orig_ops = m.region(r).ops;
    // Map CallKernel index -> consumed TargetAdd index in `orig_ops` for
    // vectorized (N > 1) direct-TargetAdd stdlib calls.
    std::unordered_map<size_t, size_t> vec_ta_of;
    std::unordered_set<size_t> consumed_ta;
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      const Op op = m.op(orig_ops[i]);
      if (op.n_regions > 0) continue;
      const int64_t N = classify_call(op, /*allow_vec=*/opt.inline_vec_stdlib);
      if (N <= 1) continue;
      const ValueId old_out = m.out(op, 0);
      if (old_out.v >= use_counts.size() || use_counts[old_out.v] != 1 ||
          old_out.v >= single_user.size() || !single_user[old_out.v].valid())
        continue;
      const OpId ta_oi = single_user[old_out.v];
      const Op ta_op = m.op(ta_oi);
      if (ta_op.kind != OpKind::TargetAdd || ta_op.n_in != 1 ||
          m.in(ta_op, 0) != old_out)
        continue;
      // Find ta_oi in orig_ops after i with no intervening
      // effect/throwing/region op.
      size_t ta_idx = orig_ops.size();
      bool barrier = false;
      for (size_t j = i + 1; j < orig_ops.size(); ++j) {
        if (orig_ops[j] == ta_oi) {
          ta_idx = j;
          break;
        }
        const Op mid = m.op(orig_ops[j]);
        if (mid.n_regions > 0 || op_is_pinned(mid)) {
          barrier = true;
          break;
        }
      }
      if (!barrier && ta_idx < orig_ops.size()) {
        vec_ta_of.emplace(i, ta_idx);
        consumed_ta.insert(ta_idx);
      }
    }

    m.region(r).ops.clear();
    for (size_t i = 0; i < orig_ops.size(); ++i) {
      if (consumed_ta.count(i)) continue;
      const OpId oi = orig_ops[i];
      const Op op = m.op(oi);
      if (op.n_regions > 0) {
        for (int k = 0; k < op.n_regions; ++k) rewrite(op.region_id(k));
        m.region(r).ops.push_back(oi);
        continue;
      }
      const int64_t elem_bern_N =
          opt.inline_vec_stdlib ? is_elementwise_bernoulli(op) : 0;
      if (elem_bern_N > 1) {
        const KernelSite site = m.site(op.site_id());
        const ValueId p_v = m.in(op, 0);
        const ValueId old_out = m.out(op, 0);
        const DensityMode mode = DensityMode::of(site.variant);
        const uint8_t full_active = (uint8_t)(mode.active << 1);
        b.set_region(r);
        // Every y[i] is pre-verified in {0, 1}, so lane-first validation
        // reduces identically to checking p in lane order 0..N-1 with scalar
        // diagnostic shape (idx = 0, matching the rerolled scalar kernel).
        {
          const bool p_is_vec = len(m, p_v) > 1;
          const ValueId dummy_y = b.constant_i32(0);
          auto p_elem_at = [&](Builder& bb, ValueId iv) -> ValueId {
            if (!p_is_vec) return p_v;
            Type et = Type::scalar(Elem::F64);
            et.flags = (uint8_t)(m.type(p_v).flags & kStaticVar);
            return bb.emit1(OpKind::Extract, 0, {p_v, iv}, et, 0, 0, 0u);
          };
          SpeculativeCheckedLoopSpec cspec;
          cspec.lo = b.constant_i32(0);
          cspec.hi = b.constant_i32((int32_t)(elem_bern_N - 1));
          SpeculativeArgCheck pchk;
          pchk.is_scalar = !p_is_vec;
          pchk.is_data = stage.of(p_v).kind != Stage::Gradient;
          pchk.is_bad = [&](Builder& bb, ValueId iv) -> ValueId {
            const size_t start =
                bb.module().region(bb.current_region()).ops.size();
            emit_bernoulli_theta_check(bb, fn_idx, {dummy_y, p_elem_at(bb, iv)},
                                       bb.constant_i32(0));
            return extract_reject_pred_from_emitted(bb, start);
          };
          pchk.reject_at = [&](Builder& bb, ValueId iv) {
            emit_bernoulli_theta_check(bb, fn_idx, {dummy_y, p_elem_at(bb, iv)},
                                       bb.constant_i32(0));
          };
          pchk.emit_inline_check = [&](Builder& bb, ValueId iv) {
            const size_t start =
                bb.module().region(bb.current_region()).ops.size();
            emit_bernoulli_theta_check(bb, fn_idx, {dummy_y, p_elem_at(bb, iv)},
                                       bb.constant_i32(0));
            simplify_emitted_inline_check(bb, start, /*vec_name=*/false);
          };
          cspec.checks.push_back(std::move(pchk));
          emit_speculative_checked_block_loop(b, cspec);
        }
        const bool keep = !mode.propto || (full_active & 0x3u) != 0;
        const uint8_t var_flag = (uint8_t)(m.type(p_v).flags & kStaticVar);
        Type vec_f64 = Type::vec((int32_t)elem_bern_N, Elem::F64);
        vec_f64.flags = var_flag;
        ValueId res{};
        if (!keep) {
          res = b.emit1(OpKind::Broadcast, 0, {b.constant(0.0)},
                        Type::vec((int32_t)elem_bern_N, Elem::F64));
        } else {
          bool all_zero = true;
          bool all_one = true;
          for (int32_t yv : site.idata) {
            if (yv != 0) all_zero = false;
            if (yv != 1) all_one = false;
          }
          const ValueId p_vec =
              len(m, p_v) == 1 ? b.emit1(OpKind::Broadcast, 0, {p_v}, vec_f64)
                               : p_v;
          if (all_zero) {
            res = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {p_vec},
                          vec_f64);
          } else if (all_one) {
            res = b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {p_vec},
                          vec_f64);
          } else {
            const uint32_t at = (uint32_t)m.pool.size();
            m.pool.reserve(m.pool.size() + (size_t)elem_bern_N);
            for (int64_t k = 0; k < elem_bern_N; ++k) {
              const int32_t yv = site.idata.size() == 1 ? site.idata[0]
                                                        : site.idata[(size_t)k];
              m.pool.push_back(yv == 1 ? 1.0 : 0.0);
            }
            Type mask_t = Type::vec((int32_t)elem_bern_N, Elem::I1);
            mask_t.flags = kData;
            const ValueId y_is_1 = b.emit1(OpKind::Const, 0, {}, mask_t, at);
            const ValueId v1 = b.emit1(
                OpKind::Select, 0, {y_is_1, p_vec, b.constant(1.0)}, vec_f64);
            const ValueId v0 = b.emit1(
                OpKind::Select, 0, {y_is_1, b.constant(0.0), p_vec}, vec_f64);
            const ValueId l1 =
                b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log, {v1}, vec_f64);
            const ValueId l0 =
                b.emit1(OpKind::Unary, (uint16_t)UnaryOp::Log1m, {v0}, vec_f64);
            res = b.emit1(OpKind::Select, 0, {y_is_1, l1, l0}, vec_f64);
          }
        }
        b.emit(OpKind::Copy, 0, {res}, {old_out});
        ++n_inlined;
        continue;
      }
      const auto vit = vec_ta_of.find(i);
      const bool is_vec_ta = vit != vec_ta_of.end();
      const int64_t N = classify_call(op, /*allow_vec=*/opt.inline_vec_stdlib);
      if (N > 0) {
        const KernelSite site = m.site(op.site_id());
        const vector<ValueId> ins = ins_of(m, op);
        const ValueId old_out = m.out(op, 0);
        b.set_region(r);
        uint16_t opcode = site.opcode;
        DensityMode mode = DensityMode::of(site.variant);
        vector<ValueId> full_args;
        uint8_t full_active = mode.active;
        uint32_t data_mask = 0u;
        if (site.opcode == OP_RUNTIME_INT_DENSITY &&
            site.forward == &runtime_outcome_fwd && site.udata != nullptr) {
          const auto& call =
              *static_cast<const RuntimeOutcomeCall*>(site.udata.get());
          opcode = call.opcode;
          mode = DensityMode::of(call.variant);
          full_active = (uint8_t)(mode.active << call.n_int);
          const bool int_is_data = stage.of(ins[0]).kind != Stage::Gradient;
          if (call.n_int == 1) {
            full_args.push_back(b.cast(CastOp::ToI32, ins[0]));
            if (int_is_data) data_mask |= 1u;
          } else {
            for (int j = 0; j < call.n_int; ++j) {
              const ValueId elem =
                  b.emit1(OpKind::Extract, 0, {ins[0], b.constant_i32(j)},
                          Type::scalar(Elem::F64));
              full_args.push_back(b.cast(CastOp::ToI32, elem));
              if (int_is_data) data_mask |= 1u << j;
            }
          }
          for (size_t k = 1; k < ins.size(); ++k) {
            if (stage.of(ins[k]).kind != Stage::Gradient)
              data_mask |= 1u << (call.n_int + (int)(k - 1));
            full_args.push_back(ins[k]);
          }
        } else {
          const int n_int = density_n_int(site.opcode);
          full_active = (uint8_t)(mode.active << n_int);
          if (n_int == 1) {
            if (site.idata.size() == 1) {
              full_args.push_back(b.constant_i32(site.idata[0]));
            } else {
              full_args.push_back(b.constant_ivec(site.idata));
            }
            data_mask |= 1u;
          } else if (n_int == 2) {
            const IntGroups groups =
                int_groups(site.idata.data(), (int64_t)site.idata.size(), 2);
            for (int g = 0; g < 2; ++g) {
              if (groups.group[g].count == 1) {
                full_args.push_back(b.constant_i32(groups.group[g].values[0]));
              } else {
                std::vector<int32_t> vals(
                    groups.group[g].values,
                    groups.group[g].values + groups.group[g].count);
                full_args.push_back(b.constant_ivec(vals));
              }
              data_mask |= 1u << g;
            }
          }
          for (size_t k = 0; k < ins.size(); ++k) {
            if (stage.of(ins[k]).kind != Stage::Gradient)
              data_mask |= 1u << (n_int + (int)k);
            full_args.push_back(ins[k]);
          }
        }
        if (N == 1) {
          const ValueId res = emit_density(opcode, b, fn_idx, full_args,
                                           full_active, mode.propto);
          if (res.valid()) {
            b.emit(OpKind::Copy, 0, {res}, {old_out});
            ++n_inlined;
            continue;
          }
        } else if (is_vec_ta) {
          const Op ta_op = m.op(orig_ops[vit->second]);
          const uint8_t ta_flags =
              (uint8_t)((ta_op.flags & ~kEffect) | kCompensated);
          ScopedStdlibVecOut guard(nullptr);
          if (emit_density_vec(opcode, b, fn_idx, full_args, N, full_active,
                               mode.propto, ta_flags, data_mask)) {
            ++n_inlined;
            continue;
          }
        } else if (opt.inline_all_vec_stdlib ||
                   !is_lgamma_discrete_lpmf(opcode)) {
          ValueId res{};
          ScopedStdlibVecOut guard(&res);
          if (emit_density_vec(opcode, b, fn_idx, full_args, N, full_active,
                               mode.propto, 0u, data_mask) &&
              res.valid()) {
            b.emit(OpKind::Copy, 0, {res}, {old_out});
            ++n_inlined;
            continue;
          }
        }
      } else if (op.kind == OpKind::CallKernel &&
                 (KernelCall)op.sub == KernelCall::Forward &&
                 (op.flags & (kEffect | kKeepUnread)) == 0 && op.n_out == 1 &&
                 op.n_regions == 0) {
        // Hoist compile-time constant integer normalizing terms (lchoose /
        // -lgamma(y+1)) out of elementwise !propto discrete LPMF calls into a
        // Const vector + propto CallKernel + Add, avoiding redundant per-eval
        // lgamma calls without any runtime cache sidecar.
        const KernelSite site = m.site(op.site_id());
        const DensityMode mode = DensityMode::of(site.variant);
        const ValueId old_out = m.out(op, 0);
        const Type out_t = m.type(old_out);
        if (mode.elementwise && !mode.propto && mode.active != 0 &&
            !site.stateful && site.make_state == nullptr &&
            site.dyn_lengths == 0 && site.dyn_extent_in < 0 &&
            out_t.size_class == SizeClass::Static && out_t.elem == Elem::F64 &&
            out_t.size() > 1 &&
            (site.opcode == OP_BINOMIAL_LOGIT_LPMF ||
             site.opcode == OP_BINOMIAL_LPMF ||
             site.opcode == OP_POISSON_LPMF ||
             site.opcode == OP_POISSON_LOG_LPMF)) {
          const int64_t len = out_t.size();
          std::vector<double> c((size_t)len, 0.0);
          bool ok = true;
          bool all_zero = true;
          if (site.opcode == OP_BINOMIAL_LOGIT_LPMF ||
              site.opcode == OP_BINOMIAL_LPMF) {
            IntGroups groups;
            if (!try_int_groups(site.idata.data(), (int64_t)site.idata.size(),
                                2, &groups)) {
              ok = false;
            } else {
              const auto& g0 = groups.group[0];
              const auto& g1 = groups.group[1];
              if ((g0.count != 1 && g0.count != len) ||
                  (g1.count != 1 && g1.count != len)) {
                ok = false;
              } else {
                for (int64_t k = 0; k < len; ++k) {
                  const int32_t nv = g0.values[g0.count == 1 ? 0 : k];
                  const int32_t Nv = g1.values[g1.count == 1 ? 0 : k];
                  if (Nv < 0 || nv < 0 || nv > Nv || Nv > 1000000) {
                    ok = false;
                    break;
                  }
                  if (nv > 0 && nv < Nv) {
                    c[(size_t)k] = stanli::binomial_coefficient_log_f64(
                        (double)Nv, (double)nv);
                    all_zero = false;
                  }
                }
              }
            }
          } else {
            const int64_t ilen = (int64_t)site.idata.size();
            if (ilen != 1 && ilen != len) {
              ok = false;
            } else {
              for (int64_t k = 0; k < len; ++k) {
                const int32_t yv = site.idata[ilen == 1 ? 0 : (size_t)k];
                if (yv < 0 || yv > 1000000) {
                  ok = false;
                  break;
                }
                if (yv > 1) {
                  c[(size_t)k] = -std::lgamma((double)yv + 1.0);
                  all_zero = false;
                }
              }
            }
          }
          if (ok) {
            b.set_region(r);
            KernelSite psite = site;
            psite.variant = DensityMode{mode.active, true, true}.byte();
            const uint32_t psid = b.add_site(std::move(psite));
            const vector<ValueId> ins = ins_of(m, op);
            if (all_zero) {
              b.emit(OpKind::CallKernel, (uint16_t)KernelCall::Forward, ins,
                     {old_out}, psid, op.law, op.flags);
            } else {
              const ValueId lp_p =
                  b.emit1(OpKind::CallKernel, (uint16_t)KernelCall::Forward,
                          ins, out_t, psid, op.law, op.flags);
              const ValueId c_val = b.constant_vec(c);
              b.emit(OpKind::Binary, (uint16_t)BinaryOp::Add, {c_val, lp_p},
                     {old_out});
            }
            ++n_norm_hoisted;
            continue;
          }
        }
      }
      m.region(r).ops.push_back(oi);
    }
  };
  rewrite(m.functions[fn_idx].body);

  if (n_inlined == 0 && n_norm_hoisted == 0) return 0;

  PassStats local;
  PassStats* st = stats ? stats : &local;
  st->stdlib_inlined += n_inlined;
  for (int round = 0; round < 2; ++round) {
    st->branches_folded += pass_detail_ifs_to_selects(m, fn_idx);
    if (opt.const_fold || opt.licm)
      pass_const_fold_and_licm(m, fn_idx, opt, st);
    if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
    if (opt.cse) pass_cse(m, fn_idx, opt, st);
  }
  if (opt.dce) pass_dce_and_cleanup(m, fn_idx, st);
  if (pass_detail_hoist_check_loops_to_leaf_guards(m, fn_idx, st) > 0 &&
      opt.dce)
    pass_dce_and_cleanup(m, fn_idx, st);
  pass_detail_mark_block_loops(m, fn_idx);
  assert_function_valid(m, FuncId{fn_idx}, IrStage::High,
                        "inline_stdlib_densities");
  return n_inlined;
}

void emit_speculative_checked_block_loop(
    Builder& b, const SpeculativeCheckedLoopSpec& spec) {
  auto const_i1 = [&](bool v) -> ValueId {
    const uint32_t at = (uint32_t)b.module().pool.size();
    b.module().pool.push_back(v ? 1.0 : 0.0);
    Type t = Type::scalar(Elem::I1);
    t.flags = kData;
    return b.emit1(OpKind::Const, 0, {}, t, at);
  };
  auto to_i1 = [&](ValueId v) -> ValueId {
    if (b.module().type(v).elem == Elem::I1) return v;
    return b.cast(CastOp::ToI1, v);
  };

  auto mark_if_block_ok = [&](OpId loop_oi) {
    if (!jit_compiled_in()) return;
    const Op loop = b.module().op(loop_oi);
    bool block_ok = loop.kind == OpKind::For && loop.n_out == 0 &&
                    loop.n_regions == 1 &&
                    b.module().region(loop, 0).args.size() == 1;
    if (block_ok) {
      walk_region(b.module(), loop.region_id(0), [&](OpId oi, RegionId) {
        const Op op = b.module().op(oi);
        if (is_loop(op.kind) || op.kind == OpKind::Print ||
            op.kind == OpKind::Rng || op.kind == OpKind::FatalError ||
            (op.kind == OpKind::CallKernel && stateful_kernel(b.module(), op)))
          block_ok = false;
        for (int k = 0; k < op.n_out; ++k)
          block_ok = block_ok && len(b.module(), b.module().out(op, k)) == 1;
      });
    }
    if (block_ok) b.module().or_op_law(loop_oi, kForBlock);
  };

  // Loop 2:
  //  - Direct TargetAdd mode (`spec.out_value == nullptr`): n_out == 0
  //    kForBlock / kForChunkReduce eligible loop emitting TargetAdd directly.
  //  - Value-returning mode (`spec.out_value != nullptr`): n_out == 2
  //    compensated Knuth TwoSum accumulator For(lo, hi, {0.0, 0.0}) loop
  //    yielding {s, comp + Select(|s| < +inf, e, 0.0)}, returning
  //    final_sum + final_comp.
  // Activity propagates naturally via compute_activity (never set kStaticVar
  // on a Const value).
  auto emit_body_loop = [&]() {
    if (spec.out_value != nullptr) {
      if (!spec.emit_body) {
        *spec.out_value = b.constant(0.0);
        return;
      }
      ValueId sum_carried{};
      ValueId comp_carried{};
      ValueId yielded_s{};
      std::vector<ValueId> outs = b.for_loop(
          spec.lo, spec.hi, {b.constant(0.0), b.constant(0.0)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            sum_carried = carried[0];
            comp_carried = carried[1];
            const ValueId term = spec.emit_body(b, iv);
            const auto [ns, nc] =
                pass_detail_emit_twosum_step(b, carried[0], carried[1], term);
            yielded_s = ns;
            return {ns, nc};
          });
      const uint8_t var_flag =
          (uint8_t)(b.module().type(yielded_s).flags & kStaticVar);
      b.module().types[sum_carried.v].flags = var_flag;
      b.module().types[comp_carried.v].flags = var_flag;
      b.module().types[outs[0].v].flags = var_flag;
      b.module().types[outs[1].v].flags = var_flag;
      *spec.out_value = b.binary(BinaryOp::Add, outs[0], outs[1]);
      return;
    }
    if (!spec.emit_body) return;
    b.for_loop(
        spec.lo, spec.hi, {},
        [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
          const ValueId term = spec.emit_body(b, iv);
          b.emit(OpKind::TargetAdd, 0, {term}, {}, 0, 0,
                 (uint8_t)(kEffect | spec.target_add_flags));
          return {};
        });
    mark_if_block_ok(b.module().region(b.current_region()).ops.back());
  };

  const bool has_checks = !spec.checks.empty();
  const bool has_oos = static_cast<bool>(spec.is_outside_support);
  if (!has_checks && !has_oos) {
    emit_body_loop();
    return;
  }

  // Emit argument checks in exact Stan argument order (arg0[lo..hi], then
  // arg1[lo..hi], ...) BEFORE any_oos and BEFORE Loop 2 (so frame.lp is 100%
  // untouched on reject, and any_bad always rejects before any_oos returns
  // -inf):
  //  - scalar checks: O(1) inline If(bad) { Reject }.
  //  - pure-Data vector checks: dedicated pure-Data For(lo, hi) Or-reduction
  //    folded to Const(false) at prep time by LoopDataHoistAndSpec (0 runtime
  //    cost); on invalid data, cold reject loop throws exact Stan error.
  //  - runtime vector checks: n_out == 0 kForBlock SIMD check loop with
  //    is_reject_only If(bad_i) { Reject } lowered as register-fused F64X2 SIMD
  //    with exact lane-order replay on failure.
  for (const auto& chk : spec.checks) {
    if (chk.is_scalar) {
      if (chk.emit_inline_check) {
        chk.emit_inline_check(b, spec.lo);
      } else {
        const ValueId bad_k = to_i1(chk.is_bad(b, spec.lo));
        b.if_else(
            bad_k,
            [&]() -> std::vector<ValueId> {
              chk.reject_at(b, spec.lo);
              return {};
            },
            [&]() -> std::vector<ValueId> { return {}; });
      }
    } else if (chk.is_data) {
      std::vector<ValueId> douts = b.for_loop(
          spec.lo, spec.hi, {const_i1(false)},
          [&](ValueId iv,
              const std::vector<ValueId>& carried) -> std::vector<ValueId> {
            return {
                b.binary(BinaryOp::Or, carried[0], to_i1(chk.is_bad(b, iv)))};
          });
      b.if_else(
          douts[0],
          [&]() -> std::vector<ValueId> {
            b.for_loop(
                spec.lo, spec.hi, {},
                [&](ValueId iv,
                    const std::vector<ValueId>&) -> std::vector<ValueId> {
                  const ValueId bad_k = to_i1(chk.is_bad(b, iv));
                  b.if_else(
                      bad_k,
                      [&]() -> std::vector<ValueId> {
                        chk.reject_at(b, iv);
                        return {};
                      },
                      [&]() -> std::vector<ValueId> { return {}; });
                  return {};
                });
            return {};
          },
          [&]() -> std::vector<ValueId> { return {}; });
    } else {
      b.for_loop(
          spec.lo, spec.hi, {},
          [&](ValueId iv, const std::vector<ValueId>&) -> std::vector<ValueId> {
            if (chk.emit_inline_check) {
              chk.emit_inline_check(b, iv);
            } else {
              const ValueId bad_i = to_i1(chk.is_bad(b, iv));
              b.if_else(
                  bad_i,
                  [&]() -> std::vector<ValueId> {
                    chk.reject_at(b, iv);
                    return {};
                  },
                  [&]() -> std::vector<ValueId> { return {}; });
              // Hoist pure integer operand setup (e.g. lane1 = iv + 1) out of
              // the Reject arm so the If arm is 100% is_reject_only for SIMD.
              Module& m = b.module();
              const RegionId body_r = b.current_region();
              const OpId if_oi = m.region(body_r).ops.back();
              const Op if_op = m.op(if_oi);
              if (if_op.kind == OpKind::If && if_op.n_out == 0 &&
                  if_op.n_regions == 2) {
                const RegionId rt = if_op.region_id(0);
                std::vector<OpId> hoisted;
                std::vector<OpId> kept;
                bool can_hoist = true;
                for (OpId oi : m.region(rt).ops) {
                  const Op op = m.op(oi);
                  if (op.kind == OpKind::Reject || op.kind == OpKind::Yield) {
                    kept.push_back(oi);
                  } else if (op.kind == OpKind::Const ||
                             (op.kind == OpKind::Binary && !op_is_pinned(op) &&
                              ((BinaryOp)op.sub == BinaryOp::IAdd ||
                               (BinaryOp)op.sub == BinaryOp::ISub ||
                               (BinaryOp)op.sub == BinaryOp::IMul))) {
                    hoisted.push_back(oi);
                  } else {
                    can_hoist = false;
                    break;
                  }
                }
                if (can_hoist && !hoisted.empty()) {
                  auto& bops = m.region(body_r).ops;
                  bops.pop_back();
                  for (OpId hoi : hoisted) bops.push_back(hoi);
                  bops.push_back(if_oi);
                  m.region(rt).ops = std::move(kept);
                }
              }
            }
            return {};
          });
      mark_if_block_ok(b.module().region(b.current_region()).ops.back());
    }
  }

  if (!has_oos) {
    emit_body_loop();
    return;
  }

  ValueId any_oos{};
  if (spec.oos_is_scalar) {
    any_oos = to_i1(spec.is_outside_support(b, spec.lo));
  } else {
    std::vector<ValueId> douts = b.for_loop(
        spec.lo, spec.hi, {const_i1(false)},
        [&](ValueId iv,
            const std::vector<ValueId>& carried) -> std::vector<ValueId> {
          return {b.binary(BinaryOp::Or, carried[0],
                           to_i1(spec.is_outside_support(b, iv)))};
        });
    any_oos = douts[0];
  }

  // On any_oos, Loop 2 NEVER executes in forward OR backward (split or joint),
  // so singular lanes (e.g. log(0) -> 0/0) never receive a reverse sweep:
  // density adjoints stay exact 0.0 while other target contributions (priors)
  // preserve their gradients.
  if (spec.out_value != nullptr) {
    std::vector<ValueId> res = b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          return {b.constant(-std::numeric_limits<double>::infinity())};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {*spec.out_value};
        });
    *spec.out_value = res[0];
  } else {
    b.if_else(
        any_oos,
        [&]() -> std::vector<ValueId> {
          b.target_add(b.constant(-std::numeric_limits<double>::infinity()));
          return {};
        },
        [&]() -> std::vector<ValueId> {
          emit_body_loop();
          return {};
        });
  }
}

}  // namespace ir
}  // namespace stanli
