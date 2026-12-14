// Differential verification fuzzer for StanLIR.
//
// Generates small, valid random StanLIR programs covering:
//   - Scalar & vector arithmetic, transcendentals, broadcasting,
//   Gather/Extract/
//     Insert, Reduce::Sum / LogSumExp, and small-integer Pow;
//   - Counted & nested For loops (including n_out == 0 kForBlock loops, carried
//     accumulators, loop-invariant subexpressions, target-term folding, and
//     producer-to-loop elementwise fusion);
//   - Conditional guards (Cmp, If, Select, Reject) and data-partitioned loops;
//   - Scalar & vectorized stdlib density CallKernels (normal, std_normal,
//     exponential, gamma, inv_gamma, beta, lognormal, cauchy, student_t,
//     weibull, bernoulli, bernoulli_logit, binomial, binomial_logit,
//     poisson_log; propto=true/false, mixed active masks).
//
// For each generated program, checks:
//   1. verify_module at High (before & after passes), PostAD, and Core stages.
//   2. Unoptimized vs Optimized StanLIR (full pass pipeline: loop_data_tables,
//      loop_data_hoist_and_spec, reroll_densities, run_stanlir_passes,
//      fold_loop_target_terms, sum_density_runs, fuse_run_dots,
//      inline_stdlib_densities, partition_data_select_loops,
//      fuse_elementwise_into_loops, precompute_lpmf_norms,
//      hoist_unary_past_gather, lower_pow_int), in both separate (Fwd/Bwd) and
//      joint (FwdBwd) AD modes.
//   3. Interpreter vs Cranelift JIT bit-exact parity (same_bits on lp and every
//      grad[i], NaN class parity, signed-zero / ±Inf / throw parity) on both
//      unoptimized and optimized modules.
//   4. Reverse AD vs central finite differences on smooth interior points.
//   5. Special & boundary evaluation points: 0.0, -0.0, NaN, +Inf, -Inf,
//      extreme tails (±40, 1e-12, 1e12), and domain-rejection inputs.
//
// Default mode is a fast deterministic CI smoke run (--seed 42 --cases 80).
// Deep local fuzzing:
//   test_stanlir_fuzzer --seed 12345 --cases 1000 --max-ops 32
// Reproducer replay:
//   test_stanlir_fuzzer --seed S --case K --verbose

#include "expect.hpp"

#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_passes.hpp>
#include <stanli/stanlir_verify.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

// Declared in stanlir_passes.cpp; run_model_passes calls it last.
namespace stanli::ir {
int pass_gather_kernels(Module& m, uint32_t fn_idx);
}  // namespace stanli::ir

namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

// Portable, deterministic PRNG (SplitMix64) so generated cases are identical
// across platforms and standard libraries.
struct Rng {
  uint64_t state = 0;

  explicit Rng(uint64_t seed) : state(seed) {}

  uint64_t next_u64() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  int64_t uniform_int(int64_t lo, int64_t hi) {
    if (lo >= hi) return lo;
    const uint64_t span = static_cast<uint64_t>(hi - lo) + 1ULL;
    return lo + static_cast<int64_t>(next_u64() % span);
  }

  bool coin(double p = 0.5) { return uniform_real(0.0, 1.0) < p; }

  double uniform_real(double lo, double hi) {
    // 53-bit uniform in [0, 1).
    const double u =
        static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
  }

  template <typename T>
  const T& pick(const std::vector<T>& v) {
    return v[static_cast<size_t>(
        uniform_int(0, static_cast<int64_t>(v.size()) - 1))];
  }
};

uint64_t bits_u64(double x) {
  uint64_t b = 0;
  std::memcpy(&b, &x, sizeof(b));
  return b;
}

bool same_bits_or_both_nan(double a, double b) {
  return same_bits(a, b) || (std::isnan(a) && std::isnan(b));
}

// Human-readable IR listing for failure reproducers.
void dump_region(const Module& m, RegionId r, int depth, std::string& out) {
  for (OpId oi : m.region(r).ops) {
    const ir::Op op = m.op(oi);
    out += std::string(static_cast<size_t>(depth) * 2, ' ') + "op" +
           std::to_string(oi.v) +
           " kind=" + std::to_string(static_cast<int>(op.kind)) +
           " sub=" + std::to_string(op.sub) + " law=" + std::to_string(op.law) +
           " flags=" + std::to_string(op.flags) +
           " aux=" + std::to_string(op.aux) + " in:";
    for (int k = 0; k < op.n_in; ++k)
      out += " v" + std::to_string(m.in(op, k).v);
    out += " out:";
    for (int k = 0; k < op.n_out; ++k)
      out += " v" + std::to_string(m.out(op, k).v);
    out += "\n";
    for (int k = 0; k < op.n_regions; ++k) {
      const Region& reg = m.region(op, k);
      out +=
          std::string(static_cast<size_t>(depth) * 2 + 2, ' ') + "region args:";
      for (ValueId a : reg.args) out += " v" + std::to_string(a.v);
      out += "\n";
      dump_region(m, op.region_id(k), depth + 2, out);
    }
  }
}

struct GeneratedCase {
  Module m;
  uint32_t fn = kNone;
  std::string archetype;
  int64_t n_params = 0;
  // Recommended smooth interior box [lo[k], hi[k]] for each scalar parameter
  // element so smooth interior points stay inside density / transcendental
  // domains and away from singularities.
  std::vector<double> smooth_lo;
  std::vector<double> smooth_hi;
  std::vector<uint8_t> param_active;
  bool use_joint_ad = false;
  // Relative tolerance for unopt vs opt agreement (tight by default).
  double opt_rtol = 1e-9;
};

enum class ThrowKind : uint8_t {
  None,
  Domain,
  Internal,
};

ThrowKind classify_exception(const std::exception& e) {
  if (dynamic_cast<const std::domain_error*>(&e) != nullptr)
    return ThrowKind::Domain;
  return ThrowKind::Internal;
}

const char* throw_kind_name(ThrowKind k) {
  switch (k) {
    case ThrowKind::None:
      return "none";
    case ThrowKind::Domain:
      return "domain_error";
    case ThrowKind::Internal:
      return "internal_error";
  }
  return "?";
}

struct EvalOutcome {
  bool threw = false;
  ThrowKind throw_kind = ThrowKind::None;
  std::string error;
  double lp = 0.0;
  std::vector<double> grad;
  bool threw_double = false;
  ThrowKind throw_kind_double = ThrowKind::None;
  std::string error_double;
  double lp_double = 0.0;
};

struct CompiledProgram {
  std::unique_ptr<Module> m;
  AdResult ad;
  std::unique_ptr<InterpRunner> interp;
  std::unique_ptr<InterpRunner> jit_runner;
  std::shared_ptr<const JitRunner> jit_code;
  bool jit_compiled = false;
  bool joint = false;
  std::string jit_fallback;
};

struct FuzzConfig {
  uint64_t seed = 42;
  int cases = 80;
  int single_case = -1;
  int max_ops = 24;
  bool verbose = false;
  bool enable_jit = true;
};

struct FuzzStats {
  int cases_run = 0;
  int cases_failed = 0;
  int64_t total_evals = 0;
  int64_t smooth_evals = 0;
  int64_t boundary_evals = 0;
  int64_t fd_checks = 0;
  int64_t fd_components_checked = 0;
  int64_t jit_compiles = 0;
  int64_t jit_fallbacks = 0;
  int64_t jit_native_runs = 0;
  int64_t unopt_throws = 0;
  int64_t stdlib_inlined = 0;
  int64_t loops_partitioned = 0;
  int64_t loops_fused = 0;
  int64_t target_terms_folded = 0;
  int64_t pow_int_lowered = 0;
  int64_t unary_hoisted = 0;
  int64_t gather_kernels = 0;
  int64_t joint_ad_cases = 0;
};

// ---------------------------------------------------------------------------
// Optimization pipeline mirroring run_model_passes (stanlir_lower_mir.cpp)

void run_full_optimization_pipeline(Module& m, uint32_t fn, FuzzStats& stats,
                                    bool verbose) {
  PassOptions opt;
  int64_t hoist_table_bytes = 0;
  int64_t hoist_eval_ops = 0;

  pass_loop_data_tables(m, fn, opt);
  if (pass_loop_data_hoist_and_spec(m, fn, opt, nullptr, &hoist_table_bytes,
                                    &hoist_eval_ops) > 0) {
    pass_loop_data_tables(m, fn, opt);
  }
  pass_reroll_densities(m, fn);
  run_stanlir_passes(m, fn, opt);

  const int n_fold1 =
      pass_fold_loop_target_terms(m, fn, opt, nullptr, &hoist_eval_ops);
  stats.target_terms_folded += n_fold1;
  pass_sum_density_runs(m, fn);
  pass_fuse_run_dots(m, fn, true);

  const int n_inlined = pass_inline_stdlib_densities(m, fn, opt);
  stats.stdlib_inlined += n_inlined;
  int n_part = 0;
  if (n_inlined > 0) {
    pass_loop_data_hoist_and_spec(m, fn, opt, nullptr, &hoist_table_bytes,
                                  &hoist_eval_ops);
    pass_const_fold_and_licm(m, fn, opt);
    pass_dce_and_cleanup(m, fn);
    n_part = pass_partition_data_select_loops(m, fn, opt);
    stats.loops_partitioned += n_part;
    if (n_part > 0) {
      pass_cse(m, fn, opt);
      pass_dce_and_cleanup(m, fn);
    }
  }
  const int n_fused = pass_fuse_elementwise_into_loops(m, fn, opt);
  stats.loops_fused += n_fused;
  if (n_fused > 0) {
    pass_const_fold_and_licm(m, fn, opt);
    pass_cse(m, fn, opt);
    pass_dce_and_cleanup(m, fn);
  }
  if (n_inlined > 0 || n_fused > 0) {
    const int n_fold2 =
        pass_fold_loop_target_terms(m, fn, opt, nullptr, &hoist_eval_ops);
    stats.target_terms_folded += n_fold2;
    if (n_fold2 > 0) pass_dce_and_cleanup(m, fn);
  }
  if (pass_guard_inv_target_loops(m, fn) > 0) {
    pass_dce_and_cleanup(m, fn);
  }
  const int n_hoist = pass_hoist_unary_past_gather(m, fn);
  stats.unary_hoisted += n_hoist;
  const int n_pow = pass_lower_pow_int(m, fn);
  stats.pow_int_lowered += n_pow;
  if (n_pow > 0) pass_dce_and_cleanup(m, fn);
  const int n_gather = pass_gather_kernels(m, fn);
  stats.gather_kernels += n_gather;

  if (verbose) {
    std::printf(
        "  passes: inlined=%d part=%d fused=%d fold=%d hoist=%d pow=%d "
        "gather=%d\n",
        n_inlined, n_part, n_fused, n_fold1, n_hoist, n_pow, n_gather);
  }
}

// ---------------------------------------------------------------------------
// Compilation & Evaluation helpers

bool verify_or_report(const Module& m, IrStage stage, const char* context,
                      std::string& err_out) {
  VerifyError verr;
  if (!verify_module(m, stage, &verr, context)) {
    err_out = std::string(context) + " (" + ir_stage_name(stage) +
              "): " + verr.message + " [fn=" + std::to_string(verr.func.v) +
              " region=" + std::to_string(verr.region.v) +
              " op=" + std::to_string(verr.op.v) + "]";
    return false;
  }
  return true;
}

std::unique_ptr<CompiledProgram> compile_module(const Module& src, uint32_t fn,
                                                bool joint_ad, bool enable_jit,
                                                const char* tag,
                                                std::string& err_out,
                                                FuzzStats& stats) {
  auto cp = std::make_unique<CompiledProgram>();
  cp->m = std::make_unique<Module>(src);
  cp->joint = joint_ad;

  if (!verify_or_report(*cp->m, IrStage::High, tag, err_out)) return nullptr;

  AdOptions ad_opt;
  ad_opt.joint = joint_ad;
  cp->ad = build_reverse_ad(*cp->m, fn, ad_opt);

  const std::string post_ad_tag = std::string(tag) + ":post_ad";
  if (!verify_or_report(*cp->m, IrStage::PostAD, post_ad_tag.c_str(), err_out))
    return nullptr;

  lower_to_core(*cp->m);

  const std::string core_tag = std::string(tag) + ":core";
  if (!verify_or_report(*cp->m, IrStage::Core, core_tag.c_str(), err_out))
    return nullptr;

  cp->interp = std::make_unique<InterpRunner>(*cp->m, cp->ad, fn);

  if (enable_jit && jit_available()) {
    cp->jit_runner = std::make_unique<InterpRunner>(*cp->m, cp->ad, fn);
    JitPolicy policy;
    policy.mode = JitMode::Force;
    policy.compile = JitCompile::Inline;
    policy.count_runs = true;
    JitEntries entries;
    if (cp->ad.fwdbwd_fn != kNone) {
      entries.fwd = cp->ad.fwdbwd_fn;
      entries.bwd = kNone;
    } else {
      entries.fwd = cp->ad.fwd_fn;
      entries.bwd = cp->ad.bwd_fn;
    }
    auto code = JitRunner::compile(*cp->m, entries, policy, tag);
    if (code && code->compiled()) {
      cp->jit_runner->set_jit(code);
      cp->jit_code = code;
      cp->jit_compiled = true;
      ++stats.jit_compiles;
    } else {
      cp->jit_fallback = code ? code->fallback() : "null";
      ++stats.jit_fallbacks;
      err_out = std::string(tag) + ": JIT compile failed/fell back (" +
                cp->jit_fallback + ")";
      return nullptr;
    }
  }
  return cp;
}

EvalOutcome run_eval(InterpRunner& r, bool joint, const std::vector<double>& x,
                     bool run_double) {
  EvalOutcome o;
  o.grad.assign(x.size(), 0.0);
  try {
    if (joint) {
      o.lp = r.gradient(x.data(), 1.0, o.grad.data());
    } else {
      o.lp = r.forward(x.data());
      r.backward(o.grad.data());
    }
  } catch (const std::exception& e) {
    o.threw = true;
    o.throw_kind = classify_exception(e);
    o.error = std::string(typeid(e).name()) + ": " + e.what();
  }
  if (run_double) {
    try {
      o.lp_double = r.forward_double(x.data());
    } catch (const std::exception& e) {
      o.threw_double = true;
      o.throw_kind_double = classify_exception(e);
      o.error_double = std::string(typeid(e).name()) + ": " + e.what();
    }
  }
  return o;
}

// ---------------------------------------------------------------------------
// Random StanLIR Program Generators

void add_param_bounds(GeneratedCase& gc, int64_t count, double lo, double hi,
                      bool active = true) {
  for (int64_t k = 0; k < count; ++k) {
    gc.smooth_lo.push_back(lo);
    gc.smooth_hi.push_back(hi);
    gc.param_active.push_back(active ? 1u : 0u);
  }
  gc.n_params += count;
}

// Emit a random unary op that is smooth on most inputs (and exercises
// domain/edge cases on boundary points).
ValueId emit_random_unary(Builder& b, Rng& rng, ValueId x) {
  static const UnaryOp kOps[] = {
      UnaryOp::Neg,     UnaryOp::Square,   UnaryOp::Fabs,     UnaryOp::Exp,
      UnaryOp::Expm1,   UnaryOp::Log1pExp, UnaryOp::InvLogit, UnaryOp::Sin,
      UnaryOp::Cos,     UnaryOp::Tanh,     UnaryOp::Erfc,     UnaryOp::Sqrt,
      UnaryOp::Log,     UnaryOp::Log1p,    UnaryOp::Log1m,    UnaryOp::Lgamma,
      UnaryOp::Digamma,
  };
  const int idx = static_cast<int>(
      rng.uniform_int(0, static_cast<int64_t>(std::size(kOps)) - 1));
  const UnaryOp op = kOps[idx];
  // Keep domain-restricted unary ops well-defined on smooth interior points
  // (while boundary inputs like NaN / +-Inf / extreme tails still hit edge
  // domains) so unread ops cannot produce 0 * NaN on smooth interior points.
  if (op == UnaryOp::Log || op == UnaryOp::Sqrt || op == UnaryOp::Lgamma ||
      op == UnaryOp::Digamma) {
    ValueId base = (op == UnaryOp::Lgamma) ? b.unary(UnaryOp::Tanh, x) : x;
    ValueId pos = b.unary(UnaryOp::Log1pExp, base);
    const Type tx = b.module().type(x);
    ValueId eps =
        tx.rank == 0 ? b.constant(0.25) : b.broadcast(b.constant(0.25), tx);
    return b.unary(op, b.binary(BinaryOp::Add, pos, eps));
  } else if (op == UnaryOp::Exp || op == UnaryOp::Expm1 ||
             op == UnaryOp::Square) {
    // Keep deep DAG chains from overflowing unread ops to +inf at smooth
    // interior points (where 0 * inf = NaN in AD while FD only sees target).
    return b.unary(op, b.unary(UnaryOp::Tanh, x));
  } else if (op == UnaryOp::Log1p) {
    ValueId pos = b.unary(UnaryOp::InvLogit, x);
    return b.unary(op, pos);
  } else if (op == UnaryOp::Log1m) {
    const Type tx = b.module().type(x);
    ValueId scale =
        tx.rank == 0 ? b.constant(0.8) : b.broadcast(b.constant(0.8), tx);
    ValueId scaled =
        b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, x), scale);
    return b.unary(op, scaled);
  }
  return b.unary(op, x);
}

ValueId emit_random_binary(Builder& b, Rng& rng, ValueId a, ValueId c) {
  static const BinaryOp kOps[] = {
      BinaryOp::Add,  BinaryOp::Sub,  BinaryOp::Mul,       BinaryOp::Div,
      BinaryOp::Fmax, BinaryOp::Fmin, BinaryOp::LogSumExp, BinaryOp::Pow,
  };
  const BinaryOp op =
      kOps[rng.uniform_int(0, static_cast<int64_t>(std::size(kOps)) - 1)];
  if (op == BinaryOp::Div) {
    // Keep denominator away from 0 at smooth points so unread Div ops
    // (pinned by mark_unread_ops) do not poison AD with 0/0 = NaN while FD
    // sees a smooth target.
    const Type t = b.module().type(c);
    ValueId one =
        t.rank == 0 ? b.constant(1.0) : b.broadcast(b.constant(1.0), t);
    c = b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, c), one);
  } else if (op == BinaryOp::Pow) {
    const Type t = b.module().type(a);
    // Keep base positive and exponent bounded at smooth points so unread Pow
    // ops do not overflow to +inf and poison AD with 0 * inf = NaN; sometimes
    // use a small integer exponent to exercise pass_lower_pow_int.
    ValueId half =
        t.rank == 0 ? b.constant(0.5) : b.broadcast(b.constant(0.5), t);
    a = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, a), half);
    if (t.rank == 1 && rng.coin(0.6)) {
      const double exp_k = static_cast<double>(rng.uniform_int(0, 5));
      std::vector<double> ev(static_cast<size_t>(t.dims[0]), exp_k);
      c = b.constant_vec(ev);
    } else {
      ValueId k =
          t.rank == 0 ? b.constant(0.5) : b.broadcast(b.constant(0.5), t);
      c = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Tanh, c), k);
    }
  }
  return b.binary(op, a, c);
}

// Archetype 0: Scalar + Vector Arithmetic, Transcendentals, Broadcast, Gather,
// Reduce, and Pow-int.
GeneratedCase gen_arith_vector_dag(Rng& rng, int max_ops) {
  GeneratedCase gc;
  gc.archetype = "arith_vector_dag";
  const int32_t vec_len = static_cast<int32_t>(rng.pick<int>({4, 6, 8, 16}));
  const int n_scalar_p = static_cast<int>(rng.uniform_int(1, 3));
  const int n_vec_p = static_cast<int>(rng.uniform_int(1, 2));

  // Populate data pool with deterministic non-trivial values.
  const int32_t data_len = vec_len;
  for (int i = 0; i < data_len; ++i) {
    gc.m.data_pool.push_back(rng.uniform_real(-1.5, 1.5));
  }

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  std::vector<ValueId> scalars;
  std::vector<ValueId> vecs;

  for (int i = 0; i < n_scalar_p; ++i) {
    scalars.push_back(b.param(Type::scalar()));
    add_param_bounds(gc, 1, -1.2, 1.2);
  }
  for (int i = 0; i < n_vec_p; ++i) {
    vecs.push_back(b.param(Type::vec(vec_len)));
    add_param_bounds(gc, vec_len, -1.2, 1.2);
  }

  ValueId d_vec = b.data(Type::vec(data_len), 0);
  vecs.push_back(d_vec);
  scalars.push_back(b.constant(rng.uniform_real(-1.5, 1.5)));

  // Ensure small-integer vector Pow (pass_lower_pow_int) and repeated-index
  // Unary(Gather(...)) (pass_hoist_unary_past_gather) are both exercised
  // reliably in the default smoke run.
  if (rng.coin(0.5)) {
    ValueId base = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, vecs[0]),
                            b.broadcast(b.constant(0.5), Type::vec(vec_len)));
    const double exp_k = static_cast<double>(rng.uniform_int(2, 4));
    std::vector<double> ev(static_cast<size_t>(vec_len), exp_k);
    ValueId pw = b.binary(BinaryOp::Pow, base, b.constant_vec(ev));
    vecs.push_back(pw);
    b.target_add(b.reduce(ReduceOp::Sum, pw));
  } else {
    std::vector<int32_t> idx(static_cast<size_t>(vec_len));
    for (int32_t k = 0; k < vec_len; ++k) idx[static_cast<size_t>(k)] = k % 2;
    ValueId g = b.gather(vecs[0], b.constant_ivec(idx));
    ValueId ug = b.unary(UnaryOp::Tanh, g);
    vecs.push_back(ug);
    b.target_add(b.reduce(ReduceOp::Sum, ug));
  }

  const int n_ops = static_cast<int>(rng.uniform_int(6, std::max(8, max_ops)));
  for (int step = 0; step < n_ops; ++step) {
    const int choice = static_cast<int>(rng.uniform_int(0, 7));
    if (choice == 0) {
      ValueId x = rng.pick(scalars);
      scalars.push_back(emit_random_unary(b, rng, x));
    } else if (choice == 1) {
      ValueId a = rng.pick(scalars);
      ValueId c = rng.pick(scalars);
      scalars.push_back(emit_random_binary(b, rng, a, c));
    } else if (choice == 2) {
      ValueId a = rng.pick(scalars);
      ValueId c = rng.pick(scalars);
      ValueId d = rng.pick(scalars);
      scalars.push_back(b.fma(a, c, d));
    } else if (choice == 3) {
      ValueId v = rng.pick(vecs);
      vecs.push_back(emit_random_unary(b, rng, v));
    } else if (choice == 4) {
      ValueId v1 = rng.pick(vecs);
      ValueId v2 = rng.pick(vecs);
      vecs.push_back(emit_random_binary(b, rng, v1, v2));
    } else if (choice == 5) {
      // Broadcast scalar into vector.
      ValueId s = rng.pick(scalars);
      vecs.push_back(b.broadcast(s, Type::vec(vec_len)));
    } else if (choice == 6) {
      // Gather with repeated indices (exercises pass_hoist_unary_past_gather).
      ValueId v = rng.pick(vecs);
      const int32_t uniq = static_cast<int32_t>(
          rng.uniform_int(2, std::max<int32_t>(2, vec_len / 2)));
      std::vector<int32_t> idx;
      idx.reserve(static_cast<size_t>(vec_len));
      for (int32_t k = 0; k < vec_len; ++k) {
        idx.push_back(static_cast<int32_t>(rng.uniform_int(0, uniq - 1)));
      }
      ValueId g = b.gather(v, b.constant_ivec(idx));
      if (rng.coin(0.6)) g = emit_random_unary(b, rng, g);
      vecs.push_back(g);
    } else {
      // Reduce vector to scalar.
      ValueId v = rng.pick(vecs);
      const ReduceOp rop = rng.coin(0.7) ? ReduceOp::Sum : ReduceOp::LogSumExp;
      scalars.push_back(b.reduce(rop, v));
    }
  }

  // Emit 1-3 TargetAdds so every parameter has a high chance of being active.
  ValueId acc = b.constant(0.0);
  for (size_t i = 0; i < scalars.size(); ++i) {
    if (i < static_cast<size_t>(n_scalar_p) || i + 2 >= scalars.size()) {
      acc = b.binary(BinaryOp::Add, acc,
                     b.binary(BinaryOp::Mul, scalars[i], b.constant(0.25)));
    }
  }
  b.target_add(acc);
  for (size_t i = 0; i < vecs.size(); ++i) {
    if (i < static_cast<size_t>(n_vec_p) || i + 1 == vecs.size()) {
      b.target_add(b.reduce(ReduceOp::Sum, vecs[i]));
    }
  }
  return gc;
}

// Archetype 1: Nested For loops, carried accumulators, Extract/Insert,
// target-term folding, and elementwise producer fusion into loops.
GeneratedCase gen_nested_loops(Rng& rng, int max_ops) {
  GeneratedCase gc;
  gc.archetype = "nested_loops";
  const int32_t N = static_cast<int32_t>(rng.pick<int>({4, 8, 16, 64, 80}));
  const int32_t M = static_cast<int32_t>(rng.pick<int>({2, 3, 4}));

  // Data pool: N doubles for d_vec, N doubles for weights, N ints (as doubles)
  // for data-cond.
  for (int i = 0; i < N; ++i)
    gc.m.data_pool.push_back(rng.uniform_real(-1.5, 1.5));
  for (int i = 0; i < N; ++i)
    gc.m.data_pool.push_back(rng.uniform_real(0.1, 2.0));
  for (int i = 0; i < N; ++i)
    gc.m.data_pool.push_back(rng.coin(0.5) ? 1.0 : 0.0);

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  ValueId p_vec = b.param(Type::vec(N));
  add_param_bounds(gc, N, -1.0, 1.0);
  ValueId p_a = b.param(Type::scalar());
  add_param_bounds(gc, 1, -1.0, 1.0);
  ValueId p_b = b.param(Type::scalar());
  add_param_bounds(gc, 1, -1.0, 1.0);

  ValueId d_x = b.data(Type::vec(N), 0);
  ValueId d_w = b.data(Type::vec(N), N);
  ValueId d_flag = b.data(Type::vec(N), 2 * N);

  // Single-use elementwise vector producer feeding a For loop
  // (targets pass_fuse_elementwise_into_loops).
  ValueId scaled =
      b.binary(BinaryOp::Mul, p_vec, b.broadcast(p_a, Type::vec(N)));
  ValueId shifted = b.binary(BinaryOp::Add, scaled, d_x);
  ValueId prod_vec = rng.coin(0.5) ? b.unary(UnaryOp::Tanh, shifted)
                                   : b.unary(UnaryOp::Log1pExp, shifted);

  // Loop 1: n_out == 0 TargetAdd loop with loop-invariant term + d(iv)*inv +
  // Select(data_cond, inv_t, inv_f) + per-trip term (targets
  // pass_fold_loop_target_terms and kForBlock/kForChunkReduce).
  ValueId inv1 = b.unary(UnaryOp::Sin, p_a);
  ValueId inv2 = b.unary(UnaryOp::Cos, p_b);
  b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
             [&](ValueId iv, const std::vector<ValueId>&) {
               ValueId v_i = b.extract(prod_vec, {iv});
               ValueId w_i = b.extract(d_w, {iv});
               ValueId f_i = b.extract(d_flag, {iv});
               ValueId cond = b.cmp(CmpOp::Gt, f_i, b.constant(0.5));
               ValueId sel_inv = b.select(cond, inv1, inv2);
               ValueId term = b.binary(
                   BinaryOp::Add, b.binary(BinaryOp::Mul, w_i, inv1), sel_inv);
               term = b.binary(BinaryOp::Add, term,
                               b.binary(BinaryOp::Mul, v_i, b.constant(0.5)));
               if (rng.coin(0.5)) {
                 term = b.binary(BinaryOp::Sub, term,
                                 b.unary(UnaryOp::Square, v_i));
               }
               b.target_add(term);
               return std::vector<ValueId>{};
             });

  // Loop 2: Nested For loop with carried scalar accumulator and/or vector
  // Insert.
  if (rng.coin(0.8) && max_ops >= 10) {
    const bool carry_vec = rng.coin(0.5);
    std::vector<ValueId> init = {b.constant(0.0)};
    if (carry_vec) init.push_back(p_vec);

    auto out = b.for_loop(
        b.constant_i32(0), b.constant_i32(std::min<int32_t>(N - 1, 5)), init,
        [&](ValueId i, const std::vector<ValueId>& carried) {
          ValueId acc_i = carried[0];
          ValueId vec_i = carry_vec ? carried[1] : p_vec;
          ValueId elem_i = b.extract(vec_i, {i});
          // Inner loop over 0..M-1
          auto inner = b.for_loop(
              b.constant_i32(0), b.constant_i32(M - 1), {acc_i},
              [&](ValueId j, const std::vector<ValueId>& c_in) {
                ValueId jf = b.cast(CastOp::ToF64, j);
                ValueId step_v = b.fma(elem_i, b.constant(0.15),
                                       b.binary(BinaryOp::Mul, p_b, jf));
                ValueId next = b.binary(BinaryOp::Add, c_in[0],
                                        b.unary(UnaryOp::Tanh, step_v));
                return std::vector<ValueId>{next};
              });
          if (carry_vec) {
            ValueId updated_elem =
                b.binary(BinaryOp::Add, elem_i,
                         b.binary(BinaryOp::Mul, inner[0], b.constant(0.05)));
            ValueId next_vec = b.insert(vec_i, {i}, updated_elem);
            return std::vector<ValueId>{inner[0], next_vec};
          }
          return std::vector<ValueId>{inner[0]};
        });
    b.target_add(out[0]);
    if (carry_vec) {
      b.target_add(b.reduce(ReduceOp::Sum, out[1]));
    }
  }
  return gc;
}

// Archetype 2: Conditional guards (Cmp, If, Select, Reject), loop unswitching,
// and data-partitioned Select/If loops (pass_partition_data_select_loops).
GeneratedCase gen_conditionals_and_partition(Rng& rng, int /*max_ops*/) {
  GeneratedCase gc;
  gc.archetype = "conditionals_and_partition";
  const int32_t N = static_cast<int32_t>(rng.pick<int>({16, 20, 24}));

  // Data pool: N binary flags (0 or 1), N data reals, 1 scalar data flag.
  const int mode = static_cast<int>(rng.uniform_int(0, 2));
  for (int i = 0; i < N; ++i) {
    double bit = 0.0;
    if (mode == 0)
      bit = rng.coin(0.5) ? 1.0 : 0.0;  // mixed partition
    else if (mode == 1)
      bit = 1.0;  // all true (triggers empty-partition fold)
    else
      bit = 0.0;  // all false
    gc.m.data_pool.push_back(bit);
  }
  for (int i = 0; i < N; ++i) {
    gc.m.data_pool.push_back(rng.uniform_real(0.2, 2.0));
  }
  gc.m.data_pool.push_back(rng.coin(0.5) ? 1.0 : 0.0);

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  ValueId p_vec = b.param(Type::vec(N));
  add_param_bounds(gc, N, -0.8, 0.8);
  ValueId p_s = b.param(Type::scalar());
  add_param_bounds(gc, 1, -0.8, 0.8);

  ValueId d_bits = b.data(Type::vec(N), 0);
  ValueId d_vals = b.data(Type::vec(N), N);
  ValueId d_flag = b.data(Type::scalar(), 2 * N);

  // Conditional Reject guard: triggers on extreme negative inputs (e.g. -40,
  // -Inf) while smooth interior points [-0.8, 0.8] stay safely inside.
  if (rng.coin(0.75)) {
    ValueId bad = b.cmp(CmpOp::Lt, p_s, b.constant(-10.0));
    b.if_else(
        bad,
        [&]() {
          b.reject("fuzzer domain guard: p_s < -10");
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
  }

  // For Select-based data-partitioned loops, Stan's stdlib densities reject
  // NaN inputs in a pre-loop check so untaken Select arms never leak 0 * NaN
  // into unrelated adjoints (pass_const_fold / pass_partition_data_select_loops
  // intentionally eliminate untaken Select arms). If-based loops need no guard.
  const bool use_select = rng.coin(0.5);
  if (use_select) {
    b.for_loop(b.constant_i32(0), b.constant_i32(N - 1), {},
               [&](ValueId iv, const std::vector<ValueId>&) {
                 ValueId x_i = b.extract(p_vec, {iv});
                 ValueId is_nan = b.cmp(CmpOp::Ne, x_i, x_i);
                 b.if_else(
                     is_nan,
                     [&]() {
                       b.reject("fuzzer NaN guard before Select loop");
                       return std::vector<ValueId>{};
                     },
                     [&]() { return std::vector<ValueId>{}; });
                 return std::vector<ValueId>{};
               });
    ValueId s_nan = b.cmp(CmpOp::Ne, p_s, p_s);
    b.if_else(
        s_nan,
        [&]() {
          b.reject("fuzzer NaN guard on p_s");
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
  }

  // Data-partitioned For(0, N-1) loop with heavy transcendental in one arm
  // (directly exercises pass_partition_data_select_loops).
  b.for_loop(
      b.constant_i32(0), b.constant_i32(N - 1), {},
      [&](ValueId iv, const std::vector<ValueId>&) {
        ValueId x_i = b.extract(p_vec, {iv});
        ValueId d_i = b.extract(d_vals, {iv});
        ValueId bit_i = b.extract(d_bits, {iv});
        ValueId cond = b.cmp(CmpOp::Gt, bit_i, b.constant(0.5));
        ValueId shifted = b.binary(BinaryOp::Add, x_i, p_s);
        if (use_select) {
          ValueId t_arm = b.unary(UnaryOp::Log1pExp, shifted);
          ValueId f_arm =
              b.binary(BinaryOp::Mul, b.unary(UnaryOp::Erfc, x_i), d_i);
          b.target_add(b.select(cond, t_arm, f_arm));
        } else {
          auto res = b.if_else(
              cond,
              [&]() {
                ValueId pos =
                    b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, shifted),
                             b.constant(0.5));
                return std::vector<ValueId>{b.unary(UnaryOp::Lgamma, pos)};
              },
              [&]() {
                return std::vector<ValueId>{
                    b.binary(BinaryOp::Mul, shifted, d_i)};
              });
          b.target_add(res[0]);
        }
        return std::vector<ValueId>{};
      });

  // Loop with loop-invariant data/param condition (exercises
  // pass_unswitch_loops).
  ValueId inv_cond = rng.coin(0.5) ? b.cmp(CmpOp::Gt, d_flag, b.constant(0.5))
                                   : b.cmp(CmpOp::Ge, p_s, b.constant(0.0));
  auto loop_out = b.for_loop(
      b.constant_i32(0), b.constant_i32(5), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& c) {
        ValueId x_i = b.extract(p_vec, {iv});
        auto br = b.if_else(
            inv_cond,
            [&]() {
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Add, c[0], b.unary(UnaryOp::Exp, x_i))};
            },
            [&]() {
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Add, c[0], b.unary(UnaryOp::Square, x_i))};
            });
        return br;
      });
  b.target_add(loop_out[0]);

  // Add a scalar stdlib density prior on p_s so pass_inline_stdlib_densities
  // fires and enables production-gated pass_partition_data_select_loops.
  KernelSite prior_site;
  const DensityMode prior_mode{1, false, false};
  if (bind_kernel_site(OP_STD_NORMAL_LPDF, prior_mode.byte(), {1}, 1, {},
                       nullptr, &prior_site)) {
    prior_site.adjoint_mask = prior_mode.active;
    const uint32_t ps = b.add_site(prior_site);
    b.target_add(b.call_kernel(ps, {p_s}, {Type::scalar()})[0]);
  }
  return gc;
}

// Helper to pack two integer groups for binomial / binomial_logit LPMF idata.
std::vector<int32_t> pack_two_int_groups(const std::vector<int32_t>& n,
                                         bool scalar_n,
                                         const std::vector<int32_t>& N,
                                         bool scalar_N) {
  std::vector<int32_t> id;
  append_int_group(id, n.data(), static_cast<int64_t>(n.size()));
  append_int_group(id, N.data(), static_cast<int64_t>(N.size()));
  id.push_back((scalar_n ? 1 : 0) | (scalar_N ? 2 : 0));
  return id;
}

// Archetype 3: Scalar & Vectorized Stdlib Density CallKernels + composition
// with elementwise producers (exercises pass_inline_stdlib_densities,
// pass_precompute_lpmf_norms, pass_fuse_elementwise_into_loops,
// pass_fold_loop_target_terms, and kForBlock/SIMD lowering).
GeneratedCase gen_stdlib_densities(Rng& rng, int /*max_ops*/) {
  GeneratedCase gc;
  gc.archetype = "stdlib_densities";
  // This draw chose between inlining only some vectorized families and all
  // of them, which the pass no longer distinguishes. It stays so that seed
  // 42 generates the same cases: the smoke coverage needs one of them to
  // fire pass_partition_data_select_loops.
  (void)rng.coin(0.5);

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  const bool discrete = rng.coin(0.35);
  const int32_t vec_len =
      rng.coin(0.35) ? 1 : static_cast<int32_t>(rng.pick<int>({4, 8, 16, 64}));
  const bool propto = rng.coin(0.5);

  if (!discrete) {
    struct ContFam {
      const char* name;
      uint16_t op;
      int arity;
      double lo[4];
      double hi[4];
    };
    static const ContFam kFams[] = {
        {"normal", OP_NORMAL_LPDF, 3, {-1.5, -1.0, 0.4}, {1.5, 1.0, 2.0}},
        {"std_normal", OP_STD_NORMAL_LPDF, 1, {-1.5}, {1.5}},
        {"exponential", OP_EXPONENTIAL_LPDF, 2, {0.3, 0.4}, {2.0, 2.0}},
        {"gamma", OP_GAMMA_LPDF, 3, {0.3, 0.5, 0.4}, {2.0, 2.5, 2.0}},
        {"inv_gamma", OP_INV_GAMMA_LPDF, 3, {0.3, 0.5, 0.4}, {2.0, 2.5, 2.0}},
        {"beta", OP_BETA_LPDF, 3, {0.15, 0.5, 0.5}, {0.85, 2.5, 2.5}},
        {"lognormal", OP_LOGNORMAL_LPDF, 3, {0.3, -1.0, 0.4}, {2.0, 1.0, 2.0}},
        {"cauchy", OP_CAUCHY_LPDF, 3, {-1.5, -1.0, 0.4}, {1.5, 1.0, 2.0}},
        {"student_t",
         OP_STUDENT_T_LPDF,
         4,
         {-1.5, 0.8, -1.0, 0.4},
         {1.5, 4.0, 1.0, 2.0}},
        {"weibull", OP_WEIBULL_LPDF, 3, {0.3, 0.5, 0.4}, {2.0, 2.5, 2.0}},
    };
    const ContFam& fam =
        kFams[rng.uniform_int(0, static_cast<int64_t>(std::size(kFams)) - 1)];
    gc.archetype = std::string("stdlib_") + fam.name +
                   (vec_len == 1 ? "_scalar" : "_vec") +
                   (propto ? "_propto" : "");

    const uint8_t max_mask = static_cast<uint8_t>((1u << fam.arity) - 1u);
    const uint8_t act_mask = static_cast<uint8_t>(
        rng.uniform_int(1, static_cast<int64_t>(max_mask)));
    const DensityMode mode{act_mask, false, propto};

    // Optionally feed an elementwise producer expression into arg 1 (e.g.
    // mu = a + b * x_data) when vec_len > 1 and arg 1 is active.
    const bool producer_arg1 =
        (vec_len > 1 && fam.arity >= 2 && fam.op == OP_NORMAL_LPDF &&
         mode.is_active(1) && rng.coin(0.5));

    std::vector<ValueId> ins;
    std::vector<int64_t> lens;
    for (int k = 0; k < fam.arity; ++k) {
      const bool act = mode.is_active(k);
      // Mix scalar-broadcast and vector arguments when vec_len > 1.
      const int32_t arg_len =
          (vec_len > 1 && k > 0 && !producer_arg1 && rng.coin(0.4)) ? 1
                                                                    : vec_len;
      const Type t = arg_len == 1 ? Type::scalar() : Type::vec(arg_len);
      if (k == 1 && producer_arg1) {
        const int64_t data_off = static_cast<int64_t>(gc.m.data_pool.size());
        for (int i = 0; i < vec_len; ++i)
          gc.m.data_pool.push_back(rng.uniform_real(-1.0, 1.0));
        ValueId x_d = b.data(Type::vec(vec_len), data_off);
        ValueId a = b.param(Type::scalar(), true, true);
        ValueId slope = b.param(Type::scalar(), true, true);
        add_param_bounds(gc, 1, -0.8, 0.8);
        add_param_bounds(gc, 1, -0.8, 0.8);
        ValueId mu =
            b.binary(BinaryOp::Add, b.broadcast(a, Type::vec(vec_len)),
                     b.binary(BinaryOp::Mul,
                              b.broadcast(slope, Type::vec(vec_len)), x_d));
        ins.push_back(mu);
        lens.push_back(vec_len);
      } else if (!act && rng.coin(0.6)) {
        // Inactive data argument stored in data_pool.
        const int64_t data_off = static_cast<int64_t>(gc.m.data_pool.size());
        for (int i = 0; i < arg_len; ++i)
          gc.m.data_pool.push_back(rng.uniform_real(fam.lo[k], fam.hi[k]));
        ins.push_back(b.data(t, data_off));
        lens.push_back(arg_len);
      } else {
        ValueId p = b.param(t, act, act);
        add_param_bounds(gc, arg_len, fam.lo[k], fam.hi[k], act);
        ins.push_back(p);
        lens.push_back(arg_len);
      }
    }

    KernelSite site;
    if (!bind_kernel_site(fam.op, mode.byte(), lens, 1, {}, nullptr, &site)) {
      throw std::logic_error(std::string("missing stdlib kernel for ") +
                             fam.name);
    }
    site.adjoint_mask = mode.active;
    const uint32_t s = b.add_site(site);
    ValueId lp_val = b.call_kernel(s, ins, {Type::scalar()})[0];
    b.target_add(lp_val);

    // Optionally add a small auxiliary prior term so multiple target_adds
    // interact with density inlining.
    if (rng.coin(0.5)) {
      ValueId aux = b.param(Type::scalar());
      add_param_bounds(gc, 1, -1.0, 1.0);
      b.target_add(b.binary(BinaryOp::Mul, b.constant(-0.5),
                            b.unary(UnaryOp::Square, aux)));
    }
  } else {
    struct DiscFam {
      const char* name;
      uint16_t op;
      bool two_int;
      double lo;
      double hi;
    };
    static const DiscFam kDisc[] = {
        {"bernoulli", OP_BERNOULLI_LPMF, false, 0.15, 0.85},
        {"bernoulli_logit", OP_BERNOULLI_LOGIT_LPMF, false, -1.5, 1.5},
        {"binomial", OP_BINOMIAL_LPMF, true, 0.15, 0.85},
        {"binomial_logit", OP_BINOMIAL_LOGIT_LPMF, true, -1.5, 1.5},
        {"poisson_log", OP_POISSON_LOG_LPMF, false, -1.5, 1.5},
    };
    const DiscFam& fam =
        kDisc[rng.uniform_int(0, static_cast<int64_t>(std::size(kDisc)) - 1)];
    gc.archetype = std::string("stdlib_") + fam.name +
                   (vec_len == 1 ? "_scalar" : "_vec") +
                   (propto ? "_propto" : "");

    std::vector<int32_t> idata;
    if (!fam.two_int) {
      for (int32_t i = 0; i < vec_len; ++i) {
        if (fam.op == OP_POISSON_LOG_LPMF)
          idata.push_back(static_cast<int32_t>(rng.uniform_int(0, 6)));
        else
          idata.push_back(static_cast<int32_t>(rng.uniform_int(0, 1)));
      }
    } else {
      std::vector<int32_t> n_vec, N_vec;
      for (int32_t i = 0; i < vec_len; ++i) {
        const int32_t trials = static_cast<int32_t>(rng.uniform_int(1, 8));
        N_vec.push_back(trials);
        n_vec.push_back(static_cast<int32_t>(rng.uniform_int(0, trials)));
      }
      idata = pack_two_int_groups(n_vec, vec_len == 1, N_vec, vec_len == 1);
    }

    const DensityMode mode{1, false, propto};
    const Type t = vec_len == 1 ? Type::scalar() : Type::vec(vec_len);
    ValueId theta = b.param(t, true, true);
    add_param_bounds(gc, vec_len, fam.lo, fam.hi);

    KernelSite site;
    if (!bind_kernel_site(fam.op, mode.byte(), {vec_len}, 1, idata, nullptr,
                          &site)) {
      throw std::logic_error(std::string("missing LPMF kernel for ") +
                             fam.name);
    }
    site.adjoint_mask = mode.active;
    const uint32_t s = b.add_site(site);
    ValueId lp_val = b.call_kernel(s, {theta}, {Type::scalar()})[0];
    b.target_add(lp_val);
  }
  return gc;
}

// Archetype 4: While loops, ScatterAdd, Concat, GatherRun + OP_DOT
// (exercises while-loop tape/AD, pass_fuse_run_dots, scatter/concat pullbacks).
GeneratedCase gen_while_scatter_dot(Rng& rng, int /*max_ops*/) {
  GeneratedCase gc;
  gc.archetype = "while_scatter_dot";
  const int32_t N = static_cast<int32_t>(rng.pick<int>({6, 8, 12}));
  const int32_t run_n = static_cast<int32_t>(rng.uniform_int(3, N - 1));
  const int32_t run_start = static_cast<int32_t>(rng.uniform_int(0, N - run_n));

  for (int i = 0; i < N; ++i)
    gc.m.data_pool.push_back(rng.uniform_real(-1.5, 1.5));

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  ValueId p_v = b.param(Type::vec(N));
  add_param_bounds(gc, N, -0.8, 0.8);
  ValueId p_s = b.param(Type::scalar());
  add_param_bounds(gc, 1, -0.5, 0.5);
  ValueId p_w = b.param(Type::scalar());
  add_param_bounds(gc, 1, 0.3, 0.7);
  ValueId d_v = b.data(Type::vec(N), 0);

  // Bounded While loop (max 4 iterations so even NaN/Inf terminates cleanly!).
  const int32_t max_trips = static_cast<int32_t>(rng.uniform_int(2, 5));
  auto w_out = b.while_loop(
      {p_s, b.constant_i32(0)},
      [&](const std::vector<ValueId>& carried) {
        ValueId x = carried[0];
        ValueId step = carried[1];
        ValueId y = b.binary(BinaryOp::Add, x,
                             b.binary(BinaryOp::Mul, b.constant(0.25),
                                      b.unary(UnaryOp::Tanh, x)));
        ValueId keep = b.cmp(CmpOp::Lt, step, b.constant_i32(max_trips));
        return std::make_pair(keep, std::vector<ValueId>{y, step});
      },
      [&](const std::vector<ValueId>& fwd) {
        ValueId next_x = b.binary(BinaryOp::Mul, fwd[0], p_w);
        ValueId next_step = b.binary(BinaryOp::IAdd, fwd[1], b.constant_i32(1));
        return std::vector<ValueId>{next_x, next_step};
      });
  b.target_add(b.unary(UnaryOp::Square, w_out[0]));

  // GatherRun + OP_DOT (exercises pass_fuse_run_dots).
  ValueId g1 = b.gather_run(p_v, b.constant_i32(run_start), run_n);
  ValueId g2 = b.gather_run(d_v, b.constant_i32(0), run_n);
  KernelSite dot_site;
  if (bind_kernel_site(OP_DOT, 0, {run_n, run_n}, 1, {}, nullptr, &dot_site)) {
    const uint32_t ds = b.add_site(dot_site);
    ValueId dot_val = b.call_kernel(ds, {g1, g2}, {Type::scalar()})[0];
    b.target_add(dot_val);
  }

  // ScatterAdd into base vector + Concat with scalar.
  std::vector<int32_t> sidx(4);
  for (int k = 0; k < 4; ++k) sidx[static_cast<size_t>(k)] = k % N;
  ValueId delta = b.broadcast(w_out[0], Type::vec(4));
  ValueId scat = b.scatter_add(p_v, b.constant_ivec(sidx), delta);
  ValueId joined = b.concat({scat, b.broadcast(p_w, Type::vec(2))});
  b.target_add(b.reduce(ReduceOp::Sum, joined));
  return gc;
}

GeneratedCase generate_case(uint64_t seed, int case_idx, int max_ops) {
  const uint64_t uid = static_cast<uint64_t>(case_idx) + 1ULL;
  Rng rng(seed ^ (uid * 0x9e3779b97f4a7c15ULL));
  const int arch = case_idx % 5;
  GeneratedCase gc;
  switch (arch) {
    case 0:
      gc = gen_arith_vector_dag(rng, max_ops);
      break;
    case 1:
      gc = gen_nested_loops(rng, max_ops);
      break;
    case 2:
      gc = gen_conditionals_and_partition(rng, max_ops);
      break;
    case 3:
      gc = gen_stdlib_densities(rng, max_ops);
      break;
    default:
      gc = gen_while_scatter_dot(rng, max_ops);
      break;
  }
  gc.use_joint_ad = (case_idx % 2 == 1);
  return gc;
}

// ---------------------------------------------------------------------------
// Test point generation: smooth interior + boundary / special values

struct EvalPoint {
  std::string label;
  std::vector<double> x;
  bool is_smooth = false;
};

std::vector<EvalPoint> make_eval_points(const GeneratedCase& gc, Rng& rng) {
  const size_t P = static_cast<size_t>(gc.n_params);
  std::vector<EvalPoint> pts;

  // 2 smooth interior points inside [smooth_lo, smooth_hi].
  for (int k = 0; k < 2; ++k) {
    EvalPoint pt;
    pt.label = "smooth_" + std::to_string(k);
    pt.is_smooth = true;
    pt.x.resize(P);
    for (size_t i = 0; i < P; ++i) {
      pt.x[i] = rng.uniform_real(gc.smooth_lo[i], gc.smooth_hi[i]);
    }
    pts.push_back(std::move(pt));
  }

  // Boundary / special points.
  auto make_special = [&](const std::string& label,
                          const std::function<double(size_t)>& fn) {
    EvalPoint pt;
    pt.label = label;
    pt.is_smooth = false;
    pt.x.resize(P);
    for (size_t i = 0; i < P; ++i) pt.x[i] = fn(i);
    pts.push_back(std::move(pt));
  };

  make_special("all_zero", [](size_t) { return 0.0; });
  make_special("neg_zero", [&](size_t i) {
    return (i % 2 == 0) ? -0.0 : gc.smooth_lo[i] * 0.5 + gc.smooth_hi[i] * 0.5;
  });
  const size_t nan_lane =
      static_cast<size_t>(rng.uniform_int(0, static_cast<int64_t>(P) - 1));
  make_special("inject_nan", [&](size_t i) {
    return (i == nan_lane) ? kNaN : 0.5 * (gc.smooth_lo[i] + gc.smooth_hi[i]);
  });
  make_special("pos_inf", [&](size_t i) {
    return (i == 0 || i == P - 1) ? kInf
                                  : 0.5 * (gc.smooth_lo[i] + gc.smooth_hi[i]);
  });
  make_special("neg_inf", [&](size_t i) {
    return (i == 0 || i == P - 1) ? -kInf
                                  : 0.5 * (gc.smooth_lo[i] + gc.smooth_hi[i]);
  });
  make_special("extreme_tails", [&](size_t i) {
    static const double kTails[] = {40.0, -40.0, 1e-12, -1e-12, 1e12, -1e12};
    return kTails[(i + static_cast<size_t>(rng.next_u64())) %
                  std::size(kTails)];
  });
  return pts;
}

// ---------------------------------------------------------------------------
// Differential comparisons

bool approx_equal(double a, double b, double rtol, double atol) {
  if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
  if (std::isinf(a) || std::isinf(b))
    return std::isinf(a) && std::isinf(b) &&
           (std::signbit(a) == std::signbit(b));
  const double diff = std::fabs(a - b);
  const double scale = std::max({1.0, std::fabs(a), std::fabs(b)});
  return diff <= std::max(atol, rtol * scale);
}

std::string format_vec(const std::vector<double>& v) {
  std::string s = "[";
  const size_t limit = std::min<size_t>(v.size(), 12);
  for (size_t i = 0; i < limit; ++i) {
    if (i > 0) s += ", ";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v[i]);
    s += buf;
  }
  if (v.size() > limit) s += ", ... (len=" + std::to_string(v.size()) + ")";
  s += "]";
  return s;
}

bool check_interp_vs_jit(const EvalOutcome& interp, const EvalOutcome& jit,
                         const std::string& label, std::string& reason) {
  if (interp.throw_kind == ThrowKind::Internal ||
      jit.throw_kind == ThrowKind::Internal) {
    reason = label + ": unexpected internal exception (interp=" +
             (interp.threw ? interp.error : "ok") +
             ", jit=" + (jit.threw ? jit.error : "ok") + ")";
    return false;
  }
  if (interp.threw != jit.threw || interp.throw_kind != jit.throw_kind) {
    reason = label + ": interp vs JIT throw mismatch (interp=" +
             (interp.threw ? interp.error : "ok") +
             ", jit=" + (jit.threw ? jit.error : "ok") + ")";
    return false;
  }
  if (interp.threw) return true;
  if (!same_bits_or_both_nan(interp.lp, jit.lp)) {
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "%s: interp vs JIT lp bit mismatch: interp=%.17g (0x%016" PRIx64
        ") vs jit=%.17g (0x%016" PRIx64 ")",
        label.c_str(), interp.lp, bits_u64(interp.lp), jit.lp,
        bits_u64(jit.lp));
    reason = buf;
    return false;
  }
  for (size_t k = 0; k < interp.grad.size(); ++k) {
    if (!same_bits_or_both_nan(interp.grad[k], jit.grad[k])) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "%s: interp vs JIT grad[%zu] bit mismatch: interp=%.17g "
                    "(0x%016" PRIx64 ") vs jit=%.17g (0x%016" PRIx64 ")",
                    label.c_str(), k, interp.grad[k], bits_u64(interp.grad[k]),
                    jit.grad[k], bits_u64(jit.grad[k]));
      reason = buf;
      return false;
    }
  }
  return true;
}

bool check_unopt_vs_opt(const EvalOutcome& unopt, const EvalOutcome& opt,
                        double rtol, const std::string& label,
                        std::string& reason) {
  if (unopt.throw_kind == ThrowKind::Internal ||
      opt.throw_kind == ThrowKind::Internal) {
    reason = label + ": unexpected internal AD exception (unopt=" +
             (unopt.threw ? unopt.error : "ok") +
             ", opt=" + (opt.threw ? opt.error : "ok") + ")";
    return false;
  }
  if (unopt.throw_kind_double == ThrowKind::Internal ||
      opt.throw_kind_double == ThrowKind::Internal) {
    reason = label + ": unexpected internal forward_double exception (unopt=" +
             (unopt.threw_double ? unopt.error_double : "ok") +
             ", opt=" + (opt.threw_double ? opt.error_double : "ok") + ")";
    return false;
  }
  if (unopt.threw != opt.threw || unopt.throw_kind != opt.throw_kind) {
    reason = label + ": unopt vs opt throw mismatch (unopt=[" +
             throw_kind_name(unopt.throw_kind) + "] " +
             (unopt.threw ? unopt.error : "ok") + ", opt=[" +
             throw_kind_name(opt.throw_kind) + "] " +
             (opt.threw ? opt.error : "ok") + ")";
    return false;
  }
  if (unopt.threw_double != opt.threw_double ||
      unopt.throw_kind_double != opt.throw_kind_double) {
    reason = label + ": unopt vs opt forward_double throw mismatch (unopt=" +
             (unopt.threw_double ? unopt.error_double : "ok") +
             ", opt=" + (opt.threw_double ? opt.error_double : "ok") + ")";
    return false;
  }

  const double atol = 1e-10;
  // Always compare forward_double outcomes independently even if AD threw.
  if (!unopt.threw_double &&
      !approx_equal(unopt.lp_double, opt.lp_double, rtol, atol)) {
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "%s: unopt vs opt lp_double mismatch: unopt=%.17g vs opt=%.17g",
        label.c_str(), unopt.lp_double, opt.lp_double);
    reason = buf;
    return false;
  }
  if (unopt.threw) return true;

  if (!approx_equal(unopt.lp, opt.lp, rtol, atol)) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s: unopt vs opt lp mismatch: unopt=%.17g vs opt=%.17g",
                  label.c_str(), unopt.lp, opt.lp);
    reason = buf;
    return false;
  }
  for (size_t k = 0; k < unopt.grad.size(); ++k) {
    const double ug = unopt.grad[k];
    const double og = opt.grad[k];
    // On singular boundary inputs where a unary derivative is +-inf (e.g.
    // log(0), sqrt(0), asin(1)), unhoisted scatter_sum(seed_i * f'(x)) can
    // produce IEEE 0 * inf = NaN while hoisted (sum_i seed_i) * f'(x) produces
    // the true one-sided limit +-inf. Both non-finite gradients reject
    // identically during HMC/NUTS sampling; accept NaN vs +-inf when both arms
    // are non-finite while still rejecting finite vs non-finite and +inf vs
    // -inf sign flips.
    const bool nonfinite_nan_vs_inf = (std::isnan(ug) && std::isinf(og)) ||
                                      (std::isinf(ug) && std::isnan(og));
    if (!nonfinite_nan_vs_inf && !approx_equal(ug, og, rtol, atol)) {
      char buf[256];
      std::snprintf(
          buf, sizeof(buf),
          "%s: unopt vs opt grad[%zu] mismatch: unopt=%.17g vs opt=%.17g",
          label.c_str(), k, ug, og);
      reason = buf;
      return false;
    }
  }
  return true;
}

// Central finite-difference check on smooth interior points.
// Computes independent finite differences (at h and h/2) BEFORE checking AD's
// finiteness, so a non-finite AD gradient at a smooth finite derivative fails.
bool check_reverse_ad_vs_fd(InterpRunner& r, const EvalOutcome& ad_out,
                            const std::vector<double>& x,
                            const std::vector<uint8_t>& param_active,
                            const std::string& label, std::string& reason,
                            FuzzStats& stats) {
  if (ad_out.threw || !std::isfinite(ad_out.lp)) return true;
  ++stats.fd_checks;

  auto eval_f = [&](const std::vector<double>& p, double& out) -> bool {
    try {
      out = r.forward_double(p.data());
      return std::isfinite(out);
    } catch (...) {
      return false;
    }
  };

  for (size_t k = 0; k < x.size(); ++k) {
    if (k < param_active.size() && !param_active[k]) {
      if (ad_out.grad[k] != 0.0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "%s: inactive param grad[%zu] is %.17g, expected 0",
                      label.c_str(), k, ad_out.grad[k]);
        reason = buf;
        return false;
      }
      continue;
    }
    const double h1 = 1e-6 * std::max(1.0, std::fabs(x[k]));
    const double h2 = 0.5 * h1;

    std::vector<double> hi1 = x, lo1 = x, hi2 = x, lo2 = x;
    hi1[k] += h1;
    lo1[k] -= h1;
    hi2[k] += h2;
    lo2[k] -= h2;

    double f_hi1 = 0.0, f_lo1 = 0.0, f_hi2 = 0.0, f_lo2 = 0.0;
    if (!eval_f(hi1, f_hi1) || !eval_f(lo1, f_lo1) || !eval_f(hi2, f_hi2) ||
        !eval_f(lo2, f_lo2)) {
      continue;
    }
    const double fd1 = (f_hi1 - f_lo1) / (2.0 * h1);
    const double fd2 = (f_hi2 - f_lo2) / (2.0 * h2);
    if (!std::isfinite(fd1) || !std::isfinite(fd2)) continue;

    // Require fd1 and fd2 to agree closely and stay well above IEEE-754
    // cancellation roundoff (|f| * eps / h) so we only assert AD == FD where
    // the function is smooth and finite differences have sufficient precision.
    const double fd_scale = std::max({1.0, std::fabs(fd1), std::fabs(fd2)});
    if (std::fabs(fd1 - fd2) > 1e-4 * fd_scale) continue;
    const double f_mag = std::max({1.0, std::fabs(f_hi2), std::fabs(f_lo2)});
    const double roundoff = 1e-12 * f_mag / h2;
    if (roundoff > 1e-5 * fd_scale) continue;

    ++stats.fd_components_checked;
    if (!std::isfinite(ad_out.grad[k])) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "%s: AD grad[%zu] is non-finite (%.17g) at smooth finite "
                    "FD=%.17g (fd1=%.17g)",
                    label.c_str(), k, ad_out.grad[k], fd2, fd1);
      reason = buf;
      return false;
    }
    const double scale =
        std::max({1.0, std::fabs(ad_out.grad[k]), std::fabs(fd2)});
    const double err = std::fabs(ad_out.grad[k] - fd2);
    if (err > 1e-4 * scale) {
      char buf[256];
      std::snprintf(buf, sizeof(buf),
                    "%s: AD vs FD mismatch on grad[%zu]: ad=%.17g fd=%.17g "
                    "(fd1=%.17g, |err|=%.3e)",
                    label.c_str(), k, ad_out.grad[k], fd2, fd1, err);
      reason = buf;
      return false;
    }
  }
  return true;
}

bool run_one_case(const FuzzConfig& cfg, int case_idx, FuzzStats& stats) {
  ++stats.cases_run;
  GeneratedCase gc = generate_case(cfg.seed, case_idx, cfg.max_ops);
  if (gc.use_joint_ad) ++stats.joint_ad_cases;

  if (cfg.verbose) {
    std::printf("[case %d] archetype=%s n_params=%" PRId64 " joint=%d\n",
                case_idx, gc.archetype.c_str(), gc.n_params,
                gc.use_joint_ad ? 1 : 0);
  }

  auto fail_case = [&](const std::string& reason, const EvalPoint* pt,
                       const Module* opt_mod) {
    ++failures;
    ++stats.cases_failed;
    std::printf("FAIL [seed=%" PRIu64 " case=%d archetype=%s joint=%d] %s\n",
                cfg.seed, case_idx, gc.archetype.c_str(),
                gc.use_joint_ad ? 1 : 0, reason.c_str());
    if (pt) {
      std::printf("  point=%s x=%s\n", pt->label.c_str(),
                  format_vec(pt->x).c_str());
    }
    std::printf("  reproduce: test_stanlir_fuzzer --seed %" PRIu64
                " --case %d --max-ops %d --verbose\n",
                cfg.seed, case_idx, cfg.max_ops);
    if (cfg.verbose) {
      std::string ir_before;
      dump_region(gc.m, gc.m.functions[gc.fn].body, 0, ir_before);
      std::printf("--- Unoptimized IR ---\n%s", ir_before.c_str());
      if (opt_mod) {
        std::string ir_after;
        dump_region(*opt_mod, opt_mod->functions[gc.fn].body, 0, ir_after);
        std::printf("--- Optimized IR ---\n%s", ir_after.c_str());
      }
    }
    return false;
  };

  // Mirror stanlir_lower_mir.cpp: mark unread ops that may throw or have
  // value-dependent pullbacks on the source module before cloning/optimizing
  // so both unoptimized and optimized modules share Stan's exact contract.
  std::string err;
  if (!verify_or_report(gc.m, IrStage::High, "unopt:pre", err)) {
    return fail_case(err, nullptr, nullptr);
  }
  mark_unread_ops(gc.m, gc.fn, false);
  Module opt_mod = gc.m;
  run_full_optimization_pipeline(opt_mod, gc.fn, stats, cfg.verbose);
  // A stdlib density has no kernel, so the reference inlines its calls too,
  // with every optimization off.
  {
    PassOptions none;
    none.const_fold = none.licm = none.cse = none.dce = false;
    pass_inline_stdlib_densities(gc.m, gc.fn, none);
  }
  if (!verify_or_report(opt_mod, IrStage::High, "opt:post_passes", err)) {
    return fail_case(err, nullptr, &opt_mod);
  }

  // Compile unoptimized and optimized modules (AD + Core + Interp + JIT).
  auto unopt_cp = compile_module(gc.m, gc.fn, gc.use_joint_ad, cfg.enable_jit,
                                 "unopt", err, stats);
  if (!unopt_cp) return fail_case(err, nullptr, &opt_mod);

  auto opt_cp = compile_module(opt_mod, gc.fn, gc.use_joint_ad, cfg.enable_jit,
                               "opt", err, stats);
  if (!opt_cp) return fail_case(err, nullptr, &opt_mod);

  const uint64_t pt_uid = static_cast<uint64_t>(case_idx) + 1ULL;
  Rng pt_rng(cfg.seed ^ (pt_uid * 0x517cc1b727220a95ULL));
  const std::vector<EvalPoint> pts = make_eval_points(gc, pt_rng);

  auto run_jit_checked = [&](CompiledProgram& cp, const std::vector<double>& x,
                             const std::string& label, EvalOutcome& out) {
    const int64_t before_jit = cp.jit_code->jit_runs();
    const int64_t before_interp = cp.jit_code->interp_runs();
    out = run_eval(*cp.jit_runner, cp.joint, x, false);
    const int64_t delta_jit = cp.jit_code->jit_runs() - before_jit;
    const int64_t delta_interp = cp.jit_code->interp_runs() - before_interp;
    stats.jit_native_runs += delta_jit;
    if (delta_jit <= 0 || delta_interp > 0) {
      err = label + ": JIT arm did not execute natively (jit_runs+=" +
            std::to_string(delta_jit) +
            ", interp_runs+=" + std::to_string(delta_interp) + ")";
      return false;
    }
    return true;
  };

  for (const EvalPoint& pt : pts) {
    ++stats.total_evals;
    if (pt.is_smooth)
      ++stats.smooth_evals;
    else
      ++stats.boundary_evals;

    const EvalOutcome unopt_interp =
        run_eval(*unopt_cp->interp, unopt_cp->joint, pt.x, true);
    const EvalOutcome opt_interp =
        run_eval(*opt_cp->interp, opt_cp->joint, pt.x, true);

    if (unopt_interp.threw) ++stats.unopt_throws;

    // 1. Unoptimized vs Optimized (Interpreter).
    if (!check_unopt_vs_opt(unopt_interp, opt_interp, gc.opt_rtol,
                            pt.label + " (interp)", err)) {
      return fail_case(err, &pt, &opt_mod);
    }

    // 2. Interpreter vs Cranelift JIT bit-identity on Unoptimized.
    if (unopt_cp->jit_compiled) {
      EvalOutcome unopt_jit;
      if (!run_jit_checked(*unopt_cp, pt.x, pt.label + " (unopt)", unopt_jit)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!check_interp_vs_jit(unopt_interp, unopt_jit, pt.label + " (unopt)",
                               err)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }

    // 3. Interpreter vs Cranelift JIT bit-identity on Optimized.
    if (opt_cp->jit_compiled) {
      EvalOutcome opt_jit;
      if (!run_jit_checked(*opt_cp, pt.x, pt.label + " (opt)", opt_jit)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!check_interp_vs_jit(opt_interp, opt_jit, pt.label + " (opt)", err)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }

    // 4. Reverse AD vs Central Finite Differences on smooth interior points.
    if (pt.is_smooth) {
      if (!check_reverse_ad_vs_fd(*unopt_cp->interp, unopt_interp, pt.x,
                                  gc.param_active, pt.label + " (unopt)", err,
                                  stats)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!check_reverse_ad_vs_fd(*opt_cp->interp, opt_interp, pt.x,
                                  gc.param_active, pt.label + " (opt)", err,
                                  stats)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }
  }
  return true;
}

void print_usage() {
  std::printf(
      "Usage: test_stanlir_fuzzer [options]\n"
      "  --seed N      PRNG seed (default: 42)\n"
      "  --cases N     number of random programs to test (default: 80)\n"
      "  --case K      run only single case index K (reproducer replay)\n"
      "  --max-ops N   max body ops for DAG cases (default: 24)\n"
      "  --no-jit      skip Cranelift JIT comparisons\n"
      "  --verbose     print per-case details and IR dumps on failure\n");
}

uint64_t parse_u64_arg(const char* flag, const char* raw) {
  if (!raw) {
    std::fprintf(stderr, "invalid unsigned integer for %s: ''\n", flag);
    std::exit(2);
  }
  const char* p = raw;
  while (std::isspace(static_cast<unsigned char>(*p))) ++p;
  if (*p == '\0' || *p == '-' || *p == '+') {
    std::fprintf(stderr, "invalid unsigned integer for %s: '%s'\n", flag, raw);
    std::exit(2);
  }
  errno = 0;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(p, &end, 10);
  if (errno != 0 || end == p || *end != '\0') {
    std::fprintf(stderr, "invalid unsigned integer for %s: '%s'\n", flag, raw);
    std::exit(2);
  }
  return static_cast<uint64_t>(v);
}

int parse_int_arg(const char* flag, const char* raw, int min_val, int max_val) {
  if (!raw || *raw == '\0') {
    std::fprintf(stderr, "invalid integer for %s: '%s'\n", flag,
                 raw ? raw : "");
    std::exit(2);
  }
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0' || v < min_val || v > max_val) {
    std::fprintf(stderr, "invalid integer for %s: '%s' (expected %d..%d)\n",
                 flag, raw, min_val, max_val);
    std::exit(2);
  }
  return static_cast<int>(v);
}

}  // namespace

int main(int argc, char** argv) {
  FuzzConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_arg = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        std::exit(2);
      }
      return argv[++i];
    };
    if (arg == "--seed") {
      cfg.seed = parse_u64_arg("--seed", next_arg("--seed"));
    } else if (arg == "--cases") {
      cfg.cases = parse_int_arg("--cases", next_arg("--cases"), 1, INT_MAX);
    } else if (arg == "--case") {
      cfg.single_case = parse_int_arg("--case", next_arg("--case"), 0, INT_MAX);
    } else if (arg == "--max-ops") {
      cfg.max_ops = parse_int_arg("--max-ops", next_arg("--max-ops"), 4, 512);
    } else if (arg == "--no-jit") {
      cfg.enable_jit = false;
    } else if (arg == "--verbose") {
      cfg.verbose = true;
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
      print_usage();
      return 2;
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  FuzzStats stats;

  if (cfg.single_case >= 0) {
    run_one_case(cfg, cfg.single_case, stats);
  } else {
    for (int k = 0; k < cfg.cases; ++k) {
      run_one_case(cfg, k, stats);
    }
  }

  // Non-vacuous pass & JIT coverage assertions for the default CI smoke run.
  if (cfg.single_case < 0 && cfg.seed == 42 && cfg.cases >= 80) {
    auto require_gt0 = [&](const char* what, int64_t n) {
      if (n <= 0) {
        ++failures;
        std::printf("FAIL smoke coverage: %s fired %" PRId64
                    " times (expected > 0)\n",
                    what, n);
      }
    };
    require_gt0("stdlib_inlined", stats.stdlib_inlined);
    require_gt0("loops_partitioned", stats.loops_partitioned);
    require_gt0("loops_fused", stats.loops_fused);
    require_gt0("target_terms_folded", stats.target_terms_folded);
    require_gt0("unary_hoisted", stats.unary_hoisted);
    require_gt0("pow_int_lowered", stats.pow_int_lowered);
    require_gt0("gather_kernels", stats.gather_kernels);
    if (cfg.enable_jit && jit_available()) {
      require_gt0("jit_compiles", stats.jit_compiles);
      require_gt0("jit_native_runs", stats.jit_native_runs);
    }
  }

  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  const char* jit_status = !cfg.enable_jit
                               ? "disabled"
                               : (jit_available() ? "active" : "unavailable");
  std::printf("test_stanlir_fuzzer: seed=%" PRIu64
              " cases=%d failed=%d evals=%" PRId64 " (smooth=%" PRId64
              " boundary=%" PRId64 " throws=%" PRId64 ") fd_components=%" PRId64
              " jit=%s (compiled=%" PRId64 " native_runs=%" PRId64
              " fallback=%" PRId64 ") joint_ad=%" PRId64
              " | passes: inlined=%" PRId64 " part=%" PRId64 " fused=%" PRId64
              " folded=%" PRId64 " hoist=%" PRId64 " pow_int=%" PRId64
              " gather=%" PRId64 " | elapsed=%.2fs\n",
              cfg.seed, stats.cases_run, stats.cases_failed, stats.total_evals,
              stats.smooth_evals, stats.boundary_evals, stats.unopt_throws,
              stats.fd_components_checked, jit_status, stats.jit_compiles,
              stats.jit_native_runs, stats.jit_fallbacks, stats.joint_ad_cases,
              stats.stdlib_inlined, stats.loops_partitioned, stats.loops_fused,
              stats.target_terms_folded, stats.unary_hoisted,
              stats.pow_int_lowered, stats.gather_kernels, elapsed);

  return finish("test_stanlir_fuzzer");
}
