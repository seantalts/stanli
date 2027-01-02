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
//   3. Interpreter vs JIT bit-exact parity (same_bits on lp and every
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

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/density_layout.hpp>
#include <stanli/kernel_types.hpp>
#include <stanli/optable.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_core.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_lower_mir.hpp>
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
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <typeinfo>
#include <utility>
#include <vector>

using namespace stanli;
using namespace stanli::ir;

// Includes <string_view> via standard headers above.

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
  OutOfRange,
  InvalidArg,
  Internal,
};

ThrowKind classify_exception(const std::exception& e) {
  if (dynamic_cast<const std::domain_error*>(&e) != nullptr)
    return ThrowKind::Domain;
  if (dynamic_cast<const std::out_of_range*>(&e) != nullptr)
    return ThrowKind::OutOfRange;
  if (dynamic_cast<const std::invalid_argument*>(&e) != nullptr)
    return ThrowKind::InvalidArg;
  return ThrowKind::Internal;
}

const char* throw_kind_name(ThrowKind k) {
  switch (k) {
    case ThrowKind::None:
      return "none";
    case ThrowKind::Domain:
      return "domain_error";
    case ThrowKind::OutOfRange:
      return "out_of_range";
    case ThrowKind::InvalidArg:
      return "invalid_argument";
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
  bool has_double = false;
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
  bool jit_only = false;
  std::string corpus_dir;
  std::string corpus_manifest;
  int mutations = 2;
  int corpus_limit = 0;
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
// Optimization pipeline delegating directly to production run_model_pipeline.

int64_t count_ops_kind(const Module& m, uint32_t fn, OpKind kind) {
  int64_t total = 0;
  std::vector<RegionId> stack{m.functions[fn].body};
  while (!stack.empty()) {
    const RegionId r = stack.back();
    stack.pop_back();
    for (OpId oi : m.region(r).ops) {
      const Op op = m.op(oi);
      if (op.kind == kind) ++total;
      for (int k = 0; k < op.n_regions; ++k) stack.push_back(op.region_id(k));
    }
  }
  return total;
}

bool run_full_optimization_pipeline(Module& m, uint32_t fn, FuzzStats& stats,
                                    bool verbose) {
  int64_t prev_for = 0;
  int64_t prev_call = 0;
  int n_inlined = 0, n_part = 0, n_fused = 0, n_fold = 0;
  int n_hoist = 0, n_pow = 0, n_gather = 0;
  ModelPasses passes;
  passes.vectorize_for_interp = true;
  passes.after_stage = [&](const char* name, const Module& mod, uint32_t fidx) {
    const std::string_view stage(name);
    const int64_t cur_for = count_ops_kind(mod, fidx, OpKind::For);
    const int64_t cur_call = count_ops_kind(mod, fidx, OpKind::CallKernel);
    if (stage == "inline_stdlib_densities") {
      if (cur_for > prev_for || cur_call < prev_call) ++n_inlined;
    } else if (stage == "partition_data_select_loops") {
      ++n_part;
    } else if (stage == "fuse_elementwise_into_loops") {
      ++n_fused;
    } else if (stage == "fold_loop_target_terms" ||
               stage == "fold_loop_target_terms_post_stdlib") {
      ++n_fold;
    } else if (stage == "hoist_unary_past_gather") {
      ++n_hoist;
    } else if (stage == "lower_pow_int") {
      ++n_pow;
    } else if (stage == "gather_kernels") {
      if (cur_call > prev_call) ++n_gather;
    }
    prev_for = cur_for;
    prev_call = cur_call;
  };
  run_model_pipeline(m, fn, passes, /*forward_only=*/false,
                     /*outline_parfor=*/true);
  stats.stdlib_inlined += n_inlined;
  stats.loops_partitioned += n_part;
  stats.loops_fused += n_fused;
  stats.target_terms_folded += n_fold;
  stats.unary_hoisted += n_hoist;
  stats.pow_int_lowered += n_pow;
  stats.gather_kernels += n_gather;

  if (verbose) {
    std::printf(
        "  passes: inlined=%d part=%d fused=%d fold=%d hoist=%d pow=%d "
        "gather=%d\n",
        n_inlined, n_part, n_fused, n_fold, n_hoist, n_pow, n_gather);
  }
  return n_hoist > 0;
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
                                                bool jit_only, const char* tag,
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

  if (!jit_only)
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
  } else if (jit_only) {
    err_out = std::string(tag) + ": --jit-only requires an active JIT backend";
    return nullptr;
  }
  return cp;
}

EvalOutcome run_eval(InterpRunner& r, bool joint, const std::vector<double>& x,
                     bool run_double, double seed = 1.0) {
  EvalOutcome o;
  o.grad.assign(x.size(), 0.0);
  try {
    if (joint) {
      o.lp = r.gradient(x.data(), seed, o.grad.data());
    } else {
      o.lp = r.forward(x.data());
      r.backward(o.grad.data());
    }
  } catch (const std::exception& e) {
    o.threw = true;
    o.throw_kind = classify_exception(e);
    o.error = std::string(typeid(e).name()) + ": " + e.what();
  }
  o.has_double = run_double;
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
      UnaryOp::Neg,     UnaryOp::Exp,      UnaryOp::Log,   UnaryOp::Log1p,
      UnaryOp::Expm1,   UnaryOp::Sin,      UnaryOp::Cos,   UnaryOp::Tan,
      UnaryOp::Sqrt,    UnaryOp::Square,   UnaryOp::Fabs,  UnaryOp::Tanh,
      UnaryOp::Sinh,    UnaryOp::Cosh,     UnaryOp::Atan,  UnaryOp::Asin,
      UnaryOp::Acos,    UnaryOp::Lgamma,   UnaryOp::Erf,   UnaryOp::Erfc,
      UnaryOp::Floor,   UnaryOp::Ceil,     UnaryOp::Trunc, UnaryOp::Round,
      UnaryOp::Inv,     UnaryOp::InvLogit, UnaryOp::Logit, UnaryOp::Log1m,
      UnaryOp::Digamma, UnaryOp::Log1pExp, UnaryOp::Phi,   UnaryOp::InvPhi,
  };
  const int idx = static_cast<int>(
      rng.uniform_int(0, static_cast<int64_t>(std::size(kOps)) - 1));
  const UnaryOp op = kOps[idx];
  const Type tx = b.module().type(x);
  auto bconst = [&](double v) {
    return tx.rank == 0 ? b.constant(v) : b.broadcast(b.constant(v), tx);
  };
  // Keep domain-restricted unary ops well-defined on smooth interior points
  // (while boundary inputs like NaN / +-Inf / extreme tails still hit edge
  // domains) so unread ops cannot produce 0 * NaN on smooth interior points.
  if (op == UnaryOp::Log || op == UnaryOp::Sqrt || op == UnaryOp::Lgamma ||
      op == UnaryOp::Digamma) {
    ValueId base = (op == UnaryOp::Lgamma) ? b.unary(UnaryOp::Tanh, x) : x;
    ValueId pos = b.unary(UnaryOp::Log1pExp, base);
    return b.unary(op, b.binary(BinaryOp::Add, pos, bconst(0.25)));
  } else if (op == UnaryOp::Exp || op == UnaryOp::Expm1 ||
             op == UnaryOp::Square || op == UnaryOp::Sinh ||
             op == UnaryOp::Cosh || op == UnaryOp::Tan) {
    // Keep deep DAG chains from overflowing or hitting tan poles at smooth
    // interior points.
    return b.unary(op, b.unary(UnaryOp::Tanh, x));
  } else if (op == UnaryOp::Asin || op == UnaryOp::Acos) {
    return b.unary(
        op, b.binary(BinaryOp::Mul, b.unary(UnaryOp::Tanh, x), bconst(0.8)));
  } else if (op == UnaryOp::Inv) {
    ValueId denom =
        b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, x), bconst(1.0));
    return b.unary(op, denom);
  } else if (op == UnaryOp::Logit || op == UnaryOp::InvPhi) {
    ValueId p = b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, x), bconst(0.8)),
        bconst(0.1));
    return b.unary(op, p);
  } else if (op == UnaryOp::Log1p) {
    ValueId pos = b.unary(UnaryOp::InvLogit, x);
    return b.unary(op, pos);
  } else if (op == UnaryOp::Log1m) {
    ValueId scaled =
        b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, x), bconst(0.8));
    return b.unary(op, scaled);
  } else if (op == UnaryOp::Floor || op == UnaryOp::Ceil ||
             op == UnaryOp::Trunc || op == UnaryOp::Round) {
    // Keep piecewise-constant rounding ops smooth away from half/integer
    // jumps on typical probe points by shifting slightly inside an interval.
    ValueId s = b.binary(
        BinaryOp::Add,
        b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, x), bconst(0.2)),
        bconst(0.15));
    return b.unary(op, s);
  }
  return b.unary(op, x);
}

ValueId emit_random_binary(Builder& b, Rng& rng, ValueId a, ValueId c) {
  static const BinaryOp kOps[] = {
      BinaryOp::Add,       BinaryOp::Sub,        BinaryOp::Mul,
      BinaryOp::Div,       BinaryOp::Pow,        BinaryOp::Fmax,
      BinaryOp::Fmin,      BinaryOp::Atan2,      BinaryOp::Hypot,
      BinaryOp::LogSumExp, BinaryOp::LogDiffExp, BinaryOp::MultiplyLog,
      BinaryOp::Lbeta,
  };
  const BinaryOp op =
      kOps[rng.uniform_int(0, static_cast<int64_t>(std::size(kOps)) - 1)];
  const Type t = b.module().type(a);
  auto bconst = [&](double v) {
    return t.rank == 0 ? b.constant(v) : b.broadcast(b.constant(v), t);
  };
  if (op == BinaryOp::Div) {
    // Keep denominator away from 0 at smooth points so unread Div ops
    // (pinned by mark_unread_ops) do not poison AD with 0/0 = NaN while FD
    // sees a smooth target.
    c = b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, c), bconst(1.0));
  } else if (op == BinaryOp::Pow) {
    // Keep base positive and exponent bounded at smooth points so unread Pow
    // ops do not overflow to +inf and poison AD with 0 * inf = NaN; sometimes
    // use a small integer exponent to exercise pass_lower_pow_int.
    a = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, a), bconst(0.5));
    if (t.rank == 1 && rng.coin(0.6)) {
      const double exp_k = static_cast<double>(rng.uniform_int(0, 5));
      std::vector<double> ev(static_cast<size_t>(t.dims[0]), exp_k);
      c = b.constant_vec(ev);
    } else {
      c = b.binary(BinaryOp::Mul, b.unary(UnaryOp::Tanh, c), bconst(0.5));
    }
  } else if (op == BinaryOp::LogDiffExp) {
    // Ensure a > c strictly so log_diff_exp(a, c) stays finite and smooth.
    ValueId hi = b.binary(BinaryOp::Fmax, a, c);
    ValueId lo = b.binary(BinaryOp::Fmin, a, c);
    a = b.binary(BinaryOp::Add, hi, bconst(1.0));
    c = lo;
  } else if (op == BinaryOp::MultiplyLog) {
    c = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, c), bconst(0.5));
  } else if (op == BinaryOp::Lbeta) {
    a = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, a), bconst(0.5));
    c = b.binary(BinaryOp::Add, b.unary(UnaryOp::Log1pExp, c), bconst(0.5));
  } else if (op == BinaryOp::Atan2 || op == BinaryOp::Hypot) {
    a = b.binary(BinaryOp::Add, b.unary(UnaryOp::Tanh, a), bconst(1.5));
    c = b.binary(BinaryOp::Add, b.unary(UnaryOp::Tanh, c), bconst(1.5));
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
    std::vector<int32_t> idx(static_cast<size_t>(16));
    for (int32_t k = 0; k < 16; ++k) idx[static_cast<size_t>(k)] = k % 2;
    ValueId g = b.gather(vecs[0], b.constant_ivec(idx));
    ValueId ug = b.unary(UnaryOp::Tanh, g);
    if (static_cast<int32_t>(idx.size()) == vec_len) vecs.push_back(ug);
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
      if (rng.coin(0.5)) {
        scalars.push_back(b.fma(a, c, d));
      } else {
        ValueId p =
            b.binary(BinaryOp::Add,
                     b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, a),
                              b.constant(0.8)),
                     b.constant(0.1));
        Type ty = Type::scalar(Elem::F64);
        ty.flags = static_cast<uint8_t>((b.module().type(p).flags |
                                         b.module().type(c).flags |
                                         b.module().type(d).flags) &
                                        kStaticVar);
        scalars.push_back(b.emit1(OpKind::Ternary,
                                  static_cast<uint16_t>(TernaryOp::LogMix),
                                  {p, c, d}, ty));
      }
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
      // Reduce vector to scalar (cover all ReduceOps).
      ValueId v = rng.pick(vecs);
      static const ReduceOp kReduceOps[] = {
          ReduceOp::Sum,
          ReduceOp::Max,
          ReduceOp::Min,
          ReduceOp::LogSumExp,
      };
      const ReduceOp rop = kReduceOps[rng.uniform_int(
          0, static_cast<int64_t>(std::size(kReduceOps)) - 1)];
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
  // Reject non-finite p_a / p_b before evaluating Sin/Cos fed into Select,
  // matching gen_conditionals_and_partition: pass_fold_loop_target_terms Rule C
  // intentionally drops untaken Select arms (where an eager unopt Select would
  // otherwise leak 0 * NaN from cos(+-inf)/sin(+-inf) into grad).
  for (ValueId p : {p_a, p_b}) {
    ValueId fin = b.cmp(CmpOp::Lt, b.unary(UnaryOp::Fabs, p),
                        b.constant(std::numeric_limits<double>::infinity()));
    ValueId nonfin = b.unary(UnaryOp::Not, fin);
    b.if_else(
        nonfin,
        [&]() {
          b.reject("fuzzer non-finite guard before Select loop");
          return std::vector<ValueId>{};
        },
        [&]() { return std::vector<ValueId>{}; });
  }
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

// Archetype 5: Offset loops (non-zero start), empty vectors (len == 0),
// Reshape, IDiv/IMod, CheckIndex (including expected out-of-range throws on
// boundary points), nested If, and a non-zero-start bounded While loop.
GeneratedCase gen_edge_constructs(Rng& rng, int /*max_ops*/) {
  GeneratedCase gc;
  gc.archetype = "edge_constructs";
  const int32_t N = static_cast<int32_t>(rng.pick<int>({6, 8, 12}));
  const int32_t lo = static_cast<int32_t>(rng.uniform_int(1, 5));
  const int32_t hi = lo + N - 1;

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  ValueId p_vec = b.param(Type::vec(N));
  add_param_bounds(gc, N, -1.0, 1.0);
  ValueId p_mat_src = b.param(Type::vec(6));
  add_param_bounds(gc, 6, -1.0, 1.0);
  ValueId p_s = b.param(Type::scalar());
  add_param_bounds(gc, 1, -0.6, 0.6);

  // Empty vector (len == 0): Sum, Concat with a non-empty vector, and 0-trip
  // For loop must all verify and preserve exact zero contributions.
  ValueId empty = b.broadcast(b.constant(0.0), Type::vec(0));
  ValueId empty_sum = b.reduce(ReduceOp::Sum, empty);
  ValueId empty_cat = b.concat({empty, p_vec});
  auto zero_trip = b.for_loop(
      b.constant_i32(3), b.constant_i32(2), {empty_sum},
      [&](ValueId, const std::vector<ValueId>& c) {
        return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], p_s)};
      });
  b.target_add(zero_trip[0]);

  // Reshape vec(6) -> matrix(2, 3) -> vec(6).
  ValueId m23 = b.reshape(p_mat_src, Type::mat(2, 3));
  ValueId v6_rt = b.reshape(m23, Type::vec(6));
  b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Square, v6_rt)));

  // Offset For loop (lo..hi with lo >= 1) using IDiv, IMod, CheckIndex, and
  // nested If.
  const ValueId two = b.constant_i32(2);
  const ValueId three = b.constant_i32(3);
  auto off_out = b.for_loop(
      b.constant_i32(lo), b.constant_i32(hi), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& c) {
        ValueId zero_based = b.binary(BinaryOp::ISub, iv, b.constant_i32(lo));
        ValueId one_based =
            b.binary(BinaryOp::IAdd, zero_based, b.constant_i32(1));
        ValueId checked = b.check_index(one_based, N, "vector[uni] indexing");
        ValueId elem = b.extract(
            empty_cat, {b.binary(BinaryOp::ISub, checked, b.constant_i32(1))});
        ValueId q = b.binary(BinaryOp::IDiv, iv, two);
        ValueId rem = b.binary(BinaryOp::IMod, iv, three);
        ValueId is_even = b.cmp(CmpOp::Eq, b.binary(BinaryOp::IMod, iv, two),
                                b.constant_i32(0));
        ValueId scale = b.cast(CastOp::ToF64, b.binary(BinaryOp::IAdd, q, rem));
        auto branch = b.if_else(
            is_even,
            [&]() {
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Mul, elem, b.unary(UnaryOp::Tanh, p_s))};
            },
            [&]() {
              ValueId prod = b.binary(BinaryOp::Mul, elem, scale);
              return std::vector<ValueId>{
                  b.binary(BinaryOp::Mul, prod, b.constant(0.1))};
            });
        return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], branch[0])};
      });
  b.target_add(off_out[0]);

  // Conditional runtime CheckIndex that succeeds on smooth interior points
  // (p_s in [-0.6, 0.6] -> idx in [1, 6]) and throws out_of_range on extreme
  // boundary inputs (e.g., ±40 or ±Inf).
  if (rng.coin(0.75)) {
    ValueId raw_idx =
        b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, p_s, b.constant(2.0)),
                 b.constant(3.5));
    ValueId i_idx = b.cast(CastOp::ToI32, raw_idx);
    ValueId chk = b.check_index(i_idx, 6, "vector[uni] indexing");
    ValueId picked =
        b.extract(v6_rt, {b.binary(BinaryOp::ISub, chk, b.constant_i32(1))});
    b.target_add(b.binary(BinaryOp::Mul, picked, b.constant(0.25)));
  }

  // Bounded While loop starting at a non-zero counter.
  const int32_t w_start = 2;
  const int32_t w_end = w_start + static_cast<int32_t>(rng.uniform_int(2, 4));
  auto w_out = b.while_loop(
      {p_s, b.constant_i32(w_start)},
      [&](const std::vector<ValueId>& cur) {
        ValueId keep = b.cmp(CmpOp::Lt, cur[1], b.constant_i32(w_end));
        return std::make_pair(keep, cur);
      },
      [&](const std::vector<ValueId>& fwd) {
        ValueId next_x = b.binary(BinaryOp::Add, fwd[0],
                                  b.binary(BinaryOp::Mul, b.constant(0.2),
                                           b.unary(UnaryOp::Square, fwd[0])));
        ValueId next_k = b.binary(BinaryOp::IAdd, fwd[1], b.constant_i32(1));
        return std::vector<ValueId>{next_x, next_k};
      });
  b.target_add(w_out[0]);
  return gc;
}

// Archetype 6: TernaryOp::LogMix (scalar & vector), CustomVjp with analytic
// pullback, and an offset loop combining both.
GeneratedCase gen_logmix_and_custom_vjp(Rng& rng, int /*max_ops*/) {
  GeneratedCase gc;
  gc.archetype = "logmix_and_custom_vjp";
  const int32_t N = static_cast<int32_t>(rng.pick<int>({4, 8, 12}));

  Builder b(gc.m);
  gc.fn = b.begin_function(FunctionRole::LogProb);

  ValueId p_mix = b.param(Type::scalar());
  add_param_bounds(gc, 1, -1.0, 1.0);
  ValueId p_x = b.param(Type::scalar());
  add_param_bounds(gc, 1, -1.2, 1.2);
  ValueId p_v1 = b.param(Type::vec(N));
  add_param_bounds(gc, N, -1.0, 1.0);
  ValueId p_v2 = b.param(Type::vec(N));
  add_param_bounds(gc, N, -1.0, 1.0);

  // Scalar LogMix: theta = inv_logit(p_mix) in (0, 1).
  ValueId theta = b.unary(UnaryOp::InvLogit, p_mix);
  ValueId lp1 = b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, p_x));
  ValueId lp2 = b.unary(
      UnaryOp::Neg,
      b.unary(UnaryOp::Square, b.binary(BinaryOp::Sub, p_x, b.constant(0.5))));
  ValueId lm_s =
      b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::LogMix),
              {theta, lp1, lp2}, Type::scalar());
  b.target_add(lm_s);

  // Vector LogMix with broadcast theta.
  ValueId lp_v1 = b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, p_v1));
  ValueId lp_v2 = b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, p_v2));
  ValueId lm_v =
      b.emit1(OpKind::Ternary, static_cast<uint16_t>(TernaryOp::LogMix),
              {b.broadcast(theta, Type::vec(N)), lp_v1, lp_v2}, Type::vec(N));
  b.target_add(b.reduce(ReduceOp::Sum, lm_v));

  // CustomVjp: z = x^2 + sin(x), pullback yields dy * (2*x + cos(x)).
  {
    const ValueId z = b.binary(BinaryOp::Add, b.unary(UnaryOp::Square, p_x),
                               b.unary(UnaryOp::Sin, p_x));
    const RegionId parent = b.current_region();
    const RegionId pr{static_cast<uint32_t>(gc.m.regions.size())};
    gc.m.regions.emplace_back();
    Type adj_t = Type::scalar();
    adj_t.flags = 0;
    const ValueId dy = b.new_value(adj_t);
    gc.m.region(pr).args.push_back(dy);
    b.set_region(pr);
    const ValueId deriv =
        b.binary(BinaryOp::Add, b.binary(BinaryOp::Mul, b.constant(2.0), p_x),
                 b.unary(UnaryOp::Cos, p_x));
    const ValueId dx = b.binary(BinaryOp::Mul, deriv, dy);
    b.emit(OpKind::Yield, 0, {dx}, {});
    b.set_region(parent);
    Type yt = Type::scalar();
    yt.flags = kStaticVar;
    const ValueId y = b.new_value(yt);
    b.emit(OpKind::CustomVjp, 0, {p_x, z}, {y}, 1, 0, 0, 1, pr);
    b.target_add(y);
  }

  // Offset For loop (lo = 2) accumulating scalar LogMix per element.
  const int32_t lo = 2;
  const int32_t hi = lo + std::min<int32_t>(N, 5) - 1;
  auto acc = b.for_loop(
      b.constant_i32(lo), b.constant_i32(hi), {b.constant(0.0)},
      [&](ValueId iv, const std::vector<ValueId>& c) {
        ValueId idx = b.binary(BinaryOp::ISub, iv, b.constant_i32(lo));
        ValueId a_i = b.extract(p_v1, {idx});
        ValueId b_i = b.extract(p_v2, {idx});
        ValueId term = b.emit1(
            OpKind::Ternary, static_cast<uint16_t>(TernaryOp::LogMix),
            {theta, b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, a_i)),
             b.unary(UnaryOp::Neg, b.unary(UnaryOp::Square, b_i))},
            Type::scalar());
        return std::vector<ValueId>{b.binary(BinaryOp::Add, c[0], term)};
      });
  b.target_add(acc[0]);
  return gc;
}

GeneratedCase generate_case(uint64_t seed, int case_idx, int max_ops) {
  const uint64_t uid = static_cast<uint64_t>(case_idx) + 1ULL;
  Rng rng(seed ^ (uid * 0x9e3779b97f4a7c15ULL));
  const int arch = case_idx % 7;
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
    case 4:
      gc = gen_while_scatter_dot(rng, max_ops);
      break;
    case 5:
      gc = gen_edge_constructs(rng, max_ops);
      break;
    default:
      gc = gen_logmix_and_custom_vjp(rng, max_ops);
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

bool is_allowed_exception(ThrowKind k, const std::string& err,
                          bool allow_invalid_arg, bool allow_eval_error) {
  if (k == ThrowKind::InvalidArg) return allow_invalid_arg;
  if (k == ThrowKind::Internal) {
    return allow_eval_error &&
           err.find("evaluation_error") != std::string::npos;
  }
  return false;
}

bool check_interp_vs_jit(const EvalOutcome& interp, const EvalOutcome& jit,
                         const std::string& label, std::string& reason,
                         bool allow_invalid_arg = false,
                         bool allow_eval_error = false) {
  if ((interp.throw_kind != ThrowKind::None &&
       interp.throw_kind != ThrowKind::Domain &&
       interp.throw_kind != ThrowKind::OutOfRange &&
       !is_allowed_exception(interp.throw_kind, interp.error, allow_invalid_arg,
                             allow_eval_error)) ||
      (jit.throw_kind != ThrowKind::None &&
       jit.throw_kind != ThrowKind::Domain &&
       jit.throw_kind != ThrowKind::OutOfRange &&
       !is_allowed_exception(jit.throw_kind, jit.error, allow_invalid_arg,
                             allow_eval_error))) {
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
                        std::string& reason, bool allow_invalid_arg = false,
                        bool allow_eval_error = false,
                        bool hoisted_unary_past_gather = false) {
  auto is_unexpected = [&](ThrowKind k, const std::string& err) {
    if (k == ThrowKind::InvalidArg || k == ThrowKind::Internal)
      return !is_allowed_exception(k, err, allow_invalid_arg, allow_eval_error);
    return false;
  };
  if (is_unexpected(unopt.throw_kind, unopt.error) ||
      is_unexpected(opt.throw_kind, opt.error)) {
    reason = label + ": unexpected internal AD exception (unopt=" +
             (unopt.threw ? unopt.error : "ok") +
             ", opt=" + (opt.threw ? opt.error : "ok") + ")";
    return false;
  }
  if (unopt.has_double || opt.has_double) {
    if (unopt.has_double != opt.has_double) {
      reason = label + ": internal error (mismatched has_double)";
      return false;
    }
    if (is_unexpected(unopt.throw_kind_double, unopt.error_double) ||
        is_unexpected(opt.throw_kind_double, opt.error_double)) {
      reason = label +
               ": unexpected internal forward_double exception (unopt=" +
               (unopt.threw_double ? unopt.error_double : "ok") +
               ", opt=" + (opt.threw_double ? opt.error_double : "ok") + ")";
      return false;
    }
  }
  if (unopt.threw != opt.threw || unopt.throw_kind != opt.throw_kind) {
    reason = label + ": unopt vs opt throw mismatch (unopt=[" +
             throw_kind_name(unopt.throw_kind) + "] " +
             (unopt.threw ? unopt.error : "ok") + ", opt=[" +
             throw_kind_name(opt.throw_kind) + "] " +
             (opt.threw ? opt.error : "ok") + ")";
    return false;
  }
  if (unopt.has_double && (unopt.threw_double != opt.threw_double ||
                           unopt.throw_kind_double != opt.throw_kind_double)) {
    reason = label + ": unopt vs opt forward_double throw mismatch (unopt=" +
             (unopt.threw_double ? unopt.error_double : "ok") +
             ", opt=" + (opt.threw_double ? opt.error_double : "ok") + ")";
    return false;
  }

  const double atol = 1e-10;
  // Always compare forward_double outcomes independently even if AD threw.
  if (unopt.has_double && !unopt.threw_double &&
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
    // log(0), sqrt(0), asin(1)) inside a hoisted partial-gather exp/unary
    // pattern, unhoisted scatter_sum(seed_i * f'(x)) can produce IEEE
    // 0 * inf = NaN while hoisted (sum_i seed_i) * f'(x) produces the true
    // one-sided limit +-inf. Scope the NaN-vs-+-inf exemption strictly to
    // runs where hoist_unary_past_gather actually fired.
    const bool scoped_nan_vs_inf =
        hoisted_unary_past_gather && ((std::isnan(ug) && std::isinf(og)) ||
                                      (std::isinf(ug) && std::isnan(og)));
    if (!scoped_nan_vs_inf && !approx_equal(ug, og, rtol, atol)) {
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

std::vector<RegionId> reachable_regions(const Module& m) {
  std::vector<RegionId> out;
  std::vector<uint8_t> seen(m.regions.size(), 0);
  std::vector<RegionId> stack;
  for (const Function& f : m.functions)
    if (f.body.valid() && f.body.v < m.regions.size()) stack.push_back(f.body);
  while (!stack.empty()) {
    const RegionId rid = stack.back();
    stack.pop_back();
    if (!rid.valid() || rid.v >= m.regions.size() || seen[rid.v]) continue;
    seen[rid.v] = 1;
    out.push_back(rid);
    const Region& r = m.regions[rid.v];
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      for (int k = 0; k < op.n_regions; ++k) {
        const RegionId cr = op.region_id(k);
        if (cr.valid() && cr.v < m.regions.size()) stack.push_back(cr);
      }
    }
  }
  return out;
}

bool has_contracted_fma(const Module& m) {
  for (RegionId rid : reachable_regions(m)) {
    for (OpId oi : m.regions[rid.v].ops) {
      const Op op = m.op(oi);
      if (op.kind == OpKind::Ternary && (TernaryOp)op.sub == TernaryOp::Fma &&
          (op.aux & kFmaContracted) != 0)
        return true;
    }
  }
  return false;
}

// Rewrites every contracted TernaryOp::Fma back into separate Mul + Add/Sub
// ops on a cloned Core module so we can verify that an extreme-input
// unopt-vs-opt difference came strictly from IEEE-754 FMA contraction rather
// than a semantic bug in any optimization pass. Walks only reachable regions
// because m.regions is append-only and may hold unreachable orphan regions
// sharing moved OpIds.
void expand_contracted_fmas(Module& m) {
  auto alloc_val = [&](const Type& ty) -> ValueId {
    const ValueId id{static_cast<uint32_t>(m.types.size())};
    m.types.push_back(ty);
    if (!m.storage_of.empty()) m.storage_of.push_back(id.v);
    m.val_offset.push_back(m.n_vals);
    m.n_vals += ty.size();
    return id;
  };
  for (RegionId rid : reachable_regions(m)) {
    Region& r = m.regions[rid.v];
    std::vector<OpId> new_ops;
    new_ops.reserve(r.ops.size());
    for (OpId oi : r.ops) {
      const Op op = m.op(oi);
      if (op.kind != OpKind::Ternary || (TernaryOp)op.sub != TernaryOp::Fma ||
          (op.aux & kFmaContracted) == 0 || op.n_in != 3 || op.n_out != 1) {
        new_ops.push_back(oi);
        continue;
      }
      const ValueId a = m.in(op, 0);
      const ValueId b = m.in(op, 1);
      const ValueId c = m.in(op, 2);
      const bool neg_p = (op.aux & kFmaNegProduct) != 0;
      const bool neg_c = (op.aux & kFmaNegAddend) != 0;

      // Allocate a fresh intermediate ValueId with the wider (a, b) shape.
      const Type ta = m.type(a);
      const Type tb = m.type(b);
      Type tm = ta.size() >= tb.size() ? ta : tb;
      tm.elem = Elem::F64;
      tm.flags = static_cast<uint8_t>(((ta.flags | tb.flags) & kStaticVar) |
                                      ((ta.flags & tb.flags) & kData));
      const ValueId t = alloc_val(tm);

      // t = a * b
      Op mul{};
      mul.kind = OpKind::Binary;
      mul.sub = static_cast<uint16_t>(BinaryOp::Mul);
      mul.flags = static_cast<uint8_t>(op.flags & kRequiresCompensatedAdjoint);
      mul.n_in = 2;
      mul.first_in = static_cast<uint32_t>(m.operands.size());
      m.operands.push_back(a);
      m.operands.push_back(b);
      mul.n_out = 1;
      mul.first_out = static_cast<uint32_t>(m.operands.size());
      m.operands.push_back(t);
      new_ops.push_back(m.add_op(mul));

      // Combine t and c according to the exact negation flags from stanlir_ad.
      Op add = op;
      add.kind = OpKind::Binary;
      add.aux = 0;
      add.law = 0;
      add.n_in = 2;
      add.first_in = static_cast<uint32_t>(m.operands.size());
      if (neg_p && neg_c) {
        // -(a * b) - c = (-t) - c
        const ValueId nt = alloc_val(tm);
        Op neg{};
        neg.kind = OpKind::Unary;
        neg.sub = static_cast<uint16_t>(UnaryOp::Neg);
        neg.n_in = 1;
        neg.first_in = static_cast<uint32_t>(m.operands.size());
        m.operands.push_back(t);
        neg.n_out = 1;
        neg.first_out = static_cast<uint32_t>(m.operands.size());
        m.operands.push_back(nt);
        new_ops.push_back(m.add_op(neg));
        add.sub = static_cast<uint16_t>(BinaryOp::Sub);
        add.first_in = static_cast<uint32_t>(m.operands.size());
        m.operands.push_back(nt);
        m.operands.push_back(c);
      } else if (neg_p) {
        add.sub = static_cast<uint16_t>(BinaryOp::Sub);
        m.operands.push_back(c);
        m.operands.push_back(t);
      } else if (neg_c) {
        add.sub = static_cast<uint16_t>(BinaryOp::Sub);
        m.operands.push_back(t);
        m.operands.push_back(c);
      } else {
        add.sub = static_cast<uint16_t>(BinaryOp::Add);
        m.operands.push_back(t);
        m.operands.push_back(c);
      }
      add.n_out = 1;
      add.first_out = op.first_out;
      new_ops.push_back(m.add_op(add));
    }
    r.ops = std::move(new_ops);
  }
}

bool within_fma_cancel_bound(const EvalOutcome& unopt, const EvalOutcome& opt,
                             const std::vector<double>& x) {
  double max_abs_x = 0.0;
  for (double xv : x)
    if (std::isfinite(xv)) max_abs_x = std::max(max_abs_x, std::fabs(xv));
  if (max_abs_x < 1e6) return false;
  const double bound = 1e-12 * std::max(1.0, max_abs_x);
  if (unopt.threw != opt.threw || unopt.throw_kind != opt.throw_kind)
    return false;
  if (unopt.has_double != opt.has_double) return false;
  if (unopt.has_double && (unopt.threw_double != opt.threw_double ||
                           unopt.throw_kind_double != opt.throw_kind_double))
    return false;
  auto ok_pair = [&](double u, double o) {
    if (std::isnan(u) && std::isnan(o)) return true;
    if (!std::isfinite(u) || !std::isfinite(o)) return u == o;
    return std::fabs(o - u) <= bound;
  };
  if (unopt.has_double && !unopt.threw_double &&
      !ok_pair(unopt.lp_double, opt.lp_double))
    return false;
  if (unopt.threw) return true;
  if (!ok_pair(unopt.lp, opt.lp)) return false;
  if (unopt.grad.size() != opt.grad.size()) return false;
  for (size_t k = 0; k < unopt.grad.size(); ++k)
    if (!ok_pair(unopt.grad[k], opt.grad[k])) return false;
  return true;
}

bool verify_uncontracted_fma_match(
    const EvalOutcome& unopt, const EvalOutcome& opt,
    const CompiledProgram& opt_cp, uint32_t fn, const std::vector<double>& x,
    double rtol, bool run_double, double seed, const std::string& label,
    bool hoisted_unary_past_gather, std::string& err_out) {
  if (!has_contracted_fma(*opt_cp.m) || !within_fma_cancel_bound(unopt, opt, x))
    return false;
  std::string unused_err;
  // First require strict agreement between `opt` (possibly JIT) and the
  // original contracted optimized interpreter so a genuine JIT codegen bug
  // can never be masked by the FMA-contraction exception.
  InterpRunner contracted_runner(*opt_cp.m, opt_cp.ad, fn);
  const EvalOutcome contracted_opt =
      run_eval(contracted_runner, opt_cp.joint, x, run_double, seed);
  if (!check_unopt_vs_opt(contracted_opt, opt, rtol, label, unused_err, false,
                          false, false)) {
    return false;
  }
  Module uncontracted = *opt_cp.m;
  expand_contracted_fmas(uncontracted);
  std::string verify_err;
  if (!verify_or_report(uncontracted, IrStage::Core, "opt:uncontracted_fma",
                        verify_err)) {
    err_out = label + " (" + verify_err + ")";
    return false;
  }
  InterpRunner runner(uncontracted, opt_cp.ad, fn);
  const EvalOutcome uncontracted_opt =
      run_eval(runner, opt_cp.joint, x, run_double, seed);
  return check_unopt_vs_opt(unopt, uncontracted_opt, rtol, label, unused_err,
                            false, false, hoisted_unary_past_gather);
}

// Central finite-difference check on smooth interior points.
// Computes independent finite differences (at h and h/2) BEFORE checking AD's
// finiteness, so a non-finite AD gradient at a smooth finite derivative fails.
bool check_reverse_ad_vs_fd(InterpRunner& r, const EvalOutcome& ad_out,
                            const std::vector<double>& x,
                            const std::vector<uint8_t>& param_active,
                            const std::string& label, std::string& reason,
                            FuzzStats& stats, bool jit_only = false,
                            bool joint = false,
                            const JitRunner* jit_code = nullptr) {
  if (ad_out.threw || !std::isfinite(ad_out.lp)) return true;
  ++stats.fd_checks;

  std::vector<double> dummy_grad(x.size(), 0.0);
  bool non_native = false;
  auto eval_f = [&](const std::vector<double>& p, double& out) -> bool {
    try {
      if (jit_only) {
        const int64_t bi = jit_code ? jit_code->interp_runs() : 0;
        const int64_t bj = jit_code ? jit_code->jit_runs() : 0;
        out = joint ? r.gradient(p.data(), 1.0, dummy_grad.data())
                    : r.forward(p.data());
        if (jit_code) {
          stats.jit_native_runs += jit_code->jit_runs() - bj;
          if (jit_code->interp_runs() > bi || jit_code->jit_runs() == bj) {
            non_native = true;
            return false;
          }
        }
      } else {
        out = r.forward_double(p.data());
      }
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
      if (non_native) {
        reason = label + ": FD evaluation fell back to interpreter";
        return false;
      }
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
  const bool hoisted_unary =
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

  // Compile unoptimized and optimized modules (AD + Core + Interp/JIT).
  auto unopt_cp = compile_module(gc.m, gc.fn, gc.use_joint_ad, cfg.enable_jit,
                                 cfg.jit_only, "unopt", err, stats);
  if (!unopt_cp) return fail_case(err, nullptr, &opt_mod);

  auto opt_cp = compile_module(opt_mod, gc.fn, gc.use_joint_ad, cfg.enable_jit,
                               cfg.jit_only, "opt", err, stats);
  if (!opt_cp) return fail_case(err, nullptr, &opt_mod);

  const uint64_t pt_uid = static_cast<uint64_t>(case_idx) + 1ULL;
  Rng pt_rng(cfg.seed ^ (pt_uid * 0x517cc1b727220a95ULL));
  const std::vector<EvalPoint> pts = make_eval_points(gc, pt_rng);

  auto run_jit_checked = [&](CompiledProgram& cp, const std::vector<double>& x,
                             const std::string& label, EvalOutcome& out,
                             bool run_double = false, double seed = 1.0) {
    const int64_t before_jit = cp.jit_code->jit_runs();
    const int64_t before_interp = cp.jit_code->interp_runs();
    out = run_eval(*cp.jit_runner, cp.joint, x, run_double, seed);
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

    if (cfg.jit_only) {
      EvalOutcome unopt_jit, opt_jit;
      if (!run_jit_checked(*unopt_cp, pt.x, pt.label + " (unopt)", unopt_jit,
                           false)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!run_jit_checked(*opt_cp, pt.x, pt.label + " (opt)", opt_jit,
                           false)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (unopt_jit.threw) ++stats.unopt_throws;
      if (!check_unopt_vs_opt(unopt_jit, opt_jit, gc.opt_rtol,
                              pt.label + " (jit-only)", err, false, false,
                              hoisted_unary) &&
          !verify_uncontracted_fma_match(
              unopt_jit, opt_jit, *opt_cp, gc.fn, pt.x, gc.opt_rtol, false, 1.0,
              pt.label + " (jit-only)", hoisted_unary, err)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (pt.is_smooth) {
        if (!check_reverse_ad_vs_fd(*unopt_cp->jit_runner, unopt_jit, pt.x,
                                    gc.param_active, pt.label + " (unopt-jit)",
                                    err, stats, true, unopt_cp->joint,
                                    unopt_cp->jit_code.get())) {
          return fail_case(err, &pt, &opt_mod);
        }
        if (!check_reverse_ad_vs_fd(*opt_cp->jit_runner, opt_jit, pt.x,
                                    gc.param_active, pt.label + " (opt-jit)",
                                    err, stats, true, opt_cp->joint,
                                    opt_cp->jit_code.get())) {
          return fail_case(err, &pt, &opt_mod);
        }
        // Exercise extreme/edge adjoint seeds on smooth joint-AD points.
        if (gc.use_joint_ad && pt.label == "smooth_0") {
          static const double kEdgeSeeds[] = {-0.0, 2.5, kInf, -kInf, kNaN};
          for (double s : kEdgeSeeds) {
            EvalOutcome us, os;
            if (!run_jit_checked(*unopt_cp, pt.x, pt.label + " (unopt-seed)",
                                 us, false, s) ||
                !run_jit_checked(*opt_cp, pt.x, pt.label + " (opt-seed)", os,
                                 false, s)) {
              return fail_case(err, &pt, &opt_mod);
            }
            if (!check_unopt_vs_opt(us, os, gc.opt_rtol,
                                    pt.label + " (edge-seed)", err, false,
                                    false, hoisted_unary) &&
                !verify_uncontracted_fma_match(
                    us, os, *opt_cp, gc.fn, pt.x, gc.opt_rtol, false, s,
                    pt.label + " (edge-seed)", hoisted_unary, err)) {
              return fail_case(err, &pt, &opt_mod);
            }
          }
        }
      }
      continue;
    }

    const EvalOutcome unopt_interp =
        run_eval(*unopt_cp->interp, unopt_cp->joint, pt.x, true);
    const EvalOutcome opt_interp =
        run_eval(*opt_cp->interp, opt_cp->joint, pt.x, true);

    if (unopt_interp.threw) ++stats.unopt_throws;

    // 1. Unoptimized vs Optimized (Interpreter).
    if (!check_unopt_vs_opt(unopt_interp, opt_interp, gc.opt_rtol,
                            pt.label + " (interp)", err, false, false,
                            hoisted_unary) &&
        !verify_uncontracted_fma_match(
            unopt_interp, opt_interp, *opt_cp, gc.fn, pt.x, gc.opt_rtol, true,
            1.0, pt.label + " (interp)", hoisted_unary, err)) {
      return fail_case(err, &pt, &opt_mod);
    }

    // 2. Interpreter vs JIT bit-identity on Unoptimized.
    EvalOutcome unopt_jit, opt_jit;
    if (unopt_cp->jit_compiled) {
      if (!run_jit_checked(*unopt_cp, pt.x, pt.label + " (unopt)", unopt_jit)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!check_interp_vs_jit(unopt_interp, unopt_jit, pt.label + " (unopt)",
                               err)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }

    // 3. Interpreter vs JIT bit-identity on Optimized.
    if (opt_cp->jit_compiled) {
      if (!run_jit_checked(*opt_cp, pt.x, pt.label + " (opt)", opt_jit)) {
        return fail_case(err, &pt, &opt_mod);
      }
      if (!check_interp_vs_jit(opt_interp, opt_jit, pt.label + " (opt)", err)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }

    // 4. Direct Unoptimized-JIT vs Optimized-JIT differential check.
    if (unopt_cp->jit_compiled && opt_cp->jit_compiled) {
      if (!check_unopt_vs_opt(unopt_jit, opt_jit, gc.opt_rtol,
                              pt.label + " (jit)", err, false, false,
                              hoisted_unary) &&
          !verify_uncontracted_fma_match(
              unopt_jit, opt_jit, *opt_cp, gc.fn, pt.x, gc.opt_rtol, false, 1.0,
              pt.label + " (jit)", hoisted_unary, err)) {
        return fail_case(err, &pt, &opt_mod);
      }
    }

    // 5. Reverse AD vs Central Finite Differences on smooth interior points.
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

// ---------------------------------------------------------------------------
// Corpus-seeded real-model + High-IR structural perturbation fuzzing.

enum class MutationKind : int {
  None = 0,
  WrapParamIf = 1,
  OffsetLoopAppend = 2,
  AliasAndBroadcast = 3,
  EmptyVecAndConcat = 4,
  DomainCheckIndex = 5,
  DuplicateTargetAdd = 6,
  Count_ = 7,
};

const char* mutation_name(MutationKind k) {
  switch (k) {
    case MutationKind::None:
      return "none";
    case MutationKind::WrapParamIf:
      return "wrap_param_if";
    case MutationKind::OffsetLoopAppend:
      return "offset_loop_append";
    case MutationKind::AliasAndBroadcast:
      return "alias_and_broadcast";
    case MutationKind::EmptyVecAndConcat:
      return "empty_vec_and_concat";
    case MutationKind::DomainCheckIndex:
      return "domain_check_index";
    case MutationKind::DuplicateTargetAdd:
      return "duplicate_target_add";
    case MutationKind::Count_:
      break;
  }
  return "?";
}

// Applies a semantically valid structural perturbation to a lowered High-IR
// log_prob function before optimization passes run. Both the unoptimized and
// optimized arms invoke the exact same mutation.
void apply_high_ir_mutation(Module& m, uint32_t fn, MutationKind kind,
                            uint64_t seed) {
  if (kind == MutationKind::None || fn >= m.functions.size()) return;
  const Function& f = m.functions[fn];
  if (f.params.empty()) return;
  const ValueId p_raw = f.params[0];
  const Type pt = m.type(p_raw);
  if (pt.elem != Elem::F64 || pt.rank != 1 || pt.size() <= 0) return;

  Rng rng(seed);
  Builder b(m);
  const RegionId body = f.body;
  b.set_region(body);

  // Extract a live parameter element in scope at the end of `body`.
  const int32_t p_len = static_cast<int32_t>(pt.size());
  const int32_t pick_idx = static_cast<int32_t>(rng.uniform_int(0, p_len - 1));
  const ValueId p0 = b.extract(p_raw, {b.constant_i32(pick_idx)});

  switch (kind) {
    case MutationKind::WrapParamIf: {
      const double thresh = rng.uniform_real(-0.25, 0.25);
      const ValueId cond = b.cmp(CmpOp::Gt, p0, b.constant(thresh));
      const auto res = b.if_else(
          cond,
          [&]() {
            return std::vector<ValueId>{b.binary(BinaryOp::Mul, b.constant(0.1),
                                                 b.unary(UnaryOp::Tanh, p0))};
          },
          [&]() {
            return std::vector<ValueId>{
                b.binary(BinaryOp::Mul, b.constant(-0.05),
                         b.unary(UnaryOp::Square, b.unary(UnaryOp::Tanh, p0)))};
          });
      b.target_add(res[0]);
      break;
    }
    case MutationKind::OffsetLoopAppend: {
      const int32_t lo = static_cast<int32_t>(rng.uniform_int(2, 5));
      const int32_t hi = lo + static_cast<int32_t>(rng.uniform_int(2, 5));
      const ValueId two = b.constant_i32(2);
      const ValueId three = b.constant_i32(3);
      const auto acc = b.for_loop(
          b.constant_i32(lo), b.constant_i32(hi), {b.constant(0.0)},
          [&](ValueId iv, const std::vector<ValueId>& cur) {
            const ValueId q = b.binary(BinaryOp::IDiv, iv, two);
            const ValueId rem = b.binary(BinaryOp::IMod, iv, three);
            const ValueId s =
                b.cast(CastOp::ToF64, b.binary(BinaryOp::IAdd, q, rem));
            const ValueId term =
                b.binary(BinaryOp::Mul, b.unary(UnaryOp::Tanh, p0),
                         b.binary(BinaryOp::Mul, s, b.constant(0.01)));
            return std::vector<ValueId>{b.binary(BinaryOp::Add, cur[0], term)};
          });
      b.target_add(acc[0]);
      break;
    }
    case MutationKind::AliasAndBroadcast: {
      const ValueId cpy = b.emit1(OpKind::Copy, 0, {p0}, m.type(p0));
      const ValueId bc = b.broadcast(cpy, Type::vec(6));
      const ValueId mat = b.reshape(bc, Type::mat(2, 3));
      const ValueId flat = b.reshape(mat, Type::vec(6));
      const ValueId shifted =
          b.fma(flat, b.broadcast(b.constant(0.05), Type::vec(6)),
                b.broadcast(b.constant(0.1), Type::vec(6)));
      b.target_add(b.reduce(ReduceOp::Sum, b.unary(UnaryOp::Tanh, shifted)));
      break;
    }
    case MutationKind::EmptyVecAndConcat: {
      const ValueId empty = b.broadcast(b.constant(0.0), Type::vec(0));
      const ValueId empty_sum = b.reduce(ReduceOp::Sum, empty);
      const ValueId single =
          b.broadcast(b.unary(UnaryOp::Tanh, p0), Type::vec(1));
      const ValueId cat = b.concat({empty, single});
      const auto zt = b.for_loop(
          b.constant_i32(4), b.constant_i32(3), {empty_sum},
          [&](ValueId, const std::vector<ValueId>& cur) {
            return std::vector<ValueId>{b.binary(BinaryOp::Add, cur[0], p0)};
          });
      b.target_add(
          b.binary(BinaryOp::Add, zt[0], b.reduce(ReduceOp::Sum, cat)));
      break;
    }
    case MutationKind::DomainCheckIndex: {
      const ValueId bounded =
          b.binary(BinaryOp::Add,
                   b.binary(BinaryOp::Mul, b.unary(UnaryOp::InvLogit, p0),
                            b.constant(2.0)),
                   b.constant(1.5));
      const ValueId idx = b.cast(CastOp::ToI32, bounded);
      const ValueId chk = b.check_index(idx, 4, "vector[uni] indexing");
      const ValueId table = b.constant_vec({0.01, 0.02, 0.03, 0.04});
      const ValueId picked =
          b.extract(table, {b.binary(BinaryOp::ISub, chk, b.constant_i32(1))});
      b.target_add(b.binary(BinaryOp::Mul, picked, b.unary(UnaryOp::Tanh, p0)));
      break;
    }
    case MutationKind::DuplicateTargetAdd: {
      const ValueId t = b.unary(UnaryOp::Tanh, p0);
      const ValueId sq = b.unary(UnaryOp::Square, t);
      b.target_add(b.binary(BinaryOp::Mul, sq, b.constant(0.02)));
      b.target_add(b.binary(BinaryOp::Mul, sq, b.constant(-0.01)));
      break;
    }
    case MutationKind::None:
    case MutationKind::Count_:
      break;
  }
}

std::string read_text_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

int run_corpus_fuzz(const FuzzConfig& cfg, FuzzStats& stats) {
  namespace fs = std::filesystem;
  const auto t0 = std::chrono::steady_clock::now();
  struct CorpusEntry {
    std::string name;
    fs::path mir_path;
    fs::path data_path;
    double opt_rtol = 1e-8;
  };
  std::vector<CorpusEntry> entries;
  const std::string corpus_label =
      !cfg.corpus_manifest.empty() ? cfg.corpus_manifest : cfg.corpus_dir;

  if (!cfg.corpus_manifest.empty()) {
    std::ifstream in(cfg.corpus_manifest);
    if (!in) {
      std::fprintf(stderr, "corpus manifest cannot be opened: %s\n",
                   cfg.corpus_manifest.c_str());
      return 2;
    }
    std::string line;
    size_t line_no = 0;
    while (std::getline(in, line)) {
      ++line_no;
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      const size_t t1 = line.find('\t');
      const size_t t2 = (t1 == std::string::npos) ? std::string::npos
                                                  : line.find('\t', t1 + 1);
      const size_t t3 = (t2 == std::string::npos) ? std::string::npos
                                                  : line.find('\t', t2 + 1);
      if (t1 == std::string::npos || t2 == std::string::npos ||
          (t3 != std::string::npos &&
           line.find('\t', t3 + 1) != std::string::npos)) {
        std::fprintf(stderr,
                     "invalid corpus manifest line %zu (expected "
                     "name\\tmir_path\\tdata_path[\\topt_rel_tol]): %s\n",
                     line_no, cfg.corpus_manifest.c_str());
        return 2;
      }
      CorpusEntry ce;
      ce.name = line.substr(0, t1);
      ce.mir_path = line.substr(t1 + 1, t2 - t1 - 1);
      const std::string dp = (t3 == std::string::npos)
                                 ? line.substr(t2 + 1)
                                 : line.substr(t2 + 1, t3 - t2 - 1);
      if (!dp.empty()) ce.data_path = dp;
      if (t3 != std::string::npos) {
        const std::string tol_s = line.substr(t3 + 1);
        if (!tol_s.empty()) {
          errno = 0;
          char* end = nullptr;
          const double tol = std::strtod(tol_s.c_str(), &end);
          if (errno != 0 || end == tol_s.c_str() || *end != '\0' ||
              !std::isfinite(tol) || tol <= 0.0 || tol >= 1.0) {
            std::fprintf(
                stderr,
                "invalid corpus manifest opt_rel_tol at line %zu: '%s'\n",
                line_no, tol_s.c_str());
            return 2;
          }
          ce.opt_rtol = tol;
        }
      }
      if (ce.name.empty() || ce.mir_path.empty() ||
          !fs::is_regular_file(ce.mir_path)) {
        std::fprintf(stderr,
                     "invalid corpus manifest entry at line %zu "
                     "(missing mir file '%s')\n",
                     line_no, ce.mir_path.string().c_str());
        return 2;
      }
      if (!ce.data_path.empty() && !fs::is_regular_file(ce.data_path)) {
        std::fprintf(stderr,
                     "invalid corpus manifest entry at line %zu "
                     "(missing data file '%s')\n",
                     line_no, ce.data_path.string().c_str());
        return 2;
      }
      entries.push_back(std::move(ce));
    }
  } else {
    const fs::path root(cfg.corpus_dir);
    if (!fs::exists(root) || !fs::is_directory(root)) {
      std::fprintf(stderr, "corpus dir does not exist: %s\n",
                   cfg.corpus_dir.c_str());
      return 2;
    }
    std::vector<fs::path> mir_files;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
      if (entry.is_regular_file() && entry.path().extension() == ".mir")
        mir_files.push_back(entry.path());
    }
    std::sort(mir_files.begin(), mir_files.end());
    entries.reserve(mir_files.size());
    for (auto& p : mir_files) {
      std::string name = p.stem().string();
      fs::path dp = p.parent_path() / (name + ".json");
      entries.push_back({std::move(name), std::move(p), std::move(dp)});
    }
  }
  if (cfg.corpus_limit > 0 &&
      static_cast<int>(entries.size()) > cfg.corpus_limit) {
    entries.resize(static_cast<size_t>(cfg.corpus_limit));
  }

  const bool use_jit = cfg.enable_jit && jit_available();
  if (cfg.jit_only && !use_jit) {
    std::fprintf(stderr, "--jit-only requires active JIT\n");
    return 2;
  }
  const bool run_interp = !cfg.jit_only;
  const char* mode_name =
      cfg.jit_only ? "jit-only" : (use_jit ? "4way" : "interp-only");

  int models_tested = 0;
  int models_skipped = 0;
  int mutations_run = 0;
  int64_t interp_runs = 0;
  for (size_t mi = 0; mi < entries.size(); ++mi) {
    const fs::path& mir_path = entries[mi].mir_path;
    const std::string& model_name = entries[mi].name;
    const fs::path& data_path = entries[mi].data_path;
    const double opt_rtol = entries[mi].opt_rtol;
    const std::string mir_text = read_text_file(mir_path);
    DataMap dm;
    if (!data_path.empty() && fs::exists(data_path)) {
      try {
        dm = DataMap::from_json_file(data_path.string());
      } catch (const std::exception& e) {
        std::printf("EXCLUDED [model=%s reason=bad_data_json] %s\n",
                    model_name.c_str(), e.what());
        ++models_skipped;
        continue;
      }
    }

    // Build mutation list: unmutated model first, then `cfg.mutations`
    // deterministic structural perturbations.
    std::vector<MutationKind> muts{MutationKind::None};
    Rng mut_rng(cfg.seed ^
                (static_cast<uint64_t>(mi + 1) * 0x9e3779b97f4a7c15ULL));
    for (int k = 0; k < cfg.mutations; ++k) {
      const int id = static_cast<int>(
          mut_rng.uniform_int(1, static_cast<int>(MutationKind::Count_) - 1));
      muts.push_back(static_cast<MutationKind>(id));
    }

    bool any_ok = false;
    for (size_t ki = 0; ki < muts.size(); ++ki) {
      const MutationKind mut = muts[ki];
      const uint64_t mut_seed =
          cfg.seed ^ ((static_cast<uint64_t>(mi + 1) << 16) + ki);
      CompileOptions u_opt;
      u_opt.optimize_ir = false;
      u_opt.unique_rows = false;
      u_opt.outline_parfor = false;
      u_opt.pre_opt_hook = [mut, mut_seed, &model_name](Module& m,
                                                        uint32_t fn) {
        apply_high_ir_mutation(m, fn, mut, mut_seed);
        std::string verr;
        if (!verify_or_report(m, IrStage::High, model_name.c_str(), verr))
          throw std::runtime_error("invalid mutation: " + verr);
        PassOptions none;
        none.const_fold = none.licm = none.cse = none.dce = false;
        pass_inline_stdlib_densities(m, fn, none);
      };
      CompileOptions o_opt;
      o_opt.optimize_ir = true;
      o_opt.pre_opt_hook = [mut, mut_seed](Module& m, uint32_t fn) {
        apply_high_ir_mutation(m, fn, mut, mut_seed);
      };

      CompiledModel u_cm, o_cm;
      bool u_ok = false, o_ok = false;
      bool u_expected_excl = false, o_expected_excl = false;
      std::string u_err, o_err;
      try {
        u_cm = compile_model(mir_text, dm, /*seed=*/1, u_opt);
        u_ok = true;
      } catch (const CompileError& e) {
        u_expected_excl = true;
        u_err = e.what();
      } catch (const std::domain_error& e) {
        u_expected_excl = true;
        u_err = std::string("domain_error: ") + e.what();
      } catch (const std::exception& e) {
        u_err = std::string(typeid(e).name()) + ": " + e.what();
      }
      try {
        o_cm = compile_model(mir_text, dm, /*seed=*/1, o_opt);
        o_ok = true;
      } catch (const CompileError& e) {
        o_expected_excl = true;
        o_err = e.what();
      } catch (const std::domain_error& e) {
        o_expected_excl = true;
        o_err = std::string("domain_error: ") + e.what();
      } catch (const std::exception& e) {
        o_err = std::string(typeid(e).name()) + ": " + e.what();
      }
      if (!u_ok || !o_ok) {
        static const char* const kKnownCorpusExclusions[] = {
            "block_negative_extent",    "gqconst",
            "interp_fallback_ode",      "structured_ragged_matvec_mismatch",
            "view_island_flat_array",   "view_matrix_ternary_mismatch",
            "viewc_cholesky_zero_rect", "viewc_eigen_zero_rect",
            "wapar_both_error",         "wapar_lp_error",
        };
        const bool is_missing_data =
            (data_path.empty() || !fs::exists(data_path)) &&
            u_err.find("missing data for ") == 0;
        bool is_known_excl = false;
        for (const char* name : kKnownCorpusExclusions) {
          if (model_name == name) {
            is_known_excl = true;
            break;
          }
        }
        if (ki == 0 && u_expected_excl && o_expected_excl && u_err == o_err &&
            (is_missing_data || is_known_excl)) {
          std::printf("EXCLUDED [model=%s reason=%s] %s\n", model_name.c_str(),
                      is_missing_data ? "missing_data_json" : "known_fixture",
                      u_err.c_str());
          break;
        }
        ++failures;
        ++stats.cases_failed;
        std::printf("FAIL [model=%s seed=%" PRIu64
                    " mutation=%s] %s compile failed (unopt=%s, opt=%s)\n",
                    model_name.c_str(), mut_seed, mutation_name(mut),
                    (u_ok != o_ok) ? "asymmetric" : "unexpected",
                    u_ok ? "ok" : u_err.c_str(), o_ok ? "ok" : o_err.c_str());
        if (ki == 0) break;
        continue;
      }
      const bool u_has_ad = u_cm.program.program &&
                            (u_cm.program.program->ad.fwdbwd_fn != kNone ||
                             u_cm.program.program->ad.fwd_fn != kNone);
      const bool o_has_ad = o_cm.program.program &&
                            (o_cm.program.program->ad.fwdbwd_fn != kNone ||
                             o_cm.program.program->ad.fwd_fn != kNone);
      if (!u_has_ad || !o_has_ad) {
        if (ki == 0 && !u_has_ad && !o_has_ad) {
          std::printf("EXCLUDED [model=%s reason=no_ad_program]\n",
                      model_name.c_str());
          break;
        }
        ++failures;
        ++stats.cases_failed;
        std::printf("FAIL [model=%s seed=%" PRIu64
                    " mutation=%s] missing AD program (unopt=%d, opt=%d)\n",
                    model_name.c_str(), mut_seed, mutation_name(mut),
                    u_has_ad ? 1 : 0, o_has_ad ? 1 : 0);
        if (ki == 0) break;
        continue;
      }

      any_ok = true;
      ++mutations_run;
      ++stats.cases_run;

      const auto& u_prog = u_cm.program.program;
      const auto& o_prog = o_cm.program.program;
      const bool u_joint = (u_prog->ad.fwdbwd_fn != kNone);
      const bool o_joint = (o_prog->ad.fwdbwd_fn != kNone);

      std::unique_ptr<InterpRunner> u_interp, o_interp;
      if (run_interp) {
        u_interp = std::make_unique<InterpRunner>(*u_prog->module, u_prog->ad,
                                                  u_prog->plain_fn);
        o_interp = std::make_unique<InterpRunner>(*o_prog->module, o_prog->ad,
                                                  o_prog->plain_fn);
      }

      auto attach_jit = [&](const std::shared_ptr<const StanLirProgram>& prog,
                            const char* tag, bool joint,
                            std::unique_ptr<InterpRunner>& runner,
                            std::shared_ptr<const JitRunner>& code,
                            std::string& fallback_out) -> bool {
        fallback_out.clear();
        if (!prog || !prog->module) return false;
        runner = std::make_unique<InterpRunner>(*prog->module, prog->ad,
                                                prog->plain_fn);
        JitPolicy pol;
        pol.mode = JitMode::Force;
        pol.compile = JitCompile::Inline;
        pol.count_runs = true;
        JitEntries ent;
        if (joint) {
          ent.fwd = prog->ad.fwdbwd_fn;
          ent.bwd = kNone;
        } else {
          ent.fwd = prog->ad.fwd_fn;
          ent.bwd = prog->ad.bwd_fn;
        }
        code = JitRunner::compile(*prog->module, ent, pol, tag);
        if (!code || !code->compiled()) {
          fallback_out = code ? code->fallback() : "(null)";
          std::printf("  JIT fallback [%s]: %s (ops=%zu operands=%zu)\n", tag,
                      fallback_out.c_str(), prog->module->num_ops(),
                      prog->module->operands.size());
          return false;
        }
        runner->set_jit(code);
        ++stats.jit_compiles;
        return true;
      };

      std::unique_ptr<InterpRunner> u_jit, o_jit;
      std::shared_ptr<const JitRunner> u_code, o_code;
      bool u_jit_ok = false, o_jit_ok = false;
      if (use_jit) {
        std::string u_fb, o_fb;
        u_jit_ok =
            attach_jit(u_prog, "corpus_unopt", u_joint, u_jit, u_code, u_fb);
        o_jit_ok =
            attach_jit(o_prog, "corpus_opt", o_joint, o_jit, o_code, o_fb);
        // Unoptimized lowering can legitimately exceed STANLI_JIT_MAX_IR_BYTES
        // on large nested-loop models; keep fuzzing corpus_opt JIT + both
        // interpreters instead of failing the model.
        const bool u_expected_skip = !u_jit_ok && u_fb == "too_large";
        if ((!u_jit_ok && !u_expected_skip) || !o_jit_ok) {
          ++failures;
          ++stats.cases_failed;
          std::printf("FAIL [model=%s seed=%" PRIu64
                      " mutation=%s] JIT compile failed (unopt=%s opt=%s)\n",
                      model_name.c_str(), mut_seed, mutation_name(mut),
                      u_jit_ok ? "ok" : u_fb.c_str(),
                      o_jit_ok ? "ok" : o_fb.c_str());
          continue;
        }
      }

      const size_t P =
          static_cast<size_t>(std::max<int64_t>(0, u_cm.n_unconstrained));
      Rng pt_rng(mut_seed ^ 0x517cc1b727220a95ULL);
      std::vector<EvalPoint> pts;
      pts.push_back({"origin", std::vector<double>(P, 0.0), false});
      for (int p = 0; p < 2; ++p) {
        EvalPoint ep;
        ep.label = "interior_" + std::to_string(p);
        ep.is_smooth = true;
        ep.x.resize(P);
        for (size_t i = 0; i < P; ++i) ep.x[i] = pt_rng.uniform_real(-0.5, 0.5);
        pts.push_back(std::move(ep));
      }
      if (P > 0) {
        std::vector<double> nz(P, -0.0);
        pts.push_back({"neg_zero", std::move(nz), false});
        std::vector<double> nan_x(P, 0.1);
        nan_x[0] = kNaN;
        pts.push_back({"inject_nan", std::move(nan_x), false});
      }

      for (const EvalPoint& pt : pts) {
        ++stats.total_evals;
        const bool is_nan_pt = (pt.label == "inject_nan");
        std::string reason;

        EvalOutcome u_interp_out, o_interp_out;
        if (run_interp) {
          u_interp_out = run_eval(*u_interp, u_joint, pt.x, true);
          o_interp_out = run_eval(*o_interp, o_joint, pt.x, true);
          interp_runs += 2;
          if (!check_unopt_vs_opt(u_interp_out, o_interp_out, opt_rtol,
                                  pt.label + " (corpus-interp)", reason,
                                  /*allow_invalid_arg=*/true,
                                  /*allow_eval_error=*/is_nan_pt)) {
            ++failures;
            ++stats.cases_failed;
            std::printf("FAIL [model=%s seed=%" PRIu64
                        " mutation=%s point=%s] %s\n",
                        model_name.c_str(), mut_seed, mutation_name(mut),
                        pt.label.c_str(), reason.c_str());
            break;
          }
        }

        if (use_jit) {
          const int64_t uj0 = u_jit_ok ? u_code->jit_runs() : 0;
          const int64_t ui0 = u_jit_ok ? u_code->interp_runs() : 0;
          const int64_t oj0 = o_code->jit_runs(), oi0 = o_code->interp_runs();
          EvalOutcome u_jit_out;
          if (u_jit_ok) {
            u_jit_out = run_eval(*u_jit, u_joint, pt.x, false);
            stats.jit_native_runs += u_code->jit_runs() - uj0;
          }
          const EvalOutcome o_jit_out = run_eval(*o_jit, o_joint, pt.x, false);
          stats.jit_native_runs += o_code->jit_runs() - oj0;
          if ((u_jit_ok &&
               (u_code->jit_runs() == uj0 || u_code->interp_runs() > ui0)) ||
              o_code->jit_runs() == oj0 || o_code->interp_runs() > oi0) {
            ++failures;
            ++stats.cases_failed;
            std::printf("FAIL [model=%s seed=%" PRIu64
                        " mutation=%s point=%s] non-native JIT execution\n",
                        model_name.c_str(), mut_seed, mutation_name(mut),
                        pt.label.c_str());
            break;
          }
          if (run_interp) {
            if (!check_interp_vs_jit(o_interp_out, o_jit_out,
                                     pt.label + " (corpus-opt)", reason,
                                     /*allow_invalid_arg=*/true,
                                     /*allow_eval_error=*/is_nan_pt) ||
                (u_jit_ok &&
                 !check_interp_vs_jit(u_interp_out, u_jit_out,
                                      pt.label + " (corpus-unopt)", reason,
                                      /*allow_invalid_arg=*/true,
                                      /*allow_eval_error=*/is_nan_pt))) {
              ++failures;
              ++stats.cases_failed;
              std::printf("FAIL [model=%s seed=%" PRIu64
                          " mutation=%s point=%s] %s\n",
                          model_name.c_str(), mut_seed, mutation_name(mut),
                          pt.label.c_str(), reason.c_str());
              break;
            }
          }
          if (u_jit_ok &&
              !check_unopt_vs_opt(u_jit_out, o_jit_out, opt_rtol,
                                  pt.label + " (corpus-jit)", reason,
                                  /*allow_invalid_arg=*/true,
                                  /*allow_eval_error=*/is_nan_pt)) {
            ++failures;
            ++stats.cases_failed;
            std::printf("FAIL [model=%s seed=%" PRIu64
                        " mutation=%s point=%s] %s\n",
                        model_name.c_str(), mut_seed, mutation_name(mut),
                        pt.label.c_str(), reason.c_str());
            break;
          }
        }
      }
    }
    if (any_ok)
      ++models_tested;
    else
      ++models_skipped;
  }

  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::printf("test_stanlir_fuzzer (corpus): src=%s mode=%s seed=%" PRIu64
              " models=%d skipped=%d runs=%d failed=%d evals=%" PRId64
              " jit_runs=%" PRId64 " interp_runs=%" PRId64 " elapsed=%.2fs\n",
              corpus_label.c_str(), mode_name, cfg.seed, models_tested,
              models_skipped, mutations_run, stats.cases_failed,
              stats.total_evals, stats.jit_native_runs, interp_runs, elapsed);
  if (models_tested == 0) {
    ++failures;
    ++stats.cases_failed;
    std::printf("FAIL corpus=%s executed 0 models (skipped=%d)\n",
                corpus_label.c_str(), models_skipped);
  }
  // Negative self-check: unrelated nonfinite lp / "gather" label MUST NOT
  // bypass NaN-vs-Inf mismatch when hoist_unary_past_gather did not fire.
  {
    EvalOutcome u, o;
    u.lp = kInf;
    o.lp = kInf;
    u.grad = {kNaN};
    o.grad = {kInf};
    std::string neg_err;
    if (check_unopt_vs_opt(u, o, 1e-9, "gather_negative_check", neg_err, false,
                           false, /*hoisted_unary_past_gather=*/false)) {
      ++failures;
      std::fprintf(stderr,
                   "FAIL fuzzer self-check: NaN-vs-Inf bypassed without "
                   "hoist_unary_past_gather\n");
    }
  }
  return finish("test_stanlir_fuzzer");
}

void print_usage() {
  std::printf(
      "Usage: test_stanlir_fuzzer [options]\n"
      "  --seed N      PRNG seed (default: 42)\n"
      "  --cases N     number of random programs to test (default: 80)\n"
      "  --case K      run only single case index K (reproducer replay)\n"
      "  --max-ops N   max body ops for DAG cases (default: 24)\n"
      "  --jit-only    compare unopt-JIT vs opt-JIT directly (no interp)\n"
      "  --corpus-dir D  fuzz real .mir/.json models in directory D\n"
      "  --corpus-manifest P fuzz TSV manifest "
      "(name\\tmir_path\\tdata_path[\\topt_rel_tol])\n"
      "  --mutations N   IR perturbations per corpus model (default: 2)\n"
      "  --corpus-limit N max corpus models to run (0 = all)\n"
      "  --no-jit      skip JIT comparisons\n"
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
  std::setvbuf(stdout, nullptr, _IONBF, 0);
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
    } else if (arg == "--jit-only") {
      cfg.jit_only = true;
      cfg.enable_jit = true;
    } else if (arg == "--corpus-dir") {
      cfg.corpus_dir = next_arg("--corpus-dir");
    } else if (arg == "--corpus-manifest") {
      cfg.corpus_manifest = next_arg("--corpus-manifest");
    } else if (arg == "--mutations") {
      cfg.mutations =
          parse_int_arg("--mutations", next_arg("--mutations"), 0, 64);
    } else if (arg == "--corpus-limit") {
      cfg.corpus_limit = parse_int_arg("--corpus-limit",
                                       next_arg("--corpus-limit"), 0, INT_MAX);
    } else if (arg == "--no-jit") {
      cfg.enable_jit = false;
      cfg.jit_only = false;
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

  if (!cfg.corpus_dir.empty() && !cfg.corpus_manifest.empty()) {
    std::fprintf(stderr,
                 "--corpus-dir and --corpus-manifest are mutually exclusive\n");
    return 2;
  }
  if (!cfg.corpus_dir.empty() || !cfg.corpus_manifest.empty()) {
    return run_corpus_fuzz(cfg, stats);
  }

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
  const char* jit_status =
      !cfg.enable_jit
          ? "disabled"
          : (jit_available() ? (cfg.jit_only ? "jit-only" : "active")
                             : "unavailable");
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

  // Negative self-check: unrelated nonfinite lp / "gather" label MUST NOT
  // bypass NaN-vs-Inf mismatch when hoist_unary_past_gather did not fire.
  {
    EvalOutcome u, o;
    u.lp = kInf;
    o.lp = kInf;
    u.grad = {kNaN};
    o.grad = {kInf};
    std::string neg_err;
    if (check_unopt_vs_opt(u, o, 1e-9, "gather_negative_check", neg_err, false,
                           false, /*hoisted_unary_past_gather=*/false)) {
      ++failures;
      std::fprintf(stderr,
                   "FAIL fuzzer self-check: NaN-vs-Inf bypassed without "
                   "hoist_unary_past_gather\n");
    }
  }
  return finish("test_stanlir_fuzzer");
}
