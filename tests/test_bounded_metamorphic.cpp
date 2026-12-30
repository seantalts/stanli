// Metamorphic Producer x Consumer x Context test suite for bounded runtime
// containers and runtime slices.
//
// For every cell, builds two Stan programs:
//   - Oracle (static): compile-time indices/sizes with exact-length backing
//     containers (zero bounded paths, zero padding).
//   - Target (runtime + poisoned tails): runtime-hidden indices/sizes and
//     backing containers padded outside the active region with large sentinel
//     values (negative sentinels for positive-domain tests).
//
// Evaluates both programs in interpreter and native JIT (when available) under
// STANLI_VERIFY_IR=1 and STANLI_POISON_SCRATCH=1, verifying lp, active
// gradients, and strict zero gradients on all inactive (poisoned) lanes.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/data.hpp>
#include <stanli/stanc_result.hpp>
#include <stanli/stanlir.hpp>
#include <stanli/stanlir_jit_runner.hpp>
#include <stanli/stanlir_model_runner.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace stanli;

namespace {

constexpr double kRelTol = 1e-11;
constexpr double kAbsTol = 1e-12;
constexpr double kPoisonPos = 999.123;
constexpr double kPoisonNeg = -999.456;

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
};

struct ParamSpec {
  std::string decl;
  std::vector<double> oracle_vals;
  std::vector<double> target_vals;
  // Maps each oracle param index to its index in target_vals.
  std::vector<size_t> oracle_to_target;
  // True for target indices outside the active region (gradient must be 0).
  std::vector<uint8_t> is_poison;
};

enum class Status { Pass, Refused, EvalError, SilentMismatch };

struct CaseReport {
  std::string name;
  Status status = Status::Pass;
  std::string detail;
};

std::vector<CaseReport> g_reports;
int g_pass = 0;
int g_refused = 0;
int g_eval_err = 0;
int g_mismatch = 0;

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) {
    throw std::runtime_error("stanc3: " + r.error);
  }
  return compile_model(*r.mir, DataMap::from_json(data_json));
}

Eval eval_interp(const ir::StanLirProgram& prog,
                 const std::vector<double>& params) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  return out;
}

Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& params,
              const std::string& label, bool* ran_jit = nullptr) {
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  if (!jit || !jit->compiled()) {
    throw std::runtime_error("JIT compile failed for " + label);
  }
  runner.set_jit(jit);
  Eval out;
  out.grad.assign(params.size(), 0.0);
  out.lp = runner.gradient(params.data(), 1.0, out.grad.data());
  if (ran_jit) *ran_jit = jit->jit_runs() > 0;
  return out;
}

std::string compare_evals(const std::string& tag, const Eval& oracle,
                          const Eval& target,
                          const std::vector<size_t>& map_idx,
                          const std::vector<uint8_t>& is_poison) {
  if (!std::isfinite(oracle.lp) || !std::isfinite(target.lp)) {
    std::ostringstream os;
    os << tag << " non-finite lp: oracle=" << oracle.lp
       << " target=" << target.lp;
    return os.str();
  }
  const double lp_tol = std::max(kAbsTol, kRelTol * std::fabs(oracle.lp));
  if (std::fabs(oracle.lp - target.lp) > lp_tol) {
    std::ostringstream os;
    os << std::setprecision(15) << tag << " lp mismatch: oracle=" << oracle.lp
       << " target=" << target.lp
       << " diff=" << std::fabs(oracle.lp - target.lp);
    return os.str();
  }
  for (size_t i = 0; i < map_idx.size(); ++i) {
    const size_t ti = map_idx[i];
    const double want = oracle.grad[i];
    const double got = target.grad[ti];
    const double tol = std::max(kAbsTol, kRelTol * std::fabs(want));
    if (!std::isfinite(want) || !std::isfinite(got) ||
        std::fabs(got - want) > tol) {
      std::ostringstream os;
      os << std::setprecision(15) << tag << " grad[" << i << "->t" << ti
         << "] mismatch: oracle=" << want << " target=" << got
         << " diff=" << std::fabs(got - want);
      return os.str();
    }
  }
  for (size_t ti = 0; ti < is_poison.size(); ++ti) {
    if (!is_poison[ti]) continue;
    const double got = target.grad[ti];
    if (!std::isfinite(got) || std::fabs(got) > kAbsTol) {
      std::ostringstream os;
      os << std::setprecision(15) << tag << " poisoned grad[" << ti
         << "] leaked: " << got;
      return os.str();
    }
  }
  return "";
}

void record(const std::string& name, Status st, const std::string& detail) {
  g_reports.push_back({name, st, detail});
  switch (st) {
    case Status::Pass:
      ++g_pass;
      break;
    case Status::Refused:
      ++g_refused;
      break;
    case Status::EvalError:
      ++g_eval_err;
      break;
    case Status::SilentMismatch:
      ++g_mismatch;
      break;
  }
}

void run_pair(const std::string& name, const std::string& oracle_src,
              const std::string& oracle_data,
              const std::vector<double>& oracle_p,
              const std::string& target_src, const std::string& target_data,
              const std::vector<double>& target_p,
              const std::vector<size_t>& map_idx,
              const std::vector<uint8_t>& is_poison) {
  static const char* kOnly = std::getenv("META_ONLY");
  static const char* kSkip = std::getenv("META_SKIP");
  if (kOnly && kOnly[0] && name.find(kOnly) == std::string::npos) return;
  if (kSkip && kSkip[0] && name.find(kSkip) != std::string::npos) return;
  static const bool kTrace = std::getenv("META_TRACE") != nullptr;
  if (kTrace) {
    std::fprintf(stderr, "[TRACE] %s\n", name.c_str());
    std::fflush(stderr);
  }
  // Compile & evaluate Oracle (must succeed).
  Eval o_interp, o_jit;
  try {
    const CompiledModel o_cm =
        compile_source(name + "_oracle", oracle_src, oracle_data);
    o_interp = eval_interp(*o_cm.program.program, oracle_p);
    if (ir::jit_available()) {
      bool ran = false;
      o_jit = eval_jit(*o_cm.program.program, oracle_p, name + "_o", &ran);
      if (!ran) {
        record(name, Status::EvalError, "oracle JIT did not run");
        return;
      }
    }
  } catch (const std::exception& e) {
    record(name, Status::EvalError, std::string("oracle failed: ") + e.what());
    return;
  }

  // Compile Target; classify compiler refusals explicitly.
  CompiledModel t_cm;
  try {
    t_cm = compile_source(name + "_target", target_src, target_data);
  } catch (const std::exception& e) {
    record(name, Status::Refused, e.what());
    return;
  }

  // Evaluate Target in interpreter.
  Eval t_interp;
  try {
    t_interp = eval_interp(*t_cm.program.program, target_p);
  } catch (const std::exception& e) {
    record(name, Status::EvalError,
           std::string("target interp threw: ") + e.what());
    return;
  }
  const std::string mi =
      compare_evals("interp", o_interp, t_interp, map_idx, is_poison);
  if (!mi.empty()) {
    record(name, Status::SilentMismatch, mi);
    return;
  }

  // Evaluate Target in native JIT when available.
  if (ir::jit_available()) {
    Eval t_jit;
    try {
      bool ran = false;
      t_jit = eval_jit(*t_cm.program.program, target_p, name + "_t", &ran);
      if (!ran) {
        record(name, Status::EvalError, "target JIT did not run");
        return;
      }
    } catch (const std::exception& e) {
      record(name, Status::EvalError,
             std::string("target jit threw: ") + e.what());
      return;
    }
    const std::string mj =
        compare_evals("jit", o_jit, t_jit, map_idx, is_poison);
    if (!mj.empty()) {
      record(name, Status::SilentMismatch, mj);
      return;
    }
  }

  record(name, Status::Pass, "");
}

// Helper: deterministic active values in (0.35, 1.45) — safe for log/pow/div.
double act_val(size_t i, double shift = 0.0) {
  return 0.9 + 0.35 * std::sin(0.73 * static_cast<double>(i) + 0.41 + shift) +
         0.15 * std::cos(1.17 * static_cast<double>(i) + shift);
}

// Builds a padded vector of length `cap` with active slice [lo0, lo0 + n)
// (0-based) and distinct sentinel poison outside it.
struct PaddedVec {
  std::vector<double> oracle;
  std::vector<double> target;
  std::vector<size_t> map_idx;
  std::vector<uint8_t> poison;
};

PaddedVec make_padded_vec(size_t cap, size_t lo0, size_t n, double shift = 0.0,
                          double poison_val = kPoisonNeg) {
  PaddedVec pv;
  pv.oracle.resize(n);
  pv.target.resize(cap);
  pv.map_idx.resize(n);
  pv.poison.assign(cap, 1);
  for (size_t i = 0; i < cap; ++i) {
    pv.target[i] =
        poison_val + (poison_val < 0 ? -1.0 : 1.0) * static_cast<double>(i);
  }
  for (size_t k = 0; k < n; ++k) {
    const double v = act_val(k, shift);
    pv.oracle[k] = v;
    pv.target[lo0 + k] = v;
    pv.map_idx[k] = lo0 + k;
    pv.poison[lo0 + k] = 0;
  }
  return pv;
}

// Builds a column-major padded matrix of shape (cap_r, cap_c) with active
// subblock [r0..r0+nr, c0..c0+nc) (0-based).
PaddedVec make_padded_mat(size_t cap_r, size_t cap_c, size_t r0, size_t nr,
                          size_t c0, size_t nc, double shift = 0.0,
                          double poison_val = kPoisonNeg) {
  PaddedVec pm;
  pm.oracle.resize(nr * nc);
  pm.target.resize(cap_r * cap_c);
  pm.map_idx.resize(nr * nc);
  pm.poison.assign(cap_r * cap_c, 1);
  for (size_t i = 0; i < cap_r * cap_c; ++i) {
    pm.target[i] =
        poison_val + (poison_val < 0 ? -1.0 : 1.0) * static_cast<double>(i);
  }
  for (size_t c = 0; c < nc; ++c) {
    for (size_t r = 0; r < nr; ++r) {
      const double v = act_val(r * 7 + c * 13, shift);
      pm.oracle[r + c * nr] = v;
      const size_t ti = (r0 + r) + (c0 + c) * cap_r;
      pm.target[ti] = v;
      pm.map_idx[r + c * nr] = ti;
      pm.poison[ti] = 0;
    }
  }
  return pm;
}

void append_params(std::vector<double>& dst_o, std::vector<double>& dst_t,
                   std::vector<size_t>& dst_map,
                   std::vector<uint8_t>& dst_poison, const PaddedVec& pv) {
  const size_t t_off = dst_t.size();
  dst_o.insert(dst_o.end(), pv.oracle.begin(), pv.oracle.end());
  dst_t.insert(dst_t.end(), pv.target.begin(), pv.target.end());
  for (size_t idx : pv.map_idx) dst_map.push_back(t_off + idx);
  dst_poison.insert(dst_poison.end(), pv.poison.begin(), pv.poison.end());
}

// A 1D vector producer returning an expression `expr` of length 4.
struct VecProducer {
  std::string name;
  std::string data_decl_t;
  std::string data_json_t;
  std::string param_decl_o;
  std::string param_decl_t;
  std::string prelude_t;
  std::string expr_t;
  std::vector<double> o_p;
  std::vector<double> t_p;
  std::vector<size_t> map_idx;
  std::vector<uint8_t> poison;
};

// Runtime-hidden int snippet so stanc3 / StanLIR never folds bounds away.
std::string hide_int(const std::string& var, const std::string& src,
                     const std::string& guard = "v[1]",
                     const std::string& fallback = "1") {
  return "  int " + var + " = " + src + "; if (" + guard + " > 1e9) " + var +
         " = " + fallback + ";\n";
}

std::vector<VecProducer> build_vec_producers() {
  std::vector<VecProducer> ps;
  // Standard active length n = 4, cap = 8.
  {
    const auto pv = make_padded_vec(8, 1, 4, 0.0, kPoisonNeg);
    ps.push_back({"rt_between", "int lo_in; int hi_in;",
                  R"({"lo_in": 2, "hi_in": 5})", "vector[4] v;", "vector[8] v;",
                  hide_int("lo", "lo_in") + hide_int("hi", "hi_in"), "v[lo:hi]",
                  pv.oracle, pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto pv = make_padded_vec(8, 4, 4, 0.2, kPoisonNeg);
    ps.push_back({"rt_upfrom", "int lo_in;", R"({"lo_in": 5})", "vector[4] v;",
                  "vector[8] v;", hide_int("lo", "lo_in"), "v[lo:]", pv.oracle,
                  pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto pv = make_padded_vec(8, 0, 4, 0.4, kPoisonNeg);
    ps.push_back({"rt_downfrom", "int hi_in;", R"({"hi_in": 4})",
                  "vector[4] v;", "vector[8] v;", hide_int("hi", "hi_in"),
                  "v[:hi]", pv.oracle, pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto pv = make_padded_vec(8, 2, 4, 0.6, kPoisonNeg);
    ps.push_back({"rt_segment", "int lo_in; int n_in;",
                  R"({"lo_in": 3, "n_in": 4})", "vector[4] v;", "vector[8] v;",
                  hide_int("lo", "lo_in") + hide_int("n", "n_in"),
                  "segment(v, lo, n)", pv.oracle, pv.target, pv.map_idx,
                  pv.poison});
  }
  {
    const auto pv = make_padded_vec(8, 0, 4, 0.8, kPoisonNeg);
    ps.push_back({"rt_head", "int n_in;", R"({"n_in": 4})", "vector[4] v;",
                  "vector[8] v;", hide_int("n", "n_in"), "head(v, n)",
                  pv.oracle, pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto pv = make_padded_vec(8, 4, 4, 1.0, kPoisonNeg);
    ps.push_back({"rt_tail", "int n_in;", R"({"n_in": 4})", "vector[4] v;",
                  "vector[8] v;", hide_int("n", "n_in"), "tail(v, n)",
                  pv.oracle, pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto pm = make_padded_mat(8, 3, 1, 4, 1, 1, 1.2, kPoisonNeg);
    ps.push_back({"mat_col_slice_static_c", "int lo_in; int hi_in;",
                  R"({"lo_in": 2, "hi_in": 5})", "vector[4] v;",
                  "matrix[8, 3] M;",
                  hide_int("lo", "lo_in", "M[1, 1]") +
                      hide_int("hi", "hi_in", "M[1, 1]"),
                  "M[lo:hi, 2]", pm.oracle, pm.target, pm.map_idx, pm.poison});
    ps.push_back({"mat_col_slice", "int lo_in; int hi_in; int c_in;",
                  R"({"lo_in": 2, "hi_in": 5, "c_in": 2})", "vector[4] v;",
                  "matrix[8, 3] M;",
                  hide_int("lo", "lo_in", "M[1, 1]") +
                      hide_int("hi", "hi_in", "M[1, 1]") +
                      hide_int("c", "c_in", "M[1, 1]"),
                  "M[lo:hi, c]", pm.oracle, pm.target, pm.map_idx, pm.poison});
  }
  {
    const auto pv = make_padded_vec(8, 1, 4, 1.4, kPoisonNeg);
    ps.push_back({"bounded_local_vec", "int lo_in; int hi_in;",
                  R"({"lo_in": 2, "hi_in": 5})", "vector[4] v;", "vector[8] v;",
                  hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                      "  int k = hi - lo + 1;\n  vector[k] b = v[lo:hi];\n",
                  "b", pv.oracle, pv.target, pv.map_idx, pv.poison});
  }
  {
    const auto p1 = make_padded_vec(5, 1, 2, 1.6, kPoisonNeg);
    const auto p2 = make_padded_vec(5, 2, 2, 2.1, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, p1);
    append_params(op, tp, mp, pois, p2);
    ps.push_back({"bounded_append_row",
                  "int l1_in; int h1_in; int l2_in; int h2_in;",
                  R"({"l1_in": 2, "h1_in": 3, "l2_in": 3, "h2_in": 4})",
                  "vector[2] v; vector[2] w;", "vector[5] v; vector[5] w;",
                  hide_int("l1", "l1_in") + hide_int("h1", "h1_in") +
                      hide_int("l2", "l2_in") + hide_int("h2", "h2_in"),
                  "append_row(v[l1:h1], w[l2:h2])", op, tp, mp, pois});
  }
  {
    const auto pv = make_padded_vec(8, 1, 5, 1.8, kPoisonNeg);
    // (v[2:6])[2:] -> elements [2..5] (0-based), len 4; element 1 is poisoned!
    PaddedVec ch;
    ch.oracle.assign(pv.oracle.begin() + 1, pv.oracle.end());
    ch.target = pv.target;
    ch.map_idx.assign(pv.map_idx.begin() + 1, pv.map_idx.end());
    ch.poison = pv.poison;
    ch.poison[pv.map_idx[0]] = 1;
    ps.push_back({"chained_slice", "int lo_in; int hi_in;",
                  R"({"lo_in": 2, "hi_in": 6})", "vector[4] v;", "vector[8] v;",
                  hide_int("lo", "lo_in") + hide_int("hi", "hi_in"),
                  "(v[lo:hi])[2:]", ch.oracle, ch.target, ch.map_idx,
                  ch.poison});
  }
  {
    const auto p1 = make_padded_vec(8, 1, 4, 2.0, kPoisonNeg);
    const auto p2 = make_padded_vec(8, 3, 4, 2.5, kPoisonNeg);
    // Oracle uses only v (branch flag == 1 selects v); w is all poisoned.
    std::vector<double> tp = p1.target;
    tp.insert(tp.end(), p2.target.begin(), p2.target.end());
    std::vector<uint8_t> pois = p1.poison;
    pois.insert(pois.end(), 8, 1);
    ps.push_back({"if_else_merge",
                  "int lo_in; int hi_in; int lo2_in; int hi2_in;",
                  R"({"lo_in": 2, "hi_in": 5, "lo2_in": 4, "hi2_in": 7})",
                  "vector[4] v;", "vector[8] v; vector[8] w;",
                  hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                      hide_int("lo2", "lo2_in") + hide_int("hi2", "hi2_in") +
                      "  int flag = 1; if (v[1] > 1e9) flag = 0;\n"
                      "  int k = hi - lo + 1;\n"
                      "  vector[k] b = flag > 0 ? v[lo:hi] : w[lo2:hi2];\n",
                  "b", p1.oracle, tp, p1.map_idx, pois});
  }
  return ps;
}

std::string oracle_vec_expr(const VecProducer& p) {
  if (p.name == "bounded_append_row") return "append_row(v, w)";
  return "v";
}

void sweep_unary_and_reductions(const std::vector<VecProducer>& producers) {
  struct Consumer {
    std::string name;
    std::string expr;  // uses S as the length-4 vector expression
  };
  const std::vector<Consumer> consumers = {
      {"exp", "sum(exp(S))"},
      {"log", "sum(log(S))"},
      {"sin", "sum(sin(S))"},
      {"inv_logit", "sum(inv_logit(S))"},
      {"square", "sum(square(S))"},
      {"abs", "sum(abs(S))"},
      {"to_vector", "sum(to_vector(S))"},
      {"to_row_vector", "sum(to_row_vector(S))"},
      {"to_array_1d", "sum(to_array_1d(S))"},
      {"cumulative_sum", "sum(cumulative_sum(S))"},
      {"reverse", "sum(reverse(S))"},
      {"head_2", "sum(head(S, 2))"},
      {"tail_2", "sum(tail(S, 2))"},
      {"segment_2_2", "sum(segment(S, 2, 2))"},
      {"sum", "sum(S)"},
      {"prod", "prod(S)"},
      {"mean", "mean(S)"},
      {"sd", "sd(S)"},
      {"variance", "variance(S)"},
      {"min", "min(S)"},
      {"max", "max(S)"},
      {"log_sum_exp", "log_sum_exp(S)"},
      {"dot_self", "dot_self(S)"},
      {"scalar_add_l", "sum(2.5 + S)"},
      {"scalar_add_r", "sum(S + 2.5)"},
      {"scalar_mul_l", "sum(1.7 * S)"},
      {"scalar_mul_r", "sum(S * 1.7)"},
      {"scalar_sub_l", "sum(3.2 - S)"},
      {"scalar_sub_r", "sum(S - 3.2)"},
      {"scalar_div_l", "sum(2.4 / S)"},
      {"scalar_div_r", "sum(S / 2.4)"},
  };

  auto subst = [](std::string tmpl, const std::string& rep) {
    size_t pos = 0;
    while ((pos = tmpl.find("S", pos)) != std::string::npos) {
      tmpl.replace(pos, 1, rep);
      pos += rep.size();
    }
    return tmpl;
  };

  // Sweep key producers against all unary/reduction consumers; keep the
  // matrix fast by covering the full cross-product on primary producers and
  // core representative consumers on every remaining producer.
  const std::vector<std::string> core_producers = {"rt_between",
                                                   "rt_upfrom",
                                                   "rt_downfrom",
                                                   "mat_col_slice",
                                                   "mat_col_slice_static_c",
                                                   "bounded_local_vec"};
  const std::vector<std::string> core_consumers = {
      "log",  "cumulative_sum", "reverse",  "sum",
      "mean", "log_sum_exp",    "dot_self", "scalar_mul_l"};

  for (const auto& p : producers) {
    const bool is_core_p =
        std::find(core_producers.begin(), core_producers.end(), p.name) !=
        core_producers.end();
    for (const auto& c : consumers) {
      const bool is_core_c =
          std::find(core_consumers.begin(), core_consumers.end(), c.name) !=
          core_consumers.end();
      if (!is_core_p && !is_core_c) continue;
      // Full cross on rt_between; core_consumers on others; avoids redundant
      // O(P*C) stanc3 compiles while covering every producer and consumer.
      if (p.name != "rt_between" && !is_core_c) continue;
      const std::string o_src =
          "parameters { " + p.param_decl_o +
          " }\nmodel {\n  target += " + subst(c.expr, oracle_vec_expr(p)) +
          ";\n}\n";
      const std::string t_src =
          "data { " + p.data_decl_t + " }\nparameters { " + p.param_decl_t +
          " }\nmodel {\n" + p.prelude_t +
          "  target += " + subst(c.expr, p.expr_t) + ";\n}\n";
      run_pair(p.name + "__" + c.name, o_src, "{}", p.o_p, t_src, p.data_json_t,
               p.t_p, p.map_idx, p.poison);
    }
  }
}

void sweep_binary_mixed_and_ternary() {
  struct BinCase {
    std::string name;
    std::string op_expr_o;  // uses A, B
    std::string op_expr_t;  // uses A, B
  };
  const std::vector<BinCase> ops = {
      {"add", "sum(A + B)", "sum(A + B)"},
      {"sub", "sum(A - B)", "sum(A - B)"},
      {"emul", "sum(A .* B)", "sum(A .* B)"},
      {"ediv", "sum(A ./ B)", "sum(A ./ B)"},
      {"epow", "sum(A .^ B)", "sum(A .^ B)"},
      {"fmax", "sum(fmax(A, B))", "sum(fmax(A, B))"},
      {"fmin", "sum(fmin(A, B))", "sum(fmin(A, B))"},
      {"atan2", "sum(atan2(A, B))", "sum(atan2(A, B))"},
      {"hypot", "sum(hypot(A, B))", "sum(hypot(A, B))"},
      {"lmultiply", "sum(lmultiply(A, B))", "sum(lmultiply(A, B))"},
      {"fmod", "sum(fmod(A, B))", "sum(fmod(A, B))"},
      {"fdim", "sum(fdim(A, B))", "sum(fdim(A, B))"},
      {"dot_product", "dot_product(A, B)", "dot_product(A, B)"},
      {"sq_dist", "squared_distance(A, B)", "squared_distance(A, B)"},
      {"dist", "distance(A, B)", "distance(A, B)"},
  };

  auto subst_ab = [](std::string s, const std::string& a,
                     const std::string& b) {
    size_t p = 0;
    while ((p = s.find("A", p)) != std::string::npos) {
      s.replace(p, 1, a);
      p += a.size();
    }
    p = 0;
    while ((p = s.find("B", p)) != std::string::npos) {
      s.replace(p, 1, b);
      p += b.size();
    }
    return s;
  };

  // Mixed producer pair 1: static a[2:] + runtime b[lo:hi] (issue #1001 class).
  {
    const auto pa = make_padded_vec(5, 1, 4, 0.3, kPoisonNeg);
    const auto pb = make_padded_vec(8, 2, 4, 1.1, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, pa);
    append_params(op, tp, mp, pois, pb);
    for (const auto& bc : ops) {
      const std::string o_src =
          "parameters { vector[4] a; vector[4] b; }\nmodel { target += " +
          subst_ab(bc.op_expr_o, "a", "b") + "; }\n";
      const std::string t_src =
          "data { int lo_in; int hi_in; }\n"
          "parameters { vector[5] a; vector[8] b; }\n"
          "model {\n" +
          hide_int("lo", "lo_in", "a[1]") + hide_int("hi", "hi_in", "a[1]") +
          "  target += " + subst_ab(bc.op_expr_t, "a[2:]", "b[lo:hi]") +
          ";\n}\n";
      run_pair("mix_upfrom_rt__" + bc.name, o_src, "{}", op, t_src,
               R"({"lo_in": 3, "hi_in": 6})", tp, mp, pois);
    }
  }

  // Mixed producer pair 2: runtime a[lo:hi] + static b[:] (reversed order).
  {
    const auto pa = make_padded_vec(8, 1, 4, 0.7, kPoisonNeg);
    const auto pb = make_padded_vec(4, 0, 4, 1.5, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, pa);
    append_params(op, tp, mp, pois, pb);
    for (const char* opname :
         {"add", "emul", "dot_product", "sq_dist", "dist"}) {
      for (const auto& bc : ops) {
        if (bc.name != opname) continue;
        const std::string o_src =
            "parameters { vector[4] a; vector[4] b; }\nmodel { target += " +
            subst_ab(bc.op_expr_o, "a", "b") + "; }\n";
        const std::string t_src =
            "data { int lo_in; int hi_in; }\n"
            "parameters { vector[8] a; vector[4] b; }\n"
            "model {\n"
            "  int lo = lo_in; if (a[1] > 1e9) lo = 1;\n"
            "  int hi = hi_in; if (a[1] > 1e9) hi = 1;\n"
            "  target += " +
            subst_ab(bc.op_expr_t, "a[lo:hi]", "b[:]") + ";\n}\n";
        run_pair("mix_rt_all__" + bc.name, o_src, "{}", op, t_src,
                 R"({"lo_in": 2, "hi_in": 5})", tp, mp, pois);
      }
    }
  }

  // Mixed producer pair 3: rt_upfrom + rt_downfrom.
  {
    const auto pa = make_padded_vec(8, 4, 4, 0.9, kPoisonNeg);
    const auto pb = make_padded_vec(8, 0, 4, 1.9, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, pa);
    append_params(op, tp, mp, pois, pb);
    const std::string o_src =
        "parameters { vector[4] a; vector[4] b; }\n"
        "model { target += sum(a + b); }\n";
    const std::string t_src =
        "data { int lo_in; int hi_in; }\n"
        "parameters { vector[8] a; vector[8] b; }\n"
        "model {\n"
        "  int lo = lo_in; if (a[1] > 1e9) lo = 1;\n"
        "  int hi = hi_in; if (a[1] > 1e9) hi = 1;\n"
        "  target += sum(a[lo:] + b[:hi]);\n}\n";
    run_pair("mix_rtup_rtdown__add", o_src, "{}", op, t_src,
             R"({"lo_in": 5, "hi_in": 4})", tp, mp, pois);
  }

  // Ternary fma on three runtime slices.
  {
    const auto pa = make_padded_vec(8, 1, 4, 0.1, kPoisonNeg);
    const auto pb = make_padded_vec(8, 2, 4, 0.5, kPoisonNeg);
    const auto pc = make_padded_vec(8, 3, 4, 0.9, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, pa);
    append_params(op, tp, mp, pois, pb);
    append_params(op, tp, mp, pois, pc);
    const std::string o_src =
        "parameters { vector[4] a; vector[4] b; vector[4] c; }\n"
        "model { target += sum(fma(a, b, c)); }\n";
    const std::string t_src =
        "data { int l1_in; int h1_in; int l2_in; int h2_in; int l3_in; int "
        "h3_in; }\n"
        "parameters { vector[8] a; vector[8] b; vector[8] c; }\n"
        "model {\n"
        "  int l1 = l1_in; if (a[1] > 1e9) l1 = 1;\n"
        "  int h1 = h1_in; if (a[1] > 1e9) h1 = 1;\n"
        "  int l2 = l2_in; if (a[1] > 1e9) l2 = 1;\n"
        "  int h2 = h2_in; if (a[1] > 1e9) h2 = 1;\n"
        "  int l3 = l3_in; if (a[1] > 1e9) l3 = 1;\n"
        "  int h3 = h3_in; if (a[1] > 1e9) h3 = 1;\n"
        "  target += sum(fma(a[l1:h1], b[l2:h2], c[l3:h3]));\n}\n";
    run_pair("rt_triple__fma", o_src, "{}", op, t_src,
             R"({"l1_in":2,"h1_in":5,"l2_in":3,"h2_in":6,"l3_in":4,"h3_in":7})",
             tp, mp, pois);
  }
}

void sweep_row_vector_and_2d() {
  // Row-vector slice + append_col.
  {
    const auto pm = make_padded_mat(3, 8, 1, 1, 2, 4, 0.4, kPoisonNeg);
    const std::string o_src =
        "parameters { row_vector[4] rv; }\nmodel { target += sum(log(rv)); }\n";
    const std::string t_src =
        "data { int r_in; int lo_in; int hi_in; }\n"
        "parameters { matrix[3, 8] M; }\n"
        "model {\n"
        "  int r = r_in; if (M[1,1] > 1e9) r = 1;\n"
        "  int lo = lo_in; if (M[1,1] > 1e9) lo = 1;\n"
        "  int hi = hi_in; if (M[1,1] > 1e9) hi = 1;\n"
        "  target += sum(log(M[r, lo:hi]));\n}\n";
    run_pair("mat_row_slice__log", o_src, "{}", pm.oracle, t_src,
             R"({"r_in":2,"lo_in":3,"hi_in":6})", pm.target, pm.map_idx,
             pm.poison);
  }
  {
    const auto p1 = make_padded_vec(5, 1, 2, 0.2, kPoisonNeg);
    const auto p2 = make_padded_vec(5, 2, 2, 0.8, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, p1);
    append_params(op, tp, mp, pois, p2);
    const std::string o_src =
        "parameters { row_vector[2] a; row_vector[2] b; }\n"
        "model { target += sum(append_col(a, b)); }\n";
    const std::string t_src =
        "data { int l1_in; int h1_in; int l2_in; int h2_in; }\n"
        "parameters { row_vector[5] a; row_vector[5] b; }\n"
        "model {\n"
        "  int l1 = l1_in; if (a[1] > 1e9) l1 = 1;\n"
        "  int h1 = h1_in; if (a[1] > 1e9) h1 = 1;\n"
        "  int l2 = l2_in; if (a[1] > 1e9) l2 = 1;\n"
        "  int h2 = h2_in; if (a[1] > 1e9) h2 = 1;\n"
        "  target += sum(append_col(a[l1:h1], b[l2:h2]));\n}\n";
    run_pair("bounded_append_col__sum", o_src, "{}", op, t_src,
             R"({"l1_in":2,"h1_in":3,"l2_in":3,"h2_in":4})", tp, mp, pois);
  }
  // Array slice + append_array.
  {
    const auto p1 = make_padded_vec(5, 1, 2, 0.3, kPoisonNeg);
    const auto p2 = make_padded_vec(5, 2, 2, 1.1, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, p1);
    append_params(op, tp, mp, pois, p2);
    const std::string o_src =
        "parameters { array[2] real a; array[2] real b; }\n"
        "model { target += sum(append_array(a, b)); }\n";
    const std::string t_src =
        "data { int l1_in; int h1_in; int l2_in; int h2_in; }\n"
        "parameters { array[5] real a; array[5] real b; }\n"
        "model {\n"
        "  int l1 = l1_in; if (a[1] > 1e9) l1 = 1;\n"
        "  int h1 = h1_in; if (a[1] > 1e9) h1 = 1;\n"
        "  int l2 = l2_in; if (a[1] > 1e9) l2 = 1;\n"
        "  int h2 = h2_in; if (a[1] > 1e9) h2 = 1;\n"
        "  target += sum(append_array(a[l1:h1], b[l2:h2]));\n}\n";
    run_pair("bounded_append_array__sum", o_src, "{}", op, t_src,
             R"({"l1_in":2,"h1_in":3,"l2_in":3,"h2_in":4})", tp, mp, pois);
  }
  // 2D matrix subblock + bounded local matrix.
  {
    const auto pm = make_padded_mat(6, 6, 1, 3, 2, 3, 0.5, kPoisonNeg);
    const std::string o_src =
        "parameters { matrix[3, 3] A; }\n"
        "model { target += sum(square(A)); }\n";
    const std::string t_src =
        "data { int r1_in; int r2_in; int c1_in; int c2_in; }\n"
        "parameters { matrix[6, 6] M; }\n"
        "model {\n"
        "  int r1 = r1_in; if (M[1,1] > 1e9) r1 = 1;\n"
        "  int r2 = r2_in; if (M[1,1] > 1e9) r2 = 1;\n"
        "  int c1 = c1_in; if (M[1,1] > 1e9) c1 = 1;\n"
        "  int c2 = c2_in; if (M[1,1] > 1e9) c2 = 1;\n"
        "  target += sum(square(M[r1:r2, c1:c2]));\n}\n";
    run_pair("mat_block_2d__square", o_src, "{}", pm.oracle, t_src,
             R"({"r1_in":2,"r2_in":4,"c1_in":3,"c2_in":5})", pm.target,
             pm.map_idx, pm.poison);
  }
  {
    const auto pm = make_padded_mat(6, 6, 1, 3, 1, 3, 0.6, kPoisonNeg);
    const std::string o_src =
        "parameters { matrix[3, 3] A; }\n"
        "model { target += sum(crossprod(A)); }\n";
    const std::string t_src =
        "data { int k_in; int r1_in; int c1_in; }\n"
        "parameters { matrix[6, 6] M; }\n"
        "model {\n"
        "  int k = k_in; if (M[1,1] > 1e9) k = 1;\n"
        "  int r1 = r1_in; if (M[1,1] > 1e9) r1 = 1;\n"
        "  int c1 = c1_in; if (M[1,1] > 1e9) c1 = 1;\n"
        "  matrix[k, k] B = M[r1:(r1 + k - 1), c1:(c1 + k - 1)];\n"
        "  target += sum(crossprod(B));\n}\n";
    run_pair("bounded_local_mat__crossprod", o_src, "{}", pm.oracle, t_src,
             R"({"k_in":3,"r1_in":2,"c1_in":2})", pm.target, pm.map_idx,
             pm.poison);
  }
}

void sweep_linalg() {
  // Build SPD 3x3 placed inside a 6x6 padded matrix (active [1..4, 1..4]).
  auto make_padded_spd = [&](size_t cap, size_t off, size_t k, double shift) {
    PaddedVec pm;
    pm.oracle.resize(k * k);
    pm.target.resize(cap * cap);
    pm.map_idx.resize(k * k);
    pm.poison.assign(cap * cap, 1);
    for (size_t i = 0; i < cap * cap; ++i)
      pm.target[i] = kPoisonNeg - static_cast<double>(i);
    for (size_t c = 0; c < k; ++c) {
      for (size_t r = 0; r < k; ++r) {
        const double v = (r == c)
                             ? (4.0 + 0.4 * static_cast<double>(r) + shift)
                             : (0.2 * std::sin(static_cast<double>(r + c + 1)));
        pm.oracle[r + c * k] = v;
        const size_t ti = (off + r) + (off + c) * cap;
        pm.target[ti] = v;
        pm.map_idx[r + c * k] = ti;
        pm.poison[ti] = 0;
      }
    }
    return pm;
  };

  // A * v_s, rv_s * A, rv_s * v_s, v_s * rv_s, diag_pre_multiply.
  {
    const auto pm = make_padded_mat(6, 6, 1, 3, 1, 3, 0.2, kPoisonNeg);
    const auto pv = make_padded_vec(6, 2, 3, 0.5, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, pm);
    append_params(op, tp, mp, pois, pv);

    const std::string t_pre =
        "data { int k_in; int off_in; int lo_in; }\n"
        "parameters { matrix[6, 6] M; vector[6] v; }\n"
        "model {\n"
        "  int k = k_in; if (v[1] > 1e9) k = 1;\n"
        "  int off = off_in; if (v[1] > 1e9) off = 1;\n"
        "  int lo = lo_in; if (v[1] > 1e9) lo = 1;\n"
        "  matrix[k, k] A = M[off:(off + k - 1), off:(off + k - 1)];\n"
        "  vector[k] vs = v[lo:(lo + k - 1)];\n"
        "  row_vector[k] rvs = vs';\n";
    const std::string o_pre =
        "parameters { matrix[3, 3] A; vector[3] vs; }\n"
        "model {\n"
        "  row_vector[3] rvs = vs';\n";
    const std::string dj = R"({"k_in":3,"off_in":2,"lo_in":3})";

    const std::vector<std::pair<std::string, std::string>> linalg_exprs = {
        {"mat_vec", "sum(A * vs)"},
        {"rv_mat", "sum(rvs * A)"},
        {"rv_vec", "rvs * vs"},
        {"vec_rv", "sum(vs * rvs)"},
        {"diag_pre_mul", "sum(diag_pre_multiply(vs, A))"},
        {"crossprod", "sum(crossprod(A))"},
        {"tcrossprod", "sum(tcrossprod(A))"},
        {"mdivide_lt_low", "sum(mdivide_left_tri_low(A, vs))"},
    };
    for (const auto& [nm, ex] : linalg_exprs) {
      run_pair("linalg__" + nm, o_pre + "  target += " + ex + ";\n}\n", "{}",
               op, t_pre + "  target += " + ex + ";\n}\n", dj, tp, mp, pois);
    }
  }

  // Symmetric SPD tests: cholesky_decompose, quad_form, multi_normal_lpdf.
  {
    const auto ps = make_padded_spd(6, 1, 3, 0.0);
    const auto pv = make_padded_vec(6, 2, 3, 0.7, kPoisonNeg);
    std::vector<double> op, tp;
    std::vector<size_t> mp;
    std::vector<uint8_t> pois;
    append_params(op, tp, mp, pois, ps);
    append_params(op, tp, mp, pois, pv);
    const std::string dj = R"({"k_in":3,"off_in":2,"lo_in":3})";
    const std::string t_pre =
        "data { int k_in; int off_in; int lo_in; }\n"
        "parameters { matrix[6, 6] M; vector[6] v; }\n"
        "model {\n"
        "  int k = k_in; if (v[1] > 1e9) k = 1;\n"
        "  int off = off_in; if (v[1] > 1e9) off = 1;\n"
        "  int lo = lo_in; if (v[1] > 1e9) lo = 1;\n"
        "  matrix[k, k] S = 0.5 * (M[off:(off + k - 1), off:(off + k - 1)] + "
        "M[off:(off + k - 1), off:(off + k - 1)]');\n"
        "  vector[k] vs = v[lo:(lo + k - 1)];\n";
    const std::string o_pre =
        "parameters { matrix[3, 3] M; vector[3] vs; }\n"
        "model {\n"
        "  matrix[3, 3] S = 0.5 * (M + M');\n";

    run_pair("linalg__cholesky",
             o_pre + "  target += sum(cholesky_decompose(S));\n}\n", "{}", op,
             t_pre + "  target += sum(cholesky_decompose(S));\n}\n", dj, tp, mp,
             pois);
    run_pair("linalg__quad_form", o_pre + "  target += quad_form(S, vs);\n}\n",
             "{}", op, t_pre + "  target += quad_form(S, vs);\n}\n", dj, tp, mp,
             pois);
    run_pair(
        "density__multi_normal",
        o_pre +
            "  target += multi_normal_lpdf(vs | rep_vector(0.0, 3), S);\n}\n",
        "{}", op,
        t_pre +
            "  target += multi_normal_lpdf(vs | rep_vector(0.0, k), S);\n}\n",
        dj, tp, mp, pois);
  }
}

void sweep_densities() {
  const auto pv = make_padded_vec(8, 1, 4, 0.3, kPoisonNeg);
  const std::string t_pre =
      "data { int lo_in; int hi_in; array[4] int yb; }\n"
      "parameters { vector[8] v; }\n"
      "model {\n" +
      hide_int("lo", "lo_in") + hide_int("hi", "hi_in");

  run_pair("density__normal_lpdf",
           "parameters { vector[4] v; }\n"
           "model { target += normal_lpdf(v | 0.2, 1.3); }\n",
           "{}", pv.oracle,
           t_pre + "  target += normal_lpdf(v[lo:hi] | 0.2, 1.3);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__normal_lupdf",
           "parameters { vector[4] v; }\n"
           "model { target += normal_lupdf(v | 0.2, 1.3); }\n",
           "{}", pv.oracle,
           t_pre + "  target += normal_lupdf(v[lo:hi] | 0.2, 1.3);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__bernoulli_logit",
           "data { array[4] int yb; }\n"
           "parameters { vector[4] v; }\n"
           "model { target += bernoulli_logit_lpmf(yb | v); }\n",
           R"({"yb":[1,0,1,0]})", pv.oracle,
           t_pre + "  target += bernoulli_logit_lpmf(yb | v[lo:hi]);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__categorical_logit",
           "parameters { vector[4] v; }\n"
           "model { target += categorical_logit_lpmf(2 | v); }\n",
           "{}", pv.oracle,
           t_pre + "  target += categorical_logit_lpmf(2 | v[lo:hi]);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair(
      "density__student_t_cdf",
      "parameters { vector[4] v; }\n"
      "model { target += log(student_t_cdf(v | 4.0, 0.1, 1.2)); }\n",
      "{}", pv.oracle,
      t_pre + "  target += log(student_t_cdf(v[lo:hi] | 4.0, 0.1, 1.2));\n}\n",
      R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
      pv.poison);
  run_pair("density__std_normal",
           "parameters { vector[4] v; }\n"
           "model { target += std_normal_lpdf(v); }\n",
           "{}", pv.oracle,
           t_pre + "  target += std_normal_lpdf(v[lo:hi]);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__poisson_log",
           "data { array[4] int yb; }\n"
           "parameters { vector[4] v; }\n"
           "model { target += poisson_log_lpmf(yb | v); }\n",
           R"({"yb":[1,0,2,3]})", pv.oracle,
           t_pre + "  target += poisson_log_lpmf(yb | v[lo:hi]);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,2,3]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__gamma",
           "parameters { vector[4] v; }\n"
           "model { target += gamma_lpdf(v | 2.0, 1.5); }\n",
           "{}", pv.oracle,
           t_pre + "  target += gamma_lpdf(v[lo:hi] | 2.0, 1.5);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__cauchy",
           "parameters { vector[4] v; }\n"
           "model { target += cauchy_lpdf(v | 0.2, 1.3); }\n",
           "{}", pv.oracle,
           t_pre + "  target += cauchy_lpdf(v[lo:hi] | 0.2, 1.3);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__softmax",
           "parameters { vector[4] v; }\n"
           "model { target += sum(square(softmax(v))); }\n",
           "{}", pv.oracle,
           t_pre + "  target += sum(square(softmax(v[lo:hi])));\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__log_softmax",
           "parameters { vector[4] v; }\n"
           "model { target += sum(square(log_softmax(v))); }\n",
           "{}", pv.oracle,
           t_pre + "  target += sum(square(log_softmax(v[lo:hi])));\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  run_pair("density__normal_mixed_args",
           "data { vector[4] yv; }\n"
           "parameters { vector[4] v; }\n"
           "model { target += normal_lpdf(yv | v, 1.2); }\n",
           R"({"yv":[0.1,0.5,-0.3,0.9]})", pv.oracle,
           "data { int lo_in; int hi_in; vector[4] yv; }\n"
           "parameters { vector[8] v; }\n"
           "model {\n" +
               hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
               "  target += normal_lpdf(yv | v[lo:hi], 1.2);\n}\n",
           R"({"lo_in":2,"hi_in":5,"yv":[0.1,0.5,-0.3,0.9]})", pv.target,
           pv.map_idx, pv.poison);
  run_pair(
      "density__ordered_logistic",
      "data { array[4] int y; }\n"
      "parameters { vector[4] v; }\n"
      "model { target += ordered_logistic_lpmf(y | v, [-0.5, 0.5]'); }\n",
      R"({"y":[1,2,3,2]})", pv.oracle,
      "data { int lo_in; int hi_in; array[4] int y; }\n"
      "parameters { vector[8] v; }\n"
      "model {\n" +
          hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
          "  target += ordered_logistic_lpmf(y | v[lo:hi], [-0.5, 0.5]');\n}\n",
      R"({"lo_in":2,"hi_in":5,"y":[1,2,3,2]})", pv.target, pv.map_idx,
      pv.poison);
  run_pair("unary__diag_matrix",
           "parameters { vector[4] v; }\n"
           "model { target += sum(square(diag_matrix(v))); }\n",
           "{}", pv.oracle,
           t_pre + "  target += sum(square(diag_matrix(v[lo:hi])));\n}\n",
           R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
           pv.poison);
  // Bounded local vector[k] variants of softmax / log_softmax / sort / norms.
  const std::string t_bvec =
      "data { int lo_in; int hi_in; }\n"
      "parameters { vector[8] v; }\n"
      "model {\n" +
      hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
      "  int k = hi - lo + 1;\n  vector[k] b = v[lo:hi];\n";
  const std::string dj_b = R"({"lo_in":2,"hi_in":5})";
  // Positive-poison check for sort_desc (negative poison happens to sort to
  // the masked tail and hide capacity reads!).
  {
    const auto pp = make_padded_vec(8, 1, 4, 0.3, kPoisonPos);
    run_pair("suspect__sort_desc_pos_poison",
             "parameters { vector[4] v; }\n"
             "model { target += sum(square(sort_desc(v))); }\n",
             "{}", pp.oracle,
             t_bvec + "  target += sum(square(sort_desc(b)));\n}\n", dj_b,
             pp.target, pp.map_idx, pp.poison);
    run_pair("suspect__rt_sort_desc_pos_poison",
             "parameters { vector[4] v; }\n"
             "model { target += sum(square(sort_desc(v))); }\n",
             "{}", pp.oracle,
             t_pre + "  target += sum(square(sort_desc(v[lo:hi])));\n}\n",
             R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pp.target, pp.map_idx,
             pp.poison);
  }
  const std::vector<std::pair<std::string, std::string>> suspects = {
      {"softmax_bvec", "sum(square(softmax(S)))"},
      {"log_softmax_bvec", "sum(square(log_softmax(S)))"},
      {"sort_asc", "sum(square(sort_asc(S)))"},
      {"sort_desc", "sum(square(sort_desc(S)))"},
      {"cumulative_sum_bvec", "sum(square(cumulative_sum(S)))"},
      {"norm1", "norm1(S)"},
      {"norm2", "norm2(S)"},
      {"inv_softmax_like", "sum(square(softmax(exp(S))))"},
      {"distance_rt_rt", "distance(S, S)"},
      {"sq_dist_rt_rt", "squared_distance(S, S)"},
      {"transpose_bvec", "sum(square(S'))"},
      {"diagonal_diag", "sum(square(diagonal(diag_matrix(S))))"},
      {"gp_exp_quad_cov",
       "sum(square(gp_exp_quad_cov(to_array_1d(S), 1.2, 0.8)))"},
      {"norm_self_lpdf", "normal_lpdf(S | mean(S), sd(S))"},
      {"std_normal_bvec", "std_normal_lpdf(S)"},
      {"rep_vec_sum", "sum(rep_vector(sum(S), 3))"},
  };
  auto subst_s = [](std::string t, const std::string& r) {
    size_t p = 0;
    while ((p = t.find("S", p)) != std::string::npos) {
      t.replace(p, 1, r);
      p += r.size();
    }
    return t;
  };
  for (const auto& [nm, ex] : suspects) {
    run_pair("suspect__" + nm,
             "parameters { vector[4] v; }\n"
             "model { target += " +
                 subst_s(ex, "v") + "; }\n",
             "{}", pv.oracle,
             t_bvec + "  target += " + subst_s(ex, "b") + ";\n}\n", dj_b,
             pv.target, pv.map_idx, pv.poison);
  }
  // Direct rt_slice variants of sort_asc, sort_desc, norm1, norm2, distance.
  for (const auto& [nm, ex] : std::vector<std::pair<std::string, std::string>>{
           {"rt_sort_asc", "sum(square(sort_asc(S)))"},
           {"rt_sort_desc", "sum(square(sort_desc(S)))"},
           {"rt_norm1", "norm1(S)"},
           {"rt_norm2", "norm2(S)"},
           {"rt_distance_self", "distance(S, S)"},
           {"rt_gp_exp_quad_cov",
            "sum(square(gp_exp_quad_cov(to_array_1d(S), 1.2, 0.8)))"},
       }) {
    run_pair("suspect__" + nm,
             "parameters { vector[4] v; }\n"
             "model { target += " +
                 subst_s(ex, "v") + "; }\n",
             "{}", pv.oracle,
             t_pre + "  target += " + subst_s(ex, "v[lo:hi]") + ";\n}\n",
             R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})", pv.target, pv.map_idx,
             pv.poison);
  }
  run_pair("mat_row_slice_static_r__log",
           "parameters { row_vector[4] rv; }\n"
           "model { target += sum(log(rv)); }\n",
           "{}", make_padded_mat(3, 8, 1, 1, 2, 4, 0.4, kPoisonNeg).oracle,
           "data { int lo_in; int hi_in; }\n"
           "parameters { matrix[3, 8] M; }\n"
           "model {\n" +
               hide_int("lo", "lo_in", "M[1, 1]") +
               hide_int("hi", "hi_in", "M[1, 1]") +
               "  target += sum(log(M[2, lo:hi]));\n}\n",
           R"({"lo_in":3,"hi_in":6})",
           make_padded_mat(3, 8, 1, 1, 2, 4, 0.4, kPoisonNeg).target,
           make_padded_mat(3, 8, 1, 1, 2, 4, 0.4, kPoisonNeg).map_idx,
           make_padded_mat(3, 8, 1, 1, 2, 4, 0.4, kPoisonNeg).poison);
  run_pair("assign__static_lhs_rt_rhs",
           "parameters { vector[4] v; }\n"
           "model {\n  vector[6] y = rep_vector(0.0, 6);\n"
           "  y[2:5] = v;\n  target += sum(square(y));\n}\n",
           "{}", pv.oracle,
           "data { int lo_in; int hi_in; }\n"
           "parameters { vector[8] v; }\n"
           "model {\n" +
               hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
               "  vector[6] y = rep_vector(0.0, 6);\n"
               "  y[2:5] = v[lo:hi];\n"
               "  target += sum(square(y));\n}\n",
           R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison);
  run_pair("while__varying_lo_hi",
           "parameters { vector[6] v; }\n"
           "model {\n"
           "  target += sum(square(v[1:2])) + sum(square(v[2:4])) + "
           "sum(square(v[4:6]));\n"
           "}\n",
           "{}", make_padded_vec(8, 1, 6, 0.4, kPoisonNeg).oracle,
           "data { array[3] int lo; array[3] int hi; }\n"
           "parameters { vector[8] v; }\n"
           "model {\n"
           "  int t = 1;\n"
           "  while (t <= 3) {\n"
           "    target += sum(square(v[lo[t]:hi[t]]));\n"
           "    t += 1;\n"
           "  }\n"
           "}\n",
           R"({"lo":[2,3,5],"hi":[3,5,7]})",
           make_padded_vec(8, 1, 6, 0.4, kPoisonNeg).target,
           make_padded_vec(8, 1, 6, 0.4, kPoisonNeg).map_idx,
           make_padded_vec(8, 1, 6, 0.4, kPoisonNeg).poison);
  run_pair(
      "stmt_if_else_bounded_vec",
      "parameters { vector[4] v; }\n"
      "model { target += sum(log(v)); }\n",
      "{}", pv.oracle,
      "data { int lo_in; int hi_in; int lo2_in; int hi2_in; }\n"
      "parameters { vector[8] v; vector[8] w; }\n"
      "model {\n" +
          hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
          hide_int("lo2", "lo2_in") + hide_int("hi2", "hi2_in") +
          "  int flag = 1; if (v[1] > 1e9) flag = 0;\n"
          "  int k = hi - lo + 1;\n"
          "  vector[k] b;\n"
          "  if (flag > 0) b = v[lo:hi]; else b = w[lo2:hi2];\n"
          "  target += sum(log(b));\n}\n",
      R"({"lo_in":2,"hi_in":5,"lo2_in":4,"hi2_in":7})",
      [&] {
        std::vector<double> tp = pv.target;
        const auto pw = make_padded_vec(8, 3, 4, 2.5, kPoisonNeg);
        tp.insert(tp.end(), pw.target.begin(), pw.target.end());
        return tp;
      }(),
      pv.map_idx,
      [&] {
        std::vector<uint8_t> pois = pv.poison;
        pois.insert(pois.end(), 8, 1);
        return pois;
      }());
}

void sweep_assignments_udf_loops_and_edges() {
  // Indexed LHS assignment y[lo:hi] = z[lo2:hi2].
  {
    const auto pv = make_padded_vec(8, 2, 4, 0.2, kPoisonNeg);
    run_pair("assign__lhs_slice_rhs_slice",
             "parameters { vector[4] v; }\n"
             "model {\n  vector[4] y = rep_vector(0.0, 4);\n  y = v;\n  target "
             "+= sum(square(y));\n}\n",
             "{}", pv.oracle,
             "data { int lo_in; int hi_in; int l2_in; int h2_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 hide_int("l2", "l2_in") + hide_int("h2", "h2_in") +
                 "  vector[8] y = rep_vector(0.0, 8);\n"
                 "  y[l2:h2] = v[lo:hi];\n"
                 "  target += sum(square(y[l2:h2]));\n}\n",
             R"({"lo_in":3,"hi_in":6,"l2_in":2,"h2_in":5})", pv.target,
             pv.map_idx, pv.poison);
  }

  // Passing bounded slice to a UDF & returning bounded slice from a UDF.
  {
    const auto pv = make_padded_vec(8, 1, 4, 0.5, kPoisonNeg);
    run_pair("udf__pass_bounded_slice",
             "functions { real f(vector x) { return sum(exp(x)); } }\n"
             "parameters { vector[4] v; }\n"
             "model { target += f(v); }\n",
             "{}", pv.oracle,
             "functions { real f(vector x) { return sum(exp(x)); } }\n"
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 "  target += f(v[lo:hi]);\n}\n",
             R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison);

    run_pair("udf__return_bounded_slice",
             "functions { vector g(vector x) { return x; } }\n"
             "parameters { vector[4] v; }\n"
             "model { target += sum(square(g(v))); }\n",
             "{}", pv.oracle,
             "functions { vector g(vector x, int lo, int hi) { return "
             "x[lo:hi]; } }\n"
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 "  target += sum(square(g(v, lo, hi)));\n}\n",
             R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison);
  }

  // Loop-varying lo/hi across iterations.
  {
    const auto pv = make_padded_vec(8, 1, 6, 0.4, kPoisonNeg);
    run_pair("loop__varying_lo_hi",
             "parameters { vector[6] v; }\n"
             "model {\n"
             "  target += sum(square(v[1:2])) + sum(square(v[2:4])) + "
             "sum(square(v[4:6]));\n"
             "}\n",
             "{}", pv.oracle,
             "data { array[3] int lo; array[3] int hi; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n"
             "  for (t in 1:3) {\n"
             "    target += sum(square(v[lo[t]:hi[t]]));\n"
             "  }\n"
             "}\n",
             R"({"lo":[2,3,5],"hi":[3,5,7]})", pv.target, pv.map_idx,
             pv.poison);
  }

  // Edge sizes: len = 0, len = 1, len = cap.
  {
    const auto p0 = make_padded_vec(8, 2, 0, 0.0, kPoisonNeg);
    run_pair("edge__len_0",
             "parameters { vector[1] d; }\nmodel { target += 0.0; }\n", "{}",
             {0.0},
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 "  target += sum(v[lo:hi]);\n}\n",
             R"({"lo_in":4,"hi_in":3})", p0.target, {}, p0.poison);

    const auto p1 = make_padded_vec(8, 3, 1, 0.6, kPoisonNeg);
    run_pair("edge__len_1",
             "parameters { vector[1] v; }\nmodel { target += sum(exp(v)); }\n",
             "{}", p1.oracle,
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 "  target += sum(exp(v[lo:hi]));\n}\n",
             R"({"lo_in":4,"hi_in":4})", p1.target, p1.map_idx, p1.poison);

    const auto pf = make_padded_vec(8, 0, 8, 0.9, kPoisonNeg);
    run_pair("edge__len_cap",
             "parameters { vector[8] v; }\nmodel { target += sum(exp(v)); }\n",
             "{}", pf.oracle,
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\n"
             "model {\n" +
                 hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
                 "  target += sum(exp(v[lo:hi]));\n}\n",
             R"({"lo_in":1,"hi_in":8})", pf.target, pf.map_idx, pf.poison);
  }
}

void sweep_rejections() {
  auto check_throws = [](const std::string& name, const std::string& src,
                         const std::string& data_json,
                         const std::vector<double>& p) {
    CompiledModel cm;
    try {
      cm = compile_source(name, src, data_json);
    } catch (const std::exception& e) {
      record(name, Status::Refused, e.what());
      return;
    }
    bool interp_threw = false;
    try {
      (void)eval_interp(*cm.program.program, p);
    } catch (const std::exception&) {
      interp_threw = true;
    }
    if (!interp_threw) {
      record(name, Status::SilentMismatch,
             "interp did not reject invalid slice");
      return;
    }
    if (ir::jit_available()) {
      bool jit_threw = false;
      try {
        (void)eval_jit(*cm.program.program, p, name);
      } catch (const std::exception&) {
        jit_threw = true;
      }
      if (!jit_threw) {
        record(name, Status::SilentMismatch,
               "jit did not reject invalid slice");
        return;
      }
    }
    record(name, Status::Pass, "");
  };

  const std::vector<double> p8 = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  const std::string base =
      "data { int lo_in; int hi_in; }\n"
      "parameters { vector[8] v; }\n"
      "model {\n" +
      hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
      "  target += sum(v[lo:hi]);\n}\n";
  check_throws("reject__oob_lo_0", base, R"({"lo_in":0,"hi_in":4})", p8);
  check_throws("reject__oob_hi_9", base, R"({"lo_in":2,"hi_in":9})", p8);

  const std::string mismatch =
      "data { int lo_in; int hi_in; }\n"
      "parameters { vector[5] a; vector[8] v; }\n"
      "model {\n" +
      hide_int("lo", "lo_in") + hide_int("hi", "hi_in") +
      "  target += sum(a[2:] + v[lo:hi]);\n}\n";
  std::vector<double> p13(13, 0.5);
  check_throws("reject__len_mismatch", mismatch, R"({"lo_in":2,"hi_in":4})",
               p13);
}

}  // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();

  const auto producers = build_vec_producers();
  sweep_unary_and_reductions(producers);
  sweep_binary_mixed_and_ternary();
  sweep_row_vector_and_2d();
  sweep_linalg();
  sweep_densities();
  sweep_assignments_udf_loops_and_edges();
  sweep_rejections();

  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::printf(
      "test_bounded_metamorphic summary: %d total | %d pass | %d refused | "
      "%d eval_error | %d silent_mismatch | %.2fs\n",
      static_cast<int>(g_reports.size()), g_pass, g_refused, g_eval_err,
      g_mismatch, secs);

  for (const auto& r : g_reports) {
    if (r.status == Status::Pass) continue;
    const char* tag = r.status == Status::Refused     ? "REFUSED"
                      : r.status == Status::EvalError ? "EVAL_ERROR"
                                                      : "SILENT_MISMATCH";
    std::printf("  [%s] %s: %s\n", tag, r.name.c_str(), r.detail.c_str());
  }

  expect_true("zero silent mismatches", g_mismatch == 0);
  expect_true("zero unexpected eval errors", g_eval_err == 0);
  return finish("test_bounded_metamorphic");
}
