// Metamorphic Producer x Consumer x Context test suite for bounded runtime
// containers and runtime slices.
//
// Each cell pairs an exact-length static Oracle against a runtime-hidden Target
// whose backing containers are padded outside the active region with large
// sentinels (negative for positive-domain ops, positive for sort_desc checks).
// Every cell carries an explicit expected outcome (Pass, BoundedRefused, or
// RuntimeReject) so unexpected refusals, stanc3 errors, silent mismatches, and
// poisoned-lane gradient leaks all fail loudly.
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
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace stanli;

namespace {

constexpr double kRelTol = 1e-11;
constexpr double kAbsTol = 1e-12;
constexpr double kPoisonPos = 999.123;
constexpr double kPoisonNeg = -999.456;

enum class Expect { Pass, BoundedRefused, RuntimeReject };

struct Eval {
  double lp = 0.0;
  std::vector<double> grad;
};

struct Padded {
  std::vector<double> oracle;
  std::vector<double> target;
  std::vector<size_t> map_idx;
  std::vector<uint8_t> poison;
};

enum class Outcome {
  Pass,
  ExpectedRefusal,
  UnexpectedRefusal,
  UnexpectedPass,
  StancError,
  EvalError,
  SilentMismatch,
};

struct Report {
  std::string name;
  Outcome outcome = Outcome::Pass;
  std::string detail;
};

std::vector<Report> g_reports;
std::set<std::string> g_seen_ids;
int g_pass = 0, g_exp_refused = 0, g_failures = 0;

// Exact manifest of cells expected to fail closed with a bounded refusal.
const std::set<std::string>& expected_refusals() {
  static const std::set<std::string> kRefused = {};
  return kRefused;
}

Expect expect_for(const std::string& id) {
  return expected_refusals().count(id) ? Expect::BoundedRefused : Expect::Pass;
}

bool is_intended_refusal_msg(const std::string& msg) {
  const std::string prefix = "cannot be compiled:";
  const size_t pos = msg.find(prefix);
  if (pos == std::string::npos) return false;
  return msg.size() > pos + prefix.size() + 2;
}

std::string refusal_token_for(const std::string& id) {
  // Specific expected refusal tokens checked in addition to "cannot be
  // compiled:" for architecture-gated refusals.
  if (id.find("map_rect") != std::string::npos) return "map_rect";
  if (id.find("reduce_sum") != std::string::npos)
    return "dynamic container reached static-only lowering path";
  if (id.find("diff_cap") != std::string::npos ||
      id.find("diff_mat_stride") != std::string::npos)
    return "conditional arms of different logical views";
  return "";
}

bool refusal_matches(const std::string& id, const std::string& msg,
                     const std::string& explicit_substr = "") {
  if (!is_intended_refusal_msg(msg)) return false;
  const std::string tok =
      explicit_substr.empty() ? refusal_token_for(id) : explicit_substr;
  if (tok.empty()) return true;
  return msg.find(tok) != std::string::npos;
}

bool is_stanc_err_msg(const std::string& msg) {
  return msg.rfind("stanc3:", 0) == 0;
}

CompiledModel compile_source(const std::string& name, const std::string& src,
                             const std::string& data_json) {
  const StancResult r = embedded_stanc_compile(
      src.c_str(), (name + ".stan").c_str(), nullptr, 0, 0);
  if (!r.mir) throw std::runtime_error("stanc3: " + r.error);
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

std::shared_ptr<const ir::JitRunner> compile_jit(const ir::StanLirProgram& prog,
                                                 const std::string& label) {
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.fwd = prog.ad.fwdbwd_fn != ir::kNone ? prog.ad.fwdbwd_fn : prog.ad.fwd_fn;
  e.bwd = prog.ad.fwdbwd_fn != ir::kNone ? ir::kNone : prog.ad.bwd_fn;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label);
  if (!jit || !jit->compiled())
    throw std::runtime_error("JIT compile failed for " + label);
  return jit;
}

Eval eval_jit(const ir::StanLirProgram& prog, const std::vector<double>& params,
              const std::string& label, bool* ran_jit = nullptr) {
  auto jit = compile_jit(prog, label);
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn);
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
  auto fmt = [&](const std::string& what, double want, double got) {
    std::ostringstream os;
    os << std::setprecision(15) << tag << " " << what << ": oracle=" << want
       << " target=" << got << " diff=" << std::fabs(got - want);
    return os.str();
  };
  if (!std::isfinite(oracle.lp) || !std::isfinite(target.lp))
    return fmt("non-finite lp", oracle.lp, target.lp);
  if (std::fabs(oracle.lp - target.lp) >
      std::max(kAbsTol, kRelTol * std::fabs(oracle.lp)))
    return fmt("lp mismatch", oracle.lp, target.lp);
  for (size_t i = 0; i < map_idx.size(); ++i) {
    const size_t ti = map_idx[i];
    const double want = oracle.grad[i], got = target.grad[ti];
    if (!std::isfinite(want) || !std::isfinite(got) ||
        std::fabs(got - want) > std::max(kAbsTol, kRelTol * std::fabs(want)))
      return fmt("grad[" + std::to_string(i) + "->t" + std::to_string(ti) + "]",
                 want, got);
  }
  // Poisoned lanes outside the active region must remain exact zero (0.0).
  for (size_t ti = 0; ti < is_poison.size(); ++ti) {
    if (is_poison[ti] && target.grad[ti] != 0.0)
      return fmt("poisoned grad[" + std::to_string(ti) + "] leaked", 0.0,
                 target.grad[ti]);
  }
  return "";
}

void record(const std::string& name, Outcome oc, const std::string& detail) {
  g_reports.push_back({name, oc, detail});
  if (oc == Outcome::Pass) {
    ++g_pass;
  } else if (oc == Outcome::ExpectedRefusal) {
    ++g_exp_refused;
  } else {
    ++g_failures;
  }
}

bool should_run(const std::string& name) {
  static const char* kOnly = std::getenv("META_ONLY");
  static const char* kSkip = std::getenv("META_SKIP");
  if (kOnly && kOnly[0] && name.find(kOnly) == std::string::npos) return false;
  if (kSkip && kSkip[0] && name.find(kSkip) != std::string::npos) return false;
  if (!g_seen_ids.insert(name).second)
    record(name, Outcome::EvalError, "duplicate cell ID");
  static const bool kTrace = std::getenv("META_TRACE") != nullptr;
  if (kTrace) {
    std::fprintf(stderr, "[TRACE] %s\n", name.c_str());
    std::fflush(stderr);
  }
  return true;
}

void run_pair(const std::string& name, const std::string& oracle_src,
              const std::string& oracle_data,
              const std::vector<double>& oracle_p,
              const std::string& target_src, const std::string& target_data,
              const std::vector<double>& target_p,
              const std::vector<size_t>& map_idx,
              const std::vector<uint8_t>& is_poison, Expect exp = Expect::Pass,
              const std::string& refusal_substr = "") {
  if (!should_run(name)) return;
  Eval o_interp, o_jit;
  try {
    const CompiledModel o_cm =
        compile_source(name + "_oracle", oracle_src, oracle_data);
    o_interp = eval_interp(*o_cm.program.program, oracle_p);
    if (ir::jit_available()) {
      bool ran = false;
      o_jit = eval_jit(*o_cm.program.program, oracle_p, name + "_o", &ran);
      if (!ran) {
        record(name, Outcome::EvalError, "oracle JIT did not run");
        return;
      }
    }
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    record(name,
           is_stanc_err_msg(msg) ? Outcome::StancError : Outcome::EvalError,
           "oracle failed: " + msg);
    return;
  }

  CompiledModel t_cm;
  try {
    t_cm = compile_source(name + "_target", target_src, target_data);
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (is_stanc_err_msg(msg)) {
      record(name, Outcome::StancError, msg);
    } else if (!is_intended_refusal_msg(msg)) {
      record(name, Outcome::EvalError, "non-refusal compile error: " + msg);
    } else if (exp == Expect::BoundedRefused) {
      if (!refusal_matches(name, msg, refusal_substr))
        record(name, Outcome::EvalError,
               "refusal reason mismatch (expected '" +
                   (refusal_substr.empty() ? refusal_token_for(name)
                                           : refusal_substr) +
                   "'): " + msg);
      else
        record(name, Outcome::ExpectedRefusal, msg);
    } else {
      record(name, Outcome::UnexpectedRefusal, msg);
    }
    return;
  }

  Eval t_interp;
  try {
    t_interp = eval_interp(*t_cm.program.program, target_p);
  } catch (const std::exception& e) {
    record(name, Outcome::EvalError,
           std::string("target interp threw: ") + e.what());
    return;
  }
  const std::string mi =
      compare_evals("interp", o_interp, t_interp, map_idx, is_poison);
  if (!mi.empty()) {
    record(name, Outcome::SilentMismatch, mi);
    return;
  }
  if (ir::jit_available()) {
    Eval t_jit;
    try {
      bool ran = false;
      t_jit = eval_jit(*t_cm.program.program, target_p, name + "_t", &ran);
      if (!ran) {
        record(name, Outcome::EvalError, "target JIT did not run");
        return;
      }
    } catch (const std::exception& e) {
      record(name, Outcome::EvalError,
             std::string("target jit threw: ") + e.what());
      return;
    }
    const std::string mj =
        compare_evals("jit", o_jit, t_jit, map_idx, is_poison);
    if (!mj.empty()) {
      record(name, Outcome::SilentMismatch, mj);
      return;
    }
  }
  if (exp == Expect::BoundedRefused) {
    record(name, Outcome::UnexpectedPass,
           "cell expected BoundedRefused but compiled and matched oracle");
    return;
  }
  record(name, Outcome::Pass, "");
}

std::vector<double> eval_write_array_section(const CompiledModel& cm,
                                             const std::vector<double>& params,
                                             bool is_gq, bool use_jit,
                                             const std::string& label) {
  if (!cm.write_array)
    throw std::runtime_error(label + ": missing write_array program");
  cm.write_array->require();
  const auto& wa = *cm.write_array;
  const size_t start = is_gq ? wa.n_gq_start : wa.n_tp_start;
  const auto& prog = *wa.program.program;
  if (!use_jit) {
    Executor wex(wa.program);
    std::copy(params.begin(), params.end(), wex.params_data());
    wex.run_forward_only();
    std::vector<double> out;
    for (size_t i = start; i < wa.columns.size(); ++i) {
      const auto& col = wa.columns[i];
      const double* val = wex.value_ptr(col.slot);
      out.insert(out.end(), val, val + col.len);
    }
    return out;
  }
  ir::InterpRunner runner(*prog.module, prog.ad, prog.plain_fn, prog.plain_fn);
  ir::JitPolicy policy;
  policy.mode = ir::JitMode::Force;
  policy.count_runs = true;
  ir::JitEntries e;
  e.write_array = prog.plain_fn;
  auto jit = ir::JitRunner::compile(*prog.module, e, policy, label + "_wa");
  if (!jit || !jit->compiled())
    throw std::runtime_error(label + ": write_array JIT compile failed");
  runner.set_jit(jit);
  int64_t total_len = 0;
  for (const auto& col : wa.columns) total_len += col.len;
  std::vector<double> full(static_cast<size_t>(total_len), 0.0);
  runner.write_array(params.data(), full.data());
  if (jit->jit_runs() == 0)
    throw std::runtime_error(label + ": write_array JIT did not run");
  int64_t off = 0;
  for (size_t i = 0; i < start; ++i) off += wa.columns[i].len;
  return std::vector<double>(full.begin() + off, full.end());
}

void run_pair_write_array(
    const std::string& name, const std::string& oracle_src,
    const std::string& oracle_data, const std::vector<double>& oracle_p,
    const std::string& target_src, const std::string& target_data,
    const std::vector<double>& target_p, const std::vector<size_t>& map_idx,
    const std::vector<uint8_t>& is_poison, bool is_gq) {
  if (!should_run(name)) return;
  try {
    const CompiledModel o_cm =
        compile_source(name + "_oracle", oracle_src, oracle_data);
    const CompiledModel t_cm =
        compile_source(name + "_target", target_src, target_data);
    const Eval o_i = eval_interp(*o_cm.program.program, oracle_p);
    const Eval t_i = eval_interp(*t_cm.program.program, target_p);
    const std::string mi =
        compare_evals("interp", o_i, t_i, map_idx, is_poison);
    if (!mi.empty()) {
      record(name, Outcome::SilentMismatch, mi);
      return;
    }
    const auto o_wa_i =
        eval_write_array_section(o_cm, oracle_p, is_gq, false, name + "_o");
    const auto t_wa_i =
        eval_write_array_section(t_cm, target_p, is_gq, false, name + "_t");
    if (o_wa_i.size() != t_wa_i.size() || o_wa_i.empty()) {
      record(name, Outcome::SilentMismatch,
             "write_array interp size mismatch: oracle=" +
                 std::to_string(o_wa_i.size()) +
                 " target=" + std::to_string(t_wa_i.size()));
      return;
    }
    for (size_t i = 0; i < o_wa_i.size(); ++i) {
      if (!std::isfinite(o_wa_i[i]) || !std::isfinite(t_wa_i[i]) ||
          std::fabs(t_wa_i[i] - o_wa_i[i]) >
              std::max(kAbsTol, kRelTol * std::fabs(o_wa_i[i]))) {
        std::ostringstream os;
        os << std::setprecision(15) << "write_array interp col[" << i
           << "]: oracle=" << o_wa_i[i] << " target=" << t_wa_i[i];
        record(name, Outcome::SilentMismatch, os.str());
        return;
      }
    }
    if (ir::jit_available()) {
      bool oran = false, tran = false;
      const Eval o_j =
          eval_jit(*o_cm.program.program, oracle_p, name + "_o", &oran);
      const Eval t_j =
          eval_jit(*t_cm.program.program, target_p, name + "_t", &tran);
      if (!oran || !tran) {
        record(name, Outcome::EvalError, "JIT did not run");
        return;
      }
      const std::string mj = compare_evals("jit", o_j, t_j, map_idx, is_poison);
      if (!mj.empty()) {
        record(name, Outcome::SilentMismatch, mj);
        return;
      }
      const auto o_wa_j =
          eval_write_array_section(o_cm, oracle_p, is_gq, true, name + "_o");
      const auto t_wa_j =
          eval_write_array_section(t_cm, target_p, is_gq, true, name + "_t");
      if (o_wa_j.size() != t_wa_j.size()) {
        record(name, Outcome::SilentMismatch, "write_array jit size mismatch");
        return;
      }
      for (size_t i = 0; i < o_wa_j.size(); ++i) {
        if (!std::isfinite(o_wa_j[i]) || !std::isfinite(t_wa_j[i]) ||
            std::fabs(t_wa_j[i] - o_wa_j[i]) >
                std::max(kAbsTol, kRelTol * std::fabs(o_wa_j[i]))) {
          std::ostringstream os;
          os << std::setprecision(15) << "write_array jit col[" << i
             << "]: oracle=" << o_wa_j[i] << " target=" << t_wa_j[i];
          record(name, Outcome::SilentMismatch, os.str());
          return;
        }
      }
    }
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (is_stanc_err_msg(msg))
      record(name, Outcome::StancError, msg);
    else if (is_intended_refusal_msg(msg))
      record(name, Outcome::UnexpectedRefusal, msg);
    else
      record(name, Outcome::EvalError, msg);
    return;
  }
  record(name, Outcome::Pass, "");
}

void run_refusal_only(const std::string& name, const std::string& target_src,
                      const std::string& target_data,
                      const std::string& refusal_substr = "") {
  if (!should_run(name)) return;
  try {
    (void)compile_source(name, target_src, target_data);
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (is_stanc_err_msg(msg))
      record(name, Outcome::StancError, msg);
    else if (is_intended_refusal_msg(msg)) {
      if (!refusal_matches(name, msg, refusal_substr))
        record(name, Outcome::EvalError,
               "refusal reason mismatch (expected '" +
                   (refusal_substr.empty() ? refusal_token_for(name)
                                           : refusal_substr) +
                   "'): " + msg);
      else
        record(name, Outcome::ExpectedRefusal, msg);
    } else
      record(name, Outcome::EvalError, "non-refusal compile error: " + msg);
    return;
  }
  record(name, Outcome::UnexpectedPass,
         "expected BoundedRefused compile failure but compilation succeeded");
}

void run_throws(const std::string& name, const std::string& src,
                const std::string& data_json, const std::vector<double>& p) {
  if (!should_run(name)) return;
  CompiledModel cm;
  try {
    cm = compile_source(name, src, data_json);
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    record(name,
           is_stanc_err_msg(msg) ? Outcome::StancError
                                 : Outcome::UnexpectedRefusal,
           msg);
    return;
  }
  bool interp_threw = false;
  try {
    (void)eval_interp(*cm.program.program, p);
  } catch (const std::exception&) {
    interp_threw = true;
  }
  if (!interp_threw) {
    record(name, Outcome::SilentMismatch,
           "interp did not reject invalid input");
    return;
  }
  if (ir::jit_available()) {
    // Compile JIT outside the runtime-throw try block so a JIT compilation
    // failure can never masquerade as an expected semantic OOB/rejection.
    std::shared_ptr<const ir::JitRunner> jit;
    try {
      jit = compile_jit(*cm.program.program, name);
    } catch (const std::exception& e) {
      record(name, Outcome::EvalError, e.what());
      return;
    }
    ir::InterpRunner runner(*cm.program.program->module, cm.program.program->ad,
                            cm.program.program->plain_fn);
    runner.set_jit(jit);
    bool jit_threw = false;
    try {
      std::vector<double> grad(p.size(), 0.0);
      (void)runner.gradient(p.data(), 1.0, grad.data());
    } catch (const std::exception&) {
      jit_threw = true;
    }
    if (!jit_threw) {
      record(name, Outcome::SilentMismatch, "jit did not reject invalid input");
      return;
    }
  }
  record(name, Outcome::Pass, "");
}

double act_val(size_t i, double shift = 0.0) {
  return 0.9 + 0.35 * std::sin(0.73 * static_cast<double>(i) + 0.41 + shift) +
         0.15 * std::cos(1.17 * static_cast<double>(i) + shift);
}

Padded pad_vec(size_t cap, size_t lo0, size_t n, double shift = 0.0,
               double poison_val = kPoisonNeg) {
  Padded pv;
  pv.oracle.resize(n);
  pv.target.resize(cap);
  pv.map_idx.resize(n);
  pv.poison.assign(cap, 1);
  const double step = poison_val < 0 ? -1.0 : 1.0;
  for (size_t i = 0; i < cap; ++i)
    pv.target[i] = poison_val + step * static_cast<double>(i);
  for (size_t k = 0; k < n; ++k) {
    pv.oracle[k] = act_val(k, shift);
    pv.target[lo0 + k] = pv.oracle[k];
    pv.map_idx[k] = lo0 + k;
    pv.poison[lo0 + k] = 0;
  }
  return pv;
}

Padded pad_mat(size_t cap_r, size_t cap_c, size_t r0, size_t nr, size_t c0,
               size_t nc, double shift = 0.0, double poison_val = kPoisonNeg) {
  Padded pm;
  pm.oracle.resize(nr * nc);
  pm.target.resize(cap_r * cap_c);
  pm.map_idx.resize(nr * nc);
  pm.poison.assign(cap_r * cap_c, 1);
  const double step = poison_val < 0 ? -1.0 : 1.0;
  for (size_t i = 0; i < cap_r * cap_c; ++i)
    pm.target[i] = poison_val + step * static_cast<double>(i);
  for (size_t c = 0; c < nc; ++c) {
    for (size_t r = 0; r < nr; ++r) {
      const size_t ti = (r0 + r) + (c0 + c) * cap_r;
      pm.oracle[r + c * nr] = act_val(r * 7 + c * 13, shift);
      pm.target[ti] = pm.oracle[r + c * nr];
      pm.map_idx[r + c * nr] = ti;
      pm.poison[ti] = 0;
    }
  }
  return pm;
}

Padded pad_spd(size_t cap, size_t off, size_t k, double shift = 0.0) {
  Padded pm;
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
      const size_t ti = (off + r) + (off + c) * cap;
      pm.oracle[r + c * k] = v;
      pm.target[ti] = v;
      pm.map_idx[r + c * k] = ti;
      pm.poison[ti] = 0;
    }
  }
  return pm;
}

Padded cat_params(const std::vector<Padded>& parts) {
  Padded out;
  for (const auto& p : parts) {
    const size_t off = out.target.size();
    out.oracle.insert(out.oracle.end(), p.oracle.begin(), p.oracle.end());
    out.target.insert(out.target.end(), p.target.begin(), p.target.end());
    for (size_t idx : p.map_idx) out.map_idx.push_back(off + idx);
    out.poison.insert(out.poison.end(), p.poison.begin(), p.poison.end());
  }
  return out;
}

std::string hide(const std::string& var, const std::string& src,
                 const std::string& guard = "v[1]",
                 const std::string& fallback = "1") {
  return "  int " + var + " = " + src + "; if (" + guard + " > 1e9) " + var +
         " = " + fallback + ";\n";
}

std::string subst(std::string s, const std::string& tok,
                  const std::string& rep) {
  size_t pos = 0;
  while ((pos = s.find(tok, pos)) != std::string::npos) {
    s.replace(pos, tok.size(), rep);
    pos += rep.size();
  }
  return s;
}

struct Producer {
  std::string name, data_decl, data_json, o_param, t_param, prelude, t_expr,
      o_expr;
  Padded p;
};

std::vector<Producer> build_producers() {
  const auto p_app1 = pad_vec(5, 1, 2, 1.6), p_app2 = pad_vec(5, 2, 2, 2.1);
  const auto p_ch = pad_vec(8, 1, 5, 1.8);
  Padded ch{std::vector<double>(p_ch.oracle.begin() + 1, p_ch.oracle.end()),
            p_ch.target,
            std::vector<size_t>(p_ch.map_idx.begin() + 1, p_ch.map_idx.end()),
            p_ch.poison};
  ch.poison[p_ch.map_idx[0]] = 1;
  const auto p_if1 = pad_vec(8, 1, 4, 2.0), p_if2 = pad_vec(8, 3, 4, 2.5);
  Padded p_if{p_if1.oracle, p_if1.target, p_if1.map_idx, p_if1.poison};
  p_if.target.insert(p_if.target.end(), p_if2.target.begin(),
                     p_if2.target.end());
  p_if.poison.insert(p_if.poison.end(), 8, 1);

  return {
      {"rt_between", "int lo_in; int hi_in;", R"({"lo_in":2,"hi_in":5})",
       "vector[4] v;", "vector[8] v;",
       hide("lo", "lo_in") + hide("hi", "hi_in"), "v[lo:hi]", "v",
       pad_vec(8, 1, 4, 0.0)},
      {"rt_upfrom", "int lo_in;", R"({"lo_in":5})", "vector[4] v;",
       "vector[8] v;", hide("lo", "lo_in"), "v[lo:]", "v",
       pad_vec(8, 4, 4, 0.2)},
      {"rt_downfrom", "int hi_in;", R"({"hi_in":4})", "vector[4] v;",
       "vector[8] v;", hide("hi", "hi_in"), "v[:hi]", "v",
       pad_vec(8, 0, 4, 0.4)},
      {"rt_segment", "int lo_in; int n_in;", R"({"lo_in":3,"n_in":4})",
       "vector[4] v;", "vector[8] v;", hide("lo", "lo_in") + hide("n", "n_in"),
       "segment(v, lo, n)", "v", pad_vec(8, 2, 4, 0.6)},
      {"rt_head", "int n_in;", R"({"n_in":4})", "vector[4] v;", "vector[8] v;",
       hide("n", "n_in"), "head(v, n)", "v", pad_vec(8, 0, 4, 0.8)},
      {"rt_tail", "int n_in;", R"({"n_in":4})", "vector[4] v;", "vector[8] v;",
       hide("n", "n_in"), "tail(v, n)", "v", pad_vec(8, 4, 4, 1.0)},
      {"mat_col_slice_static_c", "int lo_in; int hi_in;",
       R"({"lo_in":2,"hi_in":5})", "vector[4] v;", "matrix[8, 3] M;",
       hide("lo", "lo_in", "M[1,1]") + hide("hi", "hi_in", "M[1,1]"),
       "M[lo:hi, 2]", "v", pad_mat(8, 3, 1, 4, 1, 1, 1.2)},
      {"mat_col_slice", "int lo_in; int hi_in; int c_in;",
       R"({"lo_in":2,"hi_in":5,"c_in":2})", "vector[4] v;", "matrix[8, 3] M;",
       hide("lo", "lo_in", "M[1,1]") + hide("hi", "hi_in", "M[1,1]") +
           hide("c", "c_in", "M[1,1]"),
       "M[lo:hi, c]", "v", pad_mat(8, 3, 1, 4, 1, 1, 1.2)},
      {"bounded_local_vec", "int lo_in; int hi_in;", R"({"lo_in":2,"hi_in":5})",
       "vector[4] v;", "vector[8] v;",
       hide("lo", "lo_in") + hide("hi", "hi_in") +
           "  int k = hi - lo + 1;\n  vector[k] b = v[lo:hi];\n",
       "b", "v", pad_vec(8, 1, 4, 1.4)},
      {"bounded_append_row", "int l1_in; int h1_in; int l2_in; int h2_in;",
       R"({"l1_in":2,"h1_in":3,"l2_in":3,"h2_in":4})",
       "vector[2] v; vector[2] w;", "vector[5] v; vector[5] w;",
       hide("l1", "l1_in") + hide("h1", "h1_in") + hide("l2", "l2_in") +
           hide("h2", "h2_in"),
       "append_row(v[l1:h1], w[l2:h2])", "append_row(v, w)",
       cat_params({p_app1, p_app2})},
      {"chained_slice", "int lo_in; int hi_in;", R"({"lo_in":2,"hi_in":6})",
       "vector[4] v;", "vector[8] v;",
       hide("lo", "lo_in") + hide("hi", "hi_in"), "(v[lo:hi])[2:]", "v", ch},
      {"if_else_merge", "int lo_in; int hi_in; int lo2_in; int hi2_in;",
       R"({"lo_in":2,"hi_in":5,"lo2_in":4,"hi2_in":7})", "vector[4] v;",
       "vector[8] v; vector[8] w;",
       hide("lo", "lo_in") + hide("hi", "hi_in") + hide("lo2", "lo2_in") +
           hide("hi2", "hi2_in") +
           "  int flag = 1; if (v[1] > 1e9) flag = 0;\n"
           "  int k = hi - lo + 1;\n"
           "  vector[k] b = flag > 0 ? v[lo:hi] : w[lo2:hi2];\n",
       "b", "v", p_if},
  };
}

void sweep_unary_and_reductions(const std::vector<Producer>& producers) {
  const std::vector<std::pair<std::string, std::string>> consumers = {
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
  const std::set<std::string> core_c = {
      "log",  "cumulative_sum", "reverse",  "sum",
      "mean", "log_sum_exp",    "dot_self", "scalar_mul_l"};
  for (const auto& p : producers) {
    for (const auto& [cn, ce] : consumers) {
      if (p.name != "rt_between" && !core_c.count(cn)) continue;
      const std::string id = p.name + "__" + cn;
      run_pair(
          id,
          "parameters { " + p.o_param +
              " }\nmodel { target += " + subst(ce, "S", p.o_expr) + "; }\n",
          "{}", p.p.oracle,
          "data { " + p.data_decl + " }\nparameters { " + p.t_param +
              " }\nmodel {\n" + p.prelude +
              "  target += " + subst(ce, "S", p.t_expr) + ";\n}\n",
          p.data_json, p.p.target, p.p.map_idx, p.p.poison, expect_for(id));
    }
  }
}

void sweep_binary_mixed_and_ternary() {
  const std::vector<std::pair<std::string, std::string>> ops = {
      {"add", "sum(A + B)"},
      {"sub", "sum(A - B)"},
      {"emul", "sum(A .* B)"},
      {"ediv", "sum(A ./ B)"},
      {"epow", "sum(A .^ B)"},
      {"fmax", "sum(fmax(A, B))"},
      {"fmin", "sum(fmin(A, B))"},
      {"atan2", "sum(atan2(A, B))"},
      {"hypot", "sum(hypot(A, B))"},
      {"lmultiply", "sum(lmultiply(A, B))"},
      {"fmod", "sum(fmod(A, B))"},
      {"fdim", "sum(fdim(A, B))"},
      {"dot_product", "dot_product(A, B)"},
      {"sq_dist", "squared_distance(A, B)"},
      {"dist", "distance(A, B)"},
  };
  const auto p_mix1 =
      cat_params({pad_vec(5, 1, 4, 0.3), pad_vec(8, 2, 4, 1.1)});
  for (const auto& [on, oe] : ops) {
    const std::string id = "mix_upfrom_rt__" + on;
    run_pair(id,
             "parameters { vector[4] a; vector[4] b; }\nmodel { target += " +
                 subst(subst(oe, "A", "a"), "B", "b") + "; }\n",
             "{}", p_mix1.oracle,
             "data { int lo_in; int hi_in; }\n"
             "parameters { vector[5] a; vector[8] b; }\nmodel {\n" +
                 hide("lo", "lo_in", "a[1]") + hide("hi", "hi_in", "a[1]") +
                 "  target += " +
                 subst(subst(oe, "A", "a[2:]"), "B", "b[lo:hi]") + ";\n}\n",
             R"({"lo_in":3,"hi_in":6})", p_mix1.target, p_mix1.map_idx,
             p_mix1.poison, expect_for(id));
  }
  const auto p_mix2 =
      cat_params({pad_vec(8, 1, 4, 0.7), pad_vec(4, 0, 4, 1.5)});
  for (const char* on : {"add", "emul", "dot_product", "sq_dist", "dist"}) {
    for (const auto& [k, oe] : ops) {
      if (k != on) continue;
      const std::string id = "mix_rt_all__" + k;
      run_pair(id,
               "parameters { vector[4] a; vector[4] b; }\nmodel { target += " +
                   subst(subst(oe, "A", "a"), "B", "b") + "; }\n",
               "{}", p_mix2.oracle,
               "data { int lo_in; int hi_in; }\n"
               "parameters { vector[8] a; vector[4] b; }\nmodel {\n" +
                   hide("lo", "lo_in", "a[1]") + hide("hi", "hi_in", "a[1]") +
                   "  target += " +
                   subst(subst(oe, "A", "a[lo:hi]"), "B", "b[:]") + ";\n}\n",
               R"({"lo_in":2,"hi_in":5})", p_mix2.target, p_mix2.map_idx,
               p_mix2.poison, expect_for(id));
    }
  }
  const auto p_updn =
      cat_params({pad_vec(8, 4, 4, 0.9), pad_vec(8, 0, 4, 1.9)});
  run_pair("mix_rtup_rtdown__add",
           "parameters { vector[4] a; vector[4] b; }\nmodel { target += sum(a "
           "+ b); }\n",
           "{}", p_updn.oracle,
           "data { int lo_in; int hi_in; }\nparameters { vector[8] a; "
           "vector[8] b; }\n"
           "model {\n" +
               hide("lo", "lo_in", "a[1]") + hide("hi", "hi_in", "a[1]") +
               "  target += sum(a[lo:] + b[:hi]);\n}\n",
           R"({"lo_in":5,"hi_in":4})", p_updn.target, p_updn.map_idx,
           p_updn.poison, expect_for("mix_rtup_rtdown__add"));
  const auto p_fma = cat_params(
      {pad_vec(8, 1, 4, 0.1), pad_vec(8, 2, 4, 0.5), pad_vec(8, 3, 4, 0.9)});
  run_pair("rt_triple__fma",
           "parameters { vector[4] a; vector[4] b; vector[4] c; }\n"
           "model { target += sum(fma(a, b, c)); }\n",
           "{}", p_fma.oracle,
           "data { int l1_in; int h1_in; int l2_in; int h2_in; int l3_in; int "
           "h3_in; }\n"
           "parameters { vector[8] a; vector[8] b; vector[8] c; }\nmodel {\n" +
               hide("l1", "l1_in", "a[1]") + hide("h1", "h1_in", "a[1]") +
               hide("l2", "l2_in", "a[1]") + hide("h2", "h2_in", "a[1]") +
               hide("l3", "l3_in", "a[1]") + hide("h3", "h3_in", "a[1]") +
               "  target += sum(fma(a[l1:h1], b[l2:h2], c[l3:h3]));\n}\n",
           R"({"l1_in":2,"h1_in":5,"l2_in":3,"h2_in":6,"l3_in":4,"h3_in":7})",
           p_fma.target, p_fma.map_idx, p_fma.poison);
  // Extra distance edge cases: nonidentical, zero (a == b), empty, extreme mag.
  const auto p_d = cat_params({pad_vec(8, 1, 4, 0.2), pad_vec(8, 3, 4, 1.4)});
  const std::string dist_t =
      "data { int l1_in; int h1_in; int l2_in; int h2_in; }\n"
      "parameters { vector[8] a; vector[8] b; }\nmodel {\n" +
      hide("l1", "l1_in", "a[1]") + hide("h1", "h1_in", "a[1]") +
      hide("l2", "l2_in", "a[1]") + hide("h2", "h2_in", "a[1]") +
      "  target += distance(a[l1:h1], b[l2:h2]);\n}\n";
  run_pair("dist__nonidentical",
           "parameters { vector[4] a; vector[4] b; }\n"
           "model { target += distance(a, b); }\n",
           "{}", p_d.oracle, dist_t,
           R"({"l1_in":2,"h1_in":5,"l2_in":4,"h2_in":7})", p_d.target,
           p_d.map_idx, p_d.poison);
  const auto p_dz = pad_vec(8, 1, 4, 0.2);
  run_pair(
      "dist__zero_eq",
      "parameters { vector[4] a; }\nmodel { target += distance(a, a); }\n",
      "{}", p_dz.oracle,
      "data { int l1_in; int h1_in; }\nparameters { vector[8] a; }\nmodel {\n" +
          hide("l1", "l1_in", "a[1]") + hide("h1", "h1_in", "a[1]") +
          "  target += distance(a[l1:h1], a[l1:h1]);\n}\n",
      R"({"l1_in":2,"h1_in":5})", p_dz.target, p_dz.map_idx, p_dz.poison);
  const auto p_de = cat_params({pad_vec(8, 2, 0), pad_vec(8, 2, 0)});
  run_pair("dist__empty_n0",
           "parameters { vector[1] a; }\nmodel { target += 0.0; }\n", "{}",
           {0.0}, dist_t, R"({"l1_in":4,"h1_in":3,"l2_in":5,"h2_in":4})",
           p_de.target, {}, p_de.poison);
  Padded p_dx = p_d;
  for (size_t i = 0; i < 4; ++i) {
    p_dx.oracle[i] *= 1e6;
    p_dx.oracle[4 + i] *= -1e6;
    p_dx.target[p_dx.map_idx[i]] = p_dx.oracle[i];
    p_dx.target[p_dx.map_idx[4 + i]] = p_dx.oracle[4 + i];
  }
  run_pair("dist__extreme_mag",
           "parameters { vector[4] a; vector[4] b; }\n"
           "model { target += distance(a, b); }\n",
           "{}", p_dx.oracle, dist_t,
           R"({"l1_in":2,"h1_in":5,"l2_in":4,"h2_in":7})", p_dx.target,
           p_dx.map_idx, p_dx.poison);
}

void sweep_row_2d_linalg() {
  const auto pm_row = pad_mat(3, 8, 1, 1, 2, 4, 0.4);
  run_pair(
      "mat_row_slice__log",
      "parameters { row_vector[4] rv; }\nmodel { target += sum(log(rv)); }\n",
      "{}", pm_row.oracle,
      "data { int r_in; int lo_in; int hi_in; }\n"
      "parameters { matrix[3, 8] M; }\nmodel {\n" +
          hide("r", "r_in", "M[1,1]") + hide("lo", "lo_in", "M[1,1]") +
          hide("hi", "hi_in", "M[1,1]") +
          "  target += sum(log(M[r, lo:hi]));\n}\n",
      R"({"r_in":2,"lo_in":3,"hi_in":6})", pm_row.target, pm_row.map_idx,
      pm_row.poison, expect_for("mat_row_slice__log"));
  run_pair(
      "mat_row_slice_static_r__log",
      "parameters { row_vector[4] rv; }\nmodel { target += sum(log(rv)); }\n",
      "{}", pm_row.oracle,
      "data { int lo_in; int hi_in; }\n"
      "parameters { matrix[3, 8] M; }\nmodel {\n" +
          hide("lo", "lo_in", "M[1,1]") + hide("hi", "hi_in", "M[1,1]") +
          "  target += sum(log(M[2, lo:hi]));\n}\n",
      R"({"lo_in":3,"hi_in":6})", pm_row.target, pm_row.map_idx, pm_row.poison,
      expect_for("mat_row_slice_static_r__log"));
  const auto p_ac = cat_params({pad_vec(5, 1, 2, 0.2), pad_vec(5, 2, 2, 0.8)});
  run_pair("bounded_append_col__sum",
           "parameters { row_vector[2] a; row_vector[2] b; }\n"
           "model { target += sum(append_col(a, b)); }\n",
           "{}", p_ac.oracle,
           "data { int l1_in; int h1_in; int l2_in; int h2_in; }\n"
           "parameters { row_vector[5] a; row_vector[5] b; }\nmodel {\n" +
               hide("l1", "l1_in", "a[1]") + hide("h1", "h1_in", "a[1]") +
               hide("l2", "l2_in", "a[1]") + hide("h2", "h2_in", "a[1]") +
               "  target += sum(append_col(a[l1:h1], b[l2:h2]));\n}\n",
           R"({"l1_in":2,"h1_in":3,"l2_in":3,"h2_in":4})", p_ac.target,
           p_ac.map_idx, p_ac.poison);
  const auto p_aa = cat_params({pad_vec(5, 1, 2, 0.3), pad_vec(5, 2, 2, 1.1)});
  run_pair("bounded_append_array__sum",
           "parameters { array[2] real a; array[2] real b; }\n"
           "model { target += sum(append_array(a, b)); }\n",
           "{}", p_aa.oracle,
           "data { int l1_in; int h1_in; int l2_in; int h2_in; }\n"
           "parameters { array[5] real a; array[5] real b; }\nmodel {\n" +
               hide("l1", "l1_in", "a[1]") + hide("h1", "h1_in", "a[1]") +
               hide("l2", "l2_in", "a[1]") + hide("h2", "h2_in", "a[1]") +
               "  target += sum(append_array(a[l1:h1], b[l2:h2]));\n}\n",
           R"({"l1_in":2,"h1_in":3,"l2_in":3,"h2_in":4})", p_aa.target,
           p_aa.map_idx, p_aa.poison);
  const auto pm2d = pad_mat(6, 6, 1, 3, 2, 3, 0.5);
  run_pair(
      "mat_block_2d__square",
      "parameters { matrix[3, 3] A; }\nmodel { target += sum(square(A)); }\n",
      "{}", pm2d.oracle,
      "data { int r1_in; int r2_in; int c1_in; int c2_in; }\n"
      "parameters { matrix[6, 6] M; }\nmodel {\n" +
          hide("r1", "r1_in", "M[1,1]") + hide("r2", "r2_in", "M[1,1]") +
          hide("c1", "c1_in", "M[1,1]") + hide("c2", "c2_in", "M[1,1]") +
          "  target += sum(square(M[r1:r2, c1:c2]));\n}\n",
      R"({"r1_in":2,"r2_in":4,"c1_in":3,"c2_in":5})", pm2d.target, pm2d.map_idx,
      pm2d.poison);
  const auto pm_lm = pad_mat(6, 6, 1, 3, 1, 3, 0.6);
  run_pair("bounded_local_mat__crossprod",
           "parameters { matrix[3, 3] A; }\nmodel { target += "
           "sum(crossprod(A)); }\n",
           "{}", pm_lm.oracle,
           "data { int k_in; int r1_in; int c1_in; }\n"
           "parameters { matrix[6, 6] M; }\nmodel {\n" +
               hide("k", "k_in", "M[1,1]") + hide("r1", "r1_in", "M[1,1]") +
               hide("c1", "c1_in", "M[1,1]") +
               "  matrix[k, k] B = M[r1:(r1 + k - 1), c1:(c1 + k - 1)];\n"
               "  target += sum(crossprod(B));\n}\n",
           R"({"k_in":3,"r1_in":2,"c1_in":2})", pm_lm.target, pm_lm.map_idx,
           pm_lm.poison, expect_for("bounded_local_mat__crossprod"));
  const auto p_la =
      cat_params({pad_mat(6, 6, 1, 3, 1, 3, 0.2), pad_vec(6, 2, 3, 0.5)});
  const std::string t_la =
      "data { int k_in; int off_in; int lo_in; }\n"
      "parameters { matrix[6, 6] M; vector[6] v; }\nmodel {\n" +
      hide("k", "k_in") + hide("off", "off_in") + hide("lo", "lo_in") +
      "  matrix[k, k] A = M[off:(off + k - 1), off:(off + k - 1)];\n"
      "  vector[k] vs = v[lo:(lo + k - 1)];\n  row_vector[k] rvs = vs';\n";
  const std::string o_la =
      "parameters { matrix[3, 3] A; vector[3] vs; }\n"
      "model {\n  row_vector[3] rvs = vs';\n";
  for (const auto& [nm, ex] : std::vector<std::pair<std::string, std::string>>{
           {"mat_vec", "sum(A * vs)"},
           {"rv_mat", "sum(rvs * A)"},
           {"rv_vec", "rvs * vs"},
           {"vec_rv", "sum(vs * rvs)"},
           {"diag_pre_mul", "sum(diag_pre_multiply(vs, A))"},
           {"crossprod", "sum(crossprod(A))"},
           {"tcrossprod", "sum(tcrossprod(A))"},
           {"mdivide_lt_low", "sum(mdivide_left_tri_low(A, vs))"}}) {
    const std::string id = "linalg__" + nm;
    run_pair(id, o_la + "  target += " + ex + ";\n}\n", "{}", p_la.oracle,
             t_la + "  target += " + ex + ";\n}\n",
             R"({"k_in":3,"off_in":2,"lo_in":3})", p_la.target, p_la.map_idx,
             p_la.poison, expect_for(id));
  }
  const auto p_sp = cat_params({pad_spd(6, 1, 3), pad_vec(6, 2, 3, 0.7)});
  const std::string t_sp =
      "data { int k_in; int off_in; int lo_in; }\n"
      "parameters { matrix[6, 6] M; vector[6] v; }\nmodel {\n" +
      hide("k", "k_in") + hide("off", "off_in") + hide("lo", "lo_in") +
      "  matrix[k, k] S = 0.5 * (M[off:(off+k-1), off:(off+k-1)] + "
      "M[off:(off+k-1), off:(off+k-1)]');\n"
      "  vector[k] vs = v[lo:(lo + k - 1)];\n";
  const std::string o_sp =
      "parameters { matrix[3, 3] M; vector[3] vs; }\n"
      "model {\n  matrix[3, 3] S = 0.5 * (M + M');\n";
  for (const auto& [id, oe, te] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"linalg__cholesky", "sum(cholesky_decompose(S))",
            "sum(cholesky_decompose(S))"},
           {"linalg__quad_form", "quad_form(S, vs)", "quad_form(S, vs)"},
           {"density__multi_normal",
            "multi_normal_lpdf(vs | rep_vector(0.0, 3), S)",
            "multi_normal_lpdf(vs | rep_vector(0.0, k), S)"}}) {
    run_pair(id, o_sp + "  target += " + oe + ";\n}\n", "{}", p_sp.oracle,
             t_sp + "  target += " + te + ";\n}\n",
             R"({"k_in":3,"off_in":2,"lo_in":3})", p_sp.target, p_sp.map_idx,
             p_sp.poison);
  }
}

void sweep_densities_and_suspects() {
  const auto pv = pad_vec(8, 1, 4, 0.3);
  const std::string dj = R"({"lo_in":2,"hi_in":5,"yb":[1,0,1,0]})";
  const std::string t_pre =
      "data { int lo_in; int hi_in; array[4] int yb; }\n"
      "parameters { vector[8] v; }\nmodel {\n" +
      hide("lo", "lo_in") + hide("hi", "hi_in");
  const std::string t_bv =
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
      hide("lo", "lo_in") + hide("hi", "hi_in") +
      "  int k = hi - lo + 1;\n  vector[k] b = v[lo:hi];\n";

  for (const auto& [id, o_body, t_body, od, td] :
       std::vector<std::tuple<std::string, std::string, std::string,
                              std::string, std::string>>{
           {"density__normal_lpdf",
            "parameters { vector[4] v; }\nmodel { target += normal_lpdf(v | "
            "0.2, 1.3); }\n",
            t_pre + "  target += normal_lpdf(v[lo:hi] | 0.2, 1.3);\n}\n", "{}",
            dj},
           {"density__normal_lupdf",
            "parameters { vector[4] v; }\nmodel { target += normal_lupdf(v | "
            "0.2, 1.3); }\n",
            t_pre + "  target += normal_lupdf(v[lo:hi] | 0.2, 1.3);\n}\n", "{}",
            dj},
           {"density__bernoulli_logit",
            "data { array[4] int yb; }\nparameters { vector[4] v; }\nmodel { "
            "target += bernoulli_logit_lpmf(yb | v); }\n",
            t_pre + "  target += bernoulli_logit_lpmf(yb | v[lo:hi]);\n}\n",
            R"({"yb":[1,0,1,0]})", dj},
           {"density__categorical_logit",
            "parameters { vector[4] v; }\nmodel { target += "
            "categorical_logit_lpmf(2 | v); }\n",
            t_pre + "  target += categorical_logit_lpmf(2 | v[lo:hi]);\n}\n",
            "{}", dj},
           {"density__student_t_cdf",
            "parameters { vector[4] v; }\nmodel { target += "
            "log(student_t_cdf(v | 4.0, 0.1, 1.2)); }\n",
            t_pre + "  target += log(student_t_cdf(v[lo:hi] | 4.0, 0.1, "
                    "1.2));\n}\n",
            "{}", dj},
           {"density__std_normal",
            "parameters { vector[4] v; }\nmodel { target += "
            "std_normal_lpdf(v); }\n",
            t_pre + "  target += std_normal_lpdf(v[lo:hi]);\n}\n", "{}", dj},
           {"density__poisson_log",
            "data { array[4] int yb; }\nparameters { vector[4] v; }\nmodel { "
            "target += poisson_log_lpmf(yb | v); }\n",
            t_pre + "  target += poisson_log_lpmf(yb | v[lo:hi]);\n}\n",
            R"({"yb":[1,0,2,3]})", R"({"lo_in":2,"hi_in":5,"yb":[1,0,2,3]})"},
           {"density__gamma",
            "parameters { vector[4] v; }\nmodel { target += gamma_lpdf(v | "
            "2.0, 1.5); }\n",
            t_pre + "  target += gamma_lpdf(v[lo:hi] | 2.0, 1.5);\n}\n", "{}",
            dj},
           {"density__cauchy",
            "parameters { vector[4] v; }\nmodel { target += cauchy_lpdf(v | "
            "0.2, 1.3); }\n",
            t_pre + "  target += cauchy_lpdf(v[lo:hi] | 0.2, 1.3);\n}\n", "{}",
            dj},
           {"density__softmax",
            "parameters { vector[4] v; }\nmodel { target += "
            "sum(square(softmax(v))); }\n",
            t_pre + "  target += sum(square(softmax(v[lo:hi])));\n}\n", "{}",
            dj},
           {"density__log_softmax",
            "parameters { vector[4] v; }\nmodel { target += "
            "sum(square(log_softmax(v))); }\n",
            t_pre + "  target += sum(square(log_softmax(v[lo:hi])));\n}\n",
            "{}", dj},
           {"density__normal_mixed_args",
            "data { vector[4] yv; }\nparameters { vector[4] v; }\nmodel { "
            "target += normal_lpdf(yv | v, 1.2); }\n",
            "data { int lo_in; int hi_in; vector[4] yv; }\nparameters { "
            "vector[8] v; }\nmodel {\n" +
                hide("lo", "lo_in") + hide("hi", "hi_in") +
                "  target += normal_lpdf(yv | v[lo:hi], 1.2);\n}\n",
            R"({"yv":[0.1,0.5,-0.3,0.9]})",
            R"({"lo_in":2,"hi_in":5,"yv":[0.1,0.5,-0.3,0.9]})"},
           {"density__ordered_logistic",
            "data { array[4] int y; }\nparameters { vector[4] v; }\nmodel { "
            "target += ordered_logistic_lpmf(y | v, [-0.5, 0.5]'); }\n",
            "data { int lo_in; int hi_in; array[4] int y; }\nparameters { "
            "vector[8] v; }\nmodel {\n" +
                hide("lo", "lo_in") + hide("hi", "hi_in") +
                "  target += ordered_logistic_lpmf(y | v[lo:hi], [-0.5, "
                "0.5]');\n}\n",
            R"({"y":[1,2,3,2]})", R"({"lo_in":2,"hi_in":5,"y":[1,2,3,2]})"},
           {"unary__diag_matrix",
            "parameters { vector[4] v; }\nmodel { target += "
            "sum(square(diag_matrix(v))); }\n",
            t_pre + "  target += sum(square(diag_matrix(v[lo:hi])));\n}\n",
            "{}", dj},
       }) {
    run_pair(id, o_body, od, pv.oracle, t_body, td, pv.target, pv.map_idx,
             pv.poison, expect_for(id));
  }

  // Positive-poison sort_desc checks (negative poison hides in masked tail).
  const auto pp = pad_vec(8, 1, 4, 0.3, kPoisonPos);
  for (const auto& [id, t_src, td] :
       std::vector<std::tuple<std::string, std::string, std::string>>{
           {"suspect__sort_desc_pos_poison",
            t_bv + "  target += sum(square(sort_desc(b)));\n}\n",
            R"({"lo_in":2,"hi_in":5})"},
           {"suspect__rt_sort_desc_pos_poison",
            t_pre + "  target += sum(square(sort_desc(v[lo:hi])));\n}\n",
            dj}}) {
    run_pair(id,
             "parameters { vector[4] v; }\nmodel { target += "
             "sum(square(sort_desc(v))); }\n",
             "{}", pp.oracle, t_src, td, pp.target, pp.map_idx, pp.poison,
             expect_for(id));
  }

  // Unsorted distinct input (position-weighted) and tie input (symmetric)
  // so sort_desc performs real descending swaps without relying on unstable
  // std::sort tie-break ordering.
  {
    auto mk_padded = [](const std::vector<double>& xs) {
      Padded p{xs, std::vector<double>(8, kPoisonPos), std::vector<size_t>(4),
               std::vector<uint8_t>(8, 1)};
      for (int i = 0; i < 4; ++i) {
        p.target[1 + i] = xs[i];
        p.map_idx[i] = 1 + i;
        p.poison[1 + i] = 0;
      }
      return p;
    };
    const Padded pu = mk_padded({-0.2, 1.4, -0.9, 0.7});
    const std::string om =
        "parameters { vector[4] v; }\nmodel { target += "
        "dot_product([1.0, 2.0, 3.0, 4.0]', sort_desc(v)); }\n";
    run_pair("suspect__sort_desc_unsorted", om, "{}", pu.oracle,
             t_bv +
                 "  target += dot_product([1.0, 2.0, 3.0, 4.0]', "
                 "sort_desc(b));\n}\n",
             R"({"lo_in":2,"hi_in":5})", pu.target, pu.map_idx, pu.poison,
             expect_for("suspect__sort_desc_unsorted"));
    run_pair("suspect__rt_sort_desc_unsorted", om, "{}", pu.oracle,
             t_pre +
                 "  target += dot_product([1.0, 2.0, 3.0, 4.0]', "
                 "sort_desc(v[lo:hi]));\n}\n",
             dj, pu.target, pu.map_idx, pu.poison,
             expect_for("suspect__rt_sort_desc_unsorted"));
    const Padded pt = mk_padded({-0.2, 1.4, -0.2, 0.7});
    const std::string omt =
        "parameters { vector[4] v; }\nmodel { target += "
        "sum(square(sort_desc(v))); }\n";
    run_pair("suspect__sort_desc_tie", omt, "{}", pt.oracle,
             t_bv + "  target += sum(square(sort_desc(b)));\n}\n",
             R"({"lo_in":2,"hi_in":5})", pt.target, pt.map_idx, pt.poison,
             expect_for("suspect__sort_desc_tie"));
    run_pair("suspect__rt_sort_desc_tie", omt, "{}", pt.oracle,
             t_pre + "  target += sum(square(sort_desc(v[lo:hi])));\n}\n", dj,
             pt.target, pt.map_idx, pt.poison,
             expect_for("suspect__rt_sort_desc_tie"));
  }

  for (const auto& [nm, ex] : std::vector<std::pair<std::string, std::string>>{
           {"softmax_bvec", "sum(square(softmax(S)))"},
           {"log_softmax_bvec", "sum(square(log_softmax(S)))"},
           {"sort_asc", "dot_product([1.0, 2.0, 3.0, 4.0]', sort_asc(S))"},
           {"sort_desc", "dot_product([1.0, 2.0, 3.0, 4.0]', sort_desc(S))"},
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
           {"rep_vec_sum", "sum(rep_vector(sum(S), 3))"}}) {
    const std::string id = "suspect__" + nm;
    run_pair(id,
             "parameters { vector[4] v; }\nmodel { target += " +
                 subst(ex, "S", "v") + "; }\n",
             "{}", pv.oracle,
             t_bv + "  target += " + subst(ex, "S", "b") + ";\n}\n",
             R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison,
             expect_for(id));
  }
  for (const auto& [nm, ex] : std::vector<std::pair<std::string, std::string>>{
           {"rt_sort_asc", "dot_product([1.0, 2.0, 3.0, 4.0]', sort_asc(S))"},
           {"rt_sort_desc", "dot_product([1.0, 2.0, 3.0, 4.0]', sort_desc(S))"},
           {"rt_norm1", "norm1(S)"},
           {"rt_norm2", "norm2(S)"},
           {"rt_distance_self", "distance(S, S)"},
           {"rt_gp_exp_quad_cov",
            "sum(square(gp_exp_quad_cov(to_array_1d(S), 1.2, 0.8)))"}}) {
    const std::string id = "suspect__" + nm;
    run_pair(id,
             "parameters { vector[4] v; }\nmodel { target += " +
                 subst(ex, "S", "v") + "; }\n",
             "{}", pv.oracle,
             t_pre + "  target += " + subst(ex, "S", "v[lo:hi]") + ";\n}\n", dj,
             pv.target, pv.map_idx, pv.poison, expect_for(id));
  }
}

void sweep_control_flow_assign_udf_and_edges() {
  const auto pv = pad_vec(8, 1, 4, 0.3);
  const auto pw = pad_vec(8, 3, 4, 2.5);
  Padded p_t = pv;
  p_t.target.insert(p_t.target.end(), pw.target.begin(), pw.target.end());
  p_t.poison.insert(p_t.poison.end(), 8, 1);
  Padded p_f{pw.oracle, pv.target, {}, std::vector<uint8_t>(8, 1)};
  p_f.target.insert(p_f.target.end(), pw.target.begin(), pw.target.end());
  for (size_t idx : pw.map_idx) p_f.map_idx.push_back(8 + idx);
  p_f.poison.insert(p_f.poison.end(), pw.poison.begin(), pw.poison.end());

  const std::string stmt_if_src =
      "data { int flag_in; int lo_in; int hi_in; int lo2_in; int hi2_in; }\n"
      "parameters { vector[8] v; vector[8] w; }\nmodel {\n" +
      hide("flag", "flag_in", "v[1]", "0") + hide("lo", "lo_in") +
      hide("hi", "hi_in") + hide("lo2", "lo2_in") + hide("hi2", "hi2_in") +
      "  int k = hi - lo + 1;\n  vector[k] b;\n"
      "  if (flag > 0) b = v[lo:hi]; else b = w[lo2:hi2];\n"
      "  target += sum(log(b));\n}\n";
  const std::string tern_if_src =
      "data { int flag_in; int lo_in; int hi_in; int lo2_in; int hi2_in; }\n"
      "parameters { vector[8] v; vector[8] w; }\nmodel {\n" +
      hide("flag", "flag_in", "v[1]", "0") + hide("lo", "lo_in") +
      hide("hi", "hi_in") + hide("lo2", "lo2_in") + hide("hi2", "hi2_in") +
      "  int k = hi - lo + 1;\n"
      "  vector[k] b = flag > 0 ? v[lo:hi] : w[lo2:hi2];\n"
      "  target += sum(log(b));\n}\n";
  run_pair("stmt_if_else_bounded_vec",
           "parameters { vector[4] v; }\nmodel { target += sum(log(v)); }\n",
           "{}", pv.oracle, stmt_if_src,
           R"({"flag_in":1,"lo_in":2,"hi_in":5,"lo2_in":4,"hi2_in":7})",
           p_t.target, p_t.map_idx, p_t.poison);
  run_pair("stmt_if_else__arm_false",
           "parameters { vector[4] v; }\nmodel { target += sum(log(v)); }\n",
           "{}", p_f.oracle, stmt_if_src,
           R"({"flag_in":0,"lo_in":2,"hi_in":5,"lo2_in":4,"hi2_in":7})",
           p_f.target, p_f.map_idx, p_f.poison);
  run_pair("ternary_if_else__arm_false",
           "parameters { vector[4] v; }\nmodel { target += sum(log(v)); }\n",
           "{}", p_f.oracle, tern_if_src,
           R"({"flag_in":0,"lo_in":2,"hi_in":5,"lo2_in":4,"hi2_in":7})",
           p_f.target, p_f.map_idx, p_f.poison);

  // Mixed static + bounded arm merge with matching capacity.
  const auto p_st = pad_vec(8, 0, 8, 1.3);
  Padded pm_t{pv.oracle, pv.target, pv.map_idx, pv.poison};
  pm_t.target.insert(pm_t.target.end(), p_st.target.begin(), p_st.target.end());
  pm_t.poison.insert(pm_t.poison.end(), 8, 1);
  Padded pm_f{p_st.oracle, pv.target, {}, std::vector<uint8_t>(8, 1)};
  pm_f.target.insert(pm_f.target.end(), p_st.target.begin(), p_st.target.end());
  for (size_t i = 0; i < 8; ++i) pm_f.map_idx.push_back(8 + i);
  pm_f.poison.insert(pm_f.poison.end(), 8, 0);
  const std::string mix_merge =
      "data { int flag_in; int lo_in; int hi_in; }\n"
      "parameters { vector[8] v; vector[8] s; }\nmodel {\n" +
      hide("flag", "flag_in", "v[1]", "0") + hide("lo", "lo_in") +
      hide("hi", "hi_in") +
      "  target += sum(log(flag > 0 ? v[lo:hi] : s));\n}\n";
  run_pair("merge__mixed_static_bounded_arm_t",
           "parameters { vector[4] v; }\nmodel { target += sum(log(v)); }\n",
           "{}", pm_t.oracle, mix_merge, R"({"flag_in":1,"lo_in":2,"hi_in":5})",
           pm_t.target, pm_t.map_idx, pm_t.poison);
  run_pair("merge__mixed_static_bounded_arm_f",
           "parameters { vector[8] s; }\nmodel { target += sum(log(s)); }\n",
           "{}", pm_f.oracle, mix_merge, R"({"flag_in":0,"lo_in":2,"hi_in":5})",
           pm_f.target, pm_f.map_idx, pm_f.poison);

  // Assignments, UDFs, loops.
  const auto pv_a = pad_vec(8, 2, 4, 0.2);
  run_pair(
      "assign__static_lhs_rt_rhs",
      "parameters { vector[4] v; }\nmodel {\n  vector[6] y = rep_vector(0.0, "
      "6);\n"
      "  y[2:5] = v;\n  target += sum(square(y));\n}\n",
      "{}", pv.oracle,
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
          hide("lo", "lo_in") + hide("hi", "hi_in") +
          "  vector[6] y = rep_vector(0.0, 6);\n  y[2:5] = v[lo:hi];\n"
          "  target += sum(square(y));\n}\n",
      R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison);
  run_pair("assign__lhs_slice_rhs_slice",
           "parameters { vector[4] v; }\nmodel {\n  vector[4] y = "
           "rep_vector(0.0, 4);\n"
           "  y = v;\n  target += sum(square(y));\n}\n",
           "{}", pv_a.oracle,
           "data { int lo_in; int hi_in; int l2_in; int h2_in; }\n"
           "parameters { vector[8] v; }\nmodel {\n" +
               hide("lo", "lo_in") + hide("hi", "hi_in") + hide("l2", "l2_in") +
               hide("h2", "h2_in") +
               "  vector[8] y = rep_vector(0.0, 8);\n  y[l2:h2] = v[lo:hi];\n"
               "  target += sum(square(y[l2:h2]));\n}\n",
           R"({"lo_in":3,"hi_in":6,"l2_in":2,"h2_in":5})", pv_a.target,
           pv_a.map_idx, pv_a.poison,
           expect_for("assign__lhs_slice_rhs_slice"));

  const auto pv_u = pad_vec(8, 1, 4, 0.5);
  run_pair(
      "udf__pass_bounded_slice",
      "functions { real f(vector x) { return sum(exp(x)); } }\n"
      "parameters { vector[4] v; }\nmodel { target += f(v); }\n",
      "{}", pv_u.oracle,
      "functions { real f(vector x) { return sum(exp(x)); } }\n"
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
          hide("lo", "lo_in") + hide("hi", "hi_in") +
          "  target += f(v[lo:hi]);\n}\n",
      R"({"lo_in":2,"hi_in":5})", pv_u.target, pv_u.map_idx, pv_u.poison);
  run_pair(
      "udf__return_bounded_slice",
      "functions { vector g(vector x) { return x; } }\n"
      "parameters { vector[4] v; }\nmodel { target += sum(square(g(v))); }\n",
      "{}", pv_u.oracle,
      "functions { vector g(vector x, int lo, int hi) { return x[lo:hi]; } }\n"
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
          hide("lo", "lo_in") + hide("hi", "hi_in") +
          "  target += sum(square(g(v, lo, hi)));\n}\n",
      R"({"lo_in":2,"hi_in":5})", pv_u.target, pv_u.map_idx, pv_u.poison);

  const auto pv_l = pad_vec(8, 1, 6, 0.4);
  const std::string o_loop =
      "parameters { vector[6] v; }\nmodel {\n"
      "  target += sum(square(v[1:2])) + sum(square(v[2:4])) + "
      "sum(square(v[4:6]));\n}\n";
  run_pair("loop__varying_lo_hi", o_loop, "{}", pv_l.oracle,
           "data { array[3] int lo; array[3] int hi; }\nparameters { vector[8] "
           "v; }\n"
           "model { for (t in 1:3) target += sum(square(v[lo[t]:hi[t]])); }\n",
           R"({"lo":[2,3,5],"hi":[3,5,7]})", pv_l.target, pv_l.map_idx,
           pv_l.poison);
  run_pair("while__varying_lo_hi", o_loop, "{}", pv_l.oracle,
           "data { array[3] int lo; array[3] int hi; }\nparameters { vector[8] "
           "v; }\n"
           "model { int t = 1; while (t <= 3) {\n"
           "  target += sum(square(v[lo[t]:hi[t]])); t += 1; } }\n",
           R"({"lo":[2,3,5],"hi":[3,5,7]})", pv_l.target, pv_l.map_idx,
           pv_l.poison);

  // Loop-carried bounded container across 0, 1, and N iterations (For and
  // While, with While reading size(b) in its condition and reassigning b from
  // a different poisoned backing slice in its body).
  const auto p_wc =
      cat_params({pad_vec(8, 0, 4, 0.35), pad_vec(8, 2, 4, 1.25)});
  const std::string for_car =
      "data { int n_in; int k_in; }\n"
      "parameters { vector[8] v; vector[8] w; }\nmodel {\n" +
      hide("n", "n_in") + hide("k", "k_in") +
      "  vector[k] b = v[1:k];\n"
      "  for (t in 1:n) {\n"
      "    b = (t == 1) ? w[3:(2 + k)] : v[1:k];\n"
      "    target += sum(square(b));\n"
      "  }\n"
      "  target += sum(b);\n}\n";
  const std::string wh_car =
      "data { int n_in; int k_in; }\n"
      "parameters { vector[8] v; vector[8] w; }\nmodel {\n" +
      hide("n", "n_in") + hide("k", "k_in") +
      "  vector[k] b = v[1:k];\n"
      "  int t = 1;\n"
      "  while (t <= n && size(b) == k) {\n"
      "    b = (t == 1) ? w[3:(2 + k)] : v[1:k];\n"
      "    target += sum(square(b));\n"
      "    t += 1;\n"
      "  }\n"
      "  target += sum(b);\n}\n";
  Padded wc0{std::vector<double>(p_wc.oracle.begin(), p_wc.oracle.begin() + 4),
             p_wc.target,
             {0, 1, 2, 3},
             std::vector<uint8_t>(16, 1)};
  for (size_t i = 0; i < 4; ++i) wc0.poison[i] = 0;
  Padded wc1{
      std::vector<double>(p_wc.oracle.begin() + 4, p_wc.oracle.begin() + 8),
      p_wc.target,
      {10, 11, 12, 13},
      std::vector<uint8_t>(16, 1)};
  for (size_t i = 0; i < 4; ++i) wc1.poison[10 + i] = 0;
  run_pair("for_carried__iters_0",
           "parameters { vector[4] v; }\nmodel { target += sum(v); }\n", "{}",
           wc0.oracle, for_car, R"({"n_in":0,"k_in":4})", wc0.target,
           wc0.map_idx, wc0.poison);
  run_pair("for_carried__iters_1",
           "parameters { vector[4] w; }\nmodel { target += sum(square(w)) + "
           "sum(w); }\n",
           "{}", wc1.oracle, for_car, R"({"n_in":1,"k_in":4})", wc1.target,
           wc1.map_idx, wc1.poison);
  run_pair("for_carried__iters_n",
           "parameters { vector[4] v; vector[4] w; }\nmodel {\n"
           "  target += sum(square(w)) + 2 * sum(square(v)) + sum(v);\n}\n",
           "{}", p_wc.oracle, for_car, R"({"n_in":3,"k_in":4})", p_wc.target,
           p_wc.map_idx, p_wc.poison);
  run_pair("while_carried__iters_0",
           "parameters { vector[4] v; }\nmodel { target += sum(v); }\n", "{}",
           wc0.oracle, wh_car, R"({"n_in":0,"k_in":4})", wc0.target,
           wc0.map_idx, wc0.poison);
  run_pair("while_carried__iters_1",
           "parameters { vector[4] w; }\nmodel { target += sum(square(w)) + "
           "sum(w); }\n",
           "{}", wc1.oracle, wh_car, R"({"n_in":1,"k_in":4})", wc1.target,
           wc1.map_idx, wc1.poison);
  run_pair("while_carried__iters_n",
           "parameters { vector[4] v; vector[4] w; }\nmodel {\n"
           "  target += sum(square(w)) + 2 * sum(square(v)) + sum(v);\n}\n",
           "{}", p_wc.oracle, wh_car, R"({"n_in":3,"k_in":4})", p_wc.target,
           p_wc.map_idx, p_wc.poison);

  // break / continue / early return with bounded containers.
  const auto pv_c = pad_vec(8, 0, 5, 0.35);
  const auto sub_p = [&](size_t len) {
    Padded s{
        std::vector<double>(pv_c.oracle.begin(), pv_c.oracle.begin() + len),
        pv_c.target,
        std::vector<size_t>(pv_c.map_idx.begin(), pv_c.map_idx.begin() + len),
        pv_c.poison};
    for (size_t i = len; i < s.poison.size(); ++i) s.poison[i] = 1;
    return s;
  };
  const auto p3 = sub_p(3);
  run_pair("cf__break_bounded",
           "parameters { vector[3] v; }\nmodel { target += sum(square(v[1:2])) "
           "+ sum(square(v[1:3])); }\n",
           "{}", p3.oracle,
           "data { int n_in; }\nparameters { vector[8] v; }\nmodel {\n" +
               hide("n", "n_in") +
               "  for (t in 2:n) { target += sum(square(v[1:t])); if (t == 3) "
               "break; }\n}\n",
           R"({"n_in":6})", p3.target, p3.map_idx, p3.poison);
  run_pair(
      "cf__continue_bounded",
      "parameters { vector[3] v; }\nmodel { target += sum(square(v[1:3])); }\n",
      "{}", p3.oracle,
      "data { int n_in; }\nparameters { vector[8] v; }\nmodel {\n" +
          hide("n", "n_in") +
          "  for (t in 2:n) { if (t == 2) continue; target += "
          "sum(square(v[1:t])); }\n}\n",
      R"({"n_in":3})", p3.target, p3.map_idx, p3.poison);
  run_pair(
      "cf__early_return_bounded",
      "functions { real f(vector v, int lo, int hi) {\n"
      "  if (hi - lo > 0) return sum(square(v[lo:hi])); return 0.0; } }\n"
      "parameters { vector[4] v; }\nmodel { target += sum(square(v)); }\n",
      "{}", pv.oracle,
      "functions { real f(vector v, int lo, int hi) {\n"
      "  if (hi - lo > 0) return sum(square(v[lo:hi])); return 0.0; } }\n"
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
          hide("lo", "lo_in") + hide("hi", "hi_in") +
          "  target += f(v, lo, hi);\n}\n",
      R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison);

  // Edge sizes: len = 0, 1, cap.
  const auto p0 = pad_vec(8, 2, 0), p1 = pad_vec(8, 3, 1, 0.6),
             pf = pad_vec(8, 0, 8, 0.9);
  const std::string e_src =
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
      hide("lo", "lo_in") + hide("hi", "hi_in");
  run_pair("edge__len_0",
           "parameters { vector[1] d; }\nmodel { target += 0.0; }\n", "{}",
           {0.0}, e_src + "  target += sum(v[lo:hi]);\n}\n",
           R"({"lo_in":4,"hi_in":3})", p0.target, {}, p0.poison);
  run_pair("edge__len_1",
           "parameters { vector[1] v; }\nmodel { target += sum(exp(v)); }\n",
           "{}", p1.oracle, e_src + "  target += sum(exp(v[lo:hi]));\n}\n",
           R"({"lo_in":4,"hi_in":4})", p1.target, p1.map_idx, p1.poison);
  run_pair("edge__len_cap",
           "parameters { vector[8] v; }\nmodel { target += sum(exp(v)); }\n",
           "{}", pf.oracle, e_src + "  target += sum(exp(v[lo:hi]));\n}\n",
           R"({"lo_in":1,"hi_in":8})", pf.target, pf.map_idx, pf.poison);
}

void sweep_bounded_refusals_and_rejections() {
  // Architectural fail-closed refusals from Codex Astra plan audit.
  {
    const auto pv = pad_vec(8, 1, 4, 0.25, kPoisonNeg);
    const auto pw = pad_vec(6, 0, 4, 0.5, kPoisonPos);
    Padded pd = cat_params({pv, pw});
    pd.oracle = pv.oracle;
    pd.oracle.insert(pd.oracle.end(), pw.oracle.begin(), pw.oracle.end());
    run_pair("merge__diff_cap",
             "parameters { vector[4] v; vector[4] w; }\n"
             "model { target += sum(v); }\n",
             "{}", pd.oracle,
             "data { int lo_in; int hi_in; }\nparameters { vector[8] v; "
             "vector[6] w; }\n"
             "model {\n" +
                 hide("lo", "lo_in") + hide("hi", "hi_in") +
                 "  int flag = 1; if (v[1] > 1e9) flag = 0;\n"
                 "  target += sum(flag > 0 ? v[lo:hi] : w[1:4]);\n}\n",
             R"({"lo_in":2,"hi_in":5})", pd.target, pd.map_idx, pd.poison);
  }
  {
    const auto pA = pad_mat(4, 3, 0, 2, 0, 2, 0.2, kPoisonNeg);
    const auto pB = pad_mat(3, 4, 0, 2, 0, 2, 0.4, kPoisonPos);
    Padded pd = cat_params({pA, pB});
    pd.oracle = pA.oracle;
    pd.oracle.insert(pd.oracle.end(), pB.oracle.begin(), pB.oracle.end());
    run_pair(
        "merge__diff_mat_stride",
        "parameters { matrix[2, 2] A; matrix[2, 2] B; }\n"
        "model { target += sum(A); }\n",
        "{}", pd.oracle,
        "data { int k_in; }\nparameters { matrix[4, 3] A; matrix[3, 4] B; }\n"
        "model {\n" +
            hide("k", "k_in", "A[1,1]") +
            "  int flag = 1; if (A[1,1] > 1e9) flag = 0;\n"
            "  target += sum(flag > 0 ? A[1:k, 1:k] : B[1:k, 1:k]);\n}\n",
        R"({"k_in":2})", pd.target, pd.map_idx, pd.poison);
  }
  {
    const auto pv = pad_vec(8, 1, 4, 0.25, kPoisonNeg);
    run_pair_write_array(
        "write_array__tp_bounded",
        "parameters { vector[4] v; }\n"
        "transformed parameters { vector[4] b = v; }\n"
        "model { target += sum(square(b)); }\n",
        "{}", pv.oracle,
        "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\n"
        "transformed parameters {\n"
        "  vector[4] b;\n"
        "  {\n" +
            hide("lo", "lo_in") + hide("hi", "hi_in") +
            "    b = v[lo:hi];\n  }\n}\n"
            "model { target += sum(square(b)); }\n",
        R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison,
        /*is_gq=*/false);
    run_pair_write_array(
        "write_array__gq_bounded",
        "parameters { vector[4] v; }\n"
        "model { target += sum(square(v)); }\n"
        "generated quantities { vector[4] b = v; }\n",
        "{}", pv.oracle,
        "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\n"
        "model { target += sum(square(v[2:5])); }\n"
        "generated quantities {\n"
        "  vector[4] b;\n"
        "  {\n" +
            hide("lo", "lo_in") + hide("hi", "hi_in") +
            "    b = v[lo:hi];\n  }\n}\n",
        R"({"lo_in":2,"hi_in":5})", pv.target, pv.map_idx, pv.poison,
        /*is_gq=*/true);
  }
  {
    const auto pv = pad_vec(8, 0, 6, 0.15, kPoisonPos);
    run_pair("rolled_loop__unroll_fallback_softmax",
             "parameters { vector[6] v; }\n"
             "model {\n"
             "  int idx = 0;\n"
             "  for (g in 1:3) {\n"
             "    target += sum(square(softmax(v[idx + 1:idx + 2])));\n"
             "    idx += 2;\n"
             "  }\n"
             "}\n",
             "{}", pv.oracle,
             "parameters { vector[8] v; }\n"
             "model {\n"
             "  int idx = 0;\n"
             "  for (g in 1:3) {\n"
             "    target += sum(square(softmax(v[idx + 1:idx + 2])));\n"
             "    idx += 2;\n"
             "  }\n"
             "}\n",
             "{}", pv.target, pv.map_idx, pv.poison);
  }
  {
    const auto pm = pad_mat(4, 4, 0, 2, 0, 2, 0.25);
    run_pair("suspect__trace_bmat",
             "parameters { matrix[2, 2] M; }\nmodel { target += trace(M); }\n",
             "{}", pm.oracle,
             "data { int k_in; }\nparameters { matrix[4, 4] M; }\nmodel {\n" +
                 hide("k", "k_in", "M[1,1]") +
                 "  target += trace(M[1:k, 1:k]);\n}\n",
             R"({"k_in":2})", pm.target, pm.map_idx, pm.poison);
  }
  {
    const auto pv = pad_vec(8, 1, 4, 0.25, kPoisonPos);
    run_pair("reduce_sum__bounded",
             "functions {\n"
             "  real ps(array[] real ys, int s, int e, vector b) { "
             "return sum(b); }\n}\n"
             "data { array[4] real ys; }\n"
             "parameters { vector[4] b; }\nmodel {\n"
             "  target += reduce_sum(ps, ys, 1, b);\n}\n",
             R"({"ys":[1,2,3,4]})", pv.oracle,
             "functions {\n"
             "  real ps(array[] real ys, int s, int e, vector b) { "
             "return sum(b); }\n}\n"
             "data { array[4] real ys; int lo_in; int hi_in; }\n"
             "parameters { vector[8] v; }\nmodel {\n" +
                 hide("lo", "lo_in") + hide("hi", "hi_in") +
                 "  target += reduce_sum(ps, ys, 1, v[lo:hi]);\n}\n",
             R"({"ys":[1,2,3,4],"lo_in":2,"hi_in":5})", pv.target, pv.map_idx,
             pv.poison);
  }
  {
    const auto pv = pad_vec(8, 1, 4, 0.25, kPoisonNeg);
    const auto pt = pad_vec(1, 0, 1, 0.7);
    Padded pd = cat_params({pv, pt});
    pd.oracle = pv.oracle;
    pd.oracle.insert(pd.oracle.end(), pt.oracle.begin(), pt.oracle.end());
    run_pair(
        "map_rect__bounded",
        "functions {\n"
        "  vector mr(vector phi, vector th, data array[] real xr, data array[] "
        "int xi) {\n"
        "    return [sum(phi) + sum(th)]'; }\n}\n"
        "data { array[1, 1] real xr; array[1, 1] int xi; }\n"
        "parameters { vector[4] v; array[1] vector[1] th; }\n"
        "model { target += sum(map_rect(mr, v, th, xr, xi)); }\n",
        R"({"xr":[[1.0]],"xi":[[1]]})", pd.oracle,
        "functions {\n"
        "  vector mr(vector phi, vector th, data array[] real xr, data array[] "
        "int xi) {\n"
        "    return [sum(phi) + sum(th)]'; }\n}\n"
        "data { int lo_in; int hi_in; array[1, 1] real xr; array[1, 1] int xi; "
        "}\n"
        "parameters { vector[8] v; array[1] vector[1] th; }\nmodel {\n" +
            hide("lo", "lo_in") + hide("hi", "hi_in") +
            "  target += sum(map_rect(mr, v[lo:hi], th, xr, xi));\n}\n",
        R"({"lo_in":2,"hi_in":5,"xr":[[1.0]],"xi":[[1]]})", pd.target,
        pd.map_idx, pd.poison);
  }

  // Runtime OOB / mismatch rejections.
  const std::vector<double> p8 = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8};
  const std::string base =
      "data { int lo_in; int hi_in; }\nparameters { vector[8] v; }\nmodel {\n" +
      hide("lo", "lo_in") + hide("hi", "hi_in") +
      "  target += sum(v[lo:hi]);\n}\n";
  run_throws("reject__oob_lo_0", base, R"({"lo_in":0,"hi_in":4})", p8);
  run_throws("reject__oob_hi_9", base, R"({"lo_in":2,"hi_in":9})", p8);
  run_throws("reject__len_mismatch",
             "data { int lo_in; int hi_in; }\nparameters { vector[5] a; "
             "vector[8] v; }\n"
             "model {\n" +
                 hide("lo", "lo_in") + hide("hi", "hi_in") +
                 "  target += sum(a[2:] + v[lo:hi]);\n}\n",
             R"({"lo_in":2,"hi_in":4})", std::vector<double>(13, 0.5));
  run_throws("dist__mismatch_reject",
             "data { int lo_in; int hi_in; }\nparameters { vector[5] a; "
             "vector[8] v; }\n"
             "model {\n" +
                 hide("lo", "lo_in", "a[1]") + hide("hi", "hi_in", "a[1]") +
                 "  target += distance(a[2:], v[lo:hi]);\n}\n",
             R"({"lo_in":2,"hi_in":4})", std::vector<double>(13, 0.5));
}

// ---------------------------------------------------------------------------
// Option 2 Acceptance Suite (all IDs prefixed `opt2__`).
// Covers every producer/consumer/edge-size/mutation gap identified for
// dynamic containers (Issue #1010, Fable + Codex audits).
// Filter with META_ONLY=opt2__ or META_SKIP=opt2__.
// ---------------------------------------------------------------------------
void sweep_option2_acceptance() {
  // 1. Exact GitHub Issue #1010 pattern: y[keep[1:nk]] (nk counted in loop)
  //    at nk = 0, 1, 3, N, plus OOB element rejection in keep[1:nk].
  {
    const auto pv = pad_vec(8, 0, 8, 0.35);
    const std::string issue_1010_src =
        "data { int N; array[N] int cond; }\n"
        "parameters { vector[N] y; vector[N] mu; real sigma; }\n"
        "model {\n"
        "  array[N] int keep = rep_array(0, N);\n"
        "  int nk = 0;\n"
        "  for (i in 1:N) if (cond[i] || y[1] > 1e9) { nk += 1; keep[nk] = i; "
        "}\n"
        "  y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);\n"
        "}\n";
    auto p1010 = [&](const std::vector<int>& keep_idx) {
      Padded out;
      const auto py = pad_vec(8, 0, 8, 0.25);
      const auto pmu = pad_vec(8, 0, 8, 0.95);
      std::vector<double> t = py.target;
      t.insert(t.end(), pmu.target.begin(), pmu.target.end());
      t.push_back(1.2);
      std::vector<double> o;
      std::vector<size_t> map_idx;
      std::vector<uint8_t> poison(17, 1);
      poison[16] = 0;  // sigma
      for (int idx : keep_idx) {
        o.push_back(py.oracle[idx - 1]);
        map_idx.push_back(static_cast<size_t>(idx - 1));
        poison[idx - 1] = 0;
      }
      for (int idx : keep_idx) {
        o.push_back(pmu.oracle[idx - 1]);
        map_idx.push_back(static_cast<size_t>(8 + idx - 1));
        poison[8 + idx - 1] = 0;
      }
      o.push_back(1.2);
      map_idx.push_back(16);
      out.oracle = o;
      out.target = t;
      out.map_idx = map_idx;
      out.poison = poison;
      return out;
    };
    const std::string o_empty =
        "parameters { real sigma; }\n"
        "model { if (sigma <= 0) reject(\"bad\"); }\n";
    {
      const auto pd = p1010({});
      run_pair("opt2__cons__issue1010_nk0", o_empty, "{}", {1.2},
               issue_1010_src, R"({"N":8,"cond":[0,0,0,0,0,0,0,0]})", pd.target,
               {16}, pd.poison);
    }
    for (const auto& [tag, cond_json, keep] :
         std::vector<std::tuple<std::string, std::string, std::vector<int>>>{
             {"nk1", "[0,0,1,0,0,0,0,0]", {3}},
             {"nk3", "[1,0,0,1,0,0,1,0]", {1, 4, 7}},
             {"nkN", "[1,1,1,1,1,1,1,1]", {1, 2, 3, 4, 5, 6, 7, 8}}}) {
      const auto pd = p1010(keep);
      const std::string k = std::to_string(keep.size());
      const std::string o_src = "parameters { vector[" + k + "] y; vector[" +
                                k +
                                "] mu; real sigma; }\n"
                                "model { y ~ normal(mu, sigma); }\n";
      run_pair("opt2__cons__issue1010_" + tag, o_src, "{}", pd.oracle,
               issue_1010_src, R"({"N":8,"cond":)" + cond_json + "}", pd.target,
               pd.map_idx, pd.poison);
    }
    // OOB element in active slice of keep[1:nk] must reject at runtime.
    std::vector<double> p_oob(17, 0.5);
    p_oob[16] = 1.2;
    run_throws(
        "opt2__cons__issue1010_oob_elem",
        "data { int N; int nk_in; array[N] int keep; }\n"
        "parameters { vector[N] y; vector[N] mu; real<lower=0> sigma; }\n"
        "model {\n" +
            hide("nk", "nk_in", "y[1]") +
            "  y[keep[1:nk]] ~ normal(mu[keep[1:nk]], sigma);\n}\n",
        R"({"N":8,"nk_in":2,"keep":[2,9,1,1,1,1,1,1]})", p_oob);
  }

  // 2. LHS scatter writes: y[S] = rhs and y[S] += rhs, including duplicate
  //    indices in S (last-write-wins for `=`, accumulate for `+=`).
  {
    const auto pv = pad_vec(6, 0, 6, 0.4);
    const std::string o_assign =
        "parameters { vector[6] y; vector[3] rhs; }\n"
        "model {\n"
        "  vector[6] buf = y;\n"
        "  buf[2] = rhs[1];\n"
        "  buf[5] = rhs[2];\n"
        "  buf[2] = rhs[3];\n"
        "  target += sum(square(buf));\n}\n";
    // Stan/CmdStan desugars buf[keep] += rhs as buf[keep] = buf[keep] + rhs
    // (last-write-wins on duplicate indices, matching overlap_and_dup_scatter).
    const std::string o_plus_eq =
        "parameters { vector[6] y; vector[3] rhs; }\n"
        "model {\n"
        "  vector[6] buf = y;\n"
        "  buf[5] = y[5] + rhs[2];\n"
        "  buf[2] = y[2] + rhs[3];\n"
        "  target += sum(square(buf));\n}\n";
    const auto p_rhs = pad_vec(6, 0, 3, 1.3);
    Padded pd = cat_params({pv, p_rhs});
    pd.oracle = pv.oracle;
    pd.oracle.insert(pd.oracle.end(), p_rhs.oracle.begin(), p_rhs.oracle.end());
    const std::string t_assign =
        "data { int nk_in; array[6] int keep; }\n"
        "parameters { vector[6] y; vector[6] rhs; }\n"
        "model {\n" +
        hide("nk", "nk_in", "y[1]") +
        "  vector[6] buf = y;\n"
        "  buf[keep[1:nk]] = rhs[1:nk];\n"
        "  target += sum(square(buf));\n}\n";
    const std::string t_plus_eq =
        "data { int nk_in; array[6] int keep; }\n"
        "parameters { vector[6] y; vector[6] rhs; }\n"
        "model {\n" +
        hide("nk", "nk_in", "y[1]") +
        "  vector[6] buf = y;\n"
        "  buf[keep[1:nk]] += rhs[1:nk];\n"
        "  target += sum(square(buf));\n}\n";
    run_pair("opt2__cons__scatter_assign_dup", o_assign, "{}", pd.oracle,
             t_assign, R"({"nk_in":3,"keep":[2,5,2,99,99,99]})", pd.target,
             pd.map_idx, pd.poison);
    run_pair("opt2__cons__scatter_pluseq_dup", o_plus_eq, "{}", pd.oracle,
             t_plus_eq, R"({"nk_in":3,"keep":[2,5,2,99,99,99]})", pd.target,
             pd.map_idx, pd.poison);
    // nk == 0 no-op scatter.
    run_pair("opt2__cons__scatter_assign_nk0",
             "parameters { vector[6] y; }\nmodel { target += sum(square(y)); "
             "}\n",
             "{}", pv.oracle,
             "data { int nk_in; array[6] int keep; }\n"
             "parameters { vector[6] y; vector[6] rhs; }\n"
             "model {\n" +
                 hide("nk", "nk_in", "y[1]") +
                 "  vector[6] buf = y;\n"
                 "  buf[keep[1:nk]] = rhs[1:nk];\n"
                 "  target += sum(square(buf));\n}\n",
             R"({"nk_in":0,"keep":[99,99,99,99,99,99]})", pd.target,
             {0, 1, 2, 3, 4, 5}, {0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1});
  }

  // 3. 2D matrix multi-index (M[S, :], M[:, S], M[S, S2]), nested xs[g][S],
  //    chained indirect a[b[S]], and IndexUpfrom y[lo:].
  {
    const auto pm = pad_mat(5, 4, 0, 5, 0, 4, 0.25);
    const std::string t_pre_m =
        "data { int nk_in; int nc_in; array[5] int rs; array[4] int cs; }\n"
        "parameters { matrix[5, 4] M; }\nmodel {\n" +
        hide("nk", "nk_in", "M[1,1]") + hide("nc", "nc_in", "M[1,1]");
    const std::string mdata =
        R"({"nk_in":2,"nc_in":2,"rs":[2,4,99,99,99],"cs":[1,3,99,99]})";
    // M[rs[1:nk], :] -> rows {2,4}, all 4 cols
    {
      std::vector<double> o;
      std::vector<size_t> mp;
      std::vector<uint8_t> ps(20, 1);
      for (int c = 0; c < 4; ++c)
        for (int r : {1, 3}) {
          const size_t ti = static_cast<size_t>(r + c * 5);
          o.push_back(pm.target[ti]);
          mp.push_back(ti);
          ps[ti] = 0;
        }
      run_pair("opt2__cons__mat_multi_rows",
               "parameters { matrix[2, 4] A; }\nmodel { target += "
               "sum(square(A)); }\n",
               "{}", o,
               t_pre_m + "  target += sum(square(M[rs[1:nk], :]));\n}\n", mdata,
               pm.target, mp, ps);
    }
    // M[:, cs[1:nc]] -> all 5 rows, cols {1,3}
    {
      std::vector<double> o;
      std::vector<size_t> mp;
      std::vector<uint8_t> ps(20, 1);
      for (int c : {0, 2})
        for (int r = 0; r < 5; ++r) {
          const size_t ti = static_cast<size_t>(r + c * 5);
          o.push_back(pm.target[ti]);
          mp.push_back(ti);
          ps[ti] = 0;
        }
      run_pair("opt2__cons__mat_multi_cols",
               "parameters { matrix[5, 2] A; }\nmodel { target += "
               "sum(square(A)); }\n",
               "{}", o,
               t_pre_m + "  target += sum(square(M[:, cs[1:nc]]));\n}\n", mdata,
               pm.target, mp, ps);
    }
    // M[rs[1:nk], cs[1:nc]] -> rows {2,4}, cols {1,3}
    {
      std::vector<double> o;
      std::vector<size_t> mp;
      std::vector<uint8_t> ps(20, 1);
      for (int c : {0, 2})
        for (int r : {1, 3}) {
          const size_t ti = static_cast<size_t>(r + c * 5);
          o.push_back(pm.target[ti]);
          mp.push_back(ti);
          ps[ti] = 0;
        }
      run_pair("opt2__cons__mat_multi_both",
               "parameters { matrix[2, 2] A; }\nmodel { target += "
               "sum(square(A)); }\n",
               "{}", o,
               t_pre_m + "  target += sum(square(M[rs[1:nk], cs[1:nc]]));\n}\n",
               mdata, pm.target, mp, ps);
    }
    // Nested xs[g][keep[1:nk]] (leading IndexSingle on array of vectors).
    {
      const auto p1 = pad_vec(5, 0, 5, 0.2), p2 = pad_vec(5, 0, 5, 1.1);
      Padded pxs = cat_params({p1, p2});
      std::vector<double> o;
      std::vector<size_t> mp;
      std::vector<uint8_t> ps(10, 1);
      for (int idx : {2, 4}) {
        const size_t ti = static_cast<size_t>(5 + idx - 1);
        o.push_back(pxs.target[ti]);
        mp.push_back(ti);
        ps[ti] = 0;
      }
      run_pair(
          "opt2__cons__nested_xs_g_multi",
          "parameters { vector[2] v; }\nmodel { target += sum(exp(v)); }\n",
          "{}", o,
          "data { int g_in; int nk_in; array[5] int keep; }\n"
          "parameters { array[2] vector[5] xs; }\nmodel {\n" +
              hide("g", "g_in", "xs[1][1]") + hide("nk", "nk_in", "xs[1][1]") +
              "  target += sum(exp(xs[g][keep[1:nk]]));\n}\n",
          R"({"g_in":2,"nk_in":2,"keep":[2,4,99,99,99]})", pxs.target, mp, ps);
    }
    // Chained indirect gather a[b[keep[1:nk]]].
    {
      const auto pa = pad_vec(6, 0, 6, 0.5);
      // b = [3, 6, 1, 4, 2, 5], keep = [2, 4] -> b[keep] = [6, 4] -> a[6], a[4]
      std::vector<double> o = {pa.target[5], pa.target[3]};
      std::vector<size_t> mp = {5, 3};
      std::vector<uint8_t> ps(6, 1);
      ps[5] = 0;
      ps[3] = 0;
      run_pair(
          "opt2__cons__indirect_a_b_multi",
          "parameters { vector[2] v; }\nmodel { target += sum(exp(v)); }\n",
          "{}", o,
          "data { int nk_in; array[6] int b; array[6] int keep; }\n"
          "parameters { vector[6] a; }\nmodel {\n" +
              hide("nk", "nk_in", "a[1]") +
              "  target += sum(exp(a[b[keep[1:nk]]]));\n}\n",
          R"({"nk_in":2,"b":[3,6,1,4,2,5],"keep":[2,4,99,99,99,99]})",
          pa.target, mp, ps);
    }
    // IndexUpfrom y[lo:] on bounded local vector.
    {
      const auto pv = pad_vec(8, 1, 4, 0.3);
      std::vector<double> o(pv.oracle.begin() + 1, pv.oracle.end());
      std::vector<size_t> mp(pv.map_idx.begin() + 1, pv.map_idx.end());
      auto ps = pv.poison;
      ps[pv.map_idx[0]] = 1;
      run_pair(
          "opt2__cons__bounded_upfrom",
          "parameters { vector[3] v; }\nmodel { target += sum(exp(v)); }\n",
          "{}", o,
          "data { int lo_in; int hi_in; int s_in; }\n"
          "parameters { vector[8] v; }\nmodel {\n" +
              hide("lo", "lo_in") + hide("hi", "hi_in") + hide("s", "s_in") +
              "  int k = hi - lo + 1;\n"
              "  vector[k] b = v[lo:hi];\n"
              "  target += sum(exp(b[s:]));\n}\n",
          R"({"lo_in":2,"hi_in":5,"s_in":2})", pv.target, mp, ps);
    }
  }

  // 4. Expanded producers (keep[lo:hi], array[k] int, array[k] real,
  //    row_vector[k], matrix[kr,kc], rep_array, append_array, M[lo:hi,:],
  //    UDF-returned dynamic, loop-carried dynamic, while-grown unbounded)
  //    at k = 0, 1, cap, and cap == 0.
  {
    const auto pv = pad_vec(6, 0, 6, 0.45);
    const std::string t_k =
        "data { int k_in; }\nparameters { vector[6] v; }\nmodel {\n" +
        hide("k", "k_in", "v[1]");
    for (int k : {0, 1, 6}) {
      const std::string sk = std::to_string(k);
      const std::string kd = "{\"k_in\":" + sk + "}";
      std::vector<double> o_k(pv.oracle.begin(), pv.oracle.begin() + k);
      std::vector<size_t> mp_k(pv.map_idx.begin(), pv.map_idx.begin() + k);
      std::vector<uint8_t> ps_k(6, 1);
      for (int i = 0; i < k; ++i) ps_k[i] = 0;
      const std::string o_src =
          k == 0 ? "parameters { vector[1] d; }\nmodel { target += 0.0; }\n"
                 : "parameters { vector[" + sk +
                       "] v; }\nmodel { target += sum(v); }\n";
      const std::vector<double> o_p = k == 0 ? std::vector<double>{0.0} : o_k;
      const std::vector<size_t> o_mp = k == 0 ? std::vector<size_t>{} : mp_k;

      run_pair("opt2__prod__row_vector_k" + sk, o_src, "{}", o_p,
               t_k +
                   "  row_vector[k] rv = v[1:k]';\n"
                   "  target += sum(rv);\n}\n",
               kd, pv.target, o_mp, ps_k);
      run_pair("opt2__prod__real_array_k" + sk, o_src, "{}", o_p,
               t_k +
                   "  array[k] real ar;\n"
                   "  for (i in 1:k) ar[i] = v[i];\n"
                   "  target += sum(ar);\n}\n",
               kd, pv.target, o_mp, ps_k);
      run_pair("opt2__prod__int_array_k" + sk,
               "parameters { vector[1] d; }\nmodel { target += " +
                   std::to_string(k * (k + 1) / 2) + ".0; }\n",
               "{}", {0.0},
               "data { int k_in; }\nparameters { vector[1] d; }\nmodel {\n" +
                   hide("k", "k_in", "d[1]") +
                   "  array[k] int ai;\n"
                   "  for (i in 1:k) ai[i] = i;\n"
                   "  target += sum(ai);\n}\n",
               kd, {0.0}, {}, {1});
      run_pair("opt2__prod__rep_array_real_k" + sk,
               k == 0 ? "parameters { real x; }\nmodel { target += 0.0; }\n"
                      : "parameters { real x; }\nmodel { target += sum("
                        "rep_array(x, " +
                            sk + ")); }\n",
               "{}", {1.3},
               "data { int k_in; }\nparameters { real x; }\nmodel {\n" +
                   hide("k", "k_in", "x") +
                   "  target += sum(rep_array(x, k));\n}\n",
               kd, {1.3}, {0}, {0});
      run_pair(
          "opt2__prod__rep_array_int_k" + sk,
          "parameters { real x; }\nmodel { target += " + std::to_string(3 * k) +
              ".0; }\n",
          "{}", {1.0},
          "data { int k_in; }\nparameters { real x; }\nmodel {\n" +
              hide("k", "k_in", "x") + "  target += sum(rep_array(3, k));\n}\n",
          kd, {1.0}, {}, {1});
      run_pair("opt2__prod__udf_return_dyn_k" + sk, o_src, "{}", o_p,
               "functions { vector make_v(vector v, int k) {\n"
               "  vector[k] out = v[1:k]; return out; } }\n" +
                   t_k + "  target += sum(make_v(v, k));\n}\n",
               kd, pv.target, o_mp, ps_k);
    }
    // cap == 0 static-zero bounded producers.
    run_pair("opt2__prod__cap0_vec",
             "parameters { real x; }\nmodel { target += 0.0; }\n", "{}", {0.5},
             "parameters { real x; }\nmodel {\n"
             "  int k = 0; if (x > 1e9) k = 0;\n"
             "  vector[k] z;\n"
             "  target += sum(z) + size(z);\n}\n",
             "{}", {0.5}, {0}, {0});
    run_pair("opt2__prod__cap0_int_arr",
             "parameters { real x; }\nmodel { target += 0.0; }\n", "{}", {0.5},
             "parameters { real x; }\nmodel {\n"
             "  int k = 0; if (x > 1e9) k = 0;\n"
             "  array[k] int z;\n"
             "  target += sum(z) + size(z);\n}\n",
             "{}", {0.5}, {0}, {0});
    // matrix[kr, kc] and M[lo:hi, :] row-slice producer.
    {
      const auto pm = pad_mat(5, 3, 1, 3, 0, 3, 0.5);
      run_pair("opt2__prod__mat_row_slice",
               "parameters { matrix[3, 3] A; }\nmodel { target += "
               "sum(exp(A)); }\n",
               "{}", pm.oracle,
               "data { int lo_in; int hi_in; }\n"
               "parameters { matrix[5, 3] M; }\nmodel {\n" +
                   hide("lo", "lo_in", "M[1,1]") +
                   hide("hi", "hi_in", "M[1,1]") +
                   "  target += sum(exp(M[lo:hi, :]));\n}\n",
               R"({"lo_in":2,"hi_in":4})", pm.target, pm.map_idx, pm.poison);
    }
    // while-grown dynamic size with NO compile-time upper bound!
    run_pair("opt2__prod__while_grown_unbounded",
             "parameters { real x; }\n"
             "model { vector[8] v = rep_vector(x, 8); target += dot_self(v); "
             "}\n",
             "{}", {1.5},
             "data { int target_n; }\nparameters { real x; }\nmodel {\n"
             "  int tn = target_n; if (x > 1e9) tn = target_n + 1;\n"
             "  int k = 1;\n"
             "  while (k < tn) k *= 2;\n"
             "  vector[k] v = rep_vector(x, k);\n"
             "  target += dot_self(v);\n}\n",
             R"({"target_n":5})", {1.5}, {0}, {0});
  }

  // 5. Non-core consumers across multiple producer kinds (not just rt_between).
  {
    const std::vector<std::pair<std::string, std::string>> non_core = {
        {"exp", "sum(exp(S))"},
        {"mean", "mean(S)"},
        {"sd", "sd(S)"},
        {"variance", "variance(S)"},
        {"min", "min(S)"},
        {"max", "max(S)"},
        {"prod", "prod(S)"},
        {"scalar_add_l", "sum(2.5 + S)"},
        {"to_vector", "sum(to_vector(S))"},
        {"to_row_vector", "sum(to_row_vector(S))"},
        {"to_array_1d", "sum(to_array_1d(S))"},
    };
    const auto all_p = build_producers();
    for (const auto& p : all_p) {
      if (p.name != "rt_upfrom" && p.name != "bounded_local_vec" &&
          p.name != "bounded_append_row" && p.name != "if_else_merge")
        continue;
      for (const auto& [cn, ce] : non_core) {
        const std::string id = "opt2__noncore__" + p.name + "__" + cn;
        run_pair(id,
                 "parameters { " + p.o_param + " }\nmodel { target += " +
                     subst(ce, "S", p.o_expr) + "; }\n",
                 "{}", p.p.oracle,
                 "data { " + p.data_decl + " }\nparameters { " + p.t_param +
                     " }\nmodel {\n" + p.prelude +
                     "  target += " + subst(ce, "S", p.t_expr) + ";\n}\n",
                 p.data_json, p.p.target, p.p.map_idx, p.p.poison);
      }
    }
    // 6. Overlapping slice self-assignments (both directions), nested view
    //    overlap, and overlap + duplicate scatter indices.
    {
      const auto pv = pad_vec(6, 0, 6, 0.35);
      // Forward shift: x[2:6] = x[1:5] -> [x1, x1, x2, x3, x4, x5]
      const std::string o_fwd =
          "parameters { vector[6] v; }\n"
          "model {\n"
          "  vector[6] w;\n"
          "  w[1] = v[1];\n"
          "  for (i in 2:6) w[i] = v[i - 1];\n"
          "  target += sum(square(w));\n}\n";
      const std::string t_fwd =
          "data { int n_in; }\nparameters { vector[6] v; }\nmodel {\n" +
          hide("n", "n_in", "v[1]") +
          "  vector[6] x = v;\n"
          "  x[2:n] = x[1:(n - 1)];\n"
          "  target += sum(square(x));\n}\n";
      run_pair("opt2__cons__overlap_assign_fwd", o_fwd, "{}", pv.oracle, t_fwd,
               R"({"n_in":6})", pv.target, pv.map_idx, pv.poison);

      // Backward shift: x[1:5] = x[2:6] -> [x2, x3, x4, x5, x6, x6]
      const std::string o_bwd =
          "parameters { vector[6] v; }\n"
          "model {\n"
          "  vector[6] w;\n"
          "  for (i in 1:5) w[i] = v[i + 1];\n"
          "  w[6] = v[6];\n"
          "  target += sum(square(w));\n}\n";
      const std::string t_bwd =
          "data { int n_in; }\nparameters { vector[6] v; }\nmodel {\n" +
          hide("n", "n_in", "v[1]") +
          "  vector[6] x = v;\n"
          "  x[1:(n - 1)] = x[2:n];\n"
          "  target += sum(square(x));\n}\n";
      run_pair("opt2__cons__overlap_assign_bwd", o_bwd, "{}", pv.oracle, t_bwd,
               R"({"n_in":6})", pv.target, pv.map_idx, pv.poison);

      // Overlap + duplicate indices: x[keep[1:nk]] = x[keep2[1:nk]]
      // keep=[2,3,2], keep2=[3,2,4] -> x[2]=old x[3], x[3]=old x[2], x[2]=old
      // x[4]
      const std::string o_od =
          "parameters { vector[6] v; }\n"
          "model {\n"
          "  vector[6] w = v;\n"
          "  w[2] = v[4];\n"
          "  w[3] = v[2];\n"
          "  target += sum(square(w));\n}\n";
      const std::string t_od =
          "data { int nk_in; array[6] int k1; array[6] int k2; }\n"
          "parameters { vector[6] v; }\nmodel {\n" +
          hide("nk", "nk_in", "v[1]") +
          "  vector[6] x = v;\n"
          "  x[k1[1:nk]] = x[k2[1:nk]];\n"
          "  target += sum(square(x));\n}\n";
      run_pair("opt2__cons__overlap_dup_scatter", o_od, "{}", pv.oracle, t_od,
               R"({"nk_in":3,"k1":[2,3,2,99,99,99],"k2":[3,2,4,99,99,99]})",
               pv.target, pv.map_idx, pv.poison);

      // Nested view overlap on bounded local vector: b = v[lo:hi]; b[1:k-1] =
      // b[2:k]
      const std::string o_nv =
          "parameters { vector[4] v; }\n"
          "model {\n"
          "  vector[4] w = [v[2], v[3], v[4], v[4]]';\n"
          "  target += sum(square(w));\n}\n";
      const auto pv8 = pad_vec(8, 1, 4, 0.3);
      run_pair("opt2__cons__nested_view_overlap", o_nv, "{}", pv8.oracle,
               "data { int lo_in; int hi_in; }\n"
               "parameters { vector[8] v; }\nmodel {\n" +
                   hide("lo", "lo_in") + hide("hi", "hi_in") +
                   "  int k = hi - lo + 1;\n"
                   "  vector[k] b = v[lo:hi];\n"
                   "  b[1:(k - 1)] = b[2:k];\n"
                   "  target += sum(square(b));\n}\n",
               R"({"lo_in":2,"hi_in":5})", pv8.target, pv8.map_idx, pv8.poison);
    }

    // 7. Rank 3 and rank 4 dynamic containers.
    run_pair("opt2__prod__rank3_dyn",
             "parameters { real x; }\n"
             "model { target += 2.0 * 3.0 * 2.0 * (x * x); }\n",
             "{}", {1.25},
             "data { int a_in; int b_in; int c_in; }\n"
             "parameters { real x; }\nmodel {\n" +
                 hide("a", "a_in", "x") + hide("b", "b_in", "x") +
                 hide("c", "c_in", "x") +
                 "  array[a, b, c] real t;\n"
                 "  for (i in 1:a) for (j in 1:b) for (k in 1:c)\n"
                 "    t[i, j, k] = x;\n"
                 "  real acc = 0.0;\n"
                 "  for (i in 1:a) for (j in 1:b) for (k in 1:c)\n"
                 "    acc += t[i, j, k] * t[i, j, k];\n"
                 "  target += acc;\n}\n",
             R"({"a_in":2,"b_in":3,"c_in":2})", {1.25}, {0}, {0});
    run_pair("opt2__prod__rank4_dyn",
             "parameters { real x; }\n"
             "model { target += 2.0 * 2.0 * 2.0 * 3.0 * (x * x); }\n",
             "{}", {0.75},
             "data { int d1_in; int d2_in; int d3_in; int d4_in; }\n"
             "parameters { real x; }\nmodel {\n" +
                 hide("d1", "d1_in", "x") + hide("d2", "d2_in", "x") +
                 hide("d3", "d3_in", "x") + hide("d4", "d4_in", "x") +
                 "  array[d1, d2, d3, d4] real t;\n"
                 "  for (i in 1:d1) for (j in 1:d2)\n"
                 "    for (k in 1:d3) for (l in 1:d4) t[i, j, k, l] = x;\n"
                 "  real acc = 0.0;\n"
                 "  for (i in 1:d1) for (j in 1:d2)\n"
                 "    for (k in 1:d3) for (l in 1:d4) acc += square(t[i, j, k, "
                 "l]);\n"
                 "  target += acc;\n}\n",
             R"({"d1_in":2,"d2_in":2,"d3_in":2,"d4_in":3})", {0.75}, {0}, {0});

    // 8. Nested while combining break / continue / return + shape changes +
    //    early reject().
    run_pair("opt2__cf__nested_while_bcr_shapes",
             "parameters { real x; }\n"
             "model { target += 1.0 * x + 2.0 * x + 4.0 * x; }\n",
             "{}", {1.5},
             "functions {\n"
             "  real run_it(real x, int stop_at) {\n"
             "    int outer = 0;\n"
             "    real acc = 0.0;\n"
             "    while (outer < 5) {\n"
             "      outer += 1;\n"
             "      if (outer == 3) continue;\n"
             "      if (x < -100.0) reject(\"bad\");\n"
             "      int k = outer;\n"
             "      vector[k] v = rep_vector(x, k);\n"
             "      int inner = 0;\n"
             "      while (inner < k) {\n"
             "        inner += 1;\n"
             "        acc += v[inner];\n"
             "        if (inner == 2 && outer == 2) break;\n"
             "      }\n"
             "      if (outer == stop_at) return acc;\n"
             "    }\n"
             "    return acc;\n"
             "  }\n"
             "}\n"
             "data { int stop_in; }\n"
             "parameters { real x; }\nmodel {\n" +
                 hide("st", "stop_in", "x") + "  target += run_it(x, st);\n}\n",
             R"({"stop_in":4})", {1.5}, {0}, {0});
  }
}

}  // namespace

int main() {
  const char* only = std::getenv("META_ONLY");
  const char* skip = std::getenv("META_SKIP");
  const char* req_full = std::getenv("STANLI_REQUIRE_FULL_ACCEPTANCE");
  if (req_full && req_full[0] == '1' &&
      ((only && only[0]) || (skip && skip[0]))) {
    std::fprintf(
        stderr,
        "FAIL: STANLI_REQUIRE_FULL_ACCEPTANCE=1 forbids META_ONLY/META_SKIP\n");
    return 2;
  }
  if ((only && only[0]) || (skip && skip[0])) {
    std::printf("[FILTERED RUN] META_ONLY='%s' META_SKIP='%s'\n",
                only ? only : "", skip ? skip : "");
  }

  const auto t0 = std::chrono::steady_clock::now();
  sweep_unary_and_reductions(build_producers());
  sweep_binary_mixed_and_ternary();
  sweep_row_2d_linalg();
  sweep_densities_and_suspects();
  sweep_control_flow_assign_udf_and_edges();
  sweep_bounded_refusals_and_rejections();
  sweep_option2_acceptance();
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();

  std::printf(
      "test_bounded_metamorphic summary: %d total | %d pass | %d "
      "expected_refused "
      "| %d failures | %.2fs\n",
      static_cast<int>(g_reports.size()), g_pass, g_exp_refused, g_failures,
      secs);
  for (const auto& r : g_reports) {
    if (r.outcome == Outcome::Pass || r.outcome == Outcome::ExpectedRefusal)
      continue;
    const char* tag = r.outcome == Outcome::UnexpectedRefusal ? "UNEXP_REFUSAL"
                      : r.outcome == Outcome::UnexpectedPass  ? "UNEXP_PASS"
                      : r.outcome == Outcome::StancError      ? "STANC_ERROR"
                      : r.outcome == Outcome::EvalError ? "EVAL_ERROR"
                                                        : "SILENT_MISMATCH";
    std::printf("  [%s] %s: %s\n", tag, r.name.c_str(), r.detail.c_str());
  }
  if (!((only && only[0]) || (skip && skip[0]))) {
    for (const auto& id : expected_refusals()) {
      if (!g_seen_ids.count(id))
        record(id, Outcome::EvalError, "stale expected_refusals() entry");
    }
  }
  expect_true("executed at least one cell", !g_reports.empty());
  expect_true("all metamorphic expectations satisfied", g_failures == 0);
  if ((only && only[0]) || (skip && skip[0])) {
    std::printf("[FILTERED RUN COMPLETE] not a full manifest check\n");
  }
  return finish("test_bounded_metamorphic");
}
