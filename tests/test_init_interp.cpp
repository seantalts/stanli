// Constrained-scale starting values, checked by round trip.
//
// The layout is the whole difficulty here, and it cannot be settled by
// reading either side: a user's init is SERIAL (first logical index fastest,
// what JSON and every CSV column use) while the free vector is ARENA (array
// dimensions outer-major, an innermost matrix column-major inside its batch).
// The two orders differ for every parameter with more than one dimension.
//
// So the test drives the model's own forward direction and requires the
// inverse to undo it: take a free vector, run the graph to get the
// constrained values through the documented `constrained_env` boundary, hand
// those to the init interpreter, and require the original free vector back.
// Nothing here restates the mapping; a permutation error anywhere fails it.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/init_interp.hpp>
#include <stanli/unconstrain.hpp>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

void check(bool ok, const std::string& what) {
  if (!ok) {
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
  }
}

// A free point that is in support for every transform in the fixture.
std::vector<double> free_point(int64_t n, int variant) {
  std::vector<double> q((size_t)n);
  for (int64_t i = 0; i < n; ++i)
    q[(size_t)i] = variant == 0
                       ? 0.1 + 0.05 * (double)(i % 7) - 0.15 * (double)(i % 3)
                       : -0.4 + 0.11 * (double)(i % 5) + 0.03 * (double)(i % 4);
  return q;
}

void round_trip(stanli::CompiledModel& cm, int variant) {
  using namespace stanli;
  const std::string tag = "round trip variant " + std::to_string(variant);

  if (!cm.transform_inits || !cm.transform_inits->interp) {
    check(false,
          tag + ": the model has no init interpreter (" +
              (cm.transform_inits ? cm.transform_inits->truncated.value_or("")
                                  : std::string("no section")) +
              ")");
    return;
  }

  Executor ex(cm.program);
  const int64_t n = ex.n_params();
  const std::vector<double> q = free_point(n, variant);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q[(size_t)i];
  ex.run_forward_only();

  // The constrained values, in the serial layout a user's init uses.
  const std::map<std::string, DataMap::Entry> constrained =
      cm.constrained_env(ex);

  std::vector<double> back;
  try {
    back = cm.transform_inits->interp->eval(constrained);
  } catch (const std::exception& e) {
    check(false, tag + ": unconstrain threw: " + e.what());
    return;
  }

  if ((int64_t)back.size() != n) {
    check(false, tag + ": got " + std::to_string(back.size()) +
                     " free values, want " + std::to_string(n));
    return;
  }
  for (int64_t i = 0; i < n; ++i) {
    if (std::abs(back[(size_t)i] - q[(size_t)i]) > 1e-9) {
      // Name the parameter the offset falls in; a bare index says nothing
      // about which permutation went wrong.
      std::string where = "?";
      int64_t at = 0;
      for (const auto& p : cm.unc_params) {
        if (i < at + p.len) {
          where = p.name + "[+" + std::to_string(i - at) + "]";
          break;
        }
        at += p.len;
      }
      ++failures;
      std::printf("FAIL %s: free %lld (%s) got %.17g want %.17g\n", tag.c_str(),
                  (long long)i, where.c_str(), back[(size_t)i], q[(size_t)i]);
      return;
    }
  }
}

// Every refusal names the parameter, because "index 4 out of bounds" would
// leave a user with no idea which starting value to fix.
void refusals(stanli::CompiledModel& cm) {
  using namespace stanli;
  if (!cm.transform_inits || !cm.transform_inits->interp) return;
  const InitInterp& interp = *cm.transform_inits->interp;

  Executor ex(cm.program);
  const int64_t n = ex.n_params();
  const std::vector<double> q = free_point(n, 0);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q[(size_t)i];
  ex.run_forward_only();
  const std::map<std::string, DataMap::Entry> good = cm.constrained_env(ex);

  const auto refused = [&](const std::map<std::string, DataMap::Entry>& inits,
                           const std::string& needle, const std::string& what) {
    try {
      interp.eval(inits);
    } catch (const std::exception& e) {
      const std::string message = e.what();
      check(message.find(needle) != std::string::npos,
            what + ": message names " + needle + " (got: " + message + ")");
      return;
    }
    check(false, what + ": was accepted");
  };

  {
    auto missing = good;
    missing.erase("sigma");
    refused(missing, "sigma", "a missing parameter");
  }
  {
    auto extra = good;
    extra["not_a_parameter"] = good.at("mu");
    refused(extra, "not_a_parameter", "an unknown name");
  }
  {
    // Oversized is the case the interpreter cannot catch on its own: the
    // sequential read would take the first values and drop the rest.
    auto oversized = good;
    oversized["v"].r.push_back(1.0);
    refused(oversized, "v", "an oversized value");
  }
  {
    auto undersized = good;
    undersized["v"].r.pop_back();
    refused(undersized, "v", "an undersized value");
  }
  {
    auto below = good;
    below["sigma"].r[0] = -1.0;
    refused(below, "sigma", "a value below its lower bound");
  }
  {
    auto not_simplex = good;
    not_simplex["s"].r[0] += 0.25;
    refused(not_simplex, "s", "a simplex that does not sum to one");
  }
  {
    // The bound is another parameter, so this one is only detectable after
    // mu has been read.
    auto below_dep = good;
    below_dep["dep"].r[0] = good.at("mu").r[0] - 1.0;
    refused(below_dep, "dep", "a value below a parameter-dependent bound");
  }
}

void partial_inits(stanli::CompiledModel& cm) {
  using namespace stanli;
  if (!cm.transform_inits || !cm.transform_inits->interp) return;
  const InitInterp& interp = *cm.transform_inits->interp;

  Executor ex(cm.program);
  const int64_t n = ex.n_params();
  const std::vector<double> q0 = free_point(n, 0);
  const std::vector<double> q1 = free_point(n, 1);

  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q0[(size_t)i];
  ex.run_forward_only();
  const std::map<std::string, DataMap::Entry> con0 = cm.constrained_env(ex);

  // Empty inits must copy fallback_q bit-for-bit.
  {
    const std::vector<double> got =
        interp.eval_partial({}, q1.data(), q1.size());
    check(got == q1, "partial eval with empty inits returns fallback_q");
  }

  // Full inits with an unrelated fallback_q must match full eval.
  {
    const std::vector<double> got =
        interp.eval_partial(con0, q1.data(), q1.size());
    check((int64_t)got.size() == n, "partial eval with full inits size");
    for (int64_t i = 0; i < n; ++i)
      check(std::abs(got[(size_t)i] - q0[(size_t)i]) < 1e-9,
            "partial eval with full inits matches q0");
  }

  // Mix of supplied and omitted parameters, including omitting `mu` while
  // supplying `dep` (whose lower bound is `mu`).
  {
    std::map<std::string, DataMap::Entry> mix;
    // Supply sigma, s (simplex), and dep (with value strictly above fallback
    // mu).
    mix["sigma"] = con0.at("sigma");
    mix["s"] = con0.at("s");
    // Find fallback mu's constrained value (mu is unconstrained, first param).
    int64_t mu_off = -1, sigma_off = -1, s_off = -1, dep_off = -1;
    int64_t sigma_len = 0, s_len = 0, dep_len = 0;
    int64_t at = 0;
    for (const auto& up : cm.unc_params) {
      if (up.name == "mu") mu_off = at;
      if (up.name == "sigma") {
        sigma_off = at;
        sigma_len = up.len;
      }
      if (up.name == "s") {
        s_off = at;
        s_len = up.len;
      }
      if (up.name == "dep") {
        dep_off = at;
        dep_len = up.len;
      }
      at += up.len;
    }
    check(mu_off >= 0 && sigma_off >= 0 && s_off >= 0 && dep_off >= 0,
          "initrt fixture exposes mu, sigma, s, dep");
    const double fallback_mu = q1[(size_t)mu_off];
    DataMap::Entry dep_entry = con0.at("dep");
    dep_entry.r[0] = fallback_mu + std::exp(0.75);
    mix["dep"] = dep_entry;

    const std::vector<double> got =
        interp.eval_partial(mix, q1.data(), q1.size());
    check((int64_t)got.size() == n, "partial mix output size");
    for (int64_t i = 0; i < n; ++i) {
      if (i >= sigma_off && i < sigma_off + sigma_len) {
        check(std::abs(got[(size_t)i] - q0[(size_t)i]) < 1e-9,
              "partial mix supplied sigma");
      } else if (i >= s_off && i < s_off + s_len) {
        check(std::abs(got[(size_t)i] - q0[(size_t)i]) < 1e-9,
              "partial mix supplied simplex s");
      } else if (i >= dep_off && i < dep_off + dep_len) {
        check(std::abs(got[(size_t)i] - 0.75) < 1e-9,
              "partial mix dep uses omitted mu from fallback_q");
      } else {
        check(got[(size_t)i] == q1[(size_t)i],
              "partial mix omitted param copied verbatim from fallback_q");
      }
    }

    // Supplying dep below omitted mu from fallback_q must be refused.
    auto bad_dep = mix;
    bad_dep["dep"].r[0] = fallback_mu - 0.5;
    bool threw = false;
    try {
      (void)interp.eval_partial(bad_dep, q1.data(), q1.size());
    } catch (const std::exception& e) {
      threw = std::string(e.what()).find("dep") != std::string::npos;
    }
    check(threw, "partial mix refuses dep below omitted fallback mu");
  }

  // Mismatched fallback_len and null fallback_q must be refused.
  {
    bool threw_short = false;
    try {
      (void)interp.eval_partial({}, q1.data(), q1.size() - 1);
    } catch (const std::exception&) {
      threw_short = true;
    }
    check(threw_short, "partial eval refuses short fallback_q");

    bool threw_long = false;
    std::vector<double> big(q1.size() + 1, 0.0);
    try {
      (void)interp.eval_partial({}, big.data(), big.size());
    } catch (const std::exception&) {
      threw_long = true;
    }
    check(threw_long, "partial eval refuses oversized fallback_q");

    bool threw_null = false;
    try {
      (void)interp.eval_partial({}, nullptr, q1.size());
    } catch (const std::exception&) {
      threw_null = true;
    }
    check(threw_null, "partial eval refuses null fallback_q");
  }
}

void concurrent_eval(stanli::CompiledModel& cm) {
  using namespace stanli;
  if (!cm.transform_inits || !cm.transform_inits->interp) return;
  const InitInterp& interp = *cm.transform_inits->interp;

  Executor ex(cm.program);
  const int64_t n = ex.n_params();
  const std::vector<double> q0 = free_point(n, 0);
  const std::vector<double> q1 = free_point(n, 1);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q0[(size_t)i];
  ex.run_forward_only();
  const std::map<std::string, DataMap::Entry> con0 = cm.constrained_env(ex);
  for (int64_t i = 0; i < n; ++i) ex.params_data()[i] = q1[(size_t)i];
  ex.run_forward_only();
  const std::map<std::string, DataMap::Entry> con1 = cm.constrained_env(ex);

  std::atomic<int> bad{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&, t]() {
      const auto& con = (t % 2 == 0) ? con0 : con1;
      const auto& q = (t % 2 == 0) ? q0 : q1;
      const auto& fb = (t % 2 == 0) ? q1 : q0;
      for (int iter = 0; iter < 8; ++iter) {
        const std::vector<double> full = interp.eval(con);
        if (full.size() != q.size()) {
          bad.fetch_add(1);
          return;
        }
        for (size_t i = 0; i < q.size(); ++i)
          if (std::abs(full[i] - q[i]) > 1e-9) {
            bad.fetch_add(1);
            return;
          }
        const std::vector<double> empty_p =
            interp.eval_partial({}, fb.data(), fb.size());
        if (empty_p != fb) {
          bad.fetch_add(1);
          return;
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  check(bad.load() == 0,
        "concurrent eval and eval_partial share cached StanLIR safely");
}

void parameterless_model() {
  using namespace stanli;
  DataMap data;
  data.set_real_array("M", {1, 2, 3, 4, 5, 6}, {2, 3});
  CompiledModel cm =
      compile_model(slurp("tests/fixtures/view_gq_data_matrix.mir"), data);
  check(cm.transform_inits.has_value(),
        "an explicitly empty init section remains available");
  if (!cm.transform_inits || !cm.transform_inits->interp) {
    check(false, "a parameterless model has an init interpreter");
    return;
  }
  check(cm.transform_inits->interp->eval({}).empty(),
        "a parameterless model unconstrains to an empty vector");
  check(cm.transform_inits->interp->eval_partial({}, nullptr, 0).empty(),
        "a parameterless model partial-unconstrains with empty fallback");
  bool threw = false;
  double dummy = 0.0;
  try {
    (void)cm.transform_inits->interp->eval_partial({}, &dummy, 1);
  } catch (const std::exception&) {
    threw = true;
  }
  check(threw, "a parameterless model refuses non-empty fallback_q");
}

}  // namespace

int main() {
  using namespace stanli;
  const std::string text = slurp("tests/fixtures/initrt.mir");
  if (text.empty()) {
    std::printf("FAIL fixture missing (run from repo root)\n");
    return 1;
  }
  DataMap data = DataMap::from_json_file("tests/fixtures/initrt.json");
  CompiledModel cm = compile_model(text, data);

  check(cm.transform_inits.has_value(),
        "a backend-transformed MIR carries an init section");
  if (cm.transform_inits)
    check(!cm.transform_inits->truncated,
          "the init section is usable: " +
              cm.transform_inits->truncated.value_or(""));

  round_trip(cm, 0);
  round_trip(cm, 1);
  refusals(cm);
  partial_inits(cm);
  concurrent_eval(cm);
  {
    // LowerUpper cancellation resistance: [-1, 1] at x = 1e-17 must give
    // tanh(0.5e-17) = 5e-18 (matching bound_transform::lu_value), not 0.
    const double lb = -1.0, ub = 1.0, x = 1e-17;
    double out = 0.0;
    constrain_leaf(mir::Transform::LowerUpper, {}, &x,
                   {TransformArg{&lb, 1}, TransformArg{&ub, 1}}, &out);
    check(std::abs(out - 5e-18) < 1e-30,
          "constrain_leaf LowerUpper uses cancellation-resistant lu_value");
  }
  parameterless_model();

  return finish("test_init_interp");
}
