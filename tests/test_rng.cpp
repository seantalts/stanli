// RNG lowering: the compiled program and a direct Stan Math call on the same
// generator must produce the same draw bytes, the same
// rejection class and message, and leave the stream in the same place, for
// scalar, vector and container families.
#include "expect.hpp"

#include <stanli/compile.hpp>
#include <stanli/execution_report.hpp>
#include <stanli/mir_decode.hpp>
#include <stanli/rng_draw.hpp>
#include <stanli/stanlir_lower_mir.hpp>
#include <stanli/stanlir_runner.hpp>
#include <stan/math.hpp>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <typeinfo>

namespace {
using namespace stanli;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
struct Failure {
  std::string kind, message;
  bool operator==(const Failure& other) const {
    return kind == other.kind && message == other.message;
  }
  std::string str() const { return kind.empty() ? "" : kind + ": " + message; }
};
template <class F>
Failure failure(F&& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return {typeid(e).name(), e.what()};
  }
  return {};
}
bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() &&
         (a.empty() ||
          std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}
std::vector<double> row_of(const Executor& wex, const CompiledModel& cm) {
  std::vector<double> row;
  for (const auto& col : cm.write_array->columns)
    for (int64_t i = 0; i < col.len; ++i)
      row.push_back(wex.value_ptr(col.slot)[col.storage_index(i)]);
  return row;
}
// The compiled program run via StanLIR.
std::vector<double> run_compiled_only(Executor& wex, const CompiledModel& cm,
                                      WaRng& rng) {
  wex.run_forward_only(EvalState{&rng});
  return row_of(wex, cm);
}

double scalar_upstream(int family, double a, double b, WaRng& stream) {
  auto& rng = stream.gen();
  switch (family) {
    case 0:
      return stan::math::std_normal_rng(rng);
    case 1:
      return stan::math::gamma_rng(a, b, rng);
    case 2:
      return stan::math::inv_gamma_rng(a, b, rng);
    case 3:
      return stan::math::beta_rng(a, b, rng);
    case 4:
      return stan::math::chi_square_rng(a, rng);
    case 5:
      return stan::math::cauchy_rng(a, b, rng);
    case 6:
      return stan::math::double_exponential_rng(a, b, rng);
    case 7:
      return stan::math::logistic_rng(a, b, rng);
    case 8:
      return stan::math::weibull_rng(a, b, rng);
    case 9:
      return stan::math::neg_binomial_2_rng(a, b, rng);
    case 10:
      return stan::math::neg_binomial_2_log_rng(a, b, rng);
  }
  throw std::logic_error("bad test family");
}

// The container form uses the same vectorized Stan Math call.
void scalar_container_guard() {
  auto container = compile_model(
      slurp("tests/fixtures/gq_scalar_rng_container_guard.mir"), DataMap{});
  require(container.write_array.has_value(), "container RNG has no output");
  Executor container_wex(std::move(container.write_array->program));
  container_wex.params_data()[0] = 0.1;
  container_wex.params_data()[1] = 0.2;
  WaRng fallback_rng(1234), direct_rng(1234);
  const std::vector<double> expected = {
      0.1, 0.2, stan::math::gamma_rng(std::exp(0.1), 1.5, direct_rng.gen()),
      stan::math::gamma_rng(std::exp(0.2), 1.5, direct_rng.gen())};
  container_wex.run_forward_only(EvalState{&fallback_rng});
  require(same(row_of(container_wex, container), expected),
          "container RNG changed");
  require(fallback_rng.gen() == direct_rng.gen(),
          "container fallback stream differs");
}

void scalar_family(int family, int region) {
  const auto text = slurp("tests/fixtures/gq_scalar_rng_gap.mir");
  const auto data =
      DataMap::from_json("{\"family\":" + std::to_string(family) +
                         ",\"region\":" + std::to_string(region) + "}");
  auto cm = compile_model(text, data);
  require(cm.write_array.has_value(), "scalar RNG has no output");
  const auto manifest = execution_report(cm);
  require(manifest.find("OP_RNG") != std::string::npos, "missing selected RNG");
  if (region)
    require(manifest.find("\"value_engine\":\"stanlir\"") != std::string::npos,
            "runtime loop did not select a StanLIR region");
  Executor wex(std::move(cm.write_array->program));
  double a = 2.3, b = 1.7;
  const auto set = [&](double aa, double bb) {
    a = aa;
    b = bb;
    wex.params_data()[0] = a;
    wex.params_data()[1] = b;
  };
  set(a, b);
  const auto compiled = [&](WaRng& rng) {
    return run_compiled_only(wex, cm, rng);
  };
  const auto direct = [&](WaRng& rng) {
    const double before = stan::math::normal_rng(0, 1, rng.gen());
    const double draw = scalar_upstream(family, a, b, rng);
    const double after = stan::math::normal_rng(0, 1, rng.gen());
    return std::vector<double>{a, b, before, draw, after};
  };
  for (unsigned chain : {0u, 3u}) {
    WaRng gr(1234, chain), dr(1234, chain);
    for (int i = 0; i < 12; ++i) {
      set(0.8 + i * 0.2, 1.7);
      auto got = compiled(gr);
      require(same(got, direct(dr)), "compiled/upstream draw bytes differ");
      require(gr.gen() == dr.gen(), "RNG continuation differs");
    }
  }
  // Invalid parameters include nonfinite inputs and each family's domain.
  // A prefix draw must remain consumed; rejection must not consume a suffix.
  const double inf = std::numeric_limits<double>::infinity();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  for (auto pair : {std::pair<double, double>{-1, 1.7},
                    {2.3, -1},
                    {inf, 1.7},
                    {2.3, inf},
                    {nan, 1.7},
                    {2.3, nan},
                    {0, 0}}) {
    set(pair.first, pair.second);
    WaRng gr(781), dr(781);
    const auto ge = failure([&] { compiled(gr); });
    const auto de = failure([&] { direct(dr); });
    require(ge == de, "RNG rejection class/message differs");
    require(gr.gen() == dr.gen(), "rejection stream differs");
    set(2.3, 1.7);
    const auto recovered = compiled(gr);
    require(same(recovered, direct(dr)),
            "recovery after rejected draw differs");
    require(gr.gen() == dr.gen(), "recovery stream differs");
  }
}

Eigen::VectorXd vector_upstream(int family, const Eigen::VectorXd& p,
                                const Eigen::MatrixXd& L, WaRng& stream) {
  auto& rng = stream.gen();
  int k = 0;
  switch (family) {
    case 0:
      k = stan::math::categorical_rng(p, rng);
      break;
    case 1:
      // The pinned upstream RNG has an unchecked empty-vector read. Stanli
      // adds this validation before calling it; never invoke its UB here.
      stan::math::check_nonzero_size("categorical_logit_rng",
                                     "Log odds parameter", p);
      k = stan::math::categorical_logit_rng(p, rng);
      break;
    case 2:
      k = stan::math::poisson_binomial_rng(p, rng);
      break;
    case 3:
      return stan::math::multi_normal_cholesky_rng(p, L, rng);
  }
  return Eigen::VectorXd::Constant(p.size(), k);
}

void vector_family(int family, int region, int n) {
  const auto text = slurp("tests/fixtures/gq_vector_rng_gap.mir");
  const auto data = DataMap::from_json("{\"family\":" + std::to_string(family) +
                                       ",\"region\":" + std::to_string(region) +
                                       ",\"N\":" + std::to_string(n) + "}");
  auto cm = compile_model(text, data);
  require(cm.write_array.has_value(), "vector RNG has no output");
  const auto manifest = execution_report(cm);
  require(manifest.find("OP_RNG") != std::string::npos, "missing selected RNG");
  if (region)
    require(manifest.find("\"value_engine\":\"stanlir\"") != std::string::npos,
            "runtime loop did not select a StanLIR region");
  Executor wex(std::move(cm.write_array->program));
  Eigen::VectorXd p(n);
  Eigen::MatrixXd L(n, n);
  const auto set = [&] {
    for (int i = 0; i < n; ++i) wex.params_data()[i] = p[i];
    for (int i = 0; i < n * n; ++i) wex.params_data()[n + i] = L.data()[i];
  };
  const auto valid = [&](int i) {
    p = Eigen::VectorXd::Constant(n, 1.0 / std::max(1, n));
    if (family == 1 || family == 3) p.array() += 0.1 * i;
    if (family == 2) p.array() *= 0.1 * (i + 1);
    L = Eigen::MatrixXd::Identity(n, n);
    if (n > 1) L(1, 0) = 0.2 + 0.01 * i;
    set();
  };
  valid(0);
  const auto compiled = [&](WaRng& rng) {
    return run_compiled_only(wex, cm, rng);
  };
  const auto direct = [&](WaRng& rng) {
    std::vector<double> row;
    row.insert(row.end(), p.data(), p.data() + n);
    row.insert(row.end(), L.data(), L.data() + n * n);
    row.push_back(stan::math::normal_rng(0, 1, rng.gen()));
    Eigen::VectorXd draw = vector_upstream(family, p, L, rng);
    if (region) draw = vector_upstream(family, p, L, rng);
    row.insert(row.end(), draw.data(), draw.data() + n);
    row.push_back(stan::math::normal_rng(0, 1, rng.gen()));
    return row;
  };
  for (unsigned chain : {0u, 3u}) {
    WaRng gr(1234, chain), dr(1234, chain);
    for (int i = 0; i < 12; ++i) {
      valid(i);
      std::vector<double> got, expected;
      auto ge = failure([&] { got = compiled(gr); });
      auto de = failure([&] { expected = direct(dr); });
      require(ge == de, "valid/empty exception differs");
      if (family == 1 && n == 0)
        require(ge.kind == typeid(std::invalid_argument).name(),
                "empty logit RNG must reject with invalid_argument");
      require(same(got, expected), "compiled/upstream draw bytes differ");
      require(gr.gen() == dr.gen(), "RNG continuation differs");
    }
  }
  // Invalid input must preserve both the consumed prefix and the absence of
  // the suffix. Test recovery on the same executor and caller-owned stream.
  if (n)
    for (int mutation = 0; mutation < 8; ++mutation) {
      valid(0);
      const double inf = std::numeric_limits<double>::infinity();
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if (mutation < 4)
        p[0] = std::vector<double>{-1, 2, inf, nan}[mutation];
      else if (mutation < 7)
        L(0, 0) = std::vector<double>{0, -1, nan}[mutation - 4];
      else if (n > 1)
        L(0, 1) = 1;
      set();
      WaRng gr(781), dr(781);
      std::vector<double> mutated_compiled, mutated_direct;
      auto ge = failure([&] { mutated_compiled = compiled(gr); });
      auto de = failure([&] { mutated_direct = direct(dr); });
      if (!(ge == de))
        std::fprintf(stderr, "family %d region %d n %d mutation %d: %s / %s\n",
                     family, region, n, mutation, ge.message.c_str(),
                     de.message.c_str());
      require(ge == de, "invalid-argument exception differs");
      if (ge.kind.empty())
        require(same(mutated_compiled, mutated_direct),
                "accepted mutation output bytes differ");
      require(gr.gen() == dr.gen(), "rejection stream differs");
      valid(0);
      const auto got = compiled(gr);
      require(same(got, direct(dr)), "recovery row differs");
      require(gr.gen() == dr.gen(), "recovery stream differs");
    }
}

void udf_effect(bool early_exits) {
  const auto text = slurp(early_exits ? "tests/fixtures/gq_function_exits.mir"
                                      : "tests/fixtures/gq_rng_udf_effect.mir");
  auto cm = compile_model(text, DataMap{});
  require(cm.write_array.has_value(), "UDF effect fixture has no output");
  Executor wex(std::move(cm.write_array->program));
  for (unsigned chain : {0u, 3u}) {
    WaRng gr(1234, chain), dr(1234, chain);
    for (int i = 0; i < 12; ++i) {
      const double x = early_exits ? -1.1 + 0.2 * i : 0.1 * i;
      wex.params_data()[0] = x;
      std::vector<double> expected{x, stan::math::normal_rng(0, 1, dr.gen())};
      const double draw = !early_exits || x > 0
                              ? stan::math::normal_rng(x, 1, dr.gen())
                          : x < -0.5 ? stan::math::normal_rng(x, 2, dr.gen())
                          : x < -0.1 ? stan::math::uniform_rng(0, 1, dr.gen())
                                     : stan::math::normal_rng(0, 1, dr.gen());
      expected.push_back(draw);
      if (early_exits) expected.push_back(1);  // exported loop counter
      expected.push_back(stan::math::normal_rng(0, 1, dr.gen()));
      require(same(run_compiled_only(wex, cm, gr), expected),
              "UDF compiled argument evaluated more than once");
      require(gr.gen() == dr.gen(), "UDF argument stream differs");
    }
  }
}

void container_family(int family, int mode, int region, std::vector<double> a,
                      std::vector<double> b, std::vector<int> counts) {
  const auto text = slurp("tests/fixtures/gq_container_rng_edges.mir");
  DataMap data;
  data.set_int("N", a.size());
  data.set_int("M", b.size());
  data.set_int("family", family);
  data.set_int("mode", mode);
  data.set_int("region", region);
  data.set_int_array("counts", counts);
  data.set_real_array("b", b);
  auto cm = compile_model(text, data);
  const std::string label =
      "family=" + std::to_string(family) + " mode=" + std::to_string(mode) +
      " region=" + std::to_string(region) + " N=" + std::to_string(a.size()) +
      " M=" + std::to_string(b.size());
  require(cm.write_array.has_value(), label + ": missing output");
  // Lengths that disagree make the call a compiled reject, which needs no
  // region; every other call in the loop runs as a StanLIR region.
  const bool lengths_disagree =
      mode == 3 && (family == 1 ? counts.size() : a.size()) != b.size();
  if (region && !lengths_disagree)
    require(execution_report(cm).find("\"value_engine\":\"stanlir\"") !=
                std::string::npos,
            label + ": missing StanLIR region");
  Executor wex(std::move(cm.write_array->program));
  for (size_t k = 0; k < a.size(); ++k) wex.params_data()[k] = a[k];
  const auto direct = [&](WaRng& stream) {
    auto& g = stream.gen();
    std::vector<double> row = a;
    row.push_back(stan::math::normal_rng(0, 1, g));
    const Eigen::VectorXd av =
        Eigen::Map<const Eigen::VectorXd>(a.data(), a.size());
    const auto append = [&](const auto& draws) {
      row.insert(row.end(), draws.begin(), draws.end());
    };
    if (family == 0) {
      if (mode == 1)
        append(stan::math::gamma_rng(av, 1.5, g));
      else if (mode == 2)
        append(stan::math::gamma_rng(1.5, b, g));
      else
        append(stan::math::gamma_rng(av, b, g));
    } else if (family == 1) {
      if (mode == 1)
        append(stan::math::binomial_rng(counts, 0.3, g));
      else if (mode == 2)
        append(stan::math::binomial_rng(7, b, g));
      else
        append(stan::math::binomial_rng(counts, b, g));
    } else if (family == 2)
      append(stan::math::normal_rng(av, b, g));
    else
      append(stan::math::beta_binomial_rng(counts, av, b, g));
    row.push_back(stan::math::normal_rng(0, 1, g));
    return row;
  };
  const auto compiled = [&](WaRng& stream) {
    wex.run_forward_only(EvalState{&stream});
    return row_of(wex, cm);
  };
  for (unsigned seed : {1u, 432u, 1234u}) {
    WaRng gr(seed), dr(seed);
    for (int repeat = 0; repeat < 3; ++repeat) {
      std::vector<double> actual, expected;
      const auto ge = failure([&] { actual = compiled(gr); });
      const auto de = failure([&] { expected = direct(dr); });
      require(ge == de, label + ": rejection differs\ncompiled: " + ge.str() +
                            "\nupstream: " + de.str());
      if (de.kind.empty())
        require(same(actual, expected), label + ": output differs");
      require(gr.gen() == dr.gen(), label + ": stream differs after call");
    }
  }
}

void container_families() {
  for (int region : {0, 1}) {
    for (int family = 0; family < 4; ++family) {
      for (int n : {0, 1, 3}) {
        for (int mode : {1, 2, 3}) {
          if (family >= 2 && mode != 3) continue;
          container_family(family, mode, region, std::vector<double>(n, 1.3),
                           std::vector<double>(n, 0.4), std::vector<int>(n, 7));
        }
      }
      // An invalid second element must not consume the first draw. Repeat
      // the call on the same stream to check rejection/continuation too.
      container_family(family, 3, region, {1.3, -1}, {0.4, -1}, {7, -2});
      container_family(family, 3, region, {1.3, 1.7},
                       {0.4, std::numeric_limits<double>::quiet_NaN()}, {7, 9});
      // Length-one containers do not broadcast. The compiled section
      // rejects the draw with Stan Math's own size check.
      container_family(family, 3, region, {1.3}, {0.4, 0.7}, {7});
      container_family(family, 3, region, {}, {0.4}, {});
    }
  }
}

// WaRng is the BridgeStan-compatible public stream: it must track Stan's
// current rng_t and its create_rng(seed, chain=0) seeding convention. This
// catches the historical drift where sampling moved to mixmax but generated
// quantities silently stayed on ecuyer1988.
static void test_stan_rng_stream_contract() {
  using namespace stanli;
  constexpr unsigned seed = 1234;
  for (const unsigned chain : {0u, 1u, 17u}) {
    WaRng got(seed, chain);
    stan::rng_t want = stan::services::util::create_rng(seed, chain);
    for (int i = 0; i < 32; ++i) {
      if (got.gen()() != want()) {
        ++failures;
        std::printf(
            "FAIL WaRng does not match Stan rng_t at chain %u draw %d\n", chain,
            i);
        return;
      }
    }
    got.seed(seed, chain);
    want = stan::services::util::create_rng(seed, chain);
    if (got.gen()() != want()) {
      ++failures;
      std::printf(
          "FAIL WaRng reseed does not match Stan create_rng at chain %u\n",
          chain);
    }
  }
}

// Keep the shared helper a transparent call into Stan Math. In particular,
// endpoint results must not become shortcuts: Stan Math owns validation and
// however much of the engine it consumes, including at N=0 and p in {0,1}.
static void test_binomial_rng_helper_contract() {
  using namespace stanli;
  const auto helper_draw = [](int n, double p, WaRng& rng) {
    const double args[] = {static_cast<double>(n), p};
    return scalar_rng_draw(ScalarRng::Binomial, args, 2, rng);
  };
  const auto next = [](WaRng& rng) {
    return stan::math::uniform_rng(0.0, 1.0, rng.gen());
  };

  struct ValidCase {
    int n;
    double p;
  };
  const ValidCase valid[] = {
      {0, 0.0}, {0, 0.37}, {0, 1.0},  {9, -0.0},   {9, 0.0},
      {9, 1.0}, {20, 0.5}, {21, 0.5}, {100, 0.49}, {100, 0.51},
  };
  for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); ++i) {
    WaRng got_rng(static_cast<unsigned>(101 + i));
    WaRng want_rng(static_cast<unsigned>(101 + i));
    const double got = helper_draw(valid[i].n, valid[i].p, got_rng);
    const double want = static_cast<double>(
        stan::math::binomial_rng(valid[i].n, valid[i].p, want_rng.gen()));
    if (got != want || next(got_rng) != next(want_rng)) {
      ++failures;
      std::printf("FAIL binomial helper valid case %zu\n", i);
    }
  }

  // Both-invalid cases pin Stan Math's validation priority. The remaining
  // cases cover finite values just outside the interval, NaN, and infinities.
  const ValidCase invalid[] = {
      {-1, 0.4},
      {-1, -0.2},
      {4, -0.1},
      {4, std::nextafter(1.0, std::numeric_limits<double>::infinity())},
      {4, std::numeric_limits<double>::quiet_NaN()},
      {4, std::numeric_limits<double>::infinity()},
      {4, -std::numeric_limits<double>::infinity()},
  };
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    WaRng got_rng(static_cast<unsigned>(211 + i));
    WaRng want_rng(static_cast<unsigned>(211 + i));
    std::string got_message, want_message;
    try {
      (void)helper_draw(invalid[i].n, invalid[i].p, got_rng);
    } catch (const std::domain_error& e) {
      got_message = e.what();
    }
    try {
      (void)stan::math::binomial_rng(invalid[i].n, invalid[i].p,
                                     want_rng.gen());
    } catch (const std::domain_error& e) {
      want_message = e.what();
    }
    if (got_message.empty() || got_message != want_message ||
        next(got_rng) != next(want_rng)) {
      ++failures;
      std::printf("FAIL binomial helper invalid case %zu\n", i);
    }
  }
}

struct RngException {
  int kind = 0;
  std::string message;
};

template <typename F>
RngException capture_rng_exception(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return {1, e.what()};
  } catch (const std::domain_error& e) {
    return {2, e.what()};
  } catch (const std::logic_error& e) {
    return {3, e.what()};
  } catch (const std::exception& e) {
    return {4, e.what()};
  }
  return {};
}

static Eigen::VectorXd categorical_theta(const std::vector<double>& p) {
  Eigen::VectorXd theta(static_cast<Eigen::Index>(p.size()));
  for (size_t i = 0; i < p.size(); ++i)
    theta[static_cast<Eigen::Index>(i)] = p[i];
  return theta;
}

static Eigen::VectorXd multi_normal_location(const std::vector<double>& x) {
  Eigen::VectorXd out(static_cast<Eigen::Index>(x.size()));
  for (size_t i = 0; i < x.size(); ++i)
    out[static_cast<Eigen::Index>(i)] = x[i];
  return out;
}

static Eigen::MatrixXd multi_normal_covariance(const std::vector<double>& x,
                                               size_t rows, size_t cols) {
  Eigen::MatrixXd out(static_cast<Eigen::Index>(rows),
                      static_cast<Eigen::Index>(cols));
  for (size_t j = 0; j < cols; ++j)
    for (size_t i = 0; i < rows; ++i)
      out(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
          x.at(j * rows + i);
  return out;
}

static std::vector<double> direct_multi_normal_rng(
    const std::vector<double>& mu, const std::vector<double>& covariance,
    size_t rows, size_t cols, stanli::WaRng& rng) {
  const Eigen::VectorXd draw = stan::math::multi_normal_rng(
      multi_normal_location(mu),
      multi_normal_covariance(covariance, rows, cols), rng.gen());
  return std::vector<double>(draw.data(), draw.data() + draw.size());
}

// categorical_rng is unusual in this opcode family: one logical argument is
// a variable-length vector, while the result is still one Stan int. Keep the
// shared helper byte-for-byte on Stan Math's validation and engine schedule.
static void test_categorical_rng_helper_contract() {
  using namespace stanli;
  const std::vector<std::vector<double>> valid = {
      {1.0},
      {0.0, 1.0, 0.0},
      {-0.0, 0.0, 1.0},
      {0.125, 0.25, 0.375, 0.25},
      {0.5, 0.5, 0.0},
      {1.0 + 5e-9},  // inside Stan Math's simplex tolerance
  };
  for (size_t c = 0; c < valid.size(); ++c) {
    for (unsigned seed : {1u, 17u, 2026u}) {
      WaRng got_rng(seed + static_cast<unsigned>(c));
      WaRng want_rng(seed + static_cast<unsigned>(c));
      const int got =
          vector_integer_rng_draw(valid[c].data(), valid[c].size(), got_rng);
      const int want = stan::math::categorical_rng(categorical_theta(valid[c]),
                                                   want_rng.gen());
      const auto got_next = got_rng.gen()();
      const auto want_next = want_rng.gen()();
      if (got != want || got_next != want_next) {
        ++failures;
        std::printf("FAIL categorical helper valid case %zu seed %u\n", c,
                    seed);
      }
    }
  }

  // Sum validation precedes the element scan in check_simplex. The two
  // negative cases distinguish those paths; empty also pins invalid_argument
  // rather than domain_error. No rejected input may advance the stream.
  const std::vector<std::vector<double>> invalid = {
      {},
      {0.0},
      {0.2, 0.2},
      {1.0, -0.25, 0.25},
      {1.0, -0.25, 0.5},
      {std::numeric_limits<double>::quiet_NaN()},
      {std::numeric_limits<double>::infinity()},
  };
  for (size_t c = 0; c < invalid.size(); ++c) {
    WaRng got_rng(static_cast<unsigned>(401 + c));
    WaRng want_rng(static_cast<unsigned>(401 + c));
    const RngException got = capture_rng_exception([&] {
      (void)vector_integer_rng_draw(
          invalid[c].empty() ? nullptr : invalid[c].data(), invalid[c].size(),
          got_rng);
    });
    const RngException want = capture_rng_exception([&] {
      (void)stan::math::categorical_rng(categorical_theta(invalid[c]),
                                        want_rng.gen());
    });
    const auto got_next = got_rng.gen()();
    const auto want_next = want_rng.gen()();
    if (got.kind == 0 || got.kind != want.kind || got.message != want.message ||
        got_next != want_next) {
      ++failures;
      std::printf("FAIL categorical helper invalid case %zu\n", c);
    }
  }

  // This is the kernel/helper ABI guard, not a Stan language input: a nonempty
  // descriptor must carry storage. It must fail before touching the engine.
  WaRng malformed(991), untouched(991);
  const RngException null_input = capture_rng_exception(
      [&] { (void)vector_integer_rng_draw(nullptr, 1, malformed); });
  if (null_input.kind != 3 || malformed.gen()() != untouched.gen()()) {
    ++failures;
    std::printf("FAIL categorical helper malformed pointer contract\n");
  }
}

static void test_multi_normal_rng_helper_contract() {
  using namespace stanli;
  struct Valid {
    std::vector<double> mu;
    std::vector<double> covariance;
  };
  const Valid valid[] = {
      {{-0.25}, {1.75}},
      {{0.5, -1.25}, {1.69, 0.364, 0.364, 0.64}},
      {{0.25, -0.5, 1.75}, {2.0, 0.25, -0.4, 0.25, 1.5, 0.3, -0.4, 0.3, 1.25}},
  };
  for (size_t c = 0; c < sizeof(valid) / sizeof(valid[0]); ++c) {
    for (unsigned seed : {1u, 29u, 2026u}) {
      const size_t k = valid[c].mu.size();
      std::vector<double> got(k);
      WaRng got_rng(seed + static_cast<unsigned>(c));
      WaRng want_rng(seed + static_cast<unsigned>(c));
      multi_normal_rng_draw(valid[c].mu.data(), k, valid[c].covariance.data(),
                            valid[c].covariance.size(), k, k, got.data(),
                            got.size(), got_rng);
      const std::vector<double> want = direct_multi_normal_rng(
          valid[c].mu, valid[c].covariance, k, k, want_rng);
      if (!same(got, want) || got_rng.gen()() != want_rng.gen()()) {
        ++failures;
        std::printf("FAIL multi-normal helper valid case %zu seed %u\n", c,
                    seed);
      }
    }
  }

  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  struct Invalid {
    std::vector<double> mu;
    std::vector<double> covariance;
    size_t rows;
    size_t cols;
    const char* label;
  };
  // The asymmetric case uses four distinct column-major positions. Its Stan
  // message names both off-diagonal values, catching a transposed rebuild.
  const Invalid invalid[] = {
      {{nan, 0.0}, {1.0, 0.0, 0.0, 1.0}, 2, 2, "NaN mean"},
      {{inf, 0.0}, {1.0, 0.0, 0.0, 1.0}, 2, 2, "infinite mean"},
      {{0.0, 0.0}, {1.0, 0.0, nan, 1.0}, 2, 2, "NaN covariance"},
      {{0.0, 0.0}, {1.25, 0.75, 0.125, 0.8}, 2, 2, "asymmetric covariance"},
      {{0.0, 0.0}, {1.0, 2.0, 2.0, 1.0}, 2, 2, "non-PD covariance"},
      {{0.0, 0.0}, {1.0, 0.0, 0.0, 1.0}, 1, 4, "dimension mismatch"},
      {{}, {}, 0, 0, "empty covariance"},
  };
  for (size_t c = 0; c < sizeof(invalid) / sizeof(invalid[0]); ++c) {
    std::vector<double> got(invalid[c].mu.size());
    WaRng got_rng(static_cast<unsigned>(501 + c));
    WaRng want_rng(static_cast<unsigned>(501 + c));
    const RngException got_error = capture_rng_exception([&] {
      multi_normal_rng_draw(invalid[c].mu.data(), invalid[c].mu.size(),
                            invalid[c].covariance.data(),
                            invalid[c].covariance.size(), invalid[c].rows,
                            invalid[c].cols, got.data(), got.size(), got_rng);
    });
    const RngException want_error = capture_rng_exception([&] {
      (void)direct_multi_normal_rng(invalid[c].mu, invalid[c].covariance,
                                    invalid[c].rows, invalid[c].cols, want_rng);
    });
    if (got_error.kind == 0 || got_error.kind != want_error.kind ||
        got_error.message != want_error.message ||
        got_rng.gen()() != want_rng.gen()()) {
      ++failures;
      std::printf("FAIL multi-normal helper %s contract\n", invalid[c].label);
    }
  }

  const std::vector<double> mu{0.5, -1.25};
  const std::vector<double> covariance{1.69, 0.364, 0.364, 0.64};
  std::vector<double> output(2);
  WaRng malformed(991), untouched(991);
  const RngException mismatch = capture_rng_exception([&] {
    multi_normal_rng_draw(mu.data(), mu.size(), covariance.data(),
                          covariance.size(), 1, 3, output.data(), output.size(),
                          malformed);
  });
  const RngException null_location = capture_rng_exception([&] {
    multi_normal_rng_draw(nullptr, mu.size(), covariance.data(),
                          covariance.size(), 2, 2, output.data(), output.size(),
                          malformed);
  });
  if (mismatch.kind != 3 || null_location.kind != 3 ||
      malformed.gen()() != untouched.gen()()) {
    ++failures;
    std::printf("FAIL multi-normal malformed helper contract\n");
  }

  // A rejected helper call is reusable at the exact untouched draw.
  WaRng recovered(811), direct(811);
  std::vector<double> recovered_draw(2);
  (void)capture_rng_exception([&] {
    const std::vector<double> bad{1.0, 2.0, 2.0, 1.0};
    multi_normal_rng_draw(mu.data(), 2, bad.data(), 4, 2, 2,
                          recovered_draw.data(), 2, recovered);
  });
  multi_normal_rng_draw(mu.data(), 2, covariance.data(), 4, 2, 2,
                        recovered_draw.data(), 2, recovered);
  const std::vector<double> direct_draw =
      direct_multi_normal_rng(mu, covariance, 2, 2, direct);
  if (recovered_draw != direct_draw || recovered.gen()() != direct.gen()()) {
    ++failures;
    std::printf("FAIL multi-normal helper rejected-call reuse\n");
  }
}

static void test_multi_normal_rng_kernel_contract() {
  using namespace stanli;
  const Kernel* kernel = find_kernel(OP_RNG);
  if (kernel == nullptr || kernel->forward == nullptr) {
    ++failures;
    std::printf("FAIL multi-normal RNG kernel is not registered\n");
    return;
  }
  double mu[] = {0.5, -1.25};
  double covariance[] = {1.69, 0.364, 0.364, 0.64};
  double output[] = {-99.0, -99.0};
  int k = 2;
  WaRng rng(123), direct_rng(123);
  EvalState state{&rng};
  KernelCtx valid;
  valid.variant = kMultiNormalRngVariant;
  valid.n_in = 2;
  valid.in[0] = Desc{mu, 2};
  valid.in[1] = Desc{covariance, 4};
  valid.out = Desc{output, 2};
  valid.idata = &k;
  valid.n_idata = 1;
  valid.eval_state = &state;
  kernel->forward(valid);
  const std::vector<double> want = direct_multi_normal_rng(
      {mu[0], mu[1]}, {1.69, 0.364, 0.364, 0.64}, 2, 2, direct_rng);
  if (std::vector<double>(output, output + 2) != want ||
      rng.gen()() != direct_rng.gen()()) {
    ++failures;
    std::printf("FAIL multi-normal RNG valid kernel contract\n");
  }

  struct Mutation {
    const char* label;
    void (*apply)(KernelCtx&);
  };
  const Mutation malformed[] = {
      {"unknown variant", [](KernelCtx& c) { c.variant = 255; }},
      {"arity", [](KernelCtx& c) { c.n_in = 1; }},
      {"missing idata", [](KernelCtx& c) { c.n_idata = 0; }},
      {"null idata", [](KernelCtx& c) { c.idata = nullptr; }},
      {"mean length", [](KernelCtx& c) { c.in[0].len = 1; }},
      {"covariance length", [](KernelCtx& c) { c.in[1].len = 3; }},
      {"output length", [](KernelCtx& c) { c.out.len = 1; }},
      {"missing evaluation state",
       [](KernelCtx& c) { c.eval_state = nullptr; }},
  };
  for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); ++i) {
    WaRng got(static_cast<unsigned>(900 + i));
    WaRng untouched(static_cast<unsigned>(900 + i));
    EvalState got_state{&got};
    KernelCtx ctx = valid;
    ctx.eval_state = &got_state;
    output[0] = output[1] = -99.0;
    malformed[i].apply(ctx);
    const RngException error =
        capture_rng_exception([&] { kernel->forward(ctx); });
    if (error.kind != 3 || got.gen()() != untouched.gen()() ||
        output[0] != -99.0 || output[1] != -99.0) {
      ++failures;
      std::printf("FAIL multi-normal malformed kernel %s\n",
                  malformed[i].label);
    }
  }
}
// Stan Math reads past the end of an empty concentration vector and of a
// log_omegas matrix with no columns. Both draws must reject without touching
// the stream.
static void test_empty_rng_arguments_reject() {
  using namespace stanli;
  const auto expect_rejection = [](const char* label, const char* want,
                                   auto&& draw) {
    WaRng got(611), untouched(611);
    const RngException error = capture_rng_exception([&] { draw(got); });
    if (error.kind != 1 || error.message.find(want) == std::string::npos ||
        got.gen()() != untouched.gen()()) {
      ++failures;
      std::printf("FAIL %s: kind %d message '%s'\n", label, error.kind,
                  error.message.c_str());
    }
  };
  expect_rejection("empty dirichlet_rng", "dirichlet_rng", [](WaRng& rng) {
    dirichlet_rng_draw(nullptr, 0, nullptr, 0, rng);
  });
  const LibraryRngSpec* hmm = library_rng_spec("hmm_latent_rng");
  const double gamma[] = {0.9, 0.2, 0.1, 0.8};
  const double rho[] = {0.5, 0.5};
  const RngArgument args[] = {{nullptr, 0, false, 2, 0},
                              {gamma, 4, false, 2, 2},
                              {rho, 2, false, 2, 1}};
  expect_rejection("hmm_latent_rng without columns", "hmm_latent_rng",
                   [&](WaRng& rng) { library_rng_draw(*hmm, args, 3, rng); });
}

static mir::Expr make_var(const std::string& name, mir::UnsizedView view) {
  mir::Expr e;
  e.kind = mir::Expr::Var;
  e.name = name;
  e.unsized = view;
  return e;
}

static mir::Stmt make_ret(mir::Expr rhs) {
  mir::Stmt s;
  s.kind = mir::Stmt::Return;
  s.has_init = true;
  s.rhs = std::move(rhs);
  return s;
}

static mir::Expr make_call(const std::string& name, std::vector<mir::Expr> args,
                           mir::UnsizedView ret,
                           mir::Expr::Lib lib = mir::Expr::Lib::StanLib) {
  mir::Expr e;
  e.kind = mir::Expr::FunApp;
  e.name = name;
  e.args = std::move(args);
  e.unsized = ret;
  e.fn_lib = lib;
  if (lib == mir::Expr::Lib::StanLib) e.fn_suffix = mir::FnSuffix::Rng;
  return e;
}

static ir::CallbackArg cb_mat(int64_t r, int64_t c) {
  ir::CallbackArg a;
  a.len = static_cast<int>(r * c);
  a.rows = r;
  a.cols = c;
  return a;
}

static ir::CallbackArg cb_vec(int64_t n) {
  ir::CallbackArg a;
  a.len = static_cast<int>(n);
  return a;
}

static ir::CallbackArg cb_real() {
  ir::CallbackArg a;
  a.len = 1;
  return a;
}

static ir::CallbackArg cb_int(int v) {
  ir::CallbackArg a;
  a.is_int = true;
  a.len = 1;
  a.ints = {v};
  return a;
}

static ir::CallbackArg cb_vec_array(int64_t k, int64_t n) {
  ir::CallbackArg a;
  a.len = static_cast<int>(k * n);
  a.dims = {k, n};
  return a;
}

static bool same_stream(WaRng& a, WaRng& b) {
  return a.gen()() == b.gen()() && a.gen()() == b.gen()();
}

static void expect_rng_reject(const char* label, const std::string& needle,
                              const std::function<void(WaRng&)>& fn) {
  WaRng got(777), untouched(777);
  const RngException err = capture_rng_exception([&] { fn(got); });
  if (err.kind == 0 ||
      (!needle.empty() && err.message.find(needle) == std::string::npos) ||
      !same_stream(got, untouched)) {
    ++failures;
    std::printf("FAIL %s: kind=%d msg='%s'\n", label, err.kind,
                err.message.c_str());
  }
}

static void test_bernoulli_logit_glm_rng_scalar_alpha() {
  using namespace stanli;
  const LibraryRngSpec* scalar_spec = library_rng_spec(
      static_cast<uint8_t>(LibraryRng::BernoulliLogitGlmScalar));
  require(scalar_spec != nullptr,
          "BernoulliLogitGlmScalar spec missing from registry");
  const LibraryRngSpec* vec_spec = library_rng_spec("bernoulli_logit_glm_rng");
  require(
      vec_spec != nullptr && vec_spec->family == LibraryRng::BernoulliLogitGlm,
      "bernoulli_logit_glm_rng name lookup must keep vector alpha first");

  // Direct helper parity: matrix X + scalar alpha.
  Eigen::MatrixXd X(4, 3);
  X << 1.0, -0.5, 0.25, -0.2, 0.8, 1.1, 0.0, 0.3, -1.5, 0.7, -0.9, 0.4;
  Eigen::VectorXd beta(3);
  beta << 0.6, -0.4, 0.8;
  const double alpha = 0.35;
  {
    WaRng got_rng(2026), ref_rng(2026);
    const RngArgument args[] = {
        {X.data(), static_cast<size_t>(X.size()), false,
         static_cast<size_t>(X.rows()), static_cast<size_t>(X.cols())},
        {&alpha, 1, true, 0, 0},
        {beta.data(), static_cast<size_t>(beta.size()), false, 0, 0}};
    const RngDraw got = library_rng_draw(*scalar_spec, args, 3, got_rng);
    const std::vector<int> want = stan::math::bernoulli_logit_glm_rng(
        X, Eigen::VectorXd::Constant(X.rows(), alpha), beta, ref_rng.gen());
    const std::vector<double> want_d(want.begin(), want.end());
    require(got.values == want_d && got.rows == 4 && got.cols == 1 &&
                same_stream(got_rng, ref_rng),
            "bernoulli_logit_glm_rng scalar alpha helper parity");
  }
  // Empty design matrix (0 x 3): scalar alpha succeeds where 1-element vector
  // fails check_consistent_size; non-finite alpha still rejects.
  {
    Eigen::MatrixXd X0(0, 3);
    WaRng got_rng(2027), ref_rng(2027);
    const RngArgument args[] = {
        {nullptr, 0, false, 0, 3},
        {&alpha, 1, true, 0, 0},
        {beta.data(), static_cast<size_t>(beta.size()), false, 0, 0}};
    const RngDraw got = library_rng_draw(*scalar_spec, args, 3, got_rng);
    const std::vector<int> want = stan::math::bernoulli_logit_glm_rng(
        X0, Eigen::VectorXd(0), beta, ref_rng.gen());
    require(got.values.empty() && want.empty() && same_stream(got_rng, ref_rng),
            "bernoulli_logit_glm_rng scalar alpha empty X");
    expect_rng_reject(
        "bernoulli_logit_glm_rng non-finite scalar alpha empty X", "Intercept",
        [&](WaRng& rng) {
          const double inf = std::numeric_limits<double>::infinity();
          const RngArgument bad_args[] = {
              {nullptr, 0, false, 0, 3},
              {&inf, 1, true, 0, 0},
              {beta.data(), static_cast<size_t>(beta.size()), false, 0, 0}};
          (void)library_rng_draw(*scalar_spec, bad_args, 3, rng);
        });
  }
  // Non-finite scalar alpha rejects without advancing stream.
  expect_rng_reject(
      "bernoulli_logit_glm_rng non-finite scalar alpha", "Intercept",
      [&](WaRng& rng) {
        const double inf = std::numeric_limits<double>::infinity();
        const RngArgument args[] = {
            {X.data(), static_cast<size_t>(X.size()), false, 4, 3},
            {&inf, 1, true, 0, 0},
            {beta.data(), static_cast<size_t>(beta.size()), false, 0, 0}};
        (void)library_rng_draw(*scalar_spec, args, 3, rng);
      });
  // Statistical mean sanity check over 2000 draws.
  {
    WaRng stat_rng(31415);
    Eigen::Vector4d sum = Eigen::Vector4d::Zero();
    const int n_draws = 2000;
    const RngArgument args[] = {
        {X.data(), static_cast<size_t>(X.size()), false, 4, 3},
        {&alpha, 1, true, 0, 0},
        {beta.data(), static_cast<size_t>(beta.size()), false, 0, 0}};
    for (int d = 0; d < n_draws; ++d) {
      const RngDraw draw = library_rng_draw(*scalar_spec, args, 3, stat_rng);
      for (int i = 0; i < 4; ++i) sum[i] += draw.values[i];
    }
    const Eigen::Vector4d eta = (X * beta).array() + alpha;
    for (int i = 0; i < 4; ++i) {
      const double p = 1.0 / (1.0 + std::exp(-eta[i]));
      const double se = std::sqrt(p * (1.0 - p) / n_draws);
      require(std::fabs(sum[i] / n_draws - p) < 5.0 * se,
              "bernoulli_logit_glm_rng scalar alpha mean check");
    }
  }

  // Full MIR lowering + execution: (matrix, real, vector).
  {
    using L = mir::UnsizedLeaf;
    mir::FunDef f;
    f.name = "glm_scalar";
    f.arg_names = {"X", "a", "b"};
    f.arg_views = {{0, L::Matrix}, {0, L::Real}, {0, L::Vector}};
    f.results = {{1, L::Int}};
    f.body = {make_ret(
        make_call("bernoulli_logit_glm_rng",
                  {make_var("X", f.arg_views[0]), make_var("a", f.arg_views[1]),
                   make_var("b", f.arg_views[2])},
                  f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_mat(4, 3), cb_real(), cb_vec(3)}, false, true);
    require(lr.ok && lr.used_rng,
            "MIR glm scalar alpha compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in(X.data(), X.data() + X.size());
    in.push_back(alpha);
    in.insert(in.end(), beta.data(), beta.data() + beta.size());
    std::vector<double> out(static_cast<size_t>(lr.program->n_outputs()));
    WaRng got_rng(4242), ref_rng(4242);
    run.forward_values(in.data(), out.data(), &got_rng);
    const std::vector<int> want = stan::math::bernoulli_logit_glm_rng(
        X, Eigen::VectorXd::Constant(X.rows(), alpha), beta, ref_rng.gen());
    require(out == std::vector<double>(want.begin(), want.end()) &&
                same_stream(got_rng, ref_rng),
            "MIR bernoulli_logit_glm_rng(matrix, real, vector) parity");
  }
  // Full MIR lowering + execution: (matrix, int, vector) promoted scalar int.
  {
    using L = mir::UnsizedLeaf;
    mir::FunDef f;
    f.name = "glm_int_alpha";
    f.arg_names = {"X", "a", "b"};
    f.arg_views = {{0, L::Matrix}, {0, L::Int}, {0, L::Vector}};
    f.results = {{1, L::Int}};
    f.body = {make_ret(
        make_call("bernoulli_logit_glm_rng",
                  {make_var("X", f.arg_views[0]), make_var("a", f.arg_views[1]),
                   make_var("b", f.arg_views[2])},
                  f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_mat(4, 3), cb_int(1), cb_vec(3)}, false, true);
    require(lr.ok && lr.used_rng,
            "MIR glm int alpha compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in(X.data(), X.data() + X.size());
    in.insert(in.end(), beta.data(), beta.data() + beta.size());
    std::vector<double> out(static_cast<size_t>(lr.program->n_outputs()));
    WaRng got_rng(4243), ref_rng(4243);
    run.forward_values(in.data(), out.data(), &got_rng);
    const std::vector<int> want = stan::math::bernoulli_logit_glm_rng(
        X, Eigen::VectorXd::Constant(X.rows(), 1.0), beta, ref_rng.gen());
    require(out == std::vector<double>(want.begin(), want.end()) &&
                same_stream(got_rng, ref_rng),
            "MIR bernoulli_logit_glm_rng(matrix, int, vector) parity");
  }
  // Full MIR lowering + execution: (row_vector, real, vector).
  {
    using L = mir::UnsizedLeaf;
    Eigen::RowVectorXd xr = X.row(0);
    mir::FunDef f;
    f.name = "glm_row_scalar";
    f.arg_names = {"x", "a", "b"};
    f.arg_views = {{0, L::RowVector}, {0, L::Real}, {0, L::Vector}};
    f.results = {{1, L::Int}};
    f.body = {make_ret(
        make_call("bernoulli_logit_glm_rng",
                  {make_var("x", f.arg_views[0]), make_var("a", f.arg_views[1]),
                   make_var("b", f.arg_views[2])},
                  f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_vec(3), cb_real(), cb_vec(3)}, false, true);
    require(lr.ok && lr.used_rng,
            "MIR glm row_vector scalar alpha compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in(xr.data(), xr.data() + xr.size());
    in.push_back(alpha);
    in.insert(in.end(), beta.data(), beta.data() + beta.size());
    std::vector<double> out(static_cast<size_t>(lr.program->n_outputs()));
    WaRng got_rng(4244), ref_rng(4244);
    run.forward_values(in.data(), out.data(), &got_rng);
    const std::vector<int> want = stan::math::bernoulli_logit_glm_rng(
        Eigen::MatrixXd(xr), Eigen::VectorXd::Constant(1, alpha), beta,
        ref_rng.gen());
    require(out == std::vector<double>(want.begin(), want.end()) &&
                same_stream(got_rng, ref_rng),
            "MIR bernoulli_logit_glm_rng(row_vector, real, vector) parity");
  }
  // Full MIR lowering + execution: (matrix, vector, vector) unchanged.
  {
    using L = mir::UnsizedLeaf;
    Eigen::VectorXd av(4);
    av << -0.2, 0.3, 0.0, 0.5;
    mir::FunDef f;
    f.name = "glm_vec_alpha";
    f.arg_names = {"X", "a", "b"};
    f.arg_views = {{0, L::Matrix}, {0, L::Vector}, {0, L::Vector}};
    f.results = {{1, L::Int}};
    f.body = {make_ret(
        make_call("bernoulli_logit_glm_rng",
                  {make_var("X", f.arg_views[0]), make_var("a", f.arg_views[1]),
                   make_var("b", f.arg_views[2])},
                  f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_mat(4, 3), cb_vec(4), cb_vec(3)}, false, true);
    require(lr.ok && lr.used_rng,
            "MIR glm vec alpha compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in(X.data(), X.data() + X.size());
    in.insert(in.end(), av.data(), av.data() + av.size());
    in.insert(in.end(), beta.data(), beta.data() + beta.size());
    std::vector<double> out(static_cast<size_t>(lr.program->n_outputs()));
    WaRng got_rng(4245), ref_rng(4245);
    run.forward_values(in.data(), out.data(), &got_rng);
    const std::vector<int> want =
        stan::math::bernoulli_logit_glm_rng(X, av, beta, ref_rng.gen());
    require(out == std::vector<double>(want.begin(), want.end()) &&
                same_stream(got_rng, ref_rng),
            "MIR bernoulli_logit_glm_rng(matrix, vector, vector) parity");
  }
}

static void test_prec_mvn_and_matrix_normal_rng() {
  using namespace stanli;
  const LibraryRngSpec* mvn_spec = library_rng_spec("multi_normal_prec_rng");
  const LibraryRngSpec* matn_spec = library_rng_spec("matrix_normal_prec_rng");
  require(mvn_spec != nullptr && matn_spec != nullptr,
          "multi_normal_prec_rng / matrix_normal_prec_rng specs missing");

  // multi_normal_prec_rng single vector + array[] vector.
  Eigen::Vector2d mu(0.5, -1.2);
  Eigen::Matrix2d S;
  S << 2.0, 0.5, 0.5, 1.5;
  {
    WaRng got_rng(5001), ref_rng(5001);
    const RngArgument args[] = {{mu.data(), 2, false, 0, 0},
                                {S.data(), 4, false, 2, 2}};
    const RngDraw got = library_rng_draw(*mvn_spec, args, 2, got_rng);
    const Eigen::VectorXd want =
        stan::math::multi_normal_prec_rng(mu, S, ref_rng.gen());
    const std::vector<double> want_v(want.data(), want.data() + want.size());
    require(same(got.values, want_v) && got.rows == 2 && got.cols == 1 &&
                same_stream(got_rng, ref_rng),
            "multi_normal_prec_rng single vector parity");
  }
  // Sample mean and covariance sanity check (cov = S^-1).
  {
    WaRng stat_rng(5002);
    const int n_draws = 4000;
    Eigen::Vector2d sum = Eigen::Vector2d::Zero();
    Eigen::Matrix2d sum2 = Eigen::Matrix2d::Zero();
    const RngArgument args[] = {{mu.data(), 2, false, 0, 0},
                                {S.data(), 4, false, 2, 2}};
    for (int d = 0; d < n_draws; ++d) {
      const RngDraw draw = library_rng_draw(*mvn_spec, args, 2, stat_rng);
      Eigen::Vector2d x(draw.values[0], draw.values[1]);
      sum += x;
      sum2 += x * x.transpose();
    }
    const Eigen::Vector2d mean = sum / n_draws;
    const Eigen::Matrix2d cov = sum2 / n_draws - mean * mean.transpose();
    const Eigen::Matrix2d want_cov = S.inverse();
    require((mean - mu).cwiseAbs().maxCoeff() < 0.08 &&
                (cov - want_cov).cwiseAbs().maxCoeff() < 0.12,
            "multi_normal_prec_rng moments check");
  }
  // Errors without advancing stream.
  expect_rng_reject("multi_normal_prec_rng non-PD", "positive definite",
                    [&](WaRng& rng) {
                      Eigen::Matrix2d bad;
                      bad << -1.0, 0.0, 0.0, 1.0;
                      const RngArgument args[] = {{mu.data(), 2, false, 0, 0},
                                                  {bad.data(), 4, false, 2, 2}};
                      (void)library_rng_draw(*mvn_spec, args, 2, rng);
                    });
  expect_rng_reject("multi_normal_prec_rng non-symmetric", "symmetric",
                    [&](WaRng& rng) {
                      Eigen::Matrix2d bad;
                      bad << 2.0, 0.5, 0.9, 1.5;
                      const RngArgument args[] = {{mu.data(), 2, false, 0, 0},
                                                  {bad.data(), 4, false, 2, 2}};
                      (void)library_rng_draw(*mvn_spec, args, 2, rng);
                    });
  expect_rng_reject("multi_normal_prec_rng size mismatch", "Rows of S",
                    [&](WaRng& rng) {
                      const double mu3[] = {0.0, 1.0, 2.0};
                      const RngArgument args[] = {{mu3, 3, false, 0, 0},
                                                  {S.data(), 4, false, 2, 2}};
                      (void)library_rng_draw(*mvn_spec, args, 2, rng);
                    });
  // Full MIR lowering: single vector and array[3] vector[2].
  {
    using L = mir::UnsizedLeaf;
    mir::FunDef f;
    f.name = "mvn_prec";
    f.arg_names = {"mu", "S"};
    f.arg_views = {{0, L::Vector}, {0, L::Matrix}};
    f.results = {{0, L::Vector}};
    f.body = {make_ret(make_call(
        "multi_normal_prec_rng",
        {make_var("mu", f.arg_views[0]), make_var("S", f.arg_views[1])},
        f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_vec(2), cb_mat(2, 2)}, false, true);
    require(lr.ok && lr.used_rng,
            "MIR multi_normal_prec_rng compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in{mu[0], mu[1]};
    in.insert(in.end(), S.data(), S.data() + S.size());
    std::vector<double> out(2);
    WaRng got_rng(5010), ref_rng(5010);
    run.forward_values(in.data(), out.data(), &got_rng);
    const Eigen::VectorXd want =
        stan::math::multi_normal_prec_rng(mu, S, ref_rng.gen());
    require(same(out, std::vector<double>(want.data(), want.data() + 2)) &&
                same_stream(got_rng, ref_rng),
            "MIR multi_normal_prec_rng(vector, matrix) parity");
  }
  {
    using L = mir::UnsizedLeaf;
    std::vector<Eigen::VectorXd> mus(3);
    mus[0] = Eigen::Vector2d(0.1, -0.2);
    mus[1] = Eigen::Vector2d(1.0, 0.5);
    mus[2] = Eigen::Vector2d(-0.7, 2.0);
    mir::FunDef f;
    f.name = "mvn_prec_arr";
    f.arg_names = {"mu", "S"};
    f.arg_views = {{1, L::Vector}, {0, L::Matrix}};
    f.results = {{1, L::Vector}};
    f.body = {make_ret(make_call(
        "multi_normal_prec_rng",
        {make_var("mu", f.arg_views[0]), make_var("S", f.arg_views[1])},
        f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_vec_array(3, 2), cb_mat(2, 2)}, false, true);
    require(lr.ok && lr.used_rng &&
                lr.out_views[0].dims == std::vector<int64_t>({3, 2}),
            "MIR multi_normal_prec_rng array compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in;
    for (const auto& m : mus) in.insert(in.end(), m.data(), m.data() + 2);
    in.insert(in.end(), S.data(), S.data() + S.size());
    std::vector<double> out(6);
    WaRng got_rng(5011), ref_rng(5011);
    run.forward_values(in.data(), out.data(), &got_rng);
    const std::vector<Eigen::VectorXd> want =
        stan::math::multi_normal_prec_rng(mus, S, ref_rng.gen());
    std::vector<double> want_flat;
    for (const auto& w : want)
      want_flat.insert(want_flat.end(), w.data(), w.data() + 2);
    require(same(out, want_flat) && same_stream(got_rng, ref_rng),
            "MIR multi_normal_prec_rng(array[] vector, matrix) parity");
  }
  // Empty array[0] vector[2] must defer its domain error to execution,
  // preserving control dependence under a runtime guard.
  {
    using L = mir::UnsizedLeaf;
    mir::FunDef f;
    f.name = "mvn_prec_empty_guard";
    f.arg_names = {"take", "mu", "S"};
    f.arg_views = {{0, L::Real}, {1, L::Vector}, {0, L::Matrix}};
    f.results = {{1, L::Vector}};
    mir::Stmt if_s;
    if_s.kind = mir::Stmt::IfElse;
    if_s.cond = make_var("take", f.arg_views[0]);
    if_s.body.push_back(make_ret(make_call(
        "multi_normal_prec_rng",
        {make_var("mu", f.arg_views[1]), make_var("S", f.arg_views[2])},
        f.results[0])));
    if_s.body.push_back(make_ret(make_var("mu", f.arg_views[1])));
    f.body = {std::move(if_s)};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_real(), cb_vec_array(0, 2), cb_mat(2, 2)}, false, true);
    require(
        lr.ok,
        "MIR multi_normal_prec_rng empty array guard must compile: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in{0.0};
    in.insert(in.end(), S.data(), S.data() + S.size());
    WaRng skip_rng(5012), untouched_rng(5012);
    run.forward_values(in.data(), nullptr, &skip_rng);
    require(same_stream(skip_rng, untouched_rng),
            "untaken multi_normal_prec_rng empty array must not throw or "
            "advance RNG");
    in[0] = 1.0;
    expect_rng_reject(
        "executed multi_normal_prec_rng empty array",
        "number of location parameter vectors is 0",
        [&](WaRng& rng) { run.forward_values(in.data(), nullptr, &rng); });
  }

  // matrix_normal_prec_rng (2 x 3).
  Eigen::MatrixXd Mu(2, 3);
  Mu << 1.0, -0.5, 0.25, -1.0, 0.75, 2.0;
  Eigen::Matrix2d Sigma;
  Sigma << 2.0, 0.4, 0.4, 1.5;
  Eigen::Matrix3d D;
  D << 3.0, 0.2, -0.1, 0.2, 2.0, 0.3, -0.1, 0.3, 1.5;
  {
    WaRng got_rng(6001), ref_rng(6001);
    const RngArgument args[] = {{Mu.data(), 6, false, 2, 3},
                                {Sigma.data(), 4, false, 2, 2},
                                {D.data(), 9, false, 3, 3}};
    const RngDraw got = library_rng_draw(*matn_spec, args, 3, got_rng);
    const Eigen::MatrixXd want =
        stan::math::matrix_normal_prec_rng(Mu, Sigma, D, ref_rng.gen());
    const std::vector<double> want_v(want.data(), want.data() + want.size());
    require(same(got.values, want_v) && got.rows == 2 && got.cols == 3 &&
                same_stream(got_rng, ref_rng),
            "matrix_normal_prec_rng helper parity");
  }
  {
    WaRng stat_rng(6002);
    const int n_draws = 2000;
    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(2, 3);
    const RngArgument args[] = {{Mu.data(), 6, false, 2, 3},
                                {Sigma.data(), 4, false, 2, 2},
                                {D.data(), 9, false, 3, 3}};
    for (int d = 0; d < n_draws; ++d) {
      const RngDraw draw = library_rng_draw(*matn_spec, args, 3, stat_rng);
      sum += Eigen::Map<const Eigen::MatrixXd>(draw.values.data(), 2, 3);
    }
    require((sum / n_draws - Mu).cwiseAbs().maxCoeff() < 0.08,
            "matrix_normal_prec_rng mean check");
  }
  expect_rng_reject("matrix_normal_prec_rng non-symmetric Sigma", "symmetric",
                    [&](WaRng& rng) {
                      Eigen::Matrix2d bad;
                      bad << 2.0, 0.4, 0.9, 1.5;
                      const RngArgument args[] = {{Mu.data(), 6, false, 2, 3},
                                                  {bad.data(), 4, false, 2, 2},
                                                  {D.data(), 9, false, 3, 3}};
                      (void)library_rng_draw(*matn_spec, args, 3, rng);
                    });
  expect_rng_reject("matrix_normal_prec_rng size mismatch Mu", "Rows of Sigma",
                    [&](WaRng& rng) {
                      Eigen::MatrixXd bad_mu = Eigen::MatrixXd::Zero(3, 3);
                      const RngArgument args[] = {
                          {bad_mu.data(), 9, false, 3, 3},
                          {Sigma.data(), 4, false, 2, 2},
                          {D.data(), 9, false, 3, 3}};
                      (void)library_rng_draw(*matn_spec, args, 3, rng);
                    });
  // Full MIR lowering for matrix_normal_prec_rng.
  {
    using L = mir::UnsizedLeaf;
    mir::FunDef f;
    f.name = "matn_prec";
    f.arg_names = {"Mu", "Sigma", "D"};
    f.arg_views = {{0, L::Matrix}, {0, L::Matrix}, {0, L::Matrix}};
    f.results = {{0, L::Matrix}};
    f.body = {make_ret(make_call(
        "matrix_normal_prec_rng",
        {make_var("Mu", f.arg_views[0]), make_var("Sigma", f.arg_views[1]),
         make_var("D", f.arg_views[2])},
        f.results[0]))};
    const ir::FunMap defs{{f.name, &f}};
    const ir::LowerResult lr = ir::compile_standalone_function(
        f, defs, {cb_mat(2, 3), cb_mat(2, 2), cb_mat(3, 3)}, false, true);
    require(lr.ok && lr.used_rng && lr.out_views[0].rows == 2 &&
                lr.out_views[0].cols == 3,
            "MIR matrix_normal_prec_rng compile failed: " + lr.why);
    ir::StanLirRunner run(lr.program);
    std::vector<double> in(Mu.data(), Mu.data() + Mu.size());
    in.insert(in.end(), Sigma.data(), Sigma.data() + Sigma.size());
    in.insert(in.end(), D.data(), D.data() + D.size());
    std::vector<double> out(6);
    WaRng got_rng(6010), ref_rng(6010);
    run.forward_values(in.data(), out.data(), &got_rng);
    const Eigen::MatrixXd want =
        stan::math::matrix_normal_prec_rng(Mu, Sigma, D, ref_rng.gen());
    require(same(out, std::vector<double>(want.data(), want.data() + 6)) &&
                same_stream(got_rng, ref_rng),
            "MIR matrix_normal_prec_rng parity");
  }
}

static void test_standalone_rng_functions() {
  using namespace stanli;
  using L = mir::UnsizedLeaf;

  mir::FunDef helper;
  helper.name = "helper_rng";
  helper.arg_names = {"mu", "sigma"};
  helper.arg_views = {{0, L::Real}, {0, L::Real}};
  helper.results = {{0, L::Real}};
  helper.body = {make_ret(
      make_call("normal_rng",
                {make_var("mu", {0, L::Real}), make_var("sigma", {0, L::Real})},
                {0, L::Real}))};

  mir::FunDef caller;
  caller.name = "call_helper_rng";
  caller.arg_names = {"mu", "sigma"};
  caller.arg_views = {{0, L::Real}, {0, L::Real}};
  caller.results = {{0, L::Real}};
  caller.body = {make_ret(
      make_call("helper_rng",
                {make_var("mu", {0, L::Real}), make_var("sigma", {0, L::Real})},
                {0, L::Real}, mir::Expr::Lib::UserDefined))};

  const ir::FunMap defs{{helper.name, &helper}, {caller.name, &caller}};
  // Default allow_rng=false must still refuse RNG in standalone functions.
  const ir::LowerResult refused = ir::compile_standalone_function(
      helper, defs, {cb_real(), cb_real()}, false);
  require(!refused.ok && refused.why.find("outside generated quantities") !=
                             std::string::npos,
          "standalone RNG refused when allow_rng=false");

  // allow_rng=true compiles, advances stream across sequential calls, and
  // refuses missing runtime RNG cleanly.
  const ir::LowerResult lr = ir::compile_standalone_function(
      helper, defs, {cb_real(), cb_real()}, false, true);
  require(lr.ok && lr.used_rng,
          "standalone allow_rng=true compile failed: " + lr.why);
  ir::StanLirRunner run(lr.program);
  const double in[] = {1.5, 0.7};
  double out = 0.0;
  WaRng got_rng(9001), ref_rng(9001);
  for (int i = 0; i < 3; ++i) {
    run.forward_values(in, &out, &got_rng);
    const double want = stan::math::normal_rng(1.5, 0.7, ref_rng.gen());
    require(same({out}, {want}), "standalone normal_rng sequential parity");
  }
  require(same_stream(got_rng, ref_rng), "standalone normal_rng stream match");
  const RngException missing_rng =
      capture_rng_exception([&] { run.forward_values(in, &out, nullptr); });
  require(missing_rng.kind != 0 &&
              missing_rng.message.find("OP_RNG") != std::string::npos,
          "standalone RNG without runtime stream throws cleanly");

  // Calling a user-defined *_rng helper inside a standalone function also
  // propagates allow_rng.
  const ir::LowerResult clr = ir::compile_standalone_function(
      caller, defs, {cb_real(), cb_real()}, false, true);
  require(clr.ok && clr.used_rng,
          "standalone user _rng helper compile failed: " + clr.why);
  ir::StanLirRunner crun(clr.program);
  WaRng cgot_rng(9002), cref_rng(9002);
  crun.forward_values(in, &out, &cgot_rng);
  const double cwant = stan::math::normal_rng(1.5, 0.7, cref_rng.gen());
  require(same({out}, {cwant}) && same_stream(cgot_rng, cref_rng),
          "standalone user _rng helper parity");
}
static void test_broadcast_rng_edge_cases() {
  using namespace stanli;
  const auto run_check = [](const char* label, ScalarRng fam,
                            const std::vector<RngArgument>& args,
                            size_t out_len, auto&& upstream) {
    std::vector<double> got(out_len), want(out_len);
    WaRng gr(777), dr(777);
    const auto ge = failure([&] {
      container_rng_draw(fam, args.data(), args.size(),
                         out_len ? got.data() : nullptr, out_len, gr);
    });
    const auto de = failure([&] { upstream(want, dr.gen()); });
    require(ge == de, std::string(label) + ": rejection differs\ngot: " +
                          ge.str() + "\nwant: " + de.str());
    if (de.kind.empty()) {
      require(same(got, want), std::string(label) + ": draw bytes differ");
    }
    require(gr.gen() == dr.gen(), std::string(label) + ": stream differs");
  };

  // BetaBinomial: scalar alpha,beta must share a single beta draw.
  {
    const double n_arr[3] = {5.0, 10.0, 15.0};
    const double a = 2.0, b = 3.0;
    run_check("beta_binomial scalar shapes", ScalarRng::BetaBinomial,
              {{n_arr, 3, false}, {&a, 1, true}, {&b, 1, true}}, 3,
              [&](std::vector<double>& w, auto& g) {
                const auto d = stan::math::beta_binomial_rng(
                    std::vector<int>{5, 10, 15}, a, b, g);
                for (size_t i = 0; i < 3; ++i) w[i] = static_cast<double>(d[i]);
              });
  }
  // BetaNegBinomial: scalar alpha,beta shared draw + empty r stream/validation.
  {
    const double r_arr[2] = {2.0, 4.0};
    const double a = 2.5, b = 1.5, bad = -1.0;
    run_check("beta_neg_binomial scalar shapes", ScalarRng::BetaNegBinomial,
              {{r_arr, 2, false}, {&a, 1, true}, {&b, 1, true}}, 2,
              [&](std::vector<double>& w, auto& g) {
                Eigen::VectorXd rv(2);
                rv << 2.0, 4.0;
                const auto d = stan::math::beta_neg_binomial_rng(rv, a, b, g);
                for (size_t i = 0; i < 2; ++i) w[i] = static_cast<double>(d[i]);
              });
    run_check("beta_neg_binomial empty r valid scalars",
              ScalarRng::BetaNegBinomial,
              {{nullptr, 0, false}, {&a, 1, true}, {&b, 1, true}}, 0,
              [&](std::vector<double>&, auto& g) {
                Eigen::VectorXd rv(0);
                (void)stan::math::beta_neg_binomial_rng(rv, a, b, g);
              });
    run_check("beta_neg_binomial empty r invalid scalar",
              ScalarRng::BetaNegBinomial,
              {{nullptr, 0, false}, {&bad, 1, true}, {&b, 1, true}}, 0,
              [&](std::vector<double>&, auto& g) {
                Eigen::VectorXd rv(0);
                (void)stan::math::beta_neg_binomial_rng(rv, bad, b, g);
              });
  }
  // ExpModNormal: empty mu still validates scalar sigma/lambda.
  {
    const double bad = -1.0, ok = 1.0;
    run_check("exp_mod_normal empty mu invalid scalar", ScalarRng::ExpModNormal,
              {{nullptr, 0, false}, {&bad, 1, true}, {&ok, 1, true}}, 0,
              [&](std::vector<double>&, auto& g) {
                Eigen::VectorXd mu(0);
                (void)stan::math::exp_mod_normal_rng(mu, bad, ok, g);
              });
  }
  // Mixed vector + scalar domain_error message parity.
  {
    const double v2[2] = {1.0, 2.0};
    const double vbad[2] = {std::numeric_limits<double>::quiet_NaN(), 0.0};
    const double bad = -1.0, hi = 0.5;
    run_check("normal vector + invalid scalar", ScalarRng::Normal,
              {{v2, 2, false}, {&bad, 1, true}}, 2,
              [&](std::vector<double>&, auto& g) {
                Eigen::Map<const Eigen::VectorXd> m(v2, 2);
                (void)stan::math::normal_rng(m, bad, g);
              });
    run_check("normal invalid vector[0] + invalid scalar", ScalarRng::Normal,
              {{vbad, 2, false}, {&bad, 1, true}}, 2,
              [&](std::vector<double>&, auto& g) {
                Eigen::Map<const Eigen::VectorXd> m(vbad, 2);
                (void)stan::math::normal_rng(m, bad, g);
              });
    run_check("uniform vector + invalid scalar upper", ScalarRng::Uniform,
              {{v2, 2, false}, {&hi, 1, true}}, 2,
              [&](std::vector<double>&, auto& g) {
                Eigen::Map<const Eigen::VectorXd> m(v2, 2);
                (void)stan::math::uniform_rng(m, hi, g);
              });
    const double iv2[2] = {2.0, 3.0};
    const double ihi = 1.0;
    run_check("discrete_range vector + invalid scalar upper",
              ScalarRng::DiscreteRange, {{iv2, 2, false}, {&ihi, 1, true}}, 2,
              [&](std::vector<double>&, auto& g) {
                (void)stan::math::discrete_range_rng(std::vector<int>{2, 3}, 1,
                                                     g);
              });
    const double v3[3] = {1.0, 2.0, 3.0};
    const double df = 3.0;
    run_check("student_t scalar + mismatched vectors", ScalarRng::StudentT,
              {{&df, 1, true}, {v2, 2, false}, {v3, 3, false}}, 2,
              [&](std::vector<double>&, auto& g) {
                Eigen::Map<const Eigen::VectorXd> m2(v2, 2);
                Eigen::Map<const Eigen::VectorXd> m3(v3, 3);
                (void)stan::math::student_t_rng(df, m2, m3, g);
              });
    const double inf = std::numeric_limits<double>::infinity();
    run_check("bernoulli_logit scalar inf", ScalarRng::BernoulliLogit,
              {{&inf, 1, true}}, 1, [&](std::vector<double>&, auto& g) {
                (void)stan::math::bernoulli_logit_rng(inf, g);
              });
    const double tiny = 1e-6, p4 = 0.4;
    run_check("yule_simon nested scalar error", ScalarRng::YuleSimon,
              {{&tiny, 1, true}}, 1, [&](std::vector<double>&, auto& g) {
                (void)stan::math::yule_simon_rng(tiny, g);
              });
    run_check("beta_neg_binomial nested scalar error",
              ScalarRng::BetaNegBinomial,
              {{&p4, 1, true}, {&tiny, 1, true}, {&p4, 1, true}}, 1,
              [&](std::vector<double>&, auto& g) {
                (void)stan::math::beta_neg_binomial_rng(p4, tiny, p4, g);
              });
  }
}
}  // namespace

int main() {
  try {
    scalar_container_guard();
    for (int family = 0; family < 11; ++family)
      for (int region = 0; region < 2; ++region) scalar_family(family, region);
    udf_effect(false);
    udf_effect(true);
    for (int family = 0; family < 4; ++family)
      for (int region = 0; region < 2; ++region)
        for (int n : {0, 1, 3}) {
          std::fprintf(stderr, "case %d %d %d\n", family, region, n);
          vector_family(family, region, n);
        }
    container_families();
    test_stan_rng_stream_contract();
    test_binomial_rng_helper_contract();
    test_categorical_rng_helper_contract();
    test_multi_normal_rng_helper_contract();
    test_multi_normal_rng_kernel_contract();
    test_empty_rng_arguments_reject();
    test_bernoulli_logit_glm_rng_scalar_alpha();
    test_prec_mvn_and_matrix_normal_rng();
    test_standalone_rng_functions();
    test_broadcast_rng_edge_cases();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
  return finish("test_rng");
}
